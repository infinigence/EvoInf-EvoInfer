"""BF16 linear layers as one tcgen05 GEMM kernel ("swap AB": the weight is the 128-row MMA A operand, the M <= 128
activation rows are the MMA N side), TMA-fed, warp-specialized, with a cluster split-K whose partial tiles are reduced
through distributed shared memory (deterministic, no global atomics, BF16 output written directly).

    Y[m, n] = sum_k X[m, koff(n) + k] * W[n, k]      m < M (runtime), n < N, k < K

koff(n) = (n // (128 * group_tiles)) * 64 * group_kb lets one launch run a per-head batched GEMM whose heads are
consecutive groups of output tiles reading consecutive column blocks of X (w_kc / w_vc absorption); 0 for a plain
linear.  All tensors are flat views; layouts are fixed at construction (row strides ld_x / ld_y), M is a runtime scalar.
"""
from __future__ import annotations

import cutlass
import cutlass.cute as cute
import cutlass.utils.blackwell_helpers as sm100_utils
from cutlass import BFloat16, Float8E4M3FN, Float32, Int32

WARP = 32
from cutlass.cute.nvgpu import cpasync, tcgen05

from cutlass import Int64
from cutlass.cutlass_dsl import T, dsl_user_op
from cutlass._mlir.dialects import llvm

from .common import dsmem_ld_v4, l2_prefetch, st_async_v4
from .front import packed_act_index


@dsl_user_op
def multimem_st_v2_addr(addr: Int64, a: Int32, b: Int32, *, loc=None, ip=None) -> None:
    """multimem.st.relaxed.sys.global.v2.f32 at a MULTICAST byte address: one 8-byte store landing on every rank."""
    llvm.inline_asm(None, [Int64(addr).ir_value(loc=loc, ip=ip), Int32(a).ir_value(loc=loc, ip=ip),
                           Int32(b).ir_value(loc=loc, ip=ip)],
                    "multimem.st.relaxed.sys.global.v2.f32 [$0], {$1, $2};", "l,r,r", has_side_effects=True,
                    is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip)


@dsl_user_op
def sanitize_bf16x2(w: Int32, *, loc=None, ip=None) -> Int32:
    """Both BF16 halves: -0.0 (0x8000) -> +0.0 (a pushed seam word never equals the seam's sentinel)."""
    return Int32(llvm.inline_asm(
        T.i32(), [Int32(w).ir_value(loc=loc, ip=ip)],
        "{\n.reg .pred p, q;\n.reg .b32 lo, hi, r;\nand.b32 lo, $1, 0xffff;\nand.b32 hi, $1, 0xffff0000;\n"
        "setp.eq.u32 p, lo, 0x8000;\nsetp.eq.u32 q, hi, 0x80000000;\nmov.b32 r, $1;\n"
        "@p and.b32 r, r, 0xffff0000;\n@q and.b32 r, r, 0x0000ffff;\nmov.b32 $0, r;\n}",
        "=r,r", has_side_effects=False, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip))


@dsl_user_op
def pack_bf16x2(lo: Float32, hi: Float32, *, loc=None, ip=None) -> Int32:
    return Int32(llvm.inline_asm(T.i32(), [Float32(lo).ir_value(loc=loc, ip=ip), Float32(hi).ir_value(loc=loc, ip=ip)],
                                 "cvt.rn.bf16x2.f32 $0, $2, $1;", "=r,f,f", has_side_effects=False,
                                 is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip))

BK = 64                                  # K per pipeline stage (128 bytes of BF16: one 128B-swizzle atom)


def tile_weights(W, rows=128):
    """A [N, K] weight as GemmSwapAB(wtiled=True, tile_m=rows) reads it: [ceil(N / rows), K / BK, rows, BK]
    contiguous, rows past N zero (a re-layout, same values)."""
    import torch
    N, K = W.shape
    nt = (N + rows - 1) // rows
    Wp = torch.zeros(nt * rows, K, dtype=W.dtype, device=W.device)
    Wp[:N] = W
    return Wp.view(nt, rows, K // BK, BK).permute(0, 2, 1, 3).contiguous()


def _pow2_rep(n):
    """The largest power of 2 (<= 128) dividing n: a tcgen05.ld repetition covering n columns in whole loads."""
    r = 1
    while n % (2 * r) == 0 and 2 * r <= 128:
        r *= 2
    return r


def _pow2_at_least(x, lo):
    v = lo
    while v < x:
        v *= 2
    return v


class GemmSwapAB:
    THREADS = 192                        # warps 0-3 epilogue (TMEM lanes 0..127), warp 4 MMA, warp 5 TMA

    def __init__(self, N: int, K: int, ld_x: int, kx: int, ld_y: int, npad: int, ksplit: int = 1,
                 group_tiles: int = 0, group_kb: int = 0, smem_budget: int = 200 * 1024, pf_bytes=(0, 0),
                 fp8_mla: bool = False, role=None, pf_rest: bool = False, push: bool = False, prep=None,
                 b_prewait: bool = False, epi_chunk: bool = False, wtiled: bool = False, max_stages: int = 8,
                 mc_push: bool = False, tsplit: int = 1, tile_m: int = 128, plan=None):
        self.tsplit = int(tsplit)
        assert self.tsplit == 1 or (ksplit == 1 and role is None and not fp8_mla and prep is None)
        self.TM = int(tile_m)
        assert self.TM in (64, 128)
        self.plan = plan
        assert plan is None or (role is None and prep is None and not fp8_mla and ksplit == 1)
        assert self.TM == 128 or (ksplit == 1 and role is None and not fp8_mla and prep is None and not mc_push)
        self.mc_push = bool(mc_push)
        assert not self.mc_push or (push == 2 and ksplit > 1)
        self.pf_bytes = tuple(pf_bytes)          # L2 prefetch of the NEXT GEMMs' weights (pf0, pf1), spread over the grid
        # fp8_mla: Y is the FP8 MLA query [M, 8 * 576]: output column n = head * 512 + t goes to byte
        # m * 4608 + packed_act_index(head, t) (1: the per-row MLA's mma.sync lane order) or m * 4608 + head * 576 + t
        # (2: plain rows, the union MLA's TMA layout), as FP8(BF16(acc)) (the absorbed query's BF16 rounding, then its
        # FP8 cast)
        self.fp8_mla = bool(fp8_mla)
        self.q_plain = fp8_mla == 2
        # role: extra CTAs of the same launch (blockIdx.x >= ntiles) run role.run(...) -- work that depends only on the
        # same predecessor (front.PrepRole); call_role passes its tensors
        self.role = role
        # prep: front.PrepEpi -- the index query / gates / MLA query rope written by the split-K reduction's owner
        # stores (the Q-B | wq_b GEMM; push form v4 only); call_prep passes its tensors
        self.prep = prep
        # b_prewait: the activations were written >= 2 grids back, so the B tiles of the first stages stream before
        # the PDL wait too, and the MMA / epilogue warps only wait at the end (the grid still completes after its
        # predecessor, keeping the chain transitive)
        self.b_prewait = bool(b_prewait)
        # wtiled: the weight is pre-tiled (tile_weights): [ceil(N / 128), K / 64, 128, 64] contiguous, so every TMA box
        # of A is one contiguous 16 KB piece of HBM (the plain [N, K] layout reads 128 rows x 128 B at a row stride)
        self.wtiled = bool(wtiled)
        # pf_rest: the TMA warp also L2-prefetches the A (weight) tiles of its k-blocks beyond the first stages before
        # the PDL wait (TMA prefetch of the same boxes), for a GEMM whose predecessor leaves HBM idle
        self.pf_rest = bool(pf_rest)
        self.push = int(push) if ksplit > 1 else 0               # 1: scalar pushes, 2: v4 pushes (transposed)
        assert prep is None or self.push == 2
        assert K % BK == 0 and npad % 8 == 0 and 8 <= npad <= 256 and 1 <= ksplit <= 8
        self.N, self.K, self.ld_x, self.kx, self.ld_y, self.npad = N, K, ld_x, kx, ld_y, npad
        self.ksplit = ksplit
        self.ntiles = (N + self.TM - 1) // self.TM
        self.kb_total = K // BK
        assert self.kb_total >= ksplit
        self.group_tiles, self.group_kb = group_tiles, group_kb
        self.mma_tiler = (self.TM, npad, BK)
        self.a_bytes = self.TM * BK * 2
        self.b_bytes = npad * BK * 2
        self.pstride = 132                                       # FP32 partial [m][n] row stride (16-byte rows, conflict-free)
        self.RM = -(-npad // ksplit)                             # most rows of a tile one rank owns (push form)
        self.recv_words = (ksplit - 1) * self.RM * 128 if self.push else 4
        part = (self.recv_words * 4 if self.push else npad * self.pstride * 4) if ksplit > 1 else 0
        kb_max = -(-self.kb_total // ksplit)
        self.stages = max(2, min(max_stages, kb_max, (smem_budget - part) // (self.a_bytes + self.b_bytes)))
        if self.push == 2:                                       # the transpose buffer spans the dead sA | sB stages
            assert self.stages * (self.a_bytes + self.b_bytes) >= npad * self.pstride * 4
        self.part_words = npad * self.pstride if (ksplit > 1 and not self.push) else 4
        self.rope_words = (self.RM * 64 + self.RM) if prep is not None else 4   # owner rows' rope rows | gate weights
        # epi_chunk: the FP8 MLA query epilogue reads TMEM in 32-row chunks (register budget of a 512-thread host CTA)
        self.epi_chunk = bool(epi_chunk)
        self.tmem_cols = _pow2_at_least(npad, 32)

    @cute.jit
    def __call__(self, W: cute.Tensor, X: cute.Tensor, Y: cute.Tensor, M: Int32, stream):
        self._launch(W, X, Y, W, W, M, stream)

    @cute.jit
    def call_pf(self, W: cute.Tensor, X: cute.Tensor, Y: cute.Tensor, P0: cute.Tensor, P1: cute.Tensor, M: Int32, stream):
        self._launch(W, X, Y, P0, P1, M, stream)

    @cute.jit
    def call_plan(self, W: cute.Tensor, X: cute.Tensor, Y: cute.Tensor, SL: cute.Tensor, PL: cute.Tensor, M: Int32,
                  stream):
        self._launch(W, X, Y, W, W, M, stream, (SL, PL, X, X, X, X))

    @cute.jit
    def call_push(self, W: cute.Tensor, X: cute.Tensor, Y: cute.Tensor, Pmc: cute.Tensor, M: Int32, stream):
        self._launch(W, X, Y, Pmc, W, M, stream)

    @cute.jit
    def call_role(self, W: cute.Tensor, X: cute.Tensor, Y: cute.Tensor, R0: cute.Tensor, R1: cute.Tensor, R2: cute.Tensor,
                  R3: cute.Tensor, R4: cute.Tensor, M: Int32, stream):
        self._launch(W, X, Y, W, W, M, stream, (R0, R1, R2, R3, R4, X))

    @cute.jit
    def call_prep(self, W: cute.Tensor, X: cute.Tensor, Y: cute.Tensor, R0: cute.Tensor, R1: cute.Tensor, R2: cute.Tensor,
                  R3: cute.Tensor, R4: cute.Tensor, R5: cute.Tensor, M: Int32, stream):
        self._launch(W, X, Y, W, W, M, stream, (R0, R1, R2, R3, R4, R5))

    @cute.jit
    def setup(self, W: cute.Tensor, X: cute.Tensor, M: Int32):
        """(tiled MMA, A / B smem layouts, A / B TMA atoms and tensors) of the GEMM -- also for a host launch that
        runs body() as extra CTAs (topk.FinishKernel(kc=...))."""
        tiled_mma = sm100_utils.make_trivial_tiled_mma(
            BFloat16, cute.nvgpu.OperandMajorMode.K, cute.nvgpu.OperandMajorMode.K, Float32,
            tcgen05.CtaGroup.ONE, self.mma_tiler[:2])
        sA_layout = sm100_utils.make_smem_layout_a(tiled_mma, self.mma_tiler, BFloat16, self.stages)
        sB_layout = sm100_utils.make_smem_layout_b(tiled_mma, self.mma_tiler, BFloat16, self.stages)
        if cutlass.const_expr(self.wtiled):
            TM = self.TM
            mA = cute.make_tensor(W.iterator, cute.make_layout(((TM, self.ntiles), (BK, self.kb_total)),
                                                               stride=((BK, self.kb_total * TM * BK), (1, TM * BK))))
        else:
            mA = cute.make_tensor(W.iterator, cute.make_layout((self.N, self.K), stride=(self.K, 1)))
        mB = cute.make_tensor(X.iterator, cute.make_layout((M, self.kx), stride=(self.ld_x, 1)))
        op = cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.ONE)
        tma_atom_a, tma_tensor_a = cute.nvgpu.make_tiled_tma_atom_A(
            op, mA, cute.select(sA_layout, mode=[0, 1, 2]), self.mma_tiler, tiled_mma)
        tma_atom_b, tma_tensor_b = cute.nvgpu.make_tiled_tma_atom_B(
            op, mB, cute.select(sB_layout, mode=[0, 1, 2]), self.mma_tiler, tiled_mma)
        return tiled_mma, sA_layout, sB_layout, tma_atom_a, tma_tensor_a, tma_atom_b, tma_tensor_b

    @cute.jit
    def _launch(self, W: cute.Tensor, X: cute.Tensor, Y: cute.Tensor, P0: cute.Tensor, P1: cute.Tensor, M: Int32, stream,
                rt=None):
        tiled_mma, sA_layout, sB_layout, tma_atom_a, tma_tensor_a, tma_atom_b, tma_tensor_b = self.setup(W, X, M)
        if cutlass.const_expr(rt is None):
            rt = (X, X, X, X, X, X)
        if cutlass.const_expr(self.ksplit > 1):
            self.kernel(Y, P0, P1, M, tiled_mma, sA_layout, sB_layout, tma_atom_a, tma_tensor_a, tma_atom_b,
                        tma_tensor_b, X, rt[0], rt[1], rt[2], rt[3], rt[4], rt[5]).launch(
                grid=[self.ntiles, self.ksplit, 1], block=[self.THREADS, 1, 1], cluster=[1, self.ksplit, 1],
                stream=stream, use_pdl=True)
        else:
            nroles = 0 if cutlass.const_expr(self.role is None) else self.role.nctas(M)
            self.kernel(Y, P0, P1, M, tiled_mma, sA_layout, sB_layout, tma_atom_a, tma_tensor_a, tma_atom_b,
                        tma_tensor_b, X, rt[0], rt[1], rt[2], rt[3], rt[4], rt[5]).launch(
                grid=[self.ntiles + nroles, self.tsplit, 1], block=[self.THREADS, 1, 1], stream=stream, use_pdl=True)

    @cute.kernel
    def kernel(self, Y: cute.Tensor, P0: cute.Tensor, P1: cute.Tensor, M: Int32, tiled_mma: cute.TiledMma,
               sA_layout: cute.ComposedLayout,
               sB_layout: cute.ComposedLayout, tma_atom_a: cute.CopyAtom, mA_tma: cute.Tensor,
               tma_atom_b: cute.CopyAtom, mB_tma: cute.Tensor, X: cute.Tensor, R0: cute.Tensor, R1: cute.Tensor,
               R2: cute.Tensor, R3: cute.Tensor, R4: cute.Tensor, R5: cute.Tensor):
        tid, _, _ = cute.arch.thread_idx()
        tile, ks, _ = cute.arch.block_idx()
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        if cutlass.const_expr(self.role is not None):
            if tile >= self.ntiles:
                # (the role does its own PDL wait, after its loads that do not depend on the predecessor)
                self.role.run(tile - self.ntiles, M, warp, cute.arch.lane_idx(), X, R0, R1, R2, R3, R4, Y)
            else:
                self.body(Y, P0, P1, M, tiled_mma, sA_layout, sB_layout, tma_atom_a, mA_tma, tma_atom_b, mB_tma,
                          tid, tile, ks, warp, (R0, R1, R2, R3, R4, R5))
        else:
            self.body(Y, P0, P1, M, tiled_mma, sA_layout, sB_layout, tma_atom_a, mA_tma, tma_atom_b, mB_tma,
                      tid, tile, ks, warp, (R0, R1, R2, R3, R4, R5))

    @cute.jit
    def epilogue64(self, acc: cute.Tensor, Y: cute.Tensor, M: Int32, tile: Int32, tg: Int32, tid: Int32):
        """The M = 64 accumulator (row r of the tile in TMEM lane (r % 16) + 32 (r // 16)) by 16x32bx2 loads: thread
        t of warp w holds weight row (t % 16) + 16 w (one output column of Y), its register i token column
        (i % R) + 2 R (i // R) + R (t // 16) of the group."""
        R = min(_pow2_rep(self.npad) // 2, 32)
        atom = cute.make_copy_atom(tcgen05.copy.Ld16x32bx2Op(tcgen05.copy.Repetition(R)), Float32)
        thr_ld = tcgen05.make_tmem_copy(atom, acc).get_slice(tid)
        tS = thr_ld.partition_S(acc)
        tR = cute.make_rmem_tensor(thr_ld.partition_D(cute.make_identity_tensor(acc.shape)).shape, Float32)
        cute.copy(thr_ld, tS, tR)
        cute.arch.fence_view_async_tmem_load()
        lane = tid % WARP
        n = tile * 64 + (lane % 16) + 16 * (tid // WARP)
        m0 = tg * self.npad + (lane // 16) * R
        if n < self.N:
            for i in cutlass.range_constexpr(self.npad // 2):
                m = m0 + (i % R) + 2 * R * (i // R)
                if m < M:
                    Y[m * self.ld_y + n] = tR[i].to(BFloat16)

    @cute.jit
    def body(self, Y: cute.Tensor, P0: cute.Tensor, P1: cute.Tensor, M: Int32, tiled_mma: cute.TiledMma,
             sA_layout: cute.ComposedLayout, sB_layout: cute.ComposedLayout, tma_atom_a: cute.CopyAtom,
             mA_tma: cute.Tensor, tma_atom_b: cute.CopyAtom, mB_tma: cute.Tensor, tid: Int32, tile: Int32, ks: Int32,
             warp: Int32, rt):
        S = self.stages
        tg = Int32(0)                                        # the token group (tsplit): block y with ksplit 1
        if cutlass.const_expr(self.tsplit > 1):
            tg = ks
            ks = Int32(0)
        kb0 = (ks * self.kb_total) // self.ksplit
        kb1 = ((ks + 1) * self.kb_total) // self.ksplit
        nkb = kb1 - kb0
        koff = Int32(0)
        if cutlass.const_expr(self.group_tiles > 0):
            koff = (tile // self.group_tiles) * self.group_kb

        @cute.struct
        class SharedStorage:
            mbar: cute.struct.MemRange[cutlass.Int64, 2 * S + 2]
            tmem_hold: Int32
            sPart: cute.struct.Align[cute.struct.MemRange[Float32, self.part_words], 16]
            sRecv: cute.struct.Align[cute.struct.MemRange[Float32, self.recv_words], 16]
            sRope: cute.struct.Align[cute.struct.MemRange[Float32, self.rope_words], 16]
            sA: cute.struct.Align[cute.struct.MemRange[BFloat16, S * self.TM * BK], 1024]
            sB: cute.struct.Align[cute.struct.MemRange[BFloat16, S * self.npad * BK], 1024]

        smem = cutlass.utils.SmemAllocator()
        storage = smem.allocate(SharedStorage)
        full = storage.mbar.data_ptr()
        empty = storage.mbar.data_ptr() + S
        accf = storage.mbar.data_ptr() + 2 * S
        rbar = storage.mbar.data_ptr() + 2 * S + 1                # push form: the received partial rows
        sRecv = storage.sRecv.get_tensor(cute.make_layout((self.recv_words,)))
        mrows = M if M < self.npad else Int32(self.npad)
        sA = storage.sA.get_tensor(sA_layout.outer, swizzle=sA_layout.inner)
        sB = storage.sB.get_tensor(sB_layout.outer, swizzle=sB_layout.inner)
        sPart = storage.sPart.get_tensor(cute.make_layout((self.part_words,)))
        sRope = storage.sRope.get_tensor(cute.make_layout((self.rope_words,)))

        if tid == 0:
            for s in cutlass.range_constexpr(S):
                cute.arch.mbarrier_init(full + s, 1)
                cute.arch.mbarrier_init(empty + s, 1)
            cute.arch.mbarrier_init(accf, 1)
            if cutlass.const_expr(self.push):
                cute.arch.mbarrier_init(rbar, 1)
            cute.arch.mbarrier_init_fence()                       # (cluster scope: the peers push onto rbar)
            if cutlass.const_expr(self.push):
                mine = ((ks + 1) * mrows) // self.ksplit - (ks * mrows) // self.ksplit
                cute.arch.mbarrier_arrive_and_expect_tx(rbar, (self.ksplit - 1) * mine * 128 * 4)
        if warp == 0:
            cute.arch.alloc_tmem(Int32(self.tmem_cols), storage.tmem_hold)
            cute.arch.relinquish_tmem_alloc_permit()
        cute.arch.barrier()
        if cutlass.const_expr(self.push):
            cute.arch.cluster_arrive_relaxed()                    # this CTA's rbar is ready (waited before pushing)
        tmem_ptr = cute.arch.retrieve_tmem_ptr(Float32, alignment=16, ptr_to_buffer_holding_addr=storage.tmem_hold)
        thr_mma = tiled_mma.get_slice(0)
        acc_shape = tiled_mma.partition_shape_C(self.mma_tiler[:2])
        acc = cute.make_tensor(tmem_ptr, thr_mma.make_fragment_C(acc_shape).layout)

        if warp == 5:
            gA = cute.local_tile(mA_tma, cute.select(self.mma_tiler, mode=[0, 2]), (None, None))
            tAsA, tAgA = cpasync.tma_partition(tma_atom_a, 0, cute.make_layout(1),
                                               cute.group_modes(sA, 0, 3), cute.group_modes(thr_mma.partition_A(gA), 0, 3))
            gB = cute.local_tile(mB_tma, cute.select(self.mma_tiler, mode=[1, 2]), (None, None))
            tBsB, tBgB = cpasync.tma_partition(tma_atom_b, 0, cute.make_layout(1),
                                               cute.group_modes(sB, 0, 3), cute.group_modes(thr_mma.partition_B(gB), 0, 3))
            # the weights are constant inputs: the first stages' A tiles stream BEFORE the PDL wait (under the
            # predecessor); the activations (the predecessor's output) only after it
            npre = nkb if nkb < S else Int32(S)
            for i in cutlass.range(npre):
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive_and_expect_tx(full + i, self.a_bytes + self.b_bytes)
                cute.copy(tma_atom_a, tAgA[None, tile, kb0 + i], tAsA[None, i], tma_bar_ptr=full + i)
                if cutlass.const_expr(self.b_prewait):
                    cute.copy(tma_atom_b, tBgB[None, tg, koff + kb0 + i], tBsB[None, i], tma_bar_ptr=full + i)
            if cutlass.const_expr(self.pf_rest):
                for i in cutlass.range(npre, nkb):
                    cute.prefetch(tma_atom_a, tAgA[None, tile, kb0 + i])
            if cutlass.const_expr(self.pf_bytes[0] > 0 or self.pf_bytes[1] > 0):
                cta = tile * self.ksplit + ks
                ncta = self.ntiles * self.ksplit
                if cutlass.const_expr(self.pf_bytes[0] > 0):
                    l2_prefetch(P0, self.pf_bytes[0], cta * WARP + cute.arch.lane_idx(), ncta * WARP)
                if cutlass.const_expr(self.pf_bytes[1] > 0):
                    l2_prefetch(P1, self.pf_bytes[1], cta * WARP + cute.arch.lane_idx(), ncta * WARP)
            if cutlass.const_expr(not self.b_prewait):
                cute.arch.griddepcontrol_wait()
                cute.arch.griddepcontrol_launch_dependents()
                for i in cutlass.range(npre):
                    cute.copy(tma_atom_b, tBgB[None, tg, koff + kb0 + i], tBsB[None, i], tma_bar_ptr=full + i)
            for i in cutlass.range(npre, nkb):
                s = i % S
                ph = (i // S) & 1
                cute.arch.mbarrier_wait(empty + s, ph ^ 1)
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive_and_expect_tx(full + s, self.a_bytes + self.b_bytes)
                cute.copy(tma_atom_a, tAgA[None, tile, kb0 + i], tAsA[None, s], tma_bar_ptr=full + s)
                cute.copy(tma_atom_b, tBgB[None, tg, koff + kb0 + i], tBsB[None, s], tma_bar_ptr=full + s)
        elif cutlass.const_expr(not self.b_prewait):
            if cutlass.const_expr(self.prep is not None):
                if warp < 4:
                    # this rank's owner rows' rope rows and gate weights into shared memory before the PDL wait
                    # (positions, rope table: inputs; u: 2 grids back), under the mainloop -- read by the reduction's
                    # prep stores (after its epilogue barrier)
                    self.prep.stage(sRope, self.RM, (ks * mrows) // self.ksplit, ((ks + 1) * mrows) // self.ksplit,
                                    tile, tid, rt)
            cute.arch.griddepcontrol_wait()
            cute.arch.griddepcontrol_launch_dependents()
        if warp == 4:
            tCrA = tiled_mma.make_fragment_A(sA)
            tCrB = tiled_mma.make_fragment_B(sB)
            tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
            for i in cutlass.range(nkb):
                s = i % S
                ph = (i // S) & 1
                cute.arch.mbarrier_wait(full + s, ph)
                for kk in cutlass.range_constexpr(BK // 16):
                    cute.gemm(tiled_mma, acc, tCrA[None, None, kk, s], tCrB[None, None, kk, s], acc)
                    tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                with cute.arch.elect_one():
                    tcgen05.commit(empty + s)
            with cute.arch.elect_one():
                tcgen05.commit(accf)
        elif warp < 4:
            if cutlass.const_expr(self.plan is not None):
                if (warp == 0) & (tile == 0) & (tg == 0):
                    self.plan.run(rt[0], rt[1], M, cute.arch.lane_idx())
            cute.arch.mbarrier_wait(accf, 0)
            if cutlass.const_expr(self.fp8_mla and self.epi_chunk):
                self.fp8_epilogue_chunked(tmem_ptr, Y, M, tile, tid)
            elif cutlass.const_expr(self.TM == 64):
                self.epilogue64(acc, Y, M, tile, tg, tid)
            else:
                # (tcgen05.ld repetitions are powers of 2: npad = 48 / 80 / 96 / 112 takes several 16-column loads)
                atom = cute.make_copy_atom(tcgen05.copy.Ld32x32bOp(tcgen05.copy.Repetition(_pow2_rep(self.npad))),
                                           Float32)
                thr_ld = tcgen05.make_tmem_copy(atom, acc).get_slice(tid)
                tS = thr_ld.partition_S(acc)
                tR = cute.make_rmem_tensor(thr_ld.partition_D(cute.make_identity_tensor(acc.shape)).shape, Float32)
                cute.copy(thr_ld, tS, tR)
                cute.arch.fence_view_async_tmem_load()
                n = tile * 128 + tid
                if cutlass.const_expr(self.fp8_mla):
                    hq = n // 512
                    if cutlass.const_expr(self.q_plain):
                        pidx = hq * 576 + (n - hq * 512)
                    else:
                        pidx = packed_act_index(hq, n - hq * 512)
                    for m in cutlass.range_constexpr(self.npad):
                        if m < M:
                            Y[m * (8 * 576) + pidx] = tR[m].to(BFloat16).to(Float32).to(Float8E4M3FN)
                elif cutlass.const_expr(self.ksplit == 1):
                    if n < self.N:
                        for m in cutlass.range_constexpr(self.npad):
                            if tg * self.npad + m < M:
                                Y[(tg * self.npad + m) * self.ld_y + n] = tR[m].to(BFloat16)
                elif cutlass.const_expr(self.push == 2):
                    # the tile's pipeline stages are dead (accf: every MMA completed, no TMA load outstanding): transpose
                    # the partial through them so a thread pushes / sums 4 consecutive columns
                    sT = cute.make_tensor(cute.recast_ptr(storage.sA.data_ptr(), dtype=Float32),
                                          cute.make_layout((self.npad * self.pstride,)))
                    self.push_reduce_v4(tR, Y, sT, sRecv, rbar, mrows, ks, tid, tile, (rt, sRope, self.RM), P0)
                elif cutlass.const_expr(self.push == 1):
                    self.push_reduce(tR, Y, sRecv, rbar, mrows, ks, tid, n)
                else:
                    for m in cutlass.range_constexpr(self.npad):
                        sPart[m * self.pstride + tid] = tR[m]

        if cutlass.const_expr(self.ksplit > 1 and not self.push):
            cute.arch.cluster_arrive()
            cute.arch.cluster_wait()
            # rank ks owns rows [m0, m1) of the tile; 32 threads per row, 4 consecutive columns per thread (v4 DSMEM loads)
            mrows = M if M < self.npad else Int32(self.npad)
            m0 = (ks * mrows) // self.ksplit
            m1 = ((ks + 1) * mrows) // self.ksplit
            for e in cutlass.range(m0 * 32 + tid, m1 * 32, self.THREADS):
                m = e // 32
                c4 = (e - m * 32) * 4
                a0 = Float32(0.0)
                a1 = Float32(0.0)
                a2 = Float32(0.0)
                a3 = Float32(0.0)
                for r in cutlass.range_constexpr(self.ksplit):
                    v0, v1, v2, v3 = dsmem_ld_v4(sPart.iterator + (m * self.pstride + c4), Int32(r))
                    a0 = a0 + v0
                    a1 = a1 + v1
                    a2 = a2 + v2
                    a3 = a3 + v3
                n = tile * 128 + c4
                if cutlass.const_expr(self.N % 4 == 0):
                    if n < self.N:
                        yv = cute.make_rmem_tensor((4,), BFloat16)
                        yv[0] = a0.to(BFloat16)
                        yv[1] = a1.to(BFloat16)
                        yv[2] = a2.to(BFloat16)
                        yv[3] = a3.to(BFloat16)
                        cute.autovec_copy(yv, cute.make_tensor((Y.iterator + (m * self.ld_y + n)).align(8), cute.make_layout((4,))))
                else:
                    if n < self.N:
                        Y[m * self.ld_y + n] = a0.to(BFloat16)
                    if n + 1 < self.N:
                        Y[m * self.ld_y + n + 1] = a1.to(BFloat16)
                    if n + 2 < self.N:
                        Y[m * self.ld_y + n + 2] = a2.to(BFloat16)
                    if n + 3 < self.N:
                        Y[m * self.ld_y + n + 3] = a3.to(BFloat16)
            cute.arch.cluster_arrive()
            cute.arch.cluster_wait()

        cute.arch.barrier()
        if warp == 0:
            cute.arch.dealloc_tmem(tmem_ptr, Int32(self.tmem_cols))
        if cutlass.const_expr(self.b_prewait):
            cute.arch.griddepcontrol_wait()
            cute.arch.griddepcontrol_launch_dependents()

    @cute.jit
    def fp8_epilogue_chunked(self, tmem_ptr: cute.Pointer, Y: cute.Tensor, M: Int32, tile: Int32, tid: Int32):
        """The FP8 MLA query epilogue (fp8_mla, ksplit 1) reading the accumulator in chunks of <= 32 rows, so the
        epilogue holds 32 values per thread instead of npad (epi_chunk)."""
        CH = 32 if self.npad % 32 == 0 else 16
        m32 = sm100_utils.make_trivial_tiled_mma(BFloat16, cute.nvgpu.OperandMajorMode.K, cute.nvgpu.OperandMajorMode.K,
                                                 Float32, tcgen05.CtaGroup.ONE, (128, CH))
        acc_l = m32.get_slice(0).make_fragment_C(m32.partition_shape_C((128, CH))).layout
        atom = cute.make_copy_atom(tcgen05.copy.Ld32x32bOp(tcgen05.copy.Repetition(CH)), Float32)
        n = tile * 128 + tid
        hq = n // 512
        pidx = (hq * 576 + (n - hq * 512)) if cutlass.const_expr(self.q_plain) else packed_act_index(hq, n - hq * 512)
        for c in cutlass.range_constexpr(self.npad // CH):
            if c * CH < M:
                a = cute.make_tensor(tmem_ptr + c * CH, acc_l)
                thr = tcgen05.make_tmem_copy(atom, a).get_slice(tid)
                tR = cute.make_rmem_tensor(thr.partition_D(cute.make_identity_tensor(a.shape)).shape, Float32)
                cute.copy(thr, thr.partition_S(a), tR)
                cute.arch.fence_view_async_tmem_load()
                for i in cutlass.range_constexpr(CH):
                    if c * CH + i < M:
                        Y[(c * CH + i) * (8 * 576) + pidx] = tR[i].to(BFloat16).to(Float32).to(Float8E4M3FN)

    @cute.jit
    def push_reduce(self, tR: cute.Tensor, Y: cute.Tensor, sRecv: cute.Tensor, rbar: cute.Pointer, mrows: Int32,
                    ks: Int32, tid: Int32, n: Int32):
        """Push-form split-K reduction (epilogue thread tid = output column n of the tile; tR = its npad partial
        values). Rank q owns rows [q mrows / KSP, (q + 1) mrows / KSP); sender r writes into q's receive slot
        (r if r < q else r - 1), row-major (row - m0_q) * 128 + tid. Sums are in slot order (deterministic)."""
        KSP, RM = self.ksplit, self.RM
        cute.arch.cluster_wait()                                   # every peer's rbar is initialized
        for q in cutlass.range_constexpr(KSP):
            if ks != q:
                m0q = (q * mrows) // KSP
                m1q = ((q + 1) * mrows) // KSP
                slot = ks if ks < q else ks - 1
                for m in cutlass.range_constexpr(self.npad):
                    if (m >= m0q) & (m < m1q):
                        cute.arch.store_async_dsmem(sRecv.iterator + ((slot * RM + (m - m0q)) * 128 + tid),
                                                    tR[m].bitcast(Int32), rbar, Int32(q))
        m0 = (ks * mrows) // KSP
        m1 = ((ks + 1) * mrows) // KSP
        cute.arch.mbarrier_wait(rbar, Int32(0))
        for m in cutlass.range_constexpr(self.npad):
            if (m >= m0) & (m < m1):
                acc = tR[m]
                for sl in cutlass.range_constexpr(KSP - 1):
                    acc = acc + sRecv[(sl * RM + (m - m0)) * 128 + tid]
                if n < self.N:
                    Y[m * self.ld_y + n] = acc.to(BFloat16)

    @cute.jit
    def push_reduce_v4(self, tR: cute.Tensor, Y: cute.Tensor, sT: cute.Tensor, sRecv: cute.Tensor, rbar: cute.Pointer,
                       mrows: Int32, ks: Int32, tid: Int32, tile: Int32, rt, Pmc: cute.Tensor):
        """Push-form split-K reduction with 16-byte pushes: the epilogue threads transpose their partial columns
        through sT (row-major, pstride words per row), then (row, 4-column chunk) items are pushed with st.async.v4
        to their owner (same receive layout as push_reduce) and the owner sums its rows chunk-wise."""
        KSP, RM, PS = self.ksplit, self.RM, self.pstride
        ET = 128                                                   # epilogue threads (warps 0-3)
        for m in cutlass.range_constexpr(self.npad):
            if m < mrows:
                sT[m * PS + tid] = tR[m]
        cute.arch.barrier(barrier_id=1, number_of_threads=ET)
        cute.arch.cluster_wait()                                   # every peer's rbar is initialized
        v4 = cute.make_rmem_tensor((4,), Float32)
        for q in cutlass.range_constexpr(KSP):
            if ks != q:
                m0q = (q * mrows) // KSP
                m1q = ((q + 1) * mrows) // KSP
                slot = ks if ks < q else ks - 1
                for e in cutlass.range(tid, (m1q - m0q) * 32, ET):
                    mr = e // 32
                    c4 = (e - mr * 32) * 4
                    cute.autovec_copy(cute.make_tensor((sT.iterator + ((m0q + mr) * PS + c4)).align(16),
                                                       cute.make_layout((4,))), v4)
                    st_async_v4(sRecv.iterator + ((slot * RM + mr) * 128 + c4), v4[0], v4[1], v4[2], v4[3], rbar,
                                Int32(q))
        m0 = (ks * mrows) // KSP
        m1 = ((ks + 1) * mrows) // KSP
        cute.arch.mbarrier_wait(rbar, Int32(0))
        w4 = cute.make_rmem_tensor((4,), Float32)
        for e in cutlass.range(tid, (m1 - m0) * 32, ET):
            mr = e // 32
            c4 = (e - mr * 32) * 4
            cute.autovec_copy(cute.make_tensor((sT.iterator + ((m0 + mr) * PS + c4)).align(16), cute.make_layout((4,))),
                              v4)
            for sl in cutlass.range_constexpr(KSP - 1):
                cute.autovec_copy(cute.make_tensor((sRecv.iterator + ((sl * RM + mr) * 128 + c4)).align(16),
                                                   cute.make_layout((4,))), w4)
                for k in cutlass.range_constexpr(4):
                    v4[k] = v4[k] + w4[k]
            n = tile * 128 + c4
            if cutlass.const_expr(self.prep is not None):
                self.prep.store(tile, m0 + mr, mr, c4, v4, Y, self.ld_y, rt)
            elif n < self.N:
                yv = cute.make_rmem_tensor((4,), BFloat16)
                for k in cutlass.range_constexpr(4):
                    yv[k] = v4[k].to(BFloat16)
                cute.autovec_copy(yv, cute.make_tensor((Y.iterator + ((m0 + mr) * self.ld_y + n)).align(8),
                                                       cute.make_layout((4,))))
                if cutlass.const_expr(self.mc_push):
                    mc = Pmc[0]
                    multimem_st_v2_addr(mc + Int64(2) * ((m0 + mr) * self.ld_y + n).to(Int64),
                                        sanitize_bf16x2(pack_bf16x2(v4[0], v4[1])),
                                        sanitize_bf16x2(pack_bf16x2(v4[2], v4[3])))
