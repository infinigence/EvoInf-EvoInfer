"""BF16 linear layers as one tcgen05 GEMM kernel ("swap AB": the weight is the 128-row MMA A operand, the
activation rows (M <= 256) are the MMA N side), TMA-fed, warp-specialized, with a cluster split-K whose partial tiles are reduced
through distributed shared memory (deterministic, no global atomics, BF16 output written directly).

    Y[m, n] = sum_k X[m, koff(n) + k] * W[n, k]      m < M (runtime), n < N, k < K

koff(n) = (n // (128 * group_tiles)) * 64 * group_kb lets one launch run a per-head batched GEMM whose heads are
consecutive groups of output tiles reading consecutive column blocks of X (w_kc / w_vc absorption); 0 for a plain
linear.  All tensors are flat views; layouts are fixed at construction (row strides ld_x / ld_y), M is a runtime scalar.
"""
from __future__ import annotations

import os

import cutlass
import cutlass.cute as cute
import cutlass.utils.blackwell_helpers as sm100_utils
from cutlass import BFloat16, Float8E4M3FN, Float32, Int32, Int64

WARP = 32
from cutlass.cute.nvgpu import cpasync, tcgen05

from .idx_common import dsmem_ld_f32, bulk_g2s, dsmem_ld_v4, l2_prefetch, st_async_v4

BK = 64                                  # K per pipeline stage (128 bytes of BF16: one 128B-swizzle atom)
A_EF = int(os.environ.get("GEMM_A_EF", "1"))
EVICT_FIRST = 0x12F0000000000000


def _a_policy():
    from cutlass import Int64
    return Int64(EVICT_FIRST) if A_EF else None
IKET = int(os.environ.get("GEMM_IKET", "0"))


@cute.jit
def _push(name: cutlass.Constexpr[str]):
    if cutlass.const_expr(IKET):
        cute.experimental.iket.range_push(name)


@cute.jit
def _pop():
    if cutlass.const_expr(IKET):
        cute.experimental.iket.range_pop()


ST_V2 = "st.global.v2.b32 [{$r0}], {{$r1}, {$r2}};"
MC_ST_V2 = "multimem.st.global.v2.f32 [{$r0}], {{$r1}, {$r2}};"
CVT_BF16X2 = "cvt.rn.bf16x2.f32 {$w0}, {$r1}, {$r0};"
FENCE_SYS = "fence.acq_rel.sys;"
MC_RED_REL = "multimem.red.release.sys.global.add.u32 [{$r0}], {$r1};"
LD_RLX_SYS = "ld.relaxed.sys.global.b32 {$w0}, [{$r0}];"
LD_ACQ_SYS = "ld.acquire.sys.global.b32 {$w0}, [{$r0}];"
FENCE_PROXY_ASYNC = "fence.proxy.async.global;"
FENCE_GPU = "fence.acq_rel.gpu;"
RED_REL_GPU = "red.release.gpu.global.add.s32 [{$r0}], {$r1};"


@cute.jit
def st_v2_b32(addr, a, b):
    cute.arch.inline_ptx(ST_V2, read_only_args=[addr, a, b])


@cute.jit
def mc_st_v2_b32(addr, a, b):
    cute.arch.inline_ptx(MC_ST_V2, read_only_args=[addr, a, b])


_UNZ = ("and.b32 lo, {0}, 0xFFFF;\nand.b32 hi, {0}, 0xFFFF0000;\nsetp.eq.b32 pl, lo, 0x8000;\n"
        "setp.eq.b32 ph, hi, 0x80000000;\nselp.b32 lo, 0, lo, pl;\nselp.b32 hi, 0, hi, ph;\nor.b32 {1}, lo, hi;\n")
MC_ST_V2_LAM = ("{\n.reg .b32 lo, hi, x, y;\n.reg .pred pl, ph;\n" + _UNZ.format("{$r1}", "x") + _UNZ.format("{$r2}", "y")
                + "multimem.st.global.v2.f32 [{$r0}], {x, y};\n}")


# four FP32 to a (peer) address with every -0.0 (0x80000000: the receiver's Lamport sentinel) stored as +0.0
ST_V4_F32_LAM = ("{\n.reg .b32 x0, x1, x2, x3;\n.reg .pred p0, p1, p2, p3;\n"
                 "mov.b32 x0, {$r1};\nmov.b32 x1, {$r2};\nmov.b32 x2, {$r3};\nmov.b32 x3, {$r4};\n"
                 "setp.eq.b32 p0, x0, 0x80000000;\nsetp.eq.b32 p1, x1, 0x80000000;\n"
                 "setp.eq.b32 p2, x2, 0x80000000;\nsetp.eq.b32 p3, x3, 0x80000000;\n"
                 "selp.b32 x0, 0, x0, p0;\nselp.b32 x1, 0, x1, p1;\nselp.b32 x2, 0, x2, p2;\nselp.b32 x3, 0, x3, p3;\n"
                 "st.global.v4.b32 [{$r0}], {x0, x1, x2, x3};\n}")


@cute.jit
def st_v4_f32_lam(addr, a, b, c, d):
    cute.arch.inline_ptx(ST_V4_F32_LAM, read_only_args=[addr, a, b, c, d])


@cute.jit
def mc_st_v2_b32_lam(addr, a, b):
    """mc_st_v2_b32 of four BF16 with every -0.0 (the receivers' Lamport sentinel) stored as +0.0."""
    cute.arch.inline_ptx(MC_ST_V2_LAM, read_only_args=[addr, a, b])


@cute.jit
def pack_bf16x2(lo: Float32, hi: Float32) -> Int32:
    """bf16(hi) << 16 | bf16(lo), round to nearest even (the .to(BFloat16) values, packed)."""
    return cute.arch.inline_ptx(CVT_BF16X2, write_only_types=[Int32], read_only_args=[lo, hi])


@cute.jit
def tp_handshake(tp, releaser):
    """The tensor-parallel GEMM's cross-rank handshake (TMA warp, after the PDL wait): the epoch target from the local
    counter at tp[0] (advanced by the predecessor grid); the releaser CTA raises this rank's flag on every rank (the
    predecessor's multimem stores -- this rank's rows of the all-gathered activations -- are complete: its grid
    completed); then every CTA waits for the four ranks' flags (tp[2] + 4 q) and orders the async-proxy (TMA) loads of
    the gathered rows after the acquire."""
    lane = cute.arch.lane_idx()
    if lane == 0:
        ep = cute.arch.inline_ptx(LD_RLX_SYS, write_only_types=[Int32], read_only_args=[tp[0]])
        if releaser:
            cute.arch.inline_ptx(FENCE_SYS)
            cute.arch.inline_ptx(MC_RED_REL, read_only_args=[tp[1], Int32(1)])
        for q in cutlass.range_constexpr(4):
            a = tp[2] + Int64(4 * q)
            v = cute.arch.inline_ptx(LD_RLX_SYS, write_only_types=[Int32], read_only_args=[a])
            while v < ep:
                v = cute.arch.inline_ptx(LD_RLX_SYS, write_only_types=[Int32], read_only_args=[a])
            cute.arch.inline_ptx(LD_ACQ_SYS, write_only_types=[Int32], read_only_args=[a])
    cute.arch.sync_warp()
    cute.arch.inline_ptx(FENCE_PROXY_ASYNC)


@cute.jit
def tp_wait_cum(tp):
    """tp_handshake's cumulative form (OinBcast(rel) released per CTA): lanes 0 .. 3 wait until this rank's copy of
    source rank q's arrival counter (tp[2] + 128 q) reaches the call's target (the local counter at tp[0], advanced by
    M per call by the predecessor grid; compared wrap-safe), then the async-proxy loads of the gathered rows are ordered
    after the acquires. No release here: every producer CTA's stores released themselves."""
    lane = cute.arch.lane_idx()
    if lane < 4:
        # lane q: source rank q's counter (tp[2] + 128 q: its own line)
        a = tp[2] + Int64(lane) * Int64(128)
        tgt = cute.arch.inline_ptx(LD_RLX_SYS, write_only_types=[Int32], read_only_args=[tp[0]])
        v = cute.arch.inline_ptx(LD_RLX_SYS, write_only_types=[Int32], read_only_args=[a])
        while v - tgt < Int32(0):
            v = cute.arch.inline_ptx(LD_RLX_SYS, write_only_types=[Int32], read_only_args=[a])
        cute.arch.inline_ptx(LD_ACQ_SYS, write_only_types=[Int32], read_only_args=[a])
    cute.arch.sync_warp()
    cute.arch.inline_ptx(FENCE_PROXY_ASYNC)


def tile_weights(W, tm=128):
    """A [N, K] weight as GemmSwapAB(wtiled=True, tm=tm) reads it: [ceil(N / tm), K / BK, tm, BK] contiguous, rows past
    N zero (a re-layout, same values)."""
    import torch
    N, K = W.shape
    nt = (N + tm - 1) // tm
    Wp = torch.zeros(nt * tm, K, dtype=W.dtype, device=W.device)
    Wp[:N] = W
    return Wp.view(nt, tm, K // BK, BK).permute(0, 2, 1, 3).contiguous()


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
                 group_tiles: int = 0, group_kb: int = 0, smem_budget: int = 224 * 1024, pf_bytes=(0, 0),
                 pf_rest: bool = False, push: bool = False, prep=None, b_prewait: bool = False, wtiled: bool = False,
                 max_stages: int = 16, msplit: int = 1, gsplit: bool = False, tm: int = 128, done_ctr: bool = False,
                 pdl: bool = True, late_trigger: bool = False, kb_stride: int = None, of128: bool = False):
        self.kb_stride = kb_stride
        self.pf_bytes = tuple(pf_bytes)          # L2 prefetch of the NEXT GEMMs' weights (pf0, pf1), spread over the grid
        # pdl False: a plain launch (the grid starts only once its predecessor completed: its CTAs do not sit on SMs
        # waiting, e.g. on a side stream beside kernels that need whole SMs)
        self.pdl = bool(pdl)
        self.late_trigger = bool(late_trigger)
        # msplit: the activation rows are split into msplit chunks of npad rows (grid y): CTA (tile, mc) computes rows
        # [mc npad, (mc + 1) npad) over the FULL K -- the canonical accumulation order (one accumulator, k-blocks in
        # order: bitwise the same as cuBLAS / the TGV GEMM), with more CTAs than ntiles (ksplit must be 1)
        self.msplit = int(msplit)
        assert self.msplit == 1 or ksplit == 1 or gsplit      # gsplit: the M chunks are the grid's z index
        # prep: front.PrepEpi -- the index query / gates / MLA query rope written by the split-K reduction's owner
        # stores (the Q-B | wq_b GEMM; push form v4 only); call_prep passes its tensors
        self.prep = prep
        # b_prewait: the activations were written >= 2 grids back, so the B tiles of the first stages stream before
        # the PDL wait too, and the MMA / epilogue warps only wait at the end (the grid still completes after its
        # predecessor, keeping the chain transitive)
        self.b_prewait = bool(b_prewait)
        # done_ctr (b_prewait only; call_ctr): the grid's dependents are launched at its start, and every CTA adds 1
        # to the counter Cnt[0] (release, gpu scope) once its output tile is stored -- so a dependent can consume
        # the output before this grid completes (which waits for the predecessor at its end)
        self.done_ctr = bool(done_ctr)
        assert not self.done_ctr or self.b_prewait
        assert not self.late_trigger or not self.b_prewait
        # wtiled: the weight is pre-tiled (tile_weights): [ceil(N / 128), K / 64, 128, 64] contiguous, so every TMA box
        # of A is one contiguous 16 KB piece of HBM (the plain [N, K] layout reads 128 rows x 128 B at a row stride)
        self.wtiled = bool(wtiled)
        # pf_rest: the TMA warp also L2-prefetches the A (weight) tiles of its k-blocks beyond the first stages before
        # the PDL wait (TMA prefetch of the same boxes), for a GEMM whose predecessor leaves HBM idle
        self.pf_rest = bool(pf_rest)
        self.gsplit = bool(gsplit) and ksplit > 1
        self.push = int(push) if (ksplit > 1 and not self.gsplit) else 0   # 2: v4 pushes (transposed); 0: pull form
        assert self.push in (0, 2)
        assert not self.gsplit or (prep is None and N % 4 == 0)
        assert prep is None or self.push == 2 or ksplit == 1
        # (the cluster / push split-K forms: <= 8 ranks; the global-memory form only needs its ksplit row slices to
        # fit the dead stages, checked below)
        assert K % BK == 0 and npad % 8 == 0 and 8 <= npad <= 256 and 1 <= ksplit <= (16 if self.gsplit else 8)
        self.N, self.K, self.ld_x, self.kx, self.ld_y, self.npad = N, K, ld_x, kx, ld_y, npad
        self.ksplit = ksplit
        # tm: weight rows per tile (the MMA M). 64 (tcgen05 M = 64: the accumulator in TMEM lanes 0..15 of each warp's
        # 32-lane quarter) doubles the CTAs of a full-K GEMM at the same canonical accumulation order; plain path only
        self.tm = int(tm)
        assert self.tm in (64, 128)
        self.of128 = bool(of128)
        assert not self.of128 or (self.tm == 64 and wtiled)
        assert self.tm == 128 or (ksplit == 1 and prep is None and group_tiles == 0)
        self.ntiles = (N + self.tm - 1) // self.tm
        self.kb_total = K // BK
        assert self.kb_total >= ksplit
        self.kb_stride = self.kb_total if self.kb_stride is None else int(self.kb_stride)
        assert self.kb_stride >= self.kb_total and (self.kb_stride == self.kb_total or wtiled)
        self.group_tiles, self.group_kb = group_tiles, group_kb
        self.mma_tiler = (self.tm, npad, BK)
        self.a_bytes = self.tm * BK * 2
        self.b_bytes = npad * BK * 2
        # FP32 partial [m][n] row stride (16-byte rows, conflict-free); gsplit: 128 (the tile as Part stores it)
        self.pstride = 128 if self.gsplit else 132
        self.RM = -(-npad // ksplit)                             # most rows of a tile one rank owns (push form)
        self.recv_words = (ksplit - 1) * self.RM * 128 if self.push else 4
        part = (self.recv_words * 4 if self.push else npad * self.pstride * 4) if (ksplit > 1 and not self.gsplit) else 0
        kb_max = -(-self.kb_total // ksplit)
        # prep: the owner rows' rope rows | gate weights (ksplit 1: all npad rows of the chunk)
        self.rope_words = (self.RM * 64 + self.RM) if prep is not None else 4
        part += self.rope_words * 4
        self.stages = max(2, min(max_stages, kb_max, (smem_budget - part) // (self.a_bytes + self.b_bytes)))
        if self.push == 2 or prep is not None or self.gsplit:    # the transpose buffer spans the dead sA | sB stages
            assert self.stages * (self.a_bytes + self.b_bytes) >= npad * self.pstride * 4
        if self.gsplit:                                          # the reduction's ksplit row slices of 128 columns
            assert self.stages * (self.a_bytes + self.b_bytes) >= ksplit * self.RM * 128 * 4
        self.part_words = npad * self.pstride if (ksplit > 1 and not self.push and not self.gsplit) else 4
        self.tmem_cols = _pow2_at_least(npad, 32)

    @cute.jit
    def __call__(self, W: cute.Tensor, X: cute.Tensor, Y: cute.Tensor, M: Int32, stream):
        self._launch(W, X, Y, W, W, M, stream)

    @cute.jit
    def call_pf(self, W: cute.Tensor, X: cute.Tensor, Y: cute.Tensor, P0: cute.Tensor, P1: cute.Tensor, M: Int32, stream):
        self._launch(W, X, Y, P0, P1, M, stream)

    @cute.jit
    def call_gs(self, W: cute.Tensor, X: cute.Tensor, Y: cute.Tensor, Part: cute.Tensor, Cnt: cute.Tensor, M: Int32,
                stream):
        self._launch(W, X, Y, Part, Cnt, M, stream)

    @cute.jit
    def call_ctr(self, W: cute.Tensor, X: cute.Tensor, Y: cute.Tensor, Cnt: cute.Tensor, M: Int32, stream):
        self._launch(W, X, Y, Cnt, Cnt, M, stream)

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
            TM = self.tm
            if cutlass.const_expr(self.of128):
                # 64-row tile t = (t % 2, t // 2): the half within the 128-row tile (TM * BK elements on), the
                # 128-row tile (kb_stride k-blocks of 128 x BK on); a k-block step moves 128 x BK elements
                mA = cute.make_tensor(W.iterator, cute.make_layout(
                    ((TM, (2, (self.ntiles + 1) // 2)), (BK, self.kb_total)),
                    stride=((BK, (TM * BK, self.kb_stride * 2 * TM * BK)), (1, 2 * TM * BK))))
            else:
                mA = cute.make_tensor(W.iterator, cute.make_layout(((TM, self.ntiles), (BK, self.kb_total)),
                                                                   stride=((BK, self.kb_stride * TM * BK), (1, TM * BK))))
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
        if cutlass.const_expr(self.ksplit > 1 and not self.gsplit):
            self.kernel(Y, P0, P1, M, tiled_mma, sA_layout, sB_layout, tma_atom_a, tma_tensor_a, tma_atom_b,
                        tma_tensor_b, X, rt[0], rt[1], rt[2], rt[3], rt[4], rt[5]).launch(
                grid=[self.ntiles, self.ksplit, 1], block=[self.THREADS, 1, 1], cluster=[1, self.ksplit, 1],
                stream=stream, use_pdl=True)
        else:
            self.kernel(Y, P0, P1, M, tiled_mma, sA_layout, sB_layout, tma_atom_a, tma_tensor_a, tma_atom_b,
                        tma_tensor_b, X, rt[0], rt[1], rt[2], rt[3], rt[4], rt[5]).launch(
                grid=[self.ntiles, self.ksplit if self.gsplit else self.msplit, self.msplit if self.gsplit else 1],
                block=[self.THREADS, 1, 1], stream=stream, use_pdl=self.pdl)

    @cute.kernel
    def kernel(self, Y: cute.Tensor, P0: cute.Tensor, P1: cute.Tensor, M: Int32, tiled_mma: cute.TiledMma,
               sA_layout: cute.ComposedLayout,
               sB_layout: cute.ComposedLayout, tma_atom_a: cute.CopyAtom, mA_tma: cute.Tensor,
               tma_atom_b: cute.CopyAtom, mB_tma: cute.Tensor, X: cute.Tensor, R0: cute.Tensor, R1: cute.Tensor,
               R2: cute.Tensor, R3: cute.Tensor, R4: cute.Tensor, R5: cute.Tensor):
        tid, _, _ = cute.arch.thread_idx()
        tile, ks, mz = cute.arch.block_idx()
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        self.body(Y, P0, P1, M, tiled_mma, sA_layout, sB_layout, tma_atom_a, mA_tma, tma_atom_b, mB_tma,
                  tid, tile, ks, warp, (R0, R1, R2, R3, R4, R5), mz)

    @cute.jit
    def body(self, Y: cute.Tensor, P0: cute.Tensor, P1: cute.Tensor, M: Int32, tiled_mma: cute.TiledMma,
             sA_layout: cute.ComposedLayout, sB_layout: cute.ComposedLayout, tma_atom_a: cute.CopyAtom,
             mA_tma: cute.Tensor, tma_atom_b: cute.CopyAtom, mB_tma: cute.Tensor, tid: Int32, tile: Int32, ks: Int32,
             warp: Int32, rt, mz: Int32 = Int32(0), tp=None):
        S = self.stages
        # this CTA's activation rows: chunk mc = the grid's y index under the M-split (ksplit 1), z under gsplit, else
        # all rows
        mc = Int32(0)
        if cutlass.const_expr(self.gsplit and self.msplit > 1):
            mc = mz
        if cutlass.const_expr(self.msplit > 1 and not self.gsplit):
            mc = ks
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
            sA: cute.struct.Align[cute.struct.MemRange[BFloat16, S * self.tm * BK], 1024]
            sB: cute.struct.Align[cute.struct.MemRange[BFloat16, S * self.npad * BK], 1024]

        smem = cutlass.utils.SmemAllocator()
        storage = smem.allocate(SharedStorage)
        full = storage.mbar.data_ptr()
        empty = storage.mbar.data_ptr() + S
        accf = storage.mbar.data_ptr() + 2 * S
        rbar = storage.mbar.data_ptr() + 2 * S + 1                # push form: the received partial rows
        sRecv = storage.sRecv.get_tensor(cute.make_layout((self.recv_words,)))
        m0r = mc * self.npad
        mleft = M - m0r
        mrows = mleft if mleft < self.npad else Int32(self.npad)
        sA = storage.sA.get_tensor(sA_layout.outer, swizzle=sA_layout.inner)
        sB = storage.sB.get_tensor(sB_layout.outer, swizzle=sB_layout.inner)
        sPart = storage.sPart.get_tensor(cute.make_layout((self.part_words,)))
        sRope = storage.sRope.get_tensor(cute.make_layout((self.rope_words,)))

        if tid == 0:
            for s in cutlass.range_constexpr(S):
                cute.arch.mbarrier_init(full + s, 1)
                cute.arch.mbarrier_init(empty + s, 1)
            cute.arch.mbarrier_init(accf, 1)
            if cutlass.const_expr(self.push or self.gsplit):
                cute.arch.mbarrier_init(rbar, 1)
            cute.arch.mbarrier_init_fence()                       # (cluster scope: the peers push onto rbar)
            if cutlass.const_expr(self.push):
                mine = ((ks + 1) * mrows) // self.ksplit - (ks * mrows) // self.ksplit
                cute.arch.mbarrier_arrive_and_expect_tx(rbar, (self.ksplit - 1) * mine * 128 * 4)
        if warp == 0:
            cute.arch.alloc_tmem(Int32(self.tmem_cols), storage.tmem_hold)
            cute.arch.relinquish_tmem_alloc_permit()
        cute.arch.barrier()
        if cutlass.const_expr(self.done_ctr):
            cute.arch.griddepcontrol_launch_dependents()          # the dependent polls Cnt (no data needed yet)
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
                cute.copy(tma_atom_a, tAgA[None, tile, kb0 + i], tAsA[None, i], tma_bar_ptr=full + i, cache_policy=_a_policy())
                if cutlass.const_expr(self.b_prewait):
                    cute.copy(tma_atom_b, tBgB[None, mc, koff + kb0 + i], tBsB[None, i], tma_bar_ptr=full + i)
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
                _push("t_pdl")
                cute.arch.griddepcontrol_wait()
                if cutlass.const_expr(not self.late_trigger):
                    cute.arch.griddepcontrol_launch_dependents()
                _pop()
                if cutlass.const_expr(tp is not None and not getattr(self, "ks_push", False)):
                    if cutlass.const_expr(getattr(self, "cum", False)):
                        tp_wait_cum(tp)
                    else:
                        tp_handshake(tp, (tile == 0) & (ks == 0))
                _push("t_pre_b")
                for i in cutlass.range(npre):
                    cute.copy(tma_atom_b, tBgB[None, mc, koff + kb0 + i], tBsB[None, i], tma_bar_ptr=full + i)
                _pop()
            for i in cutlass.range(npre, nkb):
                s = i % S
                ph = (i // S) & 1
                _push("t_empty")
                cute.arch.mbarrier_wait(empty + s, ph ^ 1)
                _pop()
                _push("t_issue")
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive_and_expect_tx(full + s, self.a_bytes + self.b_bytes)
                cute.copy(tma_atom_a, tAgA[None, tile, kb0 + i], tAsA[None, s], tma_bar_ptr=full + s, cache_policy=_a_policy())
                cute.copy(tma_atom_b, tBgB[None, mc, koff + kb0 + i], tBsB[None, s], tma_bar_ptr=full + s)
                _pop()
        elif cutlass.const_expr(not self.b_prewait):
            if cutlass.const_expr(self.prep is not None):
                if warp < 4:
                    # this rank's owner rows' rope rows and gate weights into shared memory before the PDL wait
                    # (positions, rope table: inputs; u: 2 grids back), under the mainloop -- read by the reduction's
                    # prep stores (after its epilogue barrier)
                    _push("e_stage")
                    self.prep.stage(sRope, self.RM, m0r + (ks * mrows) // self.ksplit,
                                    m0r + ((ks + 1) * mrows) // self.ksplit, tile, tid, rt)
                    _pop()
            cute.arch.griddepcontrol_wait()
            if cutlass.const_expr(not self.late_trigger):
                cute.arch.griddepcontrol_launch_dependents()
        if warp == 4:
            tCrA = tiled_mma.make_fragment_A(sA)
            tCrB = tiled_mma.make_fragment_B(sB)
            tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
            for i in cutlass.range(nkb):
                s = i % S
                ph = (i // S) & 1
                _push("m_full")
                cute.arch.mbarrier_wait(full + s, ph)
                _pop()
                _push("m_mma")
                for kk in cutlass.range_constexpr(BK // 16):
                    cute.gemm(tiled_mma, acc, tCrA[None, None, kk, s], tCrB[None, None, kk, s], acc)
                    tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                with cute.arch.elect_one():
                    tcgen05.commit(empty + s)
                _pop()
            with cute.arch.elect_one():
                tcgen05.commit(accf)
        elif warp < 4:
            _push("e_accf")
            cute.arch.mbarrier_wait(accf, 0)
            _pop()
            _push("e_epi")
            n = tile * 128 + tid
            if cutlass.const_expr(self.tm == 64):
                # thread tid reads TMEM lane tid: weight row 16 (tid // 32) + tid % 32 of the tile for tid % 32 < 16
                n = tile * 64 + (tid // 32) * 16 + tid % 32
                if tid % 32 >= 16:
                    n = Int32(self.N)
            if cutlass.const_expr(getattr(self, "kcq", False)):
                # the absorbed query's per-row |max| over this tile's 128 columns (BF16-rounded) -> sA scratch
                self.kcq_rowmax(tmem_ptr, mrows, tid, warp, cute.recast_ptr(storage.sA.data_ptr(), dtype=Float32))
            elif cutlass.const_expr(self.gsplit):
                sT = cute.make_tensor(cute.recast_ptr(storage.sA.data_ptr(), dtype=Float32),
                                      cute.make_layout((self.npad * self.pstride,)))
                _push("g_tmem")
                self.epi_chunks(tmem_ptr, mrows, tid, 3, Y, P0, n, (ks * self.ntiles + tile) * (M * 128) + m0r * 128)
                _pop()
                self.gsplit_reduce(Y, sT, P0, P1, rbar, M, mrows, ks, tid, tile, m0r, mc, tp)
            elif cutlass.const_expr(self.ksplit > 1 and self.push == 2):
                # the tile's pipeline stages are dead (accf: every MMA completed, no TMA load outstanding): transpose
                # the partial through them so a thread pushes / sums 4 consecutive columns
                sT = cute.make_tensor(cute.recast_ptr(storage.sA.data_ptr(), dtype=Float32),
                                      cute.make_layout((self.npad * self.pstride,)))
                self.epi_chunks(tmem_ptr, mrows, tid, 2, Y, sT, n)
                self.push_reduce_v4(Y, sT, sRecv, rbar, mrows, ks, tid, tile, (rt, sRope, self.RM))
            elif cutlass.const_expr(self.ksplit > 1):
                self.epi_chunks(tmem_ptr, mrows, tid, 1, Y, sPart, n)
            elif cutlass.const_expr(self.prep is not None):
                # ksplit 1 with the fused prep stores: the tile transposed through the dead stages, then row-wise
                sT = cute.make_tensor(cute.recast_ptr(storage.sA.data_ptr(), dtype=Float32),
                                      cute.make_layout((self.npad * self.pstride,)))
                _push("e_tmem")
                self.epi_chunks(tmem_ptr, mrows, tid, 2, Y, sT, n)
                _pop()
                _push("e_prep")
                self.rowwise_prep(Y, sT, mrows, m0r, tid, tile, (rt, sRope, self.RM))
                _pop()
            else:
                self.epi_chunks(tmem_ptr, mrows, tid, 0, Y, sPart, n, m0r)
            _pop()

        if cutlass.const_expr(self.ksplit > 1 and not self.push and not self.gsplit):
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

        if cutlass.const_expr(getattr(self, "kcq", False)):
            cute.arch.cluster_arrive()
            cute.arch.cluster_wait()                              # every tile of the head published its row maxima
            if warp < 4:
                self.kcq_quant(tmem_ptr, mrows, tid, tile, cute.recast_ptr(storage.sA.data_ptr(), dtype=Float32),
                               Y, P0)
            cute.arch.cluster_arrive()
            cute.arch.cluster_wait()                              # ... and read the peers' (their smem stays valid)
        cute.arch.barrier()
        if warp == 0:
            cute.arch.dealloc_tmem(tmem_ptr, Int32(self.tmem_cols))
        if cutlass.const_expr(self.done_ctr):
            if tid == 0:                                          # every thread's tile stores precede the barrier
                cute.arch.inline_ptx(FENCE_GPU)
                cute.arch.inline_ptx(RED_REL_GPU, read_only_args=[P0.iterator.toint(), Int32(1)])
        if cutlass.const_expr(self.b_prewait):
            cute.arch.griddepcontrol_wait()
            cute.arch.griddepcontrol_launch_dependents()
        if cutlass.const_expr(self.late_trigger):
            cute.arch.griddepcontrol_launch_dependents()

    @cute.jit
    def epi_chunks(self, tmem_ptr: cute.Pointer, mrows: Int32, tid: Int32, mode: cutlass.Constexpr[int], Y: cute.Tensor,
                   S: cute.Tensor, n: Int32, m0r: Int32 = Int32(0)):
        """The accumulator (thread = output column n of the tile, TMEM column = row m) read in chunks of CH rows so the
        epilogue holds CH values per thread: mode 0 -> BF16 rows of Y (ksplit 1), 1 -> the pull-form partial S[m, n]
        (row stride pstride), 2 -> the push-form transpose buffer (same layout), 3 -> the gsplit partial tile in
        global memory, S[m0r + m * 128 + tid] (coalesced 512-byte rows)."""
        CH = 32 if self.npad % 32 == 0 else (16 if self.npad % 16 == 0 else 8)    # (8: tm 64, npad 24 / 40 / ...)
        mch = sm100_utils.make_trivial_tiled_mma(BFloat16, cute.nvgpu.OperandMajorMode.K, cute.nvgpu.OperandMajorMode.K,
                                                 Float32, tcgen05.CtaGroup.ONE, (128, max(CH, 16)))
        acc_l = mch.get_slice(0).make_fragment_C(mch.partition_shape_C((128, max(CH, 16)))).layout
        if cutlass.const_expr(CH == 8):                           # the (128, 16) fragment's form, 8 columns
            acc_l = cute.make_layout(((128, 8), 1, 1), stride=((65536, 1), 0, 0))
        atom = cute.make_copy_atom(tcgen05.copy.Ld32x32bOp(tcgen05.copy.Repetition(CH)), Float32)
        for c in cutlass.range_constexpr(self.npad // CH):
            if c * CH < mrows:
                a = cute.make_tensor(tmem_ptr + c * CH, acc_l)
                thr = tcgen05.make_tmem_copy(atom, a).get_slice(tid)
                tR = cute.make_rmem_tensor(thr.partition_D(cute.make_identity_tensor(a.shape)).shape, Float32)
                cute.copy(thr, thr.partition_S(a), tR)
                cute.arch.fence_view_async_tmem_load()
                for i in cutlass.range_constexpr(CH):
                    m = c * CH + i
                    if m < mrows:
                        if cutlass.const_expr(mode == 0):
                            if n < self.N:
                                Y[(m0r + m) * self.ld_y + n] = tR[i].to(BFloat16)
                        elif cutlass.const_expr(mode == 3):
                            S[m0r + m * 128 + tid] = tR[i]
                        else:
                            S[m * self.pstride + tid] = tR[i]

    @cute.jit
    def rowwise_prep(self, Y: cute.Tensor, sT: cute.Tensor, mrows: Int32, m0r: Int32, tid: Int32, tile: Int32, prt):
        """ksplit 1 with prep: after the transpose, (row, 4-column chunk) items -- a warp = one row's 128 columns --
        through the prep stores (row index m0r + mr of the whole batch)."""
        PS = self.pstride
        ET = 128
        cute.arch.barrier(barrier_id=1, number_of_threads=ET)
        v4 = cute.make_rmem_tensor((4,), Float32)
        for e in cutlass.range(tid, mrows * 32, ET, unroll=4):
            mr = e // 32
            c4 = (e - mr * 32) * 4
            cute.autovec_copy(cute.make_tensor((sT.iterator + (mr * PS + c4)).align(16), cute.make_layout((4,))), v4)
            self.prep.store(tile, m0r + mr, mr, c4, v4, Y, self.ld_y, prt)

    @cute.jit
    def gsplit_reduce(self, Y: cute.Tensor, sT: cute.Tensor, Part: cute.Tensor, Cnt: cute.Tensor, rbar: cute.Pointer,
                      M: Int32, mrows: Int32, ks: Int32, tid: Int32, tile: Int32, m0r: Int32 = Int32(0),
                      mc: Int32 = Int32(0), tp=None):
        """Global split-K reduction (gsplit): the partial tile is in Part[ks, tile] (epi_chunks mode 3); one acq_rel
        arrival on the tile's counter after a CTA barrier (the CUTLASS semaphore pattern: the barrier orders the
        threads' stores before thread 0's release), a spin until every rank arrived, then this rank's row slice of
        all ksplit partials bulk-loaded into the dead stages (sT) and summed in rank order into BF16 Y."""
        KSP, RM = self.ksplit, self.RM
        ET = 128                                                   # epilogue threads (warps 0-3)
        n0 = tile * 128
        tsz = M * 128                                              # floats of one partial tile (M rows)
        v4 = cute.make_rmem_tensor((4,), Float32)
        cute.arch.barrier(barrier_id=1, number_of_threads=ET)    # every thread's partial stores precede the release
        _push("g_spin")
        m0 = (ks * mrows) // KSP
        m1 = ((ks + 1) * mrows) // KSP
        nb = (m1 - m0) * 512
        if tid == 0:
            c = cute.arch.atomic_add(Cnt.iterator + (tile * self.msplit + mc), Int32(1), sem="acq_rel", scope="gpu") + 1
            while c < KSP:
                c = cute.arch.load(Cnt.iterator + (tile * self.msplit + mc), Int32, sem="acquire", scope="gpu")
            cute.arch.fence_proxy("async.global")                # the acquired partials -> async-proxy reads
            cute.arch.fence_proxy("async.shared", space="cta")    # sT's generic accesses -> the bulk writes
            if nb > 0:
                cute.arch.mbarrier_arrive_and_expect_tx(rbar, KSP * nb)
                for j in cutlass.range_constexpr(KSP):
                    bulk_g2s((sT.iterator + j * RM * 128).toint(),
                             (Part.iterator + ((j * self.ntiles + tile) * tsz + (m0r + m0) * 128)).toint(), nb, rbar.toint())
        if nb > 0:
            cute.arch.mbarrier_wait(rbar, Int32(0))
        _pop()
        _push("g_sum")
        if nb > 0:
            yv = cute.make_rmem_tensor((4,), BFloat16)
            for e in cutlass.range(tid, (m1 - m0) * 32, ET):
                mr = e // 32
                c4 = (e - mr * 32) * 4
                a4 = cute.make_rmem_tensor((4,), Float32)
                cute.autovec_copy(cute.make_tensor((sT.iterator + e * 4).align(16), cute.make_layout((4,))), a4)
                for j in cutlass.range_constexpr(1, KSP):
                    cute.autovec_copy(cute.make_tensor((sT.iterator + (j * RM * 128 + e * 4)).align(16),
                                                       cute.make_layout((4,))), v4)
                    for k in cutlass.range_constexpr(4):
                        a4[k] = a4[k] + v4[k]
                if cutlass.const_expr(getattr(self, "ks_push", False)):
                    # K-split output (GemmKS): row t of the group's G Mr rows is member o = t // Mr's row mm = t % Mr;
                    # this rank's FP32 partial of it (the sum of its split-K partials over its K slice) goes to slot
                    # (l, mm) of member o's receive buffer (Lamport: -0.0 sent as +0.0), columns n0 + c4 ..
                    t = m0r + m0 + mr
                    o = t // tp[5]
                    mm = t - o * tp[5]
                    l = tp[4] % Int32(self.G)
                    q = tp[4] - l + o
                    base = tp[3]
                    if q == Int32(0):
                        base = tp[0]
                    if q == Int32(1):
                        base = tp[1]
                    if q == Int32(2):
                        base = tp[2]
                    st_v4_f32_lam(base + ((Int64(l) * Int64(self.KMAX) + Int64(mm)) * Int64(self.N) + Int64(n0 + c4))
                                  * Int64(4), a4[0], a4[1], a4[2], a4[3])
                elif cutlass.const_expr(tp is not None):
                    # tensor-parallel output: row t of the gathered rows, columns colbase + n, multimem.st'ed into every
                    # rank's attended buffer (row stride ld_y): every rank then holds every row's full attended output
                    if n0 + c4 < self.N:
                        t = m0r + m0 + mr
                        if cutlass.const_expr(getattr(self, "lam_out", False)):
                            mc_st_v2_b32_lam(tp[3] + (Int64(t) * Int64(self.ld_y) + Int64(tp[4] + n0 + c4)) * Int64(2),
                                             pack_bf16x2(a4[0], a4[1]), pack_bf16x2(a4[2], a4[3]))
                        else:
                            mc_st_v2_b32(tp[3] + (Int64(t) * Int64(self.ld_y) + Int64(tp[4] + n0 + c4)) * Int64(2),
                                         pack_bf16x2(a4[0], a4[1]), pack_bf16x2(a4[2], a4[3]))
                else:
                    for k in cutlass.range_constexpr(4):
                        yv[k] = a4[k].to(BFloat16)
                    if n0 + c4 < self.N:
                        cute.autovec_copy(yv, cute.make_tensor((Y.iterator + ((m0r + m0 + mr) * self.ld_y + n0 + c4)).align(8),
                                                               cute.make_layout((4,))))
        if tid == 0:
            # second round: the last rank done reading resets the counter (the next launch is >= 1 grid later)
            if cute.arch.atomic_add(Cnt.iterator + (tile * self.msplit + mc), Int32(1), sem="relaxed", scope="gpu") == 2 * KSP - 1:
                cute.arch.store(Cnt.iterator + (tile * self.msplit + mc), Int32(0), sem="relaxed", scope="gpu")
        _pop()

    @cute.jit
    def push_reduce_v4(self, Y: cute.Tensor, sT: cute.Tensor, sRecv: cute.Tensor, rbar: cute.Pointer,
                       mrows: Int32, ks: Int32, tid: Int32, tile: Int32, rt):
        """Push-form split-K reduction with 16-byte pushes: the epilogue threads transpose their partial columns
        through sT (row-major, pstride words per row), then (row, 4-column chunk) items are pushed with st.async.v4
        to their owner (same receive layout as push_reduce) and the owner sums its rows chunk-wise."""
        KSP, RM, PS = self.ksplit, self.RM, self.pstride
        ET = 128                                                   # epilogue threads (warps 0-3)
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


class GemmStreamK(GemmSwapAB):
    """Persistent stream-K variant of GemmSwapAB (plain BF16 output, ksplit 1, all M rows per CTA): G CTAs. The last
    NC output tiles must keep the canonical full-K order (one CTA each: CTA c < NC takes tile N_S + c); the first N_S
    tiles' k-blocks (N_S x KB units, tile-major) are split evenly over the other G - NC CTAs (>= KB units each, so a
    tile has <= 2 pieces). A CTA walks its pieces in order into two TMEM accumulators (a piece's epilogue overlaps the
    next piece's mainloop). A tile split between CTAs c and c + 1: c + 1's FIRST piece (the tile's last k-blocks) writes
    its FP32 partial (Part[tile, m, 128]) and a release flag (Cnt[tile] = 1); c's LAST piece (the tile's first
    k-blocks) spins for the flag, bulk-loads the partial into its dead stages and adds it (k order: deterministic),
    then resets the flag. call_gs(W, X, Y, Part, Cnt, M)."""

    def __init__(self, N: int, K: int, ld_x: int, kx: int, ld_y: int, npad: int, G: int, NC: int, smem_budget=224 * 1024,
                 wtiled: bool = True):
        super().__init__(N, K, ld_x, kx, ld_y, npad, 1, smem_budget=smem_budget, wtiled=wtiled)
        self.G, self.NC = int(G), int(NC)
        self.NS = self.ntiles - self.NC
        self.U = self.NS * self.kb_total
        # every split CTA's range is >= KB units (a tile has <= 2 pieces); a range of R units spans at most
        # ceil(R / KB) + 1 tiles: NP pieces per CTA (3 for one wave of 148 CTAs; more on a partition of the SMs)
        assert self.G - self.NC >= 1 and self.U // (self.G - self.NC) >= self.kb_total
        R = -(-self.U // (self.G - self.NC))
        self.NP = max(3, -(-R // self.kb_total) + 1)
        assert self.stages * (self.a_bytes + self.b_bytes) >= npad * 128 * 4    # the reducer's partial buffer
        self.tmem_cols = _pow2_at_least(2 * _pow2_at_least(npad, 32), 32)
        assert self.tmem_cols <= 512

    @cute.jit
    def _launch(self, W: cute.Tensor, X: cute.Tensor, Y: cute.Tensor, P0: cute.Tensor, P1: cute.Tensor, M: Int32, stream,
                rt=None):
        tiled_mma, sA_layout, sB_layout, tma_atom_a, tma_tensor_a, tma_atom_b, tma_tensor_b = self.setup(W, X, M)
        self.skernel(Y, P0, P1, M, tiled_mma, sA_layout, sB_layout, tma_atom_a, tma_tensor_a, tma_atom_b,
                     tma_tensor_b).launch(grid=[self.G, 1, 1], block=[self.THREADS, 1, 1], stream=stream, use_pdl=True)

    @cute.jit
    def piece(self, c: Int32, p: Int32):
        """Piece p of CTA c: (tile, first k-block, k-block count, kind) -- kind 0 a whole tile, 1 the writer (the
        tile's last k-blocks, the CTA's first piece), 2 the reducer (the tile's first k-blocks, the CTA's last piece);
        count 0 past the CTA's pieces."""
        KB = self.kb_total
        tile = Int32(0)
        k0 = Int32(0)
        nk = Int32(0)
        kind = Int32(0)
        if c < self.NC:
            if p == 0:
                tile = self.NS + c
                nk = Int32(KB)
        else:
            cs = c - self.NC
            gs = self.G - self.NC
            u0 = (cs * self.U) // gs
            u1 = ((cs + 1) * self.U) // gs
            t0 = u0 // KB
            # the piece starting points: u0, then every tile boundary after it
            first_end = (t0 + 1) * KB
            first_end = first_end if first_end < u1 else u1
            ps = u0 if p == 0 else (t0 + p) * KB
            pe = first_end if p == 0 else (t0 + p + 1) * KB
            pe = pe if pe < u1 else u1
            if ps < u1:
                tile = ps // KB
                k0 = ps - tile * KB
                nk = pe - ps
                if k0 > 0:
                    kind = Int32(1)
                elif nk < KB:
                    kind = Int32(2)
        return tile, k0, nk, kind

    @cute.kernel
    def skernel(self, Y: cute.Tensor, Part: cute.Tensor, Cnt: cute.Tensor, M: Int32, tiled_mma: cute.TiledMma,
                sA_layout: cute.ComposedLayout, sB_layout: cute.ComposedLayout, tma_atom_a: cute.CopyAtom,
                mA_tma: cute.Tensor, tma_atom_b: cute.CopyAtom, mB_tma: cute.Tensor):
        tid, _, _ = cute.arch.thread_idx()
        c, _, _ = cute.arch.block_idx()
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        S = self.stages
        NP = self.NP                                               # pieces per CTA
        acol = _pow2_at_least(self.npad, 32)

        @cute.struct
        class SharedStorage:
            mbar: cute.struct.MemRange[cutlass.Int64, 2 * S + 5]
            tmem_hold: Int32
            sA: cute.struct.Align[cute.struct.MemRange[BFloat16, S * 128 * BK], 1024]
            sB: cute.struct.Align[cute.struct.MemRange[BFloat16, S * self.npad * BK], 1024]

        smem = cutlass.utils.SmemAllocator()
        storage = smem.allocate(SharedStorage)
        full = storage.mbar.data_ptr()
        empty = storage.mbar.data_ptr() + S
        accf = storage.mbar.data_ptr() + 2 * S                    # [2] a TMEM accumulator holds a finished piece
        tfree = storage.mbar.data_ptr() + 2 * S + 2               # [2] the epilogue released it
        rbar = storage.mbar.data_ptr() + 2 * S + 4                # the reducer's bulk load
        mrows = M if M < self.npad else Int32(self.npad)
        sA = storage.sA.get_tensor(sA_layout.outer, swizzle=sA_layout.inner)
        sB = storage.sB.get_tensor(sB_layout.outer, swizzle=sB_layout.inner)
        if tid == 0:
            for s in cutlass.range_constexpr(S):
                cute.arch.mbarrier_init(full + s, 1)
                cute.arch.mbarrier_init(empty + s, 1)
            for b in cutlass.range_constexpr(2):
                cute.arch.mbarrier_init(accf + b, 1)
                cute.arch.mbarrier_init(tfree + b, 128)
            cute.arch.mbarrier_init(rbar, 1)
            cute.arch.mbarrier_init_fence()
        if warp == 0:
            cute.arch.alloc_tmem(Int32(self.tmem_cols), storage.tmem_hold)
            cute.arch.relinquish_tmem_alloc_permit()
        cute.arch.barrier()
        tmem_ptr = cute.arch.retrieve_tmem_ptr(Float32, alignment=16, ptr_to_buffer_holding_addr=storage.tmem_hold)
        thr_mma = tiled_mma.get_slice(0)
        acc_shape = tiled_mma.partition_shape_C(self.mma_tiler[:2])

        if warp == 5:
            gA = cute.local_tile(mA_tma, cute.select(self.mma_tiler, mode=[0, 2]), (None, None))
            tAsA, tAgA = cpasync.tma_partition(tma_atom_a, 0, cute.make_layout(1),
                                               cute.group_modes(sA, 0, 3), cute.group_modes(thr_mma.partition_A(gA), 0, 3))
            gB = cute.local_tile(mB_tma, cute.select(self.mma_tiler, mode=[1, 2]), (None, None))
            tBsB, tBgB = cpasync.tma_partition(tma_atom_b, 0, cute.make_layout(1),
                                               cute.group_modes(sB, 0, 3), cute.group_modes(thr_mma.partition_B(gB), 0, 3))
            # the first stages' weight tiles before the PDL wait (constant inputs), the activations after it
            t_, k_, n_, _ = self.piece(c, Int32(0))
            npre = n_ if n_ < S else Int32(S)
            for i in cutlass.range(npre):
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive_and_expect_tx(full + i, self.a_bytes + self.b_bytes)
                cute.copy(tma_atom_a, tAgA[None, t_, k_ + i], tAsA[None, i], tma_bar_ptr=full + i, cache_policy=_a_policy())
            cute.arch.griddepcontrol_wait()
            cute.arch.griddepcontrol_launch_dependents()
            for i in cutlass.range(npre):
                cute.copy(tma_atom_b, tBgB[None, 0, k_ + i], tBsB[None, i], tma_bar_ptr=full + i)
            it = Int32(0)
            for pp in cutlass.range(NP):
                tile, k0, nk, kind = self.piece(c, pp)
                for i in cutlass.range(nk):
                    if it >= npre:
                        s = it % S
                        _push("t_empty")
                        cute.arch.mbarrier_wait(empty + s, ((it // S) & 1) ^ 1)
                        _pop()
                        with cute.arch.elect_one():
                            cute.arch.mbarrier_arrive_and_expect_tx(full + s, self.a_bytes + self.b_bytes)
                        cute.copy(tma_atom_a, tAgA[None, tile, k0 + i], tAsA[None, s], tma_bar_ptr=full + s, cache_policy=_a_policy())
                        cute.copy(tma_atom_b, tBgB[None, 0, k0 + i], tBsB[None, s], tma_bar_ptr=full + s)
                    it = it + 1
        else:
            cute.arch.griddepcontrol_wait()
            cute.arch.griddepcontrol_launch_dependents()
        if warp == 4:
            tCrA = tiled_mma.make_fragment_A(sA)
            tCrB = tiled_mma.make_fragment_B(sB)
            it = Int32(0)
            for pp in cutlass.range(NP):
                tile, k0, nk, kind = self.piece(c, pp)
                if nk > 0:
                    if pp >= 2:
                        cute.arch.mbarrier_wait(tfree + (pp % 2), ((pp // 2) - 1) & 1)
                    acc = cute.make_tensor(tmem_ptr + (pp % 2) * acol, thr_mma.make_fragment_C(acc_shape).layout)
                    tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
                    for i in cutlass.range(nk):
                        s = it % S
                        _push("m_full")
                        cute.arch.mbarrier_wait(full + s, (it // S) & 1)
                        _pop()
                        for kk in cutlass.range_constexpr(BK // 16):
                            cute.gemm(tiled_mma, acc, tCrA[None, None, kk, s], tCrB[None, None, kk, s], acc)
                            tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                        with cute.arch.elect_one():
                            tcgen05.commit(empty + s)
                        it = it + 1
                    with cute.arch.elect_one():
                        tcgen05.commit(accf + (pp % 2))
        elif warp < 4:
            for pp in cutlass.range(NP):
                tile, k0, nk, kind = self.piece(c, pp)
                if nk > 0:
                    _push("e_accf")
                    cute.arch.mbarrier_wait(accf + (pp % 2), (pp // 2) & 1)
                    _pop()
                    _push("e_piece")
                    tp = tmem_ptr + (pp % 2) * acol
                    n = tile * 128 + tid
                    if kind == 0:
                        self.epi_rows(tp, mrows, tid, 0, Y, Part, n, Int32(0))
                    elif kind == 1:
                        # the writer: the partial, then (CTA barrier, thread 0) the release flag
                        self.epi_rows(tp, mrows, tid, 3, Y, Part, n, tile * (M * 128))
                        cute.arch.barrier(barrier_id=1, number_of_threads=128)
                        if tid == 0:
                            cute.arch.store(Cnt.iterator + tile, Int32(1), sem="release", scope="gpu")
                    else:
                        # the reducer (this CTA's last piece: the stages are dead)
                        sP = cute.make_tensor(cute.recast_ptr(storage.sA.data_ptr(), dtype=Float32),
                                              cute.make_layout((self.npad * 128,)))
                        _push("e_spin")
                        if tid == 0:
                            f = cute.arch.load(Cnt.iterator + tile, Int32, sem="acquire", scope="gpu")
                            while f == 0:
                                f = cute.arch.load(Cnt.iterator + tile, Int32, sem="acquire", scope="gpu")
                            cute.arch.fence_proxy("async.global")
                            cute.arch.mbarrier_arrive_and_expect_tx(rbar, mrows * 512)
                            bulk_g2s(sP.iterator.toint(), (Part.iterator + tile * (M * 128)).toint(), mrows * 512,
                                     rbar.toint())
                        cute.arch.mbarrier_wait(rbar, Int32(0))
                        _pop()
                        self.epi_rows(tp, mrows, tid, 4, Y, sP, n, Int32(0))
                        if tid == 0:
                            cute.arch.store(Cnt.iterator + tile, Int32(0), sem="relaxed", scope="gpu")
                    _pop()
                    cute.arch.mbarrier_arrive(tfree + (pp % 2))
        cute.arch.barrier()
        if warp == 0:
            cute.arch.dealloc_tmem(tmem_ptr, Int32(self.tmem_cols))

    @cute.jit
    def epi_rows(self, tmem_ptr: cute.Pointer, mrows: Int32, tid: Int32, mode: cutlass.Constexpr[int], Y: cute.Tensor,
                 S: cute.Tensor, n: Int32, base: Int32):
        """epi_chunks with a runtime chunk loop (one copy of the store code): mode 0 -> BF16 Y[m, n]; 3 -> the FP32
        partial S[base + m * 128 + tid]; 4 -> the reducer: BF16(acc[m] + S[m * 128 + tid]) (this piece first)."""
        CH = 32 if self.npad % 32 == 0 else 16
        mch = sm100_utils.make_trivial_tiled_mma(BFloat16, cute.nvgpu.OperandMajorMode.K, cute.nvgpu.OperandMajorMode.K,
                                                 Float32, tcgen05.CtaGroup.ONE, (128, CH))
        acc_l = mch.get_slice(0).make_fragment_C(mch.partition_shape_C((128, CH))).layout
        atom = cute.make_copy_atom(tcgen05.copy.Ld32x32bOp(tcgen05.copy.Repetition(CH)), Float32)
        for cc in cutlass.range((mrows + CH - 1) // CH):
            a = cute.make_tensor(tmem_ptr + cc * CH, acc_l)
            thr = tcgen05.make_tmem_copy(atom, a).get_slice(tid)
            tR = cute.make_rmem_tensor(thr.partition_D(cute.make_identity_tensor(a.shape)).shape, Float32)
            cute.copy(thr, thr.partition_S(a), tR)
            cute.arch.fence_view_async_tmem_load()
            for i in cutlass.range_constexpr(CH):
                m = cc * CH + i
                if m < mrows:
                    if cutlass.const_expr(mode == 0):
                        if n < self.N:
                            Y[m * self.ld_y + n] = tR[i].to(BFloat16)
                    elif cutlass.const_expr(mode == 3):
                        S[base + m * 128 + tid] = tR[i]
                    else:
                        if n < self.N:
                            Y[m * self.ld_y + n] = (tR[i] + S[m * 128 + tid]).to(BFloat16)


class Gemm2Cta(GemmSwapAB):
    """The gsplit GemmSwapAB with the 2-CTA MMA (tcgen05 cta_group::2): a cluster of 2 CTAs computes 2 adjacent output
    tiles (256 weight rows) of one split-K rank, each CTA holding its own 128-row weight tile and HALF the activation
    rows of each k-block (npad / 2): per CTA 16 KB + npad x 64 B per k-block instead of 16 KB + npad x 128 B (1.5x
    fewer bytes ingested per SM at npad 240, and more stages). The leader (even) CTA issues the MMAs, reading both
    CTAs' shared memory; its commits arrive on both CTAs' empty / accumulator barriers; each CTA's TMEM holds its own
    tile's accumulator, so the epilogue and the global split-K reduction are GemmSwapAB's, per CTA. Every output
    element's k-order is the same as the 1-CTA kernel's (bitwise equal)."""

    def __init__(self, N: int, K: int, ld_x: int, kx: int, ld_y: int, npad: int, ksplit: int,
                 smem_budget: int = 224 * 1024, max_stages: int = 16, kb_stride: int = None):
        super().__init__(N, K, ld_x, kx, ld_y, npad, ksplit, wtiled=True, gsplit=True, smem_budget=smem_budget,
                         max_stages=max_stages, kb_stride=kb_stride)
        assert self.ntiles % 2 == 0 and npad % 16 == 0
        self.b_bytes = (npad // 2) * BK * 2                     # this CTA's half of the activation tile
        kb_max = -(-self.kb_total // ksplit)
        self.stages = max(2, min(max_stages, kb_max, smem_budget // (self.a_bytes + self.b_bytes)))
        assert self.stages * (self.a_bytes + self.b_bytes) >= ksplit * self.RM * 128 * 4   # the reduction's slices
        assert self.stages * (self.a_bytes + self.b_bytes) >= npad * self.pstride * 4

    def tiled_mma2(self):
        return sm100_utils.make_trivial_tiled_mma(BFloat16, cute.nvgpu.OperandMajorMode.K, cute.nvgpu.OperandMajorMode.K,
                                                  Float32, tcgen05.CtaGroup.TWO, (256, self.npad))

    @cute.jit
    def _launch(self, W: cute.Tensor, X: cute.Tensor, Y: cute.Tensor, P0: cute.Tensor, P1: cute.Tensor, M: Int32, stream,
                rt=None):
        tiled_mma = self.tiled_mma2()
        tiler = (256, self.npad, BK)
        sA_layout = sm100_utils.make_smem_layout_a(tiled_mma, tiler, BFloat16, self.stages)
        sB_layout = sm100_utils.make_smem_layout_b(tiled_mma, tiler, BFloat16, self.stages)
        cl = cute.tiled_divide(cute.make_layout((2, 1, 1)), (tiled_mma.thr_id.shape,))
        mA = cute.make_tensor(W.iterator, cute.make_layout(((128, self.ntiles), (BK, self.kb_total)),
                                                           stride=((BK, self.kb_stride * 128 * BK), (1, 128 * BK))))
        mB = cute.make_tensor(X.iterator, cute.make_layout((M, self.kx), stride=(self.ld_x, 1)))
        op_a = sm100_utils.cluster_shape_to_tma_atom_A((2, 1, 1), tiled_mma.thr_id)
        op_b = sm100_utils.cluster_shape_to_tma_atom_B((2, 1, 1), tiled_mma.thr_id)
        tma_atom_a, tma_tensor_a = cute.nvgpu.make_tiled_tma_atom_A(
            op_a, mA, cute.select(sA_layout, mode=[0, 1, 2]), tiler, tiled_mma, cl.shape)
        tma_atom_b, tma_tensor_b = cute.nvgpu.make_tiled_tma_atom_B(
            op_b, mB, cute.select(sB_layout, mode=[0, 1, 2]), tiler, tiled_mma, cl.shape)
        self.kernel2(Y, P0, P1, M, tiled_mma, sA_layout, sB_layout, tma_atom_a, tma_tensor_a, tma_atom_b,
                     tma_tensor_b).launch(grid=[self.ntiles, self.ksplit, 1], block=[self.THREADS, 1, 1],
                                          cluster=[2, 1, 1], stream=stream, use_pdl=True)

    @cute.kernel
    def kernel2(self, Y: cute.Tensor, Part: cute.Tensor, Cnt: cute.Tensor, M: Int32, tiled_mma: cute.TiledMma,
                sA_layout: cute.ComposedLayout, sB_layout: cute.ComposedLayout, tma_atom_a: cute.CopyAtom,
                mA_tma: cute.Tensor, tma_atom_b: cute.CopyAtom, mB_tma: cute.Tensor):
        self.body2(Y, Part, Cnt, M, tiled_mma, sA_layout, sB_layout, tma_atom_a, mA_tma, tma_atom_b, mB_tma)

    @cute.jit
    def body2(self, Y: cute.Tensor, Part: cute.Tensor, Cnt: cute.Tensor, M: Int32, tiled_mma: cute.TiledMma,
              sA_layout: cute.ComposedLayout, sB_layout: cute.ComposedLayout, tma_atom_a: cute.CopyAtom,
              mA_tma: cute.Tensor, tma_atom_b: cute.CopyAtom, mB_tma: cute.Tensor, tp=None):
        tid, _, _ = cute.arch.thread_idx()
        tile, ks, _ = cute.arch.block_idx()
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        S = self.stages
        v = tile % 2                                             # this CTA's half of the MMA tile (0: the leader)
        mt = tile // 2                                           # the 256-row MMA tile
        kb0 = (ks * self.kb_total) // self.ksplit
        kb1 = ((ks + 1) * self.kb_total) // self.ksplit
        nkb = kb1 - kb0

        @cute.struct
        class SharedStorage:
            mbar: cute.struct.MemRange[cutlass.Int64, 2 * S + 3]
            tmem_hold: Int32
            sA: cute.struct.Align[cute.struct.MemRange[BFloat16, S * 128 * BK], 1024]
            sB: cute.struct.Align[cute.struct.MemRange[BFloat16, S * (self.npad // 2) * BK], 1024]

        smem = cutlass.utils.SmemAllocator()
        storage = smem.allocate(SharedStorage)
        full = storage.mbar.data_ptr()
        empty = storage.mbar.data_ptr() + S
        accf = storage.mbar.data_ptr() + 2 * S
        rbar = storage.mbar.data_ptr() + 2 * S + 1                # the reduction's bulk loads
        dmbar = storage.mbar.data_ptr() + 2 * S + 2               # the 2-CTA TMEM dealloc handshake
        mrows = M if M < self.npad else Int32(self.npad)
        sA = storage.sA.get_tensor(sA_layout.outer, swizzle=sA_layout.inner)
        sB = storage.sB.get_tensor(sB_layout.outer, swizzle=sB_layout.inner)
        tx = 2 * (self.a_bytes + self.b_bytes)                    # both CTAs' bytes arrive on the leader's barrier
        both = Int32(3)                                           # multicast mask: CTAs 0 and 1 of the cluster

        if tid == 0:
            for st in cutlass.range_constexpr(S):
                cute.arch.mbarrier_init(full + st, 1)
                cute.arch.mbarrier_init(empty + st, 1)
            cute.arch.mbarrier_init(accf, 1)
            cute.arch.mbarrier_init(rbar, 1)
            cute.arch.mbarrier_init(dmbar, WARP)
            cute.arch.mbarrier_init_fence()
        if warp == 0:
            cute.arch.alloc_tmem(Int32(self.tmem_cols), storage.tmem_hold, is_two_cta=True)
            cute.arch.relinquish_tmem_alloc_permit(is_two_cta=True)
        cute.arch.barrier()
        cute.arch.cluster_arrive_relaxed()                       # this CTA's barriers are initialized
        tmem_ptr = cute.arch.retrieve_tmem_ptr(Float32, alignment=16, ptr_to_buffer_holding_addr=storage.tmem_hold)
        thr_mma = tiled_mma.get_slice(v)
        acc_shape = tiled_mma.partition_shape_C((256, self.npad))
        acc = cute.make_tensor(tmem_ptr, thr_mma.make_fragment_C(acc_shape).layout)
        cute.arch.cluster_wait()                                 # ... and the peer's

        if warp == 5:
            gA = cute.local_tile(mA_tma, (256, BK), (None, None))
            tAsA, tAgA = cpasync.tma_partition(tma_atom_a, 0, cute.make_layout(1), cute.group_modes(sA, 0, 3),
                                               cute.group_modes(thr_mma.partition_A(gA), 0, 3))
            gB = cute.local_tile(mB_tma, (self.npad, BK), (None, None))
            tBsB, tBgB = cpasync.tma_partition(tma_atom_b, 0, cute.make_layout(1), cute.group_modes(sB, 0, 3),
                                               cute.group_modes(thr_mma.partition_B(gB), 0, 3))
            # the first stages' weight halves before the PDL wait (constant inputs), the activation halves after it
            npre = nkb if nkb < S else Int32(S)
            for i in cutlass.range(npre):
                if v == 0:
                    with cute.arch.elect_one():
                        cute.arch.mbarrier_arrive_and_expect_tx(full + i, tx)
                cute.copy(tma_atom_a, tAgA[None, mt, kb0 + i], tAsA[None, i], tma_bar_ptr=full + i, cache_policy=_a_policy())
            cute.arch.griddepcontrol_wait()
            cute.arch.griddepcontrol_launch_dependents()
            for i in cutlass.range(npre):
                cute.copy(tma_atom_b, tBgB[None, 0, kb0 + i], tBsB[None, i], tma_bar_ptr=full + i)
            for i in cutlass.range(npre, nkb):
                st = i % S
                cute.arch.mbarrier_wait(empty + st, ((i // S) & 1) ^ 1)
                if v == 0:
                    with cute.arch.elect_one():
                        cute.arch.mbarrier_arrive_and_expect_tx(full + st, tx)
                cute.copy(tma_atom_a, tAgA[None, mt, kb0 + i], tAsA[None, st], tma_bar_ptr=full + st, cache_policy=_a_policy())
                cute.copy(tma_atom_b, tBgB[None, 0, kb0 + i], tBsB[None, st], tma_bar_ptr=full + st)
        else:
            cute.arch.griddepcontrol_wait()
            cute.arch.griddepcontrol_launch_dependents()
        if warp == 4:
            if v == 0:
                tCrA = tiled_mma.make_fragment_A(sA)
                tCrB = tiled_mma.make_fragment_B(sB)
                tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
                for i in cutlass.range(nkb):
                    st = i % S
                    cute.arch.mbarrier_wait(full + st, (i // S) & 1)
                    for kk in cutlass.range_constexpr(BK // 16):
                        cute.gemm(tiled_mma, acc, tCrA[None, None, kk, st], tCrB[None, None, kk, st], acc)
                        tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                    with cute.arch.elect_one():
                        tcgen05.commit(empty + st, both, tcgen05.CtaGroup.TWO)    # both CTAs' stage st is consumed
                with cute.arch.elect_one():
                    tcgen05.commit(accf, both, tcgen05.CtaGroup.TWO)              # both CTAs' accumulators are done
        elif warp < 4:
            cute.arch.mbarrier_wait(accf, 0)
            sT = cute.make_tensor(cute.recast_ptr(storage.sA.data_ptr(), dtype=Float32),
                                  cute.make_layout((self.npad * self.pstride,)))
            n = tile * 128 + tid
            self.epi_chunks(tmem_ptr, mrows, tid, 3, Y, Part, n, (ks * self.ntiles + tile) * (M * 128))
            # (the barrier, the tile counter's acq_rel arrival and the spin are gsplit_reduce's)
            self.gsplit_reduce(Y, sT, Part, Cnt, rbar, M, mrows, ks, tid, tile, Int32(0), Int32(0), tp)

        cute.arch.barrier()
        # no CTA exits (or frees its TMEM) while its peer may still use it / signal its barriers
        cute.arch.cluster_arrive()
        cute.arch.cluster_wait()
        if warp == 0:
            cute.arch.mbarrier_arrive(dmbar, (tile % 2) ^ 1)
            cute.arch.mbarrier_wait(dmbar, 0)
            cute.arch.dealloc_tmem(tmem_ptr, Int32(self.tmem_cols), is_two_cta=True)


class GemmTP(GemmSwapAB):
    """The gsplit GemmSwapAB as a tensor-parallel GEMM across the four ranks (the o_proj of small batches): rank q
    computes its N = 12 x 128 output columns (W: the tiled weight from tile 12 q on) for all the ranks' rows (X: the
    all-gathered activations, rank r's Mr rows at [r Mr, (r + 1) Mr)). Before its first activation load every CTA's
    producer takes part in tp_handshake (the gathered rows have landed on this rank); the split-K reduction stores
    each BF16 row slice into every rank's attended buffer (multimem.st, columns colbase + n of a row of ld_y).
    call_tp(W, X, Part, Cnt, ctr_addr, f_rel, f_wait, y_mc, colbase, M)."""

    def __init__(self, N: int, K: int, ld_x: int, kx: int, ld_y: int, npad: int, ksplit: int,
                 smem_budget: int = 224 * 1024, lam_out: bool = False, cum: bool = False):
        super().__init__(N, K, ld_x, kx, ld_y, npad, ksplit, wtiled=True, gsplit=True, smem_budget=smem_budget)
        assert self.gsplit and self.msplit == 1
        self.lam_out = bool(lam_out)    # the row slices' receivers are Lamport (every -0.0 stored as +0.0)
        self.cum = bool(cum)            # the o_in hand-off by OinBcast(rel)'s cumulative counter (tp_wait_cum)

    @cute.jit
    def call_tp(self, W: cute.Tensor, X: cute.Tensor, Part: cute.Tensor, Cnt: cute.Tensor, ctr: Int64, f_rel: Int64,
                f_wait: Int64, y_mc: Int64, colbase: Int32, M: Int32, stream):
        tiled_mma, sA_layout, sB_layout, tma_atom_a, tma_tensor_a, tma_atom_b, tma_tensor_b = self.setup(W, X, M)
        self.ktp(Part, Cnt, ctr, f_rel, f_wait, y_mc, colbase, M, tiled_mma, sA_layout, sB_layout,
                 tma_atom_a, tma_tensor_a, tma_atom_b, tma_tensor_b, X).launch(
            grid=[self.ntiles, self.ksplit, 1], block=[self.THREADS, 1, 1], stream=stream, use_pdl=True)

    @cute.kernel
    def ktp(self, Part: cute.Tensor, Cnt: cute.Tensor, ctr: Int64, f_rel: Int64, f_wait: Int64, y_mc: Int64,
            colbase: Int32, M: Int32, tiled_mma: cute.TiledMma,
            sA_layout: cute.ComposedLayout, sB_layout: cute.ComposedLayout, tma_atom_a: cute.CopyAtom,
            mA_tma: cute.Tensor, tma_atom_b: cute.CopyAtom, mB_tma: cute.Tensor, X: cute.Tensor):
        tid, _, _ = cute.arch.thread_idx()
        tile, ks, _ = cute.arch.block_idx()
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        self.body(Part, Part, Cnt, M, tiled_mma, sA_layout, sB_layout, tma_atom_a, mA_tma, tma_atom_b, mB_tma,
                  tid, tile, ks, warp, (X, X, X, X, X, X), Int32(0), tp=(ctr, f_rel, f_wait, y_mc, colbase))


class GemmKS(GemmSwapAB):
    """The gsplit GemmSwapAB as the o_proj split over its K (the heads) within a group of G ranks (the mid widths):
    rank r = g0 + l computes, over its K slice l (W: the tiled copy of o_proj columns [K l, K (l + 1)), X: the group's
    G Mr gathered o_in slices, member o's rows at [o Mr, (o + 1) Mr)), its FP32 partial of all G Mr rows; the split-K
    reduction pushes each row's 128-column FP32 slice into slot (l, row % Mr) of member row // Mr's receive buffer
    (Lamport, [G][KMAX][N] FP32, all -0.0 at rest). call_ks(W, X, Part, Cnt, rk0, rk1, rk2, rk3, rank, Mr, M).
    kb_stride: W is the slice read in place from the whole tiled o_proj (its pointer at the slice's first k-block of
    tile 0; a tile's k-blocks kb_stride = 16384 / BK apart)."""

    def __init__(self, N: int, K: int, npad: int, ksplit: int, G: int, kmax: int, smem_budget: int = 224 * 1024,
                 kb_stride: int = None):
        super().__init__(N, K, K, K, N, npad, ksplit, wtiled=True, gsplit=True, smem_budget=smem_budget,
                         kb_stride=kb_stride)
        assert self.gsplit and self.msplit == 1 and N % 128 == 0
        self.ks_push = True
        self.G = int(G)
        self.KMAX = int(kmax)

    @cute.jit
    def call_ks(self, W: cute.Tensor, X: cute.Tensor, Part: cute.Tensor, Cnt: cute.Tensor, rk0: Int64, rk1: Int64,
                rk2: Int64, rk3: Int64, rank: Int32, Mr: Int32, M: Int32, stream):
        tiled_mma, sA_layout, sB_layout, tma_atom_a, tma_tensor_a, tma_atom_b, tma_tensor_b = self.setup(W, X, M)
        self.kks(Part, Cnt, rk0, rk1, rk2, rk3, rank, Mr, M, tiled_mma, sA_layout, sB_layout,
                 tma_atom_a, tma_tensor_a, tma_atom_b, tma_tensor_b, X).launch(
            grid=[self.ntiles, self.ksplit, 1], block=[self.THREADS, 1, 1], stream=stream, use_pdl=True)

    @cute.kernel
    def kks(self, Part: cute.Tensor, Cnt: cute.Tensor, rk0: Int64, rk1: Int64, rk2: Int64, rk3: Int64, rank: Int32,
            Mr: Int32, M: Int32, tiled_mma: cute.TiledMma,
            sA_layout: cute.ComposedLayout, sB_layout: cute.ComposedLayout, tma_atom_a: cute.CopyAtom,
            mA_tma: cute.Tensor, tma_atom_b: cute.CopyAtom, mB_tma: cute.Tensor, X: cute.Tensor):
        tid, _, _ = cute.arch.thread_idx()
        tile, ks, _ = cute.arch.block_idx()
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        self.body(Part, Part, Cnt, M, tiled_mma, sA_layout, sB_layout, tma_atom_a, mA_tma, tma_atom_b, mB_tma,
                  tid, tile, ks, warp, (X, X, X, X, X, X), Int32(0), tp=(rk0, rk1, rk2, rk3, rank, Mr))


class GemmKcQ(GemmSwapAB):
    """The w_kc absorption GEMM fused with the MLA query's quantization (QQuantKernel's arithmetic, bitwise): the
    b_prewait GemmSwapAB of qabs[m, h, :512] = q_nope[m, h] @ w_kc[h] (tile t = head t // 4, dims 128 (t % 4) ..),
    launched in clusters of the 4 tiles of a head. Each tile's epilogue takes the per-row max of |bf16(acc)| over its
    128 columns (warp redux, then the 4 warps through shared memory), the cluster exchanges them through DSMEM, and
    every tile quantizes its BF16 values with the head's scale qs = amax / 448 (1 if all zero): q8 = E4M3(x / qs);
    the head's first tile writes qcq[m, h] = qs * softmax_scale * log2(e), qcq[m, 64 + h] = 1 / qs. The BF16 qabs
    itself is never stored. call_kcq(W, X, Q8, QCQ, M); its dependents launch at its start (the MLA's CTAs take the SMs
    as this grid's leave), its PDL wait is at its end (b_prewait)."""

    def __init__(self, npad: int, softmax_scale: float, ld_x: int, kx: int, smem_budget: int = 100 * 1024,
                 prewait: bool = True):
        # prewait False: the weights stream before the PDL wait, q_b after it (the short path: the predecessor
        # QPrepSel launches this grid at its start, under the Q-B GEMM)
        super().__init__(64 * 512, 192, ld_x, kx, 64 * 512, npad, 1, group_tiles=4, group_kb=4, push=2, wtiled=True,
                         b_prewait=bool(prewait), smem_budget=smem_budget)
        self.kcq = True
        self.c2 = float(softmax_scale) * 1.4426950408889634
        self.NP = (npad + 31) // 32 * 32
        assert self.stages * self.a_bytes >= 6 * self.NP * 4      # the scratch (4 warps' maxima | max | 1 / qs | qs)

    @cute.jit
    def call_kcq(self, W: cute.Tensor, X: cute.Tensor, Q8: cute.Tensor, QCQ: cute.Tensor, M: Int32, stream):
        tiled_mma, sA_layout, sB_layout, tma_atom_a, tma_tensor_a, tma_atom_b, tma_tensor_b = self.setup(W, X, M)
        self.kcq_kernel(Q8, QCQ, M, tiled_mma, sA_layout, sB_layout, tma_atom_a, tma_tensor_a, tma_atom_b,
                        tma_tensor_b, X).launch(grid=[self.ntiles, 1, 1], block=[self.THREADS, 1, 1],
                                                cluster=[4, 1, 1], stream=stream, use_pdl=True)

    @cute.kernel
    def kcq_kernel(self, Q8: cute.Tensor, QCQ: cute.Tensor, M: Int32, tiled_mma: cute.TiledMma,
                   sA_layout: cute.ComposedLayout, sB_layout: cute.ComposedLayout, tma_atom_a: cute.CopyAtom,
                   mA_tma: cute.Tensor, tma_atom_b: cute.CopyAtom, mB_tma: cute.Tensor, X: cute.Tensor):
        tid, _, _ = cute.arch.thread_idx()
        tile, _, _ = cute.arch.block_idx()
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        cute.arch.griddepcontrol_launch_dependents()
        self.body(Q8, QCQ, QCQ, M, tiled_mma, sA_layout, sB_layout, tma_atom_a, mA_tma, tma_atom_b, mB_tma,
                  tid, tile, Int32(0), warp, (X, X, X, X, X, X), Int32(0))

    @cute.jit
    def kcq_rowmax(self, tmem_ptr: cute.Pointer, mrows: Int32, tid: Int32, warp: Int32, scr: cute.Pointer):
        """Phase A: scr[w * NP + m] = max over warp w's 32 columns of |bf16(acc[m])|; then scr[4 NP + m] = the CTA's."""
        NP = self.NP
        S = cute.make_tensor(scr, cute.make_layout((6 * NP,)))
        CH = 32 if self.npad % 32 == 0 else 16
        mch = sm100_utils.make_trivial_tiled_mma(BFloat16, cute.nvgpu.OperandMajorMode.K,
                                                 cute.nvgpu.OperandMajorMode.K, Float32, tcgen05.CtaGroup.ONE, (128, CH))
        acc_l = mch.get_slice(0).make_fragment_C(mch.partition_shape_C((128, CH))).layout
        atom = cute.make_copy_atom(tcgen05.copy.Ld32x32bOp(tcgen05.copy.Repetition(CH)), Float32)
        lane = tid % 32
        for c in cutlass.range_constexpr(self.npad // CH):
            if c * CH < mrows:
                a = cute.make_tensor(tmem_ptr + c * CH, acc_l)
                thr = tcgen05.make_tmem_copy(atom, a).get_slice(tid)
                tR = cute.make_rmem_tensor(thr.partition_D(cute.make_identity_tensor(a.shape)).shape, Float32)
                cute.copy(thr, thr.partition_S(a), tR)
                cute.arch.fence_view_async_tmem_load()
                for i in cutlass.range_constexpr(CH):
                    am = cute.math.absf(tR[i].to(BFloat16).to(Float32))
                    am = cute.arch.warp_redux_sync(am, "fmax")
                    if lane == 0:
                        S[warp * NP + c * CH + i] = am
        cute.arch.barrier(barrier_id=1, number_of_threads=128)
        if tid < mrows:
            r = cute.arch.fmax(cute.arch.fmax(S[tid], S[NP + tid]), cute.arch.fmax(S[2 * NP + tid], S[3 * NP + tid]))
            S[4 * NP + tid] = r

    @cute.jit
    def kcq_quant(self, tmem_ptr: cute.Pointer, mrows: Int32, tid: Int32, tile: Int32, scr: cute.Pointer,
                  Q8: cute.Tensor, QCQ: cute.Tensor):
        """Phase B: the head's per-row amax over the cluster's 4 tiles (DSMEM), qs / 1 / qs per row, E4M3 stores."""
        NP = self.NP
        S = cute.make_tensor(scr, cute.make_layout((6 * NP,)))
        h = tile // 4
        q = tile % 4
        if tid < mrows:
            am = Float32(0.0)
            for r in cutlass.range_constexpr(4):
                am = cute.arch.fmax(am, dsmem_ld_f32(scr + 4 * NP + tid, Int32(r)))
            qs = am / Float32(448.0) if am > Float32(0.0) else Float32(1.0)
            inv = Float32(1.0) / qs
            S[5 * NP + tid] = inv
            if q == 0:
                QCQ[tid * 128 + h] = qs * Float32(self.c2)
                QCQ[tid * 128 + 64 + h] = inv
        cute.arch.barrier(barrier_id=1, number_of_threads=128)
        CH = 32 if self.npad % 32 == 0 else 16
        mch = sm100_utils.make_trivial_tiled_mma(BFloat16, cute.nvgpu.OperandMajorMode.K,
                                                 cute.nvgpu.OperandMajorMode.K, Float32, tcgen05.CtaGroup.ONE, (128, CH))
        acc_l = mch.get_slice(0).make_fragment_C(mch.partition_shape_C((128, CH))).layout
        atom = cute.make_copy_atom(tcgen05.copy.Ld32x32bOp(tcgen05.copy.Repetition(CH)), Float32)
        col = h * 512 + q * 128 + tid
        for c in cutlass.range_constexpr(self.npad // CH):
            if c * CH < mrows:
                a = cute.make_tensor(tmem_ptr + c * CH, acc_l)
                thr = tcgen05.make_tmem_copy(atom, a).get_slice(tid)
                tR = cute.make_rmem_tensor(thr.partition_D(cute.make_identity_tensor(a.shape)).shape, Float32)
                cute.copy(thr, thr.partition_S(a), tR)
                cute.arch.fence_view_async_tmem_load()
                for i in cutlass.range_constexpr(CH):
                    m = c * CH + i
                    if m < mrows:
                        x = tR[i].to(BFloat16).to(Float32)
                        Q8[m * (64 * 512) + col] = (x * S[5 * NP + m]).to(Float8E4M3FN)


class Gemm2CtaKS(Gemm2Cta):
    """GemmKS (the o_proj split over its K within a group of G ranks, FP32 row slices pushed into the owners' Lamport
    receive slots) on the 2-CTA MMA (Gemm2Cta): a cluster of 2 CTAs computes 2 adjacent 128-column output tiles of
    one split-K rank, each CTA loading its own weight tile and HALF of the group's gathered o_in rows per k-block --
    half the activation bytes per SM and from L2 (GemmKS: 655 KB of B per CTA at M = 60 next to 700 KB of weights).
    Same per-element k-order (bitwise GemmKS's partials). call_ks(W, X, Part, Cnt, rk0, rk1, rk2, rk3, rank, Mr, M).
    kb_stride as GemmKS's: the K slice read in place from the whole tiled o_proj."""

    def __init__(self, N: int, K: int, npad: int, ksplit: int, G: int, kmax: int, smem_budget: int = 224 * 1024,
                 kb_stride: int = None):
        super().__init__(N, K, K, K, N, npad, ksplit, smem_budget=smem_budget, kb_stride=kb_stride)
        assert N % 128 == 0
        self.ks_push = True
        self.G = int(G)
        self.KMAX = int(kmax)

    @cute.jit
    def call_ks(self, W: cute.Tensor, X: cute.Tensor, Part: cute.Tensor, Cnt: cute.Tensor, rk0: Int64, rk1: Int64,
                rk2: Int64, rk3: Int64, rank: Int32, Mr: Int32, M: Int32, stream):
        tiled_mma = self.tiled_mma2()
        tiler = (256, self.npad, BK)
        sA_layout = sm100_utils.make_smem_layout_a(tiled_mma, tiler, BFloat16, self.stages)
        sB_layout = sm100_utils.make_smem_layout_b(tiled_mma, tiler, BFloat16, self.stages)
        cl = cute.tiled_divide(cute.make_layout((2, 1, 1)), (tiled_mma.thr_id.shape,))
        mA = cute.make_tensor(W.iterator, cute.make_layout(((128, self.ntiles), (BK, self.kb_total)),
                                                           stride=((BK, self.kb_stride * 128 * BK), (1, 128 * BK))))
        mB = cute.make_tensor(X.iterator, cute.make_layout((M, self.kx), stride=(self.ld_x, 1)))
        op_a = sm100_utils.cluster_shape_to_tma_atom_A((2, 1, 1), tiled_mma.thr_id)
        op_b = sm100_utils.cluster_shape_to_tma_atom_B((2, 1, 1), tiled_mma.thr_id)
        tma_atom_a, tma_tensor_a = cute.nvgpu.make_tiled_tma_atom_A(
            op_a, mA, cute.select(sA_layout, mode=[0, 1, 2]), tiler, tiled_mma, cl.shape)
        tma_atom_b, tma_tensor_b = cute.nvgpu.make_tiled_tma_atom_B(
            op_b, mB, cute.select(sB_layout, mode=[0, 1, 2]), tiler, tiled_mma, cl.shape)
        self.kernel2ks(Part, Cnt, rk0, rk1, rk2, rk3, rank, Mr, M, tiled_mma, sA_layout, sB_layout, tma_atom_a,
                       tma_tensor_a, tma_atom_b, tma_tensor_b).launch(
            grid=[self.ntiles, self.ksplit, 1], block=[self.THREADS, 1, 1], cluster=[2, 1, 1], stream=stream,
            use_pdl=True)

    @cute.kernel
    def kernel2ks(self, Part: cute.Tensor, Cnt: cute.Tensor, rk0: Int64, rk1: Int64, rk2: Int64, rk3: Int64,
                  rank: Int32, Mr: Int32, M: Int32, tiled_mma: cute.TiledMma, sA_layout: cute.ComposedLayout,
                  sB_layout: cute.ComposedLayout, tma_atom_a: cute.CopyAtom, mA_tma: cute.Tensor,
                  tma_atom_b: cute.CopyAtom, mB_tma: cute.Tensor):
        self.body2(Part, Part, Cnt, M, tiled_mma, sA_layout, sB_layout, tma_atom_a, mA_tma, tma_atom_b, mB_tma,
                   tp=(rk0, rk1, rk2, rk3, rank, Mr))
