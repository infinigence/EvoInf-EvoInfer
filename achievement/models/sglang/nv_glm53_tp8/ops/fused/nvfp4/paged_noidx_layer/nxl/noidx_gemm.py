"""tcgen05 (UMMA) BF16 GEMM for the skinny projections of the attention block.

    Y[m, l, n] = sum_k X[m, l, k] * W[l, n, k]          (FP32 accumulate in TMEM)

Swap-AB, as SGLang's TGV decode GEMM and the batch-1 fused operator do: the WEIGHT is the MMA's A operand (its
rows n are the MMA M, `cta_m` = 64 / 128 per CTA), the activation rows m are the MMA N (`cta_n` = rows rounded up
to 16, at most 256), K is contracted. W is the raw row-major [L, n_out, K] matrix (K contiguous), X the row-major
activation (K contiguous, any row / batch stride), Y written with any row / batch stride.

Grid (tiles, ksplit, L): CTA (t, s, l) streams the K tiles [s * KT / ksplit, (s + 1) * KT / ksplit) of tile t of batch
l. ksplit > 1, two reductions:
  red   (out_dtype Float32): every split CTA adds its FP32 tile into Y with red.global.add.f32 (fire and forget; Y must
        hold zeros at entry -- the consumer re-zeroes it after reading, see noidx_simt.LatentNorms); not deterministic
        in the last bits (the add order varies), no combine pass
  sem   (otherwise): every split CTA stores its FP32 partial tile, arrives on a per-(tile, epilogue thread)
        semaphore (acq_rel, gpu scope) and the LAST arriving thread sums the partials in fixed split order and stores
        (deterministic; re-armed to 0 by that thread, so one zeroing at setup serves every call and graph replay).

  dsm   (dsm=True): the ksplit CTAs of a tile form one thread-block cluster (1, ksplit, 1); each stages its FP32
        partial in its own (free) operand ring, and after a cluster barrier CTA r sums its 1/ksplit share of the tile
        over DSMEM in fixed split order (deterministic) and stores it in out_dtype -- no global partials, no atomics.

rope (kc only): the epilogue warps, idle during the mainloop, also apply the query RoPE: q8[m, l, n_out + d] =
fp8(rope(X[m, l, K + d], pos[m])) for this CTA's 64 / tiles pair share -- X's row continues past the contracted K with
the head's rope part, Y's past n_out with the rope slot (noidx_simt.QRope's math, fused to save its launch).

Warp roles (256 threads): warp 0 TMA-loads the weight (before griddepcontrol.wait: weights are constant), warp 1
TMA-loads the activation (after the wait), warp 2 owns TMEM and issues every tcgen05.mma, warps 4-7 drain TMEM
(tcgen05.ld) -> registers -> global. Rows past the true row count are zero-filled by the TMA and never stored.
"""
from __future__ import annotations

import operator
import os

os.environ.setdefault('CUTE_DSL_ARCH', 'sm_103a')

import cutlass
import cutlass.cute as cute
import cutlass.utils as _utils
import cutlass.utils.blackwell_helpers as _sm100
from cutlass import BFloat16, Float32, Float8E4M3FN, Int32, Int64
from cutlass.cute import experimental as _cx
from cutlass.cute.nvgpu import tcgen05 as _tc
from cutlass.cute.experimental import iket as _iket

IKET = False

SMEM_CAP = 232448
LD_V4F = "ld.shared.v4.f32 {{$w0}, {$w1}, {$w2}, {$w3}}, [{$r0}];"
# acc + lo^2 + hi^2 of the two BF16 halves of a word (BF16 -> FP32 is a 16-bit shift)
SSQ_BF16X2 = ("{\n.reg .b32 lo, hi;\nshl.b32 lo, {$r0}, 16;\nand.b32 hi, {$r0}, 0xffff0000;\n"
              "fma.rn.f32 {$w0}, lo, lo, {$r1};\nfma.rn.f32 {$w0}, hi, hi, {$w0};\n}")
PACK_BF16X2 = "cvt.rn.bf16x2.f32 {$w0}, {$r1}, {$r0};"        # lo half = $r0 (the lower address)


def sw128(lin: Int32) -> Int32:
    """Swizzle<3,4,3> of a byte offset from a 1 KB-aligned base (16-byte chunk bits 4..6 ^= row bits 7..9)."""
    return lin ^ ((lin & Int32(0x380)) >> 3)


def pick_stages(cta_m, cta_n, cta_k, k_tiles_cta, extra=4096):
    per = (cta_m + cta_n) * cta_k * 2
    return max(2, min(8, k_tiles_cta, (SMEM_CAP - extra) // per))


class Gemm:
    def __init__(self, n_out: int, K: int, cta_n: int, *, batch: int = 1, cta_m: int = 128, cta_k: int = 128,
                 ksplit: int = 1, x_row: int = None, x_batch: int = None, y_row: int = None, y_batch: int = None,
                 out_dtype=BFloat16, pdl: bool = True, stages: int = None, dsm: bool = False, rope: bool = False,
                 late_trigger: bool = False, kv_pf: bool = False, w_pf: bool = False, nsplit: int = 1,
                 self_pf: bool = False, red_bulk: bool = False, qrope: bool = False, lnq: bool = False, eps: float = 1e-6, zero_buf: bool = False, early_trigger: bool = False,
                 push_rank: int = -1, push_world: int = 8, push_maxr: int = 128, swap: bool = False,
                 push_mc: bool = False):
        assert K % cta_k == 0 and cta_n % 16 == 0 and 16 <= cta_n <= 256 and cta_m in (64, 128)
        self.n_out, self.K, self.batch, self.cta_m, self.cta_n, self.cta_k = n_out, K, batch, cta_m, cta_n, cta_k
        # swap (small row counts): the ACTIVATION rows are the MMA's A operand (cta_m = 64-row blocks, rows past the
        # true count zero-filled by the TMA and never stored) and a cta_n-row strip of the WEIGHT the B operand, so a
        # skinny GEMM spreads over n_out / cta_n CTAs with cta_n (not 64) weight rows each: half the bytes per SM at
        # 20 rows. Each output element is still the one full-K sum in k order (bit-identical); nsplit counts the
        # 64-row blocks. Plain epilogue only (no split-K, rope, lnq or push).
        self.swap = bool(swap)
        if self.swap:
            # split-K only with the cluster's ordered DSMEM reduction (the M <= 16 fused_a emulation)
            assert cta_m == 64 and (ksplit == 1 or dsm) and batch == 1
            assert not (rope or qrope or lnq or kv_pf or w_pf or zero_buf or red_bulk) and push_rank < 0
        self.tiles = (n_out + (cta_n if self.swap else cta_m) - 1) // (cta_n if self.swap else cta_m)
        self.k_tiles = K // cta_k
        self.ksplit = ksplit
        assert 1 <= ksplit <= self.k_tiles
        kt_max = (self.k_tiles + ksplit - 1) // ksplit
        self.stages = stages or pick_stages(cta_m, cta_n, cta_k, kt_max)
        # element strides of the activation / output views (row-major defaults)
        self.x_row = x_row if x_row is not None else batch * K
        self.x_batch = x_batch if x_batch is not None else K
        self.y_row = y_row if y_row is not None else batch * n_out
        self.y_batch = y_batch if y_batch is not None else n_out
        self.out_dtype = out_dtype
        self.pdl = pdl
        # PDL trigger: early (DMA_A after the weight stream: the next grid's pre-wait work overlaps this one) or late
        # (epilogue, after the stores: the next grid is not resident while this one runs)
        self.late_trigger = late_trigger
        # early_trigger: launch_dependents at kernel start (before the weight stream) -- for a long weight stream in
        # front of a dependent with pre-wait work of its own (gemm_qk -> the chunk attention's selection / row gather)
        self.early_trigger = early_trigger
        assert not (late_trigger and early_trigger)
        # kv_pf: idle warp 3 prefetches the pool rows of every non-negative slot of PFS (the next attention's
        # selection) into L2 -- for kernels that leave DRAM mostly idle (gemm_qb)
        self.kv_pf = kv_pf
        # w_pf: idle warp 3 prefetches the whole PFKV byte range (the NEXT GEMM's weights) into L2 at kernel start,
        # split over the CTAs in 16 KB bulk prefetches (vc -> o_proj: vc is resident, waiting, during the attention)
        self.w_pf = w_pf
        assert not (kv_pf and w_pf)
        # self_pf: idle warp 3 prefetches the part of this CTA's own weight strip that does not fit the operand ring
        # (k tiles >= stages, streamed only after the PDL wait once the MMA frees stages) into L2 at kernel start, so
        # the post-wait weight stream reads L2 instead of DRAM
        self.self_pf = self_pf
        # nsplit: the activation rows are split over nsplit CTAs per weight tile (grid y = ksplit x nsplit), each with
        # its own cta_n-row block (the weight tile is then read nsplit times, from L2 after the first): halves the
        # MMA columns and the activation bytes per CTA where those bound a large-row GEMM (unit, 100 rows: q_b 5.77 ->
        # 4.33 us, vc 3.08 -> 2.49 with nsplit 2; o_proj's 96 tiles x 2 do not fit one wave: no gain)
        self.nsplit = nsplit
        assert nsplit == 1 or ksplit == 1
        self.tmem_cols = max(32, 1 << (cta_n - 1).bit_length())
        self.epi_n = 32 if cta_n % 32 == 0 else 16          # epilogue sub-tile width (TMEM columns)
        # split-K scratch: FP32 partials [tiles * L, ksplit, cta_n, cta_m] and one Int32 per (tile, epilogue thread)
        self.dsm = ksplit > 1 and dsm
        self.red = ksplit > 1 and out_dtype is Float32 and not self.dsm
        # red_bulk (red mode): the FP32 tile is staged [m][n] in the free operand ring and every valid row m goes out
        # as one cp.reduce.async.bulk .add.f32 of the tile's n range (TMA-side reduction) instead of per-element reds
        self.red_bulk = self.red and red_bulk
        if self.red_bulk:
            assert cta_n * cta_m * 4 <= self.stages * cta_m * cta_k * 2, 'bulk-red staging must fit the A ring'
        self.sem = ksplit > 1 and not self.red and not self.dsm
        # dsm partial row pitch (floats): conflict-free staging; staged [activation row][output column] in both modes
        self.pitch = (cta_n if self.swap else cta_m) + 4
        if self.dsm:
            assert cta_m % 4 == 0 and cta_n % 4 == 0 and n_out % 4 == 0 and ksplit <= 8
            assert (cta_m if self.swap else cta_n) * self.pitch * 4 <= self.stages * cta_m * cta_k * 2, \
                'dsm partial must fit the A ring'
        self.rope = rope
        if rope:
            assert 32 % self.tiles == 0 and ksplit == 1
        # qrope (gemm_qk: W = noidx_prep.FoldQK's W_qk, Y = q8 [M, H, 576] FP8): every head is 9 tiles of 64 output
        # columns, 8 absorbed (plain FP8 epilogue) and its rope tile (tile % 9 == 8): FP32 tile staged [m][n] in the
        # free A ring, then (row, pair) items -> fp8(rope(bf16(x), pos[m])), cos / sin loaded before the PDL wait
        self.qrope = qrope
        if qrope:
            assert cta_m == 64 and n_out % 576 == 0 and ksplit == 1 and out_dtype is not Float32 and batch == 1
            assert cta_n * 64 * 4 <= self.stages * cta_m * cta_k * 2, 'rope staging must fit the A ring'
            self.rope_items = (cta_n * 32 + 127) // 128
        # lnq (LatentNorms folded in): X is gemm_qkv's raw FP32 u [M, 2624] (the q latent = columns 0 .. 2047) and W
        # carries the q_norm weight (noidx_prep FoldQK / ScaleCols): DMA_B bulk-copies each row's 128-float k tile
        # into an FP32 staging ring (NSTG slots), the epilogue warps (idle in the mainloop) round it to BF16 into the
        # B stage (the baseline's BF16 latent), accumulate the rows' sums of squares and arrive on full (= DMA_A + 4
        # warps); rq[m] = rsqrt(mean(x^2) + eps) scales the accumulator rows in the epilogue. Warp 3 does LatentNorms'
        # kv half for the rows m = CTA id (+ k CTAs): rmsnorm(kv) * k_norm -> FP8, k rope -> FP8, the pool row at
        # loc[m] (PFKV = the pool bytes, KN, LOC). u is re-zeroed by gemm_vc (zero_buf).
        self.lnq = lnq
        self.eps = float(eps)
        if lnq:
            assert cta_n % 8 == 0 and cta_k == 128 and self.x_row == 2624 and K == 2048 and ksplit == 1
            assert out_dtype is not Float32 and batch == 1
            self.nstg = 4 if cta_n <= 32 else 2                  # FP32 staging slots (cta_n x 512 bytes each)
            self.stg_bytes = cta_n * cta_k * 4
            self.stages = stages or pick_stages(cta_m, cta_n, cta_k, kt_max, extra=4096 + self.nstg * self.stg_bytes)
            if qrope:
                assert cta_n * 64 * 4 <= self.stages * cta_m * cta_k * 2
            self.ncta = self.tiles * nsplit
            self.kv_rows = (256 + self.ncta - 1) // self.ncta
        # zero_buf: warp 3 zeroes the ZB byte range after griddepcontrol.wait (gemm_vc: u, whose last reader gemm_qk is
        # complete by then), split over the CTAs in 16-byte stores
        self.zero_buf = zero_buf
        self.push_rank, self.push_world, self.push_maxr = int(push_rank), int(push_world), int(push_maxr)
        # push_mc (with push_rank, the one-shot seam below its two-shot rows): every 16-byte chunk goes out as ONE
        # multimem store to slot `push_rank` of every rank's one-shot buffer (PUSH[0] = its multicast base,
        # [W, maxr, n_out] BF16), so the seam neither waits for this grid nor reloads the partial
        self.push_mc = bool(push_mc) and self.push_rank >= 0
        if self.push_rank >= 0:
            assert batch == 1 and ksplit == 1 and nsplit == 1 and out_dtype is BFloat16 and not lnq and not qrope
            assert self.push_mc or (n_out // push_world) % cta_m == 0
            assert cta_n * cta_m * 2 <= self.stages * cta_m * cta_k * 2
        self.part_elems = self.tiles * batch * ksplit * cta_m * cta_n if self.sem else 1
        # launch smem: the operand ring (1 KB-aligned stages) + barriers / alignment slack -- not the whole SM, so CTAs of
        # neighbouring kernels (PDL) can be co-resident
        self.smem_bytes = self.stages * (cta_m + cta_n) * cta_k * 2 + 2048 + 1024
        if lnq:
            self.smem_bytes += self.nstg * self.stg_bytes + 1024
        self.sem_elems = self.tiles * batch * 128 if self.sem else 1

    # ------------------------------------------------------------------------------------------------ host side
    @cute.experimental.jit
    def __call__(self, W: cute.Tensor, X: cute.Tensor, Y: cute.Tensor, P: cute.Tensor, S: cute.Tensor,
                 CS: cute.Tensor, POS: cute.Tensor, PFS: cute.Tensor, PFKV: cute.Tensor, KN: cute.Tensor,
                 LOC: cute.Tensor, ZB: cute.Tensor, PUSH: cute.Tensor, rows: Int32, stream):
        L = self.batch
        if cutlass.const_expr(self.swap):
            mA = cute.make_tensor(X.iterator, cute.make_layout((rows, self.K, L), stride=(self.x_row, 1, self.x_batch)))
            mB = cute.make_tensor(W.iterator, cute.make_layout((self.n_out, self.K, L),
                                                               stride=(self.K, 1, self.n_out * self.K)))
            mC = cute.make_tensor(Y.iterator, cute.make_layout((rows, self.n_out, L),
                                                               stride=(self.y_row, 1, self.y_batch)))
        else:
            mA = cute.make_tensor(W.iterator, cute.make_layout((self.n_out, self.K, L),
                                                               stride=(self.K, 1, self.n_out * self.K)))
            mB = cute.make_tensor(X.iterator, cute.make_layout((rows, self.K, L), stride=(self.x_row, 1, self.x_batch)))
            mC = cute.make_tensor(Y.iterator, cute.make_layout((self.n_out, rows, L),
                                                               stride=(1, self.y_row, self.y_batch)))
        mP = cute.make_tensor(P.iterator, cute.make_layout((self.cta_m, self.cta_n, self.ksplit, self.tiles * L),
                                                           stride=(1, self.cta_m, self.cta_m * self.cta_n,
                                                                   self.ksplit * self.cta_m * self.cta_n)))
        # rope views: X's rope part right after the contracted K, Y's rope slot right after n_out
        mQR = cute.make_tensor(X.iterator + self.K, cute.make_layout((rows, 64, L), stride=(self.x_row, 1, self.x_batch)))
        mQ8 = cute.make_tensor(Y.iterator + self.n_out, cute.make_layout((rows, 64, L),
                                                                         stride=(self.y_row, 1, self.y_batch)))
        cl = [1, self.ksplit, 1] if self.dsm else None
        self.kernel(mA, mB, mC, mP, S, CS, POS, mQR, mQ8, PFS, PFKV, KN, LOC, ZB, PUSH).launch(
            grid=(self.tiles, self.ksplit * self.nsplit, L), block=(256, 1, 1), smem=self.smem_bytes, stream=stream,
            use_pdl=self.pdl, cluster=cl)

    # ---------------------------------------------------------------------------------------------- device side
    @cute.experimental.kernel
    def kernel(self, mA: cute.Tensor, mB: cute.Tensor, mC: cute.Tensor, mP: cute.Tensor, mSem: cute.Tensor,
               mCS: cute.Tensor, mPos: cute.Tensor, mQR: cute.Tensor, mQ8: cute.Tensor, mPfs: cute.Tensor,
               mPfkv: cute.Tensor, mKn: cute.Tensor, mLoc: cute.Tensor, mZb: cute.Tensor, mPush: cute.Tensor):
        STAGES = self.stages
        acc_dtype = Float32
        ab_dtype = mA.element_type
        a_major = _utils.LayoutEnum.from_tensor(mA).mma_major_mode()
        b_major = _utils.LayoutEnum.from_tensor(mB).mma_major_mode()
        tiled_mma = _sm100.make_trivial_tiled_mma(ab_dtype, ab_dtype, a_major, b_major, acc_dtype,
                                                  _tc.CtaGroup.ONE, (self.cta_m, self.cta_n))
        mma_k = cute.size(tiled_mma.shape_mnk, mode=[2])
        n_mma_k = self.cta_k // mma_k
        mnk = (self.cta_m, self.cta_n, self.cta_k)

        a_sl = _sm100.make_smem_layout_a(tiled_mma, mnk, ab_dtype, STAGES)
        b_sl = _sm100.make_smem_layout_b(tiled_mma, mnk, ab_dtype, STAGES)
        sA = _cx.allocate(ab_dtype, cute.AddressSpace.smem, a_sl, alignment=1024)
        sB = _cx.allocate(ab_dtype, cute.AddressSpace.smem, b_sl, alignment=1024)
        acc_layout = _cx.make_tmem_layout_acc(tiled_mma, (self.cta_m, self.cta_n), acc_stage=1)

        bar_full = _cx.allocate(cutlass.Int64, cute.AddressSpace.smem, cute.make_layout(STAGES), alignment=8).iterator
        bar_empty = _cx.allocate(cutlass.Int64, cute.AddressSpace.smem, cute.make_layout(STAGES), alignment=8).iterator
        bar_mma_epi = _cx.allocate(cutlass.Int64, cute.AddressSpace.smem, cute.make_layout(1), alignment=8).iterator
        bar_tmem = _cx.allocate(cutlass.Int64, cute.AddressSpace.smem, cute.make_layout(1), alignment=8).iterator
        tmem_base = _cx.allocate(Int32, cute.AddressSpace.smem, cute.make_layout(1), alignment=4).iterator
        if cutlass.const_expr(self.lnq):
            rq_s = _cx.allocate(Float32, cute.AddressSpace.smem, cute.make_layout(self.cta_n), alignment=16)
            stg = _cx.allocate(cutlass.Uint8, cute.AddressSpace.smem, cute.make_layout(self.nstg * self.stg_bytes),
                               alignment=1024).iterator
            bar_sfull = _cx.allocate(cutlass.Int64, cute.AddressSpace.smem, cute.make_layout(self.nstg),
                                     alignment=8).iterator
            bar_sempty = _cx.allocate(cutlass.Int64, cute.AddressSpace.smem, cute.make_layout(self.nstg),
                                      alignment=8).iterator

        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        tidx, _, _ = cute.arch.thread_idx()
        bidx, bidy, bidz = cute.arch.block_idx()
        if warp_idx == 0:
            with cute.arch.elect_one():
                for i in range(STAGES):
                    # DMA_A + DMA_B arrivals (+ tx bytes); lnq: DMA_A + the 4 converting epilogue warps
                    cute.arch.mbarrier_init(bar_full + i, 5 if self.lnq else 2)
                for i in range(STAGES):
                    cute.arch.mbarrier_init(bar_empty + i, 1)      # the MMA's tcgen05.commit
                if cutlass.const_expr(self.lnq):
                    for i in range(self.nstg):
                        cute.arch.mbarrier_init(bar_sfull + i, 1)  # DMA_B's arrival + the rows' bulk-copy bytes
                        cute.arch.mbarrier_init(bar_sempty + i, 4)  # the 4 converting warps
                cute.arch.mbarrier_init(bar_mma_epi, 1)
                cute.arch.mbarrier_init(bar_tmem, 32 + 128)        # MMA warp + 4 epilogue warps
        cute.arch.mbarrier_init_fence()
        cute.arch.barrier()

        a_map = _cx.get_cta_v_map_ab(mA, mnk, tiled_mma, 'A')
        if cutlass.const_expr(not self.lnq):
            b_map = _cx.get_cta_v_map_ab(mB, mnk, tiled_mma, 'B')
        nblk = bidy % Int32(self.nsplit)                         # row block (nsplit), split-K index (ksplit)
        ksp = bidy // Int32(self.nsplit)
        if cutlass.const_expr(self.swap):                        # A: activation row block, B: weight strip
            gA = cute.local_tile(mA, (self.cta_m, self.cta_k), (nblk, None, bidz))
            gB = cute.local_tile(mB, (self.cta_n, self.cta_k), (bidx, None, bidz))
            gD = cute.local_tile(mC, (self.cta_m, self.cta_n), (nblk, bidx, bidz))
        else:
            gA = cute.local_tile(mA, (self.cta_m, self.cta_k), (bidx, None, bidz))
            if cutlass.const_expr(not self.lnq):
                gB = cute.local_tile(mB, (self.cta_n, self.cta_k), (nblk, None, bidz))
            gD = cute.local_tile(mC, (self.cta_m, self.cta_n), (bidx, nblk, bidz))
        # the weight operand streams before the PDL wait (DMA_A, warp 0), the activation after it (DMA_B, warp 1)
        if cutlass.const_expr(self.swap):
            gW, sW, w_map = gB, sB, b_map
            gX, sX, x_map = gA, sA, a_map
        else:
            gW, sW, w_map = gA, sA, a_map
            if cutlass.const_expr(not self.lnq):
                gX, sX, x_map = gB, sB, b_map
        kt0 = (ksp * Int32(self.k_tiles)) // Int32(self.ksplit)
        kt1 = ((ksp + 1) * Int32(self.k_tiles)) // Int32(self.ksplit)
        k_tiles = kt1 - kt0

        if cutlass.const_expr(IKET):
            _iket.range_push("g_life")
        if warp_idx == 0:                                          # DMA_A: the weight strip (no PDL wait)
            if cutlass.const_expr(self.pdl and self.early_trigger):
                cute.arch.griddepcontrol_launch_dependents()
            if cutlass.const_expr(IKET):
                _iket.range_push("ga_loop")
            phase = Int32(1)
            for kt in cutlass.range(k_tiles, unroll=1):
                st = kt % STAGES
                cute.arch.mbarrier_wait(bar_empty + st, phase)
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive_and_expect_tx(
                        bar_full + st, cute.size_in_bytes(sW.element_type, cute.slice_(sW.layout, (None, None, None, 0))))
                _cx.tma_load(gW[None, None, kt0 + kt], sW[None, None, None, st], (bar_full + st).value,
                             cta_v_map=w_map, tma_operation_type=_cx.OperationTypeEnum.SM90_TMA_LOAD,
                             update_expect_tx=False)
                if st == STAGES - 1:
                    phase = phase ^ 1
            if cutlass.const_expr(self.pdl and not self.late_trigger and not self.early_trigger):
                cute.arch.griddepcontrol_launch_dependents()
            if cutlass.const_expr(IKET):
                _iket.range_pop()
            for kt in cutlass.range(STAGES, unroll=1):             # producer tail: outlive the MMA's last commits
                st = (kt + k_tiles) % STAGES
                cute.arch.mbarrier_wait(bar_empty + st, phase)
                if st == STAGES - 1:
                    phase = phase ^ 1
        elif warp_idx == 1:                                        # DMA_B: the activation (after the PDL wait)
            if cutlass.const_expr(IKET):
                _iket.range_push("gb_wait")
            if cutlass.const_expr(self.pdl):
                cute.arch.griddepcontrol_wait()
            if cutlass.const_expr(IKET):
                _iket.range_pop()
                _iket.range_push("gb_loop")
            if cutlass.const_expr(self.lnq):
                # each valid row's 128-float k tile of u (512 contiguous bytes) -> FP32 staging slot, one bulk copy
                lane = cute.arch.lane_idx()
                r0 = nblk * Int32(self.cta_n)
                nv = mB.shape[0] - r0
                nv = nv if nv < Int32(self.cta_n) else Int32(self.cta_n)
                nv = nv if nv > Int32(0) else Int32(0)
                ub = mB.iterator.toint()
                sph = Int32(1)
                for kt in cutlass.range(k_tiles, unroll=1):
                    s = kt % Int32(self.nstg)
                    cute.arch.mbarrier_wait(bar_sempty + s, sph)
                    if lane == Int32(0):
                        cute.arch.mbarrier_arrive_and_expect_tx(bar_sfull + s, nv * Int32(self.cta_k * 4))
                    cute.arch.sync_warp()
                    dst0 = stg.toint() + s * Int32(self.stg_bytes)
                    for r in cutlass.range(lane, nv, 32, unroll=1):
                        src = ub + ((r0 + r).to(cutlass.Int64) * cutlass.Int64(self.x_row)
                                    + ((kt0 + kt) * Int32(self.cta_k)).to(cutlass.Int64)) * cutlass.Int64(4)
                        cute.arch.inline_ptx(
                            "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [{$r0}], [{$r1}], {$r2}, [{$r3}];",
                            read_only_args=[dst0 + r * Int32(self.cta_k * 4), src, Int32(self.cta_k * 4),
                                            (bar_sfull + s).toint()])
                    if s == Int32(self.nstg - 1):
                        sph = sph ^ 1
            else:
                phase = Int32(1)
                for kt in cutlass.range(k_tiles, unroll=1):
                    st = kt % STAGES
                    cute.arch.mbarrier_wait(bar_empty + st, phase)
                    with cute.arch.elect_one():
                        cute.arch.mbarrier_arrive_and_expect_tx(
                            bar_full + st, cute.size_in_bytes(sX.element_type, cute.slice_(sX.layout, (None, None, None, 0))))
                    _cx.tma_load(gX[None, None, kt0 + kt], sX[None, None, None, st], (bar_full + st).value,
                                 cta_v_map=x_map, tma_operation_type=_cx.OperationTypeEnum.SM90_TMA_LOAD,
                                 update_expect_tx=False)
                    if st == STAGES - 1:
                        phase = phase ^ 1
            if cutlass.const_expr(IKET):
                _iket.range_pop()
        elif warp_idx == 2:                                        # MMA: owns TMEM, issues every tcgen05.mma
            cute.arch.alloc_tmem(self.tmem_cols, tmem_base, is_two_cta=False)
            cute.arch.mbarrier_arrive(bar_tmem)
            cute.arch.relinquish_tmem_alloc_permit(is_two_cta=False)
            tptr = cute.arch.retrieve_tmem_ptr(acc_dtype, 16, tmem_base)
            acc_view = cute.make_tensor(tptr, acc_layout)[None, None, None, 0]
            mma_atom = cute.make_mma_atom(tiled_mma.op)
            phase = Int32(0)
            if cutlass.const_expr(IKET):
                _iket.range_push("gm_first")
                cute.arch.mbarrier_wait(bar_full + 0, 0)
                _iket.range_pop()
                _iket.range_push("gm_loop")
            for kt in cutlass.range(k_tiles, unroll=1):
                st = kt % STAGES
                cute.arch.mbarrier_wait(bar_full + st, phase)
                for kb in range(n_mma_k):
                    if kb == 0:
                        mma_atom.set(_tc.Field.ACCUMULATE, kt != 0)
                    else:
                        mma_atom.set(_tc.Field.ACCUMULATE, True)
                    a_f = cute.append_ones(sA[None, None, kb, st], up_to_rank=3)
                    b_f = cute.append_ones(sB[None, None, kb, st], up_to_rank=3)
                    _cx.dot(mma_atom, a_f, b_f, acc_view)
                with cute.arch.elect_one():
                    _tc.commit(bar_empty + st, None, _tc.CtaGroup.ONE)
                if st == STAGES - 1:
                    phase = phase ^ 1
            with cute.arch.elect_one():
                _tc.commit(bar_mma_epi, None, _tc.CtaGroup.ONE)
            if cutlass.const_expr(IKET):
                _iket.range_pop()
            cute.arch.mbarrier_arrive(bar_tmem)                    # phase 1: wait for the epilogue's tcgen05.ld
            cute.arch.mbarrier_wait(bar_tmem, 1)
            cute.arch.dealloc_tmem(tptr, self.tmem_cols, is_two_cta=False)
        elif warp_idx == 3:
            if cutlass.const_expr(self.self_pf):                   # L2 prefetch of this CTA's post-ring weight tiles
                lane = cute.arch.lane_idx()
                nrest = k_tiles - Int32(STAGES)
                if (nrest > Int32(0)) & (nblk == Int32(0)):
                    wrows = self.cta_n if self.swap else self.cta_m        # weight rows of this CTA's strip
                    wb = (mB if self.swap else mA).iterator.toint()
                    nbytes = nrest * Int32(self.cta_k * 2)
                    for r in cutlass.range(lane, wrows, 32, unroll=1):
                        n = bidx * Int32(wrows) + r
                        if n < Int32(self.n_out):
                            off = ((bidz * Int32(self.n_out) + n).to(cutlass.Int64) * cutlass.Int64(self.K)
                                   + ((kt0 + Int32(STAGES)) * Int32(self.cta_k)).to(cutlass.Int64)) * cutlass.Int64(2)
                            cute.arch.inline_ptx("cp.async.bulk.prefetch.L2.global [{$r0}], {$r1};",
                                                 read_only_args=[wb + off, nbytes])
            if cutlass.const_expr(self.w_pf):                      # L2 prefetch of the next GEMM's weights
                lane = cute.arch.lane_idx()
                nthr = Int32(self.tiles * self.ksplit * self.nsplit * self.batch * 32)
                me = ((bidz * Int32(self.ksplit * self.nsplit) + bidy) * Int32(self.tiles) + bidx) * Int32(32) + lane
                wb = mPfkv.iterator.toint()
                nch = mPfkv.shape[0] // Int32(16384)
                for e in cutlass.range(me, nch, nthr, unroll=1):
                    cute.arch.inline_ptx("cp.async.bulk.prefetch.L2.global [{$r0}], 16384;",
                                         read_only_args=[wb + e.to(cutlass.Int64) * cutlass.Int64(16384)])
            if cutlass.const_expr(self.kv_pf):                     # L2 prefetch of the attention's pool rows
                lane = cute.arch.lane_idx()
                nthr = Int32(self.tiles * self.ksplit * self.nsplit * self.batch * 32)
                me = ((bidz * Int32(self.ksplit * self.nsplit) + bidy) * Int32(self.tiles) + bidx) * Int32(32) + lane
                kvb = mPfkv.iterator.toint()
                for e in cutlass.range(me, mPfs.shape[0], nthr, unroll=1):
                    sl = mPfs[e]
                    if sl >= Int32(0):
                        ra = kvb + sl.to(cutlass.Int64) * cutlass.Int64(576)
                        for ln in cutlass.range_constexpr(5):
                            cute.arch.inline_ptx("prefetch.global.L2 [{$r0}];",
                                                 read_only_args=[ra + cutlass.Int64(ln * 128)])
            if cutlass.const_expr(self.lnq):
                self.kv_job(mB, mCS, mPos, mKn, mLoc, mPfkv, bidx, bidy)
            if cutlass.const_expr(self.zero_buf):                  # u's re-zeroing (its readers are complete)
                lane = cute.arch.lane_idx()
                nthr = Int32(self.tiles * self.ksplit * self.nsplit * self.batch * 32)
                me = ((bidz * Int32(self.ksplit * self.nsplit) + bidy) * Int32(self.tiles) + bidx) * Int32(32) + lane
                zb = mZb.iterator.toint()
                cute.arch.griddepcontrol_wait()
                for e in cutlass.range(me, mZb.shape[0] // Int32(16), nthr, unroll=1):
                    cute.arch.inline_ptx("st.global.v4.b32 [{$r0}], {{$r1}, {$r1}, {$r1}, {$r1}};",
                                         read_only_args=[zb + e.to(cutlass.Int64) * cutlass.Int64(16), Int32(0)])
        elif warp_idx >= 4:                                        # EPILOGUE: TMEM -> RMEM -> global
            epi_tid = tidx - 128
            cute.arch.mbarrier_arrive(bar_tmem)
            cute.arch.mbarrier_wait(bar_tmem, 0)
            tptr = cute.arch.retrieve_tmem_ptr(acc_dtype, 16, tmem_base)
            acc_full = cute.make_tensor(tptr, acc_layout)[((None, None), 0, 0, 0)]
            EPI_N = self.epi_n
            n_sub = self.cta_n // EPI_N
            epi_tile = (self.cta_m, EPI_N)
            acc_epi = cute.flat_divide(acc_full, epi_tile)          # (cta_m, EPI_N, 1, n_sub)
            d_layout = _utils.LayoutEnum.from_tensor(mC)
            atom = _sm100.get_tmem_load_op((self.cta_m, self.cta_n, self.cta_k), d_layout, mC.element_type,
                                           acc_dtype, epi_tile, False)
            tc_copy = _tc.make_tmem_copy(atom, acc_epi[None, None, 0, 0])
            gD_epi = cute.flat_divide(gD, epi_tile)
            rl = _cx.make_t2r_rmem_layout(tc_copy, gD_epi, epi_tid)
            rAcc = _cx.allocate(acc_dtype, cute.AddressSpace.rmem, rl, alignment=32)
            rD = _cx.allocate(mC.element_type, cute.AddressSpace.rmem, rl, alignment=32)
            thr = tc_copy.get_slice(epi_tid)
            if cutlass.const_expr(self.rope):
                self.rope_job(mQR, mQ8, mCS, mPos, epi_tid, bidx, bidz)
            if cutlass.const_expr(self.qrope):
                # rope tile items (row m_l, pair j), f = epi_tid + 128 u: positions / cos / sin are graph inputs /
                # constants (no producer in this chain) -> loaded now, during the mainloop
                rope_tile = (bidx % Int32(9)) == Int32(8)
                nrows = mC.shape[1]
                qms, qcv, qsv = [], [], []
                for u in cutlass.range_constexpr(self.rope_items):
                    f = epi_tid + Int32(128 * u)
                    ml = f // Int32(32)
                    m = nblk * Int32(self.cta_n) + ml
                    ok = (ml < Int32(self.cta_n)) & (m < nrows) & rope_tile
                    ms = m if ok else Int32(0)
                    jj = f - ml * Int32(32)
                    p = mPos[ms].to(Int32)
                    qms.append(m if ok else Int32(-1))
                    qcv.append(mCS[p * Int32(64) + jj])
                    qsv.append(mCS[p * Int32(64) + Int32(32) + jj])
            if cutlass.const_expr(self.lnq):
                # the B operand: every FP32 staging slot -> BF16 (one rounding: the baseline's latent) into the B
                # stage's SW128 K-major layout, the rows' sums of squares of the rounded values on the way. Thread:
                # rows r0 + 8 g, 16-byte BF16 chunk cch of the row's k tile (block cch // 8; 32 FP32 staging bytes)
                RG = self.cta_n // 8
                lane = cute.arch.lane_idx()
                cch = epi_tid % Int32(16)
                r0 = epi_tid // Int32(16)
                sw0 = sw128((cch // Int32(8)) * Int32(self.cta_n * 128) + r0 * Int32(128) + (cch % Int32(8)) * Int32(16))
                sbb = sB.iterator.toint() + sw0
                sgb = stg.toint() + r0 * Int32(self.cta_k * 4) + cch * Int32(32)
                ssq = cute.make_rmem_tensor((RG,), Float32)
                ssq.fill(0.0)
                sph = Int32(0)
                eph = Int32(1)
                for kt in cutlass.range(k_tiles, unroll=1):
                    s = kt % Int32(self.nstg)
                    st = kt % STAGES
                    cute.arch.mbarrier_wait(bar_sfull + s, sph)
                    sbase = sgb + s * Int32(self.stg_bytes)
                    wv = cute.make_rmem_tensor((4 * RG,), Int32)
                    for g in cutlass.range_constexpr(RG):
                        a = sbase + Int32(g * 8 * self.cta_k * 4)
                        lo = cute.arch.inline_ptx(LD_V4F, write_only_types=[Float32, Float32, Float32, Float32],
                                                  read_only_args=[a])
                        hi = cute.arch.inline_ptx(LD_V4F, write_only_types=[Float32, Float32, Float32, Float32],
                                                  read_only_args=[a + Int32(16)])
                        acc = ssq[g]
                        for c in cutlass.range_constexpr(4):
                            x0 = lo[2 * c] if c < 2 else hi[2 * c - 4]
                            x1 = lo[2 * c + 1] if c < 2 else hi[2 * c - 3]
                            pk = cute.arch.inline_ptx(PACK_BF16X2, write_only_types=[Int32], read_only_args=[x0, x1])
                            wv[4 * g + c] = pk
                            acc = cute.arch.inline_ptx(SSQ_BF16X2, write_only_types=[Float32], read_only_args=[pk, acc])
                        ssq[g] = acc
                    cute.arch.sync_warp()
                    if lane == Int32(0):
                        cute.arch.mbarrier_arrive(bar_sempty + s)
                    cute.arch.mbarrier_wait(bar_empty + st, eph)     # the MMA is done with B stage st
                    bbase = sbb + st * Int32(self.cta_n * self.cta_k * 2)
                    for g in cutlass.range_constexpr(RG):
                        cute.arch.inline_ptx("st.shared.v4.b32 [{$r0}], {{$r1}, {$r2}, {$r3}, {$r4}};", read_only_args=[
                            bbase + Int32(g * 1024), wv[4 * g], wv[4 * g + 1], wv[4 * g + 2], wv[4 * g + 3]])
                    cute.arch.fence_proxy("async.shared", space="cta")   # generic smem writes -> the MMA (async proxy)
                    cute.arch.sync_warp()
                    if lane == Int32(0):
                        cute.arch.mbarrier_arrive(bar_full + st)
                    if s == Int32(self.nstg - 1):
                        sph = sph ^ 1
                    if st == STAGES - 1:
                        eph = eph ^ 1
                for g in cutlass.range_constexpr(RG):
                    v = ssq[g]
                    for o in cutlass.range_constexpr(4):
                        v = v + cute.arch.shuffle_sync_bfly(v, offset=1 << o)
                    if cch == Int32(0):
                        rq_s[r0 + Int32(8 * g)] = cute.math.rsqrt(v / Float32(2048.0) + Float32(self.eps))
                cute.arch.barrier(barrier_id=1, number_of_threads=128)     # rq_s complete
            if cutlass.const_expr(IKET):
                _iket.range_push("ge_wait")
            cute.arch.mbarrier_wait(bar_mma_epi, 0)
            if cutlass.const_expr(IKET):
                _iket.range_pop()
                _iket.range_push("ge_store")
            if cutlass.const_expr(self.qrope):
                if rope_tile:
                    # FP32 tile -> [m][n] (pitch 64 floats) in the A ring (every MMA has completed: the ring is free)
                    cD = cute.flat_divide(cute.make_identity_tensor((self.cta_m, self.cta_n)), epi_tile)
                    tCrd = thr.partition_D(cD)
                    pbase = sA.iterator.toint()
                    for j in cutlass.range_constexpr(n_sub):
                        _cx.partition_and_copy(thr, acc_epi[None, None, 0, j], rAcc)
                        cute.arch.fence_view_async_tmem_load()
                        crd = tCrd[(None, None, None, 0, j)]
                        for i in cutlass.range_constexpr(cute.size(rAcc)):
                            a = pbase + (crd[i][1] * Int32(64) + crd[i][0]) * Int32(4)
                            cute.arch.inline_ptx("st.shared.f32 [{$r0}], {$r1};", read_only_args=[a, rAcc[i]])
                    cute.arch.mbarrier_arrive(bar_tmem)            # MMA warp may dealloc
                    cute.arch.barrier(barrier_id=1, number_of_threads=128)
                    n0 = bidx * Int32(self.cta_m)
                    ob = cute.recast_ptr(mC.iterator, dtype=mC.element_type)
                    for u in cutlass.range_constexpr(self.rope_items):
                        f = epi_tid + Int32(128 * u)
                        ml = f // Int32(32)
                        jj = f - ml * Int32(32)
                        if qms[u] >= Int32(0):
                            a = pbase + (ml * Int32(64) + Int32(2) * jj) * Int32(4)
                            x0 = cute.arch.inline_ptx("ld.shared.f32 {$w0}, [{$r0}];", write_only_types=[Float32],
                                                      read_only_args=[a])
                            x1 = cute.arch.inline_ptx("ld.shared.f32 {$w0}, [{$r0}];", write_only_types=[Float32],
                                                      read_only_args=[a + Int32(4)])
                            if cutlass.const_expr(self.lnq):
                                rqv = rq_s[ml]
                                x0 = x0 * rqv
                                x1 = x1 * rqv
                            x0 = x0.to(BFloat16).to(Float32)       # the baseline's q is a BF16 linear output
                            x1 = x1.to(BFloat16).to(Float32)
                            yv = cute.make_rmem_tensor((2,), mC.element_type)
                            yv[0] = (x0 * qcv[u] - x1 * qsv[u]).to(mC.element_type)
                            yv[1] = (x1 * qcv[u] + x0 * qsv[u]).to(mC.element_type)
                            cute.autovec_copy(yv, cute.make_tensor(
                                (ob + (qms[u] * Int32(self.y_row) + n0 + Int32(2) * jj)).align(2),
                                cute.make_layout((2,))))
                else:
                    cD = cute.flat_divide(cute.make_identity_tensor((self.cta_m, self.cta_n)), epi_tile)
                    tCrd = thr.partition_D(cD)
                    for j in cutlass.range_constexpr(n_sub):
                        _cx.partition_and_copy(thr, acc_epi[None, None, 0, j], rAcc)
                        cute.arch.fence_view_async_tmem_load()
                        if cutlass.const_expr(self.lnq):
                            crd = tCrd[(None, None, None, 0, j)]
                            for i in cutlass.range_constexpr(cute.size(rAcc)):
                                rAcc[i] = rAcc[i] * rq_s[crd[i][1]]
                        if cutlass.const_expr(self.out_dtype is Float8E4M3FN):
                            # FP8 out (the absorbed query): through BF16 first, as the reference's BF16 bmm output is quantized
                            rD.store(rAcc.load().to(BFloat16).to(Float32).to(mC.element_type))
                        else:
                            rD.store(rAcc.load().to(mC.element_type))
                        _cx.partition_and_copy(thr, rD, gD_epi[None, None, 0, j])
                    cute.arch.mbarrier_arrive(bar_tmem)            # MMA warp may dealloc
                if cutlass.const_expr(IKET):
                    _iket.range_pop()
            elif cutlass.const_expr(self.red_bulk):
                # stage the FP32 tile as [m][n] (pitch cta_m floats: a warp's lanes hold consecutive n -> conflict-free)
                # in the A ring (every MMA has completed: the ring is free), then thread m < rows reduces row m into Y
                cD = cute.flat_divide(cute.make_identity_tensor((self.cta_m, self.cta_n)), epi_tile)
                tCrd = thr.partition_D(cD)
                pbase = sA.iterator.toint()
                for j in cutlass.range_constexpr(n_sub):
                    _cx.partition_and_copy(thr, acc_epi[None, None, 0, j], rAcc)
                    cute.arch.fence_view_async_tmem_load()
                    crd = tCrd[(None, None, None, 0, j)]
                    for i in cutlass.range_constexpr(cute.size(rAcc)):
                        a = pbase + (crd[i][1] * Int32(self.cta_m) + crd[i][0]) * Int32(4)
                        cute.arch.inline_ptx("st.shared.f32 [{$r0}], {$r1};", read_only_args=[a, rAcc[i]])
                cute.arch.mbarrier_arrive(bar_tmem)                # MMA warp may dealloc
                cute.arch.fence_proxy("async.shared", space="cta")  # generic smem writes -> the bulk-copy proxy
                cute.arch.barrier(barrier_id=1, number_of_threads=128)
                n0 = bidx * Int32(self.cta_m)
                nv = Int32(self.n_out) - n0
                nv = nv if nv < Int32(self.cta_m) else Int32(self.cta_m)
                m = nblk * Int32(self.cta_n) + epi_tid
                if (epi_tid < Int32(self.cta_n)) & (m < mC.shape[1]):
                    ga = (mC.iterator + (bidz * Int32(self.y_batch) + m * Int32(self.y_row) + n0)).toint()
                    cute.arch.inline_ptx(
                        "cp.reduce.async.bulk.global.shared::cta.bulk_group.add.f32 [{$r0}], [{$r1}], {$r2};",
                        read_only_args=[ga, pbase + epi_tid * Int32(self.cta_m * 4), nv * Int32(4)])
                    cute.arch.inline_ptx("cp.async.bulk.commit_group;")
                    cute.arch.inline_ptx("cp.async.bulk.wait_group 0;")
                if cutlass.const_expr(IKET):
                    _iket.range_pop()
            elif cutlass.const_expr(self.red):
                # each accumulator element's (output column n, row m) from the same TMEM-load partition of an identity
                # tensor; the lanes of a warp hold consecutive n, so per element index the warp's reds coalesce
                cD = cute.flat_divide(cute.make_identity_tensor((self.cta_m, self.cta_n)), epi_tile)
                tCrd = thr.partition_D(cD)
                n0 = bidx * Int32(self.cta_m)
                for j in cutlass.range_constexpr(n_sub):
                    _cx.partition_and_copy(thr, acc_epi[None, None, 0, j], rAcc)
                    cute.arch.fence_view_async_tmem_load()
                    crd = tCrd[(None, None, None, 0, j)]
                    for i in cutlass.range_constexpr(cute.size(rAcc)):
                        n = n0 + crd[i][0]
                        m = crd[i][1]
                        if (m < mC.shape[1]) & (n < Int32(self.n_out)):
                            addr = (mC.iterator + (bidz * Int32(self.y_batch) + m * Int32(self.y_row) + n)).toint()
                            cute.arch.inline_ptx("red.relaxed.gpu.global.add.f32 [{$r0}], {$r1};",
                                                 read_only_args=[addr, rAcc[i]])
                cute.arch.mbarrier_arrive(bar_tmem)                # MMA warp may dealloc
                if cutlass.const_expr(IKET):
                    _iket.range_pop()
            elif cutlass.const_expr(self.dsm):
                # stage the FP32 partial in this CTA's A ring (every MMA has completed: the ring is free) as [m][n]
                cD = cute.flat_divide(cute.make_identity_tensor((self.cta_m, self.cta_n)), epi_tile)
                tCrd = thr.partition_D(cD)
                pbase = sA.iterator.toint()
                for j in cutlass.range_constexpr(n_sub):
                    _cx.partition_and_copy(thr, acc_epi[None, None, 0, j], rAcc)
                    cute.arch.fence_view_async_tmem_load()
                    crd = tCrd[(None, None, None, 0, j)]
                    for i in cutlass.range_constexpr(cute.size(rAcc)):
                        if cutlass.const_expr(self.swap):              # MMA M = the activation row
                            a = pbase + (crd[i][0] * Int32(self.pitch) + crd[i][1]) * Int32(4)
                        else:
                            a = pbase + (crd[i][1] * Int32(self.pitch) + crd[i][0]) * Int32(4)
                        cute.arch.inline_ptx("st.shared.f32 [{$r0}], {$r1};", read_only_args=[a, rAcc[i]])
                cute.arch.mbarrier_arrive(bar_tmem)                # MMA warp may dealloc
                if cutlass.const_expr(IKET):
                    _iket.range_pop()
            elif cutlass.const_expr(self.ksplit > 1):
                tile_id = bidz * Int32(self.tiles) + bidx
                tiled_p = cute.make_tiled_copy_D(cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), Float32), tc_copy)
                thr_p = tiled_p.get_slice(epi_tid)
                rP = _cx.allocate(Float32, cute.AddressSpace.rmem, rl, alignment=32)
                for j in cutlass.range_constexpr(n_sub):            # 1. this split's partial -> global
                    _cx.partition_and_copy(thr, acc_epi[None, None, 0, j], rAcc)
                    cute.arch.fence_view_async_tmem_load()
                    gPs = cute.flat_divide(mP[None, None, bidy, tile_id], epi_tile)
                    _cx.partition_and_copy(thr_p, rAcc, gPs[None, None, 0, j])
                old = cute.arch.atomic_add(mSem.iterator + (tile_id * 128 + epi_tid), Int32(1),
                                           sem="acq_rel", scope="gpu")
                if old == self.ksplit - 1:                         # 2. last arriver: fixed-order combine + store
                    for j in cutlass.range_constexpr(n_sub):
                        for s in cutlass.range_constexpr(self.ksplit):
                            gPs = cute.flat_divide(mP[None, None, s, tile_id], epi_tile)
                            if cutlass.const_expr(s == 0):
                                _cx.partition_and_copy(thr_p, gPs[None, None, 0, j], rAcc)
                            else:
                                _cx.partition_and_copy(thr_p, gPs[None, None, 0, j], rP)
                                rAcc.store(rAcc.load() + rP.load())
                        if cutlass.const_expr(self.out_dtype is Float8E4M3FN):
                            # FP8 out (the absorbed query): through BF16 first, as the reference's BF16 bmm output is quantized
                            rD.store(rAcc.load().to(BFloat16).to(Float32).to(mC.element_type))
                        else:
                            rD.store(rAcc.load().to(mC.element_type))
                        _cx.partition_and_copy(thr, rD, gD_epi[None, None, 0, j])
                    mSem[tile_id * 128 + epi_tid] = Int32(0)
                cute.arch.mbarrier_arrive(bar_tmem)                # MMA warp may dealloc
                if cutlass.const_expr(IKET):
                    _iket.range_pop()
            else:
                if cutlass.const_expr(self.lnq or self.push_rank >= 0):
                    cD = cute.flat_divide(cute.make_identity_tensor((self.cta_m, self.cta_n)), epi_tile)
                    tCrd = thr.partition_D(cD)
                for j in cutlass.range_constexpr(n_sub):
                    _cx.partition_and_copy(thr, acc_epi[None, None, 0, j], rAcc)
                    cute.arch.fence_view_async_tmem_load()
                    if cutlass.const_expr(self.lnq):
                        crd = tCrd[(None, None, None, 0, j)]
                        for i in cutlass.range_constexpr(cute.size(rAcc)):
                            rAcc[i] = rAcc[i] * rq_s[crd[i][1]]
                    if cutlass.const_expr(self.out_dtype is Float8E4M3FN):
                        # FP8 out (the absorbed query): through BF16 first, as the reference's BF16 bmm output is quantized
                        rD.store(rAcc.load().to(BFloat16).to(Float32).to(mC.element_type))
                    else:
                        rD.store(rAcc.load().to(mC.element_type))
                    _cx.partition_and_copy(thr, rD, gD_epi[None, None, 0, j])
                    if cutlass.const_expr(self.push_rank >= 0):
                        # stage the BF16 values [m][n] (pitch cta_m) in the A ring (every MMA has completed)
                        crd = tCrd[(None, None, None, 0, j)]
                        sT = cute.make_tensor(cute.recast_ptr(sA.iterator, dtype=BFloat16),
                                              cute.make_layout((self.cta_n * self.cta_m,)))
                        for i in cutlass.range_constexpr(cute.size(rD)):
                            sT[crd[i][1] * Int32(self.cta_m) + crd[i][0]] = rD[i]
                cute.arch.mbarrier_arrive(bar_tmem)                # MMA warp may dealloc
                if cutlass.const_expr(self.push_rank >= 0):
                    # 16-byte chunks of the staged tile -> the slice owner's scatter buffer [rank][m][n % slice]
                    cute.arch.barrier(barrier_id=1, number_of_threads=128)
                    PSL = self.n_out if self.push_mc else self.n_out // self.push_world
                    QC = self.cta_m // 8                           # chunks per tile row
                    n0 = bidx * Int32(self.cta_m)
                    pown = Int32(0) if self.push_mc else n0 // Int32(PSL)
                    pbase = sA.iterator.toint()
                    nrows = mC.shape[1]
                    nrows = nrows if nrows < Int32(self.cta_n) else Int32(self.cta_n)
                    dst0 = mPush[pown] + Int64(2) * (Int64(self.push_rank * self.push_maxr * PSL)
                                                     + (n0 - pown * Int32(PSL)).to(Int64))
                    for pc in cutlass.range(epi_tid, nrows * Int32(QC), 128, unroll=1):
                        pm = pc // Int32(QC)
                        pq = pc - pm * Int32(QC)
                        w0, w1, w2, w3 = cute.arch.inline_ptx(
                            "ld.shared.v4.b32 {{$w0}, {$w1}, {$w2}, {$w3}}, [{$r0}];",
                            write_only_types=[Int32, Int32, Int32, Int32],
                            read_only_args=[pbase + (pm * Int32(self.cta_m) + pq * Int32(8)) * Int32(2)])
                        dst = dst0 + Int64(2) * (pm.to(Int64) * Int64(PSL) + (pq * Int32(8)).to(Int64))
                        if cutlass.const_expr(self.push_mc):
                            cute.arch.inline_ptx("multimem.st.relaxed.sys.global.v4.f32 [{$r0}], {{$r1}, {$r2}, {$r3}, {$r4}};",
                                                 read_only_args=[dst, _sanitize(w0), _sanitize(w1), _sanitize(w2),
                                                                 _sanitize(w3)])
                        else:
                            cute.arch.inline_ptx("st.relaxed.sys.global.v4.b32 [{$r0}], {{$r1}, {$r2}, {$r3}, {$r4}};",
                                                 read_only_args=[dst, _sanitize(w0), _sanitize(w1), _sanitize(w2),
                                                                 _sanitize(w3)])
                if cutlass.const_expr(IKET):
                    _iket.range_pop()
        if cutlass.const_expr(self.pdl and self.late_trigger):
            if warp_idx >= 4:
                cute.arch.griddepcontrol_launch_dependents()
        if cutlass.const_expr(self.dsm):
            cute.arch.cluster_arrive()                             # release this CTA's partial (smem)
            cute.arch.cluster_wait()                               # acquire every split's
            if cutlass.const_expr(IKET):
                _iket.range_push("ge_dsm")
            self.dsm_reduce(sA.iterator.toint(), mC, tidx, bidx, bidy, bidz)
            if cutlass.const_expr(IKET):
                _iket.range_pop()
            cute.arch.cluster_arrive()                             # every DSMEM read of the cluster is done
            cute.arch.cluster_wait()
        if cutlass.const_expr(IKET):
            _iket.range_pop()

    @cute.jit
    def dsm_reduce(self, pbase, mC, tidx, bidx, bidy, bidz):
        """CTA `bidy` of the tile's cluster sums float4 quads [r F / ks, (r + 1) F / ks) of the F = rows x cta_m / 4
        valid quads (consecutive threads: consecutive n of one row -> coalesced stores) over every split's partial."""
        Q = (self.cta_n if self.swap else self.cta_m) // 4    # float4 quads of output columns per tile row
        nv = mC.shape[0] if self.swap else mC.shape[1]           # valid activation rows
        rmax = self.cta_m if self.swap else self.cta_n
        nv = nv if nv < Int32(rmax) else Int32(rmax)
        F = nv * Int32(Q)
        f0 = (bidy * F) // Int32(self.ksplit)
        f1 = ((bidy + 1) * F) // Int32(self.ksplit)
        n0 = bidx * Int32(self.cta_n if self.swap else self.cta_m)
        odt = mC.element_type
        for f in cutlass.range(f0 + tidx, f1, 256, unroll=1):
            m = f // Int32(Q)
            q = f - m * Int32(Q)
            a = pbase + (m * Int32(self.pitch) + q * Int32(4)) * Int32(4)
            acc = cute.make_rmem_tensor((4,), Float32)
            acc.fill(0.0)
            for s in cutlass.range_constexpr(self.ksplit):
                ra = cute.arch.inline_ptx("mapa.shared::cluster.u32 {$w0}, {$r0}, {$r1};", write_only_types=[Int32],
                                          read_only_args=[a, Int32(s)])
                v = cute.arch.inline_ptx("ld.shared::cluster.v4.f32 {{$w0}, {$w1}, {$w2}, {$w3}}, [{$r0}];",
                                         write_only_types=[Float32, Float32, Float32, Float32], read_only_args=[ra])
                for c in cutlass.range_constexpr(4):
                    acc[c] = acc[c] + v[c]
            n = n0 + q * Int32(4)
            if n < Int32(self.n_out):
                yv = cute.make_rmem_tensor((4,), odt)
                for c in cutlass.range_constexpr(4):
                    yv[c] = acc[c].to(odt)
                dst = cute.make_tensor((mC.iterator + (bidz * Int32(self.y_batch) + m * Int32(self.y_row) + n)).align(
                    odt.width // 2), cute.make_layout((4,)))
                cute.autovec_copy(yv, dst)

    @cute.jit
    def kv_job(self, mB, mCS, mPos, mKn, mLoc, mPfkv, bidx, bidy):
        """lnq, warp 3: LatentNorms' kv half for the rows m = cid + j * ncta of this CTA (cid = its linear index): the
        pool row kv[loc[m]] = fp8(bf16(rmsnorm(bf16(u_kv)) * k_norm)) | fp8(rope(bf16(u_rope), pos[m])) (lane l: latent
        columns 16 l .. 16 l + 15, rope pair l). k_norm, slots, positions and cos / sin have no producer in this chain:
        loaded before the PDL wait; u after it."""
        lane = cute.arch.lane_idx()
        cid = bidy * Int32(self.tiles) + bidx
        nrows = mB.shape[0]
        wk = cute.make_rmem_tensor((16,), BFloat16)
        cute.autovec_copy(cute.make_tensor((mKn.iterator + lane * Int32(16)).align(32), cute.make_layout((16,))), wk)
        oks, mss, slots, cvs, svs = [], [], [], [], []
        for j in cutlass.range_constexpr(self.kv_rows):
            m = cid + Int32(j * self.ncta)
            ok = m < nrows
            ms = m if ok else Int32(0)
            p = mPos[ms].to(Int32)
            oks.append(ok)
            mss.append(ms)
            slots.append(mLoc[ms])
            cvs.append(mCS[p * Int32(64) + lane])
            svs.append(mCS[p * Int32(64) + Int32(32) + lane])
        cute.arch.griddepcontrol_wait()
        kvb = cute.recast_ptr(mPfkv.iterator, dtype=Float8E4M3FN)
        for j in cutlass.range_constexpr(self.kv_rows):
            if oks[j]:
                ub = mB.iterator + mss[j] * Int32(self.x_row)
                xk32 = cute.make_rmem_tensor((16,), Float32)
                cute.autovec_copy(cute.make_tensor((ub + (Int32(2048) + lane * Int32(16))).align(16),
                                                   cute.make_layout((16,))), xk32)
                xr32 = cute.make_rmem_tensor((2,), Float32)
                cute.autovec_copy(cute.make_tensor((ub + (Int32(2560) + lane * Int32(2))).align(8),
                                                   cute.make_layout((2,))), xr32)
                xk = cute.make_rmem_tensor((16,), BFloat16)              # u rounded to BF16 first (the baseline's
                for c in cutlass.range_constexpr(16):                    # linear output), as LatentNorms
                    xk[c] = xk32[c].to(BFloat16)
                xr = cute.make_rmem_tensor((2,), BFloat16)
                xr[0] = xr32[0].to(BFloat16)
                xr[1] = xr32[1].to(BFloat16)
                sk = Float32(0.0)
                for c in cutlass.range_constexpr(16):
                    v = xk[c].to(Float32)
                    sk = sk + v * v
                tot = cute.arch.warp_reduction(sk, operator.add)
                rk = cute.math.rsqrt(tot / Float32(512.0) + Float32(self.eps))
                rowb = slots[j] * cutlass.Int64(576)
                yk = cute.make_rmem_tensor((16,), Float8E4M3FN)
                for c in cutlass.range_constexpr(16):
                    yk[c] = ((xk[c].to(Float32) * rk) * wk[c].to(Float32)).to(BFloat16).to(Float32).to(Float8E4M3FN)
                cute.autovec_copy(yk, cute.make_tensor((kvb + (rowb + (lane * Int32(16)).to(cutlass.Int64))).align(16),
                                                       cute.make_layout((16,))))
                x0 = xr[0].to(Float32)
                x1 = xr[1].to(Float32)
                yr = cute.make_rmem_tensor((2,), Float8E4M3FN)
                yr[0] = (x0 * cvs[j] - x1 * svs[j]).to(Float8E4M3FN)
                yr[1] = (x1 * cvs[j] + x0 * svs[j]).to(Float8E4M3FN)
                cute.autovec_copy(yr, cute.make_tensor(
                    (kvb + (rowb + (Int32(512) + lane * Int32(2)).to(cutlass.Int64))).align(2), cute.make_layout((2,))))

    @cute.jit
    def rope_job(self, mQR, mQ8, mCS, mPos, epi_tid, bidx, bidz):
        """q8[m, l, n_out + 2j + {0, 1}] = fp8(rope(X[m, l, K + 2j + {0, 1}])) for this tile's pairs j (interleaved,
        non-NeoX; cos / sin = cs[pos * 64 + j], cs[pos * 64 + 32 + j]). The positions and the cos / sin cache have no
        producer in this chain (graph inputs / constants), so their loads go out before the PDL wait; X after it.
        Every thread's U items are loaded together (no serial load round trips)."""
        PR = 32 // self.tiles
        U = (self.cta_n * PR + 127) // 128
        items = mQR.shape[0] * Int32(PR)
        ms, js, cv, sv = [], [], [], []
        for u in cutlass.range_constexpr(U):
            f = epi_tid + Int32(128 * u)
            fs = f if f < items else Int32(0)
            m = fs // Int32(PR)
            jj = bidx * Int32(PR) + (fs - m * Int32(PR))
            p = mPos[m].to(Int32)
            ms.append(m)
            js.append(jj)
            cv.append(mCS[p * 64 + jj])
            sv.append(mCS[p * 64 + 32 + jj])
        cute.arch.griddepcontrol_wait()
        x0s, x1s = [], []
        for u in cutlass.range_constexpr(U):
            x0s.append(mQR[ms[u], 2 * js[u], bidz].to(Float32))
            x1s.append(mQR[ms[u], 2 * js[u] + 1, bidz].to(Float32))
        for u in cutlass.range_constexpr(U):
            if epi_tid + Int32(128 * u) < items:
                mQ8[ms[u], 2 * js[u], bidz] = (x0s[u] * cv[u] - x1s[u] * sv[u]).to(mQ8.element_type)
                mQ8[ms[u], 2 * js[u] + 1, bidz] = (x1s[u] * cv[u] + x0s[u] * sv[u]).to(mQ8.element_type)

@cute.jit
def _sanitize(w: Int32) -> Int32:
    """Both BF16 halves: -0.0 (0x8000) -> +0.0 (the seam's sentinel is two -0.0 halves)."""
    return cute.arch.inline_ptx(
        "{\n.reg .pred p, q;\n.reg .b32 lo, hi, r;\nand.b32 lo, {$r0}, 0xffff;\nand.b32 hi, {$r0}, 0xffff0000;\n"
        "setp.eq.u32 p, lo, 0x8000;\nsetp.eq.u32 q, hi, 0x80000000;\nmov.b32 r, {$r0};\n"
        "@p and.b32 r, r, 0xffff0000;\n@q and.b32 r, r, 0x0000ffff;\nmov.b32 {$w0}, r;\n}",
        write_only_types=[Int32], read_only_args=[w])


def fake_flat(dtype, n=None, align=16):
    n = cute.sym_int() if n is None else n
    return cute.runtime.make_fake_compact_tensor(dtype, (n,), stride_order=(0,), assumed_align=align)


def compile_gemm(g: Gemm, x_dtype=BFloat16):
    """k(W, X, Y, P, S, CS, POS, PFS, PFKV, KN, LOC, ZB, rows): CS (FP32 cos / sin cache) and POS (Int64 positions) are
    read only by rope / qrope / lnq, PFS (Int32 slots) only by kv_pf, PFKV (bytes) by kv_pf / w_pf / lnq (the pool),
    KN (BF16 k_norm) / LOC (Int64 out_cache_loc) only by lnq, ZB (bytes) only by zero_buf."""
    stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
    return cute.compile(g, fake_flat(BFloat16), fake_flat(x_dtype), fake_flat(g.out_dtype), fake_flat(Float32),
                        fake_flat(Int32), fake_flat(Float32), fake_flat(cutlass.Int64, align=8), fake_flat(Int32),
                        fake_flat(cutlass.Uint8), fake_flat(BFloat16), fake_flat(cutlass.Int64, align=8),
                        fake_flat(cutlass.Uint8), fake_flat(cutlass.Int64, align=8), Int32(1), stream,
                        options='--enable-tvm-ffi')
