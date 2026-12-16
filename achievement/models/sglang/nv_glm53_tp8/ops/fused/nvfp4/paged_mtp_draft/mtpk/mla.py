"""Sparse MLA over each row's selected KV slots (FP8 cache, warp-level MMA), ported from the batch-1 fused operator's
AttnMlaSplit (glm_idx_layer_kernel/attn_full/kernels.py: its counter-combine form with the bulk row gather) to physical
slots from the selection: every slot the selection holds is a pool slot, -1 past the row's valid count.

compp BF16 [M, H, 512] = softmax_j(scale * <q8[m, h], kv8[sel[m, j]]>) . kv8[sel[m, j], :512]

One CTA per (row, split of T slots); per CTA:
  gather   thread t < T bulk-copies (cp.async.bulk) slot t's 576-byte KV row into a padded shared stage
  logits   warp w: 16 slots x 8 heads, mma.sync m16n8k32 FP8 (A = stage rows via ldmatrix, B = the lane-packed query)
  softmax  per head over the split (masked past the valid count), probabilities in F16, split statistics (max, sum)
  values   warp w: 4 tiles of 16 latent dims, ldmatrix.trans.b8 of the FP8 rows -> F16, mma.sync m16n8k16 F16
  combine  partials + statistics to global; the row's last CTA (CTA barrier + one acq_rel counter add) merges the S
           splits and writes BF16; the counter is reset for the next call
"""
from __future__ import annotations

import cutlass
import cutlass.cute as cute
from cutlass import BFloat16, Float8E4M3FN, Float32, Int32
from cutlass.cute.nvgpu import warp as _warp

import os

from . import fp
from .common import WARP, dsmem_ld_f32

IKET = bool(int(os.environ.get("MLA_IKET", "0")))


@cute.jit
def _push(name: cutlass.Constexpr[str]):
    if cutlass.const_expr(IKET):
        cute.experimental.iket.range_push(name)


@cute.jit
def _pop():
    if cutlass.const_expr(IKET):
        cute.experimental.iket.range_pop()

Float16 = cutlass.Float16
MMA_ROWS_A, MMA_ROWS_B, MMA_K = 16, 8, 32
BF_K = 16
KV_ROW_WORDS = 144
NEG = -3.0e38
LDSM_X4_B16 = "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{$w0}, {$w1}, {$w2}, {$w3}}, [{$r0}];"
LDSM_T_B8 = "ldmatrix.sync.aligned.m16n16.x2.trans.shared.b8 {{$w0}, {$w1}, {$w2}, {$w3}}, [{$r0}];"
LD_V4_GPU = "ld.relaxed.gpu.global.v4.b32 {{$w0}, {$w1}, {$w2}, {$w3}}, [{$r0}];"
CP_ASYNC_BULK_ROW = ("{ .reg .u64 g; cvta.to.global.u64 g, {$r1}; "
                     "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [{$r0}], [g], 576, [{$r2}]; }")


@cute.jit
def bulk_copy_row(dst_smem: cute.Pointer, src_gmem: cute.Pointer, mbar: cute.Pointer):
    cute.arch.inline_ptx(CP_ASYNC_BULK_ROW, read_only_args=[dst_smem.toint(), src_gmem.toint(), mbar.toint()])


class MlaSplit:
    def __init__(self, H: int, row_bytes: int, latent: int, topk: int, softmax_scale: float, split: int = 128):
        assert H == MMA_ROWS_B and row_bytes % MMA_K == 0 and latent % MMA_ROWS_A == 0
        self.H, self.row, self.latent, self.topk, self.scale = H, row_bytes, latent, topk, float(softmax_scale)
        self.T = split
        self.S = topk // split
        self.KB = row_bytes // MMA_K                      # 18 key chunks of 32 bytes
        self.TILES = split // MMA_ROWS_A                  # 16-slot logits tiles, one per warp
        self.CH = split // MMA_K                          # 32-slot value chunks
        self.DT = latent // MMA_ROWS_A                    # 16-dim value tiles (32)
        self.WARPS = self.TILES
        self.THREADS = WARP * self.WARPS
        assert self.DT % self.WARPS == 0 and (self.H * latent) % (4 * self.THREADS) == 0 and split <= self.THREADS
        self.DPW = self.DT // self.WARPS
        self.GRP = self.H * latent // (4 * self.THREADS)
        self.STRIDE = row_bytes + 16                      # staged row stride (bytes), conflict-free ldmatrix
        self.SW = self.STRIDE // 4
        self.PS = split + 8                               # F16 probability row stride (elements)

    @cute.jit
    def __call__(self, q8p: cute.Tensor, kv32: cute.Tensor, sel: cute.Tensor, pos: cute.Tensor, compp: cute.Tensor,
                 part: cute.Tensor, stat: cute.Tensor, ctr: cute.Tensor, M: Int32, stream):
        tm8 = cute.make_tiled_mma(_warp.MmaFP8Op(Float8E4M3FN, Float32, (MMA_ROWS_A, MMA_ROWS_B, MMA_K)))
        tm16 = cute.make_tiled_mma(_warp.MmaF16BF16Op(Float16, Float32, (MMA_ROWS_A, MMA_ROWS_B, BF_K)))
        self.kernel(q8p, kv32, sel, pos, compp, part, stat, ctr, tm8, tm16).launch(
            grid=[M * self.S, 1, 1], block=[self.THREADS, 1, 1], stream=stream, use_pdl=True)

    @cute.kernel
    def kernel(self, q8p: cute.Tensor, kv32: cute.Tensor, sel: cute.Tensor, pos: cute.Tensor, compp: cute.Tensor,
               part: cute.Tensor, stat: cute.Tensor, ctr: cute.Tensor, tm8: cute.TiledMma, tm16: cute.TiledMma):
        tid, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        lane, warp = cute.arch.lane_idx(), cute.arch.warp_idx()
        m = bidx // self.S
        c = bidx - m * self.S
        j0 = c * self.T
        smem = cutlass.utils.SmemAllocator()

        @cute.struct
        class GatherStorage:
            gbar: cute.struct.MemRange[cutlass.Int64, 1]
        gst = smem.allocate(GatherStorage)
        gbar = gst.gbar.data_ptr()
        stage = smem.allocate_tensor(Int32, cute.make_layout((self.T * self.SW,)), byte_alignment=128)
        p16 = smem.allocate_tensor(Float16, cute.make_layout((self.H * self.PS,)), byte_alignment=16)
        red = smem.allocate_tensor(Float32, cute.make_layout((2 * self.WARPS * self.H,)), byte_alignment=16)
        sOld = smem.allocate_tensor(Int32, cute.make_layout((4,)), byte_alignment=16)
        sstat = smem.allocate_tensor(Float32, cute.make_layout((self.S * 16,)), byte_alignment=16)
        neg = Float32(NEG)
        p = pos[m].to(Int32)
        count = (p + 1) if (p + 1) < self.topk else Int32(self.topk)
        live = count - j0
        live = live if live > 0 else Int32(0)
        live = live if live < self.T else Int32(self.T)
        if tid == 0:
            cute.arch.mbarrier_init(gbar, 1)
            cute.arch.mbarrier_init_fence()
            cute.arch.mbarrier_arrive_and_expect_tx(gbar, Int32(self.T * KV_ROW_WORDS * 4))
        cute.arch.barrier()
        cute.arch.griddepcontrol_wait()
        cute.arch.griddepcontrol_launch_dependents()
        thr8 = tm8.get_slice(lane)
        if live > 0:
            rBs = []
            for kb in cutlass.range_constexpr(self.KB):
                rb = tm8.make_fragment_B(thr8.partition_B(cute.make_tensor(q8p.iterator, cute.make_layout((MMA_ROWS_B, MMA_K)))))
                srcB = cute.make_tensor((q8p.iterator + ((m * self.KB + kb) * WARP + lane) * 8).align(8),
                                        cute.make_layout(((4, 2), 1, 1)))
                cute.autovec_copy(srcB, rb)
                rBs.append(rb)
            if tid < self.T:
                sv = sel[m * self.topk + j0 + tid]
                rowi = sv if sv > 0 else Int32(0)
                bulk_copy_row(stage.iterator + tid * self.SW, kv32.iterator + rowi * KV_ROW_WORDS, gbar)
            cute.arch.mbarrier_wait(gbar, Int32(0))
            # --- logits of the warp's 16 slots x 8 heads
            idc8 = thr8.partition_C(cute.make_identity_tensor((MMA_ROWS_A, MMA_ROWS_B)))
            c00 = idc8[((0, 0), 0, 0)]
            c11 = idc8[((1, 1), 0, 0)]
            row0, h0 = c00[0], c00[1]
            row1, h1 = c11[0], c11[1]
            rC = tm8.make_fragment_C(thr8.partition_C(cute.make_tensor(part.iterator, cute.make_layout((MMA_ROWS_A, MMA_ROWS_B)))))
            rC.fill(0.0)
            r32 = cute.make_rmem_tensor((4,), Int32)
            rA = cute.make_tensor(cute.recast_ptr(r32.iterator, dtype=Float8E4M3FN), cute.make_layout(((4, 2, 2), 1, 1)))
            trow = warp * MMA_ROWS_A + (lane & 15)
            for kb in cutlass.range_constexpr(self.KB):
                addr = (stage.iterator + (trow * self.SW + kb * 8 + (lane >> 4) * 4)).toint()
                w0, w1, w2, w3 = cute.arch.inline_ptx(LDSM_X4_B16, write_only_types=[Int32, Int32, Int32, Int32],
                                                      read_only_args=[addr])
                r32[0] = w0
                r32[1] = w1
                r32[2] = w2
                r32[3] = w3
                cute.gemm(tm8, rC, rA, rBs[kb], rC)
            # --- scale, mask, per-head max / sum of exp over the split, probabilities to shared F16
            sc = Float32(self.scale)
            t0 = warp * MMA_ROWS_A + row0
            t1 = warp * MMA_ROWS_A + row1
            ok0 = t0 < live
            ok1 = t1 < live
            l00 = (rC[((0, 0), 0, 0)] * sc) if ok0 else neg
            l10 = (rC[((1, 0), 0, 0)] * sc) if ok0 else neg
            l01 = (rC[((0, 1), 0, 0)] * sc) if ok1 else neg
            l11 = (rC[((1, 1), 0, 0)] * sc) if ok1 else neg
            mx0 = cute.arch.fmax(l00, l01)
            mx1 = cute.arch.fmax(l10, l11)
            for off in cutlass.range_constexpr(3):
                mx0 = cute.arch.fmax(mx0, cute.arch.shuffle_sync_bfly(mx0, offset=4 << off, mask=-1, mask_and_clamp=31))
                mx1 = cute.arch.fmax(mx1, cute.arch.shuffle_sync_bfly(mx1, offset=4 << off, mask=-1, mask_and_clamp=31))
            if lane < 4:
                red[warp * self.H + h0] = mx0
                red[warp * self.H + h1] = mx1
            cute.arch.barrier()
            M0 = red[h0]
            M1 = red[h1]
            for w in cutlass.range_constexpr(1, self.WARPS):
                M0 = cute.arch.fmax(M0, red[w * self.H + h0])
                M1 = cute.arch.fmax(M1, red[w * self.H + h1])
            e00 = cute.math.exp(l00 - M0)
            e10 = cute.math.exp(l10 - M1)
            e01 = cute.math.exp(l01 - M0)
            e11 = cute.math.exp(l11 - M1)
            s0 = e00 + e01
            s1 = e10 + e11
            for off in cutlass.range_constexpr(3):
                s0 = s0 + cute.arch.shuffle_sync_bfly(s0, offset=4 << off, mask=-1, mask_and_clamp=31)
                s1 = s1 + cute.arch.shuffle_sync_bfly(s1, offset=4 << off, mask=-1, mask_and_clamp=31)
            if lane < 4:
                red[self.WARPS * self.H + warp * self.H + h0] = s0
                red[self.WARPS * self.H + warp * self.H + h1] = s1
            p16[h0 * self.PS + t0] = e00.to(Float16)
            p16[h1 * self.PS + t0] = e10.to(Float16)
            p16[h0 * self.PS + t1] = e01.to(Float16)
            p16[h1 * self.PS + t1] = e11.to(Float16)
            cute.arch.barrier()
            if tid < self.H:
                ssum = red[self.WARPS * self.H + tid]
                smax = red[tid]
                for w in cutlass.range_constexpr(1, self.WARPS):
                    ssum = ssum + red[self.WARPS * self.H + w * self.H + tid]
                    smax = cute.arch.fmax(smax, red[w * self.H + tid])
                stat[(m * self.S + c) * 16 + tid] = smax
                stat[(m * self.S + c) * 16 + 8 + tid] = ssum
            # --- partial O = P x V on the F16 MMA; warp w owns value tiles w * DPW .. + DPW - 1 (16 dims each)
            thr16 = tm16.get_slice(lane)
            idc16 = thr16.partition_C(cute.make_identity_tensor((MMA_ROWS_A, MMA_ROWS_B)))
            d00 = idc16[((0, 0), 0, 0)]
            d11 = idc16[((1, 1), 0, 0)]
            vr0, vh0 = d00[0], d00[1]
            vr1, vh1 = d11[0], d11[1]
            dummy16 = cute.make_tensor(part.iterator, cute.make_layout((MMA_ROWS_A, MMA_ROWS_B)))
            rOs = []
            for i in cutlass.range_constexpr(self.DPW):
                ro = tm16.make_fragment_C(thr16.partition_C(dummy16))
                ro.fill(0.0)
                rOs.append(ro)
            r32v = cute.make_rmem_tensor((4,), Int32)
            rA8 = cute.make_tensor(cute.recast_ptr(r32v.iterator, dtype=Float8E4M3FN), cute.make_layout((16,)))
            rA16 = cute.make_rmem_tensor((16,), Float16)
            w16 = cute.make_tensor(cute.recast_ptr(rA16.iterator, dtype=Int32), cute.make_layout((8,)))
            rAa = cute.make_rmem_tensor((4,), Int32)
            rAb = cute.make_rmem_tensor((4,), Int32)
            fAa = cute.make_tensor(cute.recast_ptr(rAa.iterator, dtype=Float16), cute.make_layout(((2, 2, 2), 1, 1)))
            fAb = cute.make_tensor(cute.recast_ptr(rAb.iterator, dtype=Float16), cute.make_layout(((2, 2, 2), 1, 1)))
            rBa = tm16.make_fragment_B(thr16.partition_B(cute.make_tensor(p16.iterator, cute.make_layout((MMA_ROWS_B, BF_K)))))
            rBb = tm16.make_fragment_B(thr16.partition_B(cute.make_tensor(p16.iterator, cute.make_layout((MMA_ROWS_B, BF_K)))))
            pb0 = (lane >> 2) * self.PS + (lane & 3) * 4
            for i in cutlass.range_constexpr(self.DPW):
                dt = warp * self.DPW + i
                for ch in cutlass.range_constexpr(self.CH):
                    addr = (stage.iterator + ((ch * MMA_K + lane) * self.SW + dt * 4)).toint()
                    w0, w1, w2, w3 = cute.arch.inline_ptx(LDSM_T_B8, write_only_types=[Int32, Int32, Int32, Int32],
                                                          read_only_args=[addr])
                    r32v[0] = w0
                    r32v[1] = w1
                    r32v[2] = w2
                    r32v[3] = w3
                    rA16.store(rA8.load().to(Float16))
                    rAa[0] = w16[0]
                    rAa[1] = w16[2]
                    rAa[2] = w16[1]
                    rAa[3] = w16[3]
                    rAb[0] = w16[4]
                    rAb[1] = w16[6]
                    rAb[2] = w16[5]
                    rAb[3] = w16[7]
                    srcBa = cute.make_tensor((p16.iterator + (pb0 + ch * MMA_K)).align(8), cute.make_layout(((2, 2), 1, 1)))
                    cute.autovec_copy(srcBa, rBa)
                    srcBb = cute.make_tensor((p16.iterator + (pb0 + ch * MMA_K + 16)).align(8), cute.make_layout(((2, 2), 1, 1)))
                    cute.autovec_copy(srcBb, rBb)
                    cute.gemm(tm16, rOs[i], fAa, rBa, rOs[i])
                    cute.gemm(tm16, rOs[i], fAb, rBb, rOs[i])
            pbase = (m * self.S + c) * (self.H * self.latent)
            for i in cutlass.range_constexpr(self.DPW):
                dbase = (warp * self.DPW + i) * MMA_ROWS_A
                part[pbase + vh0 * self.latent + dbase + vr0] = rOs[i][((0, 0), 0, 0)]
                part[pbase + vh1 * self.latent + dbase + vr0] = rOs[i][((1, 0), 0, 0)]
                part[pbase + vh0 * self.latent + dbase + vr1] = rOs[i][((0, 1), 0, 0)]
                part[pbase + vh1 * self.latent + dbase + vr1] = rOs[i][((1, 1), 0, 0)]
        else:
            if tid < self.H:                                 # a split past the row's valid count: empty statistic
                stat[(m * self.S + c) * 16 + tid] = neg
                stat[(m * self.S + c) * 16 + 8 + tid] = Float32(0.0)
        # --- arrive; the last CTA of the row combines. The CTA barrier orders every thread's partial stores before
        # thread 0's acq_rel counter add (a release, cumulative: CUTLASS's semaphore pattern -- no per-thread gpu
        # fence, which would wait for each thread's own stores); in the last CTA, thread 0's acquire + the barrier
        # order the strong loads below.
        cute.arch.barrier()
        if tid == 0:
            sOld[0] = cute.arch.atomic_add(ctr.iterator + m, Int32(1), sem="acq_rel", scope="gpu")
        cute.arch.barrier()
        if sOld[0] == self.S - 1:
            sbase = (m * self.S) * 16
            for i in cutlass.range_constexpr((self.S * 16 + self.THREADS - 1) // self.THREADS):
                idx = i * self.THREADS + tid
                if idx < self.S * 16:
                    sstat[idx] = cute.arch.load(stat.iterator + (sbase + idx), Float32, sem="relaxed", scope="gpu")
            cute.arch.barrier()
            for g in cutlass.range_constexpr(self.GRP):
                o = (g * self.THREADS + tid) * 4
                h = o // self.latent
                vs = []
                for cc in cutlass.range_constexpr(self.S):
                    v = cute.arch.inline_ptx(
                        LD_V4_GPU, write_only_types=[Int32, Int32, Int32, Int32],
                        read_only_args=[(part.iterator + ((m * self.S + cc) * (self.H * self.latent) + o)).toint()])
                    vs.append(v)
                mx = neg
                for cc in cutlass.range_constexpr(self.S):
                    mx = cute.arch.fmax(mx, sstat[cc * 16 + h])
                tot = Float32(0.0)
                a0 = Float32(0.0)
                a1 = Float32(0.0)
                a2 = Float32(0.0)
                a3 = Float32(0.0)
                zero = Float32(0.0)
                for cc in cutlass.range_constexpr(self.S):
                    sm = sstat[cc * 16 + 8 + h]
                    alive = sm > zero
                    wgt = cute.math.exp(sstat[cc * 16 + h] - mx)
                    wgt = wgt if alive else zero
                    tot = tot + wgt * sm
                    v0, v1, v2, v3 = vs[cc]
                    a0 = a0 + wgt * (v0.bitcast(Float32) if alive else zero)
                    a1 = a1 + wgt * (v1.bitcast(Float32) if alive else zero)
                    a2 = a2 + wgt * (v2.bitcast(Float32) if alive else zero)
                    a3 = a3 + wgt * (v3.bitcast(Float32) if alive else zero)
                inv = Float32(1.0) / tot
                obase = m * (self.H * self.latent) + o
                ov = cute.make_rmem_tensor((4,), BFloat16)
                ov[0] = (a0 * inv).to(BFloat16)
                ov[1] = (a1 * inv).to(BFloat16)
                ov[2] = (a2 * inv).to(BFloat16)
                ov[3] = (a3 * inv).to(BFloat16)
                cute.autovec_copy(ov, cute.make_tensor((compp.iterator + obase).align(8), cute.make_layout((4,))))
            cute.arch.barrier()
            if tid == 0:
                cute.arch.store(ctr.iterator + m, Int32(0), sem="release", scope="gpu")


class MlaCluster(MlaSplit):
    """The sparse MLA with the split combine in distributed shared memory (the reference operator's push form): the
    S = topk / T CTAs of a row form ONE thread-block cluster. Every live CTA pushes its unnormalized partial O's dim
    slices straight into the owning peers' shared memory (st.async, counted by the owner's mbarrier transaction
    bytes) and its (max, sum) statistics to every peer; CTA rank k then reduces dims [k * SLICE, (k + 1) * SLICE) of
    every head from its local shared memory -- no global partials, no counter, no serial combine CTA. The hardware
    co-schedules a cluster, so the single wait cannot deadlock. A dead split (past the row's valid count) pushes
    nothing and still reduces its slice (n_live = ceil(count / T) peers push)."""

    def __init__(self, H: int, row_bytes: int, latent: int, topk: int, softmax_scale: float, split: int = 128,
                 q_late: bool = False):
        super().__init__(H, row_bytes, latent, topk, softmax_scale, split)
        # q_late: the query is the predecessor's output (the w_kc GEMM in the finish launch): load it after the wait
        self.q_late = bool(q_late)
        self.C = self.S
        assert self.C in (2, 4, 8, 16)
        self.SLICE = latent // self.C
        self.OPT = (self.H * self.SLICE) // self.THREADS
        assert self.OPT * self.THREADS == self.H * self.SLICE and self.OPT in (1, 2)
        self.RBYTES = self.H * self.SLICE * 4 + 64          # bytes one live peer sends one owner: its slice + (max | sum)

    @cute.jit
    def __call__(self, q8p: cute.Tensor, kv32: cute.Tensor, sel: cute.Tensor, pos: cute.Tensor, compp: cute.Tensor,
                 part: cute.Tensor, stat: cute.Tensor, ctr: cute.Tensor, M: Int32, stream):
        tm8 = cute.make_tiled_mma(_warp.MmaFP8Op(Float8E4M3FN, Float32, (MMA_ROWS_A, MMA_ROWS_B, MMA_K)))
        tm16 = cute.make_tiled_mma(_warp.MmaF16BF16Op(Float16, Float32, (MMA_ROWS_A, MMA_ROWS_B, BF_K)))
        self.kernel(q8p, kv32, sel, pos, compp, tm8, tm16).launch(
            grid=[M * self.S, 1, 1], block=[self.THREADS, 1, 1], cluster=[self.C, 1, 1], stream=stream, use_pdl=True)

    @cute.kernel
    def kernel(self, q8p: cute.Tensor, kv32: cute.Tensor, sel: cute.Tensor, pos: cute.Tensor, compp: cute.Tensor,
               tm8: cute.TiledMma, tm16: cute.TiledMma):
        tid, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        lane, warp = cute.arch.lane_idx(), cute.arch.warp_idx()
        m = bidx // self.S
        c = bidx - m * self.S
        rank_p = cute.arch.block_idx_in_cluster()
        j0 = c * self.T
        smem = cutlass.utils.SmemAllocator()

        @cute.struct
        class BarStorage:
            bars: cute.struct.MemRange[cutlass.Int64, 2]
        bst = smem.allocate(BarStorage)
        mbar = bst.bars.data_ptr()
        gbar = bst.bars.data_ptr() + 1
        rbuf = smem.allocate_tensor(Float32, cute.make_layout((self.C * self.H * self.SLICE,)), byte_alignment=16)
        rstat = smem.allocate_tensor(Float32, cute.make_layout((self.C * 16,)), byte_alignment=16)
        stage = smem.allocate_tensor(Int32, cute.make_layout((self.T * self.SW,)), byte_alignment=128)
        p16 = smem.allocate_tensor(Float16, cute.make_layout((self.H * self.PS,)), byte_alignment=16)
        red = smem.allocate_tensor(Float32, cute.make_layout((2 * self.WARPS * self.H,)), byte_alignment=16)
        sst = smem.allocate_tensor(Float32, cute.make_layout((16,)), byte_alignment=16)
        neg = Float32(NEG)
        p = pos[m].to(Int32)
        count = (p + 1) if (p + 1) < self.topk else Int32(self.topk)
        live = count - j0
        live = live if live > 0 else Int32(0)
        live = live if live < self.T else Int32(self.T)
        n_live = (count + self.T - 1) // self.T
        if tid == 0:
            cute.arch.mbarrier_init(mbar, 1)
            cute.arch.mbarrier_init(gbar, 1)
            cute.arch.mbarrier_init_fence()                     # visible to the async proxy and the peers' st.async
            cute.arch.mbarrier_arrive_and_expect_tx(mbar, n_live * self.RBYTES)
            cute.arch.mbarrier_arrive_and_expect_tx(gbar, Int32(self.T * KV_ROW_WORDS * 4))
        cute.arch.cluster_arrive_relaxed()                      # arrive early: this CTA's barriers are initialized ...
        thr8 = tm8.get_slice(lane)
        if cutlass.const_expr(self.q_late):
            cute.arch.griddepcontrol_wait()                     # the selection (and the query) are the predecessor's
            cute.arch.griddepcontrol_launch_dependents()
        rBs = []
        for kb in cutlass.range_constexpr(self.KB):             # the query: else written >= 2 grids back (pre-wait)
            rb = tm8.make_fragment_B(thr8.partition_B(cute.make_tensor(q8p.iterator, cute.make_layout((MMA_ROWS_B, MMA_K)))))
            srcB = cute.make_tensor((q8p.iterator + ((m * self.KB + kb) * WARP + lane) * 8).align(8),
                                    cute.make_layout(((4, 2), 1, 1)))
            cute.autovec_copy(srcB, rb)
            rBs.append(rb)
        if cutlass.const_expr(not self.q_late):
            cute.arch.griddepcontrol_wait()                     # the selection is the predecessor's output
            cute.arch.griddepcontrol_launch_dependents()
        cute.arch.cluster_wait()                                # ... before anyone pushes into a peer
        if live > 0:
            if tid < self.T:
                sv = sel[m * self.topk + j0 + tid]
                rowi = sv if sv > 0 else Int32(0)
                bulk_copy_row(stage.iterator + tid * self.SW, kv32.iterator + rowi * KV_ROW_WORDS, gbar)
            cute.arch.mbarrier_wait(gbar, Int32(0))
            # --- logits of the warp's 16 slots x 8 heads (A = staged rows via ldmatrix.x4, B = the query)
            idc8 = thr8.partition_C(cute.make_identity_tensor((MMA_ROWS_A, MMA_ROWS_B)))
            c00 = idc8[((0, 0), 0, 0)]
            c11 = idc8[((1, 1), 0, 0)]
            row0, h0 = c00[0], c00[1]
            row1, h1 = c11[0], c11[1]
            rC = tm8.make_fragment_C(thr8.partition_C(cute.make_tensor(rbuf.iterator, cute.make_layout((MMA_ROWS_A, MMA_ROWS_B)))))
            rC.fill(0.0)
            r32 = cute.make_rmem_tensor((4,), Int32)
            rA = cute.make_tensor(cute.recast_ptr(r32.iterator, dtype=Float8E4M3FN), cute.make_layout(((4, 2, 2), 1, 1)))
            trow = warp * MMA_ROWS_A + (lane & 15)
            for kb in cutlass.range_constexpr(self.KB):
                addr = (stage.iterator + (trow * self.SW + kb * 8 + (lane >> 4) * 4)).toint()
                w0, w1, w2, w3 = cute.arch.inline_ptx(LDSM_X4_B16, write_only_types=[Int32, Int32, Int32, Int32],
                                                      read_only_args=[addr])
                r32[0] = w0
                r32[1] = w1
                r32[2] = w2
                r32[3] = w3
                cute.gemm(tm8, rC, rA, rBs[kb], rC)
            # --- scale, mask, per-head max / sum of exp over the split, probabilities to shared F16
            sc = Float32(self.scale)
            t0 = warp * MMA_ROWS_A + row0
            t1 = warp * MMA_ROWS_A + row1
            ok0 = t0 < live
            ok1 = t1 < live
            l00 = (rC[((0, 0), 0, 0)] * sc) if ok0 else neg
            l10 = (rC[((1, 0), 0, 0)] * sc) if ok0 else neg
            l01 = (rC[((0, 1), 0, 0)] * sc) if ok1 else neg
            l11 = (rC[((1, 1), 0, 0)] * sc) if ok1 else neg
            mx0 = cute.arch.fmax(l00, l01)
            mx1 = cute.arch.fmax(l10, l11)
            for off in cutlass.range_constexpr(3):
                mx0 = cute.arch.fmax(mx0, cute.arch.shuffle_sync_bfly(mx0, offset=4 << off, mask=-1, mask_and_clamp=31))
                mx1 = cute.arch.fmax(mx1, cute.arch.shuffle_sync_bfly(mx1, offset=4 << off, mask=-1, mask_and_clamp=31))
            if lane < 4:
                red[warp * self.H + h0] = mx0
                red[warp * self.H + h1] = mx1
            cute.arch.barrier()
            M0 = red[h0]
            M1 = red[h1]
            for w in cutlass.range_constexpr(1, self.WARPS):
                M0 = cute.arch.fmax(M0, red[w * self.H + h0])
                M1 = cute.arch.fmax(M1, red[w * self.H + h1])
            e00 = cute.math.exp(l00 - M0)
            e10 = cute.math.exp(l10 - M1)
            e01 = cute.math.exp(l01 - M0)
            e11 = cute.math.exp(l11 - M1)
            s0 = e00 + e01
            s1 = e10 + e11
            for off in cutlass.range_constexpr(3):
                s0 = s0 + cute.arch.shuffle_sync_bfly(s0, offset=4 << off, mask=-1, mask_and_clamp=31)
                s1 = s1 + cute.arch.shuffle_sync_bfly(s1, offset=4 << off, mask=-1, mask_and_clamp=31)
            if lane < 4:
                red[self.WARPS * self.H + warp * self.H + h0] = s0
                red[self.WARPS * self.H + warp * self.H + h1] = s1
            p16[h0 * self.PS + t0] = e00.to(Float16)
            p16[h1 * self.PS + t0] = e10.to(Float16)
            p16[h0 * self.PS + t1] = e01.to(Float16)
            p16[h1 * self.PS + t1] = e11.to(Float16)
            cute.arch.barrier()
            if tid < self.H:                                    # the split's statistics: max and sum of exp per head
                ssum = red[self.WARPS * self.H + tid]
                smax = red[tid]
                for w in cutlass.range_constexpr(1, self.WARPS):
                    ssum = ssum + red[self.WARPS * self.H + w * self.H + tid]
                    smax = cute.arch.fmax(smax, red[w * self.H + tid])
                sst[tid] = smax
                sst[8 + tid] = ssum
            # --- partial O = P x V on the F16 MMA; warp w owns value tiles w * DPW .. + DPW - 1 (16 dims each)
            thr16 = tm16.get_slice(lane)
            idc16 = thr16.partition_C(cute.make_identity_tensor((MMA_ROWS_A, MMA_ROWS_B)))
            d00 = idc16[((0, 0), 0, 0)]
            d11 = idc16[((1, 1), 0, 0)]
            vr0, vh0 = d00[0], d00[1]
            vr1, vh1 = d11[0], d11[1]
            dummy16 = cute.make_tensor(rbuf.iterator, cute.make_layout((MMA_ROWS_A, MMA_ROWS_B)))
            rOs = []
            for i in cutlass.range_constexpr(self.DPW):
                ro = tm16.make_fragment_C(thr16.partition_C(dummy16))
                ro.fill(0.0)
                rOs.append(ro)
            r32v = cute.make_rmem_tensor((4,), Int32)
            rA8 = cute.make_tensor(cute.recast_ptr(r32v.iterator, dtype=Float8E4M3FN), cute.make_layout((16,)))
            rA16 = cute.make_rmem_tensor((16,), Float16)
            w16 = cute.make_tensor(cute.recast_ptr(rA16.iterator, dtype=Int32), cute.make_layout((8,)))
            rAa = cute.make_rmem_tensor((4,), Int32)
            rAb = cute.make_rmem_tensor((4,), Int32)
            fAa = cute.make_tensor(cute.recast_ptr(rAa.iterator, dtype=Float16), cute.make_layout(((2, 2, 2), 1, 1)))
            fAb = cute.make_tensor(cute.recast_ptr(rAb.iterator, dtype=Float16), cute.make_layout(((2, 2, 2), 1, 1)))
            rBa = tm16.make_fragment_B(thr16.partition_B(cute.make_tensor(p16.iterator, cute.make_layout((MMA_ROWS_B, BF_K)))))
            rBb = tm16.make_fragment_B(thr16.partition_B(cute.make_tensor(p16.iterator, cute.make_layout((MMA_ROWS_B, BF_K)))))
            pb0 = (lane >> 2) * self.PS + (lane & 3) * 4
            for i in cutlass.range_constexpr(self.DPW):
                dt = warp * self.DPW + i
                for ch in cutlass.range_constexpr(self.CH):
                    addr = (stage.iterator + ((ch * MMA_K + lane) * self.SW + dt * 4)).toint()
                    w0, w1, w2, w3 = cute.arch.inline_ptx(LDSM_T_B8, write_only_types=[Int32, Int32, Int32, Int32],
                                                          read_only_args=[addr])
                    r32v[0] = w0
                    r32v[1] = w1
                    r32v[2] = w2
                    r32v[3] = w3
                    rA16.store(rA8.load().to(Float16))
                    rAa[0] = w16[0]
                    rAa[1] = w16[2]
                    rAa[2] = w16[1]
                    rAa[3] = w16[3]
                    rAb[0] = w16[4]
                    rAb[1] = w16[6]
                    rAb[2] = w16[5]
                    rAb[3] = w16[7]
                    srcBa = cute.make_tensor((p16.iterator + (pb0 + ch * MMA_K)).align(8), cute.make_layout(((2, 2), 1, 1)))
                    cute.autovec_copy(srcBa, rBa)
                    srcBb = cute.make_tensor((p16.iterator + (pb0 + ch * MMA_K + 16)).align(8), cute.make_layout(((2, 2), 1, 1)))
                    cute.autovec_copy(srcBb, rBb)
                    cute.gemm(tm16, rOs[i], fAa, rBa, rOs[i])
                    cute.gemm(tm16, rOs[i], fAb, rBb, rOs[i])
            # --- push: the fragment values of value tile dt go to the peer owning dims [dt * 16, dt * 16 + 16)
            for i in cutlass.range_constexpr(self.DPW):
                dt = warp * self.DPW + i
                peer = dt // (self.SLICE // MMA_ROWS_A)
                dloc = dt * MMA_ROWS_A - peer * self.SLICE
                cute.arch.store_async_dsmem(rbuf.iterator + ((rank_p * self.H + vh0) * self.SLICE + dloc + vr0),
                                            rOs[i][((0, 0), 0, 0)].bitcast(Int32), mbar, peer)
                cute.arch.store_async_dsmem(rbuf.iterator + ((rank_p * self.H + vh1) * self.SLICE + dloc + vr0),
                                            rOs[i][((1, 0), 0, 0)].bitcast(Int32), mbar, peer)
                cute.arch.store_async_dsmem(rbuf.iterator + ((rank_p * self.H + vh0) * self.SLICE + dloc + vr1),
                                            rOs[i][((0, 1), 0, 0)].bitcast(Int32), mbar, peer)
                cute.arch.store_async_dsmem(rbuf.iterator + ((rank_p * self.H + vh1) * self.SLICE + dloc + vr1),
                                            rOs[i][((1, 1), 0, 0)].bitcast(Int32), mbar, peer)
            if tid < self.H:                                    # the statistics (sst, written above) to every peer
                for q in cutlass.range_constexpr(self.C):
                    cute.arch.store_async_dsmem(rstat.iterator + (rank_p * 16 + tid), sst[tid].bitcast(Int32), mbar, Int32(q))
                    cute.arch.store_async_dsmem(rstat.iterator + (rank_p * 16 + 8 + tid), sst[8 + tid].bitcast(Int32), mbar,
                                                Int32(q))
        # --- wait for every live peer's slice + statistics, reduce this CTA's dim slice from local shared memory
        cute.arch.mbarrier_wait(mbar, Int32(0))
        zero = Float32(0.0)
        for k in cutlass.range_constexpr(self.OPT):
            idx0 = tid * self.OPT + k
            h = idx0 // self.SLICE
            dd0 = idx0 - h * self.SLICE
            mx = neg
            for q in cutlass.range_constexpr(self.C):
                if (count - q * self.T) > 0:
                    mx = cute.arch.fmax(mx, rstat[q * 16 + h])
            tot = Float32(0.0)
            acc = Float32(0.0)
            for q in cutlass.range_constexpr(self.C):
                alive = (count - q * self.T) > 0
                wgt = cute.math.exp(rstat[q * 16 + h] - mx)
                wgt = wgt if alive else zero
                tot = tot + wgt * (rstat[q * 16 + 8 + h] if alive else zero)
                acc = acc + wgt * (rbuf[(q * self.H + h) * self.SLICE + dd0] if alive else zero)
            compp[m * (self.H * self.latent) + h * self.latent + rank_p * self.SLICE + dd0] = (acc / tot).to(BFloat16)


LOG2E = 1.4426950408889634
LOG2_448 = 8.8073549270629882812          # log2(448) as the reference kernel's FP32 immediate


class MlaEmul(MlaCluster):

    def __init__(self, H: int, row_bytes: int, latent: int, topk: int, softmax_scale: float, q_late: bool = False):
        super().__init__(H, row_bytes, latent, topk, softmax_scale, 128, q_late)
        self.c2 = float(softmax_scale) * LOG2E

    @cute.jit
    def __call__(self, q8p: cute.Tensor, kv32: cute.Tensor, sel: cute.Tensor, pos: cute.Tensor, compp: cute.Tensor,
                 part: cute.Tensor, stat: cute.Tensor, ctr: cute.Tensor, M: Int32, NC: Int32, stream):
        tm8 = cute.make_tiled_mma(_warp.MmaFP8Op(Float8E4M3FN, Float32, (MMA_ROWS_A, MMA_ROWS_B, MMA_K)))
        tm16 = cute.make_tiled_mma(_warp.MmaF16BF16Op(Float16, Float32, (MMA_ROWS_A, MMA_ROWS_B, BF_K)))
        self.kernel(q8p, kv32, sel, pos, compp, NC, tm8, tm16).launch(
            grid=[M * self.S, 1, 1], block=[self.THREADS, 1, 1], cluster=[self.C, 1, 1], stream=stream, use_pdl=True)

    @cute.kernel
    def kernel(self, q8p: cute.Tensor, kv32: cute.Tensor, sel: cute.Tensor, pos: cute.Tensor, compp: cute.Tensor,
               NC: Int32, tm8: cute.TiledMma, tm16: cute.TiledMma):
        tid, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        lane, warp = cute.arch.lane_idx(), cute.arch.warp_idx()
        m = bidx // self.S
        c = bidx - m * self.S
        rank_p = cute.arch.block_idx_in_cluster()
        j0 = c * self.T
        smem = cutlass.utils.SmemAllocator()

        @cute.struct
        class BarStorage:
            bars: cute.struct.MemRange[cutlass.Int64, 2]
        bst = smem.allocate(BarStorage)
        mbar = bst.bars.data_ptr()
        gbar = bst.bars.data_ptr() + 1
        rbuf = smem.allocate_tensor(Float32, cute.make_layout((self.C * self.H * self.SLICE,)), byte_alignment=16)
        rstat = smem.allocate_tensor(Float32, cute.make_layout((self.C * 16,)), byte_alignment=16)
        stage = smem.allocate_tensor(Int32, cute.make_layout((self.T * self.SW,)), byte_alignment=128)
        p16 = smem.allocate_tensor(Float16, cute.make_layout((self.H * self.PS,)), byte_alignment=16)
        red = smem.allocate_tensor(Float32, cute.make_layout((2 * self.WARPS * self.H,)), byte_alignment=16)
        sst = smem.allocate_tensor(Float32, cute.make_layout((16,)), byte_alignment=16)
        tmx = smem.allocate_tensor(Float32, cute.make_layout((8,)), byte_alignment=16)     # this tile's max per head
        mrun = smem.allocate_tensor(Float32, cute.make_layout((8,)), byte_alignment=16)    # m_run(t) per head
        neg = Float32(NEG)
        c2 = Float32(self.c2)
        p = pos[m].to(Int32)
        count = (p + 1) if (p + 1) < self.topk else Int32(self.topk)
        live = count - j0
        live = live if live > 0 else Int32(0)
        live = live if live < self.T else Int32(self.T)
        n_live = (count + self.T - 1) // self.T
        # the reference's CTA groups of this row: nc = min(tiles, NC) contiguous groups of per = ceil(tiles / nc)
        nc = n_live if n_live < NC else NC
        nc = nc if nc > 0 else Int32(1)
        per = (n_live + nc - 1) // nc
        g0 = (c // per) * per
        if tid == 0:
            cute.arch.mbarrier_init(mbar, 1)
            cute.arch.mbarrier_init(gbar, 1)
            cute.arch.mbarrier_init_fence()
            cute.arch.mbarrier_arrive_and_expect_tx(mbar, n_live * self.RBYTES)
            cute.arch.mbarrier_arrive_and_expect_tx(gbar, Int32(self.T * KV_ROW_WORDS * 4))
        cute.arch.cluster_arrive_relaxed()                      # arrive early: this CTA's barriers are initialized ...
        thr8 = tm8.get_slice(lane)
        if cutlass.const_expr(self.q_late):
            cute.arch.griddepcontrol_wait()
            cute.arch.griddepcontrol_launch_dependents()
        rBs = []
        for kb in cutlass.range_constexpr(self.KB):
            rb = tm8.make_fragment_B(thr8.partition_B(cute.make_tensor(q8p.iterator, cute.make_layout((MMA_ROWS_B, MMA_K)))))
            srcB = cute.make_tensor((q8p.iterator + ((m * self.KB + kb) * WARP + lane) * 8).align(8),
                                    cute.make_layout(((4, 2), 1, 1)))
            cute.autovec_copy(srcB, rb)
            rBs.append(rb)
        if cutlass.const_expr(not self.q_late):
            cute.arch.griddepcontrol_wait()
            cute.arch.griddepcontrol_launch_dependents()
        cute.arch.cluster_wait()                                # ... before anyone pushes into a peer
        idc8 = thr8.partition_C(cute.make_identity_tensor((MMA_ROWS_A, MMA_ROWS_B)))
        c00 = idc8[((0, 0), 0, 0)]
        c11 = idc8[((1, 1), 0, 0)]
        row0, h0 = c00[0], c00[1]
        row1, h1 = c11[0], c11[1]
        t0 = warp * MMA_ROWS_A + row0
        t1 = warp * MMA_ROWS_A + row1
        rC = tm8.make_fragment_C(thr8.partition_C(cute.make_tensor(rbuf.iterator, cute.make_layout((MMA_ROWS_A, MMA_ROWS_B)))))
        rC.fill(0.0)
        if live > 0:
            if tid < self.T:
                sv = sel[m * self.topk + j0 + tid]
                rowi = sv if sv > 0 else Int32(0)
                bulk_copy_row(stage.iterator + tid * self.SW, kv32.iterator + rowi * KV_ROW_WORDS, gbar)
            cute.arch.mbarrier_wait(gbar, Int32(0))
            # --- raw logits (no scale) of the warp's 16 slots x 8 heads
            r32 = cute.make_rmem_tensor((4,), Int32)
            rA = cute.make_tensor(cute.recast_ptr(r32.iterator, dtype=Float8E4M3FN), cute.make_layout(((4, 2, 2), 1, 1)))
            trow = warp * MMA_ROWS_A + (lane & 15)
            for kb in cutlass.range_constexpr(self.KB):
                addr = (stage.iterator + (trow * self.SW + kb * 8 + (lane >> 4) * 4)).toint()
                w0, w1, w2, w3 = cute.arch.inline_ptx(LDSM_X4_B16, write_only_types=[Int32, Int32, Int32, Int32],
                                                      read_only_args=[addr])
                r32[0] = w0
                r32[1] = w1
                r32[2] = w2
                r32[3] = w3
                cute.gemm(tm8, rC, rA, rBs[kb], rC)
        ok0 = t0 < live
        ok1 = t1 < live
        l00 = rC[((0, 0), 0, 0)] if ok0 else neg
        l10 = rC[((1, 0), 0, 0)] if ok0 else neg
        l01 = rC[((0, 1), 0, 0)] if ok1 else neg
        l11 = rC[((1, 1), 0, 0)] if ok1 else neg
        # --- the tile max per head -> shared memory (every CTA, dead ones -inf), one cluster barrier, m_run(t)
        mx0 = cute.arch.fmax(l00, l01)
        mx1 = cute.arch.fmax(l10, l11)
        for off in cutlass.range_constexpr(3):
            mx0 = cute.arch.fmax(mx0, cute.arch.shuffle_sync_bfly(mx0, offset=4 << off, mask=-1, mask_and_clamp=31))
            mx1 = cute.arch.fmax(mx1, cute.arch.shuffle_sync_bfly(mx1, offset=4 << off, mask=-1, mask_and_clamp=31))
        if lane < 4:
            red[warp * self.H + h0] = mx0
            red[warp * self.H + h1] = mx1
        cute.arch.barrier()
        if tid < self.H:
            tm = red[tid]
            for w in cutlass.range_constexpr(1, self.WARPS):
                tm = cute.arch.fmax(tm, red[w * self.H + tid])
            tmx[tid] = tm
        cute.arch.cluster_arrive()                              # tmx visible to the peers (release / acquire)
        cute.arch.cluster_wait()
        if tid < self.H:
            mr = tmx[tid]
            for q in cutlass.range(g0, c, unroll=1):
                mr = cute.arch.fmax(mr, dsmem_ld_f32(tmx.iterator + tid, q))
            mrun[tid] = mr
        cute.arch.barrier()
        if live > 0:
            M0 = mrun[h0]
            M1 = mrun[h1]
            # P = 448 * 2^((s - m_run) c): the unquantized values for the sum, e4m3-rounded ones for P V
            e00 = cute.math.exp2((l00 - M0) * c2) * Float32(448.0)
            e10 = cute.math.exp2((l10 - M1) * c2) * Float32(448.0)
            e01 = cute.math.exp2((l01 - M0) * c2) * Float32(448.0)
            e11 = cute.math.exp2((l11 - M1) * c2) * Float32(448.0)
            s0 = e00 + e01
            s1 = e10 + e11
            for off in cutlass.range_constexpr(3):
                s0 = s0 + cute.arch.shuffle_sync_bfly(s0, offset=4 << off, mask=-1, mask_and_clamp=31)
                s1 = s1 + cute.arch.shuffle_sync_bfly(s1, offset=4 << off, mask=-1, mask_and_clamp=31)
            if lane < 4:
                red[self.WARPS * self.H + warp * self.H + h0] = s0
                red[self.WARPS * self.H + warp * self.H + h1] = s1
            p16[h0 * self.PS + t0] = e00.to(Float8E4M3FN).to(Float16)
            p16[h1 * self.PS + t0] = e10.to(Float8E4M3FN).to(Float16)
            p16[h0 * self.PS + t1] = e01.to(Float8E4M3FN).to(Float16)
            p16[h1 * self.PS + t1] = e11.to(Float8E4M3FN).to(Float16)
            cute.arch.barrier()
            if tid < self.H:                                    # the tile's statistics: (m_run, sum of P)
                ssum = red[self.WARPS * self.H + tid]
                for w in cutlass.range_constexpr(1, self.WARPS):
                    ssum = ssum + red[self.WARPS * self.H + w * self.H + tid]
                sst[tid] = mrun[tid]
                sst[8 + tid] = ssum
            # --- partial O = P x V on the F16 MMA; warp w owns value tiles w * DPW .. + DPW - 1 (16 dims each)
            thr16 = tm16.get_slice(lane)
            idc16 = thr16.partition_C(cute.make_identity_tensor((MMA_ROWS_A, MMA_ROWS_B)))
            d00 = idc16[((0, 0), 0, 0)]
            d11 = idc16[((1, 1), 0, 0)]
            vr0, vh0 = d00[0], d00[1]
            vr1, vh1 = d11[0], d11[1]
            dummy16 = cute.make_tensor(rbuf.iterator, cute.make_layout((MMA_ROWS_A, MMA_ROWS_B)))
            rOs = []
            for i in cutlass.range_constexpr(self.DPW):
                ro = tm16.make_fragment_C(thr16.partition_C(dummy16))
                ro.fill(0.0)
                rOs.append(ro)
            r32v = cute.make_rmem_tensor((4,), Int32)
            rA8 = cute.make_tensor(cute.recast_ptr(r32v.iterator, dtype=Float8E4M3FN), cute.make_layout((16,)))
            rA16 = cute.make_rmem_tensor((16,), Float16)
            w16 = cute.make_tensor(cute.recast_ptr(rA16.iterator, dtype=Int32), cute.make_layout((8,)))
            rAa = cute.make_rmem_tensor((4,), Int32)
            rAb = cute.make_rmem_tensor((4,), Int32)
            fAa = cute.make_tensor(cute.recast_ptr(rAa.iterator, dtype=Float16), cute.make_layout(((2, 2, 2), 1, 1)))
            fAb = cute.make_tensor(cute.recast_ptr(rAb.iterator, dtype=Float16), cute.make_layout(((2, 2, 2), 1, 1)))
            rBa = tm16.make_fragment_B(thr16.partition_B(cute.make_tensor(p16.iterator, cute.make_layout((MMA_ROWS_B, BF_K)))))
            rBb = tm16.make_fragment_B(thr16.partition_B(cute.make_tensor(p16.iterator, cute.make_layout((MMA_ROWS_B, BF_K)))))
            pb0 = (lane >> 2) * self.PS + (lane & 3) * 4
            for i in cutlass.range_constexpr(self.DPW):
                dt = warp * self.DPW + i
                for ch in cutlass.range_constexpr(self.CH):
                    addr = (stage.iterator + ((ch * MMA_K + lane) * self.SW + dt * 4)).toint()
                    w0, w1, w2, w3 = cute.arch.inline_ptx(LDSM_T_B8, write_only_types=[Int32, Int32, Int32, Int32],
                                                          read_only_args=[addr])
                    r32v[0] = w0
                    r32v[1] = w1
                    r32v[2] = w2
                    r32v[3] = w3
                    rA16.store(rA8.load().to(Float16))
                    rAa[0] = w16[0]
                    rAa[1] = w16[2]
                    rAa[2] = w16[1]
                    rAa[3] = w16[3]
                    rAb[0] = w16[4]
                    rAb[1] = w16[6]
                    rAb[2] = w16[5]
                    rAb[3] = w16[7]
                    srcBa = cute.make_tensor((p16.iterator + (pb0 + ch * MMA_K)).align(8), cute.make_layout(((2, 2), 1, 1)))
                    cute.autovec_copy(srcBa, rBa)
                    srcBb = cute.make_tensor((p16.iterator + (pb0 + ch * MMA_K + 16)).align(8), cute.make_layout(((2, 2), 1, 1)))
                    cute.autovec_copy(srcBb, rBb)
                    cute.gemm(tm16, rOs[i], fAa, rBa, rOs[i])
                    cute.gemm(tm16, rOs[i], fAb, rBb, rOs[i])
            for i in cutlass.range_constexpr(self.DPW):
                dt = warp * self.DPW + i
                peer = dt // (self.SLICE // MMA_ROWS_A)
                dloc = dt * MMA_ROWS_A - peer * self.SLICE
                cute.arch.store_async_dsmem(rbuf.iterator + ((rank_p * self.H + vh0) * self.SLICE + dloc + vr0),
                                            rOs[i][((0, 0), 0, 0)].bitcast(Int32), mbar, peer)
                cute.arch.store_async_dsmem(rbuf.iterator + ((rank_p * self.H + vh1) * self.SLICE + dloc + vr0),
                                            rOs[i][((1, 0), 0, 0)].bitcast(Int32), mbar, peer)
                cute.arch.store_async_dsmem(rbuf.iterator + ((rank_p * self.H + vh0) * self.SLICE + dloc + vr1),
                                            rOs[i][((0, 1), 0, 0)].bitcast(Int32), mbar, peer)
                cute.arch.store_async_dsmem(rbuf.iterator + ((rank_p * self.H + vh1) * self.SLICE + dloc + vr1),
                                            rOs[i][((1, 1), 0, 0)].bitcast(Int32), mbar, peer)
            if tid < self.H:
                for q in cutlass.range_constexpr(self.C):
                    cute.arch.store_async_dsmem(rstat.iterator + (rank_p * 16 + tid), sst[tid].bitcast(Int32), mbar, Int32(q))
                    cute.arch.store_async_dsmem(rstat.iterator + (rank_p * 16 + 8 + tid), sst[8 + tid].bitcast(Int32), mbar,
                                                Int32(q))
        # --- every live peer's slice + statistics, then this CTA's dim slice: weights 2^((m_run - M) c)
        cute.arch.mbarrier_wait(mbar, Int32(0))
        zero = Float32(0.0)
        for k in cutlass.range_constexpr(self.OPT):
            idx0 = tid * self.OPT + k
            h = idx0 // self.SLICE
            dd0 = idx0 - h * self.SLICE
            mx = neg
            for q in cutlass.range_constexpr(self.C):
                if (count - q * self.T) > 0:
                    mx = cute.arch.fmax(mx, rstat[q * 16 + h])
            tot = Float32(0.0)
            acc = Float32(0.0)
            for q in cutlass.range_constexpr(self.C):
                alive = (count - q * self.T) > 0
                wgt = cute.math.exp2((rstat[q * 16 + h] - mx) * c2)
                wgt = wgt if alive else zero
                tot = tot + wgt * (rstat[q * 16 + 8 + h] if alive else zero)
                acc = acc + wgt * (rbuf[(q * self.H + h) * self.SLICE + dd0] if alive else zero)
            compp[m * (self.H * self.latent) + h * self.latent + rank_p * self.SLICE + dd0] = (acc / tot).to(BFloat16)


class MlaGroup(MlaSplit):
    """The reference's sparse MLA structure itself (FlashInfer trtllm-gen, numCtasPerSeqKv = NC): a row's 128-token
    tiles form nc = min(tiles, NC) contiguous groups of per = ceil(tiles / nc) tiles; ONE CTA per group runs the
    online softmax over its tiles in order (double-buffered bulk row gathers): per tile, m_new = max(m, tile max),
    corr = 2^((m - m_new) c), P = e4m3(448 * 2^((s - m_new) c)) -> P V (F16 MMA of the exact e4m3 values),
    l = l corr + sum(unquantized P), O = O corr + P V. The NC CTAs of a row form one cluster: their (m, l, O) are
    combined through distributed shared memory with weights 2^((m_q - M) c) (fmhaReductionKernel); NC = 1 normalizes
    in place. grid = M * NC CTAs: one wave for NC = min(8, max(1, SMs // M))."""

    def __init__(self, H: int, row_bytes: int, latent: int, topk: int, softmax_scale: float, NC: int):
        super().__init__(H, row_bytes, latent, topk, softmax_scale, 128)
        assert 1 <= NC <= 8
        self.NC = NC
        self.c2 = float(softmax_scale) * LOG2E
        self.OUTS = (self.H * self.latent) // self.THREADS      # combine outputs per thread per CTA share

    @cute.jit
    def __call__(self, q8p: cute.Tensor, kv32: cute.Tensor, sel: cute.Tensor, pos: cute.Tensor, compp: cute.Tensor,
                 M: Int32, stream):
        tm8 = cute.make_tiled_mma(_warp.MmaFP8Op(Float8E4M3FN, Float32, (MMA_ROWS_A, MMA_ROWS_B, MMA_K)))
        tm16 = cute.make_tiled_mma(_warp.MmaF16BF16Op(Float16, Float32, (MMA_ROWS_A, MMA_ROWS_B, BF_K)))
        if cutlass.const_expr(self.NC > 1):
            self.kernel(q8p, kv32, sel, pos, compp, tm8, tm16).launch(
                grid=[M * self.NC, 1, 1], block=[self.THREADS, 1, 1], cluster=[self.NC, 1, 1], stream=stream,
                use_pdl=True)
        else:
            self.kernel(q8p, kv32, sel, pos, compp, tm8, tm16).launch(
                grid=[M, 1, 1], block=[self.THREADS, 1, 1], stream=stream, use_pdl=True)

    @cute.jit
    def gather(self, t: Int32, b: Int32, m: Int32, count: Int32, sel: cute.Tensor, kv32: cute.Tensor,
               stage: cute.Tensor, mbar: cute.Pointer, tid: Int32):
        """Tile t's T selected KV rows into stage buffer b (row 0 for the slots past the selection)."""
        if tid == 0:
            cute.arch.mbarrier_arrive_and_expect_tx(mbar + b, Int32(self.T * KV_ROW_WORDS * 4))
        if tid < self.T:
            sv = sel[m * self.topk + t * self.T + tid]
            rowi = sv if sv > 0 else Int32(0)
            bulk_copy_row(stage.iterator + (b * self.T + tid) * self.SW, kv32.iterator + rowi * KV_ROW_WORDS, mbar + b)

    @cute.kernel
    def kernel(self, q8p: cute.Tensor, kv32: cute.Tensor, sel: cute.Tensor, pos: cute.Tensor, compp: cute.Tensor,
               tm8: cute.TiledMma, tm16: cute.TiledMma):
        tid, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        lane, warp = cute.arch.lane_idx(), cute.arch.warp_idx()
        NC = self.NC
        m = bidx // NC
        gi = bidx - m * NC
        smem = cutlass.utils.SmemAllocator()

        @cute.struct
        class BarStorage:
            bars: cute.struct.MemRange[cutlass.Int64, 2]
        bst = smem.allocate(BarStorage)
        mbar = bst.bars.data_ptr()
        stage = smem.allocate_tensor(Int32, cute.make_layout((2 * self.T * self.SW,)), byte_alignment=128)
        p16 = smem.allocate_tensor(Float16, cute.make_layout((self.H * self.PS,)), byte_alignment=16)
        red = smem.allocate_tensor(Float32, cute.make_layout((2 * self.WARPS * self.H,)), byte_alignment=16)
        hst = smem.allocate_tensor(Float32, cute.make_layout((32,)), byte_alignment=16)   # m | l | corr per head
        neg = Float32(NEG)
        c2 = Float32(self.c2)
        c2r = fp.const(self.c2)                                 # (opaque registers: inline-PTX operands)
        c2n = fp.const(-self.c2)
        l448 = fp.const(LOG2_448)
        zero = Float32(0.0)
        p = pos[m].to(Int32)
        count = (p + 1) if (p + 1) < self.topk else Int32(self.topk)
        n_live = (count + self.T - 1) // self.T
        nc = n_live if n_live < NC else Int32(NC)
        nc = nc if nc > 0 else Int32(1)
        per = (n_live + nc - 1) // nc
        t_beg = gi * per
        t_end = t_beg + per
        t_end = t_end if t_end < n_live else n_live
        ntl = t_end - t_beg
        ntl = ntl if ntl > 0 else Int32(0)
        if tid == 0:
            cute.arch.mbarrier_init(mbar, 1)
            cute.arch.mbarrier_init(mbar + 1, 1)
            cute.arch.mbarrier_init_fence()
        if tid < self.H:
            hst[tid] = neg
            hst[8 + tid] = zero
        cute.arch.barrier()
        # the selection and the query are the predecessor's (the finish launch's w_kc GEMM) output
        cute.arch.griddepcontrol_wait()
        cute.arch.griddepcontrol_launch_dependents()
        if ntl > 0:
            self.gather(t_beg, Int32(0), m, count, sel, kv32, stage, mbar, tid)
        if ntl > 1:
            self.gather(t_beg + 1, Int32(1), m, count, sel, kv32, stage, mbar, tid)
        thr8 = tm8.get_slice(lane)
        rBs = []
        for kb in cutlass.range_constexpr(self.KB):
            rb = tm8.make_fragment_B(thr8.partition_B(cute.make_tensor(q8p.iterator, cute.make_layout((MMA_ROWS_B, MMA_K)))))
            srcB = cute.make_tensor((q8p.iterator + ((m * self.KB + kb) * WARP + lane) * 8).align(8),
                                    cute.make_layout(((4, 2), 1, 1)))
            cute.autovec_copy(srcB, rb)
            rBs.append(rb)
        idc8 = thr8.partition_C(cute.make_identity_tensor((MMA_ROWS_A, MMA_ROWS_B)))
        c00 = idc8[((0, 0), 0, 0)]
        c11 = idc8[((1, 1), 0, 0)]
        row0, h0 = c00[0], c00[1]
        row1, h1 = c11[0], c11[1]
        t0 = warp * MMA_ROWS_A + row0
        t1 = warp * MMA_ROWS_A + row1
        thr16 = tm16.get_slice(lane)
        idc16 = thr16.partition_C(cute.make_identity_tensor((MMA_ROWS_A, MMA_ROWS_B)))
        d00 = idc16[((0, 0), 0, 0)]
        d11 = idc16[((1, 1), 0, 0)]
        vr0, vh0 = d00[0], d00[1]
        vr1, vh1 = d11[0], d11[1]
        dummy16 = cute.make_tensor(red.iterator, cute.make_layout((MMA_ROWS_A, MMA_ROWS_B)))
        rOs = []
        for i in cutlass.range_constexpr(self.DPW):
            ro = tm16.make_fragment_C(thr16.partition_C(dummy16))
            ro.fill(0.0)
            rOs.append(ro)
        r32 = cute.make_rmem_tensor((4,), Int32)
        rA = cute.make_tensor(cute.recast_ptr(r32.iterator, dtype=Float8E4M3FN), cute.make_layout(((4, 2, 2), 1, 1)))
        r32v = cute.make_rmem_tensor((4,), Int32)
        rA8 = cute.make_tensor(cute.recast_ptr(r32v.iterator, dtype=Float8E4M3FN), cute.make_layout((16,)))
        rA16 = cute.make_rmem_tensor((16,), Float16)
        w16 = cute.make_tensor(cute.recast_ptr(rA16.iterator, dtype=Int32), cute.make_layout((8,)))
        rAa = cute.make_rmem_tensor((4,), Int32)
        rAb = cute.make_rmem_tensor((4,), Int32)
        fAa = cute.make_tensor(cute.recast_ptr(rAa.iterator, dtype=Float16), cute.make_layout(((2, 2, 2), 1, 1)))
        fAb = cute.make_tensor(cute.recast_ptr(rAb.iterator, dtype=Float16), cute.make_layout(((2, 2, 2), 1, 1)))
        rBa = tm16.make_fragment_B(thr16.partition_B(cute.make_tensor(p16.iterator, cute.make_layout((MMA_ROWS_B, BF_K)))))
        rBb = tm16.make_fragment_B(thr16.partition_B(cute.make_tensor(p16.iterator, cute.make_layout((MMA_ROWS_B, BF_K)))))
        pb0 = (lane >> 2) * self.PS + (lane & 3) * 4
        trow = warp * MMA_ROWS_A + (lane & 15)
        for k in cutlass.range(ntl, unroll=1):
            b = k % 2
            t = t_beg + k
            live = count - t * self.T
            live = live if live < self.T else Int32(self.T)
            _push("g_wait")
            cute.arch.mbarrier_wait(mbar + b, (k // 2) & 1)
            _pop()
            _push("g_qk")
            sbase = b * (self.T * self.SW)
            # --- raw logits of the warp's 16 slots x 8 heads
            rC = tm8.make_fragment_C(thr8.partition_C(cute.make_tensor(red.iterator, cute.make_layout((MMA_ROWS_A, MMA_ROWS_B)))))
            rC.fill(0.0)
            for kb in cutlass.range_constexpr(self.KB):
                addr = (stage.iterator + (sbase + trow * self.SW + kb * 8 + (lane >> 4) * 4)).toint()
                w0, w1, w2, w3 = cute.arch.inline_ptx(LDSM_X4_B16, write_only_types=[Int32, Int32, Int32, Int32],
                                                      read_only_args=[addr])
                r32[0] = w0
                r32[1] = w1
                r32[2] = w2
                r32[3] = w3
                cute.gemm(tm8, rC, rA, rBs[kb], rC)
            ok0 = t0 < live
            ok1 = t1 < live
            l00 = rC[((0, 0), 0, 0)] if ok0 else neg
            l10 = rC[((1, 0), 0, 0)] if ok0 else neg
            l01 = rC[((0, 1), 0, 0)] if ok1 else neg
            l11 = rC[((1, 1), 0, 0)] if ok1 else neg
            mx0 = cute.arch.fmax(l00, l01)
            mx1 = cute.arch.fmax(l10, l11)
            for off in cutlass.range_constexpr(3):
                mx0 = cute.arch.fmax(mx0, cute.arch.shuffle_sync_bfly(mx0, offset=4 << off, mask=-1, mask_and_clamp=31))
                mx1 = cute.arch.fmax(mx1, cute.arch.shuffle_sync_bfly(mx1, offset=4 << off, mask=-1, mask_and_clamp=31))
            if lane < 4:
                red[warp * self.H + h0] = mx0
                red[warp * self.H + h1] = mx1
            _pop()
            _push("g_max")
            cute.arch.barrier()
            # --- the running max of the group, the rescale of its earlier tiles
            if tid < self.H:
                tm = red[tid]
                for w in cutlass.range_constexpr(1, self.WARPS):
                    tm = cute.arch.fmax(tm, red[w * self.H + tid])
                mo = hst[tid]
                mn = fp.max_ftz(mo, tm)
                corr = fp.ex2_ftz(fp.mul_ftz(fp.sub_ftz(mo, mn), c2r)) if mo > neg else zero
                hst[tid] = mn
                hst[16 + tid] = corr
            cute.arch.barrier()
            _pop()
            _push("g_p")
            # the reference's SASS: P = ex2.approx.ftz(fma(s, c, fma(m, -c, log2 448)))
            b0 = fp.fma(hst[h0], c2n, l448)
            b1 = fp.fma(hst[h1], c2n, l448)
            e00 = fp.ex2_ftz(fp.fma_ftz(l00, c2r, b0))
            e10 = fp.ex2_ftz(fp.fma_ftz(l10, c2r, b1))
            e01 = fp.ex2_ftz(fp.fma_ftz(l01, c2r, b0))
            e11 = fp.ex2_ftz(fp.fma_ftz(l11, c2r, b1))
            s0 = e00 + e01
            s1 = e10 + e11
            for off in cutlass.range_constexpr(3):
                s0 = s0 + cute.arch.shuffle_sync_bfly(s0, offset=4 << off, mask=-1, mask_and_clamp=31)
                s1 = s1 + cute.arch.shuffle_sync_bfly(s1, offset=4 << off, mask=-1, mask_and_clamp=31)
            if lane < 4:
                red[self.WARPS * self.H + warp * self.H + h0] = s0
                red[self.WARPS * self.H + warp * self.H + h1] = s1
            p16[h0 * self.PS + t0] = e00.to(Float8E4M3FN).to(Float16)
            p16[h1 * self.PS + t0] = e10.to(Float8E4M3FN).to(Float16)
            p16[h0 * self.PS + t1] = e01.to(Float8E4M3FN).to(Float16)
            p16[h1 * self.PS + t1] = e11.to(Float8E4M3FN).to(Float16)
            cute.arch.barrier()
            if tid < self.H:
                ssum = red[self.WARPS * self.H + tid]
                for w in cutlass.range_constexpr(1, self.WARPS):
                    ssum = ssum + red[self.WARPS * self.H + w * self.H + tid]
                hst[8 + tid] = hst[8 + tid] * hst[16 + tid] + ssum
            _pop()
            _push("g_pv")
            # --- O = O corr + P V (F16 MMA); warp w owns value tiles w * DPW .. + DPW - 1 (16 dims each)
            cr0 = hst[16 + vh0]
            cr1 = hst[16 + vh1]
            for i in cutlass.range_constexpr(self.DPW):
                rOs[i][((0, 0), 0, 0)] = rOs[i][((0, 0), 0, 0)] * cr0
                rOs[i][((0, 1), 0, 0)] = rOs[i][((0, 1), 0, 0)] * cr0
                rOs[i][((1, 0), 0, 0)] = rOs[i][((1, 0), 0, 0)] * cr1
                rOs[i][((1, 1), 0, 0)] = rOs[i][((1, 1), 0, 0)] * cr1
            for i in cutlass.range_constexpr(self.DPW):
                dt = warp * self.DPW + i
                for ch in cutlass.range_constexpr(self.CH):
                    addr = (stage.iterator + (sbase + (ch * MMA_K + lane) * self.SW + dt * 4)).toint()
                    w0, w1, w2, w3 = cute.arch.inline_ptx(LDSM_T_B8, write_only_types=[Int32, Int32, Int32, Int32],
                                                          read_only_args=[addr])
                    r32v[0] = w0
                    r32v[1] = w1
                    r32v[2] = w2
                    r32v[3] = w3
                    rA16.store(rA8.load().to(Float16))
                    rAa[0] = w16[0]
                    rAa[1] = w16[2]
                    rAa[2] = w16[1]
                    rAa[3] = w16[3]
                    rAb[0] = w16[4]
                    rAb[1] = w16[6]
                    rAb[2] = w16[5]
                    rAb[3] = w16[7]
                    srcBa = cute.make_tensor((p16.iterator + (pb0 + ch * MMA_K)).align(8), cute.make_layout(((2, 2), 1, 1)))
                    cute.autovec_copy(srcBa, rBa)
                    srcBb = cute.make_tensor((p16.iterator + (pb0 + ch * MMA_K + 16)).align(8), cute.make_layout(((2, 2), 1, 1)))
                    cute.autovec_copy(srcBb, rBb)
                    cute.gemm(tm16, rOs[i], fAa, rBa, rOs[i])
                    cute.gemm(tm16, rOs[i], fAb, rBb, rOs[i])
            cute.arch.barrier()                                 # stage b, p16 and the statistics are free
            _pop()
            if k + 2 < ntl:
                self.gather(t + 2, b, m, count, sel, kv32, stage, mbar, tid)
        # --- the row's result (the reference's SASS: single CTA O * rcp.approx(l) -> bf16 satfinite; several CTAs:
        # partial bf16(O * rcp.approx(448)) and the fmhaReductionKernel's online combine in CTA order)
        obase = m * (self.H * self.latent)
        if cutlass.const_expr(NC == 1):
            i0 = fp.rcp_approx_ftz(hst[8 + vh0])
            i1 = fp.rcp_approx_ftz(hst[8 + vh1])
            for i in cutlass.range_constexpr(self.DPW):
                dbase = (warp * self.DPW + i) * MMA_ROWS_A
                compp[obase + vh0 * self.latent + dbase + vr0] = fp.mul_ftz(rOs[i][((0, 0), 0, 0)], i0).to(BFloat16)
                compp[obase + vh1 * self.latent + dbase + vr0] = fp.mul_ftz(rOs[i][((1, 0), 0, 0)], i1).to(BFloat16)
                compp[obase + vh0 * self.latent + dbase + vr1] = fp.mul_ftz(rOs[i][((0, 1), 0, 0)], i0).to(BFloat16)
                compp[obase + vh1 * self.latent + dbase + vr1] = fp.mul_ftz(rOs[i][((1, 1), 0, 0)], i1).to(BFloat16)
        else:
            # this CTA's partial (bf16 values as fp32) into the dead stage buffer 0, then the cluster combine:
            # CTA gi of the row reduces outputs o = gi * THREADS + tid + q * NC * THREADS over the row's NC CTAs
            ob = cute.make_tensor(cute.recast_ptr(stage.iterator, dtype=Float32), cute.make_layout((self.H * self.latent,)))
            s448 = fp.rcp_approx_ftz_imm(448.0)
            for i in cutlass.range_constexpr(self.DPW):
                dbase = (warp * self.DPW + i) * MMA_ROWS_A
                ob[vh0 * self.latent + dbase + vr0] = fp.mul_ftz(rOs[i][((0, 0), 0, 0)], s448).to(BFloat16).to(Float32)
                ob[vh1 * self.latent + dbase + vr0] = fp.mul_ftz(rOs[i][((1, 0), 0, 0)], s448).to(BFloat16).to(Float32)
                ob[vh0 * self.latent + dbase + vr1] = fp.mul_ftz(rOs[i][((0, 1), 0, 0)], s448).to(BFloat16).to(Float32)
                ob[vh1 * self.latent + dbase + vr1] = fp.mul_ftz(rOs[i][((1, 1), 0, 0)], s448).to(BFloat16).to(Float32)
            cute.arch.cluster_arrive()
            cute.arch.cluster_wait()
            for q in cutlass.range_constexpr((self.H * self.latent + NC * self.THREADS - 1) // (NC * self.THREADS)):
                o = (q * NC + gi) * self.THREADS + tid
                if o < self.H * self.latent:
                    h = o // self.latent
                    mx = fp.const(-3.4028234663852886e38)
                    tot = fp.zero()
                    acc = fp.zero()
                    for r in cutlass.range_constexpr(NC):
                        mr = dsmem_ld_f32(hst.iterator + h, Int32(r))
                        lr = dsmem_ld_f32(hst.iterator + (8 + h), Int32(r))
                        ar = dsmem_ld_f32(ob.iterator + o, Int32(r))
                        mn = fp.max_ftz(mx, mr)
                        c0 = fp.ex2_ftz(fp.mul_ftz(fp.sub_ftz(mx, mn), c2r))
                        c1 = fp.ex2_ftz(fp.mul_ftz(fp.sub_ftz(mr, mn), c2r))
                        mx = mn
                        if cutlass.const_expr(r == 0):
                            tot = fp.mul_ftz(lr, c1)
                            acc = fp.mul_ftz(ar, c1)
                        else:
                            tot = fp.fma_ftz(tot, c0, fp.mul_ftz(lr, c1))
                            acc = fp.fma_ftz(ar, c1, fp.mul_ftz(acc, c0))
                    compp[obase + o] = fp.mul_ftz(acc, fp.mul_imm_ftz(fp.rcp_approx_ftz(tot), 448.0)).to(BFloat16)
            cute.arch.cluster_arrive()                          # the peers may still read this CTA's O / statistics
            cute.arch.cluster_wait()
