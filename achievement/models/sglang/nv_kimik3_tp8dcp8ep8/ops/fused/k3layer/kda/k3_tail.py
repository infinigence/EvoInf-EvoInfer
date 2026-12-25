"""The MoE tail of the K3 layer, token-split across the eight ranks, in CuTe DSL (tcgen05, TMA, NVLS multimem).

Rank r owns the rows t = r * bs + n (n < bs = N / 8) and computes only their output, then all-gathers it:

  LatentNorm  one 448-thread CTA per owned row (one 16-byte vector each): entry barrier (relaxed multimem arrival
              after the PDL wait: every rank's expert kernel -- and so its latent and shared partials -- is complete),
              latent[t] = ld_reduce(latent partials[t]) (BF16, FP32 in the switch), RMSNorm * routed_expert_norm ->
              normed[n] (local, [bs, 3584] BF16)
  UpFused     h_next[t] = bf16(bf16(bf16(normed[n] @ w_up^T) + ld_reduce(shared partials[t])) + x[t]) for the owned
              rows, stored to every rank with multimem.st. Swap-AB tcgen05 GEMM: M = 128 weight rows per CTA, N = the
              owned rows (padded to 32 / 64, TMA zero-fills), K = 3584 split in two halves: CTA (m, 0) stores its FP32
              partial tile to an L2 scratch and releases a flag, CTA (m, 1) acquires it, adds, and runs the epilogue
              (32 x 32 transposes through padded smem: a lane owns one token and 64 contiguous output bytes). 112 CTAs,
              the producers first in launch order (no wait), all co-resident. Exit barrier per m-tile: every rank's
              stores of the tile are visible before the kernel completes.

The shared all-reduce of SGLang's layer disappears (each rank reduces only its rows, in the epilogue); x[t] is the
rank's own seam output (k3_seam with local x stores).
"""
from __future__ import annotations

import os

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils as utils
import cutlass.utils.blackwell_helpers as sm100_utils
import torch
from cutlass import Float32, Int32, Int64
from cutlass.cute.nvgpu import cpasync, tcgen05
from cutlass.cute.runtime import make_ptr

from . import k3_seam as ks
from .op_moe.k3m_ptx import ptx_mapa, ptx_mbar_arrive_cluster, ptx_mbar_wait_cluster, ptx_fence_acq_rel_cluster

HIDDEN, LATENT = 7168, 3584
WORLD = 8
KBLK = 64
NORM_THREADS = LATENT // 8                     # 448
NORM_WARPS = NORM_THREADS // 32
M_TILES = HIDDEN // 128                        # 56
SPLITS = 2
MAX_ROWS = 64                                  # owned rows per rank
EPS = 1e-5
# flag slots (INT32) of the tail's symmetric flag array
F_NORM_IN, F_NORM_GEN = 0, 64                  # LatentNorm entry slots / local generations (per owned row)
F_UP_OUT, F_UP_GEN = 128, 192                  # UpFused exit slots / local generations (per m-tile)
F_SPLIT = 256                                  # UpFused split-K partial flags (local, per m-tile)
F_UP_DONE, F_UP_XGEN, F_UP_XFLAG = 320, 321, 322   # UpFused two-level exit barrier (k3_seam.gpu_exit_barrier)
F_UP_TGEN = 336                                # UpFused per-tile exit generations ("tile" mode, own counters)
F_SH_IN, F_SH_GEN = 400, 464                   # SharedRS entry slots / local generations (per owned row)
F_LN_ROW, F_LN_PASS = 528, 592                 # LatentNorm per-row "normed row stored" flags, UpFused pass counter
N_FLAGS = 600                                  # (k3_comm.SymBuf flags: 4 x 160 INT32)
UP_EPI = "coalesced"
# UpFused exit barrier: "tile" -- each consumer CTA waits for its m-tile's 8 ranks (sys release per CTA); "gpu" --
# the two-level barrier (one sys release per GPU)
UP_EXIT = "gpu"
# UpFused: before its PDL wait the TMA warp also bulk-prefetches into L2 the CTA's weight k-blocks past the ring's
# first fill (they are a call input), so the post-wait mainloop streams them from L2
UP_L2PF = True
# UpFused start: True -- no griddepcontrol.wait before the mainloop: LatentNorm releases a per-row flag (F_LN_ROW + n)
# after storing each normed row, the TMA warp acquire-polls the bs flags, fences the async proxy and loads; the last
# CTA to pass resets the flags and the pass counter; the grid waits for LatentNorm's completion only at its end (the
# PDL completion latency of ~3 us leaves the critical path). False -- griddepcontrol.wait.
UP_FLAGS = os.environ.get("K3_UP_FLAGS", "0") == "1"
# UpFused epilogue: the tile's x and shared-sum segments (256 bytes per owned row each) bulk-copied to smem by the
# consumer CTA before its accumulator wait (they do not depend on the GEMM), instead of L2 loads inside the epilogue
UP_PRE_ADD = os.environ.get("K3_UP_PRE_ADD", "1") == "1"
UP_LN_FUSED = os.environ.get("K3_UP_LN_FUSED", "0") == "1"
# preferred shared-memory carve-out (percent, -1 = driver default) of the small kernels (LatentNorm, SharedRS): with
# the default, an SM holding their CTAs cannot take a 190 KB GEMM CTA (UpFused, the expert kernel) until it is empty
CARVEOUT = int(os.environ.get("K3_TAIL_CARVEOUT", "-1"))
# LAMPORT (k3_seam.LAMPORT's twin for the tail): UpFused ends with a poll of this rank's h_next copy instead of the
# exit barrier (every stored word canonicalized, the copy re-armed with the sentinel by this call's seam), and its
# producer CTAs re-arm this rank's y copy for the next call's seam (y's last reader, the front GEMM, is long done)
LAMPORT = os.environ.get("K3_LAMPORT", "0") == "1"
LN_MAX_CTAS = int(os.environ.get("K3_LN_MAX_CTAS", "0"))
# ZERO_TAIL (k3_tail's twin of op_kda.kernel.ZERO_TAIL): UpFused's idle producer warps zero the KDA block's FP32
# reduce-add target for the next call, instead of the core / o_proj (whose zero lines drain under the experts)
ZERO_TAIL = os.environ.get("K3_ZERO_TAIL", "0") == "1"
# UP_DSMEM: the up GEMM's split-K partial handed over through distributed shared memory (a cluster of the two
# K-split CTAs) instead of an L2 round trip with a flag
UP_DSMEM = os.environ.get("K3_UP_DSMEM", "0") == "1"
_COMPILED = {}


def _carve_kw():
    return {"preferred_smem_carveout": CARVEOUT} if CARVEOUT >= 0 else {}


class LatentNorm:
    def __init__(self, rank: int, row_flags: bool = False, rpc: int = 1):
        self.rank = rank
        self.row_flags = row_flags       # release F_LN_ROW + n once the normed row is stored (UpFused UP_FLAGS)
        # rpc (LN_MAX_CTAS): owned rows per CTA -- CTA c does rows c * rpc .. c * rpc + rpc - 1 (all its ld_reduces
        # in flight together); the barrier slot is the CTA's. Fewer, longer CTAs leave more SMs free for UpFused's
        # 112 early-launched CTAs (an SM holding one of these CTAs takes no 190 KB CTA until it leaves)
        self.rpc = rpc

    @cute.jit
    def __call__(self, lat_mc: cute.Pointer, w: cute.Pointer, out: cute.Pointer, flags: cute.Pointer,
                 flags_mc: cute.Pointer, bs: Int32, stream: cuda.CUstream):
        @cute.struct
        class Storage:
            red: cute.struct.MemRange[cutlass.Float32, NORM_WARPS * self.rpc]

        self.storage = Storage
        grid = (bs + self.rpc - 1) // self.rpc
        self.kernel(lat_mc, w, out, flags, flags_mc, bs).launch(grid=[grid, 1, 1], block=[NORM_THREADS, 1, 1],
                                                                stream=stream, use_pdl=True, **_carve_kw())

    @cute.kernel
    def kernel(self, lat_mc: cute.Pointer, w: cute.Pointer, out: cute.Pointer, flags: cute.Pointer,
               flags_mc: cute.Pointer, bs: Int32):
        tid, _, _ = cute.arch.thread_idx()
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        lane = cute.arch.lane_idx()
        b, _, _ = cute.arch.block_idx()
        st = utils.SmemAllocator().allocate(self.storage)
        red = Int32(st.red.data_ptr().toint())
        fl = Int64(flags.toint())
        flm = Int64(flags_mc.toint())
        rpc = self.rpc
        wv = ks.ld_nc_v4(Int64(w.toint()) + tid * 16)
        gen = Int32(0)
        if tid == 0:
            gen = ks.ld_u32(fl + Int64(F_NORM_GEN + b) * 4) + 1
        ks.griddep_launch()
        ks.griddep_wait()
        if tid == 0:
            ks.st_u32(fl + Int64(F_NORM_GEN + b) * 4, gen)
            ks.mc_arrive(flm + Int64(F_NORM_IN + b) * 4, False)
            ks.spin_until(fl + Int64(F_NORM_IN + b) * 4, gen * WORLD)
        cute.arch.sync_threads()
        # the CTA's rows n = b * rpc + j (a row past bs re-reads the last owned row and stores nothing)
        vs = []
        for j in cutlass.range_constexpr(rpc):
            n = b * rpc + j
            if n > bs - 1:
                n = bs - 1
            t = self.rank * bs + n
            vs.append(ks.mc_ld_reduce(Int64(lat_mc.toint()) + Int64(t) * (LATENT * 2) + tid * 16))
        for j in cutlass.range_constexpr(rpc):
            v = vs[j]
            ss = Float32(0.0)
            for q in cutlass.range_constexpr(4):
                a, c = ks.lo(v[q]), ks.hi(v[q])
                ss = ss + a * a + c * c
            ss = cute.arch.warp_reduction_sum(ss)
            if lane == 0:
                ks.st_shared_f32(red + (j * NORM_WARPS + warp) * 4, ss)
        cute.arch.sync_threads()
        for j in cutlass.range_constexpr(rpc):
            n = b * rpc + j
            if n < bs:
                v = vs[j]
                tot = Float32(0.0)
                for i in cutlass.range_constexpr(NORM_WARPS):
                    tot = tot + ks.ld_shared_f32(red + (j * NORM_WARPS + i) * 4)
                rstd = ks.rsqrt(tot * Float32(1.0 / LATENT) + Float32(EPS))
                o = []
                for q in cutlass.range_constexpr(4):
                    o.append(ks.pack((ks.lo(v[q]) * rstd) * ks.lo(wv[q]), (ks.hi(v[q]) * rstd) * ks.hi(wv[q])))
                ks.st_v4(Int64(out.toint()) + Int64(n) * (LATENT * 2) + tid * 16, o[0], o[1], o[2], o[3])
        if cutlass.const_expr(self.row_flags):
            cute.arch.sync_threads()
            if tid == 0:
                for j in cutlass.range_constexpr(rpc):
                    n = b * rpc + j
                    if n < bs:
                        ks.red_release_gpu(fl + Int64(F_LN_ROW + n) * 4, 1)


class SharedRS:
    """The shared expert's partials, reduce-scattered: shsum[n] = bf16(ld_reduce(shared partial[t])) for this rank's
    rows t = rank * bs + n; one 896-thread CTA per owned row. Launched on a side stream after the shared down GEMM
    (an event dependency, no PDL edge): a release arrival on the entry barrier; no exit barrier (every reader of
    this rank's partial finishes before the call's tail, which every rank completes before its next shared GEMM)."""

    THREADS = 896

    def __init__(self, rank: int):
        self.rank = rank

    @cute.jit
    def __call__(self, sh_mc: cute.Pointer, out: cute.Pointer, flags: cute.Pointer, flags_mc: cute.Pointer,
                 bs: Int32, stream: cuda.CUstream):
        self.kernel(sh_mc, out, flags, flags_mc, bs).launch(grid=[bs, 1, 1], block=[self.THREADS, 1, 1],
                                                            stream=stream, **_carve_kw())

    @cute.kernel
    def kernel(self, sh_mc: cute.Pointer, out: cute.Pointer, flags: cute.Pointer, flags_mc: cute.Pointer,
               bs: Int32):
        tid, _, _ = cute.arch.thread_idx()
        b, _, _ = cute.arch.block_idx()
        fl = Int64(flags.toint())
        flm = Int64(flags_mc.toint())
        t = self.rank * bs + b
        if tid == 0:
            gen = ks.ld_u32(fl + Int64(F_SH_GEN + b) * 4) + 1
            ks.st_u32(fl + Int64(F_SH_GEN + b) * 4, gen)
            ks.mc_arrive(flm + Int64(F_SH_IN + b) * 4, True)
            ks.spin_until(fl + Int64(F_SH_IN + b) * 4, gen * WORLD)
        cute.arch.sync_threads()
        v = ks.mc_ld_reduce(Int64(sh_mc.toint()) + Int64(t) * (HIDDEN * 2) + tid * 16)
        ks.st_v4(Int64(out.toint()) + Int64(b) * (HIDDEN * 2) + tid * 16, v[0], v[1], v[2], v[3])


class UpFused:
    def __init__(self, rank: int, n_tile: int, stages: int | None = None, exit: str = "gpu", epi: str = "coalesced",
                 flags: bool = False, pre_add: bool = False, ln_fused: bool = False, lamport: bool = False,
                 zero_tail: bool = False, dsmem: bool = False):
        assert n_tile in (32, 64) and exit in ("tile", "gpu") and epi in ("coalesced", "lane")
        assert not pre_add or epi == "coalesced"
        assert not ln_fused or flags, "the fused latent norm publishes the row flags the TMA warps wait for"
        assert not lamport or epi == "coalesced", "the Lamport exit canonicalizes the coalesced epilogue's stores"
        self.rank, self.n_tile, self.exit, self.epi = rank, n_tile, exit, epi
        self.flags, self.pre_add, self.ln_fused, self.lamport = flags, pre_add, ln_fused, lamport
        self.zero_tail = zero_tail       # ZERO_TAIL: the producers zero zero_bytes at zero_ptr (the KDA reduce target)
        # dsmem (UP_DSMEM): the two K-split CTAs of an m-tile form a cluster; the producer writes its FP32 partial
        # tile straight into the consumer's smem (st.shared::cluster) and arrives on the consumer's mbarrier, instead
        # of an L2 round trip (global stores, release flag, acquire spin, cg loads)
        self.dsmem = dsmem
        self.kc = LATENT // SPLITS
        self.nkb = self.kc // KBLK                 # 28
        self.mma_tiler = (128, n_tile, KBLK)
        self.ab_dtype = cutlass.BFloat16
        self.acc_dtype = cutlass.Float32
        stage_bytes = (128 + n_tile) * KBLK * 2
        self.pre_bytes = 2 * n_tile * 256 if pre_add else 0      # x and shared-sum segments of the tile
        self.part_bytes = 128 * n_tile * 4 if dsmem else 0       # the peer's FP32 partial tile (dsmem)
        ring_kb = 200 if dsmem else 180
        self.stages = stages or min(12, (ring_kb * 1024 - self.pre_bytes - self.part_bytes) // stage_bytes)
        assert self.nkb > self.stages
        self.tmem_cols = max(32, n_tile)

    @cute.jit
    def __call__(self, a_ptr: cute.Pointer, b_ptr: cute.Pointer, part_ptr: cute.Pointer, sh_mc: cute.Pointer,
                 x_ptr: cute.Pointer, hn_mc: cute.Pointer, flags: cute.Pointer, flags_mc: cute.Pointer, bs: Int32,
                 sh_ptr: cute.Pointer, lat_mc: cute.Pointer, nw_ptr: cute.Pointer, hn_loc: cute.Pointer,
                 y_loc: cute.Pointer, zero_ptr: cute.Pointer, zero_bytes: Int32, stream: cuda.CUstream):
        a = cute.make_tensor(a_ptr, cute.make_layout((HIDDEN, self.kc, SPLITS), stride=(LATENT, 1, self.kc)))
        b = cute.make_tensor(b_ptr, cute.make_layout((bs, self.kc, SPLITS), stride=(LATENT, 1, self.kc)))
        tiled_mma = sm100_utils.make_trivial_tiled_mma(
            self.ab_dtype, tcgen05.OperandMajorMode.K, tcgen05.OperandMajorMode.K, self.acc_dtype,
            tcgen05.CtaGroup.ONE, (128, self.n_tile))
        a_smem_layout_staged = sm100_utils.make_smem_layout_a(tiled_mma, self.mma_tiler, self.ab_dtype, self.stages)
        b_smem_layout_staged = sm100_utils.make_smem_layout_b(tiled_mma, self.mma_tiler, self.ab_dtype, self.stages)
        a_smem_layout = cute.slice_(a_smem_layout_staged, (None, None, None, 0))
        b_smem_layout = cute.slice_(b_smem_layout_staged, (None, None, None, 0))
        cluster_layout_vmnk = cute.tiled_divide(cute.make_layout((1, 1, 1)), (tiled_mma.thr_id.shape,))
        tma_atom_a, tma_tensor_a = cute.nvgpu.make_tiled_tma_atom_A(
            cpasync.CopyBulkTensorTileG2SOp(), a, a_smem_layout, self.mma_tiler, tiled_mma, cluster_layout_vmnk.shape)
        tma_atom_b, tma_tensor_b = cute.nvgpu.make_tiled_tma_atom_B(
            cpasync.CopyBulkTensorTileG2SOp(), b, b_smem_layout, self.mma_tiler, tiled_mma, cluster_layout_vmnk.shape)
        self.tx_bytes = cute.size_in_bytes(self.ab_dtype, a_smem_layout) + cute.size_in_bytes(self.ab_dtype,
                                                                                               b_smem_layout)

        @cute.struct
        class SharedStorage:
            full_mbar: cute.struct.MemRange[cutlass.Int64, self.stages]
            empty_mbar: cute.struct.MemRange[cutlass.Int64, self.stages]
            acc_mbar: cute.struct.MemRange[cutlass.Int64, 1]
            pre_mbar: cutlass.Int64
            tmem_holding_buf: cutlass.Int32
            gen: cute.struct.MemRange[cutlass.Int32, 1]
            sA: cute.struct.Align[cute.struct.MemRange[self.ab_dtype, cute.cosize(a_smem_layout_staged.outer)], 1024]
            sB: cute.struct.Align[cute.struct.MemRange[self.ab_dtype, cute.cosize(b_smem_layout_staged.outer)], 1024]
            sEpi: cute.struct.Align[cute.struct.MemRange[cutlass.Float32, 4 * 32 * 33], 16]
            sPre: cute.struct.Align[cute.struct.MemRange[cutlass.Uint8, max(self.pre_bytes, 16)], 128]
            part_mbar: cutlass.Int64
            sPart: cute.struct.Align[cute.struct.MemRange[cutlass.Float32, max(self.part_bytes // 4, 4)], 128]

        self.shared_storage = SharedStorage
        launch_kw = {"cluster": (1, 1, SPLITS)} if self.dsmem else {}
        self.kernel(tiled_mma, tma_atom_a, tma_tensor_a, tma_atom_b, tma_tensor_b, a_smem_layout_staged,
                    b_smem_layout_staged, part_ptr, sh_mc, x_ptr, hn_mc, flags, flags_mc, bs, a_ptr, sh_ptr, lat_mc,
                    nw_ptr, b_ptr, hn_loc, y_loc, zero_ptr, zero_bytes).launch(
            grid=[M_TILES, 1, SPLITS], block=[192, 1, 1], stream=stream, use_pdl=True, **launch_kw)

    @cute.kernel
    def kernel(self, tiled_mma: cute.TiledMma, tma_atom_a: cute.CopyAtom, mA: cute.Tensor, tma_atom_b: cute.CopyAtom,
               mB: cute.Tensor, a_smem_layout_staged: cute.ComposedLayout, b_smem_layout_staged: cute.ComposedLayout,
               part_ptr: cute.Pointer, sh_mc: cute.Pointer, x_ptr: cute.Pointer, hn_mc: cute.Pointer,
               flags: cute.Pointer, flags_mc: cute.Pointer, bs: Int32, a_raw: cute.Pointer, sh_ptr: cute.Pointer,
               lat_mc: cute.Pointer, nw_ptr: cute.Pointer, b_raw: cute.Pointer, hn_loc: cute.Pointer,
               y_loc: cute.Pointer, zero_ptr: cute.Pointer, zero_bytes: Int32):
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        tidx, _, _ = cute.arch.thread_idx()
        lane = cute.arch.lane_idx()
        bm, _, sp = cute.arch.block_idx()          # sp 0: the partial producer, 1: the consumer + epilogue
        smem = utils.SmemAllocator()
        storage = smem.allocate(self.shared_storage)
        full_mbar = storage.full_mbar.data_ptr()
        empty_mbar = storage.empty_mbar.data_ptr()
        acc_mbar = storage.acc_mbar.data_ptr()
        tmem_holding_buf = storage.tmem_holding_buf.ptr
        gen_s = Int32(storage.gen.data_ptr().toint())
        pre_mbar = Int32(storage.pre_mbar.ptr.toint())
        s_pre = Int32(storage.sPre.data_ptr().toint())
        part_mbar = Int32(storage.part_mbar.ptr.toint())
        s_part = Int32(storage.sPart.data_ptr().toint())
        sA = storage.sA.get_tensor(a_smem_layout_staged.outer, swizzle=a_smem_layout_staged.inner)
        sB = storage.sB.get_tensor(b_smem_layout_staged.outer, swizzle=b_smem_layout_staged.inner)
        fl = Int64(flags.toint())
        flm = Int64(flags_mc.toint())

        if warp_idx == 5:
            cpasync.prefetch_descriptor(tma_atom_a)
            cpasync.prefetch_descriptor(tma_atom_b)
            with cute.arch.elect_one():
                for s in cutlass.range_constexpr(self.stages):
                    cute.arch.mbarrier_init(full_mbar + s, 1)
                    cute.arch.mbarrier_init(empty_mbar + s, 1)
                cute.arch.mbarrier_init(acc_mbar, 1)
                if cutlass.const_expr(self.pre_add):
                    ks.mbar_init(pre_mbar, 1)
                if cutlass.const_expr(self.dsmem):
                    ks.mbar_init(part_mbar, 1)
            cute.arch.mbarrier_init_fence()
        if warp_idx == 0:
            cute.arch.alloc_tmem(self.tmem_cols, tmem_holding_buf)
            if lane == 0:
                if sp == 1:
                    # the consumer's call generation: the split flag and the exit barrier count calls
                    g = ks.ld_u32(fl + Int64(F_UP_GEN + bm) * 4) + 1
                    ks.st_u32(fl + Int64(F_UP_GEN + bm) * 4, g)
                    ks.st_shared_u32(gen_s, g)
        cute.arch.sync_threads()
        if cutlass.const_expr(self.dsmem):
            # the consumer's part_mbar is initialised before the producer can arrive on it
            cute.arch.cluster_arrive()
            cute.arch.cluster_wait()
        acc_tmem_ptr = cute.arch.retrieve_tmem_ptr(self.acc_dtype, alignment=16,
                                                   ptr_to_buffer_holding_addr=tmem_holding_buf)
        ks.griddep_launch()

        # ------------------------------------------------------------ TMA warp: weights before the PDL wait
        if warp_idx == 5:
            gA = cute.local_tile(mA, cute.slice_(self.mma_tiler, (None, 0, None)), (None, None, None))
            gB = cute.local_tile(mB, cute.slice_(self.mma_tiler, (0, None, None)), (None, None, None))
            thr_mma = tiled_mma.get_slice(0)
            tCgA = thr_mma.partition_A(gA)
            tCgB = thr_mma.partition_B(gB)
            one = cute.make_layout(1)
            tAsA, tAgA = cpasync.tma_partition(tma_atom_a, 0, one, cute.group_modes(sA, 0, 3),
                                               cute.group_modes(tCgA, 0, 3))
            tBsB, tBgB = cpasync.tma_partition(tma_atom_b, 0, one, cute.group_modes(sB, 0, 3),
                                               cute.group_modes(tCgB, 0, 3))
            # the first ring fill: weights (a call input) only; normed (the previous kernel's output) after the wait
            pre = min(self.stages, self.nkb)
            for kb in cutlass.range_constexpr(pre):
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive_and_expect_tx(full_mbar + kb, self.tx_bytes)
                cute.copy(tma_atom_a, tAgA[(None, bm, kb, sp)], tAsA[(None, kb)], tma_bar_ptr=full_mbar + kb)
            if cutlass.const_expr(UP_L2PF and pre < self.nkb):
                # the rest of this CTA's weight slice (rows bm * 128 .., k-blocks pre ..) into L2: 4 rows per lane
                a_base = Int64(a_raw.toint()) + (Int64(bm) * 128 * LATENT + sp * self.kc + pre * KBLK) * 2
                for r4 in cutlass.range_constexpr(4):
                    ks.prefetch_l2(a_base + Int64(r4 * 32 + lane) * (LATENT * 2), (self.nkb - pre) * KBLK * 2)
            if cutlass.const_expr(self.flags):
                # every normed row is stored (LatentNorm's per-row release flags; lane l polls rows l, l + 32), then
                # the async proxy may read them; the last CTA of the grid to pass resets the flags and the counter
                pend = Int32(1)
                while pend != 0:
                    miss = Int32(0)
                    for r2 in cutlass.range_constexpr(2):
                        b = lane + 32 * r2
                        if b < bs:
                            if ks.ld_acquire_gpu(fl + Int64(F_LN_ROW + b) * 4) == 0:
                                miss = Int32(1)
                    pend = Int32(cute.arch.vote_any_sync(miss != 0))
                fence_proxy_async_global()
                old_n = Int32(0)
                if lane == 0:
                    old_n = atom_add_acq_rel_gpu(fl + Int64(F_LN_PASS) * 4, 1)
                old_n = cute.arch.shuffle_sync(old_n, 0)
                if old_n == M_TILES * SPLITS - 1:
                    for r2 in cutlass.range_constexpr(2):
                        b = lane + 32 * r2
                        if b < bs:
                            ks.st_u32(fl + Int64(F_LN_ROW + b) * 4, 0)
                    if lane == 0:
                        ks.st_u32(fl + Int64(F_LN_PASS) * 4, 0)
            else:
                ks.griddep_wait()
            for kb in cutlass.range_constexpr(pre):
                cute.copy(tma_atom_b, tBgB[(None, 0, kb, sp)], tBsB[(None, kb)], tma_bar_ptr=full_mbar + kb)
            stage = Int32(0)                       # (pre == stages: the next use of stage 0 is its second)
            phase = Int32(0)
            for kb in cutlass.range(pre, self.nkb, unroll=1):
                cute.arch.mbarrier_wait(empty_mbar + stage, phase)
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive_and_expect_tx(full_mbar + stage, self.tx_bytes)
                cute.copy(tma_atom_a, tAgA[(None, bm, kb, sp)], tAsA[(None, stage)], tma_bar_ptr=full_mbar + stage)
                cute.copy(tma_atom_b, tBgB[(None, 0, kb, sp)], tBsB[(None, stage)], tma_bar_ptr=full_mbar + stage)
                stage = stage + 1
                if stage == self.stages:
                    stage = Int32(0)
                    phase = phase ^ 1

        # ------------------------------------------------------------ MMA warp
        if warp_idx == 4:
            tCrA = tiled_mma.make_fragment_A(sA)
            tCrB = tiled_mma.make_fragment_B(sB)
            acc_shape = tiled_mma.partition_shape_C((128, self.n_tile))
            tCtAcc = cute.make_tensor(acc_tmem_ptr, tiled_mma.make_fragment_C(acc_shape).layout)
            tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
            stage = Int32(0)
            phase = Int32(0)
            for kb in cutlass.range(self.nkb, unroll=1):
                cute.arch.mbarrier_wait(full_mbar + stage, phase)
                for k in cutlass.range_constexpr(KBLK // 16):
                    cute.gemm(tiled_mma, tCtAcc, tCrA[(None, None, k, stage)], tCrB[(None, None, k, stage)], tCtAcc)
                    tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                with cute.arch.elect_one():
                    tcgen05.commit(empty_mbar + stage)
                stage = stage + 1
                if stage == self.stages:
                    stage = Int32(0)
                    phase = phase ^ 1
            with cute.arch.elect_one():
                tcgen05.commit(acc_mbar)

        # ------------------------------------------------------------ epilogue warps
        if warp_idx < 4:
            if cutlass.const_expr(self.ln_fused):
                # CTA (m, 0), m < bs: the latent norm of owned row m (LatentNorm's work) before this CTA's epilogue
                if sp == 0:
                    if bm < bs:
                        ks.griddep_wait()                        # this rank's expert kernel (its latent partial) is done
                        if tidx == 0:
                            gen = ks.ld_u32(fl + Int64(F_NORM_GEN + bm) * 4) + 1
                            ks.st_u32(fl + Int64(F_NORM_GEN + bm) * 4, gen)
                            ks.mc_arrive(flm + Int64(F_NORM_IN + bm) * 4, False)
                            ks.spin_until(fl + Int64(F_NORM_IN + bm) * 4, gen * WORLD)
                        cute.arch.barrier(barrier_id=1, number_of_threads=128)
                        tok = self.rank * bs + bm
                        lat_row = Int64(lat_mc.toint()) + Int64(tok) * (LATENT * 2)
                        red = Int32(storage.sEpi.data_ptr().toint())
                        vs = []
                        ss = Float32(0.0)
                        for c in cutlass.range_constexpr((LATENT // 8 + 127) // 128):
                            ch = c * 128 + tidx
                            chc = ch
                            if chc > LATENT // 8 - 1:
                                chc = Int32(LATENT // 8 - 1)      # (the last pass's extra threads re-read the last chunk)
                            v = ks.mc_ld_reduce(lat_row + chc * 16)
                            okf = Float32(0.0)
                            if ch < LATENT // 8:
                                okf = Float32(1.0)
                            for q in cutlass.range_constexpr(4):
                                a, b2 = ks.lo(v[q]), ks.hi(v[q])
                                ss = ss + okf * (a * a + b2 * b2)
                            vs.append(v)
                        ss = cute.arch.warp_reduction_sum(ss)
                        if lane == 0:
                            ks.st_shared_f32(red + warp_idx * 4, ss)
                        cute.arch.barrier(barrier_id=1, number_of_threads=128)
                        tot = Float32(0.0)
                        for i in cutlass.range_constexpr(4):
                            tot = tot + ks.ld_shared_f32(red + i * 4)
                        rstd = ks.rsqrt(tot * Float32(1.0 / LATENT) + Float32(EPS))
                        for c in cutlass.range_constexpr((LATENT // 8 + 127) // 128):
                            ch = c * 128 + tidx
                            if ch < LATENT // 8:
                                wv = ks.ld_nc_v4(Int64(nw_ptr.toint()) + ch * 16)
                                v = vs[c]
                                o = []
                                for q in cutlass.range_constexpr(4):
                                    o.append(ks.pack((ks.lo(v[q]) * rstd) * ks.lo(wv[q]),
                                                     (ks.hi(v[q]) * rstd) * ks.hi(wv[q])))
                                ks.st_v4(Int64(b_raw.toint()) + Int64(bm) * (LATENT * 2) + ch * 16, o[0], o[1], o[2],
                                         o[3])
                        cute.arch.barrier(barrier_id=1, number_of_threads=128)
                        if tidx == 0:
                            ks.red_release_gpu(fl + Int64(F_LN_ROW + bm) * 4, 1)
            atom_t2r = cute.make_copy_atom(tcgen05.Ld32x32bOp(tcgen05.Repetition.x32), self.acc_dtype)
            row = warp_idx * 32 + lane                       # this thread's weight row within the tile
            part = Int64(part_ptr.toint()) + (Int64(bm) * (128 * self.n_tile) + Int64(row) * self.n_tile) * 4
            stg = Int32(storage.sEpi.data_ptr().toint()) + warp_idx * (32 * 33 * 4)
            g = ks.ld_shared_u32(gen_s)
            if cutlass.const_expr(self.pre_add):
                if sp == 1:
                    if tidx == 0:
                        # the tile's x[t, bm * 128 ..] and shsum[n, bm * 128 ..] segments (256 bytes per owned row)
                        ks.mbar_expect_tx(pre_mbar, bs * 512)
                        for n in cutlass.range(bs, unroll=1):
                            ks.bulk_g2s(s_pre + n * 256,
                                        Int64(x_ptr.toint()) + (Int64(self.rank * bs + n) * HIDDEN + bm * 128) * 2,
                                        Int32(256), pre_mbar)
                            ks.bulk_g2s(s_pre + (self.n_tile + n) * 256,
                                        Int64(sh_ptr.toint()) + (Int64(n) * HIDDEN + bm * 128) * 2, Int32(256),
                                        pre_mbar)
            if cutlass.const_expr(self.lamport):
                if sp == 0:
                    # producer CTAs, idle until their accumulator: re-arm this rank's y copy with the sentinel for the
                    # next call's seam (chunks bm * 128 + tidx + k * 7168 of the N x 448 chunks)
                    y_chunks = bs * 8 * (HIDDEN // 8)
                    yi = bm * 128 + tidx
                    while yi < y_chunks:
                        ks.st_v4(Int64(y_loc.toint()) + Int64(yi) * 16, Int32(ks.SENT), Int32(ks.SENT),
                                 Int32(ks.SENT), Int32(ks.SENT))
                        yi = yi + M_TILES * 128
            if cutlass.const_expr(self.zero_tail):
                if sp == 0:
                    # producer CTAs, idle until their accumulator: zero the KDA block's reduce-add target for the next
                    # call (ZERO_TAIL: 16-byte chunks bm * 128 + tidx + k * 7168 of zero_bytes)
                    n16 = zero_bytes >> 4
                    zi = bm * 128 + tidx
                    while zi < n16:
                        ks.st_v4(Int64(zero_ptr.toint()) + Int64(zi) * 16, Int32(0), Int32(0), Int32(0), Int32(0))
                        zi = zi + M_TILES * 128
            cute.arch.mbarrier_wait(acc_mbar, 0)
            if sp == 0:
                # producer: the FP32 partial tile to the L2 scratch (row-major per weight row), then release
                for cc in cutlass.range_constexpr(self.n_tile // 32):
                    t_ptr = acc_tmem_ptr + cute.assume(((warp_idx * 32) << 16) + cc * 32, divby=16)
                    tmem_t = cute.make_tensor(t_ptr, cute.make_layout((((32, 32), 1),), stride=(((1 << 16, 1), 0),)))
                    r_acc = cute.make_rmem_tensor(cute.make_layout((((32,), 1),), stride=(((1,), 0),)).shape,
                                                  self.acc_dtype)
                    cute.copy(atom_t2r, tmem_t, r_acc)
                    cute.arch.fence_view_async_tmem_load()
                    for i in cutlass.range_constexpr(8):
                        if cutlass.const_expr(self.dsmem):
                            # straight into the consumer's sPart (cluster rank 1), the same row-major tile layout
                            caddr = ptx_mapa(s_part + (row * self.n_tile + cc * 32 + 4 * i) * 4, Int32(1))
                            ks.st_cluster_v4(caddr, ks.f32_bits(r_acc[4 * i]), ks.f32_bits(r_acc[4 * i + 1]),
                                             ks.f32_bits(r_acc[4 * i + 2]), ks.f32_bits(r_acc[4 * i + 3]))
                        else:
                            ks.st_v4(part + (cc * 32 + 4 * i) * 4, ks.f32_bits(r_acc[4 * i]),
                                     ks.f32_bits(r_acc[4 * i + 1]), ks.f32_bits(r_acc[4 * i + 2]),
                                     ks.f32_bits(r_acc[4 * i + 3]))
                if cutlass.const_expr(self.dsmem):
                    ptx_fence_acq_rel_cluster()
                cute.arch.barrier(barrier_id=1, number_of_threads=128)
                if tidx == 0:
                    if cutlass.const_expr(self.dsmem):
                        ptx_mbar_arrive_cluster(ptx_mapa(part_mbar, Int32(1)))
                    else:
                        ks.red_release_gpu(fl + Int64(F_SPLIT + bm) * 4, 1)
            else:
                # consumer: wait for the partial, add it, then the epilogue: h_next = bf16(bf16(bf16(acc) + shared
                # sum) + x) of the owned rows, multicast to every rank
                if cutlass.const_expr(self.dsmem):
                    ptx_mbar_wait_cluster(part_mbar, Int32(0))      # (every epilogue thread: its own acquire)
                else:
                    if tidx == 0:
                        ks.spin_until_gpu(fl + Int64(F_SPLIT + bm) * 4, g)
                if cutlass.const_expr(self.pre_add):
                    ks.mbar_wait(pre_mbar, 0)
                cute.arch.barrier(barrier_id=1, number_of_threads=128)
                for cc in cutlass.range_constexpr(self.n_tile // 32):
                    col = cc * 32
                    if col < bs:
                        t_ptr = acc_tmem_ptr + cute.assume(((warp_idx * 32) << 16) + col, divby=16)
                        tmem_t = cute.make_tensor(t_ptr, cute.make_layout((((32, 32), 1),),
                                                                          stride=(((1 << 16, 1), 0),)))
                        r_acc = cute.make_rmem_tensor(cute.make_layout((((32,), 1),), stride=(((1,), 0),)).shape,
                                                      self.acc_dtype)
                        cute.copy(atom_t2r, tmem_t, r_acc)
                        cute.arch.fence_view_async_tmem_load()
                        for i in cutlass.range_constexpr(8):
                            if cutlass.const_expr(self.dsmem):
                                pv = ks.ld_shared_v4(s_part + (row * self.n_tile + col + 4 * i) * 4)
                            else:
                                pv = ks.ld_cg_v4(part + (col + 4 * i) * 4)
                            for q in cutlass.range_constexpr(4):
                                r_acc[4 * i + q] = r_acc[4 * i + q] + ks.f32_from_bits(pv[q])
                        if cutlass.const_expr(self.epi == "coalesced"):
                            # bf16(acc) of (token col + i, column warp * 32 + lane) -> stage[i][128 columns]
                            stage = Int32(storage.sEpi.data_ptr().toint())
                            for i in cutlass.range_constexpr(32):
                                ks.st_shared_b16(stage + (i * 128 + warp_idx * 32 + lane) * 2,
                                                 ks.pack(r_acc[i], Float32(0.0)))
                            cute.arch.barrier(barrier_id=1, number_of_threads=128)
                            # 32 tokens x 16 chunks of 16 bytes: thread tidx takes (token, chunk) = p // 16, p % 16
                            # for p = tidx + 128 k: half a warp covers one token's 256 contiguous bytes
                            for k in cutlass.range_constexpr(4):
                                pidx = tidx + 128 * k
                                tok = pidx >> 4
                                chk = pidx & 15
                                n = col + tok
                                if n < bs:
                                    t = self.rank * bs + n
                                    off = (Int64(t) * HIDDEN + Int64(bm * 128)) * 2 + chk * 16
                                    sw = ks.ld_shared_v4(stage + (tok * 128 + chk * 8) * 2)
                                    if cutlass.const_expr(self.pre_add):
                                        xw = ks.ld_shared_v4(s_pre + n * 256 + chk * 16)
                                        shw = ks.ld_shared_v4(s_pre + (self.n_tile + n) * 256 + chk * 16)
                                    else:
                                        shw = ks.ld_cg_v4(Int64(sh_ptr.toint()) + (Int64(n) * HIDDEN + bm * 128) * 2
                                                          + chk * 16)
                                        xw = ks.ld_v4(Int64(x_ptr.toint()) + off)
                                    o = []
                                    for q in cutlass.range_constexpr(4):
                                        w = ks.bf16x2_add(ks.bf16x2_add(sw[q], shw[q]), xw[q])
                                        if cutlass.const_expr(self.lamport):
                                            w = ks.canon_bf16x2(w)
                                        o.append(w)
                                    ks.mc_st(Int64(hn_mc.toint()) + off, o[0], o[1], o[2], o[3])
                            cute.arch.barrier(barrier_id=1, number_of_threads=128)
                        else:
                            for i in cutlass.range_constexpr(32):
                                ks.st_shared_f32(stg + (i * 33 + lane) * 4, r_acc[i])
                            cute.arch.sync_warp()
                            n = col + lane
                            if n < bs:
                                t = self.rank * bs + n
                                off = (Int64(t) * HIDDEN + Int64(bm * 128 + warp_idx * 32)) * 2
                                words = []
                                for q in cutlass.range_constexpr(16):
                                    words.append(ks.pack(ks.ld_shared_f32(stg + (lane * 33 + 2 * q) * 4),
                                                         ks.ld_shared_f32(stg + (lane * 33 + 2 * q + 1) * 4)))
                                shw = []
                                xw = []
                                for v in cutlass.range_constexpr(4):
                                    shw.extend(ks.mc_ld_reduce(Int64(sh_mc.toint()) + off + 16 * v))
                                    xw.extend(ks.ld_v4(Int64(x_ptr.toint()) + off + 16 * v))
                                for q in cutlass.range_constexpr(16):
                                    words[q] = ks.bf16x2_add(ks.bf16x2_add(words[q], shw[q]), xw[q])
                                for v in cutlass.range_constexpr(4):
                                    ks.mc_st(Int64(hn_mc.toint()) + off + 16 * v, words[4 * v], words[4 * v + 1],
                                             words[4 * v + 2], words[4 * v + 3])
                            cute.arch.sync_warp()
                # exit barrier: every rank's stores of the tile (gpu: of every tile) are visible here
                cute.arch.barrier(barrier_id=1, number_of_threads=128)
                if cutlass.const_expr(not self.lamport):
                    if tidx == 0:
                        if cutlass.const_expr(self.exit == "tile"):
                            tg = ks.ld_u32(fl + Int64(F_UP_TGEN + bm) * 4) + 1
                            ks.st_u32(fl + Int64(F_UP_TGEN + bm) * 4, tg)
                            ks.mc_arrive(flm + Int64(F_UP_OUT + bm) * 4, True)
                            ks.spin_until(fl + Int64(F_UP_OUT + bm) * 4, tg * WORLD)
                        else:
                            ks.gpu_exit_barrier(fl, flm, bm, M_TILES, F_UP_DONE, F_UP_XGEN, F_UP_XFLAG)

        if cutlass.const_expr(self.lamport):
            # the data is the flag: all 192 threads of every CTA poll their share of this rank's h_next copy (chunk
            # (bm * 2 + sp) * 192 + tidx + k * 21504 of the N x 896 chunks; bs <= 48: at most 16 each)
            poll_stride = M_TILES * SPLITS * 192
            ks.poll_landed(Int64(hn_loc.toint()), (bm * SPLITS + sp) * 192 + tidx, Int32(poll_stride),
                           bs * 8 * (HIDDEN // 8), 16)

        cute.arch.sync_threads()
        if warp_idx == 0:
            cute.arch.relinquish_tmem_alloc_permit()
            cute.arch.dealloc_tmem(acc_tmem_ptr, self.tmem_cols)
        if cutlass.const_expr(self.flags):
            if tidx == 0:
                ks.griddep_wait()                  # (this grid completes only after LatentNorm's)


@ks.dsl_user_op
def fence_proxy_async_global(*, loc=None, ip=None):
    ks._asm(None, [], "fence.proxy.async.global;", "", loc=loc, ip=ip)


@ks.dsl_user_op
def atom_add_acq_rel_gpu(addr, val, *, loc=None, ip=None) -> Int32:
    return Int32(ks._asm(ks.T.i32(), [ks._v(addr, Int64, loc, ip), ks._v(val, Int32, loc, ip)],
                         "atom.acq_rel.gpu.global.add.u32 $0, [$1], $2;", "=r,l,r", loc=loc, ip=ip))


def _ptr(address, dtype=cutlass.BFloat16):
    return make_ptr(dtype, address if isinstance(address, int) else address.data_ptr(), cute.AddressSpace.gmem,
                    assumed_align=16)


def latent_norm(rank, lat_mc, norm_w, out, flags, flags_mc, bs):
    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    args = (_ptr(lat_mc), _ptr(norm_w), _ptr(out), _ptr(flags, cutlass.Int32), _ptr(flags_mc, cutlass.Int32),
            Int32(bs), stream)
    rpc = max(1, -(-bs // LN_MAX_CTAS)) if LN_MAX_CTAS > 0 else 1
    key = ("latent_norm", rank, UP_FLAGS, CARVEOUT, rpc)
    if key not in _COMPILED:
        _COMPILED[key] = cute.compile(LatentNorm(rank, row_flags=UP_FLAGS, rpc=rpc), *args)
    _COMPILED[key](*args)


def up_fused(rank, w_up, normed, part, sh_mc, x, hn_mc, flags, flags_mc, bs, shsum=None, lat_mc=0, norm_w=None,
             hn_loc=0, y_loc=0, zero_ptr=0, zero_bytes=0):
    """shsum: the local shared sums of the owned rows (SharedRS; the "coalesced" epilogue reads them), or None.
    lat_mc / norm_w (UP_LN_FUSED): the latent partials' multicast address and routed_expert_norm -- the kernel does
    the latent norm itself (no latent_norm call). hn_loc / y_loc (LAMPORT): this rank's copies of h_next (polled at
    the exit) and of y (re-armed with the sentinel for the next call's seam)."""
    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    n_tile = 32 if bs <= 32 else 64
    epi = UP_EPI if shsum is not None else "lane"
    fused = UP_LN_FUSED and norm_w is not None
    lamport = LAMPORT and epi == "coalesced"
    zero_tail = ZERO_TAIL and not isinstance(zero_ptr, int) and zero_bytes > 0
    dsmem = UP_DSMEM and epi == "coalesced"
    if lamport:
        assert not isinstance(hn_loc, int) and not isinstance(y_loc, int) and bs <= 48, \
            "LAMPORT needs this rank's h_next and y copies (bs <= 48)"
    args = (_ptr(w_up), _ptr(normed), _ptr(part, cutlass.Float32), _ptr(sh_mc), _ptr(x), _ptr(hn_mc),
            _ptr(flags, cutlass.Int32), _ptr(flags_mc, cutlass.Int32), Int32(bs),
            _ptr(shsum if shsum is not None else 0), _ptr(lat_mc), _ptr(norm_w if norm_w is not None else 0),
            _ptr(hn_loc), _ptr(y_loc), _ptr(zero_ptr if zero_tail else 0, cutlass.Float32), Int32(zero_bytes),
            stream)
    pre_add = UP_PRE_ADD and epi == "coalesced"
    flags_on = UP_FLAGS or fused
    key = ("up_fused", rank, n_tile, UP_L2PF, UP_EXIT, epi, flags_on, pre_add, fused, lamport, zero_tail, dsmem)
    if key not in _COMPILED:
        _COMPILED[key] = cute.compile(UpFused(rank, n_tile, exit=UP_EXIT, epi=epi, flags=flags_on, pre_add=pre_add,
                                              ln_fused=fused, lamport=lamport, zero_tail=zero_tail, dsmem=dsmem),
                                      *args)
    _COMPILED[key](*args)


def shared_rs(rank, sh_mc, shsum, flags, flags_mc, bs):
    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    args = (_ptr(sh_mc), _ptr(shsum), _ptr(flags, cutlass.Int32), _ptr(flags_mc, cutlass.Int32), Int32(bs), stream)
    key = ("shared_rs", rank, CARVEOUT)
    if key not in _COMPILED:
        _COMPILED[key] = cute.compile(SharedRS(rank), *args)
    _COMPILED[key](*args)
