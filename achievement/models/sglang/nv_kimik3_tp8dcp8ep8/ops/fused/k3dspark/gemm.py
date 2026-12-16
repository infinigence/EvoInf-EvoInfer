"""Skinny BF16 GEMM for the draft round's projections (CuTe DSL, tcgen05, 2-CTA pairs).

    C[l][n, m] (+)= sum_k A[l][m, k] * B[l][n, k]

A is the weight (m = output feature, the MMA M side: a 2-CTA pair takes 256 weight rows, 128 per CTA), B the
activation rows (n = token row, the MMA N side: all rows of the call in one pair, up to 384 = two MMA N blocks,
each CTA of the pair holding half of them), so every weight byte is read once and each activation tile once
per pair.  The batch mode L carries the heads of a bmm.  Grid z splits K into ``split`` ragged slices for the
long-K projections; their partial sums go out through TMA reduce-add into a zeroed FP32 buffer (``reduce``),
whose consumer re-zeroes it.  C keeps m contiguous (the [rows, features] layout the layer uses); the epilogue
goes TMEM -> registers -> SMEM -> TMA store.
"""

from __future__ import annotations

import cuda.bindings.driver as cuda

import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
import cutlass.utils as utils
import cutlass.utils.blackwell_helpers as sm100_utils
from cutlass.cute.nvgpu import cpasync, tcgen05
from cutlass.cute.nvgpu.tcgen05 import OperandMajorMode
from cutlass.pipeline import pipeline_init_arrive, pipeline_init_wait
from cutlass.utils.gemm.sm100 import (epilogue_smem_copy_and_partition, epilogue_tmem_copy_and_partition,
                                      transform_partitioned_tensor_layout)

from . import ptx

CTA_M = 128
K_BLK = 64
SMEM_LIMIT = 227 * 1024


@cute.jit
def gemm_tail_signal(counter_addr: cutlass.Int64, n_ctas: cutlass.Int32, flag_mc: cutlass.Int64):
    """comm.last_cta_signal: the last of n_ctas CTAs (acq_rel counter) resets the counter and bumps the multicast
    flag with release / sys semantics."""
    old = ptx.atom_add_acq_rel_gpu_u32(counter_addr, cutlass.Int32(1))
    if old == n_ctas - 1:
        ptx.st_b32_relaxed_gpu(counter_addr, cutlass.Int32(0))
        ptx.fence_acq_rel_sys()
        ptx.multimem_red_add_release_sys_u32(flag_mc, cutlass.Int32(1))


@cute.jit
def poll_flag(flag_addr: cutlass.Int64, epoch_ptr: cutlass.Int64):
    """Spin (one thread) until the flag word reaches 8 * (epoch + 1): the fused all-reduce + norm of every rank
    has multicast its rows of this GEMM's activations (comm.py's protocol; the 4 s give-up of comm.wait_flag)."""
    epoch = cute.arch.load(cute.make_ptr(cutlass.Int32, epoch_ptr, mem_space=cute.AddressSpace.gmem).llvm_ptr,
                           cutlass.Int32)
    target = (epoch + 1) * 8
    p = cute.make_ptr(cutlass.Int32, flag_addr, mem_space=cute.AddressSpace.gmem).llvm_ptr
    v = cute.arch.load(p, cutlass.Int32, sem="acquire", scope="sys")
    if v < target:
        t0 = cute.arch.globaltimer()
        while v < target:
            v = cute.arch.load(p, cutlass.Int32, sem="acquire", scope="sys")
            if cute.arch.globaltimer() - t0 > cutlass.Int64(4_000_000_000):
                v = target


class SkinnyGemm:
    """One compiled GEMM shape class: ``n_tot`` activation rows in ``n_tot // n_blk`` MMA blocks."""

    epilogue_warp_id = (0, 1, 2, 3)
    mma_warp = 4
    tma_warp = 5
    epilog_sync_bar_id = 2

    def __init__(self, n_tot: int, a_major_mn: bool = False, c_dtype=cutlass.BFloat16,
                 reduce: bool = False, use_pdl: bool = True, iket: bool = False, min_k_tiles: int = 1 << 30,
                 late_wait: bool = False, cta_m: int = 128, k_blk: int = 64, smem_limit: int = SMEM_LIMIT,
                 prewait: int = 99, trace=(0, 0), partials: bool = False):
        # ``partials``: split-K slice z stores its partial sum into C[:, :, z] (plain TMA store, C's third mode =
        # split) instead of reduce-adding; the consumer sums the slices in a fixed order (deterministic, and the
        # order can follow cuBLAS's)
        assert not (partials and reduce)
        self.partials = partials
        self.iket = iket
        self.prewait_cap = prewait
        self.trace = trace          # (buffer address, slot): trace_cute events, 0 = off
        self.k_blk = k_blk
        # weight rows per CTA: 128 (pair M = 256) or 64 (pair M = 128: twice the CTAs for a small M)
        assert cta_m in (64, 128)
        self.cta_m = cta_m
        # ``late_wait``: neither operand nor the output depends on the previous kernel (g_proj reads the
        # layer input and adds into a buffer zeroed long before): the PDL wait moves to the very end, so the
        # whole GEMM overlaps its predecessor -- the wait only keeps the chain transitive (this grid cannot
        # complete before its predecessor).
        self.late_wait = late_wait
        assert n_tot % 32 == 0 and n_tot <= 512
        self.n_tot = n_tot
        self.n_blocks = 1 if n_tot <= 256 else 2
        self.n_blk = n_tot // self.n_blocks
        self.a_major = OperandMajorMode.MN if a_major_mn else OperandMajorMode.K
        self.c_dtype = c_dtype
        self.acc_dtype = cutlass.Float32
        self.reduce = reduce
        self.use_pdl = use_pdl
        self.use_2cta_instrs = True
        self.cta_tile_shape_mnk = (cta_m, n_tot, k_blk)
        stage_bytes = (cta_m + n_tot // 2) * k_blk * 2
        # Every CTA prefetches ``stages`` weight tiles before its first wait, so a CTA must own at least that
        # many k-tiles (the caller passes the smallest per-CTA k-tile count of the split).
        self.stages = max(1, min(10, (smem_limit - 4096) // stage_bytes, min_k_tiles))
        self.ab_bytes = self.stages * stage_bytes
        self.threads = 32 * 6
        self.prewait = min(self.stages, self.prewait_cap)

    @cute.jit
    def _ev(self, ev: cutlass.Constexpr):
        pass

    def _push(self, name):
        if cutlass.const_expr(self.iket):
            from cutlass.cute.experimental import iket
            iket.range_push(name)

    def _pop(self):
        if cutlass.const_expr(self.iket):
            from cutlass.cute.experimental import iket
            iket.range_pop()

    @cute.jit
    def __call__(self, mA: cute.Tensor, mB: cute.Tensor, mC: cute.Tensor, split: cutlass.Int32,
                 flag_addr: cutlass.Int64, epoch_ptr: cutlass.Int64, arr_counter: cutlass.Int64,
                 arr_flag_mc: cutlass.Int64, stream: cuda.CUstream):
        """flag_addr != 0: the TMA warp polls that flag word (ld.acquire.sys) for 8 * (epoch + 1) before it loads
        the activations (the all-reduce + norm of another rank wrote them). arr_counter != 0: the last CTA to finish
        its stores (an acq_rel counter over the grid) bumps the multicast flag arr_flag_mc (release, sys): the
        all-reduce consumer's "partial complete" arrival, issued from the GEMM's tail instead of a later kernel."""
        ab = cutlass.BFloat16
        tiled_mma = sm100_utils.make_trivial_tiled_mma(
            ab, self.a_major, OperandMajorMode.K, self.acc_dtype, tcgen05.CtaGroup.TWO,
            (2 * self.cta_m, self.n_blk))
        mma_tiler = (2 * self.cta_m, self.n_tot, self.k_blk)
        cluster_shape_mnk = (2, 1, 1)
        cta_layout_vmnk = cute.tiled_divide(cute.make_layout(cluster_shape_mnk), (tiled_mma.thr_id.shape,))

        a_smem_layout = sm100_utils.make_smem_layout_a(tiled_mma, mma_tiler, ab, self.stages)
        b_smem_layout = sm100_utils.make_smem_layout_b(tiled_mma, mma_tiler, ab, self.stages)
        a_op = sm100_utils.cluster_shape_to_tma_atom_A((2, 1), tiled_mma.thr_id)
        b_op = sm100_utils.cluster_shape_to_tma_atom_B((2, 1), tiled_mma.thr_id)
        a_one = cute.slice_(a_smem_layout, (None, None, None, 0))
        b_one = cute.slice_(b_smem_layout, (None, None, None, 0))
        tma_atom_a, tma_a = cute.nvgpu.make_tiled_tma_atom_A(
            a_op, mA, a_one, mma_tiler, tiled_mma, cta_layout_vmnk.shape)
        tma_atom_b, tma_b = cute.nvgpu.make_tiled_tma_atom_B(
            b_op, mB, b_one, mma_tiler, tiled_mma, cta_layout_vmnk.shape)
        tx_bytes = (cute.size_in_bytes(ab, a_one) + cute.size_in_bytes(ab, b_one)) * 2

        self.c_layout = utils.LayoutEnum.from_tensor(mC)
        epi_tile = sm100_utils.compute_epilogue_tile_shape(
            self.cta_tile_shape_mnk, True, self.c_layout, self.c_dtype)
        sub_bytes = cute.size(epi_tile[0]) * cute.size(epi_tile[1]) * (self.c_dtype.width // 8)
        n_sub = (self.cta_m // cute.size(epi_tile[0])) * (self.n_tot // cute.size(epi_tile[1]))
        self.num_c_stage = max(1, min(n_sub, self.ab_bytes // sub_bytes))
        c_smem_layout = sm100_utils.make_smem_layout_epi(self.c_dtype, self.c_layout, epi_tile,
                                                         self.num_c_stage)
        c_op = (cpasync.CopyReduceBulkTensorTileS2GOp(reduction_kind=cute.ReductionKind.ADD)
                if self.reduce else cpasync.CopyBulkTensorTileS2GOp())
        tma_atom_c, tma_c = cpasync.make_tiled_tma_atom(
            c_op, mC, cute.select(c_smem_layout, mode=[0, 1]), epi_tile)

        m_pairs = (mA.shape[0] + 2 * self.cta_m - 1) // (2 * self.cta_m)
        acc_fake = tiled_mma.make_fragment_C(cute.append(tiled_mma.partition_shape_C(mma_tiler[:2]), 1))
        self.tmem_cols = utils.get_num_tmem_alloc_cols(acc_fake, arch="sm_100")

        @cute.struct
        class SharedStorage:
            ab_mbar: cute.struct.MemRange[cutlass.Int64, self.stages * 2]
            acc_mbar: cute.struct.MemRange[cutlass.Int64, 2]
            tmem_dealloc_mbar: cutlass.Int64
            tmem_holding_buf: cutlass.Int32

        self.kernel(tiled_mma, tma_atom_a, tma_a, tma_atom_b, tma_b, tma_atom_c, tma_c,
                    a_smem_layout, b_smem_layout, c_smem_layout, epi_tile,
                    cta_layout_vmnk, tx_bytes, split, flag_addr, epoch_ptr, arr_counter, arr_flag_mc,
                    SharedStorage).launch(
            grid=(2 * m_pairs, mA.shape[2], split),
            block=(self.threads, 1, 1),
            cluster=cluster_shape_mnk,
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.kernel
    def kernel(self, tiled_mma: cute.TiledMma, tma_atom_a: cute.CopyAtom, mA: cute.Tensor,
               tma_atom_b: cute.CopyAtom, mB: cute.Tensor, tma_atom_c: cute.CopyAtom, mC: cute.Tensor,
               a_smem_layout: cute.ComposedLayout, b_smem_layout: cute.ComposedLayout,
               c_smem_layout: cute.ComposedLayout, epi_tile: cute.Tile,
               cta_layout_vmnk: cute.Layout, tx_bytes: cutlass.Constexpr, split: cutlass.Int32,
               flag_addr: cutlass.Int64, epoch_ptr: cutlass.Int64, arr_counter: cutlass.Int64,
               arr_flag_mc: cutlass.Int64, SharedStorage: cutlass.Constexpr):
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        tidx, _, _ = cute.arch.thread_idx()
        bidx, bidy, bidz = cute.arch.block_idx()
        gdx, gdy, gdz = cute.arch.grid_dim()
        cta_rank = cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())
        coord_vmnk = cta_layout_vmnk.get_flat_coord(cta_rank)
        cta_v = bidx % 2
        is_leader = cta_v == 0
        pair = bidx // 2
        l_idx = bidy

        if warp_idx == self.tma_warp:
            cpasync.prefetch_descriptor(tma_atom_a)
            cpasync.prefetch_descriptor(tma_atom_b)
            cpasync.prefetch_descriptor(tma_atom_c)

        smem = utils.SmemAllocator()
        storage = smem.allocate(SharedStorage)
        sA = smem.allocate_tensor(element_type=cutlass.BFloat16, layout=a_smem_layout.outer,
                                  byte_alignment=1024, swizzle=a_smem_layout.inner)
        sB = smem.allocate_tensor(element_type=cutlass.BFloat16, layout=b_smem_layout.outer,
                                  byte_alignment=1024, swizzle=b_smem_layout.inner)
        # The epilogue staging reuses the A / B stage memory: it is written only after the accumulator is
        # complete, i.e. after the last MMA has read the last stage (and every TMA load has landed).
        sC = cute.make_tensor(cute.recast_ptr(sA.iterator, c_smem_layout.inner, dtype=self.c_dtype),
                              c_smem_layout.outer)

        ab_pipe = pipeline.PipelineTmaUmma.create(
            barrier_storage=storage.ab_mbar.data_ptr(),
            num_stages=self.stages,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1),
            tx_count=tx_bytes,
            cta_layout_vmnk=cta_layout_vmnk,
            defer_sync=True,
        )
        ab_producer, ab_consumer = ab_pipe.make_participants()
        acc_pipeline = pipeline.PipelineUmmaAsync.create(
            barrier_storage=storage.acc_mbar.data_ptr(),
            num_stages=1,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 2 * len(self.epilogue_warp_id)),
            cta_layout_vmnk=cta_layout_vmnk,
            defer_sync=True,
        )
        tmem_alloc_bar = pipeline.NamedBarrier(barrier_id=1, num_threads=32 * 5)
        tmem = utils.TmemAllocator(
            storage.tmem_holding_buf.ptr,
            barrier_for_retrieve=tmem_alloc_bar,
            allocator_warp_id=self.epilogue_warp_id[0],
            is_two_cta=True,
            two_cta_tmem_dealloc_mbar_ptr=storage.tmem_dealloc_mbar.ptr,
        )
        pipeline_init_arrive(cluster_shape_mn=cta_layout_vmnk, is_relaxed=True)

        mma_tiler = (2 * self.cta_m, self.n_tot, self.k_blk)
        # (bM, bK, RestM, RestK, RestL) / (bN, bK, RestN, RestK, RestL) / (bM, bN, RestM, RestN, RestL)
        gA = cute.local_tile(mA, cute.slice_(mma_tiler, (None, 0, None)), (None, None, None))
        gB = cute.local_tile(mB, cute.slice_(mma_tiler, (0, None, None)), (None, None, None))
        gC = cute.local_tile(mC, cute.slice_(mma_tiler, (None, None, 0)), (None, None, None))
        k_tiles = cute.size(gA, mode=[3])
        kt0 = bidz * k_tiles // split
        kt1 = (bidz + 1) * k_tiles // split
        thr_mma = tiled_mma.get_slice(cta_v)
        tCgA = thr_mma.partition_A(gA)
        tCgB = thr_mma.partition_B(gB)
        tCgC = thr_mma.partition_C(gC)
        tAsA, tAgA = cpasync.tma_partition(
            tma_atom_a, coord_vmnk[2], cute.make_layout(cute.slice_(cta_layout_vmnk, (0, 0, None, 0)).shape),
            cute.group_modes(sA, 0, 3), cute.group_modes(tCgA, 0, 3))
        tBsB, tBgB = cpasync.tma_partition(
            tma_atom_b, coord_vmnk[1], cute.make_layout(cute.slice_(cta_layout_vmnk, (0, None, 0, 0)).shape),
            cute.group_modes(sB, 0, 3), cute.group_modes(tCgB, 0, 3))
        tCrA = tiled_mma.make_fragment_A(sA)
        tCrB = tiled_mma.make_fragment_B(sB)
        acc_shape = tiled_mma.partition_shape_C(mma_tiler[:2])
        tCtAcc_fake = tiled_mma.make_fragment_C(cute.append(acc_shape, 1))

        a_mask = cpasync.create_tma_multicast_mask(cta_layout_vmnk, coord_vmnk, mcast_mode=2)
        b_mask = cpasync.create_tma_multicast_mask(cta_layout_vmnk, coord_vmnk, mcast_mode=1)

        pipeline_init_wait(cluster_shape_mn=cta_layout_vmnk)
        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_launch_dependents()

        if warp_idx == self.tma_warp:
            if cute.arch.lane_idx() == 0:
                self._ev(0)
            tAgA_t = tAgA[(None, pair, None, l_idx)]
            tBgB_t = tBgB[(None, 0, None, l_idx)]
            # The weights do not depend on the previous kernel: the first ``stages`` weight tiles are in flight
            # before the PDL wait; their activation halves follow it into the same stages.
            st = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, self.stages)
            for i in cutlass.range_constexpr(self.prewait):
                ab_pipe.producer_acquire(st)
                cute.copy(tma_atom_a, tAgA_t[(None, kt0 + i)], tAsA[(None, st.index)],
                          tma_bar_ptr=ab_pipe.producer_get_barrier(st), mcast_mask=a_mask)
                st.advance()
            self._push("tma_pdlwait")
            if cutlass.const_expr(self.use_pdl and not self.late_wait):
                cute.arch.griddepcontrol_wait()
            self._pop()
            if flag_addr != 0:
                if cute.arch.lane_idx() == 0:
                    poll_flag(flag_addr, epoch_ptr)
                cute.arch.sync_warp()
            if cute.arch.lane_idx() == 0:
                self._ev(1)
            self._push("tma_loop")
            st_b = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, self.stages)
            for i in cutlass.range_constexpr(self.prewait):
                cute.copy(tma_atom_b, tBgB_t[(None, kt0 + i)], tBsB[(None, st_b.index)],
                          tma_bar_ptr=ab_pipe.producer_get_barrier(st_b), mcast_mask=b_mask)
                st_b.advance()
            for kt in cutlass.range(kt0 + self.prewait, kt1, unroll=1):
                ab_pipe.producer_acquire(st)
                bar = ab_pipe.producer_get_barrier(st)
                cute.copy(tma_atom_a, tAgA_t[(None, kt)], tAsA[(None, st.index)], tma_bar_ptr=bar,
                          mcast_mask=a_mask)
                cute.copy(tma_atom_b, tBgB_t[(None, kt)], tBsB[(None, st.index)], tma_bar_ptr=bar,
                          mcast_mask=b_mask)
                st.advance()
            self._pop()
            self._push("tma_tail")
            ab_pipe.producer_tail(st)
            self._pop()

        if warp_idx == self.mma_warp:
            tmem.wait_for_alloc()
            tmem_ptr = tmem.retrieve_ptr(self.acc_dtype)
            tCtAcc = cute.make_tensor(tmem_ptr, tCtAcc_fake.layout)[(None, None, None, 0)]
            if is_leader:
                self._push("mma_loop")
                acc_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, 1)
                acc_pipeline.producer_acquire(acc_state)
                tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
                for kt in cutlass.range(kt0, kt1, unroll=1):
                    handle = ab_consumer.wait_and_advance()
                    for kb in cutlass.range_constexpr(cute.size(tCrA, mode=[2])):
                        cute.gemm(tiled_mma, tCtAcc, tCrA[(None, None, kb, handle.index)],
                                  tCrB[(None, None, kb, handle.index)], tCtAcc)
                        tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                    handle.release()
                acc_pipeline.producer_commit(acc_state)
                self._pop()
                if cute.arch.lane_idx() == 0:
                    self._ev(2)

        if warp_idx < self.mma_warp:
            tmem.allocate(self.tmem_cols)
            tmem.wait_for_alloc()
            tmem_ptr = tmem.retrieve_ptr(self.acc_dtype)
            tCtAcc_base = cute.make_tensor(tmem_ptr, tCtAcc_fake.layout)
            c_pipeline = pipeline.PipelineTmaStore.create(
                num_stages=self.num_c_stage,
                producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 32 * len(self.epilogue_warp_id)),
            )
            if cutlass.const_expr(self.use_pdl and not self.late_wait):
                cute.arch.griddepcontrol_wait()
            acc_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 1)
            self._push("epi")
            if cutlass.const_expr(self.partials):
                self.epilogue(tidx, warp_idx, tma_atom_c, tCtAcc_base, sC, tCgC, epi_tile, (pair, 0, bidz),
                              acc_state, acc_pipeline, c_pipeline)
            else:
                self.epilogue(tidx, warp_idx, tma_atom_c, tCtAcc_base, sC, tCgC, epi_tile, (pair, 0, l_idx),
                              acc_state, acc_pipeline, c_pipeline)
            self._pop()
            self._push("epi_tail")
            c_pipeline.producer_tail()
            self._pop()
            if arr_counter != 0:
                # every TMA store of this CTA has completed (producer_tail): the last CTA of the grid signals
                if warp_idx == self.epilogue_warp_id[0]:
                    if cute.arch.lane_idx() == 0:
                        gemm_tail_signal(arr_counter, gdx * gdy * gdz, arr_flag_mc)
            if cutlass.const_expr(self.use_pdl and self.late_wait):
                cute.arch.griddepcontrol_wait()
            if tidx == 0:
                self._ev(3)
            tmem.relinquish_alloc_permit()
            tmem.free(tmem_ptr)

    @cute.jit
    def epilogue(self, epi_tidx, warp_idx, tma_atom_c, tCtAcc_base, sC, tCgC_base, epi_tile, tile_mnl,
                 acc_state, acc_pipeline, c_pipeline):
        """cutlass.utils.gemm.sm100.epilogue_tma_store for one tile, with SGLang's rounding: an FP8 output is
        rounded to BF16 first (the bmm writes BF16, the FP8 cast reads it)."""
        tCgC = transform_partitioned_tensor_layout(tCgC_base)
        tCtAcc = transform_partitioned_tensor_layout(tCtAcc_base)
        tiled_copy_t2r, tTR_tAcc_base, tTR_rAcc = epilogue_tmem_copy_and_partition(
            self, epi_tidx, tCtAcc, tCgC, epi_tile, True)
        tTR_rC = cute.make_rmem_tensor(tTR_rAcc.shape, self.c_dtype)
        tiled_copy_r2s, tRS_rC, tRS_sC = epilogue_smem_copy_and_partition(
            self, tiled_copy_t2r, tTR_rC, epi_tidx, sC)
        tCgC_epi = cute.flat_divide(tCgC, epi_tile)
        bSG_sC, bSG_gC_part = cpasync.tma_partition(
            tma_atom_c, 0, cute.make_layout(1), cute.group_modes(sC, 0, 2), cute.group_modes(tCgC_epi, 0, 2))
        sync_bar = pipeline.NamedBarrier(barrier_id=self.epilog_sync_bar_id,
                                         num_threads=32 * len(self.epilogue_warp_id))
        bSG_gC = bSG_gC_part[(None, None, None, *tile_mnl)]
        tTR_tAcc = tTR_tAcc_base[(None, None, None, None, None, acc_state.index)]
        self._push("epi_accwait")
        acc_pipeline.consumer_wait(acc_state)
        self._pop()
        tTR_tAcc = cute.group_modes(tTR_tAcc, 3, cute.rank(tTR_tAcc))
        bSG_gC = cute.group_modes(bSG_gC, 1, cute.rank(bSG_gC))
        subtile_cnt = cute.size(tTR_tAcc.shape, mode=[3])
        for subtile_idx in cutlass.range(subtile_cnt):
            cute.copy(tiled_copy_t2r, tTR_tAcc[(None, None, None, subtile_idx)], tTR_rAcc)
            acc_vec = tiled_copy_r2s.retile(tTR_rAcc).load()
            if cutlass.const_expr(self.c_dtype.width == 8):
                tRS_rC.store(acc_vec.to(cutlass.BFloat16).to(self.c_dtype))
            else:
                tRS_rC.store(acc_vec.to(self.c_dtype))
            c_buffer = subtile_idx % self.num_c_stage
            cute.copy(tiled_copy_r2s, tRS_rC, tRS_sC[(None, None, None, c_buffer)])
            cute.arch.fence_proxy("async.shared", space="cta")
            sync_bar.arrive_and_wait()
            if warp_idx == self.epilogue_warp_id[0]:
                cute.copy(tma_atom_c, bSG_sC[(None, c_buffer)], bSG_gC[(None, subtile_idx)])
                c_pipeline.producer_commit()
                c_pipeline.producer_acquire()
            sync_bar.arrive_and_wait()
        sync_bar.arrive_and_wait()
        with cute.arch.elect_one():
            acc_pipeline.consumer_release(acc_state)


class PersistentGemm(SkinnyGemm):
    """SkinnyGemm over many small tiles (the W_UK bmm: 96 heads x 2 m-pairs x 1 .. 2 n-tiles, K = 128): a fixed
    grid of CTA pairs loops over the tiles (tile ``t`` -> pair ``t % pairs``), the TMA warp running ahead across
    tile boundaries, the accumulator double-buffered in TMEM when two fit, and a dedicated epilogue staging
    buffer, so a tile's epilogue overlaps the next tile's loads and MMAs.  No split-K (grid z is the tile
    count instead); the C tile coordinate is (m-pair, n-tile, l)."""

    def __init__(self, n_tot: int, k_tiles: int, a_major_mn: bool = False, c_dtype=cutlass.BFloat16,
                 use_pdl: bool = True, iket: bool = False, max_pairs: int = 74, num_c_stage: int = 4, trace=(0, 0)):
        super().__init__(n_tot, a_major_mn=a_major_mn, c_dtype=c_dtype, reduce=False, use_pdl=use_pdl,
                         iket=iket, min_k_tiles=k_tiles, trace=trace)
        self.k_tiles = k_tiles
        self.max_pairs = max_pairs
        self.num_c_stage = num_c_stage
        c_bytes = num_c_stage * self.cta_m * 32 * (c_dtype.width // 8)
        stage_bytes = (self.cta_m + n_tot // 2) * self.k_blk * 2
        self.stages = max(2, min(8, (SMEM_LIMIT - 4096 - c_bytes) // stage_bytes))
        self.ab_bytes = self.stages * stage_bytes

    @cute.jit
    def __call__(self, mA: cute.Tensor, mB: cute.Tensor, mC: cute.Tensor, n_tiles: cutlass.Int32,
                 stream: cuda.CUstream):
        ab = cutlass.BFloat16
        tiled_mma = sm100_utils.make_trivial_tiled_mma(
            ab, self.a_major, OperandMajorMode.K, self.acc_dtype, tcgen05.CtaGroup.TWO,
            (2 * self.cta_m, self.n_blk))
        mma_tiler = (2 * self.cta_m, self.n_tot, self.k_blk)
        cluster_shape_mnk = (2, 1, 1)
        cta_layout_vmnk = cute.tiled_divide(cute.make_layout(cluster_shape_mnk), (tiled_mma.thr_id.shape,))
        a_smem_layout = sm100_utils.make_smem_layout_a(tiled_mma, mma_tiler, ab, self.stages)
        b_smem_layout = sm100_utils.make_smem_layout_b(tiled_mma, mma_tiler, ab, self.stages)
        a_op = sm100_utils.cluster_shape_to_tma_atom_A((2, 1), tiled_mma.thr_id)
        b_op = sm100_utils.cluster_shape_to_tma_atom_B((2, 1), tiled_mma.thr_id)
        a_one = cute.slice_(a_smem_layout, (None, None, None, 0))
        b_one = cute.slice_(b_smem_layout, (None, None, None, 0))
        tma_atom_a, tma_a = cute.nvgpu.make_tiled_tma_atom_A(
            a_op, mA, a_one, mma_tiler, tiled_mma, cta_layout_vmnk.shape)
        tma_atom_b, tma_b = cute.nvgpu.make_tiled_tma_atom_B(
            b_op, mB, b_one, mma_tiler, tiled_mma, cta_layout_vmnk.shape)
        tx_bytes = (cute.size_in_bytes(ab, a_one) + cute.size_in_bytes(ab, b_one)) * 2

        self.c_layout = utils.LayoutEnum.from_tensor(mC)
        epi_tile = sm100_utils.compute_epilogue_tile_shape(
            self.cta_tile_shape_mnk, True, self.c_layout, self.c_dtype)
        c_smem_layout = sm100_utils.make_smem_layout_epi(self.c_dtype, self.c_layout, epi_tile,
                                                         self.num_c_stage)
        tma_atom_c, tma_c = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileS2GOp(), mC, cute.select(c_smem_layout, mode=[0, 1]), epi_tile)

        m_pairs = (mA.shape[0] + 2 * self.cta_m - 1) // (2 * self.cta_m)
        acc_fake = tiled_mma.make_fragment_C(cute.append(tiled_mma.partition_shape_C(mma_tiler[:2]), 1))
        cols = utils.get_num_tmem_alloc_cols(acc_fake, arch="sm_100")
        self.acc_stages = 2 if 2 * cols <= 512 else 1
        self.tmem_cols = cols * self.acc_stages
        n_items = m_pairs * n_tiles * mA.shape[2]
        pairs = cutlass.min(n_items, self.max_pairs)

        @cute.struct
        class SharedStorage:
            ab_mbar: cute.struct.MemRange[cutlass.Int64, self.stages * 2]
            acc_mbar: cute.struct.MemRange[cutlass.Int64, self.acc_stages * 2]
            tmem_dealloc_mbar: cutlass.Int64
            tmem_holding_buf: cutlass.Int32

        self.pkernel(tiled_mma, tma_atom_a, tma_a, tma_atom_b, tma_b, tma_atom_c, tma_c,
                     a_smem_layout, b_smem_layout, c_smem_layout, epi_tile, cta_layout_vmnk, tx_bytes,
                     m_pairs, n_tiles, n_items, SharedStorage).launch(
            grid=(2 * pairs, 1, 1),
            block=(self.threads, 1, 1),
            cluster=cluster_shape_mnk,
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.kernel
    def pkernel(self, tiled_mma: cute.TiledMma, tma_atom_a: cute.CopyAtom, mA: cute.Tensor,
                tma_atom_b: cute.CopyAtom, mB: cute.Tensor, tma_atom_c: cute.CopyAtom, mC: cute.Tensor,
                a_smem_layout: cute.ComposedLayout, b_smem_layout: cute.ComposedLayout,
                c_smem_layout: cute.ComposedLayout, epi_tile: cute.Tile, cta_layout_vmnk: cute.Layout,
                tx_bytes: cutlass.Constexpr, m_pairs: cutlass.Int32, n_tiles: cutlass.Int32,
                n_items: cutlass.Int32, SharedStorage: cutlass.Constexpr):
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        gdx, _, _ = cute.arch.grid_dim()
        cta_rank = cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())
        coord_vmnk = cta_layout_vmnk.get_flat_coord(cta_rank)
        cta_v = bidx % 2
        is_leader = cta_v == 0
        pair0 = bidx // 2
        n_pairs = gdx // 2

        if warp_idx == self.tma_warp:
            cpasync.prefetch_descriptor(tma_atom_a)
            cpasync.prefetch_descriptor(tma_atom_b)
            cpasync.prefetch_descriptor(tma_atom_c)

        smem = utils.SmemAllocator()
        storage = smem.allocate(SharedStorage)
        sA = smem.allocate_tensor(element_type=cutlass.BFloat16, layout=a_smem_layout.outer,
                                  byte_alignment=1024, swizzle=a_smem_layout.inner)
        sB = smem.allocate_tensor(element_type=cutlass.BFloat16, layout=b_smem_layout.outer,
                                  byte_alignment=1024, swizzle=b_smem_layout.inner)
        sC = smem.allocate_tensor(element_type=self.c_dtype, layout=c_smem_layout.outer,
                                  byte_alignment=1024, swizzle=c_smem_layout.inner)

        ab_pipe = pipeline.PipelineTmaUmma.create(
            barrier_storage=storage.ab_mbar.data_ptr(),
            num_stages=self.stages,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1),
            tx_count=tx_bytes,
            cta_layout_vmnk=cta_layout_vmnk,
            defer_sync=True,
        )
        ab_producer, ab_consumer = ab_pipe.make_participants()
        acc_pipeline = pipeline.PipelineUmmaAsync.create(
            barrier_storage=storage.acc_mbar.data_ptr(),
            num_stages=self.acc_stages,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 2 * len(self.epilogue_warp_id)),
            cta_layout_vmnk=cta_layout_vmnk,
            defer_sync=True,
        )
        tmem_alloc_bar = pipeline.NamedBarrier(barrier_id=1, num_threads=32 * 5)
        tmem = utils.TmemAllocator(
            storage.tmem_holding_buf.ptr,
            barrier_for_retrieve=tmem_alloc_bar,
            allocator_warp_id=self.epilogue_warp_id[0],
            is_two_cta=True,
            two_cta_tmem_dealloc_mbar_ptr=storage.tmem_dealloc_mbar.ptr,
        )
        pipeline_init_arrive(cluster_shape_mn=cta_layout_vmnk, is_relaxed=True)

        mma_tiler = (2 * self.cta_m, self.n_tot, self.k_blk)
        gA = cute.local_tile(mA, cute.slice_(mma_tiler, (None, 0, None)), (None, None, None))
        gB = cute.local_tile(mB, cute.slice_(mma_tiler, (0, None, None)), (None, None, None))
        gC = cute.local_tile(mC, cute.slice_(mma_tiler, (None, None, 0)), (None, None, None))
        thr_mma = tiled_mma.get_slice(cta_v)
        tCgA = thr_mma.partition_A(gA)
        tCgB = thr_mma.partition_B(gB)
        tCgC = thr_mma.partition_C(gC)
        tAsA, tAgA = cpasync.tma_partition(
            tma_atom_a, coord_vmnk[2], cute.make_layout(cute.slice_(cta_layout_vmnk, (0, 0, None, 0)).shape),
            cute.group_modes(sA, 0, 3), cute.group_modes(tCgA, 0, 3))
        tBsB, tBgB = cpasync.tma_partition(
            tma_atom_b, coord_vmnk[1], cute.make_layout(cute.slice_(cta_layout_vmnk, (0, None, 0, 0)).shape),
            cute.group_modes(sB, 0, 3), cute.group_modes(tCgB, 0, 3))
        tCrA = tiled_mma.make_fragment_A(sA)
        tCrB = tiled_mma.make_fragment_B(sB)
        acc_shape = tiled_mma.partition_shape_C(mma_tiler[:2])
        tCtAcc_fake = tiled_mma.make_fragment_C(cute.append(acc_shape, self.acc_stages))
        a_mask = cpasync.create_tma_multicast_mask(cta_layout_vmnk, coord_vmnk, mcast_mode=2)
        b_mask = cpasync.create_tma_multicast_mask(cta_layout_vmnk, coord_vmnk, mcast_mode=1)

        pipeline_init_wait(cluster_shape_mn=cta_layout_vmnk)
        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_launch_dependents()

        per_l = m_pairs * n_tiles

        if warp_idx == self.tma_warp:
            if cute.arch.lane_idx() == 0:
                self._ev(0)
            # The first tile's weight k-tiles go out before the PDL wait (weights do not depend on it).
            l0 = pair0 // per_l
            mp0 = pair0 % m_pairs
            nt0 = (pair0 % per_l) // m_pairs
            st = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, self.stages)
            npre = min(self.stages, self.k_tiles)
            for i in cutlass.range_constexpr(npre):
                ab_pipe.producer_acquire(st)
                cute.copy(tma_atom_a, tAgA[(None, mp0, i, l0)], tAsA[(None, st.index)],
                          tma_bar_ptr=ab_pipe.producer_get_barrier(st), mcast_mask=a_mask)
                st.advance()
            if cutlass.const_expr(self.use_pdl):
                cute.arch.griddepcontrol_wait()
            if cute.arch.lane_idx() == 0:
                self._ev(1)
            st_b = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, self.stages)
            for i in cutlass.range_constexpr(npre):
                cute.copy(tma_atom_b, tBgB[(None, nt0, i, l0)], tBsB[(None, st_b.index)],
                          tma_bar_ptr=ab_pipe.producer_get_barrier(st_b), mcast_mask=b_mask)
                st_b.advance()
            for kt in cutlass.range(npre, self.k_tiles, unroll=1):
                ab_pipe.producer_acquire(st)
                bar = ab_pipe.producer_get_barrier(st)
                cute.copy(tma_atom_a, tAgA[(None, mp0, kt, l0)], tAsA[(None, st.index)], tma_bar_ptr=bar,
                          mcast_mask=a_mask)
                cute.copy(tma_atom_b, tBgB[(None, nt0, kt, l0)], tBsB[(None, st.index)], tma_bar_ptr=bar,
                          mcast_mask=b_mask)
                st.advance()
            item = pair0 + n_pairs
            while item < n_items:
                l = item // per_l
                mp = item % m_pairs
                nt = (item % per_l) // m_pairs
                for kt in cutlass.range(self.k_tiles, unroll=1):
                    ab_pipe.producer_acquire(st)
                    bar = ab_pipe.producer_get_barrier(st)
                    cute.copy(tma_atom_a, tAgA[(None, mp, kt, l)], tAsA[(None, st.index)], tma_bar_ptr=bar,
                              mcast_mask=a_mask)
                    cute.copy(tma_atom_b, tBgB[(None, nt, kt, l)], tBsB[(None, st.index)], tma_bar_ptr=bar,
                              mcast_mask=b_mask)
                    st.advance()
                item = item + n_pairs
            ab_pipe.producer_tail(st)

        if warp_idx == self.mma_warp:
            tmem.wait_for_alloc()
            tmem_ptr = tmem.retrieve_ptr(self.acc_dtype)
            tCtAcc_base = cute.make_tensor(tmem_ptr, tCtAcc_fake.layout)
            if is_leader:
                acc_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, self.acc_stages)
                item = pair0
                while item < n_items:
                    acc_pipeline.producer_acquire(acc_state)
                    tCtAcc = tCtAcc_base[(None, None, None, acc_state.index)]
                    tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
                    for kt in cutlass.range(self.k_tiles, unroll=1):
                        handle = ab_consumer.wait_and_advance()
                        for kb in cutlass.range_constexpr(cute.size(tCrA, mode=[2])):
                            cute.gemm(tiled_mma, tCtAcc, tCrA[(None, None, kb, handle.index)],
                                      tCrB[(None, None, kb, handle.index)], tCtAcc)
                            tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                        handle.release()
                    acc_pipeline.producer_commit(acc_state)
                    acc_state.advance()
                    item = item + n_pairs
                if cute.arch.lane_idx() == 0:
                    self._ev(2)
                acc_pipeline.producer_tail(acc_state)

        if warp_idx < self.mma_warp:
            tmem.allocate(self.tmem_cols)
            tmem.wait_for_alloc()
            tmem_ptr = tmem.retrieve_ptr(self.acc_dtype)
            tCtAcc_base = cute.make_tensor(tmem_ptr, tCtAcc_fake.layout)
            c_pipeline = pipeline.PipelineTmaStore.create(
                num_stages=self.num_c_stage,
                producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 32 * len(self.epilogue_warp_id)),
            )
            if cutlass.const_expr(self.use_pdl):
                cute.arch.griddepcontrol_wait()
            acc_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.acc_stages)
            item = pair0
            n_done = cutlass.Int32(0)
            while item < n_items:
                l = item // per_l
                mp = item % m_pairs
                nt = (item % per_l) // m_pairs
                self.epilogue_n(tidx, warp_idx, tma_atom_c, tCtAcc_base, sC, tCgC, epi_tile, (mp, nt, l),
                                acc_state, acc_pipeline, c_pipeline, n_done)
                acc_state.advance()
                n_done = n_done + 1
                item = item + n_pairs
            c_pipeline.producer_tail()
            if tidx == 0:
                self._ev(3)
            tmem.relinquish_alloc_permit()
            tmem.free(tmem_ptr)

    @cute.jit
    def epilogue_n(self, epi_tidx, warp_idx, tma_atom_c, tCtAcc_base, sC, tCgC_base, epi_tile, tile_mnl,
                   acc_state, acc_pipeline, c_pipeline, n_done):
        """``SkinnyGemm.epilogue`` for the ``n_done``-th tile of this CTA (the staging ring continues)."""
        tCgC = transform_partitioned_tensor_layout(tCgC_base)
        tCtAcc = transform_partitioned_tensor_layout(tCtAcc_base)
        tiled_copy_t2r, tTR_tAcc_base, tTR_rAcc = epilogue_tmem_copy_and_partition(
            self, epi_tidx, tCtAcc, tCgC, epi_tile, True)
        tTR_rC = cute.make_rmem_tensor(tTR_rAcc.shape, self.c_dtype)
        tiled_copy_r2s, tRS_rC, tRS_sC = epilogue_smem_copy_and_partition(
            self, tiled_copy_t2r, tTR_rC, epi_tidx, sC)
        tCgC_epi = cute.flat_divide(tCgC, epi_tile)
        bSG_sC, bSG_gC_part = cpasync.tma_partition(
            tma_atom_c, 0, cute.make_layout(1), cute.group_modes(sC, 0, 2), cute.group_modes(tCgC_epi, 0, 2))
        sync_bar = pipeline.NamedBarrier(barrier_id=self.epilog_sync_bar_id,
                                         num_threads=32 * len(self.epilogue_warp_id))
        bSG_gC = bSG_gC_part[(None, None, None, *tile_mnl)]
        tTR_tAcc = tTR_tAcc_base[(None, None, None, None, None, acc_state.index)]
        acc_pipeline.consumer_wait(acc_state)
        tTR_tAcc = cute.group_modes(tTR_tAcc, 3, cute.rank(tTR_tAcc))
        bSG_gC = cute.group_modes(bSG_gC, 1, cute.rank(bSG_gC))
        subtile_cnt = cute.size(tTR_tAcc.shape, mode=[3])
        for subtile_idx in cutlass.range(subtile_cnt):
            cute.copy(tiled_copy_t2r, tTR_tAcc[(None, None, None, subtile_idx)], tTR_rAcc)
            acc_vec = tiled_copy_r2s.retile(tTR_rAcc).load()
            if cutlass.const_expr(self.c_dtype.width == 8):
                tRS_rC.store(acc_vec.to(cutlass.BFloat16).to(self.c_dtype))
            else:
                tRS_rC.store(acc_vec.to(self.c_dtype))
            c_buffer = (n_done * subtile_cnt + subtile_idx) % self.num_c_stage
            cute.copy(tiled_copy_r2s, tRS_rC, tRS_sC[(None, None, None, c_buffer)])
            cute.arch.fence_proxy("async.shared", space="cta")
            sync_bar.arrive_and_wait()
            if warp_idx == self.epilogue_warp_id[0]:
                cute.copy(tma_atom_c, bSG_sC[(None, c_buffer)], bSG_gC[(None, subtile_idx)])
                c_pipeline.producer_commit()
                c_pipeline.producer_acquire()
            sync_bar.arrive_and_wait()
        # the accumulator is free once every subtile has been read out of TMEM
        with cute.arch.elect_one():
            acc_pipeline.consumer_release(acc_state)


class PGemm(SkinnyGemm):
    """Persistent split-K GEMM over (m-pair, n-tile, k-split, l) items, the general form of SkinnyGemm /
    PersistentGemm:

    - n-tiles of ``n_tile`` <= 256 activation rows (one MMA N atom each, so the CUTLASS epilogue applies for
      64- and 128-row CTAs alike);
    - pair p takes the contiguous item range [p * per, (p + 1) * per), items ordered n-tile fastest: a pair's
      consecutive items share their weight slice, which the second pass reads from L2;
    - ``split`` K slices per (m-pair, l); with ``reduce`` they go out through TMA reduce-add (the caller zeroes
      C), else C must hold one slice (split == 1);
    - the TMA warp runs ahead across items, the accumulator is double-buffered in TMEM when two fit, the
      epilogue staging ring is separate from the A / B stages, so an item's epilogue overlaps the next item."""

    def __init__(self, n_tile: int, cta_m: int = 128, a_major_mn: bool = False, c_dtype=cutlass.BFloat16,
                 reduce: bool = False, late_wait: bool = False, use_pdl: bool = True, iket: bool = False,
                 num_c_stage: int = 4, min_k_tiles: int = 1, trace=(0, 0), smem_limit: int = SMEM_LIMIT,
                 max_stages: int = 8):
        super().__init__(n_tile, a_major_mn=a_major_mn, c_dtype=c_dtype, reduce=reduce, use_pdl=use_pdl,
                         iket=iket, min_k_tiles=min_k_tiles, late_wait=late_wait, cta_m=cta_m, trace=trace)
        assert self.n_blocks == 1
        self.num_c_stage = num_c_stage
        c_bytes = num_c_stage * cta_m * 32 * (c_dtype.width // 8)
        stage_bytes = (cta_m + n_tile // 2) * self.k_blk * 2
        self.stages = max(2, min(max_stages, (min(smem_limit, SMEM_LIMIT) - 8192 - c_bytes) // stage_bytes))
        self.prewait = min(self.stages, min_k_tiles)
        self.ab_bytes = self.stages * stage_bytes
        self.mma_off = False

    @cute.jit
    def __call__(self, mA: cute.Tensor, mB: cute.Tensor, mC: cute.Tensor, n_tiles: cutlass.Int32,
                 split: cutlass.Int32, pairs: cutlass.Int32, per: cutlass.Int32, flag_addr: cutlass.Int64,
                 epoch_ptr: cutlass.Int64, arr_counter: cutlass.Int64, arr_flag_mc: cutlass.Int64,
                 stream: cuda.CUstream):
        ab = cutlass.BFloat16
        tiled_mma = sm100_utils.make_trivial_tiled_mma(
            ab, self.a_major, OperandMajorMode.K, self.acc_dtype, tcgen05.CtaGroup.TWO,
            (2 * self.cta_m, self.n_blk))
        mma_tiler = (2 * self.cta_m, self.n_tot, self.k_blk)
        cluster_shape_mnk = (2, 1, 1)
        cta_layout_vmnk = cute.tiled_divide(cute.make_layout(cluster_shape_mnk), (tiled_mma.thr_id.shape,))
        a_smem_layout = sm100_utils.make_smem_layout_a(tiled_mma, mma_tiler, ab, self.stages)
        b_smem_layout = sm100_utils.make_smem_layout_b(tiled_mma, mma_tiler, ab, self.stages)
        a_op = sm100_utils.cluster_shape_to_tma_atom_A((2, 1), tiled_mma.thr_id)
        b_op = sm100_utils.cluster_shape_to_tma_atom_B((2, 1), tiled_mma.thr_id)
        a_one = cute.slice_(a_smem_layout, (None, None, None, 0))
        b_one = cute.slice_(b_smem_layout, (None, None, None, 0))
        tma_atom_a, tma_a = cute.nvgpu.make_tiled_tma_atom_A(
            a_op, mA, a_one, mma_tiler, tiled_mma, cta_layout_vmnk.shape)
        tma_atom_b, tma_b = cute.nvgpu.make_tiled_tma_atom_B(
            b_op, mB, b_one, mma_tiler, tiled_mma, cta_layout_vmnk.shape)
        tx_bytes = (cute.size_in_bytes(ab, a_one) + cute.size_in_bytes(ab, b_one)) * 2

        self.c_layout = utils.LayoutEnum.from_tensor(mC)
        epi_tile = sm100_utils.compute_epilogue_tile_shape(
            self.cta_tile_shape_mnk, True, self.c_layout, self.c_dtype)
        c_smem_layout = sm100_utils.make_smem_layout_epi(self.c_dtype, self.c_layout, epi_tile,
                                                         self.num_c_stage)
        c_op = (cpasync.CopyReduceBulkTensorTileS2GOp(reduction_kind=cute.ReductionKind.ADD)
                if self.reduce else cpasync.CopyBulkTensorTileS2GOp())
        tma_atom_c, tma_c = cpasync.make_tiled_tma_atom(
            c_op, mC, cute.select(c_smem_layout, mode=[0, 1]), epi_tile)

        m_pairs = (mA.shape[0] + 2 * self.cta_m - 1) // (2 * self.cta_m)
        acc_fake = tiled_mma.make_fragment_C(cute.append(tiled_mma.partition_shape_C(mma_tiler[:2]), 1))
        cols = utils.get_num_tmem_alloc_cols(acc_fake, arch="sm_100")
        self.acc_stages = 2 if 2 * cols <= 512 else 1
        self.tmem_cols = cols * self.acc_stages
        n_items = m_pairs * n_tiles * split * mA.shape[2]

        @cute.struct
        class SharedStorage:
            ab_mbar: cute.struct.MemRange[cutlass.Int64, self.stages * 2]
            acc_mbar: cute.struct.MemRange[cutlass.Int64, self.acc_stages * 2]
            tmem_dealloc_mbar: cutlass.Int64
            tmem_holding_buf: cutlass.Int32

        self.gkernel(tiled_mma, tma_atom_a, tma_a, tma_atom_b, tma_b, tma_atom_c, tma_c,
                     a_smem_layout, b_smem_layout, c_smem_layout, epi_tile, cta_layout_vmnk, tx_bytes,
                     m_pairs, n_tiles, split, n_items, per, flag_addr, epoch_ptr, SharedStorage).launch(
            grid=(2 * pairs, 1, 1),
            block=(self.threads, 1, 1),
            cluster=cluster_shape_mnk,
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.jit
    def _decode(self, item, n_tiles, m_pairs, split, k_tiles):
        """item -> (m-pair, n-tile, l, k-tile begin, k-tile end); n-tile fastest, then m-pair, split, l."""
        nt = item % n_tiles
        r = item // n_tiles
        mp = r % m_pairs
        r = r // m_pairs
        sk = r % split
        l = r // split
        return mp, nt, l, sk * k_tiles // split, (sk + 1) * k_tiles // split

    @cute.kernel
    def gkernel(self, tiled_mma: cute.TiledMma, tma_atom_a: cute.CopyAtom, mA: cute.Tensor,
                tma_atom_b: cute.CopyAtom, mB: cute.Tensor, tma_atom_c: cute.CopyAtom, mC: cute.Tensor,
                a_smem_layout: cute.ComposedLayout, b_smem_layout: cute.ComposedLayout,
                c_smem_layout: cute.ComposedLayout, epi_tile: cute.Tile, cta_layout_vmnk: cute.Layout,
                tx_bytes: cutlass.Constexpr, m_pairs: cutlass.Int32, n_tiles: cutlass.Int32,
                split: cutlass.Int32, n_items: cutlass.Int32, per: cutlass.Int32, flag_addr: cutlass.Int64,
                epoch_ptr: cutlass.Int64, SharedStorage: cutlass.Constexpr):
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        cta_rank = cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())
        coord_vmnk = cta_layout_vmnk.get_flat_coord(cta_rank)
        cta_v = bidx % 2
        is_leader = cta_v == 0
        pair = bidx // 2
        it0 = pair * per
        it1 = cutlass.min(it0 + per, n_items)

        if warp_idx == self.tma_warp:
            cpasync.prefetch_descriptor(tma_atom_a)
            cpasync.prefetch_descriptor(tma_atom_b)
            cpasync.prefetch_descriptor(tma_atom_c)

        smem = utils.SmemAllocator()
        storage = smem.allocate(SharedStorage)
        sA = smem.allocate_tensor(element_type=cutlass.BFloat16, layout=a_smem_layout.outer,
                                  byte_alignment=1024, swizzle=a_smem_layout.inner)
        sB = smem.allocate_tensor(element_type=cutlass.BFloat16, layout=b_smem_layout.outer,
                                  byte_alignment=1024, swizzle=b_smem_layout.inner)
        sC = smem.allocate_tensor(element_type=self.c_dtype, layout=c_smem_layout.outer,
                                  byte_alignment=1024, swizzle=c_smem_layout.inner)

        ab_pipe = pipeline.PipelineTmaUmma.create(
            barrier_storage=storage.ab_mbar.data_ptr(),
            num_stages=self.stages,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1),
            tx_count=tx_bytes,
            cta_layout_vmnk=cta_layout_vmnk,
            defer_sync=True,
        )
        ab_producer, ab_consumer = ab_pipe.make_participants()
        acc_pipeline = pipeline.PipelineUmmaAsync.create(
            barrier_storage=storage.acc_mbar.data_ptr(),
            num_stages=self.acc_stages,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 2 * len(self.epilogue_warp_id)),
            cta_layout_vmnk=cta_layout_vmnk,
            defer_sync=True,
        )
        tmem_alloc_bar = pipeline.NamedBarrier(barrier_id=1, num_threads=32 * 5)
        tmem = utils.TmemAllocator(
            storage.tmem_holding_buf.ptr,
            barrier_for_retrieve=tmem_alloc_bar,
            allocator_warp_id=self.epilogue_warp_id[0],
            is_two_cta=True,
            two_cta_tmem_dealloc_mbar_ptr=storage.tmem_dealloc_mbar.ptr,
        )
        pipeline_init_arrive(cluster_shape_mn=cta_layout_vmnk, is_relaxed=True)

        mma_tiler = (2 * self.cta_m, self.n_tot, self.k_blk)
        gA = cute.local_tile(mA, cute.slice_(mma_tiler, (None, 0, None)), (None, None, None))
        gB = cute.local_tile(mB, cute.slice_(mma_tiler, (0, None, None)), (None, None, None))
        gC = cute.local_tile(mC, cute.slice_(mma_tiler, (None, None, 0)), (None, None, None))
        k_tiles = cute.size(gA, mode=[3])
        thr_mma = tiled_mma.get_slice(cta_v)
        tCgA = thr_mma.partition_A(gA)
        tCgB = thr_mma.partition_B(gB)
        tCgC = thr_mma.partition_C(gC)
        tAsA, tAgA = cpasync.tma_partition(
            tma_atom_a, coord_vmnk[2], cute.make_layout(cute.slice_(cta_layout_vmnk, (0, 0, None, 0)).shape),
            cute.group_modes(sA, 0, 3), cute.group_modes(tCgA, 0, 3))
        tBsB, tBgB = cpasync.tma_partition(
            tma_atom_b, coord_vmnk[1], cute.make_layout(cute.slice_(cta_layout_vmnk, (0, None, 0, 0)).shape),
            cute.group_modes(sB, 0, 3), cute.group_modes(tCgB, 0, 3))
        tCrA = tiled_mma.make_fragment_A(sA)
        tCrB = tiled_mma.make_fragment_B(sB)
        acc_shape = tiled_mma.partition_shape_C(mma_tiler[:2])
        tCtAcc_fake = tiled_mma.make_fragment_C(cute.append(acc_shape, self.acc_stages))
        a_mask = cpasync.create_tma_multicast_mask(cta_layout_vmnk, coord_vmnk, mcast_mode=2)
        b_mask = cpasync.create_tma_multicast_mask(cta_layout_vmnk, coord_vmnk, mcast_mode=1)

        pipeline_init_wait(cluster_shape_mn=cta_layout_vmnk)
        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_launch_dependents()

        if warp_idx == self.tma_warp:
            if cute.arch.lane_idx() == 0:
                self._ev(0)
            st = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, self.stages)
            # the first item's leading weight tiles go out before the PDL wait (weights do not depend on it)
            mp0, nt0, l0, kb0, ke0 = self._decode(it0, n_tiles, m_pairs, split, k_tiles)
            if it0 < it1:
                for i in cutlass.range_constexpr(self.prewait):
                    ab_pipe.producer_acquire(st)
                    cute.copy(tma_atom_a, tAgA[(None, mp0, kb0 + i, l0)], tAsA[(None, st.index)],
                              tma_bar_ptr=ab_pipe.producer_get_barrier(st), mcast_mask=a_mask)
                    st.advance()
            if cutlass.const_expr(self.use_pdl and not self.late_wait):
                cute.arch.griddepcontrol_wait()
            if flag_addr != 0:
                if cute.arch.lane_idx() == 0:
                    poll_flag(flag_addr, epoch_ptr)
                cute.arch.sync_warp()
            if cute.arch.lane_idx() == 0:
                self._ev(1)
            if it0 < it1:
                st_b = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, self.stages)
                for i in cutlass.range_constexpr(self.prewait):
                    cute.copy(tma_atom_b, tBgB[(None, nt0, kb0 + i, l0)], tBsB[(None, st_b.index)],
                              tma_bar_ptr=ab_pipe.producer_get_barrier(st_b), mcast_mask=b_mask)
                    st_b.advance()
                for kt in cutlass.range(kb0 + self.prewait, ke0, unroll=1):
                    ab_pipe.producer_acquire(st)
                    bar = ab_pipe.producer_get_barrier(st)
                    cute.copy(tma_atom_a, tAgA[(None, mp0, kt, l0)], tAsA[(None, st.index)], tma_bar_ptr=bar,
                              mcast_mask=a_mask)
                    cute.copy(tma_atom_b, tBgB[(None, nt0, kt, l0)], tBsB[(None, st.index)], tma_bar_ptr=bar,
                              mcast_mask=b_mask)
                    st.advance()
            item = it0 + 1
            while item < it1:
                mp, nt, l, kb, ke = self._decode(item, n_tiles, m_pairs, split, k_tiles)
                for kt in cutlass.range(kb, ke, unroll=1):
                    ab_pipe.producer_acquire(st)
                    bar = ab_pipe.producer_get_barrier(st)
                    cute.copy(tma_atom_a, tAgA[(None, mp, kt, l)], tAsA[(None, st.index)], tma_bar_ptr=bar,
                              mcast_mask=a_mask)
                    cute.copy(tma_atom_b, tBgB[(None, nt, kt, l)], tBsB[(None, st.index)], tma_bar_ptr=bar,
                              mcast_mask=b_mask)
                    st.advance()
                item = item + 1
            ab_pipe.producer_tail(st)

        if warp_idx == self.mma_warp:
            tmem.wait_for_alloc()
            tmem_ptr = tmem.retrieve_ptr(self.acc_dtype)
            tCtAcc_base = cute.make_tensor(tmem_ptr, tCtAcc_fake.layout)
            if is_leader:
                acc_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, self.acc_stages)
                item = it0
                while item < it1:
                    mp, nt, l, kb, ke = self._decode(item, n_tiles, m_pairs, split, k_tiles)
                    acc_pipeline.producer_acquire(acc_state)
                    tCtAcc = tCtAcc_base[(None, None, None, acc_state.index)]
                    tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
                    for kt in cutlass.range(kb, ke, unroll=1):
                        handle = ab_consumer.wait_and_advance()
                        if cutlass.const_expr(not self.mma_off):
                            for kblk in cutlass.range_constexpr(cute.size(tCrA, mode=[2])):
                                cute.gemm(tiled_mma, tCtAcc, tCrA[(None, None, kblk, handle.index)],
                                          tCrB[(None, None, kblk, handle.index)], tCtAcc)
                                tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                        handle.release()
                    acc_pipeline.producer_commit(acc_state)
                    acc_state.advance()
                    item = item + 1
                if cute.arch.lane_idx() == 0:
                    self._ev(2)
                acc_pipeline.producer_tail(acc_state)

        if warp_idx < self.mma_warp:
            tmem.allocate(self.tmem_cols)
            tmem.wait_for_alloc()
            tmem_ptr = tmem.retrieve_ptr(self.acc_dtype)
            tCtAcc_base = cute.make_tensor(tmem_ptr, tCtAcc_fake.layout)
            c_pipeline = pipeline.PipelineTmaStore.create(
                num_stages=self.num_c_stage,
                producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 32 * len(self.epilogue_warp_id)),
            )
            if cutlass.const_expr(self.use_pdl and not self.late_wait):
                cute.arch.griddepcontrol_wait()
            acc_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.acc_stages)
            item = it0
            n_done = cutlass.Int32(0)
            while item < it1:
                mp, nt, l, kb, ke = self._decode(item, n_tiles, m_pairs, split, k_tiles)
                self.epilogue_n(tidx, warp_idx, tma_atom_c, tCtAcc_base, sC, tCgC, epi_tile,
                                (mp, nt, 0 if self.reduce and mC.shape[2] == 1 else l),
                                acc_state, acc_pipeline, c_pipeline, n_done)
                acc_state.advance()
                n_done = n_done + 1
                item = item + 1
            c_pipeline.producer_tail()
            if cutlass.const_expr(self.use_pdl and self.late_wait):
                cute.arch.griddepcontrol_wait()
            if tidx == 0:
                self._ev(3)
            tmem.relinquish_alloc_permit()
            tmem.free(tmem_ptr)

    epilogue_n = PersistentGemm.epilogue_n
