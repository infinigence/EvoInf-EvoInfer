"""2-CTA tcgen05 (cta_group::2) BF16 GEMM for the weight-streaming projections (swap-AB).

    Y[m, l, n] = sum_k X[m, l, k] * W[l, n, k]          (FP32 accumulate in TMEM)

Grid (2 * pairs * csplit, ksplit / csplit, L), cluster (2 * csplit, 1, 1): block x = (pair * csplit + s) * 2 + v, so
cluster rank = 2 s + v and the stock 2-CTA pipelines' pair masks (computed from the cluster rank over the VMNK layout
((2), csplit, 1, 1), mcast_mode_mn (1, 0)) address the right pair. Epilogue modes (all stage the accumulator in the free operand ring
as [c][128 n] rows: thread t = TMEM lane t = weight row n0 + t, so a warp's stores of one column c are conflict-free):
  store  BF16 rows -> one cp.async.bulk shared -> global per activation row c (128 n x 2 B)
  red    (FP32 out, ksplit > 1 allowed, no cluster split): cp.reduce.async.bulk .add.f32 per row c into Y (zero at
         entry; its consumer re-zeroes it) -- fire and forget, any split order (last bits not deterministic)
  dsm    (ksplit > 1, BF16 out): the ksplit CTA pairs of a 256-row tile form one cluster; each stages its FP32
         partial, cluster barrier, CTA s sums rows c in [s N / ks, (s + 1) N / ks) of all ks partials over DSMEM in fixed
         split order (deterministic) and stores BF16; a second cluster barrier keeps the partials alive until read
  rope   (store mode, the kc GEMM): the epilogue warps also write Y[m, l, n_out + d] = rope(X[m, l, K + d], pos[m])
         (BF16) -- X's row continues past the contracted K with the head's rope part, Y's past n_out

Warps (192 threads): 0-3 epilogue (warp 0 allocates TMEM), 4 MMA, 5 TMA producer.
"""
from __future__ import annotations

import os

os.environ.setdefault('CUTE_DSL_ARCH', 'sm_103a')

import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
import cutlass.utils as utils
import cutlass.utils.blackwell_helpers as sm100_utils
from cutlass import BFloat16, Float32, Int32, Int64
from cutlass.cute.nvgpu import cpasync, tcgen05
from cutlass.cute.experimental import iket as _iket
from cutlass.pipeline import pipeline_init_arrive, pipeline_init_wait

IKET = False
SMEM_CAP = 232448
RING_CAP = SMEM_CAP              # the operand ring's budget (kernel.py may lower it: room for KVPrep CTAs)
BULK_S2G = "cp.async.bulk.global.shared::cta.bulk_group [{$r0}], [{$r1}], {$r2};"
BULK_RED = "cp.reduce.async.bulk.global.shared::cta.bulk_group.add.f32 [{$r0}], [{$r1}], {$r2};"
BULK_RED16 = "cp.reduce.async.bulk.global.shared::cta.bulk_group.add.noftz.bf16 [{$r0}], [{$r1}], {$r2};"
PACK_BF16X2 = "cvt.rn.bf16x2.f32 {$w0}, {$r1}, {$r0};"
LDS_V4 = "ld.shared.v4.f32 {{$w0}, {$w1}, {$w2}, {$w3}}, [{$r0}];"
LDS_V4_B32 = "ld.shared.v4.b32 {{$w0}, {$w1}, {$w2}, {$w3}}, [{$r0}];"
LDG_V4 = "ld.global.v4.f32 {{$w0}, {$w1}, {$w2}, {$w3}}, [{$r0}];"
# L2 policy for the weight stream: evict first (330 MB per call streams through a 126 MB L2 that should keep the
# activations, the attention's shadow rows and the pool rows the attention gathers)
POLICY_EVICT_FIRST = "createpolicy.fractional.L2::evict_first.b64 {$w0}, 1.0;"


class Gemm2:
    def __init__(self, n_out: int, K: int, cta_n: int, *, batch: int = 1, cta_k: int = 64, ksplit: int = 1,
                 x_row: int = None, x_batch: int = None, y_row: int = None, y_batch: int = None,
                 out_dtype=BFloat16, pdl: bool = True, stages: int = None, rope: bool = False, mt: int = 1,
                 lsum: bool = False, vec_store: bool = False, red16: bool = False, blocked: bool = False,
                 kt_stride: int = None, w_ld: int = None):
        assert K % cta_k == 0 and cta_n % 32 == 0 and 32 <= cta_n <= 256 and cta_k % 64 == 0
        self.n_out, self.K, self.batch, self.cta_n, self.cta_k = n_out, K, batch, cta_n, cta_k
        # mt: 256-row weight tiles per CTA pair, each its own TMEM accumulator, sharing every stage's activation tile
        assert mt in (1, 2) and mt * cta_n <= 512
        self.mt = mt
        self.pairs = (n_out + 256 * mt - 1) // (256 * mt)
        self.tiles = 2 * self.pairs                              # 128-row tiles (one per CTA)
        self.k_tiles = K // cta_k
        self.ksplit = ksplit
        assert 1 <= ksplit <= self.k_tiles
        self.out_dtype = out_dtype
        self.red = out_dtype is Float32
        # red16 (ksplit > 1, BF16 out, 2-CTA clusters): each split's BF16-rounded partial is added into Y by
        # cp.reduce.async.bulk .add.noftz.bf16 (Y zero at entry: the caller zeroes it off the critical path)
        self.red16 = red16
        assert not red16 or (ksplit > 1 and out_dtype is BFloat16 and not rope)
        # lsum (ksplit > 1, BF16 out, 2-CTA clusters): every split CTA writes its FP32 partial (bulk stores) to the
        # scratch [ksplit, rows, n_out] (passed as CS), bumps the tile's counter (passed as POS: Int64 [tiles], zero at
        # rest); the last arriver sums the partials in split order (its own from shared memory) and stores BF16
        self.lsum = lsum
        # blocked: W in tile-major blocks (block_weight: per (128-row tile, 64-K tile) 16 KB contiguous), each TMA box
        # one contiguous region (a sequential DRAM stream per CTA instead of 128 rows K apart)
        self.blocked = blocked
        self.n_pad = (n_out + 127) // 128 * 128                  # blocked: rows padded to whole 128-row tiles (zeros)
        # fixmem: kt_stride (blocked, batch 1) -- the 64-K blocks per 128-row tile in W's storage when W is a K slice of
        # a wider blocked weight (W's pointer at the slice's first block of tile 0): the o_proj K split reads its
        # columns in place, no copy. None: K / cta_k (W is the whole weight)
        self.kt_stride = kt_stride if kt_stride is not None else K // cta_k
        assert self.kt_stride >= K // cta_k and (kt_stride is None or (blocked and batch == 1))
        # fixmem: w_ld (row-major W, batch 1) -- W's row stride in elements when W is a K slice of a wider row-major
        # weight (W's pointer at the slice's first column): the native layout's o_proj K split. None: K
        self.w_ld = w_ld if w_ld is not None else K
        assert self.w_ld >= K and (w_ld is None or (not blocked and batch == 1))
        self.vec_store = vec_store and not self.red
        assert not lsum or (ksplit > 1 and not self.red and not rope)
        self.dsm = ksplit > 1 and not self.red and not lsum and not red16
        assert ksplit == 1 or self.red or lsum or ksplit <= 4
        assert mt == 1 or not self.dsm
        self.csplit = ksplit if self.dsm else 1                  # cluster y extent
        per = (128 * mt + cta_n // 2) * cta_k * 2
        kt_max = (self.k_tiles + ksplit - 1) // ksplit
        self.stages = stages or max(2, min(8, kt_max, (min(SMEM_CAP, RING_CAP) - 4096) // per))
        self.ring = self.stages * per
        stage_bytes = cta_n * 128 * (4 if (self.red or self.dsm or self.lsum) else 2)
        assert stage_bytes <= self.ring, ('epilogue staging must fit the operand ring', stage_bytes, self.ring)
        self.x_row = x_row if x_row is not None else batch * K
        self.x_batch = x_batch if x_batch is not None else K
        self.y_row = y_row if y_row is not None else batch * n_out
        self.y_batch = y_batch if y_batch is not None else n_out
        self.pdl = pdl
        self.rope = rope
        if rope:
            assert ksplit == 1 and not self.red
        self.tmem_cols = max(32, 1 << (mt * cta_n - 1).bit_length())
        self.epi_n = 16                                          # TMEM columns per epilogue load
        self.smem_bytes = self.ring + 2048

    # ------------------------------------------------------------------------------------------------ host side
    @cute.jit
    def __call__(self, W: cute.Tensor, X: cute.Tensor, Y: cute.Tensor, CS: cute.Tensor, POS: cute.Tensor,
                 rows: Int32, stream):
        L = self.batch
        if cutlass.const_expr(self.blocked):
            KT = self.K // self.cta_k
            TB = 128 * self.cta_k                                 # elements per block
            mA = cute.make_tensor(W.iterator, cute.make_layout(
                ((128, self.n_pad // 128), (self.cta_k, KT), L),
                stride=((self.cta_k, self.kt_stride * TB), (1, TB), self.n_pad * self.kt_stride * self.cta_k)))
        else:
            mA = cute.make_tensor(W.iterator, cute.make_layout((self.n_out, self.K, L),
                                                               stride=(self.w_ld, 1, self.n_out * self.w_ld)))
        mB = cute.make_tensor(X.iterator, cute.make_layout((rows, self.K, L), stride=(self.x_row, 1, self.x_batch)))
        op = tcgen05.MmaF16BF16Op(BFloat16, Float32, (256, self.cta_n, 16), tcgen05.CtaGroup.TWO,
                                  tcgen05.OperandSource.SMEM, tcgen05.OperandMajorMode.K, tcgen05.OperandMajorMode.K)
        tiled_mma = cute.make_tiled_mma(op)
        mma_tiler = (256, self.cta_n, self.cta_k)
        a_sl = sm100_utils.make_smem_layout_a(tiled_mma, mma_tiler, BFloat16, self.stages * self.mt)
        b_sl = sm100_utils.make_smem_layout_b(tiled_mma, mma_tiler, BFloat16, self.stages)
        cta_layout_vmnk = cute.tiled_divide(cute.make_layout((2 * self.csplit, 1, 1)), (tiled_mma.thr_id,))
        # the TMA atoms see a plain pair (no multicast: the splits of a cluster load different K ranges -- with the
        # whole cluster's shape the B atom splits its tile over the M mode for multicast, and with own-CTA masks the
        # full barrier never completes)
        pair_vmnk = cute.tiled_divide(cute.make_layout((2, 1, 1)), (tiled_mma.thr_id,))
        tma_op = cpasync.CopyBulkTensorTileG2SMulticastOp(tcgen05.CtaGroup.TWO)
        tma_a, tA = cute.nvgpu.make_tiled_tma_atom_A(tma_op, mA, cute.slice_(a_sl, (None, None, None, 0)), mma_tiler,
                                                     tiled_mma, pair_vmnk.shape)
        tma_b, tB = cute.nvgpu.make_tiled_tma_atom_B(tma_op, mB, cute.slice_(b_sl, (None, None, None, 0)), mma_tiler,
                                                     tiled_mma, pair_vmnk.shape)
        self.kernel(tiled_mma, tma_a, tA, tma_b, tB, X, Y, CS, POS, a_sl, b_sl, cta_layout_vmnk, rows).launch(
            grid=(self.tiles * self.csplit, self.ksplit // self.csplit, L), block=(192, 1, 1),
            cluster=(2 * self.csplit, 1, 1), smem=self.smem_bytes,
            stream=stream, use_pdl=self.pdl)

    # ---------------------------------------------------------------------------------------------- device side
    @cute.kernel
    def kernel(self, tiled_mma: cute.TiledMma, tma_a: cute.CopyAtom, mA: cute.Tensor, tma_b: cute.CopyAtom,
               mB: cute.Tensor, X: cute.Tensor, Y: cute.Tensor, CS: cute.Tensor, POS: cute.Tensor,
               a_sl: cute.ComposedLayout, b_sl: cute.ComposedLayout, cta_layout_vmnk: cute.Layout, nrows: Int32):
        STAGES = self.stages
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        tidx, _, _ = cute.arch.thread_idx()
        bidx, bidy, bidz = cute.arch.block_idx()
        v = bidx % Int32(2)
        rank = cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())
        cta_coord = cta_layout_vmnk.get_flat_coord(rank)
        pair = bidx // Int32(2 * self.csplit)
        split = (bidx // Int32(2)) % Int32(self.csplit) if cutlass.const_expr(self.csplit > 1) else bidy
        is_leader = v == Int32(0)
        mma_warp, tma_warp = 4, 5

        @cute.struct
        class Storage:
            ab_mbar: cute.struct.MemRange[cutlass.Int64, STAGES * 2]
            acc_mbar: cute.struct.MemRange[cutlass.Int64, 2]
            tmem_dealloc_mbar: cutlass.Int64
            tmem_holding: cutlass.Int32

        smem = cutlass.utils.SmemAllocator()
        storage = smem.allocate(Storage)
        sA = smem.allocate_tensor(element_type=BFloat16, layout=a_sl.outer, byte_alignment=1024, swizzle=a_sl.inner)
        sB = smem.allocate_tensor(element_type=BFloat16, layout=b_sl.outer, byte_alignment=1024, swizzle=b_sl.inner)
        if warp_idx == tma_warp:
            cpasync.prefetch_descriptor(tma_a)
            cpasync.prefetch_descriptor(tma_b)
        # each CTA loads its own data (no multicast across the splits): the N mode has extent 1 -> the own CTA bit
        mask_a = cpasync.create_tma_multicast_mask(cta_layout_vmnk, cta_coord, mcast_mode=2)
        mask_b = mask_a

        MT = self.mt
        mma_tiler = (256, self.cta_n, self.cta_k)
        gB = cute.local_tile(mB[None, None, bidz], mma_tiler, (pair, 0, None), proj=(None, 1, 1))  # (bN, bK, RestK)
        thr_mma = tiled_mma.get_slice(v)
        tCgAs = []
        for t in cutlass.range_constexpr(MT):                                                # (bM, bK, RestK) each
            tCgAs.append(thr_mma.partition_A(cute.local_tile(mA[None, None, bidz], mma_tiler,
                                                             (pair * Int32(MT) + Int32(t), 0, None), proj=(1, None, 1))))
        tCgB = thr_mma.partition_B(gB)
        tCrA = tiled_mma.make_fragment_A(sA)
        tCrB = tiled_mma.make_fragment_B(sB)
        acc_shape = tiled_mma.partition_shape_C(mma_tiler[:2])
        tCtAcc_fake = tiled_mma.make_fragment_C(acc_shape)

        tmem_alloc_barrier = pipeline.NamedBarrier(barrier_id=2, num_threads=32 * 5)
        tmem = utils.TmemAllocator(storage.tmem_holding.ptr, barrier_for_retrieve=tmem_alloc_barrier,
                                   allocator_warp_id=0, is_two_cta=True,
                                   two_cta_tmem_dealloc_mbar_ptr=storage.tmem_dealloc_mbar.ptr)
        tAsA = None
        tAgAs = []
        for t in cutlass.range_constexpr(MT):
            tAsA, tAgA_t = cpasync.tma_partition(tma_a, 0, cute.make_layout(1), cute.group_modes(sA, 0, 3),
                                                 cute.group_modes(tCgAs[t], 0, 3))
            tAgAs.append(tAgA_t)
        tBsB, tBgB = cpasync.tma_partition(tma_b, 0, cute.make_layout(1), cute.group_modes(sB, 0, 3),
                                           cute.group_modes(tCgB, 0, 3))
        tx = (cute.size_in_bytes(BFloat16, cute.select(a_sl, mode=[0, 1, 2])) * MT
              + cute.size_in_bytes(BFloat16, cute.select(b_sl, mode=[0, 1, 2]))) * 2
        ab_producer, ab_consumer = pipeline.PipelineTmaUmma.create(
            barrier_storage=storage.ab_mbar.data_ptr(), num_stages=STAGES,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, size=1),
            tx_count=tx, cta_layout_vmnk=cta_layout_vmnk, mcast_mode_mn=(1, 0), defer_sync=True).make_participants()
        acc_producer, acc_consumer = pipeline.PipelineUmmaAsync.create(
            barrier_storage=storage.acc_mbar.data_ptr(), num_stages=1,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, size=2 * 4),
            cta_layout_vmnk=cta_layout_vmnk, defer_sync=True).make_participants()
        pipeline_init_arrive(cluster_shape_mn=(2 * self.csplit, 1, 1), is_relaxed=True)
        pipeline_init_wait(cluster_shape_mn=(2 * self.csplit, 1, 1))

        kt0 = (split * Int32(self.k_tiles)) // Int32(self.ksplit)
        kt1 = ((split + 1) * Int32(self.k_tiles)) // Int32(self.ksplit)
        k_tiles = kt1 - kt0

        if warp_idx == tma_warp:
            wpol = cute.arch.inline_ptx(POLICY_EVICT_FIRST, write_only_types=[Int64])
            # the ring's first stages: weight tiles before the PDL wait (constants), activation halves after it; then
            # the steady state (both per stage). The full barrier's tx is armed once per stage (A + B bytes).
            npre = k_tiles if k_tiles < Int32(STAGES) else Int32(STAGES)
            if cutlass.const_expr(IKET):
                _iket.range_push("p_pre")
            for kt in cutlass.range(npre, unroll=1):
                h = ab_producer.acquire_and_advance()
                for t in cutlass.range_constexpr(MT):
                    cute.copy(tma_a, tAgAs[t][(None, kt0 + kt)], tAsA[(None, h.index * Int32(MT) + Int32(t))],
                              tma_bar_ptr=h.barrier, mcast_mask=mask_a, cache_policy=wpol)
            if cutlass.const_expr(IKET):
                _iket.range_pop()
                _iket.range_push("p_wait")
            if cutlass.const_expr(self.pdl):
                cute.arch.griddepcontrol_wait()
            if cutlass.const_expr(IKET):
                _iket.range_pop()
                _iket.range_push("p_main")
            for kt in cutlass.range(npre, unroll=1):              # stage kt's full barrier: ab_mbar[kt]
                cute.copy(tma_b, tBgB[(None, kt0 + kt)], tBsB[(None, kt)],
                          tma_bar_ptr=storage.ab_mbar.data_ptr() + kt, mcast_mask=mask_b)
            for kt in cutlass.range(npre, k_tiles, unroll=1):
                h = ab_producer.acquire_and_advance()
                for t in cutlass.range_constexpr(MT):
                    cute.copy(tma_a, tAgAs[t][(None, kt0 + kt)], tAsA[(None, h.index * Int32(MT) + Int32(t))],
                              tma_bar_ptr=h.barrier, mcast_mask=mask_a, cache_policy=wpol)
                cute.copy(tma_b, tBgB[(None, kt0 + kt)], tBsB[(None, h.index)], tma_bar_ptr=h.barrier,
                          mcast_mask=mask_b)
            if cutlass.const_expr(IKET):
                _iket.range_pop()
            if cutlass.const_expr(self.pdl):
                cute.arch.griddepcontrol_launch_dependents()
            ab_producer.tail()
        elif warp_idx == mma_warp:
            tmem.wait_for_alloc()
            tmem_ptr = tmem.retrieve_ptr(Float32)
            accs = []
            for t in cutlass.range_constexpr(MT):
                accs.append(cute.make_tensor(tmem_ptr + t * self.cta_n, tCtAcc_fake.layout))
            if is_leader:
                acc_empty = acc_producer.acquire_and_advance()
                tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
                for kt in cutlass.range(k_tiles, unroll=1):
                    h = ab_consumer.wait_and_advance()
                    for kb in cutlass.range_constexpr(cute.size(tCrA, mode=[2])):
                        for t in cutlass.range_constexpr(MT):
                            cute.gemm(tiled_mma, accs[t], tCrA[(None, None, kb, h.index * Int32(MT) + Int32(t))],
                                      tCrB[(None, None, kb, h.index)], accs[t])
                        tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                    h.release()
                acc_empty.commit()
        elif warp_idx < mma_warp:
            tmem.allocate(self.tmem_cols)
            tmem.wait_for_alloc()
            tmem_ptr = tmem.retrieve_ptr(Float32)
            tCtAcc = cute.make_tensor(tmem_ptr, tCtAcc_fake.layout)
            if cutlass.const_expr(self.rope):
                self.rope_job(X, Y, CS, POS, nrows, tidx, pair * Int32(2) + v, bidz)
            if cutlass.const_expr(IKET):
                _iket.range_push("e_wait")
            acc_consumer.wait_and_advance()
            if cutlass.const_expr(IKET):
                _iket.range_pop()
                _iket.range_push("e_store")
            for t in cutlass.range_constexpr(MT):
                if cutlass.const_expr(t > 0):
                    cute.arch.barrier(barrier_id=1, number_of_threads=128)   # the previous tile's staging was read
                self.epilogue(cute.make_tensor(tmem_ptr + t * self.cta_n, tCtAcc_fake.layout), sA.iterator.toint(), Y,
                              nrows, tidx, v, (pair * Int32(MT) + Int32(t)) * Int32(2) + v, bidz, split, CS, POS)
            if cutlass.const_expr(IKET):
                _iket.range_pop()
            tmem.relinquish_alloc_permit()
            tmem.free(tmem_ptr)
        if cutlass.const_expr(self.dsm):
            # every CTA of the cluster: its partial is staged (released) -> sum a share of the cluster's partials
            cute.arch.cluster_arrive()
            cute.arch.cluster_wait()
            self.dsm_reduce(sA.iterator.toint(), Y, nrows, tidx, v, pair, split, bidz)
            cute.arch.cluster_arrive()                         # every DSMEM read of the cluster is done
            cute.arch.cluster_wait()

    @cute.jit
    def epilogue(self, tCtAcc, stage, Y, nrows, tidx, v, tile, bidz, split, CS, POS):
        """TMEM lane t = weight row n0 + t: 16 activation rows c per load, staged as [c][128 n] in the operand ring
        (free: every MMA of the tile has completed), then per-row bulk stores / reductions (red / store); dsm stops
        after staging the FP32 partial."""
        EPI = self.epi_n
        n_sub = self.cta_n // EPI
        ld = cute.make_copy_atom(tcgen05.Ld32x32bOp(tcgen05.Repetition(EPI)), Float32)
        acc = tCtAcc[((None, None), 0, 0)]                       # (128, cta_n)
        acc_epi = cute.flat_divide(acc, (128, EPI))              # (128, EPI, 1, n_sub)
        tcopy = tcgen05.make_tmem_copy(ld, acc_epi[None, None, 0, 0])
        thr = tcopy.get_slice(tidx)
        rAcc = cute.make_fragment_like(thr.partition_D(cute.make_identity_tensor((128, EPI))), Float32)
        wide = self.red or self.dsm or self.lsum
        esz = 4 if wide else 2
        rowb = 128 * esz                                         # staged row bytes
        for j in cutlass.range_constexpr(n_sub):
            cute.copy(tcopy, thr.partition_S(acc_epi[None, None, 0, j]), rAcc)
            cute.arch.fence_view_async_tmem_load()
            for i in cutlass.range_constexpr(EPI):
                a = stage + Int32((j * EPI + i) * rowb) + tidx * Int32(esz)
                if cutlass.const_expr(wide):
                    cute.arch.inline_ptx("st.shared.f32 [{$r0}], {$r1};", read_only_args=[a, rAcc[i]])
                else:
                    hv = cute.arch.inline_ptx("cvt.rn.bf16.f32 {$w0}, {$r0};", write_only_types=[cutlass.Int16],
                                              read_only_args=[rAcc[i]])
                    cute.arch.inline_ptx("st.shared.b16 [{$r0}], {$r1};", read_only_args=[a, hv])
        if cutlass.const_expr(IKET):
            _iket.range_pop()
            _iket.range_push("e_bulk")
        if cutlass.const_expr(not self.dsm):
            cute.arch.fence_proxy("async.shared", space="cta")   # generic smem writes -> the bulk-copy proxy
            cute.arch.barrier(barrier_id=1, number_of_threads=128)
            n0 = tile * Int32(128)
            nv = Int32(self.n_out) - n0
            nv = nv if nv < Int32(128) else Int32(128)
            if cutlass.const_expr(self.lsum):
                self.lsum_tail(stage, Y, nrows, tidx, tile, n0, nv, split, CS, POS)
            elif nv > Int32(0):
                yb = Y.iterator.toint() + ((bidz * Int32(self.y_batch) + n0).to(Int64) * Int64(esz))
                if cutlass.const_expr(self.red or self.red16 or not self.vec_store):
                    for c in cutlass.range(tidx, nrows, 128, unroll=1):
                        ga = yb + c.to(Int64) * Int64(self.y_row * esz)
                        sa = stage + c * Int32(rowb)
                        if cutlass.const_expr(self.red):
                            cute.arch.inline_ptx(BULK_RED, read_only_args=[ga, sa, nv * Int32(4)])
                        elif cutlass.const_expr(self.red16):
                            cute.arch.inline_ptx(BULK_RED16, read_only_args=[ga, sa, nv * Int32(2)])
                        else:
                            cute.arch.inline_ptx(BULK_S2G, read_only_args=[ga, sa, nv * Int32(2)])
                    cute.arch.inline_ptx("cp.async.bulk.commit_group;")
                    cute.arch.inline_ptx("cp.async.bulk.wait_group.read 0;")
                else:
                    cpr = nv // Int32(8)                               # 16-byte chunks per row (16 for a full tile)
                    items = nrows * cpr
                    UF = 4
                    for f0 in cutlass.range(tidx, items, 128 * UF, unroll=1):
                        vals = []
                        for u in cutlass.range_constexpr(UF):
                            f = f0 + Int32(u * 128)
                            ok = f < items
                            fs = f if ok else Int32(0)
                            c = fs // cpr
                            ch = fs - c * cpr
                            w0, w1, w2, w3 = cute.arch.inline_ptx(LDS_V4_B32, write_only_types=[Int32] * 4,
                                                                  read_only_args=[stage + c * Int32(rowb) + ch * Int32(16)])
                            vals.append((ok, c, ch, w0, w1, w2, w3))
                        for u in cutlass.range_constexpr(UF):
                            ok, c, ch, w0, w1, w2, w3 = vals[u]
                            if ok:
                                ga = yb + c.to(Int64) * Int64(self.y_row * esz) + (ch * Int32(16)).to(Int64)
                                cute.arch.inline_ptx("st.global.v4.b32 [{$r0}], {{$r1}, {$r2}, {$r3}, {$r4}};",
                                                     read_only_args=[ga, w0, w1, w2, w3])

    @cute.jit
    def lsum_tail(self, stage, Y, nrows, tidx, tile, n0, nv, split, CS, POS):
        """lsum: write this split's FP32 partial (staged [c][128 n]) to scratch[split], wait for its completion, count
        the tile's arrivals (acq_rel); the last arriver sums the ksplit partials in split order (its own from shared
        memory) into BF16 Y and re-arms the counter. Thread item: (row c, 4 weight rows): 16-byte loads, 8-byte stores."""
        KS = self.ksplit
        rows_stride = Int64(self.n_out * 4)                       # scratch row bytes
        plane = nrows.to(Int64) * rows_stride                     # one split's partial
        sb = CS.iterator.toint() + n0.to(Int64) * Int64(4)
        if nv > Int32(0):
            for c in cutlass.range(tidx, nrows, 128, unroll=1):
                ga = sb + split.to(Int64) * plane + c.to(Int64) * rows_stride
                cute.arch.inline_ptx(BULK_S2G, read_only_args=[ga, stage + c * Int32(512), nv * Int32(4)])
            cute.arch.inline_ptx("cp.async.bulk.commit_group;")
            cute.arch.inline_ptx("cp.async.bulk.wait_group 0;")      # the partial's writes are complete
        cute.arch.inline_ptx("fence.proxy.async.global;")
        cute.arch.barrier(barrier_id=1, number_of_threads=128)
        flag_a = stage + Int32(self.ring - 16)                    # past every staged row (nrows x 512 <= ring - 16)
        if tidx == 0:
            cnt = POS.iterator + tile
            old = cute.arch.atomic_add(cnt, Int64(1), sem="acq_rel", scope="gpu")
            last = old == Int64(KS - 1)
            cute.arch.inline_ptx("st.shared.b32 [{$r0}], {$r1};", read_only_args=[
                flag_a, Int32(1) if last else Int32(0)])
            if last:
                cnt[0] = Int64(0)                                 # re-armed: zero at rest
        cute.arch.barrier(barrier_id=1, number_of_threads=128)
        fl = cute.arch.inline_ptx("ld.shared.b32 {$w0}, [{$r0}];", write_only_types=[Int32], read_only_args=[flag_a])
        if fl != Int32(0):
            cute.arch.inline_ptx("fence.acq_rel.gpu;")
            # items (row c, 4 weight rows q): UF per thread in flight (every load first, then the sums)
            UF = 8
            nq = (nv + Int32(3)) // Int32(4)
            items = nrows * nq
            for f0 in cutlass.range(tidx, items, 128 * UF, unroll=1):
                vals = []
                for u in cutlass.range_constexpr(UF):
                    f = f0 + Int32(u * 128)
                    ok = f < items
                    fs = f if ok else Int32(0)
                    c = fs // nq
                    q = fs - c * nq
                    per = []
                    for sp in cutlass.range_constexpr(KS):
                        ga = sb + Int64(sp) * plane + c.to(Int64) * rows_stride + (q * Int32(16)).to(Int64)
                        per.append(cute.arch.inline_ptx(LDG_V4, write_only_types=[Float32] * 4, read_only_args=[ga]))
                    vals.append((ok, c, q, per))
                for u in cutlass.range_constexpr(UF):
                    ok, c, q, per = vals[u]
                    if ok:
                        acc = [per[0][e] for e in range(4)]
                        for sp in cutlass.range_constexpr(1, KS):
                            for e in cutlass.range_constexpr(4):
                                acc[e] = acc[e] + per[sp][e]
                        w0 = cute.arch.inline_ptx(PACK_BF16X2, write_only_types=[Int32], read_only_args=[acc[0], acc[1]])
                        w1 = cute.arch.inline_ptx(PACK_BF16X2, write_only_types=[Int32], read_only_args=[acc[2], acc[3]])
                        ya = Y.iterator.toint() + ((c * Int32(self.y_row) + n0 + q * Int32(4)).to(Int64) * Int64(2))
                        cute.arch.inline_ptx("st.global.v2.b32 [{$r0}], {{$r1}, {$r2}};", read_only_args=[ya, w0, w1])

    @cute.jit
    def dsm_reduce(self, stage, Y, nrows, tidx, v, pair, split, bidz):
        """CTA (v, s) of the cluster sums activation rows c in [s N / ks, (s + 1) N / ks) of the tile's ks FP32
        partials (cluster ranks v + 2 s', fixed order s' = 0 .. ks - 1) over DSMEM -> BF16 stores. Thread item:
        (row c, 4 weight rows) -> one ld.shared::cluster.v4 per partial, an 8-byte store (consecutive threads:
        consecutive n -> coalesced)."""
        KS = self.ksplit
        tile = pair * Int32(2) + v
        n0 = tile * Int32(128)
        c0 = (split * nrows) // Int32(KS)
        c1 = ((split + 1) * nrows) // Int32(KS)
        items = (c1 - c0) * Int32(32)
        for f in cutlass.range(tidx, items, 192, unroll=1):
            c = c0 + f // Int32(32)
            q = f % Int32(32)
            a = stage + c * Int32(512) + q * Int32(16)
            acc = cute.make_rmem_tensor((4,), Float32)
            acc.fill(0.0)
            for s in cutlass.range_constexpr(KS):
                ra = cute.arch.inline_ptx("mapa.shared::cluster.u32 {$w0}, {$r0}, {$r1};", write_only_types=[Int32],
                                          read_only_args=[a, v + Int32(2 * s)])
                vv = cute.arch.inline_ptx("ld.shared::cluster.v4.f32 {{$w0}, {$w1}, {$w2}, {$w3}}, [{$r0}];",
                                          write_only_types=[Float32, Float32, Float32, Float32], read_only_args=[ra])
                for e in cutlass.range_constexpr(4):
                    acc[e] = acc[e] + vv[e]
            n = n0 + q * Int32(4)
            if n < Int32(self.n_out):
                w0 = cute.arch.inline_ptx(PACK_BF16X2, write_only_types=[Int32], read_only_args=[acc[0], acc[1]])
                w1 = cute.arch.inline_ptx(PACK_BF16X2, write_only_types=[Int32], read_only_args=[acc[2], acc[3]])
                ga = Y.iterator.toint() + ((bidz * Int32(self.y_batch) + c * Int32(self.y_row) + n).to(Int64)
                                           * Int64(2))
                cute.arch.inline_ptx("st.global.v2.b32 [{$r0}], {{$r1}, {$r2}};", read_only_args=[ga, w0, w1])

    @cute.jit
    def rope_job(self, X, Y, CS, POS, nrows, tidx, tile, bidz):
        """Y[m, l, n_out + 2j + {0, 1}] = bf16(rope(X[m, l, K + 2j + {0, 1}], pos[m])) (interleaved, non-NeoX; cos / sin
        = cs[pos * 64 + j], cs[pos * 64 + 32 + j]). Item (row m, quad u): pairs 4 u .. 4 u + 3 = 8 BF16 values (16-byte
        load / store), 4 cos + 4 sin (16-byte loads); the T tiles of a head share the 8 nrows items. Every load of a
        thread's items is issued before any is used (no dependent round trips); positions / cos / sin have no producer
        in this chain (graph inputs / constants) -> before the PDL wait, X after it."""
        T = self.tiles
        U = (256 * 8 + T * 128 - 1) // (T * 128)             # items per thread at the largest N (256 rows)
        items = nrows * Int32(8)
        oks, xas, yas, cvs, svs = [], [], [], [], []
        for u in cutlass.range_constexpr(U):
            f = tile * Int32(128) + tidx + Int32(u * T * 128)
            ok = f < items
            fs = f if ok else Int32(0)
            m = fs // Int32(8)
            q = fs - m * Int32(8)
            p = POS[m].to(Int32)
            cv = cute.make_rmem_tensor((4,), Float32)
            sv = cute.make_rmem_tensor((4,), Float32)
            cute.autovec_copy(cute.make_tensor((CS.iterator + (p * Int32(64) + q * Int32(4))).align(16),
                                               cute.make_layout((4,))), cv)
            cute.autovec_copy(cute.make_tensor((CS.iterator + (p * Int32(64) + Int32(32) + q * Int32(4))).align(16),
                                               cute.make_layout((4,))), sv)
            oks.append(ok)
            xas.append(m * Int32(self.x_row) + bidz * Int32(self.x_batch) + Int32(self.K) + q * Int32(8))
            yas.append(m * Int32(self.y_row) + bidz * Int32(self.y_batch) + Int32(self.n_out) + q * Int32(8))
            cvs.append(cv)
            svs.append(sv)
        cute.arch.griddepcontrol_wait()
        xvs = []
        for u in cutlass.range_constexpr(U):
            xv = cute.make_rmem_tensor((8,), BFloat16)
            cute.autovec_copy(cute.make_tensor((X.iterator + xas[u]).align(16), cute.make_layout((8,))), xv)
            xvs.append(xv)
        for u in cutlass.range_constexpr(U):
            if oks[u]:
                yv = cute.make_rmem_tensor((8,), BFloat16)
                for e in cutlass.range_constexpr(4):
                    x0 = xvs[u][2 * e].to(Float32)
                    x1 = xvs[u][2 * e + 1].to(Float32)
                    yv[2 * e] = (x0 * cvs[u][e] - x1 * svs[u][e]).to(BFloat16)
                    yv[2 * e + 1] = (x1 * cvs[u][e] + x0 * svs[u][e]).to(BFloat16)
                cute.autovec_copy(yv, cute.make_tensor((Y.iterator + yas[u]).align(16), cute.make_layout((8,))))


def block_weight(w, cta_k: int = 64):
    """[L, n_out, K] or [n_out, K] BF16 -> the blocked layout of Gemm2(blocked=True): [L, ceil(n_out / 128), K / cta_k,
    128, cta_k], rows past n_out zero (a permutation of the same values plus zero padding: lossless)."""
    import torch
    if w.dim() == 2:
        w = w.unsqueeze(0)
    L, R, K = w.shape
    Rp = (R + 127) // 128 * 128
    if Rp != R:
        w = torch.cat((w, torch.zeros(L, Rp - R, K, dtype=w.dtype, device=w.device)), 1)
    return w.reshape(L, Rp // 128, 128, K // cta_k, cta_k).permute(0, 1, 3, 2, 4).contiguous().view(-1)


def fake_flat(dtype, n=None, align=16):
    n = cute.sym_int() if n is None else n
    return cute.runtime.make_fake_compact_tensor(dtype, (n,), stride_order=(0,), assumed_align=align)


def compile_gemm2(g: Gemm2):
    """k(W, X, Y, CS, POS, rows): W the weights [L, n_out, K] BF16 flat (row-major, K contiguous); CS (FP32 cos / sin
    table) and POS (Int64 positions) read only by rope."""
    stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
    return cute.compile(g, fake_flat(BFloat16), fake_flat(BFloat16), fake_flat(g.out_dtype), fake_flat(Float32),
                        fake_flat(Int64, align=8), Int32(1), stream, options='--enable-tvm-ffi')
