"""The MMA is gemm2.Gemm2's vc configuration exactly (cta_group::2, M = 256 = the head's VDIM rows, 128 per CTA, N = 32
activation rows, 16 per CTA, eight K tiles of 64 in order), so o_in is bit-identical to AttnCombine + Gemm2:

    grid (2, 1, 64 heads) x 320, cluster (2, 1, 1); CTA v of head h:
    warp 9   TMA: the CTA's 128 W_vc rows, all 8 K tiles of 16 KB before the PDL wait (constants)
    0..7     the combine of the CTA's K half [256 v, 256 v + 256) for every row (AttnCombine: lane = split butterflies
             of the lse's, then each element's FMA chain in split order, bf16), every item's FP32 partial quads loaded
             from L2 into registers first (~32 x 16 B per thread at every width: rows x splits ~ 128); written as the
             B tiles of the row's owner CTA (rows 0..15: CTA 0, 16..31: CTA 1; rows >= M zero) -- shared::cluster
             stores across the pair, proxy fence, one release arrive per CTA on the leader's B barrier
    0..3     then the epilogue: TMEM -> BF16 rows -> GO of every rank (multimem.st, -0.0 sent as +0.0: the Lamport
             exchange OinBcast polls), as Gemm2(vec_store, mc)
    8        (leader) the MMAs once both B halves are written (acquire.cluster)
"""
from __future__ import annotations

import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
import cutlass.utils as utils
import cutlass.utils.blackwell_helpers as sm100_utils
from cutlass import BFloat16, Float32, Int32, Int64
from cutlass.cute.nvgpu import cpasync, tcgen05
from cutlass.pipeline import pipeline_init_arrive, pipeline_init_wait

from . import ptx
from .attn import PACK_BF16X2, sw128
from .attn_fm import ex2, fadd, fconst, ffma, fmax, fsub, lg2
from .gemm2 import LDS_V4_B32, POLICY_EVICT_FIRST, SMEM_CAP, _unzero2

HEADS, LAT, VDIM = 64, 512, 256
NCW = 8                               # combine warps (0 .. 7; 0 .. 3 also the epilogue)
MMA_WARP, TMA_WARP = NCW, NCW + 1
THREADS = 32 * (NCW + 2)
TR = 128                              # W_vc rows per CTA (the pair's MMA M = 256 = VDIM)
CTA_N = 32                            # activation rows of the MMA (M <= 32); 16 per CTA
CTA_K = 64
KT = LAT // CTA_K                     # 8 K tiles
KH = LAT // 2                         # the K half one CTA combines
A_STAGE = TR * CTA_K * 2              # 16 KB
B_TILE = (CTA_N // 2) * CTA_K * 2     # 2 KB: one K tile of the CTA's 16 activation rows
CHUNK = KH * 4                        # 1 KB: one (row, split) partial's K half (FP32)
Y_ROW = HEADS * VDIM                  # o_in / GO row (elements)

WAIT_CLUSTER = ("{ .reg .pred p; LAB_WAIT: mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [{$r0}], "
                "{$r1}, 1000000; @!p bra LAB_WAIT; }")
ARRIVE_CLUSTER = ("{ .reg .b32 ra; mapa.shared::cluster.u32 ra, {$r0}, {$r1}; "
                  "mbarrier.arrive.release.cluster.shared::cluster.b64 _, [ra]; }")
STS_V2_CLUSTER = ("{ .reg .b32 ra; mapa.shared::cluster.u32 ra, {$r0}, {$r1}; "
                  "st.shared::cluster.v2.b32 [ra], {{$r2}, {$r3}}; }")


class VcComb:
    def __init__(self, ns: int, rows: int, mc: bool = True):
        # ns: splits per row (FlashMLA's schedule, uniform per M); rows: the most rows the build serves (its staging
        # buffer: rows x ns chunks); the call's M <= rows is a runtime argument
        assert 1 <= ns <= 32 and 1 <= rows <= CTA_N
        self.ns, self.rows, self.mc = ns, rows, bool(mc)
        self.nchunk = rows * ns
        self.stages = KT                                         # every W_vc tile resident (no staging buffer)
        self.ipt = (rows + NCW * 32 // 64 - 1) // (NCW * 32 // 64)    # items per thread (row groups of 4)
        assert CTA_N * TR * 2 <= self.stages * A_STAGE           # the epilogue stages its BF16 rows in the A ring
        # the barriers / split weights (one 1024-byte-aligned block), the A ring, the B tiles: no more (successors'
        # early-launched CTAs may share the SM)
        self.smem_bytes = 1024 + 1024 * ((2 * KT * 8 + 64 + 4 * self.nchunk + 1023) // 1024) + KT * A_STAGE + KT * B_TILE
        assert self.smem_bytes <= SMEM_CAP

    @cute.jit
    def __call__(self, W: cute.Tensor, part: cute.Tensor, stats: cute.Tensor, Y: cute.Tensor, POS: cute.Tensor,
                 rows: Int32, stream):
        TB = TR * CTA_K
        mA = cute.make_tensor(W.iterator, cute.make_layout(((TR, VDIM // TR), (CTA_K, KT), HEADS),
                                                           stride=((CTA_K, KT * TB), (1, TB), VDIM * LAT)))
        op = tcgen05.MmaF16BF16Op(BFloat16, Float32, (2 * TR, CTA_N, 16), tcgen05.CtaGroup.TWO,
                                  tcgen05.OperandSource.SMEM, tcgen05.OperandMajorMode.K, tcgen05.OperandMajorMode.K)
        tiled_mma = cute.make_tiled_mma(op)
        mma_tiler = (2 * TR, CTA_N, CTA_K)
        a_sl = sm100_utils.make_smem_layout_a(tiled_mma, mma_tiler, BFloat16, self.stages)
        b_sl = sm100_utils.make_smem_layout_b(tiled_mma, mma_tiler, BFloat16, KT)
        vmnk = cute.tiled_divide(cute.make_layout((2, 1, 1)), (tiled_mma.thr_id,))
        tma_op = cpasync.CopyBulkTensorTileG2SMulticastOp(tcgen05.CtaGroup.TWO)
        tma_a, tA = cute.nvgpu.make_tiled_tma_atom_A(tma_op, mA, cute.slice_(a_sl, (None, None, None, 0)), mma_tiler,
                                                     tiled_mma, vmnk.shape)
        self.kernel(tiled_mma, tma_a, tA, part, stats, Y, POS, a_sl, b_sl, vmnk, rows).launch(
            grid=(2, 1, HEADS), block=(THREADS, 1, 1), cluster=(2, 1, 1), smem=self.smem_bytes, stream=stream,
            use_pdl=True)

    @cute.kernel
    def kernel(self, tiled_mma: cute.TiledMma, tma_a: cute.CopyAtom, mA: cute.Tensor, part: cute.Tensor,
               stats: cute.Tensor, Y: cute.Tensor, POS: cute.Tensor, a_sl: cute.ComposedLayout,
               b_sl: cute.ComposedLayout, vmnk: cute.Layout, nrows: Int32):
        STAGES = self.stages
        NS = self.ns
        NCH = self.nchunk
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        tidx, _, _ = cute.arch.thread_idx()
        lane = cute.arch.lane_idx()
        bidx, _, h = cute.arch.block_idx()
        v = bidx % Int32(2)
        rank = cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())
        cta_coord = vmnk.get_flat_coord(rank)
        is_leader = v == Int32(0)
        mma_warp, tma_warp = MMA_WARP, TMA_WARP

        @cute.struct
        class Storage:
            ab_mbar: cute.struct.MemRange[cutlass.Int64, STAGES * 2]
            acc_mbar: cute.struct.MemRange[cutlass.Int64, 2]
            tmem_dealloc_mbar: cutlass.Int64
            b_mbar: cutlass.Int64                        # (leader) both CTAs' B writes done: 2 arrivals
            tmem_holding: cutlass.Int32
            wtab: cute.struct.Align[cute.struct.MemRange[Float32, NCH], 16]

        smem = cutlass.utils.SmemAllocator()
        storage = smem.allocate(Storage)
        sA = smem.allocate_tensor(element_type=BFloat16, layout=a_sl.outer, byte_alignment=1024, swizzle=a_sl.inner)
        sB = smem.allocate_tensor(element_type=BFloat16, layout=b_sl.outer, byte_alignment=1024, swizzle=b_sl.inner)
        if warp_idx == tma_warp:
            cpasync.prefetch_descriptor(tma_a)
        mask_a = cpasync.create_tma_multicast_mask(vmnk, cta_coord, mcast_mode=2)
        mma_tiler = (2 * TR, CTA_N, CTA_K)
        thr_mma = tiled_mma.get_slice(v)
        tCgA = thr_mma.partition_A(cute.local_tile(mA[None, None, h], mma_tiler, (0, 0, None), proj=(1, None, 1)))
        tCrA = tiled_mma.make_fragment_A(sA)
        tCrB = tiled_mma.make_fragment_B(sB)
        acc_shape = tiled_mma.partition_shape_C(mma_tiler[:2])
        tCtAcc_fake = tiled_mma.make_fragment_C(acc_shape)
        tmem_alloc_barrier = pipeline.NamedBarrier(barrier_id=2, num_threads=32 * 5)
        tmem = utils.TmemAllocator(storage.tmem_holding.ptr, barrier_for_retrieve=tmem_alloc_barrier,
                                   allocator_warp_id=0, is_two_cta=True,
                                   two_cta_tmem_dealloc_mbar_ptr=storage.tmem_dealloc_mbar.ptr)
        tAsA, tAgA = cpasync.tma_partition(tma_a, 0, cute.make_layout(1), cute.group_modes(sA, 0, 3),
                                           cute.group_modes(tCgA, 0, 3))
        tx = cute.size_in_bytes(BFloat16, cute.select(a_sl, mode=[0, 1, 2])) * 2
        ab_producer, ab_consumer = pipeline.PipelineTmaUmma.create(
            barrier_storage=storage.ab_mbar.data_ptr(), num_stages=STAGES,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, size=1),
            tx_count=tx, cta_layout_vmnk=vmnk, mcast_mode_mn=(1, 0), defer_sync=True).make_participants()
        acc_producer, acc_consumer = pipeline.PipelineUmmaAsync.create(
            barrier_storage=storage.acc_mbar.data_ptr(), num_stages=1,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, size=2 * 4),
            cta_layout_vmnk=vmnk, defer_sync=True).make_participants()
        b_bar = storage.b_mbar.ptr.toint()
        if tidx == 0:
            ptx.mbar_init(b_bar, Int32(2))
        pipeline_init_arrive(cluster_shape_mn=(2, 1, 1), is_relaxed=True)
        pipeline_init_wait(cluster_shape_mn=(2, 1, 1))

        if warp_idx == tma_warp:
            wpol = cute.arch.inline_ptx(POLICY_EVICT_FIRST, write_only_types=[Int64])
            # the weight tiles that fit before the PDL wait (constants), the partials after it, then the rest
            for kt in cutlass.range_constexpr(STAGES):
                hb = ab_producer.acquire_and_advance()
                cute.copy(tma_a, tAgA[(None, Int32(kt))], tAsA[(None, hb.index)], tma_bar_ptr=hb.barrier,
                          mcast_mask=mask_a, cache_policy=wpol)
            cute.arch.griddepcontrol_wait()
            # the dependents (OinBcast, then the o TP GEMM) may launch now: they poll GO / wait for this grid
            cute.arch.griddepcontrol_launch_dependents()
            ab_producer.tail()
        elif warp_idx == mma_warp:
            tmem.wait_for_alloc()
            tmem_ptr = tmem.retrieve_ptr(Float32)
            acc = cute.make_tensor(tmem_ptr, tCtAcc_fake.layout)
            if is_leader:
                acc_empty = acc_producer.acquire_and_advance()
                # both CTAs' B halves written (their generic stores fenced to the async proxy before the release)
                cute.arch.inline_ptx(WAIT_CLUSTER, read_only_args=[b_bar, Int32(0)])
                cute.arch.fence_proxy("async.shared", space="cluster")
                cute.arch.inline_ptx("tcgen05.fence::after_thread_sync;")
                tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
                for kt in cutlass.range_constexpr(KT):
                    hb = ab_consumer.wait_and_advance()
                    for kb in cutlass.range_constexpr(cute.size(tCrA, mode=[2])):
                        cute.gemm(tiled_mma, acc, tCrA[(None, None, kb, hb.index)], tCrB[(None, None, kb, kt)], acc)
                        tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                    hb.release()
                acc_empty.commit()
        elif warp_idx < 4:
            # the combine, then the epilogue (TMEM lane quarters 0 .. 3)
            tmem.allocate(32)
            tmem.wait_for_alloc()
            tmem_ptr = tmem.retrieve_ptr(Float32)
            tCtAcc = cute.make_tensor(tmem_ptr, tCtAcc_fake.layout)
            cute.arch.griddepcontrol_wait()
            self.combine(stats, part, sB, nrows, tidx, lane, warp_idx, v, h, storage.wtab.data_ptr().toint())
            self.b_done(b_bar, tidx)
            acc_consumer.wait_and_advance()
            self.epilogue(tCtAcc, sA.iterator.toint(), Y, POS, nrows, tidx, v, h)
            tmem.relinquish_alloc_permit()
            tmem.free(tmem_ptr)
        elif warp_idx < mma_warp:
            # the combine only
            cute.arch.griddepcontrol_wait()
            self.combine(stats, part, sB, nrows, tidx, lane, warp_idx, v, h, storage.wtab.data_ptr().toint())
            self.b_done(b_bar, tidx)

    @cute.jit
    def b_done(self, b_bar, tidx):
        """Every B store of this CTA (both owners) issued: fenced to the async proxy, one release arrive on the
        leader's B barrier."""
        cute.arch.fence_proxy("async.shared", space="cluster")
        cute.arch.barrier(barrier_id=3, number_of_threads=32 * NCW)
        if tidx == 0:
            cute.arch.inline_ptx(ARRIVE_CLUSTER, read_only_args=[b_bar, Int32(0)])

    @cute.jit
    def combine(self, stats, part, sB, nrows, tidx, lane, warp_idx, v, h, wtab):
        """AttnCombine for this CTA's K half of every row: the split weights per row (warp w: rows w, w + 4, ..; lane =
        split), then items (row m, quad q of the half): thread t takes q = t % 64, rows t // 64 + 4 j -- every item's
        NS partial quads loaded first (L2), then the FMA chains in split order, bf16 -> B tile of the row's owner."""
        NS = self.ns
        ninf = fconst(float('-inf'))
        pinf = fconst(float('inf'))
        zero = fconst(0.0)
        # every row's lse loads first (one L2 round trip for the warp's rows, not one per row)
        lses = []
        RG = (self.rows + NCW - 1) // NCW
        for mm in cutlass.range_constexpr(RG):
            m = warp_idx + Int32(NCW * mm)
            lse = ninf
            if (m < nrows) & (lane < Int32(NS)):
                lse = stats[(m * Int32(NS) + lane) * Int32(HEADS) + h]
            lses.append(lse)
        for mm in cutlass.range_constexpr(RG):
            m = warp_idx + Int32(NCW * mm)
            if m < nrows:
                lse = lses[mm]
                mx = lse
                for d in cutlass.range_constexpr(5):
                    mx = fmax(mx, cute.arch.shuffle_sync_bfly(mx, offset=16 >> d))
                if mx == ninf:
                    mx = zero
                ssum = ex2(fsub(lse, mx))
                for d in cutlass.range_constexpr(5):
                    ssum = fadd(ssum, cute.arch.shuffle_sync_bfly(ssum, offset=16 >> d))
                glob = pinf
                if ssum != zero:
                    glob = fadd(lg2(ssum), mx)
                wl = ex2(fsub(lse, glob))
                if lane < Int32(NS):
                    ptx.sts_f32(wtab + (m * Int32(NS) + lane) * Int32(4), wl)
        # every item's partial quads in flight before the split weights are needed
        pbase = part.iterator.toint()
        q = tidx % Int32(64)
        RPI = NCW * 32 // 64                                               # rows per item round (4)
        loads = []
        for j in cutlass.range_constexpr(self.ipt):
            m = tidx // Int32(64) + Int32(RPI * j)
            mm_ = m if m < nrows else Int32(0)
            ds = []
            for s in cutlass.range_constexpr(NS):
                # part[((m NS + s) 64 + h) 512 + 256 v + 4 q ..] (AttnCombine's indexing)
                ds.append(cute.arch.inline_ptx(
                    "ld.global.v4.f32 {{$w0}, {$w1}, {$w2}, {$w3}}, [{$r0}];", write_only_types=[Float32] * 4,
                    read_only_args=[pbase + (((mm_ * Int32(NS) + Int32(s)) * Int32(HEADS) + h) * Int32(LAT)
                                             + v * Int32(KH) + q * Int32(4)).to(Int64) * Int64(4)]))
            loads.append(ds)
        cute.arch.barrier(barrier_id=3, number_of_threads=32 * NCW)       # wtab visible
        bbase = sB.iterator.toint()
        kk = v * Int32(KH) + q * Int32(4)                                  # the quad's first K element
        kt = kk // Int32(CTA_K)
        cb = (kk % Int32(CTA_K)) * Int32(2)                                # its byte in the 128-byte tile row
        for j in cutlass.range_constexpr(CTA_N // RPI):
            m = tidx // Int32(64) + Int32(RPI * j)
            w0 = Int32(0)
            w1 = Int32(0)
            if cutlass.const_expr(j < self.ipt):
                if m < nrows:
                    ds = loads[j]
                    a0 = zero
                    a1 = zero
                    a2 = zero
                    a3 = zero
                    for s in cutlass.range_constexpr(NS):
                        wv = ptx.lds_f32(wtab + (m * Int32(NS) + Int32(s)) * Int32(4))
                        a0 = ffma(wv, ds[s][0], a0)
                        a1 = ffma(wv, ds[s][1], a1)
                        a2 = ffma(wv, ds[s][2], a2)
                        a3 = ffma(wv, ds[s][3], a3)
                    w0 = cute.arch.inline_ptx(PACK_BF16X2, write_only_types=[Int32], read_only_args=[a0, a1])
                    w1 = cute.arch.inline_ptx(PACK_BF16X2, write_only_types=[Int32], read_only_args=[a2, a3])
            owner = m // Int32(16)
            r = m % Int32(16)
            addr = bbase + kt * Int32(B_TILE) + sw128(r * Int32(128) + cb)
            if owner == v:
                ptx.sts_v2(addr, w0, w1)
            else:
                cute.arch.inline_ptx(STS_V2_CLUSTER, read_only_args=[addr, owner, w0, w1])

    @cute.jit
    def epilogue(self, tCtAcc, stage, Y, POS, nrows, tidx, v, h):
        """Gemm2.epilogue (store mode, vec_store, mc): TMEM lane t = W_vc row 128 v + t, the BF16 accumulator staged as
        [c][128 n] rows in the (free) A ring, 16-byte row chunks to GO row rank M + c of every rank (multimem.st) --
        or to Y row c (mc = False: the probes)."""
        EPI = 16
        rowb = TR * 2
        ld = cute.make_copy_atom(tcgen05.Ld32x32bOp(tcgen05.Repetition(EPI)), Float32)
        acc = tCtAcc[((None, None), 0, 0)]                       # (128, CTA_N)
        acc_epi = cute.flat_divide(acc, (128, EPI))
        tcopy = tcgen05.make_tmem_copy(ld, acc_epi[None, None, 0, 0])
        thr = tcopy.get_slice(tidx)
        rAcc = cute.make_fragment_like(thr.partition_D(cute.make_identity_tensor((128, EPI))), Float32)
        for j in cutlass.range_constexpr(CTA_N // EPI):
            cute.copy(tcopy, thr.partition_S(acc_epi[None, None, 0, j]), rAcc)
            cute.arch.fence_view_async_tmem_load()
            for i in cutlass.range_constexpr(EPI):
                a = stage + Int32((j * EPI + i) * rowb) + tidx * Int32(2)
                hv = cute.arch.inline_ptx("cvt.rn.bf16.f32 {$w0}, {$r0};", write_only_types=[cutlass.Int16],
                                          read_only_args=[rAcc[i]])
                cute.arch.inline_ptx("st.shared.b16 [{$r0}], {$r1};", read_only_args=[a, hv])
        cute.arch.fence_proxy("async.shared", space="cta")
        cute.arch.barrier(barrier_id=1, number_of_threads=128)
        n0 = v * Int32(TR)
        yb = Y.iterator.toint() + ((h * Int32(VDIM) + n0).to(Int64) * Int64(2))
        if cutlass.const_expr(self.mc):
            yb = POS[0] + ((POS[1] * nrows.to(Int64) * Int64(Y_ROW) + (h * Int32(VDIM) + n0).to(Int64)) * Int64(2))
        cpr = Int32(TR // 8)                                     # 16-byte chunks per row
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
                    ga = yb + c.to(Int64) * Int64(Y_ROW * 2) + (ch * Int32(16)).to(Int64)
                    if cutlass.const_expr(self.mc):
                        cute.arch.inline_ptx("multimem.st.relaxed.sys.global.v4.f32 [{$r0}], {{$r1}, {$r2}, {$r3}, {$r4}};",
                                             read_only_args=[ga, _unzero2(w0), _unzero2(w1), _unzero2(w2), _unzero2(w3)])
                    else:
                        cute.arch.inline_ptx("st.global.v4.b32 [{$r0}], {{$r1}, {$r2}, {$r3}, {$r4}};",
                                             read_only_args=[ga, w0, w1, w2, w3])


def compile_vc_comb(vc: VcComb):
    """k(W_vc blocked, part FP32, stats FP32, Y BF16, POS Int64 [GO multicast VA, rank], rows)."""
    from .gemm2 import fake_flat
    stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
    return cute.compile(vc, fake_flat(BFloat16), fake_flat(Float32), fake_flat(Float32), fake_flat(BFloat16),
                        fake_flat(Int64, align=8), Int32(1), stream, options='--enable-tvm-ffi')
