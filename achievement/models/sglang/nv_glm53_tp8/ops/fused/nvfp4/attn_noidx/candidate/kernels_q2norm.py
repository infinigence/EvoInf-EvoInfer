"""Default-off q2norm: shared-ring query norm and appended key/cache CTAs.

The GEMM mainloop is retained from Bf16GemmU at 5f8b841. Its epilogue
also reads each activation stage; 128 arrivals plus the MMA commit
protect that stage. No CTA waits for another CTA. The downstream kc
wait-then-trigger remains the publication fence for both cache consumers.
"""
import operator
import cutlass
import cutlass.cute as cute
from cutlass import BFloat16, Float8E4M3FN, Float32, Int32
from . import kernels as K
from .kernels import _utils, _sm100, _tc, _cx


class Q2Norm:
    def __init__(self, rows, cta_n, stages, eps):
        self.rows, self.cta_n, self.stages, self.eps = rows, cta_n, stages, eps

    @cute.jit
    def consume(self, warp: Int32, sB: cute.Tensor, full: cute.Pointer,
                empty: cute.Pointer, ready: cute.Pointer, parts: cute.Tensor,
                scales: cute.Tensor, invq: cute.Tensor, tile: Int32):
        # Four epilogue warps own disjoint rows. Each tile contains two
        # original 128-column warp groups, each lane four adjacent elements.
        # All 16 original partials are stored once, then reduced identically.
        lane = cute.arch.lane_idx()
        bn, bk = cute.size(sB, mode=[0, 0]), cute.size(sB, mode=[0, 1])
        phase = Int32(0)
        for kt in cutlass.range(8, unroll=1):
            st = kt % self.stages
            cute.arch.mbarrier_wait(full + st, phase)
            for ri in cutlass.range_constexpr(self.cta_n // 4):
                row = warp - 4 + ri * 4
                for half in cutlass.range_constexpr(2):
                    sq = Float32(0.0)
                    for c in cutlass.range_constexpr(4):
                        kk = half * 128 + lane * 4 + c
                        v = sB[((row % bn, kk % bk), row // bn, kk // bk, st)].to(Float32)
                        sq = sq + v * v
                    total = cute.arch.warp_reduction(sq, operator.add)
                    if lane == 0:
                        parts[row * 16 + kt * 2 + half] = total
            # Arrive only after every thread has finished its shared loads.
            cute.arch.mbarrier_arrive(empty + st)
            if st == self.stages - 1:
                phase = phase ^ 1
        # Each row is private to one warp. sync_warp orders lane-0 stores
        # before lanes 0..15 read those slots.
        cute.arch.sync_warp()
        for ri in cutlass.range_constexpr(self.cta_n // 4):
            row = warp - 4 + ri * 4
            part = Float32(0.0)
            if lane < 16:
                part = parts[row * 16 + lane]
            total = cute.arch.warp_reduction(part, operator.add)
            if lane == 0:
                scale = cute.math.rsqrt(total / Float32(2048.0) + Float32(self.eps))
                scales[row] = scale if row < self.rows else Float32(0.0)
                if tile == 0 and row < self.rows:
                    invq[row] = scale
        cute.arch.mbarrier_arrive(ready)
        cute.arch.mbarrier_wait(ready, 0)

    @cute.jit
    def key(self, row: Int32, tid: Int32, u: cute.Tensor, nw: cute.Tensor,
            cos_sin: cute.Tensor, pos: cute.Tensor, kv8: cute.Tensor, parts: cute.Tensor):
        lane, warp = tid % 32, tid // 32
        c0 = 2048 + tid * 4
        xv = cute.make_rmem_tensor((4,), BFloat16)
        cute.autovec_copy(cute.make_tensor((u.iterator + row * 2624 + c0).align(8),
                                          cute.make_layout(4)), xv)
        sq = Float32(0.0)
        for c in cutlass.range_constexpr(4):
            v = xv[c].to(Float32)
            sq = sq + v * v
        total = cute.arch.warp_reduction(sq, operator.add)
        if lane == 0:
            parts[warp] = total
        if tid >= 4 and tid < 16:
            parts[tid] = Float32(0.0)
        cute.arch.barrier(barrier_id=1, number_of_threads=128)
        part = Float32(0.0)
        if lane < 16:
            part = parts[lane]
        total = cute.arch.warp_reduction(part, operator.add)
        inv = cute.math.rsqrt(total / Float32(512.0) + Float32(self.eps))
        p = pos[row].to(Int32)
        nv = cute.make_rmem_tensor((4,), Float32)
        cute.autovec_copy(cute.make_tensor((nw.iterator + c0).align(16), cute.make_layout(4)), nv)
        for c in cutlass.range_constexpr(4):
            value = ((xv[c].to(Float32) * inv) * nv[c]).to(BFloat16).to(Float32)
            kv8[p * 576 + tid * 4 + c] = value.to(Float8E4M3FN)
        if tid < 64:
            i0 = row * 2624 + 2560 + tid
            x0, other = u[i0].to(Float32), u[i0 ^ 1].to(Float32)
            j = tid >> 1
            cosv, sinv = cos_sin[p * 64 + j], cos_sin[p * 64 + 32 + j]
            rot = (x0 * cosv - other * sinv) if (tid & 1) == 0 else (other * sinv + x0 * cosv)
            kv8[p * 576 + 512 + tid] = rot.to(Float8E4M3FN)


class Bf16GemmQ2Norm(K.Bf16GemmUN):
    def __init__(self, rows, n_out, kin, stages=10, cta_k=256, pc=-1, b_stride=2624, eps=1e-5):
        super().__init__(rows, n_out, kin, stages=stages, cta_k=cta_k, pc=pc,
                         b_stride=b_stride, eps=eps)
        assert rows in (6, 9) and n_out == kin == 2048 and cta_k == 256 and b_stride == 2624
        assert self.ksplit == 1 and not self.rsm and not self.rfold
        self.norm = Q2Norm(rows, self.cta_n, self.stages, eps)

    @cute.experimental.jit
    def __call__(self, Wp: cute.Tensor, Xp: cute.Tensor, S: cute.Tensor, Y: cute.Tensor,
                 nw: cute.Tensor, cos_sin: cute.Tensor, pos: cute.Tensor, kv8: cute.Tensor, stream):
        mA = cute.make_tensor(Wp.iterator, cute.make_layout((self.n_out, self.K, 1), stride=(self.K, 1, 0)))
        mB = cute.make_tensor(Xp.iterator, cute.make_layout((self.rows, self.K, 1), stride=(self.b_stride, 1, 0)))
        mC = cute.make_tensor(Y.iterator, cute.make_layout((self.n_out, self.rows, 1), stride=(1, self.n_out, 0)))
        mS = cute.make_tensor(S.iterator, cute.make_layout((self.n_out, self.rows, 1), stride=(0, 1, 0)))
        self.kernel(mA, mB, mC, mS, S, Xp, mC, mC, nw, cos_sin, pos, kv8).launch(
            grid=(self.blocks + self.rows, 1, 1), block=(256, 1, 1),
            smem=cute.Int64(_utils.get_smem_capacity_in_bytes('sm_100')), stream=stream, use_pdl=K.PDL)

    @cute.experimental.kernel
    def kernel(self, mA: cute.Tensor, mB: cute.Tensor, mC: cute.Tensor, mS: cute.Tensor,
               mSw: cute.Tensor, mX: cute.Tensor, mP: cute.Tensor, mSem: cute.Tensor,
               nw: cute.Tensor, cos_sin: cute.Tensor, pos: cute.Tensor, kv8: cute.Tensor):
        STAGES = self.stages
        acc_dtype = Float32
        ab_dtype = mA.element_type
        a_major = _utils.LayoutEnum.from_tensor(mA).mma_major_mode()
        b_major = _utils.LayoutEnum.from_tensor(mB).mma_major_mode()
        tiled_mma = _sm100.make_trivial_tiled_mma(
            ab_dtype, ab_dtype, a_major, b_major, acc_dtype, _tc.CtaGroup.ONE, (self.cta_m, self.cta_n))
        mma_k = cute.size(tiled_mma.shape_mnk, mode=[2])
        n_mma_k = self.cta_k // mma_k                        # straight-line tcgen05.mma per K tile
        mnk = (self.cta_m, self.cta_n, self.cta_k)

        a_sl = _sm100.make_smem_layout_a(tiled_mma, mnk, ab_dtype, STAGES)
        b_sl = _sm100.make_smem_layout_b(tiled_mma, mnk, ab_dtype, STAGES)
        sA = _cx.allocate(ab_dtype, cute.AddressSpace.smem, a_sl, alignment=1024)
        sB = _cx.allocate(ab_dtype, cute.AddressSpace.smem, b_sl, alignment=1024)
        sNorm = _cx.allocate(Float32, cute.AddressSpace.smem,
                             cute.make_layout(self.cta_n), alignment=16)
        sPart = _cx.allocate(Float32, cute.AddressSpace.smem,
                             cute.make_layout(self.cta_n * 16), alignment=16)
        if cutlass.const_expr(self.cta_combine):
            sVote = _cx.allocate(Int32, cute.AddressSpace.smem, cute.make_layout(1), alignment=4)
        acc_layout = _cx.make_tmem_layout_acc(tiled_mma, (self.cta_m, self.cta_n), acc_stage=1)

        bar_full = _cx.allocate(cutlass.Int64, cute.AddressSpace.smem, cute.make_layout(STAGES), alignment=8).iterator
        bar_empty = _cx.allocate(cutlass.Int64, cute.AddressSpace.smem, cute.make_layout(STAGES), alignment=8).iterator
        bar_mma_epi = _cx.allocate(cutlass.Int64, cute.AddressSpace.smem, cute.make_layout(1), alignment=8).iterator
        bar_b_epi = _cx.allocate(cutlass.Int64, cute.AddressSpace.smem, cute.make_layout(1), alignment=8).iterator
        bar_inv = _cx.allocate(cutlass.Int64, cute.AddressSpace.smem, cute.make_layout(1), alignment=8).iterator
        bar_tmem = _cx.allocate(cutlass.Int64, cute.AddressSpace.smem, cute.make_layout(1), alignment=8).iterator
        tmem_base = _cx.allocate(Int32, cute.AddressSpace.smem, cute.make_layout(1), alignment=4).iterator

        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        tidx, _, _ = cute.arch.thread_idx()
        bidx, bidy, bidz = cute.arch.block_idx()
        if bidx >= self.blocks:
            K.pdl_start()
            if tidx < 128:
                self.norm.key(bidx - self.blocks, tidx, mX, nw, cos_sin,
                              pos, kv8, sPart)
        else:
            if warp_idx == 0:
                with cute.arch.elect_one():
                    for i in range(STAGES):
                        cute.arch.mbarrier_init(bar_full + i, 2)     # own DMA_A + DMA_B
                    for i in range(STAGES):
                        cute.arch.mbarrier_init(bar_empty + i, 129)  # MMA + rsm readers
                    cute.arch.mbarrier_init(bar_mma_epi, 1)          # MMA tcgen05.commit
                    cute.arch.mbarrier_init(bar_b_epi, 32)           # whole DMA_B warp (nscale ordering)
                    if cutlass.const_expr(True):
                        cute.arch.mbarrier_init(bar_inv, 128)        # the 4 epilog warps (1/rms ready)
                    cute.arch.mbarrier_init(bar_tmem, 32 + 128)      # MMA warp + 4 epilog warps
            cute.arch.mbarrier_init_fence()
            cute.arch.barrier()

            a_map = _cx.get_cta_v_map_ab(mA, mnk, tiled_mma, 'A')
            b_map = _cx.get_cta_v_map_ab(mB, mnk, tiled_mma, 'B')
            gA = cute.local_tile(mA, (self.cta_m, self.cta_k), (bidx, None, bidz))
            gB = cute.local_tile(mB, (self.cta_n, self.cta_k), (0, None, bidz))
            gD = cute.local_tile(mC, (self.cta_m, self.cta_n), (bidx, 0, bidz))
            # ksplit: this CTA streams and accumulates ONLY its own K/ksplit tile range; the stage
            # ring, phase toggling and producer drain all run on the LOCAL tile count.
            k_tiles = cutlass.Int32(self.kt_loc)
            kt0 = bidy * k_tiles                                 # this split CTA's first global K tile

            if warp_idx == 0:                                    # DMA_A: the weight strip; no K.PDL wait (weights resident)
                phase = cutlass.Int32(1)
                for kt in cutlass.range(k_tiles, unroll=1):
                    st = kt % STAGES
                    cute.arch.mbarrier_wait(bar_empty + st, phase)
                    with cute.arch.elect_one():
                        cute.arch.mbarrier_arrive_and_expect_tx(
                            bar_full + st,
                            cute.size_in_bytes(sA.element_type, cute.slice_(sA.layout, (None, None, None, 0))))
                    _cx.tma_load(gA[None, None, kt0 + kt], sA[None, None, None, st], (bar_full + st).value,
                                 cta_v_map=a_map, tma_operation_type=_cx.OperationTypeEnum.SM90_TMA_LOAD,
                                 update_expect_tx=False)
                    if st == STAGES - 1:
                        phase = phase ^ 1
                    if cutlass.const_expr(K.PDL and self.pc >= 0):
                        if kt == self.pc:                        # early fire (TGV pdl_count): the next
                            cute.arch.griddepcontrol_launch_dependents()  # grid's pre-wait work overlaps
                if cutlass.const_expr(K.PDL):
                    cute.arch.griddepcontrol_launch_dependents()  # idempotent second fire (TGV does the same)
                for kt in cutlass.range(STAGES, unroll=1):       # producer tail: outlive MMA's last commit
                    st = (kt + k_tiles) % STAGES
                    cute.arch.mbarrier_wait(bar_empty + st, phase)
                    if st == STAGES - 1:
                        phase = phase ^ 1
            elif warp_idx == 1:                                  # DMA_B: the activation, behind the K.PDL wait
                if cutlass.const_expr(K.PDL):
                    cute.arch.griddepcontrol_wait()
                if cutlass.const_expr(self.rfold):
                    # rfold ordering: arrive EARLY (right after the K.PDL wait, not after the loop)
                    # so the epilog's own gmem reads of X — the per-row sumsq — sit behind the
                    # producer grid AND overlap the mainloop. The S write-then-read is
                    # CTA-internal (bar_inv), so no producer grid is involved for S.
                    cute.arch.mbarrier_arrive(bar_b_epi)
                phase = cutlass.Int32(1)
                for kt in cutlass.range(k_tiles, unroll=1):
                    st = kt % STAGES
                    cute.arch.mbarrier_wait(bar_empty + st, phase)
                    with cute.arch.elect_one():
                        cute.arch.mbarrier_arrive_and_expect_tx(
                            bar_full + st,
                            cute.size_in_bytes(sB.element_type, cute.slice_(sB.layout, (None, None, None, 0))))
                    _cx.tma_load(gB[None, None, kt0 + kt], sB[None, None, None, st], (bar_full + st).value,
                                 cta_v_map=b_map, tma_operation_type=_cx.OperationTypeEnum.SM90_TMA_LOAD,
                                 update_expect_tx=False)
                    if st == STAGES - 1:
                        phase = phase ^ 1
                if cutlass.const_expr(self.nscale and not self.rfold):
                    cute.arch.mbarrier_arrive(bar_b_epi)
                for kt in cutlass.range(STAGES, unroll=1):
                    st = (kt + k_tiles) % STAGES
                    cute.arch.mbarrier_wait(bar_empty + st, phase)
                    if st == STAGES - 1:
                        phase = phase ^ 1
            elif warp_idx == 2:                                  # MMA: owns TMEM, issues every tcgen05.mma
                cute.arch.alloc_tmem(256, tmem_base, is_two_cta=False)
                cute.arch.mbarrier_arrive(bar_tmem)              # phase 0: 32 of 160
                cute.arch.relinquish_tmem_alloc_permit(is_two_cta=False)
                tptr = cute.arch.retrieve_tmem_ptr(acc_dtype, 16, tmem_base)
                acc_view = cute.make_tensor(tptr, acc_layout)[None, None, None, 0]
                mma_atom = cute.make_mma_atom(tiled_mma.op)
                phase = cutlass.Int32(0)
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
                    with cute.arch.elect_one():                  # commit MUST be single-lane (TGV perf note)
                        _tc.commit(bar_empty + st, None, _tc.CtaGroup.ONE)
                    if st == STAGES - 1:
                        phase = phase ^ 1
                with cute.arch.elect_one():
                    _tc.commit(bar_mma_epi, None, _tc.CtaGroup.ONE)
                cute.arch.mbarrier_arrive(bar_tmem)              # phase 1: wait for epilog's tcgen05.ld, then free
                cute.arch.mbarrier_wait(bar_tmem, 1)
                cute.arch.dealloc_tmem(tptr, 256, is_two_cta=False)
            elif warp_idx >= 4:                                  # EPILOG: TMEM -> RMEM -> BF16 -> st.global
                epi_tid = tidx - 128
                cute.arch.mbarrier_arrive(bar_tmem)
                cute.arch.mbarrier_wait(bar_tmem, 0)             # tmem_base valid
                tptr = cute.arch.retrieve_tmem_ptr(acc_dtype, 16, tmem_base)
                acc_view = cute.make_tensor(tptr, acc_layout)[((None, None), 0, 0, 0)]
                epi_tile = (self.cta_m, self.cta_n)
                d_layout = _utils.LayoutEnum.from_tensor(mC)
                atom = _sm100.get_tmem_load_op((self.cta_m, self.cta_n, self.cta_k), d_layout, mC.element_type,
                                               acc_dtype, epi_tile, False)
                tc_copy = _tc.make_tmem_copy(atom, acc_view)
                gD_epi = cute.flat_divide(gD, epi_tile)
                rl = _cx.make_t2r_rmem_layout(tc_copy, gD_epi, epi_tid)
                rAcc = _cx.allocate(acc_dtype, cute.AddressSpace.rmem, rl, alignment=32)
                rD = _cx.allocate(mC.element_type, cute.AddressSpace.rmem, rl, alignment=32)
                thr = tc_copy.get_slice(epi_tid)
                tiled_g2r = cute.make_tiled_copy_D(
                    cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), Float32), tc_copy)
                thr_g2r = tiled_g2r.get_slice(epi_tid)
                rS = _cx.allocate(Float32, cute.AddressSpace.rmem, rl, alignment=32)
                self.norm.consume(warp_idx, sB, bar_full, bar_empty, bar_inv,
                                  sPart, sNorm, mSw, bidx)
                sS = cute.make_tensor(sNorm.iterator,
                                      cute.make_layout((self.cta_m, self.cta_n), stride=(0, 1)))
                _cx.partition_and_copy(thr_g2r, sS, rS)
                cute.arch.mbarrier_wait(bar_mma_epi, 0)          # accumulator ready
                _cx.partition_and_copy(thr, acc_view, rAcc)
                cute.arch.fence_view_async_tmem_load()
                cute.arch.mbarrier_arrive(bar_tmem)              # phase 1: MMA may dealloc
                if cutlass.const_expr(self.ksplit > 1):
                    tile_id = bidz * Int32(self.blocks) + bidx
                    gP = mP[None, None, None, tile_id]
                    tiled_p = cute.make_tiled_copy_D(
                        cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), Float32), tc_copy)
                    thr_p = tiled_p.get_slice(epi_tid)
                    rP = _cx.allocate(Float32, cute.AddressSpace.rmem, rl, alignment=32)
                    _cx.partition_and_copy(thr_p, rAcc, gP[None, None, bidy])
                    if cutlass.const_expr(self.rsm):
                        _cx.partition_and_copy(thr_p, rS, gP[None, None, self.ksplit + bidy])
                    if cutlass.const_expr(self.cta_combine):
                        old = cta_arrive(mSem, tile_id, epi_tid, sVote)
                    else:
                        old = cute.arch.atomic_add(mSem.iterator + (tile_id * 128 + epi_tid), Int32(1),
                                                   sem="acq_rel", scope="gpu")
                    if old == self.ksplit - 1:                   # this thread arrived last: combine
                        _cx.partition_and_copy(thr_p, gP[None, None, 0], rAcc)
                        for s in cutlass.range_constexpr(self.ksplit - 1):
                            _cx.partition_and_copy(thr_p, gP[None, None, s + 1], rP)
                            rAcc.store(rAcc.load() + rP.load())
                        if cutlass.const_expr(self.rsm):
                            _cx.partition_and_copy(thr_p, gP[None, None, self.ksplit], rS)
                            for s in cutlass.range_constexpr(self.ksplit - 1):
                                _cx.partition_and_copy(thr_p, gP[None, None, self.ksplit + s + 1], rP)
                                rS.store(rS.load() + rP.load())
                            for i in cutlass.range_constexpr(cute.size(rS)):
                                rS[i] = cute.math.rsqrt(rS[i] / Float32(float(self.K)) + Float32(self.eps))
                        if cutlass.const_expr(self.nscale):
                            rAcc.store(rAcc.load() * rS.load())
                        rD.store(rAcc.load().to(mC.element_type))
                        _cx.partition_and_copy(thr, rD, gD_epi[None, None, 0, 0])
                        if cutlass.const_expr(self.cta_combine):
                            cta_rearm(mSem, tile_id, epi_tid)
                        else:
                            mSem[tile_id * 128 + epi_tid] = Int32(0)  # next call / graph replay
                else:
                    if cutlass.const_expr(self.nscale):
                        rAcc.store(rAcc.load() * rS.load())
                    rD.store(rAcc.load().to(mC.element_type))
                    _cx.partition_and_copy(thr, rD, gD_epi[None, None, 0, 0])  # OOB rows auto-predicated on mC's shape

