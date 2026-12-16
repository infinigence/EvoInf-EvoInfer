"""Default-off wtma: one bulk TMA L2 prefetch per future weight tile.

Normal TMA/MMA arithmetic and synchronization are copied unchanged from
Bf16GemmU. Only idle warp 3 issues lookahead using a separate descriptor.
"""
import cutlass
import cutlass.cute as cute
from cutlass import BFloat16, Float32, Int32
from cutlass.cute.nvgpu import cpasync as _cp
from . import kernels as K
from .kernels import _utils, _sm100, _tc, _cx
from .kernels_splitk_cta import cta_arrive, cta_rearm


@cute.jit
def weight_prefetch_descriptor(mA: cute.Tensor, cta_m: cutlass.Constexpr, cta_k: cutlass.Constexpr):
    weights = cute.make_tensor(mA.iterator, cute.make_layout(
        (cute.size(mA, mode=[0]), cute.size(mA, mode=[1])),
        stride=(cute.size(mA, mode=[1]), 1)))
    layout = cute.make_layout((cta_m, cta_k), stride=(cta_k, 1))
    return _cp.make_tiled_tma_atom(_cp.CopyBulkTensorTileG2SOp(), weights, layout, (cta_m, cta_k))


class Bf16GemmUWTMA(K.Bf16GemmU):
    @cute.experimental.jit
    def __call__(self, Wp: cute.Tensor, Xp: cute.Tensor, Y: cute.Tensor, stream):
        L = self.batch
        mA = cute.make_tensor(Wp.iterator, cute.make_layout((self.n_out, self.K, L),
                                                            stride=(self.K, 1, self.n_out * self.K)))
        mB = cute.make_tensor(Xp.iterator, cute.make_layout((self.rows, self.K, L),
                                                            stride=(L * self.K, 1, self.K)))
        mC = cute.make_tensor(Y.iterator, cute.make_layout((self.n_out, self.rows, L),
                                                           stride=(1, L * self.n_out, self.n_out)))
        # mC doubles as the dummy scale / partials / semaphore operand — never dereferenced when
        # nscale / ksplit are off (the TGV kernel's dummy-bias trick).
        assert self.ksplit == 1, 'ksplit > 1 needs Bf16GemmUNKS (partials + semaphore call args)'
        pf_atom, pf_tensor = weight_prefetch_descriptor(mA, self.cta_m, self.cta_k)
        self.kernel(mA, mB, mC, mC, mC, mC, mC, mC, pf_atom, pf_tensor).launch(grid=(self.blocks, 1, L), block=(256, 1, 1),
                                                           smem=cute.Int64(_utils.get_smem_capacity_in_bytes('sm_100')),
                                                           stream=stream, use_pdl=K.PDL)

    @cute.experimental.kernel
    def kernel(self, mA: cute.Tensor, mB: cute.Tensor, mC: cute.Tensor, mS: cute.Tensor,
               mSw: cute.Tensor, mX: cute.Tensor, mP: cute.Tensor, mSem: cute.Tensor,
               pf_atom: cute.CopyAtom, pf_tensor: cute.Tensor):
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
        if cutlass.const_expr(self.rsm):
            sNorm = _cx.allocate(Float32, cute.AddressSpace.smem,
                                 cute.make_layout(self.cta_n), alignment=16)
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
        if warp_idx == 0:
            with cute.arch.elect_one():
                for i in range(STAGES):
                    cute.arch.mbarrier_init(bar_full + i, 2)     # own DMA_A + DMA_B
                for i in range(STAGES):
                    cute.arch.mbarrier_init(bar_empty + i, 129 if self.rsm else 1)  # MMA + rsm readers
                cute.arch.mbarrier_init(bar_mma_epi, 1)          # MMA tcgen05.commit
                cute.arch.mbarrier_init(bar_b_epi, 32)           # whole DMA_B warp (nscale ordering)
                if cutlass.const_expr(self.rfold or self.rsm):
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

        if warp_idx == 0:                                    # DMA_A: the weight strip; no PDL wait (weights resident)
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
        elif warp_idx == 1:                                  # DMA_B: the activation, behind the PDL wait
            if cutlass.const_expr(K.PDL):
                cute.arch.griddepcontrol_wait()
            if cutlass.const_expr(self.rfold):
                # rfold ordering: arrive EARLY (right after the PDL wait, not after the loop)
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
        elif warp_idx == 3:                                  # bulk immutable-weight lookahead
            # This descriptor is used only for L2 prefetch. The zero shared
            # pointer supplies a partition layout; no shared access is issued.
            # Original DMA_A/DMA_B loads and barrier accounting remain intact.
            pf_sl = cute.make_layout((self.cta_m, self.cta_k), stride=(self.cta_k, 1))
            pf_dummy = cute.make_tensor(
                cute.make_ptr(BFloat16, 0, cute.AddressSpace.smem, assumed_align=16), pf_sl)
            pf_g = cute.local_tile(pf_tensor, (self.cta_m, self.cta_k), (bidx, None))
            _, pf_tiles = _cp.tma_partition(
                pf_atom, 0, cute.make_layout(1),
                cute.group_modes(pf_dummy, 0, 2), cute.group_modes(pf_g, 0, 2))
            for kt in cutlass.range(STAGES, self.kt_loc, unroll=1):
                cute.prefetch(pf_atom, pf_tiles[None, kt0 + kt])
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
            if cutlass.const_expr(self.nscale):
                # S[m] broadcast over Gemm_M via stride (0, 1, 0) — the TGV bias mechanism with
                # a per-N (decode-row) value. The bar_b_epi wait orders this gmem read behind
                # DMA_B's PDL wait (producer grid complete); it still hides behind the MMA wait.
                # OOB rows load nothing (predicated on mS's true row count) and are never stored.
                tiled_g2r = cute.make_tiled_copy_D(
                    cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), mS.element_type), tc_copy)
                thr_g2r = tiled_g2r.get_slice(epi_tid)
                rS = _cx.allocate(mS.element_type, cute.AddressSpace.rmem, rl, alignment=32)
                if cutlass.const_expr(not self.rsm):
                    cute.arch.mbarrier_wait(bar_b_epi, 0)
                if cutlass.const_expr(self.rsm):
                    # DMA_B passed the incoming PDL wait before issuing these TMA
                    # loads. Each bar_full wait makes that stage visible to the
                    # epilog. Its 128 arrivals join MMA's commit before the ring
                    # can reuse this slot. No hidden global load or cross-CTA wait.
                    lane = cute.arch.lane_idx()
                    bn = cute.size(sB, mode=[0, 0])
                    bk = cute.size(sB, mode=[0, 1])
                    sums = cute.make_rmem_tensor((self.cta_n // 4,), Float32)
                    sums.fill(0.0)
                    phase = Int32(0)
                    for kt in cutlass.range(k_tiles, unroll=1):
                        st = kt % STAGES
                        cute.arch.mbarrier_wait(bar_full + st, phase)
                        for ri in cutlass.range_constexpr(self.cta_n // 4):
                            mi = warp_idx - 4 + ri * 4
                            for j in cutlass.range_constexpr(self.cta_k // 32):
                                kk = lane + j * 32
                                val = sB[((mi % bn, kk % bk), mi // bn, kk // bk, st)].to(Float32)
                                sums[ri] = sums[ri] + val * val
                        cute.arch.mbarrier_arrive(bar_empty + st)
                        if st == STAGES - 1:
                            phase = phase ^ 1
                    for ri in cutlass.range_constexpr(self.cta_n // 4):
                        sq = sums[ri]
                        for off in cutlass.range_constexpr(5):
                            sq = sq + cute.arch.shuffle_sync_bfly(sq, offset=1 << off,
                                                                  mask=-1, mask_and_clamp=31)
                        if lane == 0:
                            sNorm[warp_idx - 4 + ri * 4] = sq
                    cute.arch.mbarrier_arrive(bar_inv)
                    cute.arch.mbarrier_wait(bar_inv, 0)
                    sS = cute.make_tensor(sNorm.iterator,
                                          cute.make_layout((self.cta_m, self.cta_n), stride=(0, 1)))
                    _cx.partition_and_copy(thr_g2r, sS, rS)
                if cutlass.const_expr(self.rfold):
                    lane = cute.arch.lane_idx()
                    for mi in cutlass.range_constexpr(self.rows):
                        if warp_idx - 4 == mi % 4:
                            xrs = []
                            for j in cutlass.range_constexpr(self.K // 256):
                                xv = cute.make_rmem_tensor((8,), BFloat16)
                                cute.autovec_copy(
                                    cute.make_tensor(
                                        (mX.iterator + (mi * self.K + j * 256 + lane * 8)).align(16),
                                        cute.make_layout((8,))), xv)
                                xrs.append(xv)
                            sq = Float32(0.0)
                            for j in cutlass.range_constexpr(self.K // 256):
                                for c in cutlass.range_constexpr(8):
                                    v = xrs[j][c].to(Float32)
                                    sq = sq + v * v
                            for off in cutlass.range_constexpr(5):
                                sq = sq + cute.arch.shuffle_sync_bfly(sq, offset=1 << off,
                                                                      mask=-1, mask_and_clamp=31)
                            if lane == 0:
                                mSw[mi] = cute.math.rsqrt(
                                    sq / Float32(float(self.K)) + Float32(self.eps))
                    # release the S stores to the CTA (mbarrier arrive = .cta release; the
                    # rS copy's loads sit behind the acquire of the wait)
                    cute.arch.mbarrier_arrive(bar_inv)
                    cute.arch.mbarrier_wait(bar_inv, 0)
                if cutlass.const_expr(not self.rsm):
                    gS = cute.local_tile(mS, (self.cta_m, self.cta_n), (bidx, 0, bidz))
                    gS_epi = cute.flat_divide(gS, epi_tile)
                    _cx.partition_and_copy(thr_g2r, gS_epi[None, None, 0, 0], rS)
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


class Bf16GemmUNWTMA(K.Bf16GemmUN):
    @cute.experimental.jit
    def __call__(self, Wp: cute.Tensor, Xp: cute.Tensor, S: cute.Tensor, Y: cute.Tensor, stream):
        mA = cute.make_tensor(Wp.iterator, cute.make_layout((self.n_out, self.K, 1), stride=(self.K, 1, 0)))
        mB = cute.make_tensor(Xp.iterator, cute.make_layout((self.rows, self.K, 1),
                                                            stride=(self.b_stride, 1, 0)))
        mC = cute.make_tensor(Y.iterator, cute.make_layout((self.n_out, self.rows, 1),
                                                           stride=(1, self.n_out, 0)))
        mS = cute.make_tensor(S.iterator, cute.make_layout((self.n_out, self.rows, 1), stride=(0, 1, 0)))
        assert self.ksplit == 1, 'ksplit > 1 needs Bf16GemmUNKS (partials + semaphore call args)'
        # S and Xp ride through as the FLAT mSw / mX args (rfold's scalar store / loads —
        # separate memref roots from the broadcast mS and the TMA operand mB)
        pf_atom, pf_tensor = weight_prefetch_descriptor(mA, self.cta_m, self.cta_k)
        self.kernel(mA, mB, mC, mS, S, Xp, mC, mC, pf_atom, pf_tensor).launch(grid=(self.blocks, 1, 1), block=(256, 1, 1),
                                                          smem=cute.Int64(_utils.get_smem_capacity_in_bytes('sm_100')),
                                                          stream=stream, use_pdl=K.PDL)

    kernel = Bf16GemmUWTMA.kernel


class Bf16GemmUNKSWTMA(K.Bf16GemmUNKS):
    @cute.experimental.jit
    def __call__(self, Wp: cute.Tensor, Xp: cute.Tensor, S: cute.Tensor, Y: cute.Tensor,
                 part: cute.Tensor, sem: cute.Tensor, stream):
        assert self.ksplit > 1
        mA = cute.make_tensor(Wp.iterator, cute.make_layout((self.n_out, self.K, 1), stride=(self.K, 1, 0)))
        mB = cute.make_tensor(Xp.iterator, cute.make_layout((self.rows, self.K, 1),
                                                            stride=(self.b_stride, 1, 0)))
        mC = cute.make_tensor(Y.iterator, cute.make_layout((self.n_out, self.rows, 1),
                                                           stride=(1, self.n_out, 0)))
        mS = cute.make_tensor(S.iterator, cute.make_layout((self.n_out, self.rows, 1), stride=(0, 1, 0)))
        mP = cute.make_tensor(part.iterator,
                              cute.make_layout((self.cta_m, self.cta_n, self.ksplit * (2 if self.rsm else 1), self.blocks),
                                               stride=(1, self.cta_m, self.cta_m * self.cta_n,
                                                       self.ksplit * (2 if self.rsm else 1) * self.cta_m * self.cta_n)))
        pf_atom, pf_tensor = weight_prefetch_descriptor(mA, self.cta_m, self.cta_k)
        self.kernel(mA, mB, mC, mS, S, Xp, mP, sem, pf_atom, pf_tensor).launch(grid=(self.blocks, self.ksplit, 1), block=(256, 1, 1),
                                                           smem=cute.Int64(_utils.get_smem_capacity_in_bytes('sm_100')),
                                                           stream=stream, use_pdl=K.PDL)

    kernel = Bf16GemmUWTMA.kernel
