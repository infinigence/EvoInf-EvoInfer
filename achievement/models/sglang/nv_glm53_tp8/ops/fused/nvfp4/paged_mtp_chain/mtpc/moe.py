"""The draft's BF16 MoE block for M <= 32 token rows (this rank's 256-wide slice of every expert's 2048
intermediate; 256 routed experts + the shared expert), CuTe-DSL, tcgen05.

  Route    one CTA: per token (a warp) sigmoid scores, bias-corrected top-8 of 256 with TRT-LLM's tie rule (larger
           value, then smaller id; mtp_chain/moe.route_cta), weights sig * 2.5 / sum(sig). The selected experts are
           compacted into slots 1..ns in ascending id (slot 0 is the shared expert): meta = [ns, elist[0..ns]],
           wtab[slot][token] = routing weight (0 = not routed). It also writes the shared expert's activation
           hcat[0][t] = bf16(silu(bf16 gate) * bf16 up) from the router|shared GEMM's FP32 output.
  MoeUp    one CTA per (routed slot, 64-row tile): the expert's 32 gate + 32 up rows (re-laid out in prepare) x all
           token rows (MMA N = NP), K = 6144, swap-AB tcgen05 (weights = A via TMA, tokens = B via TMA);
           epilogue: hcat[slot][t][32 j + r] = bf16(w[slot][t] * silu(g) * u) (0 for tokens not routed there).
  MoeDown  CTA (row tile of 128 outputs, k split): the K axis is the concatenation of the ns + 1 slots' 256 inputs
           (shared expert first), A = that expert's down rows (W2ext [257, 6144, 256]), B = hcat[slot] -- the sum
           over experts IS the k reduction; FP32 red.global.add into acc [M, 6144] (zero at rest: the final seam
           reads and re-zeroes it).
"""
from __future__ import annotations

import cutlass
import cutlass.cute as cute
import cutlass.utils as _utils
import cutlass.utils.blackwell_helpers as _sm100
from cutlass import BFloat16, Float32, Int32, Int64
from cutlass.cute import experimental as _cx
from cutlass.cute.nvgpu import tcgen05 as _tc

from . import ptx

H = 6144
E = 256
TOPK_E = 8
INTER = 256
LOG2E = 1.4426950408889634
SHARED_ID = 256              # W2ext / elist id of the shared expert (slot 0)
SMEM_CAP = 232448


@cute.jit
def sigmoid(x: Float32) -> Float32:
    return Float32(1.0) / (Float32(1.0) + ptx.ex2(-x * Float32(LOG2E)))


@cute.jit
def silu(x: Float32) -> Float32:
    return x / (Float32(1.0) + ptx.ex2(-x * Float32(LOG2E)))


class Route:
    """grid 1 x 1024 threads. rs: FP32 [M, 768] = router logits | shared gate | shared up (the det GEMM's output).
    meta Int32 [1 + 257], wtab FP32 [257, NP], hcat BF16 [257, NP, 256]."""

    def __init__(self, NP: int, scale: float):
        self.NP, self.scale = NP, scale

    @cute.jit
    def __call__(self, dummy: cute.Tensor, rs: Int64, bias: Int64, meta: Int64, wtab: Int64, hcat: Int64, M: Int32,
                 stream):
        self.kernel(rs, bias, meta, wtab, hcat, M).launch(grid=[1, 1, 1], block=[1024, 1, 1], stream=stream,
                                                          use_pdl=True)

    @cute.kernel
    def kernel(self, rs: Int64, bias: Int64, meta: Int64, wtab: Int64, hcat: Int64, M: Int32):
        NP = self.NP
        tidx, _, _ = cute.arch.thread_idx()
        lane = tidx % 32
        warp = tidx // 32
        smem = cutlass.utils.SmemAllocator()
        tsel = smem.allocate_array(Int32, 32 * TOPK_E, byte_alignment=16).toint()
        tw = smem.allocate_array(Float32, 32 * TOPK_E, byte_alignment=16).toint()
        mask = smem.allocate_array(Int32, 8, byte_alignment=16).toint()
        slot_of = smem.allocate_array(Int32, E, byte_alignment=16).toint()
        nss = smem.allocate_array(Int32, 4, byte_alignment=16).toint()
        bv = []
        for i in cutlass.range_constexpr(8):                        # constant: before the PDL wait
            bv.append(ptx.ld_f32_nc(bias + Int64(lane + 32 * i) * 4))
        if tidx < 8:
            ptx.sts_b32(mask + tidx * 4, Int32(0))
        cute.arch.griddepcontrol_wait()
        cute.arch.griddepcontrol_launch_dependents()
        cute.arch.barrier()
        if warp < M:
            sg = cute.make_rmem_tensor((8,), Float32)
            key = cute.make_rmem_tensor((8,), Int32)
            lv = []
            for i in cutlass.range_constexpr(8):
                lv.append(ptx.ld_f32_cg(rs + Int64(warp * 768 + lane + 32 * i) * 4))
            for i in cutlass.range_constexpr(8):
                sv = sigmoid(lv[i])
                sg[i] = sv
                b = (sv + bv[i]).bitcast(Int32)
                key[i] = b ^ (Int32(-1) if b < 0 else Int32(-2147483648))
            ssum = Float32(0.0)
            wk = Float32(0.0)
            ek = Int32(0)
            for k in cutlass.range_constexpr(TOPK_E):
                bk = key[0]
                bi = Int32(0)
                for i in cutlass.range_constexpr(1, 8):
                    if (key[i] ^ Int32(-2147483648)) > (bk ^ Int32(-2147483648)):
                        bk = key[i]
                        bi = Int32(i)
                be = lane + 32 * bi
                hi = cute.arch.inline_ptx("redux.sync.max.u32 {$w0}, {$r0}, -1;", write_only_types=[Int32],
                                          read_only_args=[bk])
                lo = Int32(65535) - be if bk == hi else Int32(0)
                lo = cute.arch.inline_ptx("redux.sync.max.u32 {$w0}, {$r0}, -1;", write_only_types=[Int32],
                                          read_only_args=[lo])
                we = Int32(65535) - lo
                wsig = Float32(0.0)
                if (we & 31) == lane:
                    wi = we >> 5
                    for i in cutlass.range_constexpr(8):
                        if wi == i:
                            wsig = sg[i]
                            key[i] = Int32(0)              # below every real key: never selected again
                wsig = ptx.shfl_idx_f32(wsig, we & 31)
                ssum = ssum + wsig
                if lane == k:
                    wk = wsig
                    ek = we
            if lane < TOPK_E:
                ptx.sts_b32(tsel + (warp * TOPK_E + lane) * 4, ek)
                ptx.sts_f32(tw + (warp * TOPK_E + lane) * 4, wk * Float32(self.scale) / ssum)
                cute.arch.inline_ptx("red.shared.or.b32 [{$r0}], {$r1};",
                                     read_only_args=[mask + (ek >> 5) * 4, Int32(1) << (ek & 31)])
        cute.arch.barrier()
        # slots 1..ns: the selected experts in ascending id; thread e < 256 owns expert e
        ns = Int32(0)
        base = Int32(0)
        wme = Int32(0)
        for wq in cutlass.range_constexpr(8):
            wv = ptx.lds_b32(mask + wq * 4)
            c = ptx.popc(wv)
            if wq < warp:
                base = base + c
            if wq == warp:
                wme = wv
            ns = ns + c
        if tidx < E:
            if ((wme >> lane) & 1) != 0:
                slot = base + ptx.popc(wme & ptx.lanemask_lt()) + 1
                ptx.sts_b32(slot_of + tidx * 4, slot)
                ptx.st_b32(meta + Int64(1 + slot) * 4, tidx)
        if tidx == 0:
            ptx.st_b32(meta, ns)
            ptx.st_b32(meta + 4, Int32(SHARED_ID))
        # zero the weight table rows 0..ns
        for i in cutlass.range(tidx, (ns + 1) * NP, 1024, unroll=1):
            ptx.st_b32(wtab + Int64(i) * 4, Int32(0))
        # the shared expert's activation rows (slot 0): bf16(silu(bf16 gate) * bf16 up), zero past M
        for i in cutlass.range(tidx, NP * (INTER // 8), 1024, unroll=1):
            t = i // (INTER // 8)
            c8 = (i - t * (INTER // 8)) * 8
            o = [Int32(0), Int32(0), Int32(0), Int32(0)]
            if t < M:
                gb = rs + Int64(t * 768 + E + c8) * 4
                ub = rs + Int64(t * 768 + E + INTER + c8) * 4
                g0, g1, g2, g3 = ptx.ld_v4_f32_cg(gb)
                g4, g5, g6, g7 = ptx.ld_v4_f32_cg(gb + 16)
                u0, u1, u2, u3 = ptx.ld_v4_f32_cg(ub)
                u4, u5, u6, u7 = ptx.ld_v4_f32_cg(ub + 16)
                gs = [g0, g1, g2, g3, g4, g5, g6, g7]
                us = [u0, u1, u2, u3, u4, u5, u6, u7]
                for e in cutlass.range_constexpr(4):
                    a0 = silu(ptx.round_bf16(gs[2 * e])) * ptx.round_bf16(us[2 * e])
                    a1 = silu(ptx.round_bf16(gs[2 * e + 1])) * ptx.round_bf16(us[2 * e + 1])
                    o[e] = ptx.pack_bf16x2(a0, a1)
            ptx.st_v4(hcat + Int64(t * INTER + c8) * 2, o[0], o[1], o[2], o[3])
        cute.arch.barrier()
        if tidx < M * TOPK_E:
            t = tidx // TOPK_E
            e = ptx.lds_b32(tsel + tidx * 4)
            slot = ptx.lds_b32(slot_of + e * 4)
            ptx.st_f32(wtab + Int64(slot * NP + t) * 4, ptx.lds_f32(tw + tidx * 4))


def _pick_stages(cta_m, cta_n, cta_k, budget):
    per = (cta_m + cta_n) * cta_k * 2
    return max(2, min(8, budget // per))


class MoeUp:
    """grid (4 * max_slots, KS): unit u = (routed slot u // 4 + 1, 128-row tile j = u % 4: 64 gate + 64 up rows of the
    expert's intermediate columns 64 j .. 64 j + 63), split ks = block y of K = 6144 (48 k-tiles of 128). Units past
    4 * ns exit. KS > 1: the KS CTAs of a unit form one cluster (1, KS, 1); each stages its FP32 partial tile in shared
    memory and CTA r reduces intermediate columns [r 64 / KS, (r + 1) 64 / KS) over DSMEM in fixed split order, then
    hcat[slot][t][64 j + c] = bf16(w[slot][t] * silu(g) * u) (0 for tokens not routed there)."""

    def __init__(self, NP: int, max_slots: int, KS: int = 1, stages: int = 0, smem_budget: int = 200 * 1024):
        assert NP % 16 == 0 and 16 <= NP <= 32 and KS in (1, 2, 4, 8)
        self.NP, self.max_slots, self.KS = NP, max_slots, KS
        self.cta_m, self.cta_n, self.cta_k = 128, NP, 128
        self.K = H
        self.k_tiles = H // 128
        self.kt_cta = self.k_tiles // KS
        self.stages = stages or max(2, min(self.kt_cta, _pick_stages(128, NP, 128, smem_budget)))
        self.tmem_cols = 32
        self.pitch = NP + 1                                  # staging row pitch (floats); the tile aliases sA
        assert 128 * self.pitch * 4 <= self.stages * 128 * 128 * 2
        self.smem_bytes = self.stages * (128 + NP) * 128 * 2 + 2048 + 1024

    @cute.experimental.jit
    def __call__(self, W: cute.Tensor, X: cute.Tensor, meta: cute.Tensor, wtab: cute.Tensor, hcat: cute.Tensor,
                 scr: cute.Tensor, rows: Int32, stream):
        mA = cute.make_tensor(W.iterator, cute.make_layout((E * 2 * INTER, self.K, 1),
                                                           stride=(self.K, 1, E * 2 * INTER * self.K)))
        mB = cute.make_tensor(X.iterator, cute.make_layout((rows, self.K, 1), stride=(self.K, 1, rows * self.K)))
        mC = cute.make_tensor(scr.iterator, cute.make_layout((self.cta_m, self.cta_n, 1),
                                                             stride=(1, self.cta_m, self.cta_m * self.cta_n)))
        cl = [1, self.KS, 1] if self.KS > 1 else None
        self.kernel(mA, mB, mC, meta, wtab, hcat).launch(
            grid=(4 * self.max_slots, self.KS, 1), block=(256, 1, 1), smem=self.smem_bytes, stream=stream,
            use_pdl=True, cluster=cl)

    @cute.experimental.kernel
    def kernel(self, mA: cute.Tensor, mB: cute.Tensor, mC: cute.Tensor, meta: cute.Tensor, wtab: cute.Tensor,
               hcat: cute.Tensor):
        STAGES = self.stages
        NP = self.NP
        KS = self.KS
        PITCH = self.pitch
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

        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        tidx, _, _ = cute.arch.thread_idx()
        bidx, ks, _ = cute.arch.block_idx()
        # the routing (meta / wtab) is the previous grid's output: nothing below can start before it
        cute.arch.griddepcontrol_wait()
        cute.arch.griddepcontrol_launch_dependents()
        ns = meta[0]
        if bidx < 4 * ns:                                      # uniform over the unit's cluster
            s = bidx // 4 + 1
            j = bidx - (s - 1) * 4
            e = meta[1 + s]
            if warp_idx == 0:
                with cute.arch.elect_one():
                    for i in range(STAGES):
                        cute.arch.mbarrier_init(bar_full + i, 2)
                    for i in range(STAGES):
                        cute.arch.mbarrier_init(bar_empty + i, 1)
                    cute.arch.mbarrier_init(bar_mma_epi, 1)
                    cute.arch.mbarrier_init(bar_tmem, 32 + 128)
            cute.arch.mbarrier_init_fence()
            cute.arch.barrier()
            a_map = _cx.get_cta_v_map_ab(mA, mnk, tiled_mma, 'A')
            b_map = _cx.get_cta_v_map_ab(mB, mnk, tiled_mma, 'B')
            gA = cute.local_tile(mA, (self.cta_m, self.cta_k), (e * 4 + j, None, 0))
            gB = cute.local_tile(mB, (self.cta_n, self.cta_k), (0, None, 0))
            gD = cute.local_tile(mC, (self.cta_m, self.cta_n), (0, 0, 0))
            k_tiles = self.kt_cta
            kt0 = ks * Int32(self.kt_cta)
            if warp_idx == 0:                                          # DMA_A: the expert's weight strip
                phase = Int32(1)
                for kt in cutlass.range(k_tiles, unroll=1):
                    st = kt % STAGES
                    cute.arch.mbarrier_wait(bar_empty + st, phase)
                    with cute.arch.elect_one():
                        cute.arch.mbarrier_arrive_and_expect_tx(
                            bar_full + st, cute.size_in_bytes(sA.element_type, cute.slice_(sA.layout, (None, None, None, 0))))
                    _cx.tma_load(gA[None, None, kt0 + kt], sA[None, None, None, st], (bar_full + st).value,
                                 cta_v_map=a_map, tma_operation_type=_cx.OperationTypeEnum.SM90_TMA_LOAD,
                                 update_expect_tx=False)
                    if st == STAGES - 1:
                        phase = phase ^ 1
                for kt in cutlass.range(STAGES, unroll=1):             # producer tail
                    st = (kt + k_tiles) % STAGES
                    cute.arch.mbarrier_wait(bar_empty + st, phase)
                    if st == STAGES - 1:
                        phase = phase ^ 1
            elif warp_idx == 1:                                        # DMA_B: the token rows
                phase = Int32(1)
                for kt in cutlass.range(k_tiles, unroll=1):
                    st = kt % STAGES
                    cute.arch.mbarrier_wait(bar_empty + st, phase)
                    with cute.arch.elect_one():
                        cute.arch.mbarrier_arrive_and_expect_tx(
                            bar_full + st, cute.size_in_bytes(sB.element_type, cute.slice_(sB.layout, (None, None, None, 0))))
                    _cx.tma_load(gB[None, None, kt0 + kt], sB[None, None, None, st], (bar_full + st).value,
                                 cta_v_map=b_map, tma_operation_type=_cx.OperationTypeEnum.SM90_TMA_LOAD,
                                 update_expect_tx=False)
                    if st == STAGES - 1:
                        phase = phase ^ 1
            elif warp_idx == 2:                                        # MMA
                cute.arch.alloc_tmem(self.tmem_cols, tmem_base, is_two_cta=False)
                cute.arch.mbarrier_arrive(bar_tmem)
                cute.arch.relinquish_tmem_alloc_permit(is_two_cta=False)
                tptr = cute.arch.retrieve_tmem_ptr(acc_dtype, 16, tmem_base)
                acc_view = cute.make_tensor(tptr, acc_layout)[None, None, None, 0]
                mma_atom = cute.make_mma_atom(tiled_mma.op)
                phase = Int32(0)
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
                cute.arch.mbarrier_arrive(bar_tmem)
                cute.arch.mbarrier_wait(bar_tmem, 1)
                cute.arch.dealloc_tmem(tptr, self.tmem_cols, is_two_cta=False)
            elif warp_idx >= 4:                                        # EPILOGUE: TMEM -> staging tile [row][token]
                epi_tid = tidx - 128
                cute.arch.mbarrier_arrive(bar_tmem)
                cute.arch.mbarrier_wait(bar_tmem, 0)
                tptr = cute.arch.retrieve_tmem_ptr(acc_dtype, 16, tmem_base)
                acc_full = cute.make_tensor(tptr, acc_layout)[((None, None), 0, 0, 0)]
                EPI_N = 16
                n_sub = self.cta_n // EPI_N
                epi_tile = (self.cta_m, EPI_N)
                acc_epi = cute.flat_divide(acc_full, epi_tile)
                d_layout = _utils.LayoutEnum.from_tensor(mC)
                atom = _sm100.get_tmem_load_op((self.cta_m, self.cta_n, self.cta_k), d_layout, mC.element_type,
                                               acc_dtype, epi_tile, False)
                tc_copy = _tc.make_tmem_copy(atom, acc_epi[None, None, 0, 0])
                gD_epi = cute.flat_divide(gD, epi_tile)
                rl = _cx.make_t2r_rmem_layout(tc_copy, gD_epi, epi_tid)
                rAcc = _cx.allocate(acc_dtype, cute.AddressSpace.rmem, rl, alignment=32)
                thr = tc_copy.get_slice(epi_tid)
                cD = cute.flat_divide(cute.make_identity_tensor((self.cta_m, self.cta_n)), epi_tile)
                tCrd = thr.partition_D(cD)
                cute.arch.mbarrier_wait(bar_mma_epi, 0)                # every MMA is done: the A ring is free
                sb = sA.iterator.toint()
                for jj in cutlass.range_constexpr(n_sub):
                    _cx.partition_and_copy(thr, acc_epi[None, None, 0, jj], rAcc)
                    cute.arch.fence_view_async_tmem_load()
                    crd = tCrd[(None, None, None, 0, jj)]
                    for i in cutlass.range_constexpr(cute.size(rAcc)):
                        ptx.sts_f32(sb + (crd[i][0] * Int32(PITCH) + crd[i][1]) * Int32(4), rAcc[i])
                cute.arch.mbarrier_arrive(bar_tmem)                    # MMA warp may dealloc
            # ---- reduce (over the cluster's KS partials) + SwiGLU: every thread of the CTA
            if cutlass.const_expr(KS > 1):
                cute.arch.cluster_arrive()                             # release this CTA's staging tile
                cute.arch.cluster_wait()                               # acquire every split's
            else:
                cute.arch.barrier()
            CPC = 64 // KS                                             # intermediate columns per CTA
            c0 = ks * Int32(CPC)
            sbase = sA.iterator.toint()
            for it in cutlass.range_constexpr((CPC * NP + 255) // 256):
                idx = tidx + Int32(256 * it)
                if idx < Int32(CPC * NP):
                    c = c0 + idx // Int32(NP)
                    t = idx - (idx // Int32(NP)) * Int32(NP)
                    ga = sbase + (c * Int32(PITCH) + t) * Int32(4)
                    ua = sbase + ((c + Int32(64)) * Int32(PITCH) + t) * Int32(4)
                    g = Float32(0.0)
                    u = Float32(0.0)
                    if cutlass.const_expr(KS > 1):
                        for r in cutlass.range_constexpr(KS):
                            rg = cute.arch.inline_ptx("mapa.shared::cluster.u32 {$w0}, {$r0}, {$r1};",
                                                      write_only_types=[Int32], read_only_args=[ga, Int32(r)])
                            ru = cute.arch.inline_ptx("mapa.shared::cluster.u32 {$w0}, {$r0}, {$r1};",
                                                      write_only_types=[Int32], read_only_args=[ua, Int32(r)])
                            g = g + cute.arch.inline_ptx("ld.shared::cluster.f32 {$w0}, [{$r0}];",
                                                         write_only_types=[Float32], read_only_args=[rg])
                            u = u + cute.arch.inline_ptx("ld.shared::cluster.f32 {$w0}, [{$r0}];",
                                                         write_only_types=[Float32], read_only_args=[ru])
                    else:
                        g = ptx.lds_f32(ga)
                        u = ptx.lds_f32(ua)
                    wv = wtab[s * NP + t]
                    h = wv * (silu(g) * u)
                    hcat[(s * NP + t) * INTER + j * 64 + c] = h.to(BFloat16)
            if cutlass.const_expr(KS > 1):
                cute.arch.cluster_arrive()                             # every DSMEM read of the cluster is done
                cute.arch.cluster_wait()


class MoeDown:
    """grid (48 row tiles, KS): CTA (rt, ks) sums k tiles [ks T / KS, (ks + 1) T / KS) of T = 2 (ns + 1): k tile g is
    half g % 2 of slot g // 2 (slot 0 = the shared expert). FP32 red.add into acc[t, rt * 128 + r] for t < rows."""

    def __init__(self, NP: int, max_slots: int, KS: int, stages: int = 0, smem_budget: int = 200 * 1024):
        assert NP % 16 == 0 and 16 <= NP <= 32
        self.NP, self.max_slots, self.KS = NP, max_slots, KS
        self.cta_m, self.cta_n, self.cta_k = 128, NP, 128
        self.stages = stages or _pick_stages(128, NP, 128, smem_budget)
        self.tmem_cols = 32
        self.smem_bytes = self.stages * (128 + NP) * 128 * 2 + 2048 + 1024 + 4 * 260

    @cute.experimental.jit
    def __call__(self, W: cute.Tensor, Hc: cute.Tensor, meta: cute.Tensor, acc: cute.Tensor, rows: Int32, stream):
        mA = cute.make_tensor(W.iterator, cute.make_layout((H, INTER, E + 1), stride=(INTER, 1, H * INTER)))
        mB = cute.make_tensor(Hc.iterator, cute.make_layout((self.NP, INTER, E + 1),
                                                            stride=(INTER, 1, self.NP * INTER)))
        mC = cute.make_tensor(acc.iterator, cute.make_layout((H, rows, 1), stride=(1, H, H * rows)))
        self.kernel(mA, mB, mC, meta).launch(grid=(H // 128, self.KS, 1), block=(256, 1, 1), smem=self.smem_bytes,
                                             stream=stream, use_pdl=True)

    @cute.experimental.kernel
    def kernel(self, mA: cute.Tensor, mB: cute.Tensor, mC: cute.Tensor, meta: cute.Tensor):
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
        slots_s = _cx.allocate(Int32, cute.AddressSpace.smem, cute.make_layout(E + 4), alignment=16)
        bar_full = _cx.allocate(cutlass.Int64, cute.AddressSpace.smem, cute.make_layout(STAGES), alignment=8).iterator
        bar_empty = _cx.allocate(cutlass.Int64, cute.AddressSpace.smem, cute.make_layout(STAGES), alignment=8).iterator
        bar_mma_epi = _cx.allocate(cutlass.Int64, cute.AddressSpace.smem, cute.make_layout(1), alignment=8).iterator
        bar_tmem = _cx.allocate(cutlass.Int64, cute.AddressSpace.smem, cute.make_layout(1), alignment=8).iterator
        tmem_base = _cx.allocate(Int32, cute.AddressSpace.smem, cute.make_layout(1), alignment=4).iterator

        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        tidx, _, _ = cute.arch.thread_idx()
        rt, ks, _ = cute.arch.block_idx()
        cute.arch.griddepcontrol_wait()
        cute.arch.griddepcontrol_launch_dependents()
        ns = meta[0]
        T = 2 * (ns + 1)
        kt0 = (ks * T) // Int32(self.KS)
        kt1 = ((ks + 1) * T) // Int32(self.KS)
        k_tiles = kt1 - kt0
        for i in cutlass.range(tidx, ns + 1, 256, unroll=1):
            slots_s[i] = meta[1 + i]
        if warp_idx == 0:
            with cute.arch.elect_one():
                for i in range(STAGES):
                    cute.arch.mbarrier_init(bar_full + i, 2)
                for i in range(STAGES):
                    cute.arch.mbarrier_init(bar_empty + i, 1)
                cute.arch.mbarrier_init(bar_mma_epi, 1)
                cute.arch.mbarrier_init(bar_tmem, 32 + 128)
        cute.arch.mbarrier_init_fence()
        cute.arch.barrier()
        if k_tiles > 0:
            a_map = _cx.get_cta_v_map_ab(mA, mnk, tiled_mma, 'A')
            b_map = _cx.get_cta_v_map_ab(mB, mnk, tiled_mma, 'B')
            gD = cute.local_tile(mC, (self.cta_m, self.cta_n), (rt, 0, 0))
            if warp_idx == 0:                                          # DMA_A: the experts' down rows
                phase = Int32(1)
                for kt in cutlass.range(k_tiles, unroll=1):
                    st = kt % STAGES
                    g = kt0 + kt
                    slot = g // 2
                    ex = slots_s[slot]
                    gA = cute.local_tile(mA, (self.cta_m, self.cta_k), (rt, None, ex))
                    cute.arch.mbarrier_wait(bar_empty + st, phase)
                    with cute.arch.elect_one():
                        cute.arch.mbarrier_arrive_and_expect_tx(
                            bar_full + st, cute.size_in_bytes(sA.element_type, cute.slice_(sA.layout, (None, None, None, 0))))
                    _cx.tma_load(gA[None, None, g - slot * 2], sA[None, None, None, st], (bar_full + st).value,
                                 cta_v_map=a_map, tma_operation_type=_cx.OperationTypeEnum.SM90_TMA_LOAD,
                                 update_expect_tx=False)
                    if st == STAGES - 1:
                        phase = phase ^ 1
                for kt in cutlass.range(STAGES, unroll=1):             # producer tail
                    st = (kt + k_tiles) % STAGES
                    cute.arch.mbarrier_wait(bar_empty + st, phase)
                    if st == STAGES - 1:
                        phase = phase ^ 1
            elif warp_idx == 1:                                        # DMA_B: the slots' activation rows
                phase = Int32(1)
                for kt in cutlass.range(k_tiles, unroll=1):
                    st = kt % STAGES
                    g = kt0 + kt
                    slot = g // 2
                    gB = cute.local_tile(mB, (self.cta_n, self.cta_k), (0, None, slot))
                    cute.arch.mbarrier_wait(bar_empty + st, phase)
                    with cute.arch.elect_one():
                        cute.arch.mbarrier_arrive_and_expect_tx(
                            bar_full + st, cute.size_in_bytes(sB.element_type, cute.slice_(sB.layout, (None, None, None, 0))))
                    _cx.tma_load(gB[None, None, g - slot * 2], sB[None, None, None, st], (bar_full + st).value,
                                 cta_v_map=b_map, tma_operation_type=_cx.OperationTypeEnum.SM90_TMA_LOAD,
                                 update_expect_tx=False)
                    if st == STAGES - 1:
                        phase = phase ^ 1
            elif warp_idx == 2:                                        # MMA
                cute.arch.alloc_tmem(self.tmem_cols, tmem_base, is_two_cta=False)
                cute.arch.mbarrier_arrive(bar_tmem)
                cute.arch.relinquish_tmem_alloc_permit(is_two_cta=False)
                tptr = cute.arch.retrieve_tmem_ptr(acc_dtype, 16, tmem_base)
                acc_view = cute.make_tensor(tptr, acc_layout)[None, None, None, 0]
                mma_atom = cute.make_mma_atom(tiled_mma.op)
                phase = Int32(0)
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
                cute.arch.mbarrier_arrive(bar_tmem)
                cute.arch.mbarrier_wait(bar_tmem, 1)
                cute.arch.dealloc_tmem(tptr, self.tmem_cols, is_two_cta=False)
            elif warp_idx >= 4:                                        # EPILOGUE: red.add into acc
                epi_tid = tidx - 128
                cute.arch.mbarrier_arrive(bar_tmem)
                cute.arch.mbarrier_wait(bar_tmem, 0)
                tptr = cute.arch.retrieve_tmem_ptr(acc_dtype, 16, tmem_base)
                acc_full = cute.make_tensor(tptr, acc_layout)[((None, None), 0, 0, 0)]
                EPI_N = 16
                n_sub = self.cta_n // EPI_N
                epi_tile = (self.cta_m, EPI_N)
                acc_epi = cute.flat_divide(acc_full, epi_tile)
                d_layout = _utils.LayoutEnum.from_tensor(mC)
                atom = _sm100.get_tmem_load_op((self.cta_m, self.cta_n, self.cta_k), d_layout, mC.element_type,
                                               acc_dtype, epi_tile, False)
                tc_copy = _tc.make_tmem_copy(atom, acc_epi[None, None, 0, 0])
                gD_epi = cute.flat_divide(gD, epi_tile)
                rl = _cx.make_t2r_rmem_layout(tc_copy, gD_epi, epi_tid)
                rAcc = _cx.allocate(acc_dtype, cute.AddressSpace.rmem, rl, alignment=32)
                thr = tc_copy.get_slice(epi_tid)
                cD = cute.flat_divide(cute.make_identity_tensor((self.cta_m, self.cta_n)), epi_tile)
                tCrd = thr.partition_D(cD)
                cute.arch.mbarrier_wait(bar_mma_epi, 0)
                n0 = rt * Int32(self.cta_m)
                for jj in cutlass.range_constexpr(n_sub):
                    _cx.partition_and_copy(thr, acc_epi[None, None, 0, jj], rAcc)
                    cute.arch.fence_view_async_tmem_load()
                    crd = tCrd[(None, None, None, 0, jj)]
                    for i in cutlass.range_constexpr(cute.size(rAcc)):
                        n = n0 + crd[i][0]
                        m = crd[i][1]
                        if m < mC.shape[1]:
                            addr = (mC.iterator + (m * Int32(H) + n)).toint()
                            cute.arch.inline_ptx("red.relaxed.gpu.global.add.f32 [{$r0}], {$r1};",
                                                 read_only_args=[addr, rAcc[i]])
                cute.arch.mbarrier_arrive(bar_tmem)                    # MMA warp may dealloc
