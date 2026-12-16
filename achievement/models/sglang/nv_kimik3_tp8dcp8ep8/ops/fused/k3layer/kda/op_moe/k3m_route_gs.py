"""Gathered route kernel of the K3 MoE block for the M-split front GEMM (k3m_route.RouteKernelWS with its inputs
spread over the eight ranks), CuTe DSL.

The front GEMM of rank r produces F_loc [N, 2096] FP32 = shared gate | up (1536, this rank's TP shard) | router logits
of experts 112 r .. 112 r + 111 (112) | latent columns 448 r .. 448 r + 447 (448): a third of the replicated front
GEMM. One 128-thread CTA per row then
  publish   threads 0-27: this rank's 112 logits (-0.0 canonicalized to +0.0) -> LG[row, 112 r ..] of every rank;
            threads 32-87: its 14 latent groups of 32 -> MXFP8 (RouteKernelWS's math: E4M3 RN satfinite of x 2^-e,
            UE8M0 e = ceil-pow2(amax / 448); -0 canonicalized to +0) -> QG[row, 448 r ..] of every rank, 16-byte
            multimem stores; thread 0: the 14 scales + 2 zero bytes -> SG[row, 16 r ..] of every rank
  gather    warp 0 polls the row's 896 logits in LG, warps 1-3 its 224 latent chunks in QG and 8 scale chunks in SG,
            until no word / byte is the sentinel (LG: 0x80000000, QG: 0x80, SG: byte 15 = 0xFF): the data is its own
            flag (each 16-byte multimem store lands whole), then re-arm their row with the sentinel
  then      exactly RouteKernelWS: the router (warp 0, verbatim), SiTU of gate / up -> act (warps 1-3), the latent
            row zeroed (ATOMIC_FIN), the bucket copies of the quantized row and its scales.
LG / QG / SG are symmetric buffers filled with the sentinel once in prepare; a row is re-armed by its consumer before
this rank's arrival at the next collective barrier, which every rank passes before its next publish into it.
"""
from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils as utils
from cutlass._mlir import ir
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import Boolean, Float32, Int32, Int64, T, Uint32, dsl_user_op

from .k3m_ptx import (ptx_globaltimer, ptx_smid, ptx_st_global_u64,
                     ptx_atom_add_acq_rel, ptx_ld_acquire_u32, ptx_nanosleep, ptx_ld_global_cg_v4_b32,
                     ptx_ld_global_b32,
                     ptx_bulk_s2g, ptx_bulk_commit, ptx_bulk_wait_all, ptx_fence_proxy_async_shared,
                     ptx_ld_shared_u32, ptx_atom_add_u32, ptx_bf16_bits, ptx_bits_from_f32, ptx_div_approx, ptx_div_rn,
                     ptx_e4m3x2_from_f32, ptx_ex2, ptx_f32_from_bits, ptx_griddep_launch, ptx_griddep_wait,
                     ptx_ld_global_f32, ptx_ld_global_v4_b32, ptx_pack_bf16x2,
                     ptx_st_global_b32, ptx_st_global_u8, ptx_st_global_v4_u32, ptx_ld_shared_v4_b32,
                     ptx_st_shared_v4_b32, ptx_max_u32_opaque, ptx_add_u32_opaque, ptx_cnt_ge4,
                     ptx_ld_global_nc_v4_b32, ptx_st_global_v2_b32, ptx_ld_global_v4_b32 as _ldv4,
                     ptx_red_release_add, ptx_discard_l2)
from .k3m_route import (ATOMIC_FIN, BULK_COPY, CAP, CH, FAST_SEL, GU, KPT, LAT, LOG2E, INV448, NE, NKB1, NUM_LOCAL,
                       SITU_BETA, SITU_LBETA, THREADS, TOPK, RouteKernelWS, _ik_pop, _ik_push, _tree)

FL = 2096                        # F_loc row: gate | up (1536) | logits slice (112) | latent slice (448)
OFF_LOG_L, OFF_LAT_L = 1536, 1648
NE_L, LAT_L = 112, 448
SG_ROW = 128                     # scale bytes per row of SG: 16 per rank (14 scales + 2 zero bytes)
PROBE = False
PROBE_BUF = 0
# preferred shared-memory carve-out of the route kernel (CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT, percent;
# -1 = the driver's default). The default lets the driver pick a small shared partition for this ~4 KB kernel, and an
# SM configured that way cannot take a 190 KB GEMM CTA (nor, it seems, the reverse): 100 = the GEMMs' partition
import os as _os
CARVEOUT = int(_os.environ.get("K3_ROUTE_CARVEOUT", "-1"))
# DISCARD_F (K3_ROUTE_DISCARD): after a row's last F_loc read, discard its partials' L2 lines (no write-back)
DISCARD_F = _os.environ.get("K3_ROUTE_DISCARD", "0") == "1"
SENT_LG = -2147483648            # 0x80000000: -0.0f
SENT_QG = -2139062144            # 0x80808080
SENT_SG = -1                     # 0xffffffff
DONE_SLOT = 62                   # actc word the row CTAs release-add at their end (global mode; reset by assign)


def _asm(res, ops, s, cons, *, loc=None, ip=None):
    return llvm.inline_asm(res, ops, s, cons, has_side_effects=True, asm_dialect=0, loc=loc, ip=ip)


def _v(x, ty, loc, ip):
    return ty(x).ir_value(loc=loc, ip=ip)


@dsl_user_op
def mc_st4(addr, a, b, c, d, *, loc=None, ip=None):
    _asm(None, [_v(addr, Int64, loc, ip)] + [_v(x, Int32, loc, ip) for x in (a, b, c, d)],
         "multimem.st.global.v4.f32 [$0], {$1, $2, $3, $4};", "l,r,r,r,r", loc=loc, ip=ip)


@dsl_user_op
def ld_volatile_b32(addr, *, loc=None, ip=None) -> Int32:
    return Int32(_asm(T.i32(), [_v(addr, Int64, loc, ip)], "ld.volatile.global.b32 $0, [$1];", "=r,l",
                      loc=loc, ip=ip))


@dsl_user_op
def ld_volatile_v4(addr, *, loc=None, ip=None):
    st = ir.Type.parse("!llvm.struct<(i32, i32, i32, i32)>")
    r = _asm(st, [_v(addr, Int64, loc, ip)], "ld.volatile.global.v4.b32 {$0, $1, $2, $3}, [$4];", "=r,=r,=r,=r,l",
             loc=loc, ip=ip)
    return tuple(Int32(llvm.extractvalue(T.i32(), r, [i], loc=loc, ip=ip)) for i in range(4))


@dsl_user_op
def canon_e4m3x4(w, *, loc=None, ip=None) -> Int32:
    """Four E4M3 bytes with every -0 (0x80) replaced by +0 (the sentinel byte never appears in the data)."""
    return Int32(_asm(T.i32(), [_v(w, Int32, loc, ip)],
                      "{\n\t.reg .b32 m, z;\n\txor.b32 z, $1, 0x80808080;\n\t"
                      # m = 0x80 in every byte of z that is zero (byte == 0x80): ((z - 0x01010101) & ~z) & 0x80808080
                      "sub.u32 m, z, 0x01010101;\n\tnot.b32 z, z;\n\tand.b32 m, m, z;\n\t"
                      "and.b32 m, m, 0x80808080;\n\txor.b32 $0, $1, m;\n\t}", "=r,r", loc=loc, ip=ip))


WORLD = 8


class RouteKernelGS(RouteKernelWS):
    """Gather routing inputs and optionally assign and bucket experts within the routing grid.

    Fused routing precedes the shared GEMM so that producing its activations never
    depends on a later kernel making progress. The shared GEMM can consume released
    activation rows while this grid finishes expert assignment and bucketing.
    """

    def __init__(self, rank: int, ch: int = CH, ch2: int = 0, act_ctr: bool = False, k_split: int = 1,
                 zero_f: bool = False, carveout: int = -1, rows_per_cta: int = 1, global_ep: bool = False,
                 fused_ep: bool = False, front_slot: int = 0, situ: bool = True):
        super().__init__(k_split, True, ch, ch2)
        self.rank = rank
        self.carveout = carveout
        self.fused_ep = fused_ep
        self.front_slot = front_slot
        # situ: warps 1-3 compute the row's SiTU act (and release the act counter); False when a SiTU kernel before
        # the shared down GEMM already produced it (op_moe SITU_FIRST)
        self.situ = situ
        assert not fused_ep or (global_ep and rows_per_cta == 1)
        assert front_slot == 0 or rows_per_cta == 1
        assert situ or not act_ctr
        self.global_ep = global_ep
        # done_ctr (global mode): every row CTA release-adds 1 to actc_ptr[DONE_SLOT] at its end, so the assign kernel
        # can start on the counts without waiting for a kernel launched between them (op_moe BEP_ORDER "early")
        self.done_ctr = global_ep and not fused_ep
        assert rows_per_cta in (1, 2)
        self.R = rows_per_cta
        # zero_f: the row of F_loc is zeroed after its last read (the split front GEMM's K-splits reduce-add into it:
        # op_moe FS_RED; prepare zeroes it once)
        self.zero_f = zero_f
        # act_ctr: once warps 1-3 have stored the row's SiTU act, one release arrival on the counter of the row's
        # token tile of the shared down GEMM (actc[2 (row // act_tile)]), which then starts on it without waiting for
        # this grid (op_moe SHARED_OVERLAP; the GEMM resets the counters)
        self.act_ctr = act_ctr
        # k_split (S): the split front GEMM stored S FP32 partials F_loc[s, n, 2096] (op_moe FRONT_RSPLIT_PLAN "sk":
        # one token tile x S K-splits); every read below sums them in split order (bitwise deterministic)

    @cute.jit
    def __call__(self, f_ptr: cute.Pointer, bias_ptr: cute.Pointer, act_ptr: cute.Pointer, cnt_ptr: cute.Pointer,
                 bx_ptr: cute.Pointer, bsf_ptr: cute.Pointer, pinfo_ptr: cute.Pointer, pwt_ptr: cute.Pointer,
                 bsf2_ptr: cute.Pointer, btok_ptr: cute.Pointer, lat_ptr: cute.Pointer, lg_ptr: cute.Pointer,
                 lg_mc: cute.Pointer, qg_ptr: cute.Pointer, qg_mc: cute.Pointer, sg_ptr: cute.Pointer,
                 sg_mc: cute.Pointer, n_rows: Int32, offset: Int32, actc_ptr: cute.Pointer, act_tile: Int32,
                 front_ctas: Int32, emap_ptr: cute.Pointer, bcnt_ptr: cute.Pointer, stream: cuda.CUstream):
        """front_ctas / emap_ptr / bcnt_ptr (fused_ep): the front GEMM's CTA count (its arrivals to wait for), and
        this rank's local expert map / bucket counts (the expert kernel's inputs)."""
        R = self.R
        n_cnt = NE if self.fused_ep else 4

        @cute.struct
        class SharedStorage:
            sid: cute.struct.MemRange[cutlass.Int32, TOPK * R]
            ss: cute.struct.MemRange[cutlass.Float32, TOPK * R]
            lrow: cute.struct.MemRange[cutlass.Int32, TOPK * R]
            ckey: cute.struct.MemRange[cutlass.Int32, 32 * R]
            nl: cute.struct.MemRange[cutlass.Int32, 4 * R]
            scs: cute.struct.MemRange[cutlass.Int32, 16 * R]
            pos: cute.struct.MemRange[cutlass.Int32, 32]
            qrow: cute.struct.Align[cute.struct.MemRange[cutlass.Uint8, LAT * R], 16]
            qsf: cute.struct.Align[cute.struct.MemRange[cutlass.Uint8, (LAT // 32) * R], 16]
            cnt: cute.struct.Align[cute.struct.MemRange[cutlass.Int32, n_cnt], 16]

        self.shared_storage = SharedStorage
        carveout = 100 if self.fused_ep else self.carveout
        kw = {"preferred_smem_carveout": carveout} if carveout >= 0 else {}
        self.kernel(f_ptr, bias_ptr, act_ptr, cnt_ptr, bx_ptr, bsf_ptr, pinfo_ptr, pwt_ptr, bsf2_ptr, btok_ptr,
                    lat_ptr, lg_ptr, lg_mc, qg_ptr, qg_mc, sg_ptr, sg_mc, n_rows, offset, actc_ptr, act_tile,
                    front_ctas, emap_ptr, bcnt_ptr).launch(
            grid=[(n_rows + R - 1) // R, 1, 1], block=[THREADS * R, 1, 1], stream=stream, use_pdl=True,
            min_blocks_per_mp=4 if self.fused_ep else 0, **kw)

    @cute.kernel
    def kernel(self, f_ptr: cute.Pointer, bias_ptr: cute.Pointer, act_ptr: cute.Pointer, cnt_ptr: cute.Pointer,
               bx_ptr: cute.Pointer, bsf_ptr: cute.Pointer, pinfo_ptr: cute.Pointer, pwt_ptr: cute.Pointer,
               bsf2_ptr: cute.Pointer, btok_ptr: cute.Pointer, lat_ptr: cute.Pointer, lg_ptr: cute.Pointer,
               lg_mc: cute.Pointer, qg_ptr: cute.Pointer, qg_mc: cute.Pointer, sg_ptr: cute.Pointer,
               sg_mc: cute.Pointer, n_rows: Int32, offset: Int32, actc_ptr: cute.Pointer, act_tile: Int32,
               front_ctas: Int32, emap_ptr: cute.Pointer, bcnt_ptr: cute.Pointer):
        tid_all, _, _ = cute.arch.thread_idx()
        warp_all = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        grp = cute.arch.make_warp_uniform(warp_all // (THREADS // 32))      # the row group of this warp
        tid = tid_all - grp * THREADS
        warp = warp_all - grp * (THREADS // 32)
        lane = cute.arch.lane_idx()
        blk, _, _ = cute.arch.block_idx()
        row = blk * self.R + grp
        smem = utils.SmemAllocator()
        storage = smem.allocate(self.shared_storage)
        sid = cute.make_tensor(storage.sid.data_ptr() + grp * TOPK, cute.make_layout(TOPK))
        ss = cute.make_tensor(storage.ss.data_ptr() + grp * TOPK, cute.make_layout(TOPK))
        lrow = cute.make_tensor(storage.lrow.data_ptr() + grp * TOPK, cute.make_layout(TOPK))
        nl_s = cute.make_tensor(storage.nl.data_ptr() + grp * 4, cute.make_layout(4))
        ckey = cute.make_tensor(storage.ckey.data_ptr() + grp * 32, cute.make_layout(32))
        scs = cute.make_tensor(storage.scs.data_ptr() + grp * 16, cute.make_layout(16))
        qrow_base = Int32(storage.qrow.data_ptr().toint()) + grp * LAT
        qsf = cute.make_tensor(storage.qsf.data_ptr() + grp * (LAT // 32), cute.make_layout(LAT // 32))
        f_base = Int64(f_ptr.toint()) + Int64(row) * (FL * 4)
        if row < n_rows:              # (R = 2 and an odd N: the second group of the last CTA idles)
            split_stride = Int64(n_rows) * (FL * 4)          # (S > 1: the K-split partials F_loc[s] are stacked)
            rk = self.rank
            lg_row = Int64(lg_ptr.toint()) + Int64(row) * (NE * 4)
            qg_row = Int64(qg_ptr.toint()) + Int64(row) * LAT
            sg_row = Int64(sg_ptr.toint()) + Int64(row) * SG_ROW
            probe = Int64(PROBE_BUF) + Int64(row) * 64
            if cutlass.const_expr(PROBE):
                if tid == 0:
                    ptx_st_global_u64(probe + 8, ptx_globaltimer())
                    ptx_st_global_u64(probe, Int64(ptx_smid()))
            ptx_griddep_launch()
            bias = []                        # (every thread loads them: a list cannot leave a runtime branch)
            for i in cutlass.range_constexpr(KPT * 4):
                bias.append(ptx_ld_global_f32(Int64(bias_ptr.toint()) + (i * 32 + lane) * 4))
            if cutlass.const_expr(self.front_slot > 0):
                if tid == 0:
                    fd = Int64(cnt_ptr.toint()) + Int64(self.front_slot) * 4
                    v = ptx_ld_acquire_u32(fd)
                    while v < front_ctas:
                        ptx_nanosleep(Int32(64))
                        v = ptx_ld_acquire_u32(fd)
                    old = ptx_atom_add_acq_rel(fd + 4, Int32(1))
                    if old == n_rows - 1:
                        # every row CTA has passed: reset the arrival word and the pass counter for the next call
                        ptx_st_global_b32(fd, Int32(0))
                        ptx_st_global_b32(fd + 4, Int32(0))
                cute.arch.barrier(barrier_id=1 + grp, number_of_threads=THREADS)
            else:
                ptx_griddep_wait()
            if cutlass.const_expr(PROBE):
                if tid == 0:
                    ptx_st_global_u64(probe + 16, ptx_globaltimer())

            # ---------------------------------------------------------------- publish this rank's slice of the row
            if tid < NE_L // 4:
                w = ptx_ld_global_v4_b32(f_base + (OFF_LOG_L + 4 * tid) * 4)
                c = []
                if cutlass.const_expr(self.S > 1):
                    lw = []
                    for s in cutlass.range_constexpr(1, self.S):
                        lw.append(ptx_ld_global_v4_b32(f_base + split_stride * s + (OFF_LOG_L + 4 * tid) * 4))
                    for q in cutlass.range_constexpr(4):
                        v = ptx_f32_from_bits(w[q])
                        for s in cutlass.range_constexpr(1, self.S):
                            v = v + ptx_f32_from_bits(lw[s - 1][q])
                        vb = ptx_bits_from_f32(v)
                        if vb == Int32(SENT_LG):
                            vb = Int32(0)
                        c.append(vb)
                else:
                    for q in cutlass.range_constexpr(4):
                        v = w[q]
                        if v == Int32(SENT_LG):
                            v = Int32(0)
                        c.append(v)
                mc_st4(Int64(lg_mc.toint()) + (Int64(row) * NE + NE_L * rk + 4 * tid) * 4, c[0], c[1], c[2], c[3])
            if warp >= 1:
                if warp <= 2:
                    # warps 1-2 whole (their shuffles need every lane): t < 56 own the 14 groups, the rest compute a copy
                    # of group 13 and store nothing
                    t = tid - 32
                    g = t >> 2
                    gc = cutlass.min(g, Int32(LAT_L // 32 - 1))
                    e0 = gc * 32 + (t & 3) * 8
                    w0 = ptx_ld_global_v4_b32(f_base + (OFF_LAT_L + e0) * 4)
                    w1 = ptx_ld_global_v4_b32(f_base + (OFF_LAT_L + e0) * 4 + 16)
                    pw = []
                    for s in cutlass.range_constexpr(1, self.S):
                        pw.append(ptx_ld_global_v4_b32(f_base + split_stride * s + (OFF_LAT_L + e0) * 4))
                        pw.append(ptx_ld_global_v4_b32(f_base + split_stride * s + (OFF_LAT_L + e0) * 4 + 16))
                    v = []
                    for q in cutlass.range_constexpr(4):
                        v.append(ptx_f32_from_bits(w0[q]))
                    for q in cutlass.range_constexpr(4):
                        v.append(ptx_f32_from_bits(w1[q]))
                    for s in cutlass.range_constexpr(1, self.S):
                        for q in cutlass.range_constexpr(4):
                            v[q] = v[q] + ptx_f32_from_bits(pw[2 * (s - 1)][q])
                        for q in cutlass.range_constexpr(4):
                            v[4 + q] = v[4 + q] + ptx_f32_from_bits(pw[2 * (s - 1) + 1][q])
                    am = Float32(0.0)
                    for q in cutlass.range_constexpr(8):
                        am = cute.arch.fmax(am, cute.math.absf(v[q]))
                    am = cute.arch.fmax(am, cute.arch.shuffle_sync_bfly(am, 1))
                    am = cute.arch.fmax(am, cute.arch.shuffle_sync_bfly(am, 2))
                    am = cute.arch.fmax(am, Float32(1e-10))
                    raw = ptx_bits_from_f32(am * Float32(INV448))
                    ex = (raw >> 23) & 0xFF
                    if (raw & 0x7FFFFF) != 0:
                        ex = ex + 1
                    qs = ptx_f32_from_bits((254 - ex) << 23)
                    q0 = canon_e4m3x4(ptx_e4m3x2_from_f32(v[0] * qs, v[1] * qs) | (ptx_e4m3x2_from_f32(v[2] * qs, v[3] * qs) << 16))
                    q1 = canon_e4m3x4(ptx_e4m3x2_from_f32(v[4] * qs, v[5] * qs) | (ptx_e4m3x2_from_f32(v[6] * qs, v[7] * qs) << 16))
                    # pairs of threads form one 16-byte chunk: the even one stores it
                    p0 = cute.arch.shuffle_sync_down(q0, 1)
                    p1 = cute.arch.shuffle_sync_down(q1, 1)
                    if g < LAT_L // 32:
                        if (t & 1) == 0:
                            mc_st4(Int64(qg_mc.toint()) + Int64(row) * LAT + LAT_L * rk + e0, q0, q1, p0, p1)
                        if (t & 3) == 0:
                            scs[g] = ex
            cute.arch.barrier(barrier_id=1 + grp, number_of_threads=THREADS)
            if tid == 0:
                sw = []
                for k4 in cutlass.range_constexpr(4):
                    wv = Int32(0)
                    for b in cutlass.range_constexpr(4):
                        if cutlass.const_expr(4 * k4 + b < LAT_L // 32):
                            wv = wv | (scs[4 * k4 + b] << (8 * b))
                    sw.append(wv)
                mc_st4(Int64(sg_mc.toint()) + Int64(row) * SG_ROW + 16 * rk, sw[0], sw[1], sw[2], sw[3])
                if cutlass.const_expr(PROBE):
                    ptx_st_global_u64(probe + 24, ptx_globaltimer())

            if warp == 0:
                # ---------------------------------------------------------------- router (one warp)
                _ik_push("r_router")
                _ik_push("r_keys")
                # the row's 896 logits from LG: every word until it is not the sentinel, then the row re-armed
                xw = []
                for i in cutlass.range_constexpr(KPT * 4):
                    xw.append(ld_volatile_b32(lg_row + (i * 32 + lane) * 4))
                pend = Int32(1)
                while pend != 0:
                    miss = Int32(0)
                    for i in cutlass.range_constexpr(KPT * 4):
                        if xw[i] == Int32(SENT_LG):
                            xw[i] = ld_volatile_b32(lg_row + (i * 32 + lane) * 4)
                            miss = Int32(1)
                    pend = Int32(cute.arch.vote_any_sync(miss != 0))
                for i in cutlass.range_constexpr(KPT * 4):
                    ptx_st_global_b32(lg_row + (i * 32 + lane) * 4, Int32(SENT_LG))
                if cutlass.const_expr(PROBE):
                    if lane == 0:
                        ptx_st_global_u64(probe + 32, ptx_globaltimer())
                xs = []
                for i in cutlass.range_constexpr(KPT * 4):
                    xs.append(ptx_f32_from_bits(xw[i]))
                keys = []
                sig = []
                for i in cutlass.range_constexpr(KPT * 4):
                    x = xs[i]
                    sv = ptx_div_approx(Float32(1.0), Float32(1.0) + ptx_ex2((Float32(0.0) - x) * Float32(LOG2E)))
                    k = sv + bias[i]
                    if k == Float32(0.0):
                        k = Float32(0.0)
                    u = Uint32(ptx_bits_from_f32(k))
                    if (u >> 31) == Uint32(1):
                        u = ~u
                    else:
                        u = u | Uint32(0x80000000)
                    keys.append(u)
                    sig.append(sv)
                _ik_pop()  # r_keys
                _ik_push("r_bis")
                # Bisection for thr = the largest key with >= 16 keys >= thr, one bit per round, with an exact early exit:
                # once exactly 16 keys are >= the candidate, the top-16 set is determined (a tie straddling the boundary
                # can never give exactly 16) and the selection below is unchanged. Rounds decided by the warp maximum
                # (candidate above it: no key) or by the lane maxima (>= 16 lanes hold a key >= the candidate) skip the
                # full count, which is summed in opaque 4-key blocks as a tree (LLVM linearizes plain compare-and-add
                # trees into a 28-long dependent chain).
                lmax = Uint32(_tree(keys, ptx_max_u32_opaque))
                kmax = Uint32(cute.arch.warp_redux_sync(lmax, "umax"))
                thr = Uint32(0)
                b = Int32(31)
                if cutlass.const_expr(FAST_SEL):
                    # K16 (the 16th largest key) >= L16 (the 16th largest lane maximum: >= 16 lanes hold a key >= it), so
                    # every key >= K16 is a candidate (>= L16); with C <= 32 candidates, K16 = the candidate of rank 15
                    rk = self.rank32(lmax, lane)
                    m15 = Int32(cute.arch.vote_ballot_sync(rk == 15))
                    l16 = Uint32(cute.arch.shuffle_sync(lmax, Int32(cute.arch.popc(m15 - 1))))
                    c = self.count_ge(keys, l16)
                    n_c = cute.arch.warp_redux_sync(c, "add")
                    if n_c <= 32:
                        pc = c
                        for off in cutlass.range_constexpr(5):
                            d = 1 << off
                            vc = cute.arch.shuffle_sync_up(pc, d, mask_and_clamp=0)
                            if lane >= d:
                                pc = pc + vc
                        pc = pc - c                    # exclusive prefix: this lane's first candidate slot
                        for i in cutlass.range_constexpr(KPT * 4):
                            if keys[i] >= l16:
                                ckey[pc] = Int32(keys[i])
                                pc = pc + 1
                        cute.arch.sync_warp()
                        cv = Uint32(0)
                        if lane < n_c:
                            cv = Uint32(ckey[lane])
                        rk2 = self.rank32(cv, lane)
                        mk = Int32(cute.arch.vote_ballot_sync(rk2 == 15))
                        thr = Uint32(cute.arch.shuffle_sync(cv, Int32(cute.arch.popc(mk - 1))))
                        b = Int32(-1)                  # (no bisection)
                while b >= 0:
                    cand = thr | (Uint32(1) << Uint32(b))
                    tot = Int32(0)
                    if cand <= kmax:
                        nlane = Int32(cute.arch.popc(Int32(cute.arch.vote_ballot_sync(lmax >= cand))))
                        tot = Int32(TOPK + 1)                 # >= 16 keys (count unknown: no early exit)
                        if nlane < TOPK:
                            tot = cute.arch.warp_redux_sync(self.count_ge(keys, cand), "add")
                    if tot >= TOPK:
                        thr = cand
                    b = b - 1
                    if tot == TOPK:
                        b = Int32(-1)
                _ik_pop()  # r_bis
                _ik_push("r_sel")
                lt = (Int32(1) << lane) - 1
                n_ge = cute.arch.warp_redux_sync(self.count_ge(keys, thr), "add")
                if n_ge == TOPK:
                    # no tie straddles the boundary: exactly the keys >= thr, compacted in expert-id order
                    ms = []
                    for i in cutlass.range_constexpr(KPT * 4):
                        ms.append(Int32(cute.arch.vote_ballot_sync(keys[i] >= thr)))
                    pos = Int32(0)
                    for i in cutlass.range_constexpr(KPT * 4):
                        if keys[i] >= thr:
                            p = pos + Int32(cute.arch.popc(ms[i] & lt))
                            sid[p] = i * 32 + lane
                            ss[p] = sig[i]
                        pos = pos + Int32(cute.arch.popc(ms[i]))
                else:
                    # ties at thr straddle the boundary: keys > thr, plus the lowest-id keys == thr up to 16
                    n_gt = self.count_ge(keys, thr + Uint32(1))      # keys > thr (thr < 2^32 - 1: finite values)
                    need = TOPK - cute.arch.warp_redux_sync(n_gt, "add")
                    eq_run = Int32(0)
                    pos = Int32(0)
                    for i in cutlass.range_constexpr(KPT * 4):
                        is_eq = keys[i] == thr
                        me = Int32(cute.arch.vote_ballot_sync(is_eq))
                        sel = keys[i] > thr
                        if is_eq:
                            if eq_run + Int32(cute.arch.popc(me & lt)) < need:
                                sel = Boolean(True)
                        eq_run = eq_run + Int32(cute.arch.popc(me))
                        ms = Int32(cute.arch.vote_ballot_sync(sel))
                        if sel:
                            p = pos + Int32(cute.arch.popc(ms & lt))
                            sid[p] = i * 32 + lane
                            ss[p] = sig[i]
                        pos = pos + Int32(cute.arch.popc(ms))
                cute.arch.sync_warp()
                _ik_pop()  # r_sel
                _ik_push("r_fin")
                is_loc = Int32(0)
                info = Int32(-1)
                if lane < TOPK:
                    e = sid[lane] - offset
                    if cutlass.const_expr(self.global_ep):
                        e = sid[lane]                      # (global: every expert gets a slot of its global bucket)
                        is_loc = Int32(1)
                    else:
                        if e >= 0:
                            if e < NUM_LOCAL:
                                is_loc = Int32(1)
                    slot = Int32(0)
                    if is_loc == 1:
                        # the bucket slot first: its L2 round trip overlaps the weight computation
                        slot = ptx_atom_add_u32(Int64(cnt_ptr.toint()) + Int64(e) * 4, Int32(1))
                    tot_s = Float32(0.0)
                    for j in cutlass.range_constexpr(TOPK):
                        tot_s = tot_s + ss[j]
                    if tot_s <= Float32(0.0):
                        tot_s = Float32(1.0)
                    w = ptx_div_rn(ss[lane], tot_s)
                    if is_loc == 1:
                        info = (e << 16) | slot
                        if cutlass.const_expr(ATOMIC_FIN and not self.global_ep):
                            cute.arch.store(btok_ptr + (e * CAP + slot), (ptx_bf16_bits(w) << 16) | row)
                    cute.arch.store(pinfo_ptr + (row * TOPK + lane), info)
                    cute.arch.store(pwt_ptr + (row * TOPK + lane), ptx_bf16_bits(w))
                if cutlass.const_expr(self.global_ep):
                    if lane == 0:
                        nl_s[0] = Int32(0)             # (no local bucket copies: the bucket kernel does them)
                else:
                    m = Int32(cute.arch.vote_ballot_sync(is_loc == 1))
                    if is_loc == 1:
                        lrow[Int32(cute.arch.popc(m & lt))] = (info >> 16) * CAP + (info & 0xFFFF)
                    if lane == 0:
                        nl_s[0] = Int32(cute.arch.popc(m))
                _ik_pop()  # r_fin
                _ik_pop()  # r_router

            else:
                # ---------------------------------------------------------------- SiTU (warps 1-3)
                t = tid - 32
                j0 = t * 8
                if cutlass.const_expr(self.situ):
                    graw = []
                    uraw = []
                    for h in cutlass.range_constexpr(2):
                        graw.append(ptx_ld_global_v4_b32(f_base + (j0 + 4 * h) * 4))
                        uraw.append(ptx_ld_global_v4_b32(f_base + (GU // 2 + j0 + 4 * h) * 4))
                    for s in cutlass.range_constexpr(1, self.S):
                        for h in cutlass.range_constexpr(2):
                            graw.append(ptx_ld_global_v4_b32(f_base + split_stride * s + (j0 + 4 * h) * 4))
                            uraw.append(ptx_ld_global_v4_b32(f_base + split_stride * s + (GU // 2 + j0 + 4 * h) * 4))
                    _ik_push("q_ld")
                    gv = []
                    uv = []
                    for h in cutlass.range_constexpr(2):
                        for q in cutlass.range_constexpr(4):
                            gv.append(ptx_f32_from_bits(graw[h][q]))
                            uv.append(ptx_f32_from_bits(uraw[h][q]))
                    for s in cutlass.range_constexpr(1, self.S):
                        for h in cutlass.range_constexpr(2):
                            for q in cutlass.range_constexpr(4):
                                gv[4 * h + q] = gv[4 * h + q] + ptx_f32_from_bits(graw[2 * s + h][q])
                                uv[4 * h + q] = uv[4 * h + q] + ptx_f32_from_bits(uraw[2 * s + h][q])
                    _ik_pop()  # q_ld
                    _ik_push("q_situ")
                    o = []
                    for q in cutlass.range_constexpr(8):
                        sg = Float32(1.0) / (Float32(1.0) + ptx_ex2((Float32(0.0) - gv[q]) * Float32(LOG2E)))
                        gate = Float32(SITU_BETA) * cute.math.tanh(gv[q] * Float32(1.0 / SITU_BETA)) * sg
                        up = Float32(SITU_LBETA) * cute.math.tanh(uv[q] * Float32(1.0 / SITU_LBETA))
                        o.append(gate * up)
                    ptx_st_global_v4_u32(Int64(act_ptr.toint()) + Int64(row) * (GU // 2 * 2) + j0 * 2,
                                         ptx_pack_bf16x2(o[0], o[1]), ptx_pack_bf16x2(o[2], o[3]),
                                         ptx_pack_bf16x2(o[4], o[5]), ptx_pack_bf16x2(o[6], o[7]))
                    if cutlass.const_expr(self.act_ctr):
                        # the row's act is complete (warps 1-3): one release arrival on its token tile's counter
                        cute.arch.barrier(barrier_id=7 + grp, number_of_threads=96)
                        if tid == 32:
                            ptx_red_release_add(Int64(actc_ptr.toint()) + Int64(row // act_tile) * 8, Int32(1))
                    _ik_pop()  # q_situ

                # ---------------------------------------------------------------- the gathered MXFP8 row -> smem
                _ik_push("q_gather")
                for c3 in cutlass.range_constexpr(3):
                    ch = c3 * 96 + t
                    if ch < LAT // 16:
                        w = ld_volatile_v4(qg_row + ch * 16)
                        while (w[0] & 0xFF) == 0x80:
                            w = ld_volatile_v4(qg_row + ch * 16)
                        ptx_st_shared_v4_b32(qrow_base + ch * 16, w[0], w[1], w[2], w[3])
                        ptx_st_global_v4_u32(qg_row + ch * 16, Int32(SENT_QG), Int32(SENT_QG), Int32(SENT_QG),
                                             Int32(SENT_QG))
                if t < 8:
                    w = ld_volatile_v4(sg_row + t * 16)
                    while ((w[3] >> 24) & 0xFF) == 0xFF:
                        w = ld_volatile_v4(sg_row + t * 16)
                    for k in cutlass.range_constexpr(LAT_L // 32):
                        qsf[t * (LAT_L // 32) + k] = cutlass.Uint8((w[k // 4] >> (8 * (k % 4))) & 0xFF)
                    ptx_st_global_v4_u32(sg_row + t * 16, Int32(SENT_SG), Int32(SENT_SG), Int32(SENT_SG), Int32(SENT_SG))
                if cutlass.const_expr(PROBE):
                    if t == 0:
                        ptx_st_global_u64(probe + 40, ptx_globaltimer())
                if cutlass.const_expr(BULK_COPY):
                    ptx_fence_proxy_async_shared()     # the row is read by the bulk copies (async proxy)
                if cutlass.const_expr(ATOMIC_FIN):
                    # this row's latent partial starts as exact zeros: the expert kernels add their weighted rows into it
                    lat_row = Int64(lat_ptr.toint()) + Int64(row) * (LAT * 2)
                    for c in cutlass.range_constexpr((LAT * 2 // 16 + 95) // 96):
                        cz = c * 96 + t
                        if cz < LAT * 2 // 16:
                            ptx_st_global_v4_u32(lat_row + cz * 16, Int32(0), Int32(0), Int32(0), Int32(0))
                _ik_pop()  # q_gather

            _ik_push("r_bar")
            cute.arch.barrier(barrier_id=1 + grp, number_of_threads=THREADS)
            _ik_pop()
            if cutlass.const_expr(PROBE):
                if tid == 0:
                    ptx_st_global_u64(probe + 48, ptx_globaltimer())
            if cutlass.const_expr(self.zero_f):
                # every read of this row's F_loc (publish, SiTU) is done: re-zero it for the next call's reduce-adds
                for c in cutlass.range_constexpr((FL // 4 + THREADS - 1) // THREADS):
                    cz = c * THREADS + tid
                    if cz < FL // 4:
                        ptx_st_global_v4_u32(f_base + cz * 16, Int32(0), Int32(0), Int32(0), Int32(0))
            elif cutlass.const_expr(DISCARD_F):
                # every read of this row's S F_loc partials is done and nothing reads them again before the next
                # call's front GEMM overwrites them: drop their L2 lines without the write-back that would otherwise
                # drain under the HBM-bound expert kernel (13 MB at bs 48). Only the 128-byte lines entirely inside
                # the row's 8384-byte range (rows are 64-byte aligned: a line may straddle two rows' partials).
                for s in cutlass.range_constexpr(self.S):
                    row_lo = f_base + split_stride * s
                    row_hi = row_lo + FL * 4
                    first = (row_lo + 127) & ~Int64(127)
                    last = row_hi & ~Int64(127)
                    n_lines = Int32((last - first) >> 7)
                    for c in cutlass.range_constexpr((FL * 4 // 128 + THREADS) // THREADS):
                        dline = c * THREADS + tid
                        if dline < n_lines:
                            ptx_discard_l2(first + Int64(dline) * 128)
            if cutlass.const_expr(self.fused_ep):
                # ---------------------------------------------------------------- grid barrier: every row's counts
                # (and pinfo / pwt) are stored; the last CTA to pass resets the counter and its pass word
                if tid == 0:
                    dptr = Int64(actc_ptr.toint()) + DONE_SLOT * 4
                    ptx_red_release_add(dptr, Int32(1))
                    v = ptx_ld_acquire_u32(dptr)
                    while v < n_rows:
                        ptx_nanosleep(Int32(64))
                        v = ptx_ld_acquire_u32(dptr)
                    old = ptx_atom_add_acq_rel(dptr + 4, Int32(1))
                    if old == n_rows - 1:
                        ptx_st_global_b32(dptr, Int32(0))
                        ptx_st_global_b32(dptr + 4, Int32(0))
                cute.arch.barrier(barrier_id=1 + grp, number_of_threads=THREADS)
                # the 896 global counts -> smem (L2 loads: they were written by atomics)
                cnt_s = cute.make_tensor(storage.cnt.data_ptr(), cute.make_layout(NE))
                cnt_sbase = Int32(storage.cnt.data_ptr().toint())
                pos_s = cute.make_tensor(storage.pos.data_ptr(), cute.make_layout(32))
                for c in cutlass.range_constexpr((NE // 4 + THREADS - 1) // THREADS):
                    ci = c * THREADS + tid
                    if ci < NE // 4:
                        w4 = ptx_ld_global_cg_v4_b32(Int64(cnt_ptr.toint()) + ci * 16)
                        ptx_st_shared_v4_b32(cnt_sbase + ci * 16, w4[0], w4[1], w4[2], w4[3])
                cute.arch.barrier(barrier_id=1 + grp, number_of_threads=THREADS)
                # ---------------------------------------------------------------- rank the targets (the assign
                # kernel's order: rows descending, ties by expert id): k < 16 the row's experts, k >= 16 the experts
                # blk + (k - 16) grid of this CTA's share (every expert by exactly one CTA); warp w takes k = w, w + 4, ..
                G = n_rows
                n_own = (NE - blk + G - 1) // G
                cl = []
                for i in cutlass.range_constexpr(NE // 32):
                    cl.append(cnt_s[lane + 32 * i])
                k = Int32(warp)
                while k < TOPK + n_own:
                    e = blk + (k - TOPK) * G
                    if k < TOPK:
                        e = sid[k]
                    c = cnt_s[e]
                    p = Int32(0)
                    for i in cutlass.range_constexpr(NE // 32):
                        if cl[i] > c:
                            p = p + 1
                        else:
                            if cl[i] == c:
                                if lane + 32 * i < e:
                                    p = p + 1
                    p = cute.arch.warp_reduction_sum(p)
                    if lane == 0:
                        pos_s[k] = p
                    k = k + 4
                cute.arch.barrier(barrier_id=1 + grp, number_of_threads=THREADS)
                # this CTA's experts: owner / local index by the snake deal -> emap / bcnt of this rank's slots
                if tid < n_own:
                    e = blk + tid * G
                    p = pos_s[TOPK + tid]
                    li = p // WORLD
                    ow = p - li * WORLD
                    if (li & 1) == 1:
                        ow = WORLD - 1 - ow
                    if ow == self.rank:
                        ptx_st_global_b32(Int64(emap_ptr.toint()) + Int64(li) * 4, e)
                        ptx_st_global_b32(Int64(bcnt_ptr.toint()) + Int64(li) * 4, cnt_s[e])
                # the row's experts this rank owns: bucket slot lidx * CAP + slot (the row's slot from the global
                # counter, pinfo), btok, and the compacted slot list for the copies below
                if warp == 0:
                    mine = Int32(0)
                    br = Int32(0)
                    if lane < TOPK:
                        p = pos_s[lane]
                        li = p // WORLD
                        ow = p - li * WORLD
                        if (li & 1) == 1:
                            ow = WORLD - 1 - ow
                        if ow == self.rank:
                            mine = Int32(1)
                            info = ptx_ld_global_b32(Int64(pinfo_ptr.toint()) + Int64(row * TOPK + lane) * 4)
                            wb = ptx_ld_global_b32(Int64(pwt_ptr.toint()) + Int64(row * TOPK + lane) * 4)
                            br = li * CAP + (info & 0xFFFF)
                            ptx_st_global_b32(Int64(btok_ptr.toint()) + Int64(br) * 4, (wb << 16) | row)
                    m = Int32(cute.arch.vote_ballot_sync(mine == 1))
                    lt0 = (Int32(1) << lane) - 1
                    if mine == 1:
                        lrow[Int32(cute.arch.popc(m & lt0))] = br
                    if lane == 0:
                        nl_s[0] = Int32(cute.arch.popc(m))
                cute.arch.barrier(barrier_id=1 + grp, number_of_threads=THREADS)
            elif cutlass.const_expr(self.global_ep):
                # the gathered MXFP8 row -> xq[row] (bx_ptr), its 112 scales -> xs[row] (bsf_ptr)
                xq_row = Int64(bx_ptr.toint()) + Int64(row) * LAT
                for c in cutlass.range_constexpr((LAT // 16 + THREADS - 1) // THREADS):
                    global_chunk = c * THREADS + tid
                    if global_chunk < LAT // 16:
                        global_words = ptx_ld_shared_v4_b32(qrow_base + global_chunk * 16)
                        ptx_st_global_v4_u32(xq_row + global_chunk * 16, global_words[0], global_words[1],
                                             global_words[2], global_words[3])
                if tid < LAT // 32 // 16:
                    s4 = ptx_ld_shared_v4_b32(Int32(storage.qsf.data_ptr().toint()) + grp * (LAT // 32) + tid * 16)
                    ptx_st_global_v4_u32(Int64(bsf_ptr.toint()) + Int64(row) * (LAT // 32) + tid * 16, s4[0], s4[1],
                                         s4[2], s4[3])
            # ---------------------------------------------------------------- copy into the bucket slots
            _ik_push("r_copy")
            n_loc = nl_s[0]
            if cutlass.const_expr(BULK_COPY):
                # warp 0's lane i < n_loc: one bulk copy of the row into slot i; scales: 4 slots per pass, thread
                # 28 s + kb stores the 4 scale bytes of K-block kb (contiguous in the MMA block layout) of slot 4 p + s
                if warp == 0:
                    if lane < n_loc:
                        ptx_bulk_s2g(Int64(bx_ptr.toint()) + Int64(lrow[lane]) * LAT, qrow_base, Int32(LAT))
                        ptx_bulk_commit()
                qsf_base = Int32(storage.qsf.data_ptr().toint()) + grp * (LAT // 32)
                kbt = tid % NKB1
                sgt = tid // NKB1
                sfw = ptx_ld_shared_u32(qsf_base + kbt * 4)
                for p4 in cutlass.range((n_loc + 3) // 4, unroll=1):
                    si = p4 * 4 + sgt
                    if sgt < 4:
                        if si < n_loc:
                            br = lrow[si]
                            ee = br // CAP
                            sl = br - ee * CAP
                            j = sl & (self.ch - 1)
                            blk = (ee * (CAP // self.ch) + sl // self.ch) * NKB1 + kbt
                            ptx_st_global_b32(Int64(bsf_ptr.toint()) + Int64(blk) * 512 + (j & 31) * 16 + (j >> 5) * 4,
                                              sfw)
                            if cutlass.const_expr(self.ch2 > 0):
                                blk2, j2 = self.sf2_block(ee, sl)
                                ptx_st_global_b32(Int64(bsf2_ptr.toint()) + Int64(blk2 * NKB1 + kbt) * 512 + (j2 & 31) * 16
                                                  + (j2 >> 5) * 4, sfw)
                if warp == 0:
                    if lane < n_loc:
                        ptx_bulk_wait_all()
            for i in cutlass.range(n_loc if not BULK_COPY else 0, unroll=1):
                br = lrow[i]
                for c in cutlass.range_constexpr((LAT // 16 + THREADS - 1) // THREADS):
                    ch = c * THREADS + tid
                    if ch < LAT // 16:
                        q4 = ptx_ld_shared_v4_b32(qrow_base + ch * 16)
                        ptx_st_global_v4_u32(Int64(bx_ptr.toint()) + Int64(br) * LAT + ch * 16, q4[0], q4[1], q4[2],
                                             q4[3])
                if tid < LAT // 32:
                    ee = br // CAP
                    sl = br - ee * CAP
                    j = sl & (self.ch - 1)
                    blk = (ee * (CAP // self.ch) + sl // self.ch) * NKB1 + (tid >> 2)
                    ptx_st_global_u8(Int64(bsf_ptr.toint()) + Int64(blk) * 512 + (j & 31) * 16 + (j >> 5) * 4 + (tid & 3),
                                     Int32(qsf[tid]))
                    if cutlass.const_expr(self.ch2 > 0):
                        blk2, j2 = self.sf2_block(ee, sl)
                        ptx_st_global_u8(Int64(bsf2_ptr.toint()) + Int64(blk2 * NKB1 + (tid >> 2)) * 512 + (j2 & 31) * 16
                                         + (j2 >> 5) * 4 + (tid & 3), Int32(qsf[tid]))
            _ik_pop()  # r_copy
            if cutlass.const_expr(PROBE):
                cute.arch.barrier(barrier_id=1 + grp, number_of_threads=THREADS)
                if tid == 0:
                    ptx_st_global_u64(probe + 56, ptx_globaltimer())
            if cutlass.const_expr(self.done_ctr):
                # this row's counts, pinfo / pwt and xq / xs are stored: one release arrival per row
                cute.arch.barrier(barrier_id=1 + grp, number_of_threads=THREADS)
                if tid == 0:
                    ptx_red_release_add(Int64(actc_ptr.toint()) + DONE_SLOT * 4, Int32(1))
