"""Per-row middle stage of the K3 MoE block, CuTe-DSL (SIMT): one 128-thread CTA per row of the front GEMM's FP32
output F = sum over K-splits of the partials [S, N, 6016] (gate_up 1536 | router logits 896 | latent down 3584):

  router  s = sigmoid(logit) (as __fdividef(1, 1 + __expf(-x))), key = s + e_bias; the 16 largest keys (ties: the
          lowest expert id), weights s_k / sum(s_k) in id order; packed (id << 16 | bf16(w)) in id-ascending order
  quant   the latent row to MXFP8: per 32, UE8M0 = ceil-pow2(amax / 448), E4M3 (RN, satfinite) of x * 2^-e
  shared  act = 4 tanh(g / 4) sigmoid(g) * 25 tanh(u / 25), BF16 [N, 768] (the shared expert's input)

bucket mode (the v2 expert kernel's inputs, k3m_moe.py): instead of the packed top-k and the row-major MXFP8 rows, each
local selection (expert e = id - offset in [0, 112)) takes a slot of e's bucket (slot = atomicAdd(cnt[e])) and the
row's MXFP8 values / scales are written there: bx[e * CAP + slot, 3584] and bsf (per 64-slot chunk and K-block of
128, the 512-byte scale block in the MMA's smem layout: byte (j % 32) * 16 + (j / 32) * 4 + k for chunk row j, K
group k). Per token: pinfo[t, k] = e << 16 | slot (-1 off-rank), pwt[t, k] = bf16(w) bits, nloc[t] = local count,
tok[e * CAP + slot] = t. A token without a local selection gets its latent row zeroed here.
"""
from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils as utils
from cutlass.cutlass_dsl import Boolean, Float32, Int32, Int64, Uint32

from .k3m_ptx import (ptx_bulk_s2g, ptx_bulk_commit, ptx_bulk_wait_all, ptx_fence_proxy_async_shared,
                     ptx_ld_shared_u32, ptx_globaltimer, ptx_smid, ptx_st_global_u64, ptx_atom_add_u32, ptx_bf16_bits, ptx_bits_from_f32, ptx_div_approx, ptx_div_rn,
                     ptx_e4m3x2_from_f32, ptx_ex2, ptx_f32_from_bits, ptx_griddep_launch, ptx_griddep_wait,
                     ptx_ld_global_f32, ptx_ld_global_nc_v4_b32, ptx_ld_global_v4_b32, ptx_pack_bf16x2,
                     ptx_cnt_ge4, ptx_add_u32_opaque, ptx_max_u32_opaque,
                     ptx_st_global_b32, ptx_st_global_u8, ptx_st_global_v2_b32, ptx_st_global_v4_u32,
                     ptx_ld_shared_v4_b32, ptx_st_shared_v2_b32)

FRONT = 6016
GU, NE, LAT = 1536, 896, 3584
OFF_LOGIT, OFF_LAT = 1536, 2432
TOPK = 16
THREADS = 128
KPT = NE // THREADS              # 7 router keys per thread (experts 7 t .. 7 t + 6)
LOG2E = 1.4426950408889634
INV448 = 1.0 / 448.0
SITU_BETA, SITU_LBETA = 4.0, 25.0
NUM_LOCAL = 112
from .k3m_moe import CAP, CH, NCH   # bucket capacity per expert, the expert kernel's token chunk (one scale block
                                   # per chunk and K-block)
NKB1 = LAT // 128                # 28 K-blocks of the latent rows


import os as _os
IKET = bool(int(_os.environ.get("K3_IKET", 0)))
# dev timing probe (K3_PROBE): RouteKernelWS CTAs write int64 stamps at slots [16384 + 12 row, ...) of the buffer at
# PROBE_ADDR (a compile-time constant set by kernel.py: the workspace's tok buffer): smid, entry, end, router warp:
# after griddepcontrol.wait, keys, threshold, selection, slots / weights; quant warps done; barrier passed
PROBE = bool(int(_os.environ.get("K3_PROBE", 0)))
PROBE_ADDR = 0
# RouteKernelWS router: find the top-16 threshold by ranks (lane maxima -> candidates >= the 16th largest lane maximum
# -> the 16th largest candidate) instead of the bit-serial bisection whenever at most 32 keys are candidates (the
# bisection's cost grows with near-ties between the 16th and 17th keys: the slowest of the N rows sets the kernel's
# span); identical threshold, identical selection code
FAST_SEL = bool(int(_os.environ.get("K3_ROUTE_FASTSEL", 1)))
RANK_UNROLL = int(_os.environ.get("K3_RANK_UNROLL", 32))
# RouteKernelWS: the quantized row goes to its bucket slots by TMA bulk copies (one 3.5 KB copy per slot from the smem
# row) and the scales as 4-byte words, instead of 16-byte / byte stores by all threads per slot
BULK_COPY = bool(int(_os.environ.get("K3_ROUTE_BULK", 1)))
# atomic finalize (k3m_moe.ATOMIC_FIN): every local pair's (bf16 routing weight << 16 | token) goes to its bucket slot
# (btok[e * CAP + slot]) for the expert kernels' GEMM2 epilogues, which add the weighted rows straight into `latent`;
# this kernel zeroes the row's latent first (rows without a local expert stay exact zeros)
ATOMIC_FIN = bool(int(_os.environ.get("K3_ATOMIC_FIN", 1)))
if IKET:
    import cutlass.cute.experimental.iket as iket


def _ik_push(name, payload=None):
    if IKET:
        iket.range_push(name, payload)


def _ik_pop():
    if IKET:
        iket.range_pop()


def _tree(vals, op):
    """Pairwise reduction of a list of staged values with op (plain Python: runs at trace time)."""
    vals = list(vals)
    while len(vals) > 1:
        nxt = [op(vals[j], vals[j + 1]) for j in range(0, len(vals) - 1, 2)]
        if len(vals) % 2 == 1:
            nxt.append(vals[-1])
        vals = nxt
    return vals[0]


class RouteKernel:
    def __init__(self, k_split: int, pdl: bool = True, bucket: bool = False):
        self.S = k_split
        self.pdl = pdl
        self.bucket = bucket

    @cute.jit
    def __call__(self, f_ptr: cute.Pointer, bias_ptr: cute.Pointer, topk_ptr: cute.Pointer, xq_ptr: cute.Pointer,
                 xs_ptr: cute.Pointer, act_ptr: cute.Pointer, lat_ptr: cute.Pointer, cnt_ptr: cute.Pointer,
                 bx_ptr: cute.Pointer, bsf_ptr: cute.Pointer, tok_ptr: cute.Pointer, pinfo_ptr: cute.Pointer,
                 pwt_ptr: cute.Pointer, nloc_ptr: cute.Pointer, n_rows: Int32, offset: Int32, stream: cuda.CUstream):
        @cute.struct
        class SharedStorage:
            red: cute.struct.MemRange[cutlass.Int32, 2 * 4]
            scan: cute.struct.MemRange[cutlass.Int32, 2 * 4]
            sid: cute.struct.MemRange[cutlass.Int32, TOPK]
            ss: cute.struct.MemRange[cutlass.Float32, TOPK]
            lrow: cute.struct.MemRange[cutlass.Int32, TOPK]       # bucket row (e * CAP + slot) of each local selection
            nl: cute.struct.MemRange[cutlass.Int32, 4]

        self.shared_storage = SharedStorage
        self.kernel(f_ptr, bias_ptr, topk_ptr, xq_ptr, xs_ptr, act_ptr, lat_ptr, cnt_ptr, bx_ptr, bsf_ptr, tok_ptr,
                    pinfo_ptr, pwt_ptr, nloc_ptr, n_rows, offset).launch(
            grid=[n_rows, 1, 1], block=[THREADS, 1, 1], stream=stream, use_pdl=self.pdl)

    @cute.jit
    def block_sum(self, v, red, buf, warp, lane):
        """Sum of v over the CTA (4 warps); red holds 2 x 4 slots used alternately (buf) so one barrier suffices."""
        w = cute.arch.warp_redux_sync(v, "add")
        if lane == 0:
            red[buf * 4 + warp] = w
        cute.arch.barrier()
        return red[buf * 4 + 0] + red[buf * 4 + 1] + red[buf * 4 + 2] + red[buf * 4 + 3]

    @cute.jit
    def block_excl_scan(self, v, scan, buf, warp, lane):
        """Exclusive prefix sum of v over the CTA in thread order, and the total."""
        x = v
        for d in cutlass.range_constexpr(5):
            y = cute.arch.shuffle_sync_up(x, 1 << d, mask_and_clamp=0)
            if lane >= (1 << d):
                x = x + y
        if lane == 31:
            scan[buf * 4 + warp] = x
        cute.arch.barrier()
        base = Int32(0)
        tot = Int32(0)
        for w in cutlass.range_constexpr(4):
            sw = scan[buf * 4 + w]
            if w < warp:
                base = base + sw
            tot = tot + sw
        return base + x - v, tot

    @cute.kernel
    def kernel(self, f_ptr: cute.Pointer, bias_ptr: cute.Pointer, topk_ptr: cute.Pointer, xq_ptr: cute.Pointer,
               xs_ptr: cute.Pointer, act_ptr: cute.Pointer, lat_ptr: cute.Pointer, cnt_ptr: cute.Pointer,
               bx_ptr: cute.Pointer, bsf_ptr: cute.Pointer, tok_ptr: cute.Pointer, pinfo_ptr: cute.Pointer,
               pwt_ptr: cute.Pointer, nloc_ptr: cute.Pointer, n_rows: Int32, offset: Int32):
        tid, _, _ = cute.arch.thread_idx()
        warp = tid >> 5
        lane = cute.arch.lane_idx()
        row, _, _ = cute.arch.block_idx()
        smem = utils.SmemAllocator()
        storage = smem.allocate(self.shared_storage)
        red = storage.red.get_tensor(cute.make_layout(8))
        scan = storage.scan.get_tensor(cute.make_layout(8))
        sid = storage.sid.get_tensor(cute.make_layout(TOPK))
        ss = storage.ss.get_tensor(cute.make_layout(TOPK))
        lrow = storage.lrow.get_tensor(cute.make_layout(TOPK))
        nl_s = storage.nl.get_tensor(cute.make_layout(4))

        f_base = Int64(f_ptr.toint()) + Int64(row) * (FRONT * 4)
        split_stride = Int64(n_rows) * (FRONT * 4)
        bias_base = Int64(bias_ptr.toint())
        bias = []
        for i in cutlass.range_constexpr(KPT):
            bias.append(ptx_ld_global_f32(bias_base + (tid * KPT + i) * 4))
        if cutlass.const_expr(self.pdl):
            ptx_griddep_wait()

        # ------------------------------------------------------------ router: keys
        keys = []
        sig = []
        for i in cutlass.range_constexpr(KPT):
            a = f_base + (OFF_LOGIT + tid * KPT + i) * 4
            x = ptx_ld_global_f32(a)
            for s in cutlass.range_constexpr(1, self.S):
                x = x + ptx_ld_global_f32(a + split_stride * s)
            # __fdividef(1, 1 + __expf(-x))
            sv = ptx_div_approx(Float32(1.0), Float32(1.0) + ptx_ex2((Float32(0.0) - x) * Float32(LOG2E)))
            k = sv + bias[i]
            if k == Float32(0.0):
                k = Float32(0.0)                       # -0 -> +0
            u = Uint32(ptx_bits_from_f32(k))
            if (u >> 31) == Uint32(1):
                u = ~u
            else:
                u = u | Uint32(0x80000000)
            keys.append(u)
            sig.append(sv)

        # 16th largest key by bisection on the monotone 32-bit keys
        thr = Uint32(0)
        buf = 0
        for b in cutlass.range_constexpr(31, -1, -1):
            cand = thr | Uint32(1 << b)
            c = Int32(0)
            for i in cutlass.range_constexpr(KPT):
                if keys[i] >= cand:
                    c = c + 1
            tot = self.block_sum(c, red, buf, warp, lane)
            buf = buf ^ 1
            if tot >= TOPK:
                thr = cand
        n_gt = Int32(0)
        n_eq = Int32(0)
        for i in cutlass.range_constexpr(KPT):
            if keys[i] > thr:
                n_gt = n_gt + 1
            if keys[i] == thr:
                n_eq = n_eq + 1
        tot_gt = self.block_sum(n_gt, red, buf, warp, lane)
        buf = buf ^ 1
        need = TOPK - tot_gt                           # how many of the keys equal to the threshold (lowest ids)
        eq_before, _ = self.block_excl_scan(n_eq, scan, 0, warp, lane)
        sel = []
        n_sel = Int32(0)
        r = eq_before
        for i in cutlass.range_constexpr(KPT):
            p = Int32(0)
            if keys[i] > thr:
                p = Int32(1)
            if keys[i] == thr:
                if r < need:
                    p = Int32(1)
                r = r + 1
            sel.append(p)
            n_sel = n_sel + p
        slot, _ = self.block_excl_scan(n_sel, scan, 1, warp, lane)
        for i in cutlass.range_constexpr(KPT):
            if sel[i] == 1:
                sid[slot] = tid * KPT + i
                ss[slot] = sig[i]
                slot = slot + 1
        cute.arch.barrier()
        if warp == 0:
            is_loc = Int32(0)
            info = Int32(-1)
            if lane < TOPK:
                tot_s = Float32(0.0)
                for j in cutlass.range_constexpr(TOPK):
                    tot_s = tot_s + ss[j]
                if tot_s <= Float32(0.0):
                    tot_s = Float32(1.0)
                w = ptx_div_rn(ss[lane], tot_s)
                if cutlass.const_expr(self.bucket):
                    e = sid[lane] - offset
                    if e >= 0:
                        if e < NUM_LOCAL:
                            is_loc = Int32(1)
                    if is_loc == 1:
                        slot = ptx_atom_add_u32(Int64(cnt_ptr.toint()) + Int64(e) * 4, Int32(1))
                        info = (e << 16) | slot
                    cute.arch.store(pinfo_ptr + (row * TOPK + lane), info)
                    cute.arch.store(pwt_ptr + (row * TOPK + lane), ptx_bf16_bits(w))
                else:
                    packed = (sid[lane] << 16) | ptx_bf16_bits(w)
                    cute.arch.store(topk_ptr + (row * TOPK + lane), packed)
            if cutlass.const_expr(self.bucket):
                m = Int32(cute.arch.vote_ballot_sync(is_loc == 1))
                if is_loc == 1:
                    pos = Int32(cute.arch.popc(m & ((Int32(1) << lane) - 1)))
                    lrow[pos] = (info >> 16) * CAP + (info & 0xFFFF)
                if lane == 0:
                    nl_s[0] = Int32(cute.arch.popc(m))
        if cutlass.const_expr(self.bucket):
            cute.arch.barrier()
            n_loc = nl_s[0]

        # ------------------------------------------------------------ latent row -> MXFP8 (4 threads per 32-group)
        xq_base = Int64(xq_ptr.toint()) + Int64(row) * LAT
        xs_base = Int64(xs_ptr.toint()) + Int64(row) * (LAT // 32)
        for it in cutlass.range_constexpr((LAT + THREADS * 8 - 1) // (THREADS * 8)):
            e0 = it * THREADS * 8 + tid * 8
            if e0 < LAT:
                a = f_base + (OFF_LAT + e0) * 4
                v = []
                for h in cutlass.range_constexpr(2):
                    w4 = ptx_ld_global_nc_v4_b32(a + 16 * h)
                    for q in cutlass.range_constexpr(4):
                        v.append(ptx_f32_from_bits(w4[q]))
                for s in cutlass.range_constexpr(1, self.S):
                    for h in cutlass.range_constexpr(2):
                        w4 = ptx_ld_global_nc_v4_b32(a + split_stride * s + 16 * h)
                        for q in cutlass.range_constexpr(4):
                            v[4 * h + q] = v[4 * h + q] + ptx_f32_from_bits(w4[q])
                am = Float32(0.0)
                for q in cutlass.range_constexpr(8):
                    am = cute.arch.fmax(am, cute.math.absf(v[q]))
                am = cute.arch.fmax(am, cute.arch.shuffle_sync_bfly(am, 1))
                am = cute.arch.fmax(am, cute.arch.shuffle_sync_bfly(am, 2))
                am = cute.arch.fmax(am, Float32(1e-10))
                raw = ptx_bits_from_f32(am * Float32(INV448))
                ex = ((raw >> 23) & 0xFF)
                if (raw & 0x7FFFFF) != 0:
                    ex = ex + 1
                qs = ptx_f32_from_bits((254 - ex) << 23)
                w0 = ptx_e4m3x2_from_f32(v[0] * qs, v[1] * qs) | (ptx_e4m3x2_from_f32(v[2] * qs, v[3] * qs) << 16)
                w1 = ptx_e4m3x2_from_f32(v[4] * qs, v[5] * qs) | (ptx_e4m3x2_from_f32(v[6] * qs, v[7] * qs) << 16)
                if cutlass.const_expr(self.bucket):
                    g = e0 >> 5
                    for i in cutlass.range(n_loc, unroll=1):
                        br = lrow[i]
                        ptx_st_global_v2_b32(Int64(bx_ptr.toint()) + Int64(br) * LAT + e0, w0, w1)
                        if (lane & 3) == 0:
                            ee = br // CAP
                            sl = br - ee * CAP
                            j = sl & (CH - 1)
                            blk = (ee * NCH + sl // CH) * NKB1 + (g >> 2)
                            ptx_st_global_u8(Int64(bsf_ptr.toint()) + Int64(blk) * 512 + (j & 31) * 16 + (j >> 5) * 4
                                             + (g & 3), ex)
                else:
                    ptx_st_global_b32(xq_base + e0, w0)
                    ptx_st_global_b32(xq_base + e0 + 4, w1)
                    if (lane & 3) == 0:
                        ptx_st_global_u8(xs_base + (e0 >> 5), ex)

        # ------------------------------------------------------------ shared expert input: SiTU-and-mul -> BF16
        act_base = Int64(act_ptr.toint()) + Int64(row) * (GU // 2 * 2)
        for it in cutlass.range_constexpr((GU // 2 + THREADS * 4 - 1) // (THREADS * 4)):
            j0 = it * THREADS * 4 + tid * 4
            if j0 < GU // 2:
                g4 = ptx_ld_global_nc_v4_b32(f_base + j0 * 4)
                u4 = ptx_ld_global_nc_v4_b32(f_base + (GU // 2 + j0) * 4)
                gv = [ptx_f32_from_bits(g4[q]) for q in range(4)]
                uv = [ptx_f32_from_bits(u4[q]) for q in range(4)]
                for s in cutlass.range_constexpr(1, self.S):
                    g4 = ptx_ld_global_nc_v4_b32(f_base + split_stride * s + j0 * 4)
                    u4 = ptx_ld_global_nc_v4_b32(f_base + split_stride * s + (GU // 2 + j0) * 4)
                    for q in cutlass.range_constexpr(4):
                        gv[q] = gv[q] + ptx_f32_from_bits(g4[q])
                        uv[q] = uv[q] + ptx_f32_from_bits(u4[q])
                o = []
                for q in cutlass.range_constexpr(4):
                    sg = Float32(1.0) / (Float32(1.0) + ptx_ex2((Float32(0.0) - gv[q]) * Float32(LOG2E)))
                    gate = Float32(SITU_BETA) * cute.math.tanh(gv[q] * Float32(1.0 / SITU_BETA)) * sg
                    up = Float32(SITU_LBETA) * cute.math.tanh(uv[q] * Float32(1.0 / SITU_LBETA))
                    o.append(gate * up)
                ptx_st_global_b32(act_base + j0 * 2, ptx_pack_bf16x2(o[0], o[1]))
                ptx_st_global_b32(act_base + j0 * 2 + 4, ptx_pack_bf16x2(o[2], o[3]))
        if cutlass.const_expr(self.pdl):
            ptx_griddep_launch()


class RouteKernelWS:
    """Warp-specialized bucket-mode route kernel (same outputs as RouteKernel(bucket=True)): one 128-thread CTA per
    row. Warp 0: the router entirely in one warp (896 keys, 28 per lane, expert id = 32 i + lane; bisection on the
    monotone keys with warp reductions, id-ordered tie-break and compaction by ballots), bucket slots, weights.
    Warps 1-3 meanwhile: SiTU-and-mul of gate_up -> act, and the latent row's MXFP8 quantization into smem. Then all
    threads copy the quantized row (and its scales, in the MMA layout) into the row's bucket slots."""

    def __init__(self, k_split: int, pdl: bool = True, ch: int = CH, ch2: int = 0):
        self.S = k_split
        self.pdl = pdl
        self.ch = ch                 # the expert kernel's token chunk (bucket scale blocks per ch slots)
        self.ch2 = ch2               # if set: the scales again, in the layout of chunk ch2, into bsf2

    @cute.jit
    def __call__(self, f_ptr: cute.Pointer, bias_ptr: cute.Pointer, act_ptr: cute.Pointer, cnt_ptr: cute.Pointer,
                 bx_ptr: cute.Pointer, bsf_ptr: cute.Pointer, pinfo_ptr: cute.Pointer, pwt_ptr: cute.Pointer,
                 bsf2_ptr: cute.Pointer, btok_ptr: cute.Pointer, lat_ptr: cute.Pointer, n_rows: Int32, offset: Int32,
                 stream: cuda.CUstream):
        @cute.struct
        class SharedStorage:
            sid: cute.struct.MemRange[cutlass.Int32, TOPK]
            ss: cute.struct.MemRange[cutlass.Float32, TOPK]
            lrow: cute.struct.MemRange[cutlass.Int32, TOPK]
            ckey: cute.struct.MemRange[cutlass.Int32, 32]
            nl: cute.struct.MemRange[cutlass.Int32, 4]
            qrow: cute.struct.Align[cute.struct.MemRange[cutlass.Uint8, LAT], 16]
            qsf: cute.struct.Align[cute.struct.MemRange[cutlass.Uint8, LAT // 32], 16]

        self.shared_storage = SharedStorage
        self.kernel(f_ptr, bias_ptr, act_ptr, cnt_ptr, bx_ptr, bsf_ptr, pinfo_ptr, pwt_ptr, bsf2_ptr, btok_ptr,
                    lat_ptr, n_rows, offset).launch(
            grid=[n_rows, 1, 1], block=[THREADS, 1, 1], stream=stream, use_pdl=self.pdl)

    @cute.jit
    def rank32(self, v, lane):
        """Rank of this lane's value among the warp's 32 values (unsigned, descending; equal values by lane):
        0 .. 31, unique. 32 independent shuffles, no dependent chain."""
        r = Int32(0)
        for j in cutlass.range(32, unroll=RANK_UNROLL):
            vj = Uint32(cute.arch.shuffle_sync(v, j))
            if vj > v:
                r = r + 1
            else:
                if vj == v:
                    if j < lane:
                        r = r + 1
        return r

    @cute.jit
    def sf2_block(self, ee, sl):
        """Bucket slot sl of expert ee in the 2-CTA kernel's scale layout (chunks of ch2 slots, each chunk ceil(ch2 /
        128) canonical 128-row blocks per K-block): (row block index without the K-block, row within the block)."""
        chunk = sl // self.ch2
        r = sl - chunk * self.ch2
        nb = (self.ch2 + 127) // 128
        return (ee * (CAP // self.ch2) + chunk) * nb + (r >> 7), r & 127

    @cute.jit
    def count_ge(self, keys, cand):
        """How many of this lane's keys are >= cand (unsigned): opaque 4-key blocks summed as a tree."""
        c = []
        for i in cutlass.range_constexpr(len(keys) // 4):
            c.append(ptx_cnt_ge4(keys[4 * i], keys[4 * i + 1], keys[4 * i + 2], keys[4 * i + 3], cand))
        return _tree(c, ptx_add_u32_opaque)

    @cute.kernel
    def kernel(self, f_ptr: cute.Pointer, bias_ptr: cute.Pointer, act_ptr: cute.Pointer, cnt_ptr: cute.Pointer,
               bx_ptr: cute.Pointer, bsf_ptr: cute.Pointer, pinfo_ptr: cute.Pointer, pwt_ptr: cute.Pointer,
               bsf2_ptr: cute.Pointer, btok_ptr: cute.Pointer, lat_ptr: cute.Pointer, n_rows: Int32, offset: Int32):
        tid, _, _ = cute.arch.thread_idx()
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        lane = cute.arch.lane_idx()
        row, _, _ = cute.arch.block_idx()
        smem = utils.SmemAllocator()
        storage = smem.allocate(self.shared_storage)
        sid = storage.sid.get_tensor(cute.make_layout(TOPK))
        ss = storage.ss.get_tensor(cute.make_layout(TOPK))
        lrow = storage.lrow.get_tensor(cute.make_layout(TOPK))
        nl_s = storage.nl.get_tensor(cute.make_layout(4))
        ckey = storage.ckey.get_tensor(cute.make_layout(32))
        qrow_base = Int32(storage.qrow.data_ptr().toint())
        qsf = storage.qsf.get_tensor(cute.make_layout(LAT // 32))
        f_base = Int64(f_ptr.toint()) + Int64(row) * (FRONT * 4)
        split_stride = Int64(n_rows) * (FRONT * 4)
        if cutlass.const_expr(PROBE):
            probe = Int64(PROBE_ADDR) + (Int64(16384) + Int64(row) * 12) * 8
            if tid == 0:
                ptx_st_global_u64(probe + 8, ptx_globaltimer())
                ptx_st_global_u64(probe, Int64(ptx_smid()))
        if cutlass.const_expr(self.pdl):
            ptx_griddep_launch()

        if warp == 0:
            # ---------------------------------------------------------------- router (one warp)
            bias = []
            for i in cutlass.range_constexpr(KPT * 4):
                bias.append(ptx_ld_global_f32(Int64(bias_ptr.toint()) + (i * 32 + lane) * 4))
            if cutlass.const_expr(self.pdl):
                _ik_push("r_wait")
                ptx_griddep_wait()
                _ik_pop()
            if cutlass.const_expr(PROBE):
                if lane == 0:
                    ptx_st_global_u64(probe + 24, ptx_globaltimer())
            _ik_push("r_router")
            _ik_push("r_keys")
            # all 28 logit loads first: the math below is side-effecting inline asm, which would otherwise order
            # (and serialize) every load behind the previous key's sigmoid -- 28 L2 round trips instead of one
            xs = []
            for i in cutlass.range_constexpr(KPT * 4):
                xs.append(ptx_ld_global_f32(f_base + (OFF_LOGIT + i * 32 + lane) * 4))
            for s in cutlass.range_constexpr(1, self.S):
                for i in cutlass.range_constexpr(KPT * 4):
                    xs[i] = xs[i] + ptx_ld_global_f32(f_base + split_stride * s + (OFF_LOGIT + i * 32 + lane) * 4)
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
            if cutlass.const_expr(PROBE):
                if lane == 0:
                    ptx_st_global_u64(probe + 32, ptx_globaltimer())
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
            if cutlass.const_expr(PROBE):
                if lane == 0:
                    ptx_st_global_u64(probe + 40, ptx_globaltimer())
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
            if cutlass.const_expr(PROBE):
                if lane == 0:
                    ptx_st_global_u64(probe + 48, ptx_globaltimer())
            _ik_push("r_fin")
            is_loc = Int32(0)
            info = Int32(-1)
            if lane < TOPK:
                e = sid[lane] - offset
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
                    if cutlass.const_expr(ATOMIC_FIN):
                        cute.arch.store(btok_ptr + (e * CAP + slot), (ptx_bf16_bits(w) << 16) | row)
                cute.arch.store(pinfo_ptr + (row * TOPK + lane), info)
                cute.arch.store(pwt_ptr + (row * TOPK + lane), ptx_bf16_bits(w))
            m = Int32(cute.arch.vote_ballot_sync(is_loc == 1))
            if is_loc == 1:
                lrow[Int32(cute.arch.popc(m & lt))] = (info >> 16) * CAP + (info & 0xFFFF)
            if lane == 0:
                nl_s[0] = Int32(cute.arch.popc(m))
            _ik_pop()  # r_fin
            _ik_pop()  # r_router
            if cutlass.const_expr(PROBE):
                if lane == 0:
                    ptx_st_global_u64(probe + 56, ptx_globaltimer())

        else:
            # ---------------------------------------------------------------- SiTU + MXFP8 quant (warps 1-3)
            t = tid - 32
            if cutlass.const_expr(self.pdl):
                _ik_push("r_wait")
                ptx_griddep_wait()
                _ik_pop()
            _ik_push("r_quant")
            # Every load of this row first, kept as raw words (ordered, side-effecting loads: the compiler may neither
            # sink them back to their uses nor behind the conversions and math, which are side-effecting inline asm
            # too): one L2 round trip in total instead of one per pass. Shared expert input: 768 outputs, 8 per
            # thread (gate, up).
            j0 = t * 8
            graw = []
            uraw = []
            for h in cutlass.range_constexpr(2):
                graw.append(ptx_ld_global_v4_b32(f_base + (j0 + 4 * h) * 4))
                uraw.append(ptx_ld_global_v4_b32(f_base + (GU // 2 + j0 + 4 * h) * 4))
            # latent row -> MXFP8: 112 groups of 32, 4 threads x 8 elements per group, 24 groups per pass (pass 4: the
            # threads t >= 64 (warp 3) re-load group 111, compute and store nothing)
            lraw = []
            for r in cutlass.range_constexpr(5):
                gc = r * 24 + (t >> 2)
                if cutlass.const_expr(r == 4):
                    if gc >= LAT // 32:
                        gc = Int32(LAT // 32 - 1)
                for h in cutlass.range_constexpr(2):
                    lraw.append(ptx_ld_global_v4_b32(f_base + (OFF_LAT + gc * 32 + (t & 3) * 8) * 4 + 16 * h))
            _ik_push("q_ld")
            gv = []
            uv = []
            for h in cutlass.range_constexpr(2):
                for q in cutlass.range_constexpr(4):
                    gv.append(ptx_f32_from_bits(graw[h][q]))
                    uv.append(ptx_f32_from_bits(uraw[h][q]))
            _ik_pop()  # q_ld
            _ik_push("q_situ")
            for s in cutlass.range_constexpr(1, self.S):
                for h in cutlass.range_constexpr(2):
                    g4 = ptx_ld_global_nc_v4_b32(f_base + split_stride * s + (j0 + 4 * h) * 4)
                    u4 = ptx_ld_global_nc_v4_b32(f_base + split_stride * s + (GU // 2 + j0 + 4 * h) * 4)
                    for q in cutlass.range_constexpr(4):
                        gv[4 * h + q] = gv[4 * h + q] + ptx_f32_from_bits(g4[q])
                        uv[4 * h + q] = uv[4 * h + q] + ptx_f32_from_bits(u4[q])
            o = []
            for q in cutlass.range_constexpr(8):
                sg = Float32(1.0) / (Float32(1.0) + ptx_ex2((Float32(0.0) - gv[q]) * Float32(LOG2E)))
                gate = Float32(SITU_BETA) * cute.math.tanh(gv[q] * Float32(1.0 / SITU_BETA)) * sg
                up = Float32(SITU_LBETA) * cute.math.tanh(uv[q] * Float32(1.0 / SITU_LBETA))
                o.append(gate * up)
            ptx_st_global_v4_u32(Int64(act_ptr.toint()) + Int64(row) * (GU // 2 * 2) + j0 * 2,
                                 ptx_pack_bf16x2(o[0], o[1]), ptx_pack_bf16x2(o[2], o[3]),
                                 ptx_pack_bf16x2(o[4], o[5]), ptx_pack_bf16x2(o[6], o[7]))
            _ik_pop()  # q_situ
            _ik_push("q_lat")
            for r in cutlass.range_constexpr(5):
                g = r * 24 + (t >> 2)
                if g < LAT // 32:
                    e0 = g * 32 + (t & 3) * 8
                    a = f_base + (OFF_LAT + e0) * 4
                    v = []
                    for h in cutlass.range_constexpr(2):
                        for q in cutlass.range_constexpr(4):
                            v.append(ptx_f32_from_bits(lraw[2 * r + h][q]))
                    for s in cutlass.range_constexpr(1, self.S):
                        for h in cutlass.range_constexpr(2):
                            w4 = ptx_ld_global_nc_v4_b32(a + split_stride * s + 16 * h)
                            for q in cutlass.range_constexpr(4):
                                v[4 * h + q] = v[4 * h + q] + ptx_f32_from_bits(w4[q])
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
                    w0 = ptx_e4m3x2_from_f32(v[0] * qs, v[1] * qs) | (ptx_e4m3x2_from_f32(v[2] * qs, v[3] * qs) << 16)
                    w1 = ptx_e4m3x2_from_f32(v[4] * qs, v[5] * qs) | (ptx_e4m3x2_from_f32(v[6] * qs, v[7] * qs) << 16)
                    ptx_st_shared_v2_b32(qrow_base + e0, w0, w1)
                    if (t & 3) == 0:
                        qsf[g] = cutlass.Uint8(ex)
            if cutlass.const_expr(BULK_COPY):
                ptx_fence_proxy_async_shared()     # the row is read by the bulk copies (async proxy)
            if cutlass.const_expr(ATOMIC_FIN):
                # this row's latent partial starts as exact zeros: the expert kernels add their weighted rows into it
                lat_row = Int64(lat_ptr.toint()) + Int64(row) * (LAT * 2)
                for c in cutlass.range_constexpr((LAT * 2 // 16 + 95) // 96):
                    cz = c * 96 + t
                    if cz < LAT * 2 // 16:
                        ptx_st_global_v4_u32(lat_row + cz * 16, Int32(0), Int32(0), Int32(0), Int32(0))
            _ik_pop()  # q_lat
            _ik_pop()  # r_quant
            if cutlass.const_expr(PROBE):
                if t == 0:
                    ptx_st_global_u64(probe + 64, ptx_globaltimer())

        _ik_push("r_bar")
        cute.arch.barrier()
        _ik_pop()
        if cutlass.const_expr(PROBE):
            if tid == 0:
                ptx_st_global_u64(probe + 72, ptx_globaltimer())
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
            qsf_base = Int32(storage.qsf.data_ptr().toint())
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
            cute.arch.barrier()
            if tid == 0:
                ptx_st_global_u64(probe + 16, ptx_globaltimer())

