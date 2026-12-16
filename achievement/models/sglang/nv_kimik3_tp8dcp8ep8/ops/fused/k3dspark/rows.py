"""Row-wise kernels of the draft round (CuTe DSL, raw pointers, inline PTX): one CTA per token row.

All take Int64 device addresses and Int32 scalars (a dummy GPU tensor first, for the TVM-FFI environment stream),
use programmatic dependent launch (they wait on the previous grid before touching its outputs and release their
dependents right after), issue every global load of a thread before consuming any (the loads of a row overlap
instead of serializing their round trips), and reproduce SGLang's rounding points:

  EmbedNorm    x0 = the embedding row of each id, gathered from its owner rank's shard over NVLink (the baseline's
               masked local gather + all-reduce: the same row, bit for bit); h = bf16(x0 * rstd * w)  (rmsnorm)
  AddNorm      (the unfused fallback) waits for an all-reduce's flag, then FlashInfer's fused_add_rmsnorm:
               x = f32(sum) + f32(residual), residual = bf16(x), h = bf16(x * rsqrt(mean(x^2) + eps) * w)
  CastPublish  a split-K f32 sum -> bf16 (F.linear's rounding) into this rank's column block of the fc gather
               buffer, re-zeroes the sum, the last CTA bumps the all-gather flag
  GatherNorm   waits for the eight column blocks, hidden_norm over the full row -> ctx (bf16)
  InjectWrite  the injection's kv sum (f32 [rows, 1280], re-zeroed) -> per layer: k = rope(bf16(k_norm(bf16(k))))
               -> e4m3 into the pool at the request's verify slots (the first commit_lens rows), v = e4m3(bf16(v))
  QKPrep       the block rows' qkv sum (f32 [rows, 768], re-zeroed) -> q / k RMSNorm + rope in bf16, Q -> e4m3
               [rows, 8, 64], this layer's K / V -> e4m3 into the pool at cache_loc
  SiluMul      the gate_up sum (f32 [rows, 3584], re-zeroed) -> bf16(silu(bf16(g)) * bf16(u))  [rows, 1792]
"""
from __future__ import annotations

import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32, Int64

from . import ptx
from .comm import WORLD, wait_flag, last_cta_signal

HIDDEN = 7168
EPS = 1e-5
LOG2E = 1.4426950408889634
VOCAB_LOCAL = 20480
ZERO4 = (Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0))


def _bf16x2_f32(w):
    return ptx.bf16_lo(w), ptx.bf16_hi(w)


@cute.jit
def _block_sum(v: Float32, red: Int32, nwarps: cutlass.Constexpr[int]) -> Float32:
    """Sum of v over the CTA (nwarps warps); every thread gets the result. ``red`` is shared scratch (nwarps f32)."""
    tidx, _, _ = cute.arch.thread_idx()
    v = ptx.warp_sum(v)
    if tidx % 32 == 0:
        ptx.sts_f32(red + (tidx // 32) * 4, v)
    cute.arch.barrier()
    s = Float32(0.0)
    for w in cutlass.range_constexpr(nwarps):
        s = s + ptx.lds_f32(red + w * 4)
    return s


@cute.jit
def _load_row_words(base: Int64, tidx: Int32, nthreads: cutlass.Constexpr[int], nchunks: cutlass.Constexpr[int]):
    """The 16-byte chunks c = tidx + k nthreads (k < nchunks) of a bf16 row at ``base``: all loads issued first."""
    ws = []
    for k in cutlass.range_constexpr(nchunks):
        ws.append(ptx.ld_v4_b32(base + Int64(tidx + k * nthreads) * 16))
    return ws


@cute.jit
def _norm_store(xs, ws, rstd: Float32, dst: Int64, tidx: Int32, nthreads: cutlass.Constexpr[int]):
    """xs: per chunk 4 (f32, f32) pairs; ws: per chunk 4 bf16x2 weight words: dst chunk = bf16(x * rstd * w)."""
    for k in cutlass.range_constexpr(len(xs)):
        outs = []
        for e in cutlass.range_constexpr(4):
            x0, x1 = xs[k][e]
            w0, w1 = _bf16x2_f32(ws[k][e])
            outs.append(ptx.pack_bf16x2(x0 * rstd * w0, x1 * rstd * w1))
        ptx.st_v4_b32(dst + Int64(tidx + k * nthreads) * 16, outs[0], outs[1], outs[2], outs[3])


class EmbedNorm:
    threads = 128

    @cute.jit
    def __call__(self, dummy: cute.Tensor, ids: Int64, ptrs: Int64, w: Int64, x0: Int64, h: Int64, rows: Int32,
                 stream):
        self.kernel(ids, ptrs, w, x0, h).launch(grid=[rows, 1, 1], block=[self.threads, 1, 1], stream=stream,
                                               use_pdl=True)

    @cute.kernel
    def kernel(self, ids: Int64, ptrs: Int64, w: Int64, x0: Int64, h: Int64):
        tidx, _, _ = cute.arch.thread_idx()
        row, _, _ = cute.arch.block_idx()
        smem = cutlass.utils.SmemAllocator()
        red = smem.allocate_array(Float32, 4, byte_alignment=16).toint()
        # inputs no earlier kernel of the round writes: the norm weight and the ids (the harness refills them before
        # the graph replay, never inside a call)
        ws = _load_row_words(w, tidx, self.threads, 7)
        tok = ptx.ld_b64(ids + Int64(row) * 8)
        owner = Int32(tok // Int64(VOCAB_LOCAL))
        local = tok - Int64(owner) * Int64(VOCAB_LOCAL)
        src = ptx.ld_b64(ptrs + Int64(owner) * 8) + local * Int64(HIDDEN * 2)
        cute.arch.griddepcontrol_wait()
        cute.arch.griddepcontrol_launch_dependents()
        vals = _load_row_words(src, tidx, self.threads, 7)
        xs = []
        ss = Float32(0.0)
        for k in cutlass.range_constexpr(7):
            ww = vals[k]
            ptx.st_v4_b32(x0 + Int64(row) * (HIDDEN * 2) + Int64(tidx + k * self.threads) * 16, ww[0], ww[1], ww[2],
                          ww[3])
            pairs = []
            for e in cutlass.range_constexpr(4):
                a, b = _bf16x2_f32(ww[e])
                ss = ss + a * a
                ss = ss + b * b
                pairs.append((a, b))
            xs.append(pairs)
        ss = _block_sum(ss, red, 4)
        rstd = ptx.rsqrt(ss / Float32(HIDDEN) + Float32(EPS))
        _norm_store(xs, ws, rstd, h + Int64(row) * (HIDDEN * 2), tidx, self.threads)


class AddNorm:
    """residual = bf16(f32(sum) + f32(residual)); h = bf16(x * rstd * w) (x the f32 sum), after the flag wait."""
    threads = 128

    @cute.jit
    def __call__(self, dummy: cute.Tensor, flag: Int64, epoch_ptr: Int64, sum_: Int64, res: Int64, w: Int64,
                 h: Int64, rows: Int32, stream):
        self.kernel(flag, epoch_ptr, sum_, res, w, h).launch(grid=[rows, 1, 1], block=[self.threads, 1, 1],
                                                            stream=stream, use_pdl=True)

    @cute.kernel
    def kernel(self, flag: Int64, epoch_ptr: Int64, sum_: Int64, res: Int64, w: Int64, h: Int64):
        tidx, _, _ = cute.arch.thread_idx()
        row, _, _ = cute.arch.block_idx()
        smem = cutlass.utils.SmemAllocator()
        red = smem.allocate_array(Float32, 4, byte_alignment=16).toint()
        ws = _load_row_words(w, tidx, self.threads, 7)
        cute.arch.griddepcontrol_wait()
        cute.arch.griddepcontrol_launch_dependents()
        if tidx == 0:
            epoch = ptx.ld_b32(epoch_ptr)
            wait_flag(flag, (epoch + 1) * WORLD)
        cute.arch.barrier()
        rbase = res + Int64(row) * (HIDDEN * 2)
        svals = _load_row_words(sum_ + Int64(row) * (HIDDEN * 2), tidx, self.threads, 7)
        rvals = _load_row_words(rbase, tidx, self.threads, 7)
        xs = []
        ss = Float32(0.0)
        for k in cutlass.range_constexpr(7):
            pairs = []
            outs = []
            for e in cutlass.range_constexpr(4):
                s0, s1 = _bf16x2_f32(svals[k][e])
                r0, r1 = _bf16x2_f32(rvals[k][e])
                x0 = s0 + r0
                x1 = s1 + r1
                ss = ss + x0 * x0
                ss = ss + x1 * x1
                pairs.append((x0, x1))
                outs.append(ptx.pack_bf16x2(x0, x1))
            ptx.st_v4_b32(rbase + Int64(tidx + k * self.threads) * 16, outs[0], outs[1], outs[2], outs[3])
            xs.append(pairs)
        ss = _block_sum(ss, red, 4)
        rstd = ptx.rsqrt(ss / Float32(HIDDEN) + Float32(EPS))
        _norm_store(xs, ws, rstd, h + Int64(row) * (HIDDEN * 2), tidx, self.threads)


def _sum_slices(base: Int64, sstride: Int64, nsplit: int, order: str, nvec: int = 2):
    """Plain-Python trace helper: the ``4 * nvec`` f32 of a row chunk summed over ``nsplit`` partial-sum slices
    (``sstride`` bytes apart) in ``order`` ("asc": slice 0 + 1 + ..., "desc": the last first, "tree": pairwise).
    nsplit == 1: the plain load, and the buffer is re-zeroed (the TMA reduce-add path)."""
    n = 4 * nvec
    if nsplit == 1:
        vals = []
        for j in range(nvec):
            vals += list(ptx.ld_v4_f32(base + j * 16))
        for j in range(nvec):
            ptx.st_v4_f32(base + j * 16, *ZERO4)
        return vals
    parts = []
    for k in range(nsplit):
        vals = []
        for j in range(nvec):
            vals += list(ptx.ld_v4_f32(base + Int64(k) * sstride + j * 16))
        parts.append(vals)
    if order == "desc":
        parts = parts[::-1]
    if order == "tree":
        while len(parts) > 1:
            nxt = []
            for i in range(0, len(parts), 2):
                if i + 1 < len(parts):
                    nxt.append([parts[i][e] + parts[i + 1][e] for e in range(n)])
                else:
                    nxt.append(parts[i])
            parts = nxt
        return parts[0]
    acc = parts[0]
    for k in range(1, len(parts)):
        acc = [acc[e] + parts[k][e] for e in range(n)]
    return acc


class CastPublish:
    """src f32 [nsplit, rows, 896] partial sums (slices sstride bytes apart; nsplit == 1: one re-zeroed buffer)
    -> bf16 into dst[row, col0 + 896) (row stride ld elements); the last CTA bumps the flag."""
    threads = 112

    def __init__(self, nsplit: int = 1, order: str = "asc"):
        self.nsplit = nsplit
        self.order = order

    @cute.jit
    def __call__(self, dummy: cute.Tensor, src: Int64, dst: Int64, col0: Int32, ld: Int32, counter: Int64,
                 flag_mc: Int64, sstride: Int32, rows: Int32, stream):
        self.kernel(src, dst, col0, ld, counter, flag_mc, sstride, rows).launch(
            grid=[rows, 1, 1], block=[self.threads, 1, 1], stream=stream, use_pdl=True)

    @cute.kernel
    def kernel(self, src: Int64, dst: Int64, col0: Int32, ld: Int32, counter: Int64, flag_mc: Int64, sstride: Int32,
               rows: Int32):
        tidx, _, _ = cute.arch.thread_idx()
        row, _, _ = cute.arch.block_idx()
        cute.arch.griddepcontrol_wait()
        cute.arch.griddepcontrol_launch_dependents()
        sbase = src + (Int64(row) * 896 + Int64(tidx) * 8) * 4
        v = _sum_slices(sbase, Int64(sstride) * 4, self.nsplit, self.order, 2)
        a = v[0:4]
        b = v[4:8]
        d = dst + (Int64(row) * Int64(ld) + Int64(col0) + Int64(tidx) * 8) * 2
        ptx.st_v4_b32(d, ptx.pack_bf16x2(a[0], a[1]), ptx.pack_bf16x2(a[2], a[3]), ptx.pack_bf16x2(b[0], b[1]),
                      ptx.pack_bf16x2(b[2], b[3]))
        cute.arch.barrier()
        if tidx == 0:
            last_cta_signal(counter, rows, flag_mc)


class GatherNorm:
    """ctx[row] = bf16(x * rstd * w) over the row gathered from the eight ranks' column blocks (896 each)."""
    threads = 128

    @cute.jit
    def __call__(self, dummy: cute.Tensor, flag: Int64, epoch_ptr: Int64, ptrs: Int64, w: Int64, out: Int64,
                 rows: Int32, stream):
        self.kernel(flag, epoch_ptr, ptrs, w, out).launch(grid=[rows, 1, 1], block=[self.threads, 1, 1], stream=stream,
                                                         use_pdl=True)

    @cute.kernel
    def kernel(self, flag: Int64, epoch_ptr: Int64, ptrs: Int64, w: Int64, out: Int64):
        tidx, _, _ = cute.arch.thread_idx()
        row, _, _ = cute.arch.block_idx()
        smem = cutlass.utils.SmemAllocator()
        red = smem.allocate_array(Float32, 4, byte_alignment=16).toint()
        ws = _load_row_words(w, tidx, self.threads, 7)
        bases = []
        for k in cutlass.range_constexpr(7):
            c = tidx + k * self.threads
            bases.append(ptx.ld_b64(ptrs + Int64(c // 112) * 8) + Int64(row) * (HIDDEN * 2) + Int64(c) * 16)
        cute.arch.griddepcontrol_wait()
        cute.arch.griddepcontrol_launch_dependents()
        if tidx == 0:
            epoch = ptx.ld_b32(epoch_ptr)
            wait_flag(flag, (epoch + 1) * WORLD)
        cute.arch.barrier()
        vals = []
        for k in cutlass.range_constexpr(7):
            vals.append(ptx.ld_v4_b32(bases[k]))
        xs = []
        ss = Float32(0.0)
        for k in cutlass.range_constexpr(7):
            pairs = []
            for e in cutlass.range_constexpr(4):
                a, b = _bf16x2_f32(vals[k][e])
                ss = ss + a * a
                ss = ss + b * b
                pairs.append((a, b))
            xs.append(pairs)
        ss = _block_sum(ss, red, 4)
        rstd = ptx.rsqrt(ss / Float32(HIDDEN) + Float32(EPS))
        _norm_store(xs, ws, rstd, out + Int64(row) * (HIDDEN * 2), tidx, self.threads)


@cute.jit
def _head_norm_rope(x, wn, cs, sn, q: Int32):
    """x: 4 f32 (dims 4q..4q+3 of a 64-wide head, already bf16-rounded), wn: 4 f32 norm weights, cs / sn: the 4
    cos / sin table values of the pairs; the 16 lanes q = 0..15 of a half-warp hold the head. Returns the 4 roped
    values (bf16-rounded) after RMSNorm."""
    ss = x[0] * x[0] + x[1] * x[1] + x[2] * x[2] + x[3] * x[3]
    for m in (8, 4, 2, 1):
        ss = ss + ptx.shfl_xor_f32(ss, Int32(m))
    inv = ptx.rsqrt(ss / Float32(64.0) + Float32(EPS))
    y = [ptx.round_bf16(x[e] * inv * wn[e]) for e in range(4)]
    z = [ptx.shfl_xor_f32(y[e], Int32(8)) for e in range(4)]       # the partner half of the head (dims +- 32)
    out = []
    lo = q < 8
    for e in cutlass.range_constexpr(4):
        o_lo = y[e] * cs[e] - z[e] * sn[e]        # dims < 32: x1 cos - x2 sin
        o_hi = y[e] * cs[e] + z[e] * sn[e]        # dims >= 32: x2 cos + x1 sin
        out.append(ptx.round_bf16(o_lo if lo else o_hi))
    return out


@cute.jit
def _rope_table(table: Int64, p: Int64, q: Int32):
    """The cos / sin values of pairs j = (4q .. 4q + 3) mod 32 at position p (the table row: cos[32] | sin[32])."""
    trow = table + p * 256
    j = (q % 8) * 4
    cs = ptx.ld_v4_f32(trow + Int64(j) * 4)
    sn = ptx.ld_v4_f32(trow + 128 + Int64(j) * 4)
    return cs, sn


def _e4m3x4(v):
    return ptx.f32x2_to_e4m3x2(v[0], v[1]) | (ptx.f32x2_to_e4m3x2(v[2], v[3]) << 16)


@cute.jit
def _sel5(i: Int32, a0: Int64, a1: Int64, a2: Int64, a3: Int64, a4: Int64):
    r = a0
    r = a1 if i == 1 else r
    r = a2 if i == 2 else r
    r = a3 if i == 3 else r
    r = a4 if i == 4 else r
    return r


class InjectWrite:
    """See the module docstring. k0..k4 / v0..v4: the five layers' k_cache / v_cache base addresses. kv: f32
    [nsplit, rows, 1280] partial sums (slices sstride elements apart; nsplit == 1: one re-zeroed buffer)."""
    threads = 160

    def __init__(self, nsplit: int = 1, order: str = "asc"):
        self.nsplit = nsplit
        self.order = order

    @cute.jit
    def __call__(self, dummy: cute.Tensor, kv: Int64, loc2d: Int64, commit: Int64, pos: Int64, knorm: Int64,
                 table: Int64, k0: Int64, k1: Int64, k2: Int64, k3: Int64, k4: Int64, v0: Int64, v1: Int64,
                 v2: Int64, v3: Int64, v4: Int64, sstride: Int32, rows: Int32, stream):
        self.kernel(kv, loc2d, commit, pos, knorm, table, k0, k1, k2, k3, k4, v0, v1, v2, v3, v4, sstride).launch(
            grid=[rows, 1, 1], block=[self.threads, 1, 1], stream=stream, use_pdl=True)

    @cute.kernel
    def kernel(self, kv: Int64, loc2d: Int64, commit: Int64, pos: Int64, knorm: Int64, table: Int64, k0: Int64,
               k1: Int64, k2: Int64, k3: Int64, k4: Int64, v0: Int64, v1: Int64, v2: Int64, v3: Int64, v4: Int64,
               sstride: Int32):
        tidx, _, _ = cute.arch.thread_idx()
        row, _, _ = cute.arch.block_idx()
        lane = tidx % 32
        layer = tidx // 32
        h = lane // 16
        q = lane % 16
        b = row // 8
        j = row % 8
        # inputs of the call that no earlier kernel writes: before the PDL wait
        wn = ptx.ld_v4_f32(knorm + Int64(layer * 64 + q * 4) * 4)
        kc = _sel5(layer, k0, k1, k2, k3, k4)
        vc = _sel5(layer, v0, v1, v2, v3, v4)
        cl = ptx.ld_b32(commit + Int64(b) * 4)
        slot = ptx.ld_b64(loc2d + Int64(b * 8 + j) * 8)
        p = ptx.ld_b64(pos + Int64(row) * 8)
        cs, sn = _rope_table(table, p, q)
        cute.arch.griddepcontrol_wait()
        cute.arch.griddepcontrol_launch_dependents()
        kbase = kv + (Int64(row) * 1280 + Int64(layer * 256 + h * 64 + q * 4)) * 4
        vbase = kbase + 128 * 4
        kr = _sum_slices(kbase, Int64(sstride) * 4, self.nsplit, self.order, 1)
        vr = _sum_slices(vbase, Int64(sstride) * 4, self.nsplit, self.order, 1)
        x = [ptx.round_bf16(kr[e]) for e in range(4)]
        o = _head_norm_rope(x, wn, cs, sn, q)
        if j < cl:
            dst = slot * 128 + Int64(h * 64 + q * 4)
            ptx.st_b32(kc + dst, _e4m3x4(o))
            v = [ptx.round_bf16(vr[e]) for e in range(4)]
            ptx.st_b32(vc + dst, _e4m3x4(v))


class QKPrep:
    """See the module docstring. Warps 0-4: heads (2w, 2w+1) of the 10 (8 q + 2 k); warp 5: V (2 heads). qkv: f32
    [nsplit, rows, 768] partial sums (slices sstride elements apart; nsplit == 1: one re-zeroed buffer)."""
    threads = 192

    def __init__(self, nsplit: int = 1, order: str = "asc"):
        self.nsplit = nsplit
        self.order = order

    @cute.jit
    def __call__(self, dummy: cute.Tensor, qkv: Int64, pos: Int64, qn: Int64, kn: Int64, table: Int64, loc: Int64,
                 kc: Int64, vc: Int64, q8: Int64, sstride: Int32, rows: Int32, stream):
        self.kernel(qkv, pos, qn, kn, table, loc, kc, vc, q8, sstride).launch(
            grid=[rows, 1, 1], block=[self.threads, 1, 1], stream=stream, use_pdl=True)

    @cute.kernel
    def kernel(self, qkv: Int64, pos: Int64, qn: Int64, kn: Int64, table: Int64, loc: Int64, kc: Int64, vc: Int64,
               q8: Int64, sstride: Int32):
        tidx, _, _ = cute.arch.thread_idx()
        row, _, _ = cute.arch.block_idx()
        lane = tidx % 32
        warp = tidx // 32
        q = lane % 16
        head = warp * 2 + lane // 16          # 0..9 for warps 0-4
        is_k = head >= 8
        wsrc = kn if is_k else qn
        ww = ptx.ld_v2_b32(wsrc + Int64(q * 4) * 2)
        wn = [ptx.bf16_lo(ww[0]), ptx.bf16_hi(ww[0]), ptx.bf16_lo(ww[1]), ptx.bf16_hi(ww[1])]
        p = ptx.ld_b64(pos + Int64(row) * 8)
        slot = ptx.ld_b64(loc + Int64(row) * 8)
        cs, sn = _rope_table(table, p, q)
        cute.arch.griddepcontrol_wait()
        cute.arch.griddepcontrol_launch_dependents()
        rbase = qkv + Int64(row) * (768 * 4)
        if warp < 5:
            base = rbase + Int64(head * 64 + q * 4) * 4
            r = _sum_slices(base, Int64(sstride) * 4, self.nsplit, self.order, 1)
            x = [ptx.round_bf16(r[e]) for e in range(4)]
            o = _head_norm_rope(x, wn, cs, sn, q)
            packed = _e4m3x4(o)
            if is_k:
                ptx.st_b32(kc + slot * 128 + Int64((head - 8) * 64 + q * 4), packed)
            else:
                ptx.st_b32(q8 + Int64(row) * 512 + Int64(head * 64 + q * 4), packed)
        else:
            vh = lane // 16
            base = rbase + Int64(640 + vh * 64 + q * 4) * 4
            r = _sum_slices(base, Int64(sstride) * 4, self.nsplit, self.order, 1)
            v = [ptx.round_bf16(r[e]) for e in range(4)]
            ptx.st_b32(vc + slot * 128 + Int64(vh * 64 + q * 4), _e4m3x4(v))


class SiluMul:
    """act = silu(bf16(g)) * bf16(u) over gu: f32 [nsplit, rows, 3584] partial sums (slices sstride elements apart;
    nsplit == 1: one re-zeroed buffer)."""
    threads = 224

    def __init__(self, nsplit: int = 1, order: str = "asc"):
        self.nsplit = nsplit
        self.order = order

    @cute.jit
    def __call__(self, dummy: cute.Tensor, gu: Int64, act: Int64, sstride: Int32, rows: Int32, stream):
        self.kernel(gu, act, sstride).launch(grid=[rows, 1, 1], block=[self.threads, 1, 1], stream=stream,
                                             use_pdl=True)

    @cute.kernel
    def kernel(self, gu: Int64, act: Int64, sstride: Int32):
        tidx, _, _ = cute.arch.thread_idx()
        row, _, _ = cute.arch.block_idx()
        cute.arch.griddepcontrol_wait()
        cute.arch.griddepcontrol_launch_dependents()
        rbase = gu + Int64(row) * (3584 * 4)
        gs = []
        us = []
        for k in cutlass.range_constexpr(2):
            e = (tidx + k * self.threads) * 4
            gs.append(_sum_slices(rbase + Int64(e) * 4, Int64(sstride) * 4, self.nsplit, self.order, 1))
            us.append(_sum_slices(rbase + Int64(1792 + e) * 4, Int64(sstride) * 4, self.nsplit, self.order, 1))
        for k in cutlass.range_constexpr(2):
            e = (tidx + k * self.threads) * 4
            outs = []
            for i in cutlass.range_constexpr(4):
                gg = ptx.round_bf16(gs[k][i])
                uu = ptx.round_bf16(us[k][i])
                sig = ptx.rcp(Float32(1.0) + ptx.ex2(-gg * Float32(LOG2E)))
                outs.append(gg * sig * uu)
            ptx.st_v2_b32(act + (Int64(row) * 1792 + Int64(e)) * 2, ptx.pack_bf16x2(outs[0], outs[1]),
                          ptx.pack_bf16x2(outs[2], outs[3]))
