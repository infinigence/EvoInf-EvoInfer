"""The NextN layer's full-indexer attention block for multi-request paged batches (this rank's 8 heads at TP8).

    run(st, layer, cos_sin, eps, scale, pre, positions, out_cache_loc, seq_lens, block_table, attended, selection)

Launch chain (all PDL, CUDA-graph capturable, every launch recomputes from its live inputs):
  1 gemm_qkv   u[:, :2624] = pre @ [q_a | kv_a]^T     (tcgen05 BF16, cluster split-K: each GEMM in the reference's
  1 gemm_wk    u[:, 2624:] = pre @ [wk | gates]^T      accumulation structure, SPLITS)
  2 front      q/kv latent RMSNorms, k rope, MLA KV row at its slot, index key (LN + rope + FP8) at its slot,
               zeroes the rows' selection state
  3 gemm_qb    v[:, :2048] = q_lat @ q_b^T  (+ MLA query rope in its reduction stores)
  3 gemm_wqb   q_lat @ wq_b^T -> index query FP8 / gates in its reduction stores
  6 score      FP8 index scores of every row against its own request's paged prefix (tcgen05, persistent) + histograms
  7 collect    level-0 radix cut: emit / candidate lists                            (no co-residency)
  8 finish     per row: the exact rest of the top-2048, short rows' identity selection, as slots (+ w_kc GEMM CTAs)
  9 mla        sparse MLA over the selected slots (per row below UNION_MIN_B requests, else per request union)
 10 gemm_vc    o_in[h] = compp[h] @ w_vc[h]
 11 gemm_o     attended = o_in @ o_proj^T
"""
from __future__ import annotations

import os

import torch  # noqa: E402

from cutlass import BFloat16, Float8E4M3FN, Float16, Float32, Int32, Int64, Uint16  # noqa: E402

from . import common  # noqa: E402
from . import front  # noqa: E402
from . import gemm  # noqa: E402
from . import mla  # noqa: E402
from . import mla_union  # noqa: E402
from . import scores  # noqa: E402
from . import topk  # noqa: E402

FP8 = torch.float8_e4m3fn
TOPK = 2048
MLA_SPLIT = 128
SPLIT_WK = {4: -5, 5: -5, 16: -5, 20: 3, 32: -5, 40: 3, 48: 3, 50: 3, 60: 3, 64: 4, 80: 3, 96: 3, 100: 2, 120: 2}
SPLITS = {
    "qkv": lambda M: 4 if M <= 16 else 1,
    "wk": lambda M: SPLIT_WK.get(M, 3),
    "q_b": lambda M: 4 if M <= 16 else 1,
    "wq_b": lambda M: 1,
    "o": lambda M: 1,
    "vc": lambda M: 1,
}
UNION_MIN_B = int(os.environ.get("ATTN_UNION_MIN_B", "1000"))   # mtp: per-row MLA (F16 P) for every B
UNION_PF = int(os.environ.get("ATTN_UNION_PF", "0"))    # the union MLA L2-prefetches each new union row at insert
UNION_DIAG = int(os.environ.get("ATTN_UNION_DIAG", "0"))    # DIAGNOSTIC (wrong output): mla_union.MlaUnion(diag=)
# the index query / gates / MLA query rope are written by the Q-B / wq_b GEMMs' reduction stores (front.PrepEpi), the
# w_kc GEMM runs as extra CTAs of the finish launch (inputs >= 2 grids back; the MLA loads its query after its wait)
PREP_EPI = 1
COL_S = int(os.environ.get("ATTN_COL_S", "3"))          # the collect's bulk-copy ring depth per warp
WTILED = int(os.environ.get("ATTN_WTILED", "1"))
MLA_KIND = os.environ.get("ATTN_MLA_KIND", "")      # '' / 'group' (mla.MlaGroup) or 'emul' (mla.MlaEmul)
NPAD16 = int(os.environ.get("ATTN_NPAD16", "1"))    # GEMM row padding to multiples of 16 (else powers of 2)
MAXSTG = int(os.environ.get("ATTN_GEMM_MAXSTG", "12"))   # the GEMMs' pipeline stage cap
COL_DIAG = int(os.environ.get("ATTN_COL_DIAG", "0"))    # DIAGNOSTIC (wrong output): topk.CollectKernel(diag=)

_LAYERS = {}          # i -> per-layer prepared tensors
_KERNELS = {}         # compiled kernels by key
_SCRATCH = {}         # name -> tensor (grown, never freed while referenced by graphs)
_GRAVE = []
_OUT = {}             # (i, M) -> (attended, selection)
_DEV = {}


def _bucket(M):
    """The GEMMs' padded row count (MMA N, B tile rows): the next multiple of 16 (NPAD16), else the next power of 2."""
    if M > 128:
        raise ValueError(f"M = {M} > 128 is not supported")
    if NPAD16:
        return max(16, (M + 15) // 16 * 16)
    for b in (16, 32, 64, 128):
        if M <= b:
            return b


def _scratch(name, numel, dtype, dev, zero=False):
    t = _SCRATCH.get(name)
    if t is None or t.numel() < numel or t.dtype != dtype:
        if t is not None:
            _GRAVE.append(t)
        t = (torch.zeros if zero else torch.empty)(max(numel, 1), dtype=dtype, device=dev)
        _SCRATCH[name] = t
    return t[:numel]


# one-chain GEMMs (ksplit 1) at M > MGROUP_MIN run as token groups of MGROUP rows (gemm.GemmSwapAB(mgroup=True)):
# ceil(M / MGROUP) CTAs per weight tile
MGROUP_MIN = int(os.environ.get("ATTN_MGROUP_MIN", "16"))
MGROUP = int(os.environ.get("ATTN_MGROUP", "32"))


def _gemm(name, N, K, ld_x, kx, ld_y, npad, ksplit, group_tiles=0, group_kb=0, pf_bytes=(0, 0), pf_rest=False, M=0,
          b_prewait=False):
    ceil = ksplit < 0
    ksplit = abs(ksplit)
    push = 0 if (ksplit >= 6 and npad >= 96) else 2
    mg = M > MGROUP_MIN and not any(pf_bytes)
    if mg and ksplit > 1:
        push = 0                                        # (token groups with a split: the pull-form reduction)
    if mg:
        npad = MGROUP
    key = ("gemm", name, npad, ksplit, pf_bytes, pf_rest, push, WTILED, MAXSTG, mg, b_prewait, ceil)
    fn = _KERNELS.get(key)
    if fn is None:
        g = gemm.GemmSwapAB(N, K, ld_x, kx, ld_y, npad, ksplit, group_tiles, group_kb, pf_bytes=pf_bytes,
                            pf_rest=pf_rest, push=push, wtiled=bool(WTILED), max_stages=MAXSTG, mgroup=mg,
                            b_prewait=b_prewait, split_ceil=ceil)
        if any(pf_bytes):
            fn = common.compile_fn(g.call_pf, common.flat(BFloat16), common.flat(BFloat16), common.flat(BFloat16),
                                   common.flat(BFloat16), common.flat(BFloat16), Int32(1))
        else:
            fn = common.compile_fn(g, common.flat(BFloat16), common.flat(BFloat16), common.flat(BFloat16), Int32(1))
        _KERNELS[key] = fn
    return fn


def _kernel(key, factory, *fakes):
    fn = _KERNELS.get(key)
    if fn is None:
        fn = common.compile_fn(factory(), *fakes)
        _KERNELS[key] = fn
    return fn


class LayerPack:
    """The layer's attention weights re-laid out once (prepare)."""

    def __init__(self, layer):
        ix = layer.indexer
        self.w_qkv = layer.qkv.weight.contiguous()                                            # [2624, 6144]
        self.w_wk = ix.wk_weights.to(torch.bfloat16).contiguous()                              # [160, 6144]
        self.w_qb = layer.q_b.weight.contiguous()                                              # [2048, 2048]
        self.w_wqb = ix.wq_b.weight.contiguous()                                               # [4096, 2048]
        self.w_kc = layer.w_kc.transpose(1, 2).contiguous().view(-1, layer.w_kc.shape[1])      # [8 * 512, 192]
        self.w_vc = layer.w_vc.transpose(1, 2).contiguous().view(-1, layer.w_vc.shape[1])      # [8 * 256, 512]
        self.w_o = layer.o_proj.weight.contiguous()
        self.nw = torch.cat((layer.q_norm.float(), layer.k_norm.float())).contiguous()
        self.lnw = ix.k_norm_w.float().contiguous()
        self.lnb = ix.k_norm_b.float().contiguous()
        self.ln_eps = float(ix.ln_eps)
        self.gate_scale = float(ix.gate_scale)
        assert self.w_qkv.shape == (front.U_IK, 6144) and self.w_wk.shape == (front.U_WIDTH - front.U_IK, 6144)
        assert self.w_qb.shape == (2048, 2048) and self.w_wqb.shape == (4096, 2048)
        assert self.w_kc.shape == (4096, 192) and self.w_vc.shape == (2048, 512) and self.w_o.shape == (6144, 2048)
        if WTILED:
            for name in ("w_qkv", "w_wk", "w_qb", "w_wqb", "w_kc", "w_vc", "w_o"):
                setattr(self, name, gemm.tile_weights(getattr(self, name)))


def setup(dev) -> None:
    _DEV["dev"] = dev
    _DEV["sms"] = torch.cuda.get_device_properties(dev).multi_processor_count


def _plan_kernels(M, B, n, W, ln_eps, gate_scale, eps, scale):
    npad = _bucket(M)
    sms = _DEV["sms"]
    k = {}
    union = B >= UNION_MIN_B and n >= 2
    k["union"] = union
    k["uC"] = min(16, max(1, sms // B))
    k["qkv"] = _gemm("qkv", front.U_IK, 6144, 6144, 6144, front.U_WIDTH, npad, SPLITS["qkv"](M), M=M)
    # wk reads `pre` (2 grids back) and writes columns the qkv GEMM does not touch: it runs concurrently with qkv
    # (b_prewait: its whole body before its PDL wait)
    k["wk"] = _gemm("wk", front.U_WIDTH - front.U_IK, 6144, 6144, 6144, front.U_WIDTH, npad, SPLITS["wk"](M), M=M,
                    b_prewait=True)
    # the Q-B / wq_b CTAs become resident during the front kernel (HBM idle): they L2-prefetch all their weight tiles
    # before the wait (B >= 3: at M = 1 the traffic delays the latency-bound front more than they gain)
    # (wq_b reads q_lat 2 grids back and writes only the index query / gates: concurrent with q_b, b_prewait)
    for nm, N, t0 in (("q_b", 2048, 0), ("wq_b", 4096, 16)):
        ks = SPLITS[nm](M)
        bpw = nm == "wq_b"
        mg = ks == 1 and M > MGROUP_MIN                 # (token groups of MGROUP rows: more CTAs at large M)
        npq = MGROUP if mg else npad
        key = (nm + "prep", npq, ks, B >= 3, gate_scale, union, WTILED, MAXSTG, bpw, mg)
        if key not in _KERNELS:
            g = gemm.GemmSwapAB(N, 2048, 2048, 2048, front.V_WIDTH, npq, ks, pf_rest=(B >= 3 and not bpw), push=2,
                                prep=front.PrepEpi(gate_scale, plain=union), prep_tile0=t0, wtiled=bool(WTILED),
                                max_stages=MAXSTG, b_prewait=bpw, mgroup=mg)
            _KERNELS[key] = common.compile_fn(g.call_prep, common.flat(BFloat16), common.flat(BFloat16),
                                              common.flat(BFloat16), common.flat(Int64, align=8), common.flat(Float32),
                                              common.flat(BFloat16), common.flat(Float8E4M3FN), common.flat(Float32),
                                              common.flat(Float8E4M3FN), Int32(1))
        k[nm] = _KERNELS[key]
    k["vc"] = _gemm("vc", 2048, 512, 4096, 4096, 2048, npad, SPLITS["vc"](M), group_tiles=2, group_kb=8, M=M)
    # B < 3 (no collect prefetch of the O weights): the O CTAs, resident through the short vc GEMM (HBM idle there),
    # L2-prefetch their remaining weight tiles before the wait
    k["o"] = _gemm("o", 6144, 2048, 2048, 2048, 6144, npad, SPLITS["o"](M), pf_rest=(B < 3), M=M)
    k["front"] = _kernel(("front", eps, ln_eps), lambda: front.FrontKernel(eps, ln_eps),
                         common.flat(BFloat16), common.flat(Float32), common.flat(Float32), common.flat(Float32),
                         common.flat(Float32), common.flat(Int64, align=8), common.flat(Int64, align=8),
                         common.flat(BFloat16), common.flat(Float8E4M3FN), common.flat(Float8E4M3FN), common.flat(Float32),
                         common.flat(Int32), Int32(1))
    k["score"] = _kernel(("score", n, sms), lambda: scores.ScoreKernel(n, sms),
                         common.flat(Float8E4M3FN), common.flat(Float32), common.flat(Float8E4M3FN), common.flat(Float32),
                         common.flat(Int32), common.flat(Int32), common.flat(Uint16), common.flat(Int32), Int32(1), Int32(1))
    sel_fakes = (common.flat(Uint16), common.flat(Int32), common.flat(Int32), common.flat(Int32), common.flat(Int32),
                 common.flat(Int32), Int32(1), Int32(1))
    pf_ov = (6144 * 2048 * 2, 2048 * 512 * 2) if B >= 3 else (0, 0)
    # short-row select for B <= 2 (the finish selects rows of <= 10240 keys from their keys, before its PDL wait; the
    # collect only takes longer rows). Not for B >= 3: the collect CTAs fill every SM until they exit, so the finish's
    # short rows cannot overlap it and the candidate path is faster for them there
    short = B <= 2
    key = ("collect", n, sms, pf_ov, short, COL_S, COL_DIAG)
    if key not in _KERNELS:
        ck = topk.CollectKernel(n, sms, pf_bytes=pf_ov, short=short, S=COL_S, diag=COL_DIAG)
        _KERNELS[key] = common.compile_fn(ck.call_pf, *sel_fakes[:6], common.flat(BFloat16), common.flat(BFloat16),
                                          *sel_fakes[6:])
    k["collect"] = _KERNELS[key]
    # every row short (L <= W * 64 <= SHORT; W is the block table's width, a host int): no collect launch, the
    # finish follows the score pass directly
    k["alone"] = short and W * 64 <= topk.SHORT
    key = ("finishkc", n, short, k["alone"], npad, union, WTILED)
    if key not in _KERNELS:
        kc = gemm.GemmSwapAB(4096, 192, front.V_WIDTH, 2048, 4096, npad, 1, group_tiles=4, group_kb=4,
                             fp8_mla=(2 if union else 1), b_prewait=True, epi_chunk=True, wtiled=bool(WTILED))
        fk = topk.FinishKernel(n, short, k["alone"], kc=kc)
        _KERNELS[key] = common.compile_fn(fk.call_kc, *sel_fakes[:6], common.flat(BFloat16), common.flat(BFloat16),
                                          common.flat(Float8E4M3FN), *sel_fakes[6:])
    k["finish"] = _KERNELS[key]
    if union:
        k["mla"] = _kernel(("mla_union", scale, n, k["uC"], UNION_PF, UNION_DIAG, PREP_EPI),
                           lambda: mla_union.MlaUnion(n, k["uC"], scale, pf=bool(UNION_PF), diag=UNION_DIAG,
                                                      q_late=bool(PREP_EPI)),
                           common.flat(Float8E4M3FN), common.flat(Float8E4M3FN), common.flat(Int32),
                           common.flat(BFloat16), common.flat(Int64, align=8), common.flat(Float16),
                           common.flat(Float32), common.flat(Int32), Int32(1))
    else:
        # mtp: the reference's MLA structure; NC = its numCtasPerSeqKv. 'group' (default): one CTA per group of
        # tiles (mla.MlaGroup), 'emul': one CTA per tile with the group's running max over DSMEM (mla.MlaEmul)
        k["nc"] = min(8, max(1, sms // M))
        k["mla_kind"] = MLA_KIND or "group"
        if k["mla_kind"] == "emul":
            k["mla"] = _kernel(("mla_emul", scale, PREP_EPI), lambda: mla.MlaEmul(8, 576, 512, TOPK, scale,
                                                                                q_late=bool(PREP_EPI)),
                               common.flat(Float8E4M3FN), common.flat(Int32), common.flat(Int32),
                               common.flat(Int64, align=8), common.flat(BFloat16), common.flat(Float32),
                               common.flat(Float32), common.flat(Int32), Int32(1), Int32(1))
        else:
            k["mla"] = _kernel(("mla_group", scale, k["nc"]), lambda: mla.MlaGroup(8, 576, 512, TOPK, scale, k["nc"]),
                               common.flat(Float8E4M3FN), common.flat(Int32), common.flat(Int32),
                               common.flat(Int64, align=8), common.flat(BFloat16), Int32(1))
    return k


@torch.inference_mode()
def run(L, layer, cos_sin, eps, scale, pre, positions, out_cache_loc, seq_lens, block_table, attended, selection):
    """L: this layer's LayerPack; attended [M, 6144] BF16 / selection [M, 2048] int32: the caller's output buffers."""
    dev = pre.device
    M, B = pre.shape[0], seq_lens.numel()
    n = M // B
    W = block_table.shape[1]
    assert n * B == M and 1 <= n <= 5 and M <= 128
    k = _plan_kernels(M, B, n, W, L.ln_eps, L.gate_scale, float(eps), float(scale))

    u = _scratch("u", M * front.U_WIDTH, torch.bfloat16, dev)
    ql = _scratch("ql", M * 2048, torch.bfloat16, dev)
    v = _scratch("v", M * front.V_WIDTH, torch.bfloat16, dev)
    iq8 = _scratch("iq8", M * 32 * 128, FP8, dev)
    gates = _scratch("gates", M * 32, torch.float32, dev)
    q8p = _scratch("q8p", M * 8 * 576, FP8, dev)
    keys = _scratch("keys", 2 * M * W * 64, torch.uint16, dev)           # score key halves: high [M, KS] | low
    state = _scratch("state", M * front.STATE_STRIDE, torch.int32, dev)
    cand = _scratch("cand", M * topk.CAPC * 2, torch.int32, dev)
    S = TOPK // MLA_SPLIT
    part = _scratch("mla_part", M * S * 8 * 512, torch.float32, dev)
    stat = _scratch("mla_stat", M * S * 16, torch.float32, dev)
    ctr = _scratch("mla_ctr", 256, torch.int32, dev, zero=True)
    compp = _scratch("compp", M * 8 * 512, torch.bfloat16, dev)
    o_in = _scratch("o_in", M * 2048, torch.bfloat16, dev)

    x = pre.view(-1)
    kv8 = layer.kv.view(-1).view(FP8)
    kv32 = layer.kv.view(-1).view(torch.int32)
    ix8 = layer.indexer.cache.view(-1).view(FP8)
    ixf = layer.indexer.cache.view(-1).view(torch.float32)
    cs = cos_sin.view(-1)
    bt = block_table.view(-1)
    sel = selection.view(-1)

    k["qkv"](L.w_qkv.view(-1), x, u, M)
    k["wk"](L.w_wk.view(-1), x, u[front.U_IK:], M)
    k["front"](u, L.nw, L.lnw, L.lnb, cs, positions, out_cache_loc, ql, kv8, ix8, ixf, state, M)
    k["q_b"](L.w_qb.view(-1), ql, v, positions, cs, u, iq8, gates, q8p, M)
    k["wq_b"](L.w_wqb.view(-1), ql, v, positions, cs, u, iq8, gates, q8p, M)
    k["score"](iq8, gates, ix8, ixf, seq_lens, bt, keys, state, B, W)
    if not k["alone"]:
        k["collect"](keys, state, cand, seq_lens, bt, sel, L.w_o.view(-1), L.w_vc.view(-1), M, W)
    k["finish"](keys, state, cand, seq_lens, bt, sel, L.w_kc.view(-1), v, q8p, M, W)
    if k["union"]:
        G = B * k["uC"]
        ulist = _scratch("u_list", G * n * TOPK, torch.int64, dev)
        upart = _scratch("u_part", G * 8 * n * 512, torch.float16, dev)
        ustat = _scratch("u_stat", G * 8 * n * 2, torch.float32, dev)
        k["mla"](q8p, kv8, sel, compp, ulist, upart, ustat, ctr, B)
    elif k["mla_kind"] == "emul":
        k["mla"](q8p, kv32, sel, positions, compp, part, stat, ctr, M, k["nc"])
    else:
        k["mla"](q8p, kv32, sel, positions, compp, M)
    k["vc"](L.w_vc.view(-1), compp, o_in, M)
    k["o"](L.w_o.view(-1), o_in, attended.view(-1), M)
    return attended, selection
