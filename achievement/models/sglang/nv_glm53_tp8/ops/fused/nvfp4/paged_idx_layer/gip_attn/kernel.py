"""GLM-5.3-NVFP4 full-indexer attention block at TP8 (this rank's 8 heads) for multi-request verify batches over SGLang's
paged KV pool, as CuTe-DSL kernels (sibling files of this directory).

    run(target, i, pre, positions, out_cache_loc, seq_lens, block_table) -> (attended, selection)

Launch chain (all PDL, CUDA-graph capturable, every launch recomputes from its live inputs):
  1 gemm_qkvw  u = pre @ [q_a | kv_a | wk | weights_proj]^T                       (tcgen05 BF16, cluster split-K)
  2 front      q/kv latent RMSNorms, k rope, MLA KV row at its slot, index key (LN + rope + FP8) at its slot,
               zeroes the rows' selection state
  3 gemm_q2    v = q_lat @ [q_b | wq_b]^T
  4 kcprep     absorbed[h] = q_nope[h] @ w_kc[h] written as the FP8 lane-packed MLA query by the GEMM epilogue;
               role CTAs of the same launch: index query (rope + FP8 + gates) and FP8(rope(q_rope))
  6 score      FP8 index scores of every row against its own request's paged prefix (tcgen05, persistent) + histograms
  7 collect    level-0 radix cut: emit / candidate lists                            (no co-residency)
  8 finish     per row: the exact rest of the top-2048 (one 16-bin level), short rows' identity selection, as slots
  9 mla        sparse MLA over the selected slots: per row (FP8 mma.sync, split / cluster combine) below UNION_MIN_B
               requests, from it on per request over the union of its rows' selections (mla_union: tcgen05 FP8,
               TMA gather4)
 10 gemm_vc    o_in[h] = compp[h] @ w_vc[h]
 11 gemm_o     attended = o_in @ o_proj^T
"""
from __future__ import annotations

import os

import torch  # noqa: E402

from cutlass import BFloat16, Float8E4M3FN, Float16, Float32, Int32, Int64, Uint16  # noqa: E402

from . import common  # noqa: E402
from . import front  # noqa: E402
from . import fused_a  # noqa: E402
from . import gemm  # noqa: E402
from . import mla  # noqa: E402
from . import mla_union  # noqa: E402
from . import scores  # noqa: E402
from . import topk  # noqa: E402

FP8 = torch.float8_e4m3fn
TOPK = 2048
MLA_SPLIT = 128
# split-K of the Q-B | wq_b and O GEMMs (48 output tiles each): 2-CTA clusters. 3-CTA clusters do not fit in one
# wave (at most 45 of size 3 are co-resident on the 148 SMs: 3 of the 48 clusters ran in a second wave)
KS_O = 2
KS_Q2 = int(os.environ.get("ATTN_KS_Q2", "1"))
QKV_KS = int(os.environ.get("ATTN_QKV_KS", "1"))
EXACT_SMALL = int(os.environ.get("ATTN_EXACT_SMALL", "1"))   # M <= 16: fused_a.FusedA
PF_L2 = int(os.environ.get("ATTN_PF_L2", "0"))      # L2 prefetch of the later GEMMs' weights (front: q2 | kc, mla: vc | o)
UNION_MIN_B = int(os.environ.get("ATTN_UNION_MIN_B", "10"))
UNION_PF = int(os.environ.get("ATTN_UNION_PF", "0"))    # the union MLA L2-prefetches each new union row at insert
PLAN = int(os.environ.get("ATTN_PLAN", "1"))
SHORT_ALL = int(os.environ.get("ATTN_SHORT_ALL", "1"))
UNION_DIAG = int(os.environ.get("ATTN_UNION_DIAG", "0"))    # DIAGNOSTIC (wrong output): mla_union.MlaUnion(diag=)
# the index query / gates / MLA query rope in the Q-B GEMM's split-K reduction (front.PrepEpi) and the w_kc GEMM as
# extra CTAs of the finish launch (inputs >= 2 grids back; the MLA then loads its query after its wait); else the
# w_kc GEMM + PrepRole launch between Q-B and the score pass
PREP_EPI = int(os.environ.get("ATTN_PREP_EPI", "0"))   # (needs the split-K push reduction: KS_Q2 > 1)
COL_S = int(os.environ.get("ATTN_COL_S", "3"))          # the collect's bulk-copy ring depth per warp
WTILED = int(os.environ.get("ATTN_WTILED", "1"))
MLA_KIND = os.environ.get("ATTN_MLA_KIND", "")
NPAD16 = int(os.environ.get("ATTN_NPAD16", "1"))    # GEMM row padding to multiples of 16 (else powers of 2)
MAXSTG = int(os.environ.get("ATTN_GEMM_MAXSTG", "12"))   # the GEMMs' pipeline stage cap
MAXSTG64 = int(os.environ.get("ATTN_GEMM_MAXSTG64", "12"))   # ... for 64-row weight tiles (8 KB A stages)
COL_DIAG = int(os.environ.get("ATTN_COL_DIAG", "0"))    # DIAGNOSTIC (wrong output): topk.CollectKernel(diag=)

PUSH_ADDR = None
PUSH_MAX_M = 128          # the O GEMM pushes into the seam only for M <= PUSH_MAX_M (the seam runs pushed exactly then)
PART_RANK = None
GATHER = None
PART_MIN_B = int(os.environ.get("ATTN_PART_MIN_B", "4"))
PART_MIN_KEYS = int(os.environ.get("ATTN_PART_MIN_KEYS", "65536"))
SPLIT = int(os.environ.get("ATTN_SPLIT", "1"))
SPLIT_BUFS = None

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


GEMM64 = int(os.environ.get("ATTN_GEMM64", "1"))


def _tcfg(M, N, K, sms=148):
    """(weight tile rows, rows per token group, groups) of a ksplit-1 GEMM: the one-wave grid whose CTAs each stream
    the fewest bytes (weight tile + token group, K deep); ties: fewer CTAs."""
    best = None
    for tm in ((64, 128) if GEMM64 else (128,)):
        nt = -(-N // tm)
        for t in range(1, sms // nt + 1):
            g = -(-M // t)
            g = max(16, -(-g // 16) * 16) if tm == 128 else max(8, -(-g // 8) * 8)
            t = -(-M // g)
            if g > 128 or nt * t > sms:
                continue
            key = ((tm + g) * K, nt * t)
            if best is None or key < best[0]:
                best = (key, (tm, g, t))
    return best[1]


def _tsplit(M, ntiles, sms=148):
    """(rows per token group, groups) of a ksplit-1 GEMM over ntiles weight tiles: the smallest 16-multiple group whose
    grid fits one wave of the SMs (gemm.GemmSwapAB tsplit)."""
    for g in (16, 32, 64, 128):
        t = -(-M // g)
        if ntiles * t <= sms or g == 128:
            return g, t


def _gemm(name, N, K, ld_x, kx, ld_y, npad, ksplit, group_tiles=0, group_kb=0, pf_bytes=(0, 0), pf_rest=False,
          tsplit=1, tile_m=128, plan=None):
    push = 0 if (ksplit >= 6 and npad >= 96) else 2
    stg = MAXSTG64 if tile_m == 64 else MAXSTG
    pkey = None if plan is None else (plan.n, plan.part_rank, plan.split)
    key = ("gemm", name, npad, pf_bytes, pf_rest, push, WTILED, stg, ksplit, tsplit, tile_m, pkey)
    fn = _KERNELS.get(key)
    if fn is None:
        g = gemm.GemmSwapAB(N, K, ld_x, kx, ld_y, npad, ksplit, group_tiles, group_kb, pf_bytes=pf_bytes,
                            pf_rest=pf_rest, push=push, wtiled=bool(WTILED), max_stages=stg, tsplit=tsplit,
                            tile_m=tile_m, plan=plan)
        if plan is not None:
            fn = common.compile_fn(g.call_plan, common.flat(BFloat16), common.flat(BFloat16), common.flat(BFloat16),
                                   common.flat(Int32), common.flat(Int32), Int32(1))
        elif any(pf_bytes):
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


class _Layer:
    def __init__(self, target, layer):
        ix = layer.indexer
        self.w_qkvw = torch.cat((layer.qkv.weight, ix.wk_weights.to(torch.bfloat16)), dim=0).contiguous()
        self.w_q2 = torch.cat((layer.q_b.weight, ix.wq_b.weight), dim=0).contiguous()
        self.w_kc = layer.w_kc.transpose(1, 2).contiguous().view(-1, layer.w_kc.shape[1])      # [8 * 512, 192]
        self.w_vc = layer.w_vc.transpose(1, 2).contiguous().view(-1, layer.w_vc.shape[1])      # [8 * 256, 512]
        self.w_o = layer.o_proj.weight.contiguous()
        self.nw = torch.cat((layer.q_norm.float(), layer.k_norm.float())).contiguous()
        self.lnw = ix.k_norm_w.float().contiguous()
        self.lnb = ix.k_norm_b.float().contiguous()
        self.ln_eps = float(ix.ln_eps)
        self.gate_scale = float(ix.gate_scale)
        assert self.w_qkvw.shape == (front.U_WIDTH, 6144) and self.w_q2.shape == (front.V_WIDTH, 2048)
        assert self.w_kc.shape == (4096, 192) and self.w_vc.shape == (2048, 512) and self.w_o.shape == (6144, 2048)
        if EXACT_SMALL:
            self.w_qkvw_fa = fused_a.pack2(self.w_qkvw)                # the M <= 16 projection's fragment-major copy
        if WTILED:
            if GEMM64:                                                  # the 64-row tiled copies (_tcfg)
                self.w_qkvw64 = gemm.tile_weights(self.w_qkvw, 64)
                self.w_q264 = gemm.tile_weights(self.w_q2, 64)
                self.w_vc64 = gemm.tile_weights(self.w_vc, 64)
            for name in ("w_qkvw", "w_q2", "w_kc", "w_vc", "w_o"):
                setattr(self, name, gemm.tile_weights(getattr(self, name)))


def prepare(target) -> None:
    dev = target.layers[0].q_norm.device
    _DEV["dev"] = dev
    _DEV["sms"] = torch.cuda.get_device_properties(dev).multi_processor_count
    for i, layer in enumerate(target.layers):
        _LAYERS[i] = _Layer(target, layer)


def _plan_kernels(M, B, n, W, ln_eps, gate_scale, eps, scale):
    npad = _bucket(M)
    sms = _DEV["sms"]
    k = {}
    part = PART_RANK is not None and GATHER is not None and B >= PART_MIN_B and W * 64 > PART_MIN_KEYS and B <= 32
    prank = PART_RANK if part else -1
    k["part"] = part
    split = (bool(SPLIT) and SPLIT_BUFS is not None and PART_RANK is not None and B <= 32
             and W >= 2 * common.SPLIT_SPANS and not PREP_EPI)
    srank = PART_RANK if split else -1
    k["split"] = split
    union = B >= UNION_MIN_B and n >= 2
    k["union"] = union
    k["uC"] = min(16, max(1, sms // B))
    pf_qkvw = (front.V_WIDTH * 2048 * 2, 4096 * 192 * 2) if PF_L2 else (0, 0)       # q_b | wq_b, w_kc
    k["small"] = bool(EXACT_SMALL) and M <= 16
    k["plan"] = False
    if k["small"]:
        tile_n = 8 if M <= 8 else 16
        key = ("fused_a", tile_n)
        if key not in _KERNELS:
            _KERNELS[key] = common.compile_fn(fused_a.FusedA2(front.U_WIDTH, 6144, front.U_WIDTH, tile_n),
                                              common.flat(BFloat16), common.flat(BFloat16), common.flat(BFloat16),
                                              Int32(1))
        k["qkvw"] = _KERNELS[key]
        pf_qkvw = (0, 0)
    elif QKV_KS == 1 and GEMM64 and WTILED:
        tm, g_rows, g_n = _tcfg(M, front.U_WIDTH, 6144, sms)
        k["qkvw_tm"] = tm
        k["plan"] = bool(PLAN) and not any(pf_qkvw)
        k["qkvw"] = _gemm("qkvw", front.U_WIDTH, 6144, 6144, 6144, front.U_WIDTH, g_rows, 1, pf_bytes=pf_qkvw,
                          tsplit=g_n, tile_m=tm, plan=common.PlanRole(n, prank, split) if k["plan"] else None)
    elif QKV_KS == 1:
        g_rows, g_n = _tsplit(M, (front.U_WIDTH + 127) // 128, sms)
        k["qkvw"] = _gemm("qkvw", front.U_WIDTH, 6144, 6144, 6144, front.U_WIDTH, g_rows, 1, pf_bytes=pf_qkvw,
                          tsplit=g_n)
    else:
        k["qkvw"] = _gemm("qkvw", front.U_WIDTH, 6144, 6144, 6144, front.U_WIDTH, npad, QKV_KS, pf_bytes=pf_qkvw)
    k["pf_qkvw"] = bool(any(pf_qkvw))
    # q2's CTAs become resident during the front kernel (HBM idle): they L2-prefetch all their weight tiles before the
    # wait (B >= 3: at M = 1 the traffic delays the latency-bound front more than q2 gains)
    k["prep_epi"] = bool(PREP_EPI)
    if PREP_EPI:
        key = ("q2prep", npad, B >= 3, gate_scale, union, WTILED, MAXSTG)
        if key not in _KERNELS:
            g = gemm.GemmSwapAB(front.V_WIDTH, 2048, 2048, 2048, front.V_WIDTH, npad, KS_Q2, pf_rest=(B >= 3), push=2,
                                prep=front.PrepEpi(gate_scale, plain=union), wtiled=bool(WTILED), max_stages=MAXSTG)
            _KERNELS[key] = common.compile_fn(g.call_prep, common.flat(BFloat16), common.flat(BFloat16),
                                              common.flat(BFloat16), common.flat(Int64, align=8), common.flat(Float32),
                                              common.flat(BFloat16), common.flat(Float8E4M3FN), common.flat(Float32),
                                              common.flat(Float8E4M3FN), Int32(1))
        k["q2"] = _KERNELS[key]
    elif KS_Q2 == 1 and GEMM64 and WTILED:
        tm, g_rows, g_n = _tcfg(M, front.V_WIDTH, 2048, sms)
        k["q2_tm"] = tm
        k["q2"] = _gemm("q2", front.V_WIDTH, 2048, 2048, 2048, front.V_WIDTH, g_rows, 1, pf_rest=(B >= 3), tsplit=g_n,
                        tile_m=tm)
    elif KS_Q2 == 1:
        g_rows, g_n = _tsplit(M, front.V_WIDTH // 128, sms)
        k["q2"] = _gemm("q2", front.V_WIDTH, 2048, 2048, 2048, front.V_WIDTH, g_rows, 1, pf_rest=(B >= 3), tsplit=g_n)
    else:
        k["q2"] = _gemm("q2", front.V_WIDTH, 2048, 2048, 2048, front.V_WIDTH, npad, KS_Q2, pf_rest=(B >= 3))
    # the union MLA reads the query as plain [M, 8, 576] rows (TMA), the per-row MLA in its mma.sync lane order
    key = ("kcprep", npad, gate_scale, union, WTILED)
    if not PREP_EPI and key not in _KERNELS:
        g = gemm.GemmSwapAB(4096, 192, front.V_WIDTH, 2048, 4096, npad, 1, group_tiles=4, group_kb=4,
                            fp8_mla=(2 if union else 1), wtiled=bool(WTILED),
                            role=front.PrepRole(gate_scale, gemm.GemmSwapAB.THREADS // 32, plain=union))
        _KERNELS[key] = common.compile_fn(g.call_role, common.flat(BFloat16), common.flat(BFloat16),
                                          common.flat(Float8E4M3FN), common.flat(BFloat16), common.flat(Float32),
                                          common.flat(Int64, align=8), common.flat(Float8E4M3FN), common.flat(Float32),
                                          Int32(1))
    k["kcprep"] = _KERNELS.get(key)
    if GEMM64 and WTILED:
        tm, g_rows, g_n = _tcfg(M, 2048, 512, sms)
        k["vc_tm"] = tm
        k["vc"] = _gemm("vc", 2048, 512, 4096, 4096, 2048, g_rows, 1, group_tiles=256 // tm, group_kb=8, tsplit=g_n,
                        tile_m=tm)
    else:
        k["vc"] = _gemm("vc", 2048, 512, 4096, 4096, 2048, npad, 1, group_tiles=2, group_kb=8)
    # B < 3 (no collect prefetch of the O weights): the O CTAs, resident through the short vc GEMM (HBM idle there),
    # L2-prefetch their remaining weight tiles before the wait
    all_short = bool(SHORT_ALL) and W * 64 <= topk.SHORT and not part
    o_pf = B < 3 or all_short                      # no collect prefetch of the O / w_vc weights
    k["o_push"] = PUSH_ADDR is not None and M <= PUSH_MAX_M
    if k["o_push"]:
        key = ("o_push", npad, o_pf, WTILED, MAXSTG)
        if key not in _KERNELS:
            g = gemm.GemmSwapAB(6144, 2048, 2048, 2048, 6144, npad, KS_O, pf_rest=o_pf, push=2, wtiled=bool(WTILED),
                                max_stages=MAXSTG, mc_push=True)
            _KERNELS[key] = common.compile_fn(g.call_push, common.flat(BFloat16), common.flat(BFloat16),
                                              common.flat(BFloat16), common.flat(Int64, align=8), Int32(1))
        k["o"] = _KERNELS[key]
    else:
        k["o"] = _gemm("o", 6144, 2048, 2048, 2048, 6144, npad, KS_O, pf_rest=o_pf)
    k["front"] = _kernel(("front", eps, ln_eps), lambda: front.FrontKernel(eps, ln_eps),
                         common.flat(BFloat16), common.flat(Float32), common.flat(Float32), common.flat(Float32),
                         common.flat(Float32), common.flat(Int64, align=8), common.flat(Int64, align=8),
                         common.flat(BFloat16), common.flat(Float8E4M3FN), common.flat(Float8E4M3FN), common.flat(Float32),
                         common.flat(Int32), Int32(1))
    up = k["plan"]
    k["score"] = _kernel(("score", n, sms, prank, srank, up),
                         lambda: scores.ScoreKernel(n, sms, part_rank=prank, split_rank=srank, use_plan=up),
                         common.flat(Float8E4M3FN), common.flat(Float32), common.flat(Float8E4M3FN), common.flat(Float32),
                         common.flat(Int32), common.flat(Int32), common.flat(Int32), common.flat(Int32),
                         common.flat(Int32), Int32(1), Int32(1))
    sel_fakes = (common.flat(Int32), common.flat(Int32), common.flat(Int32), common.flat(Int32), common.flat(Int32),
                 common.flat(Int32), Int32(1), Int32(1))
    pl_fake = common.flat(Int32)
    pf_ov = (6144 * 2048 * 2, 2048 * 512 * 2) if (B >= 3 and not all_short) else (0, 0)
    # short-row select for B <= 2 (the finish selects rows of <= 10240 keys from their keys, before its PDL wait; the
    # collect only takes longer rows). Not for B >= 3: the collect CTAs fill every SM until they exit, so the finish's
    # short rows cannot overlap it and the candidate path is faster for them there
    short = (B <= 2 or all_short) and not part
    key = ("collect", n, sms, pf_ov, short, COL_S, COL_DIAG, prank, srank, up)
    if key not in _KERNELS:
        ck = topk.CollectKernel(n, sms, pf_bytes=pf_ov, short=short, S=COL_S, diag=COL_DIAG, part_rank=prank,
                                split_rank=srank, use_plan=up)
        _KERNELS[key] = common.compile_fn(ck.call_pf, *sel_fakes[:6], common.flat(BFloat16), common.flat(BFloat16),
                                          pl_fake, Int64(1), Int64(1), *sel_fakes[6:])
    k["collect"] = _KERNELS[key]
    # every row short (L <= W * 64 <= SHORT; W is the block table's width, a host int): no collect launch, the
    # finish follows the score pass directly
    k["alone"] = short and W * 64 <= topk.SHORT
    if PREP_EPI:
        key = ("finishkc", n, short, k["alone"], npad, union, WTILED)
        if key not in _KERNELS:
            kc = gemm.GemmSwapAB(4096, 192, front.V_WIDTH, 2048, 4096, npad, 1, group_tiles=4, group_kb=4,
                                 fp8_mla=(2 if union else 1), b_prewait=True, epi_chunk=True, wtiled=bool(WTILED))
            fk = topk.FinishKernel(n, short, k["alone"], kc=kc)
            _KERNELS[key] = common.compile_fn(fk.call_kc, *sel_fakes[:6], common.flat(BFloat16), common.flat(BFloat16),
                                              common.flat(Float8E4M3FN), *sel_fakes[6:])
        k["finish"] = _KERNELS[key]
    else:
        k["finish"] = _kernel(("finish", n, short, k["alone"], prank, srank, up, topk.RANK_MAX),
                              lambda: topk.FinishKernel(n, short, k["alone"], part_rank=prank, split_rank=srank,
                                                        use_plan=up),
                              *sel_fakes[:6], pl_fake, *([Int64(1)] * 7), *sel_fakes[6:])
    if union:
        k["mla"] = _kernel(("mla_union", scale, n, k["uC"], UNION_PF, UNION_DIAG, PREP_EPI),
                           lambda: mla_union.MlaUnion(n, k["uC"], scale, pf=bool(UNION_PF), diag=UNION_DIAG,
                                                      q_late=bool(PREP_EPI)),
                           common.flat(Float8E4M3FN), common.flat(Float8E4M3FN), common.flat(Int32),
                           common.flat(BFloat16), common.flat(Int64, align=8), common.flat(Float16),
                           common.flat(Float32), common.flat(Int32), Int32(1))
    else:
        mla_kind = ("cluster", 128) if M <= 10 else (("cluster", 256) if M <= 15 else ("split", 256))
        if MLA_KIND:                                     # DIAGNOSTIC / A/B override: "cluster:128", "split:256", ...
            kk, tt = MLA_KIND.split(":")
            mla_kind = (kk, int(tt))
        if mla_kind[0] == "cluster":
            mla_make = lambda: mla.MlaCluster(8, 576, 512, TOPK, scale, mla_kind[1], q_late=bool(PREP_EPI))  # noqa: E731
        else:
            mla_make = lambda: mla.MlaSplit(8, 576, 512, TOPK, scale, mla_kind[1])  # noqa: E731
        k["mla"] = _kernel(("mla", scale, mla_kind, PREP_EPI), mla_make,
                           common.flat(Float8E4M3FN), common.flat(Int32), common.flat(Int32), common.flat(Int64, align=8),
                           common.flat(BFloat16), common.flat(Float32), common.flat(Float32), common.flat(Int32),
                           Int32(1))
    return k


@torch.inference_mode()
def run(target, i, pre, positions, out_cache_loc, seq_lens, block_table):
    if not _LAYERS:
        prepare(target)
    L = _LAYERS[i]
    layer = target.layers[i]
    dev = pre.device
    M, B = pre.shape[0], seq_lens.numel()
    n = M // B
    W = block_table.shape[1]
    assert n * B == M and 1 <= n <= 5 and M <= 128
    k = _plan_kernels(M, B, n, W, L.ln_eps, L.gate_scale, float(target.eps), float(target.softmax_scale))

    u = _scratch("u", M * front.U_WIDTH, torch.bfloat16, dev)
    ql = _scratch("ql", M * 2048, torch.bfloat16, dev)
    v = _scratch("v", M * front.V_WIDTH, torch.bfloat16, dev)
    iq8 = _scratch("iq8", M * 32 * 128, FP8, dev)
    gates = _scratch("gates", M * 32, torch.float32, dev)
    q8p = _scratch("q8p", M * 8 * 576, FP8, dev)
    keys = _scratch("keys", M * W * 64, torch.int32, dev)
    state = _scratch("state", M * front.STATE_STRIDE, torch.int32, dev)
    cand = _scratch("cand", M * topk.CAPC * 2, torch.int32, dev)
    S = TOPK // MLA_SPLIT
    part = _scratch("mla_part", M * S * 8 * 512, torch.float32, dev)
    stat = _scratch("mla_stat", M * S * 16, torch.float32, dev)
    ctr = _scratch("mla_ctr", 256, torch.int32, dev, zero=True)
    compp = _scratch("compp", M * 8 * 512, torch.bfloat16, dev)
    o_in = _scratch("o_in", M * 2048, torch.bfloat16, dev)
    out = _OUT.get((i, M))
    if out is None:
        out = (torch.empty(M, 6144, dtype=torch.bfloat16, device=dev), torch.empty(M, TOPK, dtype=torch.int32, device=dev))
        _OUT[(i, M)] = out
    attended, selection = out

    x = pre.view(-1)
    kv8 = layer.kv.view(-1).view(FP8)
    kv32 = layer.kv.view(-1).view(torch.int32)
    ix8 = layer.indexer.cache.view(-1).view(FP8)
    ixf = layer.indexer.cache.view(-1).view(torch.float32)
    cs = target.cos_sin.view(-1)
    bt = block_table.view(-1)
    sel = selection.view(-1)

    w_qkvw = L.w_qkvw64 if k.get("qkvw_tm", 128) == 64 else L.w_qkvw
    w_q2 = L.w_q264 if k.get("q2_tm", 128) == 64 else L.w_q2
    plan = _scratch("plan", 8, torch.int32, dev)
    if k["small"]:
        k["qkvw"](L.w_qkvw_fa, x, u, M)
    elif k["plan"]:
        k["qkvw"](w_qkvw.view(-1), x, u, seq_lens, plan, M)
    elif k["pf_qkvw"]:
        k["qkvw"](w_qkvw.view(-1), x, u, L.w_q2.view(-1), L.w_kc.view(-1), M)
    else:
        k["qkvw"](w_qkvw.view(-1), x, u, M)
    k["front"](u, L.nw, L.lnw, L.lnb, cs, positions, out_cache_loc, ql, kv8, ix8, ixf, state, M)
    if k["prep_epi"]:
        k["q2"](L.w_q2.view(-1), ql, v, positions, cs, u, iq8, gates, q8p, M)
        k["score"](iq8, gates, ix8, ixf, seq_lens, bt, keys, state, plan, B, W)
    else:
        k["q2"](w_q2.view(-1), ql, v, M)
        k["kcprep"](L.w_kc.view(-1), v, q8p, u, cs, positions, iq8, gates, M)
        k["score"](iq8, gates, ix8, ixf, seq_lens, bt, keys, state, plan, B, W)
    sb = SPLIT_BUFS if k["split"] else dict(hg=0, hg_mc=0, xc=0, xc_mc=0, sel=0, sel_mc=0, cnt=0, cnt_mc=0)
    if not k["alone"]:
        k["collect"](keys, state, cand, seq_lens, bt, sel, L.w_o.view(-1), L.w_vc.view(-1), plan, sb["hg"], sb["hg_mc"],
                     M, W)
    if k["prep_epi"]:
        k["finish"](keys, state, cand, seq_lens, bt, sel, L.w_kc.view(-1), v, q8p, M, W)
    else:
        k["finish"](keys, state, cand, seq_lens, bt, sel, plan, sb["sel"], sb["sel_mc"], sb["xc"], sb["xc_mc"],
                    sb["cnt"], sb["cnt_mc"], sb["hg"], M, W)
    if k["part"]:
        GATHER(selection, seq_lens, M, n, k["split"], plan if k["plan"] else None)
    if k["union"]:
        G = B * k["uC"]
        ulist = _scratch("u_list", G * n * TOPK, torch.int64, dev)
        upart = _scratch("u_part", G * 8 * n * 512, torch.float16, dev)
        ustat = _scratch("u_stat", G * 8 * n * 2, torch.float32, dev)
        k["mla"](q8p, kv8, sel, compp, ulist, upart, ustat, ctr, B)
    else:
        k["mla"](q8p, kv32, sel, positions, compp, part, stat, ctr, M)
    k["vc"]((L.w_vc64 if k.get("vc_tm", 128) == 64 else L.w_vc).view(-1), compp, o_in, M)
    if k["o_push"]:
        k["o"](L.w_o.view(-1), o_in, attended.view(-1), PUSH_ADDR, M)
    else:
        k["o"](L.w_o.view(-1), o_in, attended.view(-1), M)
    return attended, selection
