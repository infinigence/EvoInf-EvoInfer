"""GLM-5.3-NVFP4 full-indexer attention block at DP4 TP4 (attention TP 1: all 64 heads, the DP rank's own requests) for
verify batches of B requests x 6 rows over SGLang's paged FP8 pool (flashmla_kv: 656-byte KV rows), as CuTe-DSL kernels
(sibling files of this directory).

    run(target, i, pre, positions, out_cache_loc, seq_lens, block_table) -> (attended, selection)
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch  # noqa: E402

import cutlass  # noqa: E402

from cutlass import BFloat16, Float16, Float8E4M3FN, Float32, Int32, Int64  # noqa: E402

from . import idx_common as common  # noqa: E402
from . import idx_front as front  # noqa: E402
from . import idx_gemm as gemm  # noqa: E402
from . import idx_mla16 as mla16  # noqa: E402
from . import idx_plan as planning
from . import idx_scores as scores  # noqa: E402
from . import idx_topk as topk  # noqa: E402

FP8 = torch.float8_e4m3fn
TOPK = 2048
ROWS = 6
HEADS = 64
IDX_Q_GATE = 128 ** -0.5 * 32 ** -0.5          # Indexer._fused_q_prepare_and_store's q_scale_gate
KS_O = int(os.environ.get("KS_O", "3"))
O_SMEM = int(os.environ.get("O_SMEM", str(224 * 1024)))   # o_proj smem budget (DIAGNOSTIC / A-B override)
O_GSPLIT = 1          # o_proj split-K through global memory (no cluster: 48 x 3 one-wave CTAs)
KVW_GSPLIT = 1        # wk | weights_proj too (the cluster pull form's partial buffer left 2 stages at npad 240)
KC_SMEM = int(os.environ.get("KC_SMEM", str(100 * 1024)))
Q2_PLAIN = int(os.environ.get("Q2_PLAIN", "1"))  # q2 as a plain GEMM + QPrepKernel (else the fused PrepEpi epilogue)
Q2_SK = int(os.environ.get("Q2_SK", "1"))        # the plain q2 as GemmStreamK (one wave; wq_b tiles canonical full-K)
O_2CTA = 1            # o_proj with the 2-CTA MMA (Gemm2Cta) from npad O_2CTA_MIN (bitwise the 1-CTA kernel's output;
O_2CTA_MIN = int(os.environ.get("O_2CTA_MIN", "176"))  # 1-CTA / 2-CTA us at M = 144: 39.2 / 39.1, 176: 42.2 / 41.2, 208: 44.2 / 43.1, 240: 49.3 / 44.7)
SCORE_DIAG = int(os.environ.get("SCORE_DIAG", "0"))   # DIAGNOSTIC (wrong output): idx_scores diag modes
SCORE_IP = 0          # index score epilogue: 1 item-parallel (2 warpgroups), 0 row-parallel (3 warpgroups x 2 rows)
WTILED = 1
KVW_KS2 = {90, 102, 108, 114, 120, 126, 132, 138, 150, 156, 162, 168, 174, 180, 186}


MLA_PFN = int(os.environ.get("MLA_PFN", "0"))
COMB_F_MAXM = int(os.environ.get("COMB_F_MAXM", "48"))   # MlaCombineF up to this many rows
# the MLA query's quantization consumes the w_kc GEMM's output through a done counter, before its PDL wait (which
# the b_prewait GEMM only passes once the top-k finish completed): off the critical path; the combine re-zeroes it
QQ_EARLY = 0   # o_proj weight L2 prefetch from the MLA: 64 KB chunks per o_proj CTA


def _mla_pfn(M):
    return MLA_PFN


def _kvw_ks(M):
    if M <= 12:
        return 4
    return 2 if M in KVW_KS2 else 3


QA_TM = int(os.environ.get("QA_TM", "128"))     # DIAGNOSTIC (QKV = 0): q_a weight-tile rows above M = 16 (64: tcgen05 M = 64)
QA_MS = int(os.environ.get("QA_MS", "0"))       # DIAGNOSTIC: force the tm-64 GEMM's M-split
# above M = 16: q_a | kv_a as ONE full-K GEMM (the baseline's fused qkv_a, bitwise; tm 64: 41 tiles x 3 row chunks)
# beside a split-K GEMM of wk | weights_proj alone (cuBLAS's per-M split, bitwise); else q_a + kv_a | wk | wp
QKV = int(os.environ.get("QKV", "1"))
QKV_MS = 3


def _qa_plan(M):
    """(npad, msplit, ksplit, tm) of the q_a GEMM: M <= 16 -- the baseline's dsv3_fused_a_gemm, matched by a 4-way
    split; else full K (the canonical order) with the rows in chunks of npad: 2048 / tm weight tiles x msplit CTAs.
    tm 64 halves each CTA's weight bytes (the per-SM ingest bound: ~186 GB/s per SM)."""
    if M <= 16:
        return 16, 1, 4, 128
    if QA_TM == 64:
        ms = QA_MS or (3 if M <= 72 else 4)
        npad = max(8, ((M + ms - 1) // ms + 7) // 8 * 8)
        return npad, (M + npad - 1) // npad, 1, 64
    ms = max(1, min(8, (M + 15) // 16))
    while ms > 1 and (M + ms - 1) // ms < 16:
        ms -= 1
    npad = max(16, ((M + ms - 1) // ms + 15) // 16 * 16)
    return npad, (M + npad - 1) // npad, 1, 128


def _q2_plan(M):
    """(npad, msplit) of the full-K q_b | wq_b GEMM."""
    ms = 1 if M <= 128 else 2
    npad = max(16, ((M + ms - 1) // ms + 15) // 16 * 16)
    return npad, (M + npad - 1) // npad

MLA_OTF = int(os.environ.get("MLA_OTF", "0"))
MLA_OTF_MAXM = int(os.environ.get("MLA_OTF_MAXM", "24"))
# the on-the-fly producers' FP8 loads asynchronous one stage ahead + in-place dequant (AttnRow16 otf2)
MLA_OTF2 = int(os.environ.get("MLA_OTF2", "0"))
# the MLA's selection entries staged in shared memory by its bitmap pass (no dependent global load per stage)
MLA_SEL_SMEM = int(os.environ.get("MLA_SEL_SMEM", "0"))
# the MLA's K / V ring depth (idx_mla16.NST), and (shadow path) its producers' L2 prefetch of stage j + MLA_PF's
# shadow rows while issuing stage j (0: none)
MLA_NST = int(os.environ.get("MLA_NST", str(mla16.NST)))
MLA_PF = int(os.environ.get("MLA_PF", "0"))
MLA_QT = int(os.environ.get("MLA_QT", "2"))
MLA_QT_NST = int(os.environ.get("MLA_QT_NST", "5"))
MLA_TG = int(os.environ.get("MLA_TG", "1"))
MLA_TG_NST = int(os.environ.get("MLA_TG_NST", "4"))
MLA_TG_NRAW = int(os.environ.get("MLA_TG_NRAW", "2"))
MLA_TG_OTF = int(os.environ.get("MLA_TG_OTF", "1"))
VC_OPF = int(os.environ.get("VC_OPF", "0"))            # o_proj k-tile L2 prefetch from the vc GEMM: chunks per CTA
# the shadow rows by request-level CTAs deduplicating in shared memory (idx_mla16.ShadowPrep2: no global atomics)
SHADOW2 = int(os.environ.get("SHADOW2", "0"))
SP_G = int(os.environ.get("SP_G", "2"))                # ShadowPrep CTAs per SM
SP_U = int(os.environ.get("SP_U", "4"))                # ShadowPrep slots converted per warp round
SP3 = int(os.environ.get("SP3", "0"))                  # ShadowPrep3: 128-entry claim rounds + compacted conversion
SP_ORDER = int(os.environ.get("SP_ORDER", "0"))        # ShadowPrep: a request's rows claimed in successive rounds
# ShadowPrep by a slot bitmap (idx_mla16.ShadowPrepB: marks, a grid barrier, scan + convert -- no claim round trips)
SP_BITMAP = int(os.environ.get("SP_BITMAP", "0"))
SPB_U = int(os.environ.get("SPB_U", "8"))              # ShadowPrepB: listed slots converted per warp round
MLA_PMERGE = int(os.environ.get("MLA_PMERGE", "1"))
# no ShadowPrep: the shadow rows converted inside AttnRow16 by its converter warps (claim by slot tag, per-stage
# release to the producers, each CTA's entries sorted by slot) -- the shadow-path widths (M > MLA_OTF_MAXM)
MLA_CONV = int(os.environ.get("MLA_CONV", "0"))
# ShadowPrep launched before the w_kc GEMM (finish -> ShadowPrep -> kc -> MLA): kc's pre-wait mainloop then runs under
# ShadowPrep instead of its tail sitting between the top-k finish and ShadowPrep (the MLA's wait on kc covers both)
MLA_SP_FIRST = int(os.environ.get("MLA_SP_FIRST", "0"))


MLA_C, MLA_T = 8.0, 92.0
MLA_PLAN = int(os.environ.get("MLA_PLAN", "1"))     # the cost-model plan at 74 < M <= SMs (0: one row per CTA)


def attn16_launches(M, sms):
    """[(first row, rows, splits)] of the BF16 MLA's launches for M rows: one wave with the rows split up to the SM
    count at M <= 74 (dp4_attn_noidx's plan); above, the split count minimizing waves x per-CTA cost (several waves:
    the splits' merge in MlaMerge16, after the grid); above the SM count whole rows + the rest split."""
    rest = M - sms
    if rest > 0:
        return [(0, sms, 1), (sms, rest, max(1, min(16, sms // rest)))]
    if M <= 74 or not MLA_PLAN:
        return [(0, M, max(1, min(16, sms // M)) if M <= 74 else 1)]
    best = None
    for ns in range(1, 17):
        waves = -(-M * ns // sms)
        cost = waves * (MLA_C + MLA_T / ns) + (4.0 if waves > 1 else 0.0)     # (+ the merge kernel)
        if best is None or cost < best[0] - 1e-9:
            best = (cost, ns)
    return [(0, M, best[1])]


_LAYERS = {}          # i -> per-layer prepared tensors
_KERNELS = {}         # compiled kernels by key
_SCRATCH = {}         # name -> tensor (grown, never freed while referenced by graphs)
_GRAVE = []
_OUT = {}             # (i, M) -> (attended, selection)
_DEV = {}
_FORWARD_PLAN = None


def _bucket(M):
    """The GEMMs' padded row count (MMA N, B tile rows): the next multiple of 16."""
    if M > 256:
        raise ValueError(f"M = {M} > 256 is not supported")
    return max(16, (M + 15) // 16 * 16)


def _scratch(name, numel, dtype, dev, zero=False):
    t = _SCRATCH.get(name)
    if t is None or t.numel() < numel or t.dtype != dtype:
        if t is not None:
            _GRAVE.append(t)
        t = (torch.zeros if zero else torch.empty)(max(numel, 1), dtype=dtype, device=dev)
        _SCRATCH[name] = t
    return t[:numel]


def _gemm(name, N, K, ld_x, kx, ld_y, npad, ksplit, group_tiles=0, group_kb=0, push=None, msplit=1, b_prewait=False,
          gsplit=False, smem=224 * 1024, tm=128, pf_kt=(0, 0, 0, 0, 0)):
    if push is None:
        push = 0 if (ksplit >= 6 and npad >= 96) else 2
    gsplit = bool(gsplit) and ksplit > 1
    key = ("gemm", name, N, npad, ksplit, push, msplit, b_prewait, WTILED, gsplit, smem, tm, tuple(pf_kt), gemm.A_RR)
    fn = _KERNELS.get(key)
    if fn is None:
        g = gemm.GemmSwapAB(N, K, ld_x, kx, ld_y, npad, ksplit, group_tiles, group_kb, push=push, wtiled=bool(WTILED),
                            msplit=msplit, b_prewait=b_prewait, gsplit=gsplit, smem_budget=smem, tm=tm, pf_kt=pf_kt)
        if pf_kt[4] > 0:
            fn = common.compile_fn(g.call_pf, common.flat(BFloat16), common.flat(BFloat16), common.flat(BFloat16),
                                   common.flat(BFloat16), common.flat(BFloat16), Int32(1))
        elif gsplit:
            fn = common.compile_fn(g.call_gs, common.flat(BFloat16), common.flat(BFloat16), common.flat(BFloat16),
                                   common.flat(Float32), common.flat(Int32), Int32(1))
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
        self.w_qa = layer.fused_qkv_a[:2048].contiguous()
        self.w_kvw = torch.cat((layer.fused_qkv_a[2048:], ix.wk_weights_proj), dim=0).contiguous()
        self.w_q2 = torch.cat((layer.q_b, ix.wq_b), dim=0).contiguous()
        self.w_kc = layer.w_kc.transpose(1, 2).contiguous().view(-1, layer.w_kc.shape[1])      # [64 * 512, 192]
        self.w_vc = layer.w_vc.transpose(1, 2).contiguous().view(-1, layer.w_vc.shape[1])      # [64 * 256, 512]
        self.w_o = layer.o_proj.contiguous()
        self.nw = torch.cat((layer.q_a_norm.float(), layer.kv_a_norm.float())).contiguous()
        self.lnw = ix.k_norm_w.float().contiguous()
        self.lnb = ix.k_norm_b.float().contiguous()
        self.ln_eps = float(ix.k_norm_eps)
        assert self.w_qa.shape == (2048, 6144) and self.w_kvw.shape == (front.U_WIDTH - 2048, 6144)
        assert self.w_q2.shape == (front.V_WIDTH, 2048)
        assert self.w_kc.shape == (HEADS * 512, 192) and self.w_vc.shape == (HEADS * 256, 512)
        assert self.w_o.shape == (6144, HEADS * 256)
        if WTILED:
            # q_a also tiled by 64 rows (M > 16); the 128-row copy serves the M <= 16 split-K plan
            self.w_qa64 = gemm.tile_weights(self.w_qa, tm=64) if QA_TM == 64 else None
            self.w_qkv64 = gemm.tile_weights(layer.fused_qkv_a.contiguous(), tm=64) if QKV else None
            self.w_kw = gemm.tile_weights(ix.wk_weights_proj.contiguous()) if QKV else None
            for name in ("w_qa", "w_kvw", "w_q2", "w_kc", "w_vc", "w_o"):
                setattr(self, name, gemm.tile_weights(getattr(self, name)))


def prepare(target) -> None:
    global _FORWARD_PLAN
    _FORWARD_PLAN = None
    dev = target.layers[0].q_a_norm.device
    _DEV["dev"] = dev
    _DEV["sms"] = torch.cuda.get_device_properties(dev).multi_processor_count
    for i, layer in enumerate(target.layers):
        _LAYERS[i] = _Layer(target, layer)


def begin_forward(target, positions, out_cache_loc, seq_lens, block_table) -> None:
    global _FORWARD_PLAN
    if not _LAYERS:
        prepare(target)
    multiprocessors = _DEV["sms"]
    schedule = _scratch("score_schedule", multiprocessors * 4, torch.int32, seq_lens.device)
    plan = _kernel(("score_plan", multiprocessors), lambda: planning.ScorePlan(multiprocessors),
                   common.flat(Int32), common.flat(Int32), Int32(1))
    plan(seq_lens, schedule, seq_lens.numel())
    _FORWARD_PLAN = schedule


def _plan_kernels(M, B, n, W, ln_eps, eps, scale):
    npad = _bucket(M)
    sms = _DEV["sms"]
    k = {}
    if QKV and M > 16:
        # q_a | kv_a: 41 tiles of 64 rows x QKV_MS row chunks, full K; wk | wp (2 tiles) beside it in the rest of the
        # SMs: cuBLAS's split-K x row chunks
        ms = QA_MS or QKV_MS
        qkv_npad = max(8, ((M + ms - 1) // ms + 7) // 8 * 8)
        k["qa"] = _gemm("qkv", front.U_IK, 6144, 6144, 6144, front.U_WIDTH, qkv_npad, 1, push=0,
                        msplit=(M + qkv_npad - 1) // qkv_npad, tm=64)
        k["qa_w"] = "w_qkv64"
        ks = _kvw_ks(M)
        kw_ms = max(1, min((sms - (front.U_IK // 64) * ms) // (2 * ks), (M + 31) // 32))
        k["kvw"] = _gemm("kw", front.U_WIDTH - front.U_IK, 6144, 6144, 6144, front.U_WIDTH,
                         _bucket((M + kw_ms - 1) // kw_ms), ks, push=0, b_prewait=True, gsplit=True, msplit=kw_ms)
        k["kvw_w"], k["kvw_off"] = "w_kw", front.U_IK
    else:
        qa_npad, qa_ms, qa_ks, qa_tm = _qa_plan(M)
        k["qa"] = _gemm("qa", 2048, 6144, 6144, 6144, front.U_WIDTH, qa_npad, qa_ks, push=0, msplit=qa_ms, tm=qa_tm)
        k["qa_w"] = "w_qa64" if qa_tm == 64 else "w_qa"
        # larger M: the rows in 2 chunks (grid z) too -- the activation dominates the CTAs' traffic (same split-K
        # ranges: the cuBLAS-matching sums unchanged) -- when its CTAs still fit beside q_a's (they run concurrently)
        kvw_ms = 1
        if KVW_GSPLIT and M > 96 and (2048 // qa_tm) * qa_ms + 6 * _kvw_ks(M) * 2 <= sms:
            kvw_ms = 2
        kvw_npad = _bucket((M + kvw_ms - 1) // kvw_ms)
        k["kvw"] = _gemm("kvw", front.U_WIDTH - 2048, 6144, 6144, 6144, front.U_WIDTH, kvw_npad, _kvw_ks(M), push=0,
                         b_prewait=True, gsplit=bool(KVW_GSPLIT), msplit=kvw_ms)
        k["kvw_w"], k["kvw_off"] = "w_kvw", 2048
    q2_npad, q2_ms = _q2_plan(M)
    key = ("q2prep", q2_npad, q2_ms, WTILED)
    if Q2_PLAIN and Q2_SK:
        key = ("q2sk", npad, sms, WTILED)
        if key not in _KERNELS:
            g = gemm.GemmStreamK(front.V_WIDTH, 2048, 2048, 2048, front.V_WIDTH, npad, sms, 32, wtiled=bool(WTILED))
            _KERNELS[key] = common.compile_fn(g.call_gs, common.flat(BFloat16), common.flat(BFloat16),
                                              common.flat(BFloat16), common.flat(Float32), common.flat(Int32), Int32(1))
        k["q2"] = _KERNELS[key]
    elif Q2_PLAIN:
        k["q2"] = _gemm("q2", front.V_WIDTH, 2048, 2048, 2048, front.V_WIDTH, q2_npad, 1, msplit=q2_ms)
    if Q2_PLAIN:
        k["qprep"] = _kernel(("qprep",), lambda: front.QPrepKernel(IDX_Q_GATE), common.flat(BFloat16),
                             common.flat(BFloat16), common.flat(Int64, align=8), common.flat(Float32),
                             common.flat(Float8E4M3FN), common.flat(Float32), common.flat(BFloat16), Int32(1))
    elif key not in _KERNELS:
        g = gemm.GemmSwapAB(front.V_WIDTH, 2048, 2048, 2048, front.V_WIDTH, q2_npad, 1, prep=front.PrepEpi(IDX_Q_GATE),
                            wtiled=bool(WTILED), msplit=q2_ms)
        _KERNELS[key] = common.compile_fn(g.call_prep, common.flat(BFloat16), common.flat(BFloat16),
                                          common.flat(BFloat16), common.flat(Int64, align=8), common.flat(Float32),
                                          common.flat(BFloat16), common.flat(Float8E4M3FN), common.flat(Float32),
                                          common.flat(BFloat16), Int32(1))
    if not Q2_PLAIN:
        k["q2"] = _KERNELS[key]
    # w_kc: 256 tiles of 3 k-blocks -- a budget of 2 stages lets 2 CTAs share an SM (all 256 resident at once)
    # b_prewait: q_b (q2's output) is >= 5 grids back, so the whole w_kc GEMM runs before its PDL wait, on the SMs
    # the latency-bound top-k finish leaves idle
    if QQ_EARLY:
        key = ("kc_ctr", npad, KC_SMEM)
        if key not in _KERNELS:
            g = gemm.GemmSwapAB(HEADS * 512, 192, front.V_WIDTH, front.QB_WIDTH, HEADS * 512, npad, 1, group_tiles=4,
                                group_kb=4, push=2, wtiled=bool(WTILED), b_prewait=True, smem_budget=KC_SMEM,
                                done_ctr=True)
            _KERNELS[key] = common.compile_fn(g.call_ctr, common.flat(BFloat16), common.flat(BFloat16),
                                              common.flat(BFloat16), common.flat(Int32), Int32(1))
            _KERNELS[("kc_tiles", npad)] = g.ntiles
        k["kc"] = _KERNELS[key]
        k["kc_tiles"] = _KERNELS[("kc_tiles", npad)]
    else:
        k["kc"] = _gemm("kc", HEADS * 512, 192, front.V_WIDTH, front.QB_WIDTH, HEADS * 512, npad, 1, group_tiles=4,
                        group_kb=4, smem=KC_SMEM, b_prewait=True)
    # w_vc (8 k-blocks per head): above 128 rows, two row chunks at a 110 KB smem budget -- 256 CTAs at 2 per SM in
    # one wave, each with all its k-blocks nearly in flight (at npad 240 one CTA per tile held only 4 of 8)
    vc_ms = 2 if M > 128 else 1
    # VC_OPF > 0 (and a split-K o_proj after it): the vc GEMM L2-prefetches VC_OPF 64 KB chunks of each o_proj CTA's
    # k-range past the 8 stages that CTA loads itself before its PDL wait (vc leaves the DRAM mostly idle)
    # (M > 48: the caller's tensor-parallel o_proj below that reads a rank slice of w_o -- kernel.py TP_O_MAXM)
    opf = ((6144 // 128, HEADS * 256 // 64, KS_O, 8, VC_OPF) if (VC_OPF and O_GSPLIT and KS_O > 1 and M > 48)
           else (0, 0, 0, 0, 0))
    k["vc_pf"] = opf[4] > 0
    k["vc"] = _gemm("vc", HEADS * 256, 512, HEADS * 512, HEADS * 512, HEADS * 256, _bucket((M + vc_ms - 1) // vc_ms), 1,
                    group_tiles=2, group_kb=8, msplit=vc_ms, smem=110 * 1000 if vc_ms > 1 else 224 * 1024, pf_kt=opf)
    if O_2CTA and npad >= O_2CTA_MIN:
        key = ("o2cta", npad, KS_O)
        if key not in _KERNELS:
            g = gemm.Gemm2Cta(6144, HEADS * 256, HEADS * 256, HEADS * 256, 6144, npad, KS_O)
            _KERNELS[key] = common.compile_fn(g.call_gs, common.flat(BFloat16), common.flat(BFloat16),
                                              common.flat(BFloat16), common.flat(Float32), common.flat(Int32), Int32(1))
        k["o"] = _KERNELS[key]
    else:
        k["o"] = _gemm("o", 6144, HEADS * 256, HEADS * 256, HEADS * 256, 6144, npad, KS_O, gsplit=bool(O_GSPLIT),
                       smem=O_SMEM)
    k["front"] = _kernel(("front", eps, ln_eps), lambda: front.FrontKernel(eps, ln_eps),
                         common.flat(BFloat16), common.flat(Float32), common.flat(Float32), common.flat(Float32),
                         common.flat(Float32), common.flat(Int64, align=8), common.flat(Int64, align=8),
                         common.flat(BFloat16), common.flat(Float8E4M3FN), common.flat(Float8E4M3FN), common.flat(Float32),
                         common.flat(Int32), Int32(1))
    # the row-parallel epilogue (3 warpgroups x 2 rows of every item, 12 epilogue warps) beats the item-parallel one
    # (2 warpgroups x whole items): score alone 89 -> 75 us at mixed-bs40, 50 -> 43 at mixed-bs12
    k["score"] = _kernel(("score_planned", n, sms, SCORE_IP, SCORE_DIAG, scores.SCORE_IX_EN),
                         lambda: scores.ScoreKernel(n, sms, ip=bool(SCORE_IP), planned=True, diag=SCORE_DIAG).call_planned,
                         common.flat(Float8E4M3FN), common.flat(Float32), common.flat(Float8E4M3FN), common.flat(Float32),
                         common.flat(Int32), common.flat(Int32), common.flat(Int32), common.flat(Int32),
                         common.flat(Int32), Int32(1), Int32(1))
    sel_fakes = (common.flat(Int32), common.flat(Int32), common.flat(Int32), common.flat(Int32), common.flat(Int32),
                 common.flat(Int32), Int32(1), Int32(1))
    # short-row select (the finish selects rows of <= 10240 keys from their keys, before its PDL wait; the collect
    # only takes the longer rows): for every B -- was B <= 2 (short-bs40 322 -> 307 us, eq4k-bs40 324 -> 308)
    short = True
    key = ("collect", n, sms, short)
    if key not in _KERNELS:
        ck = topk.CollectKernel(n, sms, short=short)
        _KERNELS[key] = common.compile_fn(ck, *sel_fakes)
    k["collect"] = _KERNELS[key]
    # every row short (L <= W * 64 <= SHORT; W is the block table's width, a host int): no collect launch
    k["alone"] = short and W * 64 <= topk.SHORT
    k["finish"] = _kernel(("finish", n, short, k["alone"]), lambda: topk.FinishKernel(n, short, k["alone"]),
                          *sel_fakes)
    # the sparse MLA in BF16 (FlashMLA's numerics, idx_mla16): ShadowPrep converts every distinct selected slot once,
    # then AttnRow16 launches (row splits up to one wave; above 148 rows the rest split in a second launch)
    otf = bool(MLA_OTF) or M <= MLA_OTF_MAXM
    tg = bool(MLA_TG) and not bool(MLA_CONV) and (not otf or bool(MLA_TG_OTF))
    if tg:
        otf = False
    k["otf"] = otf
    k["tg"] = tg
    conv = (not otf) and (not tg) and bool(MLA_CONV)
    k["conv"] = conv
    if conv or tg:
        pass
    elif not otf and SHADOW2:
        P = max(1, min(64, (2 * sms) // max(1, B)))
        k["shadow2"] = _kernel(("shadow2", P), lambda: mla16.ShadowPrep2(P), common.flat(Int32),
                               common.flat(cutlass.Uint8), common.flat(cutlass.Uint8), Int32(1))
    elif not otf and SP3:
        k["shadow"] = _kernel(("shadow3", sms, SP_G), lambda: mla16.ShadowPrep3(SP_G * sms), common.flat(Int32),
                              common.flat(cutlass.Uint8), common.flat(cutlass.Uint8), common.flat(Int32),
                              common.flat(Int32), Int32(1))
    elif not otf and SP_BITMAP:
        k["shadowb"] = _kernel(("shadowb", sms, SP_G, SPB_U), lambda: mla16.ShadowPrepB(SP_G * sms, SPB_U),
                               common.flat(Int32), common.flat(cutlass.Uint8), common.flat(cutlass.Uint8),
                               common.flat(Int32), common.flat(Int32), common.flat(Int32), Int32(1), Int32(1))
    elif not otf:
        k["shadow"] = _kernel(("shadow", sms, SP_G, SP_U, SP_ORDER), lambda: mla16.ShadowPrep(SP_G * sms, SP_U, SP_ORDER),
                              common.flat(Int32),
                              common.flat(cutlass.Uint8), common.flat(cutlass.Uint8), common.flat(Int32),
                              common.flat(Int32), Int32(1))
    k["attn"] = []
    k["merge"] = []
    launches = attn16_launches(M, sms)
    for li, (m0, rows, ns) in enumerate(launches):
        late = m0 > 0
        last = li == len(launches) - 1
        ext = ns > 1 and rows * ns > sms               # several waves: the external merge
        if ext:
            k["merge"].append((m0, rows, ns, _kernel(("merge16", ns), lambda: mla16.MlaMerge16(ns),
                                                     common.flat(Float32), common.flat(Float32),
                                                     common.flat(BFloat16), Int32(1), Int32(0))))
        otf2 = otf and bool(MLA_OTF2)
        ssm = bool(MLA_SEL_SMEM)
        pf = 0 if (otf or conv or tg) else MLA_PF
        qt = MLA_QT if (not otf and not conv) else 0
        nst = MLA_TG_NST if tg else (MLA_QT_NST if qt else MLA_NST)
        k["attn"].append((m0, rows, ns, _kernel(("attn16", ns, late, scale, otf, MLA_PMERGE, ext, otf2, ssm, conv,
                                                 conv and last, nst, pf, qt, tg, MLA_TG_NRAW, mla16.TG_BOX, mla16.TG_DQ),
                                                lambda: mla16.AttnRow16(ns, scale, late_wait=late, otf=otf,
                                                                        pmerge=bool(MLA_PMERGE), extmerge=ext,
                                                                        otf2=otf2, sel_smem=ssm, conv=conv,
                                                                        last=last, nst=nst, pf=pf, qt=qt, tg=tg,
                                                                        nraw=MLA_TG_NRAW),
                                                 common.flat(BFloat16), common.flat(BFloat16),
                                                 common.flat(cutlass.Uint8), common.flat(cutlass.Uint8),
                                                 common.flat(Int32), common.flat(Float32), common.flat(Float32),
                                                 common.flat(Int32), common.flat(BFloat16), common.flat(Int32),
                                                 common.flat(Int32), Int32(1), Int32(0))))
    return k


TP_KS = int(os.environ.get("TP_KS", "12"))     # split-K of the tensor-parallel o_proj (small batches): 144 CTAs
TP_TILES = 12                                  # o_proj output tiles per rank in the tensor-parallel form (1536 columns)


def o_tp(target, i, rank, M, oin_all, ctr_addr, f_rel, f_wait, y_mc, lam=False, cum=False):
    """The tensor-parallel o_proj of small batches (rank `rank` of four): this rank's 1536 output columns (tiles
    [12 rank, 12 rank + 12) of the tiled weight) for all 4 M gathered rows (oin_all: [4 M, 16384]), every row's slice
    multicast into every rank's attended buffer (y_mc); idx_gemm.GemmTP (handshake at its start)."""
    L = _LAYERS[i]
    dev = oin_all.device
    Mt = 4 * M
    npad = _bucket(Mt)
    key = ("otp", npad, TP_KS, bool(lam), bool(cum))
    if key not in _KERNELS:
        g = gemm.GemmTP(TP_TILES * 128, HEADS * 256, HEADS * 256, HEADS * 256, 6144, npad, TP_KS, lam_out=bool(lam),
                        cum=bool(cum))
        _KERNELS[key] = common.compile_fn(g.call_tp, common.flat(BFloat16), common.flat(BFloat16), common.flat(Float32),
                                          common.flat(Int32), Int64(0), Int64(0), Int64(0), Int64(0), Int32(0),
                                          Int32(1))
    part = _scratch("otp_part", TP_KS * TP_TILES * Mt * 128, torch.float32, dev)
    cnt = _scratch("otp_cnt", 64, torch.int32, dev, zero=True)
    w = L.w_o.view(-1)[TP_TILES * rank * (HEADS * 256 // 64) * 128 * 64:]
    _KERNELS[key](w, oin_all, part, cnt, Int64(ctr_addr), Int64(f_rel), Int64(f_wait), Int64(y_mc),
                  TP_TILES * 128 * rank, Mt)


TPK_KS = int(os.environ.get("TPK_KS", "3"))    # split-K of the K-split o_proj (mid batches): 48 x 3 CTAs, one wave


def prepare_ks(target, rank, groups):
    """This rank's K slice of every layer's o_proj for each K-split group size G: columns [KG l, KG (l + 1)) of the
    weight (KG = 16384 / G, l = rank % G), tiled as GemmSwapAB reads it (a lossless re-layout, made in prepare)."""
    for i, layer in enumerate(target.layers):
        L = _LAYERS[i]
        L.w_oks = {}
        for G in groups:
            kg = HEADS * 256 // G
            lo = (rank % G) * kg
            L.w_oks[G] = gemm.tile_weights(layer.o_proj[:, lo:lo + kg].contiguous())


def o_ks(target, i, rank, M, G, gok, rk_ptrs, kmax):
    """The K-split o_proj of mid batches (rank `rank`, group of G): this rank's FP32 partial over its K slice for the
    group's G M rows (gok: [G M, 16384 / G], member o's rows at [o M, (o + 1) M)), each row's partial pushed into its
    owner's receive slots (idx_gemm.GemmKS; dp4l_comm.KSeamP sums them)."""
    L = _LAYERS[i]
    dev = gok.device
    Mt = G * M
    npad = _bucket(Mt)
    key = ("oks", npad, G, TPK_KS, kmax)
    if key not in _KERNELS:
        g = gemm.GemmKS(6144, HEADS * 256 // G, npad, TPK_KS, G, kmax)
        _KERNELS[key] = common.compile_fn(g.call_ks, common.flat(BFloat16), common.flat(BFloat16), common.flat(Float32),
                                          common.flat(Int32), Int64(0), Int64(0), Int64(0), Int64(0), Int32(0),
                                          Int32(1), Int32(1))
    part = _scratch("oks_part", TPK_KS * 48 * Mt * 128, torch.float32, dev)
    cnt = _scratch("oks_cnt", 64, torch.int32, dev, zero=True)
    _KERNELS[key](L.w_oks[G].view(-1), gok, part, cnt, *[Int64(a) for a in rk_ptrs], rank, M, Mt)


@torch.inference_mode()
def run(target, i, pre, positions, out_cache_loc, seq_lens, block_table, skip_o=False):
    if not _LAYERS:
        prepare(target)
    if _FORWARD_PLAN is None:
        begin_forward(target, positions, out_cache_loc, seq_lens, block_table)
    L = _LAYERS[i]
    layer = target.layers[i]
    dev = pre.device
    M, B = pre.shape[0], seq_lens.numel()
    n = M // B
    W = block_table.shape[1]
    assert n * B == M and n == ROWS and M <= 256
    k = _plan_kernels(M, B, n, W, L.ln_eps, float(target.eps), float(target.softmax_scale))

    u = _scratch("u", M * front.U_WIDTH, torch.bfloat16, dev)
    ql = _scratch("ql", M * 2048, torch.bfloat16, dev)
    v = _scratch("v", M * front.V_WIDTH, torch.bfloat16, dev)
    iq8 = _scratch("iq8", M * 32 * 128, FP8, dev)
    gates = _scratch("gates", M * 32, torch.float32, dev)
    qr = _scratch("qr", M * HEADS * 64, torch.bfloat16, dev)
    qabs = _scratch("qabs", M * HEADS * 512, torch.bfloat16, dev)
    keys = _scratch("keys", M * W * 64, torch.int32, dev)
    state = _scratch("state", M * front.STATE_STRIDE, torch.int32, dev)
    cand = _scratch("cand", M * topk.CAPC * 2, torch.int32, dev)
    compp = _scratch("compp", M * HEADS * 512, torch.bfloat16, dev)
    sms = _DEV["sms"]
    o_in = _scratch("o_in", M * HEADS * 256, torch.bfloat16, dev)
    opart = _scratch("opart", KS_O * M * 6144, torch.float32, dev)     # [KS_O, 48 tiles, M, 128]
    ocnt = _scratch("ocnt", 64, torch.int32, dev, zero=True)
    kpart = _scratch("kpart", 4 * 6 * M * 128, torch.float32, dev)     # [ks, 6 tiles, M, 128]
    kcnt = _scratch("kcnt", 64, torch.int32, dev, zero=True)
    q2part = _scratch("q2part", 128 * M * 128, torch.float32, dev)     # [128 q_b tiles, M, 128]
    q2cnt = _scratch("q2cnt", 128, torch.int32, dev, zero=True)
    out = _OUT.get((i, M))
    if out is None:
        out = (torch.empty(M, 6144, dtype=torch.bfloat16, device=dev), torch.empty(M, TOPK, dtype=torch.int32, device=dev))
        _OUT[(i, M)] = out
    attended, selection = out

    x = pre.view(-1)
    kv8 = layer.kv.view(-1).view(FP8)
    ix8 = layer.index_cache.view(-1).view(FP8)
    ixf = layer.index_cache.view(-1).view(torch.float32)
    cs = target.cos_sin.view(-1)
    bt = block_table.view(-1)
    sel = selection.view(-1)

    k["qa"](getattr(L, k["qa_w"]).view(-1), x, u, M)
    if KVW_GSPLIT or k["kvw_w"] == "w_kw":
        k["kvw"](getattr(L, k["kvw_w"]).view(-1), x, u[k["kvw_off"]:], kpart, kcnt, M)
    else:
        k["kvw"](L.w_kvw.view(-1), x, u[2048:], M)
    k["front"](u, L.nw, L.lnw, L.lnb, cs, positions, out_cache_loc, ql, kv8, ix8, ixf, state, M)
    if Q2_PLAIN:
        if Q2_SK:
            k["q2"](L.w_q2.view(-1), ql, v, q2part, q2cnt, M)
        else:
            k["q2"](L.w_q2.view(-1), ql, v, M)
        k["qprep"](v, u, positions, cs, iq8, gates, qr, M)
    else:
        k["q2"](L.w_q2.view(-1), ql, v, positions, cs, u, iq8, gates, qr, M)
    k["score"](iq8, gates, ix8, ixf, seq_lens, bt, keys, state, _FORWARD_PLAN, B, W)
    if not k["alone"]:
        k["collect"](keys, state, cand, seq_lens, bt, sel, M, W)
    k["finish"](keys, state, cand, seq_lens, bt, sel, M, W)
    sp_first = (bool(MLA_SP_FIRST) and not k["otf"] and not k["tg"] and not k["conv"] and not SHADOW2
                and "shadowb" not in k)
    if not sp_first:
        k["kc"](L.w_kc.view(-1), v, qabs, M)
    ctag = cctr = None
    if k["otf"] or k["tg"]:
        shadow = layer.kv.view(-1)                       # (unused: the MLA dequantizes the pool rows itself)
    elif k["conv"]:
        # the MLA converts the shadow rows itself: per-slot claim tags (zero at rest: never an epoch) and the epoch
        # counter (ectr[0] the last call's epoch, ectr[1] the arrivals of its last launch: zero at rest)
        slots = layer.kv.shape[0]
        shadow = _scratch("shadow", slots * 1024, torch.uint8, dev)
        ctag = _scratch("conv_tag", slots, torch.int32, dev, zero=True)
        cctr = _scratch("conv_ctr", 4, torch.int32, dev, zero=True)
    elif SHADOW2:
        shadow = _scratch("shadow", layer.kv.shape[0] * 1024, torch.uint8, dev)
        k["shadow2"](sel, layer.kv.view(-1), shadow, B)
    elif "shadowb" in k:
        slots = layer.kv.shape[0]
        nwords = (slots + 31) // 32
        shadow = _scratch("shadow", slots * 1024, torch.uint8, dev)
        bmap = _scratch("shadow_bm", nwords, torch.int32, dev, zero=True)     # zero at rest (the scan re-zeroes)
        sbar = _scratch("shadow_bar", 4, torch.int32, dev, zero=True)
        slist = _scratch("shadow_list", 256 * TOPK, torch.int32, dev)                 # the call's distinct slots
        k["shadowb"](sel, layer.kv.view(-1), shadow, bmap, sbar, slist, M, nwords)
    else:
        slots = layer.kv.shape[0]
        shadow = _scratch("shadow", slots * 1024, torch.uint8, dev)
        tag = _scratch("shadow_tag", slots, torch.int32, dev, zero=True)       # zero: never an epoch
        sctr = _scratch("shadow_ctr", 4, torch.int32, dev, zero=True)
        k["shadow"](sel, layer.kv.view(-1), shadow, tag, sctr, M)
        if sp_first:
            k["kc"](L.w_kc.view(-1), v, qabs, M)
    npart = max([rows * ns for _, rows, ns, _ in k["attn"] if ns > 1] or [1])
    part16 = _scratch("part32", npart * HEADS * 512, torch.float32, dev)     # FP32 split partials (FlashMLA's)
    stats16 = _scratch("stats16", npart * HEADS * 2, torch.float32, dev)
    # merge counters: the last-arriver form's zero at rest; the parallel merge's cumulative (one array per width:
    # its target arithmetic needs one split count per counter)
    cnt16 = _scratch(f"cnt_pm{M}" if MLA_PMERGE else "cnt16", 256, torch.int32, dev, zero=True)
    if ctag is None:
        ctag = cctr = _scratch("conv_dummy", 4, torch.int32, dev, zero=True)     # (unused without conv)
    for m0, rows, ns, fn in k["attn"]:
        fn(qabs, qr, shadow, layer.kv.view(-1), sel, part16, stats16, cnt16, compp, ctag, cctr, rows, m0)
    for m0, rows, ns, fn in k["merge"]:
        fn(part16, stats16, compp, rows, m0)
    if k["vc_pf"]:
        k["vc"](L.w_vc.view(-1), compp, o_in, L.w_o.view(-1), L.w_o.view(-1), M)
    else:
        k["vc"](L.w_vc.view(-1), compp, o_in, M)
    if skip_o:                                   # the caller runs the o_proj (tensor-parallel form: o_tp)
        return o_in, selection
    if O_GSPLIT:
        k["o"](L.w_o.view(-1), o_in, attended.view(-1), opart, ocnt, M)
    else:
        k["o"](L.w_o.view(-1), o_in, attended.view(-1), M)
    return attended, selection
