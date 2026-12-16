"""GLM-5.3-NVFP4 full-indexer attention block at DP4 TP4 (attention TP 1: all 64 heads, the DP rank's own requests) for
verify batches of B requests x 6 rows over SGLang's paged FP8 pool (flashmla_kv: 656-byte KV rows), as CuTe-DSL kernels
(sibling files of this directory).

    run(target, i, pre, positions, out_cache_loc, seq_lens, block_table) -> (attended, selection)

Launch chain (all PDL, CUDA-graph capturable, every launch recomputes from its live inputs):
  1 gemm_qkv   u[:, :2624] = pre @ [q_a | kv_a]^T (M > 16): full K per CTA in 64-row weight tiles (tcgen05 M = 64:
               41 tiles x 3 row chunks), the canonical accumulation order -- bitwise the baseline's fused q_a | kv_a
               cuBLAS GEMM (the index query must be bitwise the baseline's, else the indexer's cancelling gates turn
               ulp-level differences into lost selections on flat rows); M <= 16: q_a alone with the 4-way split of
               dsv3_fused_a_gemm, kv_a in 1b
  1b gemm_kw   u[:, 2624:] = pre @ [wk | weights_proj]^T: split-K through global memory with cuBLAS's per-M split
               (bitwise the baseline's), row chunks in the SMs 1 leaves, concurrent with 1 (PDL wait at its end)
  2 front      q/kv latent RMSNorms, the 656-byte MLA KV row at its slot (E4M3 tiles + scales + BF16 rope), the index
               key (LN + rope + FP8) at its slot, zeroes the rows' selection state
  3 gemm_q2    v = q_lat @ [q_b | wq_b]^T, full K (canonical); its epilogue writes the index query (rope + FP8 +
               gates) and the MLA query rope part (BF16)
  4 score      FP8 index scores of every row against its own request's paged prefix (tcgen05, persistent) + histograms
  5 collect    level-0 radix cut: emit / candidate lists
  6 finish     per row: the exact rest of the top-2048 (one 16-bin level), short rows' identity selection, as slots
  7 gemm_kc    absorbed[h] = q_nope[h] @ w_kc[h] (BF16)
  7b qquant    the MLA query: per (row, head) E4M3 with one scale (+ qc, 1 / qs)
  8 mla        sparse MLA over the selected slots, 64 heads, persistent stream-K over all rows' 128-key tiles with
               FP16 partials merged by the last CTA of a row (idx_mla: tcgen05 FP8, cp.async row gather)
  9 gemm_vc    o_in[h] = compp[h] @ w_vc[h]
 10 gemm_o     attended = o_in @ o_proj^T
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch  # noqa: E402

from cutlass import BFloat16, Float16, Float8E4M3FN, Float32, Int32, Int64  # noqa: E402

from . import idx_common as common  # noqa: E402
from . import idx_front as front  # noqa: E402
from . import idx_gemm as gemm  # noqa: E402
from . import idx_mla as mla  # noqa: E402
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
# the GEMM weights pre-tiled (tile_weights); fixmem: GLM53_WEIGHT_LAYOUT=native -- SGLang's row-major tensors read in
# place (no copy: the views below), the default unless FM_WTILED says otherwise
NATIVE = os.environ.get('GLM53_WEIGHT_LAYOUT', 'relayout') == 'native'
WTILED = int(os.environ.get('FM_WTILED', '0' if NATIVE else '1'))
KVW_KS2 = {90, 102, 108, 114, 120, 126, 132, 138, 150, 156, 162, 168, 174, 180, 186}


MLA_PFN = int(os.environ.get("MLA_PFN", "0"))
COMB_F_MAXM = int(os.environ.get("COMB_F_MAXM", "48"))   # MlaCombineF up to this many rows
# the MLA query's quantization consumes the w_kc GEMM's output through a done counter, before its PDL wait (which
# the b_prewait GEMM only passes once the top-k finish completed): off the critical path; the combine re-zeroes it
QQ_EARLY = int(os.environ.get("QQ_EARLY", "1"))   # o_proj weight L2 prefetch from the MLA: 64 KB chunks per o_proj CTA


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
QKV_VIEW = int(os.environ.get("FM_QKV_VIEW", "1"))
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

_LAYERS = {}          # i -> per-layer prepared tensors
_KERNELS = {}         # compiled kernels by key
_SCRATCH = {}         # name -> tensor (grown, never freed while referenced by graphs)
_GRAVE = []
_OUT = {}             # M -> (attended, selection), shared by the layers (fixmem)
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
          gsplit=False, smem=224 * 1024, tm=128, of128=False):
    if push is None:
        push = 0 if (ksplit >= 6 and npad >= 96) else 2
    gsplit = bool(gsplit) and ksplit > 1
    key = ("gemm", name, N, npad, ksplit, push, msplit, b_prewait, WTILED, gsplit, smem, tm, of128)
    fn = _KERNELS.get(key)
    if fn is None:
        g = gemm.GemmSwapAB(N, K, ld_x, kx, ld_y, npad, ksplit, group_tiles, group_kb, push=push, wtiled=bool(WTILED),
                            msplit=msplit, b_prewait=b_prewait, gsplit=gsplit, smem_budget=smem, tm=tm,
                            of128=of128)
        if gsplit:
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


COPIED = [0]          # fixmem: bytes the native layout had to copy (two weights not adjacent in memory)


def _rows(a, b):
    """[a; b] (row-major, the same K): a view when b's rows follow a's in memory (fixmem's colocate: SGLang's tensors
    re-pointed into one buffer), else a copy (counted in COPIED)."""
    assert a.is_contiguous() and b.is_contiguous() and a.shape[1:] == b.shape[1:] and a.dtype == b.dtype
    if b.data_ptr() == a.data_ptr() + a.numel() * a.element_size() and a.untyped_storage().data_ptr() == \
            b.untyped_storage().data_ptr():
        out = torch.empty(0, dtype=a.dtype, device=a.device)
        return out.set_(a.untyped_storage(), a.storage_offset(), (a.shape[0] + b.shape[0],) + tuple(a.shape[1:]),
                        a.stride())
    COPIED[0] += (a.numel() + b.numel()) * a.element_size()
    return torch.cat((a, b), dim=0)


class _Layer:
    def __init__(self, target, layer):
        ix = layer.indexer
        self.w_qa = layer.fused_qkv_a[:2048].contiguous()
        if WTILED:
            self.w_kvw = torch.cat((layer.fused_qkv_a[2048:], ix.wk_weights_proj), dim=0).contiguous()
            self.w_q2 = torch.cat((layer.q_b, ix.wq_b), dim=0).contiguous()
        else:                                       # fixmem native: views of SGLang's (colocated) tensors
            self.w_kvw = _rows(layer.fused_qkv_a, ix.wk_weights_proj)[2048:]
            self.w_q2 = _rows(layer.q_b, ix.wq_b)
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
        if WTILED and QKV_VIEW and QKV and QA_TM == 128:
            # fixmem: one 128-row tiled copy of q_a | kv_a | wk | wp (2784 rows): w_qa its first 16 tiles, w_kvw the
            # other 6 (the same bytes as their own copies), w_qkv64 the whole of it read as 64-row tiles (of128)
            both = gemm.tile_weights(torch.cat((layer.fused_qkv_a, ix.wk_weights_proj), dim=0))
            assert both.shape[0] == 16 + self.w_kvw.shape[0] // 128 + (self.w_kvw.shape[0] % 128 > 0)
            self.w_qa64 = None
            self.w_qkv64 = both
            self.w_kw = gemm.tile_weights(ix.wk_weights_proj.contiguous())
            for name in ("w_q2", "w_kc", "w_vc", "w_o"):
                setattr(self, name, gemm.tile_weights(getattr(self, name)))
            self.w_qa, self.w_kvw = both[:16], both[16:]
        elif WTILED:
            # q_a also tiled by 64 rows (M > 16); the 128-row copy serves the M <= 16 split-K plan
            self.w_qa64 = gemm.tile_weights(self.w_qa, tm=64) if QA_TM == 64 else None
            self.w_qkv64 = gemm.tile_weights(layer.fused_qkv_a.contiguous(), tm=64) if QKV else None
            self.w_kw = gemm.tile_weights(ix.wk_weights_proj.contiguous()) if QKV else None
            for name in ("w_qa", "w_kvw", "w_q2", "w_kc", "w_vc", "w_o"):
                setattr(self, name, gemm.tile_weights(getattr(self, name)))
        else:
            # fixmem native: every GEMM reads SGLang's row-major tensor in place (w_qkv64: q_a | kv_a as 64-row MMA
            # tiles of the same rows; w_kw the fused wk | weights_proj)
            self.w_qa64 = self.w_qa if QA_TM == 64 else None
            self.w_qkv64 = layer.fused_qkv_a if QKV else None
            self.w_kw = ix.wk_weights_proj if QKV else None
            for name in ("w_qa", "w_kvw", "w_q2", "w_kc", "w_vc", "w_o", "w_qkv64", "w_kw"):
                t = getattr(self, name)
                assert t is None or t.is_contiguous(), name


def prepare(target) -> None:
    global _FORWARD_PLAN
    _FORWARD_PLAN = None
    dev = target.layers[0].q_a_norm.device
    _DEV["dev"] = dev
    _DEV["sms"] = torch.cuda.get_device_properties(dev).multi_processor_count
    for i, layer in enumerate(target.layers):
        adopted = _BY_ID.get(layer.layer_id)            # fixmem: made by weights_for before SGLang's were released
        _LAYERS[i] = adopted if adopted is not None else _Layer(target, layer)


# ------------------------------------------------------------------------------------------------------- fixmem
_BY_ID = {}


def weights_for(layer):
    """fixmem: one layer's copies as prepare() makes them, from the layer namespace's SGLang tensors -- made one layer
    at a time at load, so SGLang's own can be released right after (adopt() keeps them for prepare())."""
    assert WTILED, 'fixmem needs the tiled weights'
    return _Layer(None, layer)


def adopt(layer_id, L) -> None:
    _BY_ID[layer_id] = L


def _untile_rows(dst, W, r0=0):
    """tile_weights' inverse: rows [r0, r0 + dst.shape[0]) of the tiled copy W [nt, KB, tm, BK] into dst [rows, K]
    (contiguous), through views (no temporary)."""
    nt, kb, tm, bk = W.shape
    n = dst.shape[0]
    d = dst.view(n, kb, bk)
    r = r0
    while r < r0 + n:
        t, off = divmod(r, tm)
        if off == 0 and r + tm <= r0 + n:                  # a run of whole tiles
            cnt = (r0 + n - r) // tm
            d[r - r0:r - r0 + cnt * tm].view(cnt, tm, kb, bk).copy_(W[t:t + cnt].permute(0, 2, 1, 3))
            r += cnt * tm
        else:
            take = min(tm - off, r0 + n - r)
            d[r - r0:r - r0 + take].copy_(W[t, :, off:off + take].permute(1, 0, 2))
            r += take


def restore(L, dst) -> None:
    """fixmem: SGLang's tensors from the layer's copies, into ``dst`` (fused_qkv_a [2624, 6144], q_b [16384, 2048],
    kc [64, 512, 192] = w_kc's storage, vc [64, 256, 512] = w_vc's storage, o_proj [6144, 16384], wq_b [4096, 2048],
    wk_weights_proj [160, 6144]; all contiguous)."""
    _untile_rows(dst.fused_qkv_a[:2048], L.w_qa)
    _untile_rows(dst.fused_qkv_a[2048:], L.w_kvw)
    _untile_rows(dst.wk_weights_proj, L.w_kvw, dst.fused_qkv_a.shape[0] - 2048)
    _untile_rows(dst.q_b, L.w_q2)
    _untile_rows(dst.wq_b, L.w_q2, dst.q_b.shape[0])
    _untile_rows(dst.kc.view(-1, dst.kc.shape[-1]), L.w_kc)
    _untile_rows(dst.vc.view(-1, dst.vc.shape[-1]), L.w_vc)
    _untile_rows(dst.o_proj, L.w_o)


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
                        msplit=(M + qkv_npad - 1) // qkv_npad, tm=64, of128=bool(QKV_VIEW and WTILED))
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
        key = ("kc_ctr", npad, KC_SMEM, WTILED)
        if key not in _KERNELS:
            g = gemm.GemmSwapAB(HEADS * 512, 192, front.V_WIDTH, front.QB_WIDTH, HEADS * 512, npad, 1, group_tiles=4,
                                group_kb=4, push=2, wtiled=bool(WTILED), b_prewait=True, smem_budget=KC_SMEM,
                                done_ctr=True)
            _KERNELS[key] = common.compile_fn(g.call_ctr, common.flat(BFloat16), common.flat(BFloat16),
                                              common.flat(BFloat16), common.flat(Int32), Int32(1))
            _KERNELS[("kc_tiles", npad, WTILED)] = g.ntiles
        k["kc"] = _KERNELS[key]
        k["kc_tiles"] = _KERNELS[("kc_tiles", npad, WTILED)]
    else:
        k["kc"] = _gemm("kc", HEADS * 512, 192, front.V_WIDTH, front.QB_WIDTH, HEADS * 512, npad, 1, group_tiles=4,
                        group_kb=4, smem=KC_SMEM, b_prewait=True)
    # w_vc (8 k-blocks per head): above 128 rows, two row chunks at a 110 KB smem budget -- 256 CTAs at 2 per SM in
    # one wave, each with all its k-blocks nearly in flight (at npad 240 one CTA per tile held only 4 of 8)
    vc_ms = 2 if M > 128 else 1
    k["vc"] = _gemm("vc", HEADS * 256, 512, HEADS * 512, HEADS * 512, HEADS * 256, _bucket((M + vc_ms - 1) // vc_ms), 1,
                    group_tiles=2, group_kb=8, msplit=vc_ms, smem=110 * 1000 if vc_ms > 1 else 224 * 1024)
    if O_2CTA and npad >= O_2CTA_MIN:
        key = ("o2cta", npad, KS_O, WTILED)
        if key not in _KERNELS:
            g = gemm.Gemm2Cta(6144, HEADS * 256, HEADS * 256, HEADS * 256, 6144, npad, KS_O, wtiled=bool(WTILED))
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
    k["score"] = _kernel(("score_planned", n, sms, SCORE_IP, SCORE_DIAG),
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
    if QQ_EARLY:
        nt = k["kc_tiles"]
        k["qquant"] = _kernel(("qquant_ctr", scale, nt), lambda: front.QQuantKernel(scale, nt).call_ctr,
                              common.flat(BFloat16), common.flat(Float8E4M3FN), common.flat(Float32),
                              common.flat(Int32), Int32(1))
    else:
        k["qquant"] = _kernel(("qquant", scale), lambda: front.QQuantKernel(scale),
                              common.flat(BFloat16), common.flat(Float8E4M3FN), common.flat(Float32), Int32(1))
    mg = int(os.environ.get("MLA_G", "0")) or sms        # DIAGNOSTIC: persistent CTAs of the MLA
    pfn = _mla_pfn(M)
    pf = (6144 // 128, HEADS * 256 // 64, KS_O, pfn, 0 if WTILED else 1)   # fixmem: row-major o_proj (native)
    key = ("mla", mg, pf)
    if key not in _KERNELS:
        _KERNELS[key] = common.compile_fn(mla.MlaStreamK(mg, pf).call_pf,
                                          common.flat(Float8E4M3FN), common.flat(BFloat16), common.flat(Float32),
                                          common.flat(Float8E4M3FN), common.flat(Int32), common.flat(Int64, align=8),
                                          common.flat(BFloat16), common.flat(Float16), common.flat(Float32),
                                          common.flat(BFloat16), Int32(1))
    k["mla"] = _KERNELS[key]
    # small widths (rows split over many CTAs, the merge on the critical path): the all-loads-in-flight merge
    fc = M <= COMB_F_MAXM
    if QQ_EARLY:
        k["mlac"] = _kernel(("mlac_rst", mg, fc), lambda: (mla.MlaCombineF if fc else mla.MlaCombine)(mg, True).call_rst,
                            common.flat(Int64, align=8), common.flat(BFloat16), common.flat(Float16),
                            common.flat(Float32), common.flat(Int32), Int32(1))
    else:
        k["mlac"] = _kernel(("mlac", mg, fc), lambda: (mla.MlaCombineF if fc else mla.MlaCombine)(mg),
                            common.flat(Int64, align=8), common.flat(BFloat16), common.flat(Float16),
                            common.flat(Float32), Int32(1))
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
    key = ("otp", npad, TP_KS, bool(lam), bool(cum), WTILED)
    if key not in _KERNELS:
        g = gemm.GemmTP(TP_TILES * 128, HEADS * 256, HEADS * 256, HEADS * 256, 6144, npad, TP_KS, wtiled=bool(WTILED),
                        lam_out=bool(lam),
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
            # fixmem: read in place -- tiled, the slice's first k-block of tile 0 in the whole tiled o_proj, the GEMM
            # striding a tile's HEADS * 256 / BK k-blocks (GemmKS kb_stride); row-major (native), the slice's first
            # column, rows HEADS * 256 apart (w_ld): the same bytes, no copy
            L.w_oks[G] = L.w_o.view(-1)[(lo // gemm.BK * 128 * gemm.BK) if WTILED else lo:]


def o_ks(target, i, rank, M, G, gok, rk_ptrs, kmax):
    """The K-split o_proj of mid batches (rank `rank`, group of G): this rank's FP32 partial over its K slice for the
    group's G M rows (gok: [G M, 16384 / G], member o's rows at [o M, (o + 1) M)), each row's partial pushed into its
    owner's receive slots (idx_gemm.GemmKS; dp4l_comm.KSeamP sums them)."""
    L = _LAYERS[i]
    dev = gok.device
    Mt = G * M
    npad = _bucket(Mt)
    key = ("oks", npad, G, TPK_KS, kmax, "kbs", WTILED)
    if key not in _KERNELS:
        stride = dict(kb_stride=HEADS * 256 // gemm.BK) if WTILED else dict(wtiled=False, w_ld=HEADS * 256)
        g = gemm.GemmKS(6144, HEADS * 256 // G, npad, TPK_KS, G, kmax, **stride)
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
    q8 = _scratch("q8", M * HEADS * 512, FP8, dev)
    qcq = _scratch("qcq", M * 2 * HEADS, torch.float32, dev)
    sms = _DEV["sms"]
    part = _scratch("part", 2 * 160 * HEADS * 512, torch.float16, dev)
    pstat = _scratch("pstat", 2 * 160 * HEADS * 2, torch.float32, dev)
    o_in = _scratch("o_in", M * HEADS * 256, torch.bfloat16, dev)
    opart = _scratch("opart", KS_O * M * 6144, torch.float32, dev)     # [KS_O, 48 tiles, M, 128]
    ocnt = _scratch("ocnt", 64, torch.int32, dev, zero=True)
    kpart = _scratch("kpart", 4 * 6 * M * 128, torch.float32, dev)     # [ks, 6 tiles, M, 128]
    kcnt = _scratch("kcnt", 64, torch.int32, dev, zero=True)
    q2part = _scratch("q2part", 128 * M * 128, torch.float32, dev)     # [128 q_b tiles, M, 128]
    q2cnt = _scratch("q2cnt", 128, torch.int32, dev, zero=True)
    # fixmem: one (attended, selection) per row count for every layer -- attended is consumed by this layer's seam,
    # the selection by the shared layers before the next full-indexer layer overwrites it (stream order)
    out = _OUT.get(M)
    if out is None:
        out = (torch.empty(M, 6144, dtype=torch.bfloat16, device=dev), torch.empty(M, TOPK, dtype=torch.int32, device=dev))
        _OUT[M] = out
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
    if QQ_EARLY:
        kcc = _scratch("kc_done", 16, torch.int32, dev, zero=True)    # the w_kc GEMM's done counter (0 between calls)
        k["kc"](L.w_kc.view(-1), v, qabs, kcc, M)
        k["qquant"](qabs, q8, qcq, kcc, M)
    else:
        k["kc"](L.w_kc.view(-1), v, qabs, M)
        k["qquant"](qabs, q8, qcq, M)
    k["mla"](q8, qr, qcq, kv8, sel, positions, compp, part, pstat, L.w_o.view(-1), M)
    if QQ_EARLY:
        k["mlac"](positions, compp, part, pstat, kcc, M)
    else:
        k["mlac"](positions, compp, part, pstat, M)
    k["vc"](L.w_vc.view(-1), compp, o_in, M)
    if skip_o:                                   # the caller runs the o_proj (tensor-parallel form: o_tp)
        return o_in, selection
    if O_GSPLIT:
        k["o"](L.w_o.view(-1), o_in, attended.view(-1), opart, ocnt, M)
    else:
        k["o"](L.w_o.view(-1), o_in, attended.view(-1), M)
    return attended, selection
