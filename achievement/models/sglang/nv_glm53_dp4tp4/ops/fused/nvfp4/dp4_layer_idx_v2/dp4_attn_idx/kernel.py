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
KC_EARLY = int(os.environ.get("KC_EARLY", "0"))
                                                  # launch it only after Q-B has completed (no early trigger).
KC_SMEM2 = int(os.environ.get("KC_SMEM2", str(64 * 1024)))
KC_SMEM_HI = int(os.environ.get("KC_SMEM_HI", str(60 * 1024)))


def _rng(name, default):
    """A per-width gate: 'lo:hi' rows per rank (inclusive) from the env, else default."""
    v = os.environ.get(name)
    return tuple(int(x) for x in v.split(":")) if v else default


def _in(rng, M):
    return rng[0] <= M <= rng[1]


KC2_RNG = _rng("KC2_RNG", (100000, 100000))    # the w_kc GEMM on 2 stages (KC_SMEM2 / KC_SMEM_HI) off the Q2P
                                                # path (its side w_kc has 2 stages): unused while Q2P covers every M
KCQ_RNG = _rng("KCQ_RNG", (1, 128))             # GemmKcQ (w_kc + MLA query quantization), when KCQ, off Q2P
QKVW_RNG = _rng("QKVW_RNG", (1, 192))           # wk | wp folded into the q_a | kv_a GEMM (one GEMM over u), when QKVW
QKVW_KS_RNG = _rng("QKVW_KS_RNG", (1, 120))
                                                # at tm 64 (the 64-row tiles out of the one 128-row copy, of128)
NFAST_RNG = _rng("NFAST_RNG", (49, 192))        # MlaCombine's one-round fast path (M > COMB_F_MAXM)


def _kc_smem(M):
    return KC_SMEM_HI if _in(KC2_RNG, M) else KC_SMEM


Q2P = int(os.environ.get("Q2P", "1"))
Q2P_RNG = _rng("Q2P_RNG", (1, 192))
Q2P_SM = int(os.environ.get("Q2P_SM", "24"))
# short batches (block-table width W <= Q2P_WSHORT pages: every request <= 64 W keys, a short indexer) give the side
# stream more SMs: its q_b stream would otherwise outlast the score + finish
Q2P_SM_SHORT = int(os.environ.get("Q2P_SM_SHORT", "56"))
Q2P_WSHORT = int(os.environ.get("Q2P_WSHORT", "256"))
Q2P_WMS = int(os.environ.get("Q2P_WMS", "4"))
Q2P_KC_SMEM = int(os.environ.get("Q2P_KC_SMEM", str(60 * 1024)))
Q2P_LATE = int(os.environ.get("Q2P_LATE", "1"))   # the wq_b GEMM launches the score at its end (late_trigger)


def _q2p(M):
    return bool(Q2P) and _in(Q2P_RNG, M)


def _q2p_sm(W):
    return Q2P_SM_SHORT if W <= Q2P_WSHORT else Q2P_SM


def _score_grid(M, W):
    """CTAs of the index score kernel (its begin_forward schedule is made for the same count)."""
    return _DEV["sms"] - _q2p_sm(W) if _q2p(M) else _DEV["sms"]


Q2_PLAIN = int(os.environ.get("Q2_PLAIN", "1"))  # q2 as a plain GEMM + QPrepKernel (else the fused PrepEpi epilogue)
Q2_SK = int(os.environ.get("Q2_SK", "1"))        # the plain q2 as GemmStreamK (one wave; wq_b tiles canonical full-K)
O_2CTA = 1            # o_proj with the 2-CTA MMA (Gemm2Cta) from npad O_2CTA_MIN (bitwise the 1-CTA kernel's output;
O_2CTA_MIN = int(os.environ.get("O_2CTA_MIN", "176"))  # 1-CTA / 2-CTA us at M = 144: 39.2 / 39.1, 176: 42.2 / 41.2, 208: 44.2 / 43.1, 240: 49.3 / 44.7)
SCORE_DIAG = int(os.environ.get("SCORE_DIAG", "0"))   # DIAGNOSTIC (wrong output): idx_scores diag modes
SCORE_IP = 0          # index score epilogue: 1 item-parallel (2 warpgroups), 0 row-parallel (3 warpgroups x 2 rows)
WTILED = 1
KVW_KS2 = {90, 102, 108, 114, 120, 126, 132, 138, 150, 156, 162, 168, 174, 180, 186}


# a batch whose every row selects all its keys (W * 64 <= 2048: the block table's width bounds every position) needs no
# index scores: the Q-B GEMM skips wq_b, QPrepSelKernel writes the q rope + the identity selection, no score / top-k
SHORTPATH = int(os.environ.get("SHORTPATH", "1"))
MLA_PFN = int(os.environ.get("MLA_PFN", "0"))
COMB_F_MAXM = int(os.environ.get("COMB_F_MAXM", "48"))   # MlaCombineF up to this many rows
# the MLA query's quantization consumes the w_kc GEMM's output through a done counter, before its PDL wait (which
# the b_prewait GEMM only passes once the top-k finish completed): off the critical path; the combine re-zeroes it
QQ_EARLY = int(os.environ.get("QQ_EARLY", "1"))
# the w_kc GEMM fused with the MLA query's quantization (idx_gemm.GemmKcQ: 4-tile clusters per head exchange the
# per-row maxima; no BF16 qabs, no QQuantKernel launch), for rows <= 128 (the epilogue's 128 threads own one row each)
KCQ = int(os.environ.get("KCQ", "0"))   # (off the Q2P path only: unused while Q2P covers every M)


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
QKVW = int(os.environ.get("QKVW", "1"))
QKVW_KS = int(os.environ.get("QKVW_KS", "6"))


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
          gsplit=False, smem=224 * 1024, tm=128, pdl=True, of128=False):
    if push is None:
        push = 0 if (ksplit >= 6 and npad >= 96) else 2
    gsplit = bool(gsplit) and ksplit > 1
    key = ("gemm", name, N, npad, ksplit, push, msplit, b_prewait, WTILED, gsplit, smem, tm, pdl, of128)
    fn = _KERNELS.get(key)
    if fn is None:
        g = gemm.GemmSwapAB(N, K, ld_x, kx, ld_y, npad, ksplit, group_tiles, group_kb, push=push, wtiled=bool(WTILED),
                            msplit=msplit, b_prewait=b_prewait, gsplit=gsplit, smem_budget=smem, tm=tm, pdl=pdl,
                            of128=of128)
        if gsplit:
            fn = common.compile_fn(g.call_gs, common.flat(BFloat16), common.flat(BFloat16), common.flat(BFloat16),
                                   common.flat(Float32), common.flat(Int32), Int32(1))
        else:
            fn = common.compile_fn(g, common.flat(BFloat16), common.flat(BFloat16), common.flat(BFloat16), Int32(1))
        _KERNELS[key] = fn
    return fn


def _side(dev):
    ent = _DEV.get(("side", dev))
    if ent is None:
        import cuda.bindings.driver as cu
        with torch.cuda.device(dev):
            torch.cuda.current_stream(dev)                  # (the device's primary context is current)
            err, h = cu.cuStreamCreate(int(cu.CUstream_flags.CU_STREAM_NON_BLOCKING))
            assert err == cu.CUresult.CUDA_SUCCESS, err
            side = torch.cuda.ExternalStream(int(h), device=dev)
        ent = _DEV[("side", dev)] = (side, torch.cuda.Event(), torch.cuda.Event(), h)
    return ent[:3]


def _kernel(key, factory, *fakes):
    fn = _KERNELS.get(key)
    if fn is None:
        fn = common.compile_fn(factory(), *fakes)
        _KERNELS[key] = fn
    return fn


class _Layer:

    def __init__(self, target, layer):
        ix = layer.indexer
        assert WTILED, "the kernels read the tiled copies"
        qkvw = torch.cat((layer.fused_qkv_a, ix.wk_weights_proj), dim=0)      # q_a | kv_a | wk | weights_proj
        assert qkvw.shape == (front.U_WIDTH, 6144)
        self.w_qkvw = gemm.tile_weights(qkvw)                                 # [22, 96, 128, 64]: rows 0 .. 2815
        del qkvw
        self.w_qa = self.w_qkvw[:16]                   # q_a (rows 0 .. 2047): tiles 0 .. 15 -- a view
        self.w_kvw = self.w_qkvw[16:]                  # kv_a | wk | wp (rows 2048 .. 2783): tiles 16 .. 21 -- a view
        self.w_q2 = gemm.tile_weights(torch.cat((layer.q_b, ix.wq_b), dim=0))            # q_b | wq_b [20480, 2048]
        self.w_kc = gemm.tile_weights(layer.w_kc.transpose(1, 2).reshape(-1, layer.w_kc.shape[1]))  # [64 * 512, 192]
        self.w_vc = gemm.tile_weights(layer.w_vc.transpose(1, 2).reshape(-1, layer.w_vc.shape[1]))  # [64 * 256, 512]
        self.w_o = gemm.tile_weights(layer.o_proj)                                         # [6144, 16384]
        self.w_oks = {}                                # G -> this rank's K slice of w_o, a view (prepare_ks)
        self.nw = torch.cat((layer.q_a_norm.float(), layer.kv_a_norm.float())).contiguous()
        self.lnw = ix.k_norm_w.float().contiguous()
        self.lnb = ix.k_norm_b.float().contiguous()
        self.ln_eps = float(ix.k_norm_eps)
        assert self.w_qa.shape[0] == 16 and self.w_kvw.shape[0] == (front.U_WIDTH - 2048 + 127) // 128
        assert self.w_q2.shape[0] == front.V_WIDTH // 128
        assert self.w_kc.shape[0] == HEADS * 512 // 128 and self.w_vc.shape[0] == HEADS * 256 // 128
        assert self.w_o.shape[0] == 6144 // 128
        for name in ("w_qkvw", "w_qa", "w_kvw", "w_q2", "w_kc", "w_vc", "w_o"):
            assert getattr(self, name).is_contiguous(), name


def prepare(target) -> None:
    global _FORWARD_PLAN
    _FORWARD_PLAN = None
    dev = target.layers[0].q_a_norm.device
    _DEV["dev"] = dev
    _DEV["sms"] = torch.cuda.get_device_properties(dev).multi_processor_count
    for i, layer in enumerate(target.layers):
        adopted = _BY_ID.get(getattr(layer, "layer_id", None))     # made by weights_for before SGLang's were released
        _LAYERS[i] = adopted if adopted is not None else _Layer(target, layer)


# --------------------------------------------------------------------------------------- the engine's weight hand-over
_BY_ID = {}


def weights_for(layer):
    """One layer's copies as prepare() makes them, from the layer namespace's SGLang tensors -- made one layer at a
    time at load, so SGLang's own can be released right after (adopt() keeps them for prepare())."""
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
    """SGLang's tensors from the layer's copies, into ``dst`` (fused_qkv_a [2624, 6144], wk_weights_proj [160, 6144],
    q_b [16384, 2048], wq_b [4096, 2048], kc [64, 512, 192] = w_kc transposed, vc [64, 256, 512] = w_vc transposed,
    o_proj [6144, 16384]; all contiguous): the copies are lossless and invertible."""
    _untile_rows(dst.fused_qkv_a, L.w_qkvw)
    _untile_rows(dst.wk_weights_proj, L.w_qkvw, dst.fused_qkv_a.shape[0])
    _untile_rows(dst.q_b, L.w_q2)
    _untile_rows(dst.wq_b, L.w_q2, dst.q_b.shape[0])
    _untile_rows(dst.kc.view(-1, dst.kc.shape[-1]), L.w_kc)
    _untile_rows(dst.vc.view(-1, dst.vc.shape[-1]), L.w_vc)
    _untile_rows(dst.o_proj, L.w_o)


def check_restore(target, i=0) -> bool:
    """Self-check (tools, not run()): layer i's copies restored equal SGLang's tensors bit for bit."""
    from types import SimpleNamespace
    layer, L = target.layers[i], _LAYERS[i]
    ix = layer.indexer
    dst = SimpleNamespace(fused_qkv_a=torch.empty_like(layer.fused_qkv_a), wk_weights_proj=torch.empty_like(ix.wk_weights_proj),
                          q_b=torch.empty_like(layer.q_b), wq_b=torch.empty_like(ix.wq_b),
                          kc=torch.empty(HEADS, 512, 192, dtype=layer.w_kc.dtype, device=layer.w_kc.device),
                          vc=torch.empty(HEADS, 256, 512, dtype=layer.w_vc.dtype, device=layer.w_vc.device),
                          o_proj=torch.empty_like(layer.o_proj))
    restore(L, dst)
    return (torch.equal(dst.fused_qkv_a, layer.fused_qkv_a) and torch.equal(dst.wk_weights_proj, ix.wk_weights_proj)
            and torch.equal(dst.q_b, layer.q_b) and torch.equal(dst.wq_b, ix.wq_b)
            and torch.equal(dst.kc.transpose(1, 2), layer.w_kc) and torch.equal(dst.vc.transpose(1, 2), layer.w_vc)
            and torch.equal(dst.o_proj, layer.o_proj))


def begin_forward(target, positions, out_cache_loc, seq_lens, block_table) -> None:
    global _FORWARD_PLAN
    if not _LAYERS:
        prepare(target)
    multiprocessors = _score_grid(positions.numel(), block_table.shape[1])
    schedule = _scratch("score_schedule", _DEV["sms"] * 4, torch.int32, seq_lens.device)
    plan = _kernel(("score_plan", multiprocessors), lambda: planning.ScorePlan(multiprocessors),
                   common.flat(Int32), common.flat(Int32), Int32(1))
    plan(seq_lens, schedule, seq_lens.numel())
    _FORWARD_PLAN = schedule


def _plan_kernels(M, B, n, W, ln_eps, eps, scale):
    npad = _bucket(M)
    sms = _DEV["sms"]
    k = {}
    qkvw = bool(QKVW) and _in(QKVW_RNG, M)
    if QKV and qkvw:
        if QKVW_KS and _in(QKVW_KS_RNG, M):
            k["qa"] = _gemm("qkvwks", front.U_WIDTH, 6144, 6144, 6144, front.U_WIDTH, npad, QKVW_KS, push=2)
        else:
            ms = QA_MS or QKV_MS
            qkv_npad = max(8, ((M + ms - 1) // ms + 7) // 8 * 8)
            k["qa"] = _gemm("qkvw64", front.U_WIDTH, 6144, 6144, 6144, front.U_WIDTH, qkv_npad, 1, push=0,
                            msplit=(M + qkv_npad - 1) // qkv_npad, tm=64, of128=True)
        k["qa_w"] = "w_qkvw"
        k["kvw"] = None
    else:
        # q_a alone (tiles 0 .. 15 of the one copy; tm 64 as half tiles), kv_a | wk | wp (tiles 16 .. 21) beside it
        qa_npad, qa_ms, qa_ks, qa_tm = _qa_plan(M)
        k["qa"] = _gemm("qa", 2048, 6144, 6144, 6144, front.U_WIDTH, qa_npad, qa_ks, push=0, msplit=qa_ms, tm=qa_tm,
                        of128=(qa_tm == 64))
        k["qa_w"] = "w_qa"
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
    k["allshort"] = bool(SHORTPATH) and W * 64 <= TOPK
    k["q2p"] = _q2p(M) and not k["allshort"]
    if k["allshort"]:
        k["q2b"] = _gemm("q2b", front.QB_WIDTH, 2048, 2048, 2048, front.V_WIDTH, npad, 1)
        k["qprep_sel"] = _kernel(("qprep_sel", bool(KC_EARLY)), lambda: front.QPrepSelKernel(bool(KC_EARLY)),
                                 common.flat(BFloat16),
                                 common.flat(Int64, align=8), common.flat(Float32), common.flat(BFloat16),
                                 common.flat(Int32), common.flat(Int32), Int32(1), Int32(1))
    key = ("q2prep", q2_npad, q2_ms, WTILED)
    if k["q2p"]:
        # the wq_b tiles (32 index heads) with the index query prep fused into the epilogue (PrepEpi: rope, FP8, gates;
        # QPrepKernel's arithmetic, bitwise), full K (canonical), wms row chunks -- at most the main stream's SMs
        wms = max(1, min(Q2P_WMS, (sms - _q2p_sm(W)) // 32))
        w_npad = max(8, ((M + wms - 1) // wms + 7) // 8 * 8)
        w_ms = (M + w_npad - 1) // w_npad
        key = ("q2w_prep", w_npad, w_ms, Q2P_LATE)
        if key not in _KERNELS:
            g = gemm.GemmSwapAB(front.V_WIDTH - front.QB_WIDTH, 2048, 2048, 2048, front.V_WIDTH, w_npad, 1,
                                prep=front.PrepEpi(IDX_Q_GATE, tile_off=front.Q_TILES), wtiled=bool(WTILED), msplit=w_ms,
                                late_trigger=bool(Q2P_LATE))
            _KERNELS[key] = common.compile_fn(g.call_prep, common.flat(BFloat16), common.flat(BFloat16),
                                              common.flat(BFloat16), common.flat(Int64, align=8), common.flat(Float32),
                                              common.flat(BFloat16), common.flat(Float8E4M3FN), common.flat(Float32),
                                              common.flat(BFloat16), Int32(1))
        k["q2w"] = _KERNELS[key]
        s2 = _q2p_sm(W)
        key = ("q2b", npad, s2, WTILED)
        if key not in _KERNELS:
            g = gemm.GemmStreamK(front.QB_WIDTH, 2048, 2048, 2048, front.V_WIDTH, npad, s2, 0, wtiled=bool(WTILED))
            _KERNELS[key] = common.compile_fn(g.call_gs, common.flat(BFloat16), common.flat(BFloat16),
                                              common.flat(BFloat16), common.flat(Float32), common.flat(Int32), Int32(1))
        k["q2b"] = _KERNELS[key]
    elif Q2_PLAIN and Q2_SK:
        key = ("q2sk", npad, sms, WTILED)
        if key not in _KERNELS:
            g = gemm.GemmStreamK(front.V_WIDTH, 2048, 2048, 2048, front.V_WIDTH, npad, sms, 32, wtiled=bool(WTILED))
            _KERNELS[key] = common.compile_fn(g.call_gs, common.flat(BFloat16), common.flat(BFloat16),
                                              common.flat(BFloat16), common.flat(Float32), common.flat(Int32), Int32(1))
        k["q2"] = _KERNELS[key]
    elif Q2_PLAIN:
        k["q2"] = _gemm("q2", front.V_WIDTH, 2048, 2048, 2048, front.V_WIDTH, q2_npad, 1, msplit=q2_ms)
    if Q2_PLAIN and not k["q2p"]:
        k["qprep"] = _kernel(("qprep",), lambda: front.QPrepKernel(IDX_Q_GATE), common.flat(BFloat16),
                             common.flat(BFloat16), common.flat(Int64, align=8), common.flat(Float32),
                             common.flat(Float8E4M3FN), common.flat(Float32), common.flat(BFloat16), Int32(1))
    elif not k["q2p"] and key not in _KERNELS:
        g = gemm.GemmSwapAB(front.V_WIDTH, 2048, 2048, 2048, front.V_WIDTH, q2_npad, 1, prep=front.PrepEpi(IDX_Q_GATE),
                            wtiled=bool(WTILED), msplit=q2_ms)
        _KERNELS[key] = common.compile_fn(g.call_prep, common.flat(BFloat16), common.flat(BFloat16),
                                          common.flat(BFloat16), common.flat(Int64, align=8), common.flat(Float32),
                                          common.flat(BFloat16), common.flat(Float8E4M3FN), common.flat(Float32),
                                          common.flat(BFloat16), Int32(1))
    if not Q2_PLAIN and not k["q2p"]:
        k["q2"] = _KERNELS[key]
    # w_kc: 256 tiles of 3 k-blocks -- a budget of 2 stages lets 2 CTAs share an SM (all 256 resident at once)
    # b_prewait: q_b (q2's output) is >= 5 grids back, so the whole w_kc GEMM runs before its PDL wait, on the SMs
    # the latency-bound top-k finish leaves idle
    k["kcq"] = None
    if KCQ and npad <= 128 and _in(KCQ_RNG, M) and not k["q2p"]:
        prewait = not (k["allshort"] and KC_EARLY)
        kc_smem = KC_SMEM2 if (not k["allshort"] and _in(KC2_RNG, M)) else KC_SMEM
        key = ("kcq", npad, kc_smem, scale, prewait)
        if key not in _KERNELS:
            g = gemm.GemmKcQ(npad, scale, front.V_WIDTH, front.QB_WIDTH, smem_budget=kc_smem, prewait=prewait)
            _KERNELS[key] = common.compile_fn(g.call_kcq, common.flat(BFloat16), common.flat(BFloat16),
                                              common.flat(Float8E4M3FN), common.flat(Float32), Int32(1))
        k["kcq"] = _KERNELS[key]
    if k["q2p"]:
        # on the side stream right after the q_b GEMM (its input): the plain form, activations after the PDL wait
        k["kc"] = _gemm("kc", HEADS * 512, 192, front.V_WIDTH, front.QB_WIDTH, HEADS * 512, npad, 1, group_tiles=4,
                        group_kb=4, smem=Q2P_KC_SMEM, pdl=False)
    elif QQ_EARLY:
        kc_smem = _kc_smem(M)
        key = ("kc_ctr", npad, kc_smem)
        if key not in _KERNELS:
            g = gemm.GemmSwapAB(HEADS * 512, 192, front.V_WIDTH, front.QB_WIDTH, HEADS * 512, npad, 1, group_tiles=4,
                                group_kb=4, push=2, wtiled=bool(WTILED), b_prewait=True, smem_budget=kc_smem,
                                done_ctr=True)
            _KERNELS[key] = common.compile_fn(g.call_ctr, common.flat(BFloat16), common.flat(BFloat16),
                                              common.flat(BFloat16), common.flat(Int32), Int32(1))
            _KERNELS[("kc_tiles", npad)] = g.ntiles
        k["kc"] = _KERNELS[key]
        k["kc_tiles"] = _KERNELS[("kc_tiles", npad)]
    else:
        k["kc"] = _gemm("kc", HEADS * 512, 192, front.V_WIDTH, front.QB_WIDTH, HEADS * 512, npad, 1, group_tiles=4,
                        group_kb=4, smem=_kc_smem(M), b_prewait=True)
    # w_vc (8 k-blocks per head): above 128 rows, two row chunks at a 110 KB smem budget -- 256 CTAs at 2 per SM in
    # one wave, each with all its k-blocks nearly in flight (at npad 240 one CTA per tile held only 4 of 8)
    vc_ms = 2 if M > 128 else 1
    k["vc"] = _gemm("vc", HEADS * 256, 512, HEADS * 512, HEADS * 512, HEADS * 256, _bucket((M + vc_ms - 1) // vc_ms), 1,
                    group_tiles=2, group_kb=8, msplit=vc_ms, smem=110 * 1000 if vc_ms > 1 else 224 * 1024)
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
    sg = _score_grid(M, W)
    k["score"] = _kernel(("score_planned", n, sg, SCORE_IP, SCORE_DIAG),
                         lambda: scores.ScoreKernel(n, sg, ip=bool(SCORE_IP), planned=True, diag=SCORE_DIAG).call_planned,
                         common.flat(Float8E4M3FN), common.flat(Float32), common.flat(Float8E4M3FN), common.flat(Float32),
                         common.flat(Int32), common.flat(Int32), common.flat(Int32), common.flat(Int32),
                         common.flat(Int32), Int32(1), Int32(1))
    sel_fakes = (common.flat(Int32), common.flat(Int32), common.flat(Int32), common.flat(Int32), common.flat(Int32),
                 common.flat(Int32), Int32(1), Int32(1))
    # short-row select (the finish selects rows of <= 10240 keys from their keys, before its PDL wait; the collect
    # only takes the longer rows): for every B -- was B <= 2 (short-bs40 322 -> 307 us, eq4k-bs40 324 -> 308)
    short = True
    cg = _score_grid(M, W)       # the main stream's SMs only (q2p: its CTAs took the side SMs once q_b exited)
    key = ("collect", n, cg, short)
    if key not in _KERNELS:
        ck = topk.CollectKernel(n, cg, short=short)
        _KERNELS[key] = common.compile_fn(ck, *sel_fakes)
    k["collect"] = _KERNELS[key]
    # every row short (L <= W * 64 <= SHORT; W is the block table's width, a host int): no collect launch
    k["alone"] = short and W * 64 <= topk.SHORT
    k["finish"] = _kernel(("finish", n, short, k["alone"]), lambda: topk.FinishKernel(n, short, k["alone"]),
                          *sel_fakes)
    if k["q2p"]:
        k["qquant"] = _kernel(("qquant_rope0", scale), lambda: front.QQuantKernel(scale, 0, rope=True).call_rope,
                              common.flat(BFloat16), common.flat(Float8E4M3FN), common.flat(Float32),
                              common.flat(Int32), common.flat(BFloat16), common.flat(Int64, align=8),
                              common.flat(Float32), common.flat(BFloat16), Int32(1))
    elif QQ_EARLY:
        nt = k["kc_tiles"]
        k["qquant"] = _kernel(("qquant_ctr", scale, nt), lambda: front.QQuantKernel(scale, nt).call_ctr,
                              common.flat(BFloat16), common.flat(Float8E4M3FN), common.flat(Float32),
                              common.flat(Int32), Int32(1))
    else:
        k["qquant"] = _kernel(("qquant", scale), lambda: front.QQuantKernel(scale),
                              common.flat(BFloat16), common.flat(Float8E4M3FN), common.flat(Float32), Int32(1))
    mg = int(os.environ.get("MLA_G", "0")) or sms        # DIAGNOSTIC: persistent CTAs of the MLA
    pfn = _mla_pfn(M)
    pf = (6144 // 128, HEADS * 256 // 64, KS_O, pfn)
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
    nf = (not fc) and _in(NFAST_RNG, M)

    def _comb(rst):
        return mla.MlaCombineF(mg, rst) if fc else mla.MlaCombine(mg, rst, nfast=nf)
    if QQ_EARLY and not k["q2p"]:
        k["mlac"] = _kernel(("mlac_rst", mg, fc, nf), lambda: _comb(True).call_rst,
                            common.flat(Int64, align=8), common.flat(BFloat16), common.flat(Float16),
                            common.flat(Float32), common.flat(Int32), Int32(1))
    else:
        k["mlac"] = _kernel(("mlac", mg, fc, nf), lambda: _comb(False),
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
KS_2CTA = int(os.environ.get("KS_2CTA", "1"))  # ... on the 2-CTA MMA (Gemm2CtaKS: half the gathered o_in per SM)
KS_2CTA_MAXM = int(os.environ.get("KS_2CTA_MAXM", "60"))


def prepare_ks(target, rank, groups):
    for i, layer in enumerate(target.layers):
        L = _LAYERS[i]
        L.w_oks = {}
        for G in groups:
            kg = HEADS * 256 // G
            lo = (rank % G) * kg
            assert lo % gemm.BK == 0
            L.w_oks[G] = L.w_o.view(-1)[(lo // gemm.BK) * 128 * gemm.BK:]


def o_ks(target, i, rank, M, G, gok, rk_ptrs, kmax):
    """The K-split o_proj of mid batches (rank `rank`, group of G): this rank's FP32 partial over its K slice for the
    group's G M rows (gok: [G M, 16384 / G], member o's rows at [o M, (o + 1) M)), each row's partial pushed into its
    owner's receive slots (idx_gemm.GemmKS; dp4l_comm.KSeamP sums them)."""
    L = _LAYERS[i]
    dev = gok.device
    Mt = G * M
    npad = _bucket(Mt)
    two = bool(KS_2CTA) and M <= KS_2CTA_MAXM
    key = ("oks", npad, G, TPK_KS, kmax, two)
    if key not in _KERNELS:
        kbs = HEADS * 256 // gemm.BK            # the slice read in place from the whole tiled o_proj (prepare_ks)
        if two:
            g = gemm.Gemm2CtaKS(6144, HEADS * 256 // G, npad, TPK_KS, G, kmax, kb_stride=kbs)
        else:
            g = gemm.GemmKS(6144, HEADS * 256 // G, npad, TPK_KS, G, kmax, kb_stride=kbs)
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
    if k["kvw"] is None:
        pass                                     # (kv_a | wk | wp folded into the q_a GEMM: one GEMM over u)
    elif KVW_GSPLIT:
        k["kvw"](L.w_kvw.view(-1), x, u[k["kvw_off"]:], kpart, kcnt, M)
    else:
        k["kvw"](L.w_kvw.view(-1), x, u[k["kvw_off"]:], M)
    k["front"](u, L.nw, L.lnw, L.lnb, cs, positions, out_cache_loc, ql, kv8, ix8, ixf, state, M)
    if k["allshort"]:
        # every row selects its whole prefix: q_b only, the q rope + the identity selection, no index scores
        k["q2b"](L.w_q2.view(-1), ql, v, M)
        k["qprep_sel"](v, positions, cs, qr, bt, sel, M, W)
    else:
        if k["q2p"]:
            # the wq_b tiles + the index query prep here; the q_b tiles + w_kc + the MLA query on the side stream
            # (from the front's ql), joined before the MLA
            main = torch.cuda.current_stream()
            side, ev_fork, ev_join = _side(dev)
            ev_fork.record(main)
            k["q2w"](L.w_q2.view(-1)[front.Q_TILES * 2048 * 128:], ql, v, positions, cs, u, iq8, gates, qr, M)
            side.wait_event(ev_fork)
            with torch.cuda.stream(side):
                kcc = _scratch("kc_done", 16, torch.int32, dev, zero=True)    # (unused by the plain forms)
                k["q2b"](L.w_q2.view(-1), ql, v, q2part, q2cnt, M)
                k["kc"](L.w_kc.view(-1), v, qabs, M)
                k["qquant"](qabs, q8, qcq, kcc, v, positions, cs, qr, M)
                ev_join.record(side)
        elif Q2_PLAIN:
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
    if k["q2p"]:
        main.wait_event(ev_join)                     # the MLA query (side stream) is complete
    elif k["kcq"] is not None:
        kcc = _scratch("kc_done", 16, torch.int32, dev, zero=True)    # (the combine re-zeroes it: unused here)
        k["kcq"](L.w_kc.view(-1), v, q8, qcq, M)
    elif QQ_EARLY:
        kcc = _scratch("kc_done", 16, torch.int32, dev, zero=True)    # the w_kc GEMM's done counter (0 between calls)
        k["kc"](L.w_kc.view(-1), v, qabs, kcc, M)
        k["qquant"](qabs, q8, qcq, kcc, M)
    else:
        k["kc"](L.w_kc.view(-1), v, qabs, M)
        k["qquant"](qabs, q8, qcq, M)
    k["mla"](q8, qr, qcq, kv8, sel, positions, compp, part, pstat, L.w_o.view(-1), M)
    if QQ_EARLY and not k["q2p"]:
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
