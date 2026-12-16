"""Kernels are compiled once per M with fake tensors (no device needed), TVM-FFI convention: the compiled functions take
torch tensors directly and launch on torch's current stream (CUDA-graph capturable).
"""
from __future__ import annotations

import torch

import cutlass.cute as cute
from cutlass import BFloat16, Float8E4M3FN, Float32, Int32, Int64

from .attn_full import build as B
from .attn_full import kernels as K
from .attn_full import spec, fp8

TUNE = B.TUNE
TUNE['frs_short_keys'] = 1          # short binding slice rows (2048 <= p' < 16384) select over keys + the pass's level-0 histogram
FP8 = torch.float8_e4m3fn

_KERNELS = {}                       # (M, cap_full, cap_slice, rank, world) -> dict
_PACK_W = {}                        # (batch, n_out, kin) -> compiled PackWeightBf16
PUSH_HID = 0
QKV_SPLIT = None
QKV_SPLIT_WD = 16


def _flat(dtype, n, align=16):
    return cute.runtime.make_fake_compact_tensor(dtype, (n,), stride_order=(0,), assumed_align=align)


def _compile(obj, *fakes):
    return B._compile(obj, *fakes)


def metadata(target, layer, M: int) -> dict:
    cfg, ix = target.cfg, layer.indexer
    return dict(hidden=cfg.hidden, q_lora=cfg.q_lora, kv_lora=cfg.kv_lora, rope=cfg.rope, nope=cfg.nope, v_dim=cfg.v_dim,
                local_heads=target.local_heads, softmax_scale=float(target.softmax_scale), eps=float(target.eps),
                capacity=target.capacity, page_size=target.page_size, context=target.capacity, M=M,
                index_heads=cfg.index_heads, index_dim=cfg.index_dim, index_topk=cfg.index_topk,
                ln_eps=float(ix.ln_eps), gate_scale=float(ix.gate_scale))


def qkv_split_tiles(n_tiles: int, world: int, rank: int):
    """Column-tile range [t0, t1) of `rank` among `world` ranks over `n_tiles` tiles (the first ranks take one more)."""
    base, extra = divmod(n_tiles, world)
    t0 = rank * base + min(rank, extra)
    return t0, t0 + base + (1 if rank < extra else 0)


def pack_weight(w3: torch.Tensor) -> torch.Tensor:
    """The lane-packed BF16 copy of a [batch, n_out, K] weight (PackWeightBf16, setup)."""
    w3 = w3.to(torch.bfloat16).contiguous()
    batch, n_out, kin = w3.shape
    key = (batch, n_out, kin)
    fn = _PACK_W.get(key)
    if fn is None:
        fn = _compile(K.PackWeightBf16(batch, n_out, kin), _flat(BFloat16, batch * n_out * kin), _flat(BFloat16, batch * n_out * kin))
        _PACK_W[key] = fn
    wp = torch.empty(w3.numel(), dtype=torch.bfloat16, device=w3.device)
    fn(w3.view(-1), wp)
    return wp


class LayerPack:
    """One layer's setup-only tensors: packed GEMM weights (qkv, q_b | wq_b, o, wk, w_kc, w_vc), the latent norm weights,
    the indexer LayerNorm weights."""

    def __init__(self, target, layer):
        ix = layer.indexer
        dev = layer.q_norm.device
        self.layer = layer
        self.nw = torch.cat((layer.q_norm.float(), layer.k_norm.float())).contiguous()
        self.cos_sin = target.cos_sin.reshape(-1)
        self.fp8_max = torch.tensor([fp8.FP8_MAX], dtype=torch.float32, device=dev)
        self.ln_w, self.ln_b = ix.k_norm_w.contiguous(), ix.k_norm_b.contiguous()
        q2_w = torch.cat((layer.q_b.weight, ix.wq_b.weight), dim=0)
        self.bf = {'qkv': pack_weight(layer.qkv.weight.unsqueeze(0)), 'q2': pack_weight(q2_w.unsqueeze(0)),
                   'o': pack_weight(layer.o_proj.weight.unsqueeze(0)), 'wk': pack_weight(ix.wk_weights.unsqueeze(0)),
                   'kc': pack_weight(layer.w_kc.transpose(1, 2)), 'vc': pack_weight(layer.w_vc.transpose(1, 2))}
        self.wvc = layer.w_vc.contiguous().view(-1)
        del q2_w


class PlanScratch:
    """The per-(layer, M) plan-owned scratch: operands whose padding rows are zeroed once, and the MLA's self-resetting
    counters / zero partials."""

    def __init__(self, md, k, dev):
        M, hidden, q_lora, H, v_dim, kv_lora = md['M'], md['hidden'], md['q_lora'], md['local_heads'], md['v_dim'], md['kv_lora']
        rgroups = (M + K.MMA_ROWS_B - 1) // K.MMA_ROWS_B
        self.qkv_packed = torch.empty(rgroups * K.MMA_ROWS_B * hidden, dtype=torch.bfloat16, device=dev)
        self.ql_packed = torch.zeros(rgroups * K.MMA_ROWS_B * q_lora, dtype=torch.bfloat16, device=dev)
        self.o_in_packed = torch.zeros(rgroups * K.MMA_ROWS_B * H * v_dim, dtype=torch.bfloat16, device=dev)
        S = k['mla_splits']
        self.mla_part = torch.zeros(M * S * H * kv_lora, dtype=torch.float32, device=dev)
        self.mla_stat = torch.empty(M * S * 16, dtype=torch.float32, device=dev)
        self.mla_ctr = torch.zeros(M, dtype=torch.int32, device=dev)


def kernels_for(md, cap_slice: int, rank: int, world: int) -> dict:
    """The chain's compiled kernels for metadata `md` (capacity = the full cache) with the indexer sliced to `cap_slice`."""
    M, cap = md['M'], md['capacity']
    key = (M, cap, cap_slice, rank, world, PUSH_HID, QKV_SPLIT, QKV_SPLIT_WD, tuple(sorted((k, v) for k, v in md.items() if k not in ('M', 'capacity', 'context'))))
    hit = _KERNELS.get(key)
    if hit is not None:
        return hit
    md_slice = dict(md, capacity=cap_slice, context=cap_slice)
    B.configure(md_slice)                                      # the kernels module's trace-time switches (the 128K regime)
    hidden, q_lora, kv_lora, rope = md['hidden'], md['q_lora'], md['kv_lora'], md['rope']
    H, nope, v_dim = md['local_heads'], md['nope'], md['v_dim']
    ih, idim, topk = md['index_heads'], md['index_dim'], md['index_topk']
    # Long rank-sliced plans only need an oversampled local candidate list.
    # The contiguous short plan retains the full 2048 selection.
    local_topk = 1024 if rank >= 0 and world > 1 else topk
    u_width = q_lora + kv_lora + rope
    v_width = H * (nope + rope) + ih * idim
    kg_width = idim + ih
    o_in = H * v_dim
    page_bytes = spec.PAGE * spec.INDEX_ROW_BYTES
    row = spec.KV_ROW_BYTES
    rg1 = M <= K.MMA_ROWS_B
    rgroups = (M + K.MMA_ROWS_B - 1) // K.MMA_ROWS_B
    out = {}
    # ---- the selection kernel first: the pass's zeroing budget and the fused launch's histogram zeroing depend on it
    fused = K.TopKRSFused(M, cap_slice, local_topk, short_radix=0, contig=bool(TUNE['frs_contig']), keys_fmt=True, topk_w=0,
                          forced_elsewhere=False, long_min=16384, short_look=False, cluster=0, pass_hist=True,
                          ph_form=int(TUNE['pass_hist']), short_keys=True, hist0=False, vrank=rank, vworld=world)
    out['fused_total'] = fused.TOTAL
    # ---- 1. the activation packer and the packed qkv linear
    tile_kw = {}
    out['qkv_cols'] = None
    qkv_wd_rg1, qkv_wd = TUNE['qkv_wd_rg1'] or TUNE['qkv_wd'], TUNE['qkv_wd']
    if QKV_SPLIT is not None:
        t0, t1 = qkv_split_tiles(u_width // K.MMA_ROWS_A, QKV_SPLIT[0], QKV_SPLIT[1])
        tile_kw = dict(tile_base=t0, tile_count=t1 - t0)
        out['qkv_cols'] = (t0 * K.MMA_ROWS_A, (t1 - t0) * K.MMA_ROWS_A)
        if QKV_SPLIT_WD:
            qkv_wd_rg1 = qkv_wd = int(QKV_SPLIT_WD)
    gem_qkv = (K.Bf16Gemm(M, 1, u_width, hidden, TUNE['qkv'], True, pf_depth=TUNE['qkv_pf'],
                          wseg=TUNE['qkv_ws_rg1'] or TUNE['qkv_ws'], wdepth=qkv_wd_rg1,
                          force_ws=bool(TUNE['qkv_force_ws']), **tile_kw) if rg1 else
               K.Bf16Gemm(M, 1, u_width, hidden, TUNE['qkv'], True, wseg=TUNE['qkv_ws'], wdepth=qkv_wd, **tile_kw))
    out['pack_qkv'] = _compile(K.PackRowsBf16(rgroups, hidden, M), _flat(BFloat16, M * hidden),
                               _flat(BFloat16, rgroups * K.MMA_ROWS_B * hidden))
    out['gemm_qkv_packed'] = _compile(gem_qkv, _flat(BFloat16, hidden * u_width), _flat(BFloat16, rgroups * K.MMA_ROWS_B * hidden),
                                      _flat(BFloat16, M * u_width))
    # ---- 2. the latent norms (q latent producer-packed) + the index key | gate GEMM over the packed `pre`
    ln2 = K.LatentNorms2W(M, q_lora, kv_lora, rope, md['eps'], row, TUNE['ln2w'], ql_packed=True)
    ql_len = rgroups * K.MMA_ROWS_B * q_lora
    ln2_fakes = (_flat(BFloat16, M * u_width), _flat(Float32, q_lora + kv_lora), _flat(Float32, cap * rope), _flat(Int64, M, align=8),
                 _flat(BFloat16, ql_len), _flat(Float8E4M3FN, cap * row))
    wk_gem = K.Bf16Gemm(M, 1, kg_width, hidden, ln2.BLOCK // 32, True)
    out['norms_wk'] = _compile(K.FusedNormsWk(ln2, wk_gem, tf=False, pipe=TUNE['wk_pipe'] if TUNE['wk_pack'] & 2 else 0),
                               *ln2_fakes, _flat(BFloat16, kg_width * hidden), _flat(BFloat16, rgroups * K.MMA_ROWS_B * hidden),
                               _flat(BFloat16, M * kg_width))
    # ---- 3. the q_b | wq_b linear over the packed q latent
    sf = int(TUNE['q2o_sfold']) if not rg1 else 0
    sf_ws = int(TUNE['q2o_sfold_ws_rg1'] if rg1 else TUNE['q2o_sfold_ws'])
    sf_bd, sf_reg, sf_hoist = int(TUNE['q2o_sfold_bd']), bool(TUNE['q2o_sfold_reg']), int(TUNE['q2o_sfold_hoist'])
    q2o_ws = 1 if rg1 else TUNE['q2o_ws']
    q2o_wd = TUNE['q2o_wd']
    out['gemm_q2_packed'] = _compile(
        K.Bf16Gemm(M, 1, v_width, q_lora, TUNE['q2_rg1'] if rg1 else TUNE['q2'], True, wseg=sf_ws if sf & 1 else q2o_ws,
                   wdepth=q2o_wd, sfold=bool(sf & 1), sfold_bd=sf_bd, sfold_reg=sf_reg, sfold_hoist=sf_hoist),
        _flat(BFloat16, q_lora * v_width), _flat(BFloat16, rgroups * K.MMA_ROWS_B * q_lora), _flat(BFloat16, M * v_width))
    # ---- 4. index query / key (+ the index cache write at the REAL positions), w_kc absorption, query rope: one launch
    NCH = K.IndexScoresT5.NCH
    t5_fit = (M * ih) % NCH == 0 and (M * ih) // NCH >= 2
    iq_rows = max(2, -(-(M * ih) // NCH)) * NCH if not t5_fit else M * ih
    out['iq8_len'] = iq_rows * idim
    iqk = K.IndexQueryKey(M, ih, idim, rope, v_width, H * (nope + rope), kg_width, idim, md['gate_scale'], md['ln_eps'],
                          spec.PAGE, page_bytes, dense=True)
    mla_q = K.MlaQuery(M, H, kv_lora, nope, rope, v_width)
    ix_fakes = (_flat(BFloat16, M * v_width), _flat(BFloat16, M * kg_width), _flat(Float32, idim), _flat(Float32, idim),
                _flat(Float32, cap * rope), _flat(Int64, M, align=8), _flat(Float32, 1, align=4), _flat(Float8E4M3FN, iq_rows * idim),
                _flat(Float32, M * ih), _flat(Float8E4M3FN, cap // spec.PAGE * page_bytes), _flat(Float32, cap // spec.PAGE * page_bytes // 4))
    out['index_kc_mla'] = _compile(
        K.FusedIndexKcMla(iqk, K.Bf16Gemm(M, H, kv_lora, nope, 4, True, v_width, nope + rope, kv_lora + rope), mla_q, None,
                          hh_zero=M, tf=False, ctr_zero=-1),
        *ix_fakes, _flat(BFloat16, H * kv_lora * nope), _flat(Float8E4M3FN, M * H * (kv_lora + rope)), _flat(Int32, M * topk),
        _flat(Int32, fused.TOTAL))
    # ---- 5. the sliced index score pass (keys for every row, level-0 histograms for the binding rows)
    scores = K.IndexScoresT5Q(M, ih, idim, cap_slice, spec.PAGE, page_bytes, forced_exit=0, zero_hh=fused.TOTAL - fused.SYNC_OFF,
                              G=TUNE['scores_pers2'], keys_fmt=True, keys_min=local_topk, pass_hist=True, zero_off=fused.SYNC_OFF,
                              hist_min=local_topk, hist_alias=False, vrank=rank, vworld=world, keys_all=True)
    out['index_scores'] = _compile(scores, _flat(Float8E4M3FN, iq_rows * idim), _flat(Float32, M * ih),
                                   _flat(Int32, cap // spec.PAGE * page_bytes // 4), _flat(Float32, cap // spec.PAGE * page_bytes // 4),
                                   _flat(Int64, M, align=8), _flat(Int32, M * cap_slice), _flat(Int32, fused.TOTAL))
    # ---- 6. the sliced select (virtual indices)
    out['topk_fused'] = _compile(fused, _flat(Int32, M * cap_slice), _flat(Int64, M, align=8), _flat(Int32, M * local_topk),
                                 _flat(Int32, fused.TOTAL), _flat(Int32, cap * row // 4))
    # ---- 7. the one-launch sparse MLA over the merged (real) selection
    mla_T = int(TUNE['mla_fused_rg2'] or TUNE['mla_fused']) if not rg1 else int(TUNE['mla_fused'])
    mla_S = topk // mla_T
    mla_C = int((TUNE['mla_cluster_rg2'] or TUNE['mla_cluster']) if not rg1 else TUNE['mla_cluster'])
    out['attn_mla'] = _compile(K.AttnMlaSplit(M, H, row, spec.KV_LATENT, topk, md['softmax_scale'], mla_T, min(cap, topk),
                                              cluster=mla_C, push=int(TUNE['mla_push']), vc=0, v_dim=v_dim,
                                              bulk_gather=int(TUNE['mla_gather']), flat=False, zero_dead=int(TUNE['mla_zero_dead'])),
                               _flat(Float8E4M3FN, M * H * row), _flat(Int32, cap * row // 4), _flat(Int32, M * topk),
                               _flat(Int64, M, align=8), _flat(BFloat16, M * H * spec.KV_LATENT),
                               _flat(Float32, M * mla_S * H * spec.KV_LATENT), _flat(Float32, M * mla_S * 16), _flat(Int32, M, align=4),
                               _flat(BFloat16, H * spec.KV_LATENT * v_dim), _flat(BFloat16, M * H * spec.KV_LATENT))
    out['mla_splits'] = mla_S
    out['local_topk'] = local_topk
    # ---- 8. the value projection (lane-packed output) and the output projection
    vc_segs = TUNE['vc_rg1'] if rg1 else TUNE['vc']
    out['gemm_vc_packed_out'] = _compile(
        K.Bf16Gemm(M, H, v_dim, kv_lora, vc_segs, True, H * kv_lora, kv_lora, packed_out=True, clamp=bool(TUNE['vc_clamp']), tf=True),
        _flat(BFloat16, H * v_dim * kv_lora), _flat(BFloat16, M * H * kv_lora), _flat(BFloat16, rgroups * K.MMA_ROWS_B * o_in))
    gem_o = K.Bf16Gemm(M, 1, hidden, o_in, TUNE['o_rg1'] if rg1 else TUNE['o'], True, wseg=sf_ws if sf & 2 else q2o_ws, wdepth=q2o_wd,
                       sfold=bool(sf & 2), sfold_bd=sf_bd, sfold_reg=sf_reg, sfold_hoist=sf_hoist, push_hid=int(PUSH_HID))
    if PUSH_HID:
        out['gemm_o_packed'] = _compile(gem_o.call_push, _flat(BFloat16, hidden * o_in), _flat(BFloat16, rgroups * K.MMA_ROWS_B * o_in),
                                        _flat(BFloat16, M * hidden), _flat(Int64, 2, align=8))
    else:
        out['gemm_o_packed'] = _compile(gem_o, _flat(BFloat16, hidden * o_in), _flat(BFloat16, rgroups * K.MMA_ROWS_B * o_in),
                                        _flat(BFloat16, M * hidden))
    out['o_push'] = bool(PUSH_HID)
    _KERNELS[key] = out
    return out
