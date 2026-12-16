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
PUSH_LOCAL = 1
QKV_SPLIT = None
QKV_SPLIT_WD = 16
LEAN_SELECT = 0
NOPACK = 0
GATHER_FUSED = 0
GATHER_ROWS = 16            # rows of the symmetric gather buffer (allreduce_norm.MAXR): the gather-fused norms' buffer argument shape
FUSE_MERGE = 0
MERGE_CANDS = None
SEL_PUSH = 0
SEL_PUSH_MINM = 1           # SEL_PUSH only for plans with M >= this
SFOLD_RG1 = 0
FORCED_PLAN = 0
SCORES_PF_NEXT = 0
SCORES_PRE_A = 0
IKM_TF = 0
MLA_PF = 0
MLA_VC = 0
Q2_SPLIT = None
IQ_GATHER_ROWS = 16
SHORT_LEAN = 0
SHORT_LEAN_MINM = 1
LEAN_EXACT = 0
FORCED_EXIT = 0
FORCED_TF = 0
ONE_CHUNK = 0
SCORES_PRE_A2 = 0
VC_SEGS_RG2 = 0
L2_PF = 0
ROOT_AR = 0
NORMS_DIRECT = 0
IQ_DIRECT = 0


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


def pf_table(tensors, dev) -> torch.Tensor:
    """Int64 table of the PF_CHUNK-byte chunk addresses covering `tensors` (each a whole number of chunks)."""
    addrs = []
    for t in tensors:
        n = t.numel() * t.element_size()
        assert n % K.PF_CHUNK == 0 and t.data_ptr() % 16 == 0, (n, K.PF_CHUNK)
        base = t.data_ptr()
        addrs.extend(base + j * K.PF_CHUNK for j in range(n // K.PF_CHUNK))
    return torch.tensor(addrs, dtype=torch.int64, device=dev)


def pf_chunks(*sizes) -> int:
    for n in sizes:
        assert n % K.PF_CHUNK == 0, n
    return sum(n // K.PF_CHUNK for n in sizes)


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
        # L2_PF: the chunk tables of the weights prefetched by the packer (q2 | kc) and by the score pass (o | vc)
        self.pf_q2 = pf_table((self.bf['q2'], self.bf['kc']), dev)
        self.pf_o = pf_table((self.bf['o'], self.bf['vc']), dev)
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


def kernels_for(md, cap_slice: int, rank: int, world: int, forced: bool = False, forced_regime: bool = False) -> dict:
    """The chain's compiled kernels for metadata `md` (capacity = the full cache) with the indexer sliced to `cap_slice`;
    forced = the forced-regime plan (FORCED_PLAN): no score pass, no select."""
    M, cap = md['M'], md['capacity']
    forced = bool(forced)
    assert not forced or (rank < 0 and world == 1), 'the forced plan is a contiguous plan'
    forced_regime = bool(forced_regime) and rank < 0 and world == 1
    key = (M, cap, cap_slice, rank, world, forced_regime, FORCED_EXIT, FORCED_TF, SEL_PUSH, SEL_PUSH_MINM, LEAN_EXACT, SHORT_LEAN, SHORT_LEAN_MINM, PUSH_HID, QKV_SPLIT, QKV_SPLIT_WD, L2_PF, LEAN_SELECT, NOPACK, GATHER_FUSED, FUSE_MERGE, SFOLD_RG1, forced, VC_SEGS_RG2, ONE_CHUNK, SCORES_PRE_A2, SCORES_PF_NEXT, SCORES_PRE_A, IKM_TF, MLA_PF, MLA_VC, Q2_SPLIT, ROOT_AR, PUSH_LOCAL, NORMS_DIRECT, IQ_DIRECT, tuple(sorted((k, v) for k, v in md.items() if k not in ('M', 'capacity', 'context'))))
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
    merge = None
    if FUSE_MERGE and rank >= 0 and world > 1:
        from .indexer_split import CandMerge
        cb = MERGE_CANDS
        assert cb is not None and cb.candk == local_topk and cb.world == world and cb.rank == rank
        merge = CandMerge(M, topk, cap_slice, world, rank, maxr=cb.maxr, candk=local_topk, threads=K.TopKRSFused.THREADS, pdl=False,
                          tagged=cb.tagged, skip_count=cb.skip_count)
    sel_push = bool(SEL_PUSH) and rank >= 0 and world > 1 and merge is None and bool(LEAN_SELECT) and M >= SEL_PUSH_MINM
    if sel_push:
        cb = MERGE_CANDS
        assert cb is not None and cb.candk == local_topk and cb.world == world and cb.rank == rank and cb.pushed
    fused = K.TopKRSFused(M, cap_slice, local_topk, short_radix=0, contig=bool(TUNE['frs_contig']), keys_fmt=True, topk_w=0,
                          forced_elsewhere=False, long_min=16384, short_look=False, cluster=0, pass_hist=True,
                          ph_form=int(TUNE['pass_hist']), short_keys=True, hist0=False, vrank=rank, vworld=world,
                          lean=(bool(LEAN_SELECT) and rank >= 0 and world > 1) or (bool(LEAN_EXACT) and rank < 0 and world == 1),
                          merge=merge, push_slot=(MERGE_CANDS.maxr * MERGE_CANDS.candk * 2) if sel_push else 0,
                          lean_exact=bool(LEAN_EXACT) and rank < 0 and world == 1,
                          short_lean=bool(SHORT_LEAN) and rank < 0 and world == 1 and M >= SHORT_LEAN_MINM)
    out['sel_push'] = sel_push
    out['fused_total'] = fused.TOTAL
    out['merge_fused'] = merge is not None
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
    n_pf_q2 = pf_chunks(q_lora * v_width * 2, H * nope * kv_lora * 2) if L2_PF & 1 else 0     # q_b | wq_b, w_kc
    n_pf_o = pf_chunks(hidden * o_in * 2, H * v_dim * kv_lora * 2) if L2_PF & 2 else 0         # o_proj, w_vc
    nopack, gfused = bool(NOPACK), bool(GATHER_FUSED) and QKV_SPLIT is not None
    out['nopack'], out['gather_fused'] = nopack, gfused
    out['pf_q2'], out['pf_o'] = bool(n_pf_q2), bool(n_pf_o)
    act_kw = dict(direct_width=hidden, clamp=True) if nopack else {}      # the GEMMs read `pre` row-major (no packer)
    x_fake = _flat(BFloat16, M * hidden) if nopack else _flat(BFloat16, rgroups * K.MMA_ROWS_B * hidden)
    gem_qkv = (K.Bf16Gemm(M, 1, u_width, hidden, TUNE['qkv'], True, pf_depth=TUNE['qkv_pf'],
                          wseg=TUNE['qkv_ws_rg1'] or TUNE['qkv_ws'], wdepth=qkv_wd_rg1,
                          force_ws=bool(TUNE['qkv_force_ws']), push_hid=u_width if gfused else 0,
                          pf_table=n_pf_q2 if nopack else 0, **tile_kw, **act_kw) if rg1 else
               K.Bf16Gemm(M, 1, u_width, hidden, TUNE['qkv'], True, wseg=TUNE['qkv_ws'], wdepth=qkv_wd,
                          push_hid=u_width if gfused else 0, pf_table=n_pf_q2 if nopack else 0, **tile_kw, **act_kw))
    if nopack:
        out['pack_qkv'] = None
    elif n_pf_q2:
        out['pack_qkv'] = _compile(K.PackRowsBf16(rgroups, hidden, M, pf_table=n_pf_q2).call_pft, _flat(BFloat16, M * hidden),
                                   _flat(BFloat16, rgroups * K.MMA_ROWS_B * hidden), _flat(Int64, n_pf_q2, align=8))
    else:
        out['pack_qkv'] = _compile(K.PackRowsBf16(rgroups, hidden, M), _flat(BFloat16, M * hidden),
                                   _flat(BFloat16, rgroups * K.MMA_ROWS_B * hidden))
    root_ar = bool(ROOT_AR) and gfused
    out['root_ar'] = root_ar
    if root_ar:
        out['gemm_qkv_packed'] = None                            # kernel.py's RootAR computes the latent (into the gather buffer)
        out['qkv_ws'] = False
    elif gfused or (nopack and n_pf_q2):
        # the body_ws launch with its extras: (multicast, own-copy) push addresses, the L2 prefetch table (dummies when unused)
        assert gem_qkv.wseg > 1, 'call_ws: the body_ws schedule (qkv_ws > 1)'
        out['gemm_qkv_packed'] = _compile(gem_qkv.call_ws, _flat(BFloat16, hidden * u_width), x_fake, _flat(BFloat16, M * u_width),
                                          _flat(Int64, 2, align=8), _flat(Int64, max(1, n_pf_q2 if nopack else 0), align=8))
        out['qkv_ws'] = True
    else:
        out['gemm_qkv_packed'] = _compile(gem_qkv, _flat(BFloat16, hidden * u_width), x_fake, _flat(BFloat16, M * u_width))
        out['qkv_ws'] = False
    # ---- 2. the latent norms (q latent producer-packed) + the index key | gate GEMM over the packed `pre`
    ln2 = K.LatentNorms2W(M, q_lora, kv_lora, rope, md['eps'], row, TUNE['ln2w'], ql_packed=True)
    ql_len = rgroups * K.MMA_ROWS_B * q_lora
    ln2_fakes = (_flat(BFloat16, M * u_width), _flat(Float32, q_lora + kv_lora), _flat(Float32, cap * rope), _flat(Int64, M, align=8),
                 _flat(BFloat16, ql_len), _flat(Float8E4M3FN, cap * row))
    wk_gem = K.Bf16Gemm(M, 1, kg_width, hidden, ln2.BLOCK // 32, True, **act_kw)
    own_cols = out['qkv_cols'] if (gfused and GATHER_FUSED == 2) else (0, 0)       # form 2: the own columns polled in `u`
    out['gather_own'] = bool(own_cols[1])
    out['norms_wk'] = _compile(K.FusedNormsWk(ln2, wk_gem, tf=False, pipe=TUNE['wk_pipe'] if TUNE['wk_pack'] & 2 else 0, gather=gfused,
                                              own_cols=own_cols, wait_end=root_ar,
                                              direct=bool(NORMS_DIRECT) and gfused and not own_cols[1]).call_g,
                               *ln2_fakes, _flat(BFloat16, kg_width * hidden), x_fake, _flat(BFloat16, M * kg_width),
                               _flat(BFloat16, (GATHER_ROWS if gfused else M) * u_width))     # the gather buffer, or `u` as a stand-in
    # ---- 3. the q_b | wq_b linear over the packed q latent
    sf = int(TUNE['q2o_sfold']) if (not rg1 or SFOLD_RG1) else 0
    sf_ws = int(TUNE['q2o_sfold_ws_rg1'] if rg1 else TUNE['q2o_sfold_ws'])
    sf_bd, sf_reg, sf_hoist = int(TUNE['q2o_sfold_bd']), bool(TUNE['q2o_sfold_reg']), int(TUNE['q2o_sfold_hoist'])
    if rg1 and SFOLD_RG1 == 2:
        sf_reg = False                                            # the cp.async shared-memory stage instead of the register hoist
    q2o_ws = 1 if rg1 else TUNE['q2o_ws']
    q2o_wd = TUNE['q2o_wd']
    q2_kw = {}
    out['q2_split'] = False
    iq_w = ih * idim                                             # the index-query columns (the replicated wq_b half)
    if Q2_SPLIT is not None:
        own = H * (nope + rope)                                  # this rank's q_b columns: tiles [0, own / 16)
        iq0 = own // K.MMA_ROWS_A                                # the first index-query tile
        t0, t1 = qkv_split_tiles(iq_w // K.MMA_ROWS_A, Q2_SPLIT[0], Q2_SPLIT[1])
        q2_kw = dict(tile_base=0, tile_count=iq0, tile_base2=iq0 + t0, tile_count2=t1 - t0, push_hid=iq_w, push_col0=own,
                     push_local=False)
        out['q2_split'] = True
    gem_q2 = K.Bf16Gemm(M, 1, v_width, q_lora, TUNE['q2_rg1'] if rg1 else TUNE['q2'], True, wseg=sf_ws if sf & 1 else q2o_ws,
                        wdepth=q2o_wd, sfold=bool(sf & 1), sfold_bd=sf_bd, sfold_reg=sf_reg, sfold_hoist=sf_hoist, **q2_kw)
    if out['q2_split']:
        out['gemm_q2_packed'] = _compile(gem_q2.call_push, _flat(BFloat16, q_lora * v_width), _flat(BFloat16, rgroups * K.MMA_ROWS_B * q_lora),
                                         _flat(BFloat16, M * v_width), _flat(Int64, 2, align=8))
    else:
        out['gemm_q2_packed'] = _compile(gem_q2, _flat(BFloat16, q_lora * v_width), _flat(BFloat16, rgroups * K.MMA_ROWS_B * q_lora),
                                         _flat(BFloat16, M * v_width))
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
    ikm = K.FusedIndexKcMla(iqk, K.Bf16Gemm(M, H, kv_lora, nope, 4, True, v_width, nope + rope, kv_lora + rope), mla_q,
                            K.ForcedSelection(M, topk) if forced else None, hh_zero=M, tf=bool(IKM_TF) or (forced_regime and bool(FORCED_TF)),
                            ctr_zero=-1,
                            iq_gather=iq_w if out['q2_split'] else 0, iq_direct=bool(IQ_DIRECT) and out['q2_split'])
    ikm_fakes = (*ix_fakes, _flat(BFloat16, H * kv_lora * nope), _flat(Float8E4M3FN, M * H * (kv_lora + rope)), _flat(Int32, M * topk),
                 _flat(Int32, fused.TOTAL))
    if out['q2_split']:
        out['index_kc_mla'] = _compile(ikm.call_g, *ikm_fakes, _flat(BFloat16, IQ_GATHER_ROWS * iq_w))
    else:
        out['index_kc_mla'] = _compile(ikm, *ikm_fakes)
    out['forced_plan'] = forced
    # ---- 5. the sliced index score pass (keys for every row, level-0 histograms for the binding rows)
    # the operator's forced shortcut (TUNE['fx']): in the contiguous plan the pass exits at once when every row of the call is forced
    # (positions[M - 1] + 1 <= topk: the select writes the identity without reading a score); the sliced plan's rows are never forced
    # (and its positions are virtual there), so it keeps the full pass
    fx_budget = topk if (FORCED_EXIT and rank < 0 and world == 1) else 0
    scores = K.IndexScoresT5Q(M, ih, idim, cap_slice, spec.PAGE, page_bytes, forced_exit=fx_budget, zero_hh=fused.TOTAL - fused.SYNC_OFF,
                              G=TUNE['scores_pers2'], keys_fmt=True, keys_min=local_topk, pass_hist=True, zero_off=fused.SYNC_OFF,
                              hist_min=local_topk, hist_alias=False, vrank=rank, vworld=world, keys_all=True, pf_n=n_pf_o,
                              one_chunk=bool(ONE_CHUNK) and M * ih <= K.IndexScoresT5.NCH,
                              pre_a2=bool(SCORES_PRE_A2 and ONE_CHUNK and SCORES_PRE_A) and M * ih <= K.IndexScoresT5.NCH,
                              pf_next=bool(SCORES_PF_NEXT), pre_a=bool(SCORES_PRE_A))
    scores_fakes = (_flat(Float8E4M3FN, iq_rows * idim), _flat(Float32, M * ih),
                    _flat(Int32, cap // spec.PAGE * page_bytes // 4), _flat(Float32, cap // spec.PAGE * page_bytes // 4),
                    _flat(Int64, M, align=8), _flat(Int32, M * cap_slice), _flat(Int32, fused.TOTAL))
    if n_pf_o:
        out['index_scores'] = _compile(scores.call_pf, *scores_fakes, _flat(Int64, n_pf_o, align=8))
    else:
        out['index_scores'] = _compile(scores, *scores_fakes)
    # ---- 6. the sliced select (virtual indices)
    if merge is not None:
        out['topk_fused'] = _compile(fused.call_fused, _flat(Int32, M * cap_slice), _flat(Int64, M, align=8), _flat(Int32, M * local_topk),
                                     _flat(Int32, fused.TOTAL), _flat(Int32, cap * row // 4), _flat(Int32, MERGE_CANDS.buf.numel()),
                                     _flat(Int32, M * topk), _flat(Int64, 1, align=8), _flat(Int64, 8 * MERGE_CANDS.maxr, align=8),
                                     _flat(Int32, MERGE_CANDS.maxr, align=4))
    elif sel_push:
        out['topk_fused'] = _compile(fused.call_push, _flat(Int32, M * cap_slice), _flat(Int64, M, align=8), _flat(Int32, M * local_topk),
                                     _flat(Int32, fused.TOTAL), _flat(Int32, cap * row // 4), _flat(Int64, 1, align=8))
    else:
        out['topk_fused'] = _compile(fused, _flat(Int32, M * cap_slice), _flat(Int64, M, align=8), _flat(Int32, M * local_topk),
                                     _flat(Int32, fused.TOTAL), _flat(Int32, cap * row // 4))
    # ---- 7. the one-launch sparse MLA over the merged (real) selection
    mla_T = int(TUNE['mla_fused_rg2'] or TUNE['mla_fused']) if not rg1 else int(TUNE['mla_fused'])
    mla_S = topk // mla_T
    mla_C = int((TUNE['mla_cluster_rg2'] or TUNE['mla_cluster']) if not rg1 else TUNE['mla_cluster'])
    n_pf_mla = pf_chunks(hidden * o_in * 2, H * v_dim * kv_lora * 2) if MLA_PF else 0           # o_proj, w_vc (LayerPack.pf_o)
    mla_vc = int(MLA_VC)
    assert not mla_vc or int(TUNE['mla_push']), 'MLA_VC needs the cluster push form'
    mla_obj = K.AttnMlaSplit(M, H, row, spec.KV_LATENT, topk, md['softmax_scale'], mla_T, min(cap, topk),
                             cluster=mla_C, push=int(TUNE['mla_push']), vc=mla_vc, v_dim=v_dim,
                             bulk_gather=int(TUNE['mla_gather']), flat=False, zero_dead=int(TUNE['mla_zero_dead']),
                             q_late=forced, pf_n=n_pf_mla)
    mla_fakes = (_flat(Float8E4M3FN, M * H * row), _flat(Int32, cap * row // 4), _flat(Int32, M * topk),
                 _flat(Int64, M, align=8), _flat(BFloat16, M * H * spec.KV_LATENT),
                 _flat(Float32, M * mla_S * H * spec.KV_LATENT), _flat(Float32, M * mla_S * 16), _flat(Int32, M, align=4),
                 _flat(BFloat16, H * spec.KV_LATENT * v_dim),
                 _flat(BFloat16, rgroups * K.MMA_ROWS_B * H * v_dim if mla_vc else M * H * spec.KV_LATENT))
    out['mla_pf'] = bool(n_pf_mla)
    out['mla_vc'] = bool(mla_vc)
    if n_pf_mla:
        out['attn_mla'] = _compile(mla_obj.call_pf, *mla_fakes, _flat(Int64, n_pf_mla, align=8))
    else:
        out['attn_mla'] = _compile(mla_obj, *mla_fakes)
    out['mla_splits'] = mla_S
    out['local_topk'] = local_topk
    # ---- 8. the value projection (lane-packed output) and the output projection
    vc_segs = TUNE['vc_rg1'] if rg1 else (int(VC_SEGS_RG2) or TUNE['vc'])
    out['gemm_vc_packed_out'] = _compile(
        K.Bf16Gemm(M, H, v_dim, kv_lora, vc_segs, True, H * kv_lora, kv_lora, packed_out=True, clamp=bool(TUNE['vc_clamp']), tf=True),
        _flat(BFloat16, H * v_dim * kv_lora), _flat(BFloat16, M * H * kv_lora), _flat(BFloat16, rgroups * K.MMA_ROWS_B * o_in))
    gem_o = K.Bf16Gemm(M, 1, hidden, o_in, TUNE['o_rg1'] if rg1 else TUNE['o'], True, wseg=sf_ws if sf & 2 else q2o_ws, wdepth=q2o_wd,
                       sfold=bool(sf & 2), sfold_bd=sf_bd, sfold_reg=sf_reg, sfold_hoist=sf_hoist, push_hid=int(PUSH_HID),
                       push_local=bool(PUSH_LOCAL))
    if PUSH_HID:
        out['gemm_o_packed'] = _compile(gem_o.call_push, _flat(BFloat16, hidden * o_in), _flat(BFloat16, rgroups * K.MMA_ROWS_B * o_in),
                                        _flat(BFloat16, M * hidden), _flat(Int64, 2, align=8))
    else:
        out['gemm_o_packed'] = _compile(gem_o, _flat(BFloat16, hidden * o_in), _flat(BFloat16, rgroups * K.MMA_ROWS_B * o_in),
                                        _flat(BFloat16, M * hidden))
    out['o_push'] = bool(PUSH_HID)
    _KERNELS[key] = out
    return out
