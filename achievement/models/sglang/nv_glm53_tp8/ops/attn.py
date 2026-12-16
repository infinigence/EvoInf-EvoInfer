"""nvfp4/attn_full and nvfp4/attn_noidx in place of DeepseekV2AttentionMLA.forward on the target layers.

  attn_full   a full-indexer layer (config.indexed): qkv -> latent norms -> KV write -> q_b | wq_b -> index query /
              key (RoPE, FP8, the index-cache write) -> index scores -> top-2048 -> absorbed FP8 query -> sparse MLA
              -> W_vc -> o_proj, one operator; returns (partial [M, 6144], selection int32 [M, 2048])
  attn_noidx  a shared layer, over the selection the last full layer returned (prenormalized entry: ``pre`` is the
              seam's RMSNorm(hidden, input_layernorm) output, which is exactly what the decoder hands self_attn)

Both read and write SGLang's caches through views that start at BASE (the identity allocator's slot of position 0):
``kv_buffer[layer][BASE : BASE + cap]`` (576-byte FP8 rows, the trtllm DSA layout) and the index-key cache's pages
``[1 : 1 + cap / 64]`` (64 x 128 FP8 keys then 64 fp32 scales per page, SGLang's IndexKeyCache layout). Row p of
the view is position p, which is where the operators put it. Selections are in the operators' own format (positions,
-1 padded); they only ever travel between bound layers inside our loop, so the policy must bind the full and the
shared layers together (asserted) -- SGLang's attention would read them as physical slots.

Weights are SGLang's parameters, by reference: fused_qkv_a_proj_with_mqa, q_b_proj, o_proj, q_a_layernorm /
kv_a_layernorm, w_kc / w_vc (built from kv_b_proj at load, [8, 192, 512] / [8, 512, 256]), the indexer's wq_b and
wk | weights_proj (fused as wk_weights_proj when SGLang's indexer fusion is on, concatenated otherwise), its
LayerNorm, and the input_layernorm weight for the shared layers. The RoPE table is rebuilt in fp32 from SGLang's
rotary embedding (cos(32) | sin(32) per position, interleaved pairs, is_neox False). attn_full keys its plan cache
on the identity of the weights dict, so there is one dict per M.

Contract with the decoder layer: self_attn's output is this rank's partial (o_proj has reduce_results=False); the
decoder's prepare_mlp reduces it. The returned selection rides the decoder's topk_indices slot back to our loop.

With ``short`` given (layout.op_capacity: the served context reaches past 128k), the indexed layers bind
attn_full_1m instead (ops/attn_1m.py, one collective SlicedAttention over all of them), on the same dicts; each call
runs the plan of route.long_prefix.

``GLM53_CHECK_ATTN=<file.jsonl>`` (debug, eager servers only: --disable-cuda-graph) checks every fused attention
call against SGLang's own attention on the same inputs: SGLang's forward runs first (its cache writes are then
overwritten by the operator's), and rank 0 appends one record per call -- layer, operator, mode, rows, positions,
per-row relative L2 of this rank's partial and, on the indexed layers, the per-row share of SGLang's top-2048 that the
operator also selected. scripts/check_report.py summarizes the file.
"""
from __future__ import annotations

import inspect
import json
import logging
import os
import types

import torch

from .. import config
from ..mem import layout
from ..model.forward import route
from .registry import attention_plan, load
from . import ROUTE_CHECK
from .weights import cos_sin as _cos_sin

logger = logging.getLogger(__name__)

CHECK = os.environ.get('GLM53_CHECK_ATTN', '')
# the forward arguments the operators take (any other one set: SGLang's attention)
_SERVED_ARGS = {'layer_scatter_modes', 'llama_4_scaling', 'prev_topk_indices', 'input_on_attn_tp_slices'}


def _views(pool, layer_id, capacity, indexed):
    kv = pool.kv_buffer[layer_id - pool.start_layer]            # [rows, 1, 576] uint8 (the raw fp8 bytes, not the
    assert kv.dtype == torch.uint8 and tuple(kv.shape[1:]) == (1, config.KV_ROW_BYTES), kv.shape   # get_key_buffer view)
    assert kv.shape[0] >= layout.BASE + capacity
    caches = {'kv': kv[layout.BASE:layout.BASE + capacity]}
    if indexed:
        ix = pool.get_index_k_with_scale_buffer(layer_id)       # [pages, 64 * 132] uint8
        assert ix.dtype == torch.uint8 and ix.shape[1] == config.INDEX_PAGE_BYTES, ix.shape
        assert ix.shape[0] >= 1 + capacity // config.PAGE_SIZE
        caches['indexer'] = ix[1:1 + capacity // config.PAGE_SIZE]
    return caches


def _weights(attn, layer, indexed, cos_sin):
    w = {'qkv': {'weight': attn.fused_qkv_a_proj_with_mqa.weight}, 'q_b': {'weight': attn.q_b_proj.weight},
         'o_proj': {'weight': attn.o_proj.weight}, 'q_norm': attn.q_a_layernorm.weight,
         'k_norm': attn.kv_a_layernorm.weight, 'w_kc': attn.w_kc, 'w_vc': attn.w_vc, 'cos_sin': cos_sin}
    H, LH, QL, KL, R, N, V = (config.HIDDEN, config.LOCAL_HEADS, config.Q_LORA, config.KV_LORA, config.ROPE,
                              config.NOPE, config.V_DIM)
    assert tuple(w['qkv']['weight'].shape) == (QL + KL + R, H) and w['qkv']['weight'].dtype == torch.bfloat16
    assert tuple(w['q_b']['weight'].shape) == (LH * (N + R), QL)
    assert tuple(w['o_proj']['weight'].shape) == (H, LH * V)
    assert tuple(w['w_kc'].shape) == (LH, N, KL) and tuple(w['w_vc'].shape) == (LH, KL, V), (w['w_kc'].shape, w['w_vc'].shape)
    assert w['w_kc'].dtype == torch.bfloat16 and w['w_vc'].dtype == torch.bfloat16
    if indexed:
        ix = attn.indexer
        if hasattr(ix, 'wk_weights_proj'):
            wk_weights = ix.wk_weights_proj.weight                             # [128 + 32, 6144]: wk rows then gates
        else:
            wk_weights = torch.cat((ix.wk.weight, ix.weights_proj.weight), 0).to(torch.bfloat16).contiguous()
        assert tuple(ix.wq_b.weight.shape) == (config.INDEX_HEADS * config.INDEX_DIM, QL)
        assert tuple(wk_weights.shape) == (config.INDEX_DIM + config.INDEX_HEADS, H)
        assert ix.k_norm.weight.dtype == torch.float32 and ix.k_norm.bias is not None
        w['indexer'] = {'wq_b': {'weight': ix.wq_b.weight}, 'wk_weights': wk_weights,
                        'k_norm_w': ix.k_norm.weight, 'k_norm_b': ix.k_norm.bias}
    w['norm_in'] = layer.input_layernorm.weight
    return w


def _metadata(attn, indexed, capacity, M):
    md = dict(hidden=config.HIDDEN, q_lora=config.Q_LORA, kv_lora=config.KV_LORA, rope=config.ROPE, nope=config.NOPE,
              v_dim=config.V_DIM, local_heads=config.LOCAL_HEADS, softmax_scale=float(attn.scaling), eps=config.EPS,
              capacity=capacity, page_size=config.PAGE_SIZE, context=capacity, M=M)
    if indexed:
        ix = attn.indexer
        md.update(index_heads=config.INDEX_HEADS, index_dim=config.INDEX_DIM, index_topk=config.INDEX_TOPK,
                  ln_eps=float(ix.k_norm.variance_epsilon), gate_scale=float(ix.softmax_scale * ix.n_heads ** -0.5))
    else:
        md['topk'] = config.INDEX_TOPK
    return md


def _fused_forward(self, positions, hidden_states, forward_batch, zero_allocator, *args, **kwargs):
    """DeepseekV2AttentionMLA.forward(positions, hidden_states, forward_batch, zero_allocator, ...): 0.5.19's
    (layer_scatter_modes, llama_4_scaling, prev_topk_indices), 0.5.23's (input_on_attn_tp_slices, llama_4_scaling,
    prev_topk_indices), by position or keyword -- the decoders pass them by keyword."""
    M = hidden_states.shape[0]
    extra = dict(zip(self.aa_params, args))
    extra.update(kwargs)
    prev_topk_indices = extra.get('prev_topk_indices')
    served = (self.active and M in self.rows and extra.get('llama_4_scaling') is None
              and not extra.get('input_on_attn_tp_slices', False) and set(extra) <= _SERVED_ARGS)
    if not served:
        return self.aa_orig_forward(positions, hidden_states, forward_batch, zero_allocator, *args, **kwargs)
    self.calls += 1
    if self.calls == 1 and ROUTE_CHECK:
        logger.info('nv_glm53_tp8 %s fired: layer %d M=%d mode=%s', self.aa_name, self.layer_id, M,
                    forward_batch.forward_mode.name)
    pos = positions.to(torch.int64)
    ref = None
    if CHECK and not torch.cuda.is_current_stream_capturing():
        # SGLang's attention first, on its own format of the selection (physical slots, BASE + position)
        slots = None if prev_topk_indices is None else torch.where(prev_topk_indices >= 0,
                                                                   prev_topk_indices + layout.BASE, prev_topk_indices)
        ref = self.aa_orig_forward(positions, hidden_states.clone(), forward_batch, zero_allocator,
                                   **{**extra, 'prev_topk_indices': slots})
    long = route.long_prefix(forward_batch)
    if self.aa_sliced is not None:
        # [attention block, fused, up to 1M] the same block, the contiguous or the rank-sliced indexer plan
        out = self.aa_sliced.run(self.layer_id, hidden_states, pos, long)
    elif self.aa_indexed:
        # [attention block, fused] projections, latent norms, Q-B and the index query, index key and gates, both
        # cache writes, index scores, top-2048, absorbed query, sparse MLA, W_vc, O projection; its selection feeds
        # the shared layers below
        out = self.module.run_attention({'pre': hidden_states, 'positions': pos}, self.aa_w[M], self.aa_caches,
                                        self.aa_md[M])
    else:
        # [attention block, fused, shared layer] the same block without an indexer, over the selection above
        assert prev_topk_indices is not None, f'layer {self.layer_id}: shared layer without a selection'
        out = (self.module.run_attention({'pre': hidden_states, 'positions': pos, 'selection': prev_topk_indices},
                                         self.aa_w[M], self.aa_caches, self.aa_md[M]), prev_topk_indices)
    if ref is not None:
        _check(self, pos, long, out, ref)
    return out


def _check(attn, pos, long, out, ref):
    """One GLM53_CHECK_ATTN record (rank 0): the operator's (partial, selection) against SGLang's."""
    import torch.distributed as dist
    a, b = out[0].float(), (ref[0] if isinstance(ref, tuple) else ref).float()
    rel = ((a - b).norm(dim=-1) / b.norm(dim=-1).clamp_min(1e-30)).tolist()
    rec = {'layer': attn.layer_id, 'op': attn.aa_name, 'mode': 'long' if long else 'short', 'M': a.shape[0],
           'pos': [int(pos[0]), int(pos[-1])], 'rel': rel}
    if attn.aa_indexed and isinstance(ref, tuple) and ref[1] is not None:
        mine, theirs = out[1], torch.where(ref[1] >= 0, ref[1] - layout.BASE, -1).to(out[1].dtype)
        share = []
        for m in range(a.shape[0]):
            t = theirs[m][theirs[m] >= 0]
            share.append(float(torch.isin(t, mine[m][mine[m] >= 0]).float().mean()) if t.numel() else 1.0)
        rec['sel'] = share
        rec['sel_n'] = [int((mine[m] >= 0).sum()) for m in range(a.shape[0])]
    if dist.get_rank() == 0:
        with open(CHECK, 'a') as f:
            f.write(json.dumps(rec) + '\n')


def bind(model, policy, pool, capacity, short=None):
    """Put the operators in front of every target layer's self_attn. Returns {operator name: layer ids}, prologues.
    ``short``: attn_full_1m on the indexed layers, its contiguous plan reaching ``short`` rows (collective)."""
    full = attention_plan(True, policy)
    shared = attention_plan(False, policy)
    if not full and not shared:
        return {}, []
    assert full and shared, 'bind attn_full and attn_noidx together: selections cross layers in the operators\' format'
    if short is not None:
        full = ['nvfp4/attn_full_1m']
    mods = {name: load(name) for name in (full[0], shared[0])}
    bound = {name: [] for name in mods}
    cos_sin = None
    sliced = {}
    for i, layer in enumerate(model.layers):
        attn, indexed = layer.self_attn, config.indexed(i)
        name = full[0] if indexed else shared[0]
        module, rows = mods[name]
        if cos_sin is None:
            cos_sin = _cos_sin(attn.rotary_emb, capacity, attn.o_proj.weight.device)
        w = _weights(attn, layer, indexed, cos_sin)
        attn.aa_md = {M: _metadata(attn, indexed, capacity, M) for M in rows}
        attn.aa_caches = _views(pool, i, capacity, indexed)
        attn.aa_cos_sin = cos_sin
        if indexed and short is not None:
            attn.aa_w = {}
            sliced[i] = (attn, w, attn.aa_caches, attn.aa_md[rows[0]])
        else:
            attn.aa_w = {M: dict(w) for M in rows}                # one dict per M (attn_full's plan cache key)
        attn.aa_indexed, attn.aa_name, attn.aa_sliced = indexed, name, None
        attn.aa_orig_forward = attn.forward
        # the positional parameters after zero_allocator, by name (they differ between SGLang versions)
        attn.aa_params = tuple(inspect.signature(attn.aa_orig_forward).parameters)[4:]
        attn.module, attn.rows, attn.active, attn.calls = module, set(rows), False, 0
        attn.forward = types.MethodType(_fused_forward, attn)
        bound[name].append(i)
    if sliced:
        from .attn_1m import SlicedAttention
        op = SlicedAttention(sliced, capacity, short, cos_sin)
        for i in sliced:
            model.layers[i].self_attn.aa_sliced = op
        route.SHORT = short
    return bound, []
