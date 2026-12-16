"""    pre, residual  (layer i's input seam)
      -> indexer attention (DSA indexer, top-2048, sparse MLA) -> allreduce + residual + RMSNorm(post_attention_layernorm)
      -> the NVFP4 MoE -> allreduce + residual + RMSNorm(layer i + 1's input_layernorm)
      -> pre_next, residual_next, selection  (layer i + 1's input seam; the top-2048 the next shared layers attend over)

It is bound the way noidx_layer is (ops/layer.py), on the indexed MoE layers 6, 10, ..., 74: our loop calls it in place
of layer i, with (pre, residual) from the previous fused layer (or that layer's own input seam), and hands its pair to
layer i + 1, a shared layer noidx_layer runs. So it needs noidx_layer, and attn_full stays bound for the dense indexed
layers 0..2 and for any row count the operator does not serve.

The operator has the same two indexer plans as attn_full_1m (ops/attn_1m.py), picked by ``target.length`` (short while
``target.length + M <= 128K``): the contiguous one, where the indexer scores the whole prefix on every rank (attn_full's
plan), and the rank-sliced one, eight ``capacity / 8`` slices with the candidates merged over NVLS.

  short given  (layout.op_capacity: the served context reaches past 128k, attn_full_1m bound on the indexed layers)
               ``target.capacity`` is the route's capacity; before every call the glue sets ``target.length`` on the
               host from route.long_prefix, 0 or route.SHORT, so a captured graph holds one plan and the per-mode graphs
               (hooks.py, spec_round.py) hold both -- as ops/attn_1m.py does for the attention-only binding
  short None   the contiguous plan only: ``target.capacity`` is 128K, ``target.length`` stays 0, and the route's limit is
               lowered to 128K rows (positions < 131072)

``run`` is the package's ``kernel.run`` without its ``@torch.inference_mode()`` (``__wrapped__``, called under our
loop's no_grad): its outputs feed the next layer's operator, and inference tensors cannot be updated in place outside
inference mode.

``GLM53_IDX_LAYER_CHECK=1`` (eager forwards only, debug): the first ``CHECK_CALLS`` calls of every (layer, M, plan)
also run today's path on the same input -- SGLang's decoder layer with attn_full (attn_full_1m) and moe_nvfp4 bound,
then layer i + 1's input seam -- and log the cosine and max relative error of pre_next and residual_next, and the
selection overlap. The operator runs second, so the caches it reads and writes are its own.
"""
from __future__ import annotations

import logging
import os
from types import SimpleNamespace

import torch
import torch.distributed as dist

from sglang.srt.distributed import get_tp_group
from sglang.srt.model_executor.runner_utils.capture_mode import get_is_capture_mode

from .. import config
from ..mem import layout
from ..model.forward import route
from .registry import idx_layer_plan, load
from . import ROUTE_CHECK
from .weights import cos_sin as _cos_sin
from .layer import _layer

logger = logging.getLogger(__name__)

CAPACITY = 128 * 1024                   # the operator's contiguous plan (kernel._plan: short)
CHECK = os.environ.get('GLM53_IDX_LAYER_CHECK', '0') != '0'
CHECK_CALLS = int(os.environ.get('GLM53_IDX_LAYER_CHECK_CALLS', '2'))
DEFAULT_SET = 'SEL_PUSH=0'
SET = os.environ.get('GLM53_IDX_LAYER_SET', DEFAULT_SET)


def apply_switches(module, spec, what):
    """``spec``: "NAME=VALUE,..." -> setattr(module, NAME, int / float / str VALUE); every NAME must already exist."""
    done = {}
    for item in filter(None, (s.strip() for s in spec.split(','))):
        name, value = item.split('=', 1)
        assert hasattr(module, name), f'{what}: no switch {name} in {module.__name__}'
        old = getattr(module, name)
        new = type(old)(float(value)) if isinstance(old, (bool, int)) and not isinstance(old, float) else type(old)(value)
        setattr(module, name, new)
        done[name] = (old, new)
    if done:
        logger.info('nv_glm53_tp8 %s switches: %s', what, ', '.join(f'{k} {a} -> {b}' for k, (a, b) in done.items()))
    return done


def _target(attn0, layers, capacity=CAPACITY):
    cfg = SimpleNamespace(hidden=config.HIDDEN, q_lora=config.Q_LORA, kv_lora=config.KV_LORA, rope=config.ROPE,
                          nope=config.NOPE, v_dim=config.V_DIM, index_heads=config.INDEX_HEADS,
                          index_dim=config.INDEX_DIM, index_topk=config.INDEX_TOPK)
    dev = attn0.o_proj.weight.device
    return SimpleNamespace(cfg=cfg, local_heads=config.LOCAL_HEADS, softmax_scale=float(attn0.scaling), eps=config.EPS,
                           capacity=capacity, page_size=config.PAGE_SIZE, length=0, layers=layers, device=dev,
                           cos_sin=_cos_sin(attn0.rotary_emb, capacity, dev))


def _idx_layer(layer, next_layer, pool, capacity=CAPACITY):
    """noidx_layer's layer namespace plus the indexer and the next layer's input-norm weight."""
    ns = _layer(layer, pool, capacity)
    attn, ix = layer.self_attn, layer.self_attn.indexer
    wk_weights = (ix.wk_weights_proj.weight if hasattr(ix, 'wk_weights_proj')
                  else torch.cat((ix.wk.weight, ix.weights_proj.weight), 0).to(torch.bfloat16).contiguous())
    assert tuple(ix.wq_b.weight.shape) == (config.INDEX_HEADS * config.INDEX_DIM, config.Q_LORA)
    assert tuple(wk_weights.shape) == (config.INDEX_DIM + config.INDEX_HEADS, config.HIDDEN)
    assert ix.k_norm.weight.dtype == torch.float32 and ix.k_norm.bias is not None
    cache = pool.index_k_with_scale_buffer[layer.layer_id - pool.start_layer]
    assert cache.dtype == torch.uint8 and cache.shape[1] == config.INDEX_PAGE_BYTES, (cache.dtype, cache.shape)
    assert cache.shape[0] >= 1 + capacity // config.PAGE_SIZE
    ns.indexer = SimpleNamespace(wq_b=SimpleNamespace(weight=ix.wq_b.weight), wk_weights=wk_weights,
                                 k_norm_w=ix.k_norm.weight, k_norm_b=ix.k_norm.bias,
                                 ln_eps=float(ix.k_norm.variance_epsilon),
                                 gate_scale=float(ix.softmax_scale * ix.n_heads ** -0.5),
                                 cache=cache[1:1 + capacity // config.PAGE_SIZE])       # page g: positions 64 g ..
    ns.next_norm_in = next_layer.input_layernorm.weight
    assert float(attn.scaling) > 0
    return ns


class IdxLayerOps:
    """idx_layer bound over the full-indexer MoE layers. ``fused[i]``: iteration i is the operator."""

    def __init__(self, model, policy, pool, layer_ops, capacity=CAPACITY, short=None):
        self.name, self.fused, self.calls, self.checked = None, [False] * config.LAYERS, 0, {}
        self.short = short
        idx = [i for i in range(config.LAYERS) if idx_layer_plan(config.indexed(i), i < config.DENSE_LAYERS, policy)]
        if not idx:
            return
        assert layer_ops is not None, 'idx_layer hands its pair to noidx_layer: bind noidx_layer too'
        assert all(layer_ops.fused[i + 1] for i in idx), 'idx_layer needs noidx_layer on every layer after it'
        tp = get_tp_group()
        assert tp.world_size == config.TP and dist.get_world_size() == config.TP, \
            'idx_layer rendezvous on WORLD: TP8 with no DP / PP is required'
        self.name = idx_layer_plan(True, False, policy)[0]
        self.module, rows = load(self.name)
        self.rows = set(rows)
        self.layers, self.layer_ops = model.layers, layer_ops
        self.index = {i: j for j, i in enumerate(idx)}                  # engine layer id -> the operator's layer index
        if short is None:
            capacity = CAPACITY                                         # the contiguous plan's rows
            route.set_limit(CAPACITY)
        else:
            # both plans over the route's capacity (eight slices of capacity / 8 rows past 128k)
            assert capacity % layout.LONG_GRAIN == 0 and short == CAPACITY < capacity, (capacity, short)
        ns = [_idx_layer(model.layers[i], model.layers[i + 1], pool, capacity) for i in idx]
        self.target = _target(model.layers[idx[0]].self_attn, ns, capacity)
        self._run = self.module.run.__wrapped__                         # without @torch.inference_mode()
        apply_switches(self.module, SET, self.name)
        self.module.prepare(self.target)                                # collective: every rank, same order
        for i in idx:
            self.fused[i] = True
        logger.info('nv_glm53_tp8 %s prepared for %d layers (%s..%s), M in %s: capacity %d, %s', self.name, len(idx),
                    idx[0], idx[-1], sorted(self.rows), capacity,
                    'contiguous plan only' if short is None else f'contiguous plan to {short}, then sliced')

    @property
    def bound(self):
        return {self.name: [i for i, f in enumerate(self.fused) if f]} if self.name else {}

    def run(self, i, pre, residual, positions, forward_batch, check=None):
        """(pre_next, residual_next, selection) of layer i. ``check``: today's path as a callable of (pre, residual)
        -> (pre_next, residual_next, selection), for GLM53_IDX_LAYER_CHECK."""
        self.calls += 1
        M = pre.shape[0]
        if self.calls == 1 and ROUTE_CHECK:
            logger.info('nv_glm53_tp8 %s fired: layer %d M=%d mode=%s', self.name, i, M, forward_batch.forward_mode.name)
        pos = positions.to(torch.int64)
        long = self.short is not None and route.long_prefix(forward_batch)
        want, key = None, (i, M, long)
        if (check is not None and CHECK and self.checked.get(key, 0) < CHECK_CALLS and not get_is_capture_mode()
                and not torch.cuda.is_current_stream_capturing()):
            self.checked[key] = self.checked.get(key, 0) + 1
            want = check(pre.clone(), residual.clone())
        if self.short is not None:                                      # kernel._plan: short while length + M <= 128K
            self.target.length = self.short if long else 0
        # [layer, fused] indexer attention, both seams, the MoE, ending with layer i + 1's input seam
        out = self._run(self.target, self.index[i], pre, residual, pos)
        if want is not None:
            _report(i, M, out, want, long)
        return out


def _report(i, M, got, want, long=False):
    def cmp(a, b):
        a, b = a.float().reshape(M, -1), b.float().reshape(M, -1)
        cos = torch.nn.functional.cosine_similarity(a, b, dim=-1).min().item()
        rel = ((a - b).norm(dim=-1) / b.norm(dim=-1).clamp_min(1e-12)).max().item()
        return cos, rel
    (c0, r0), (c1, r1) = cmp(got[0], want[0]), cmp(got[1], want[1])
    overlap = []
    for m in range(M):
        g, w = got[2][m], want[2][m]
        g, w = set(g[g >= 0].tolist()), set(w[w >= 0].tolist())
        overlap.append(len(g & w) / max(len(w), 1))
    logger.info('nv_glm53_tp8 idx_layer check: layer %d M=%d pre_next cos %.6f rel %.4f, residual_next cos %.6f rel '
                '%.4f, selection overlap min %.4f, plan %s', i, M, c0, r0, c1, r1, min(overlap),
                'long' if long else 'short')


def bind(model, policy, pool, layer_ops, capacity=CAPACITY, short=None):
    """Returns ({operator name: layer ids}, IdxLayerOps or None). ``capacity`` / ``short``: layout.op_capacity's."""
    ops = IdxLayerOps(model, policy, pool, layer_ops, capacity, short)
    return ops.bound, (ops if ops.name else None)
