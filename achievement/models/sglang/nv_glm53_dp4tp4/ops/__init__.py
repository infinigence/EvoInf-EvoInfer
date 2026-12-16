"""Binding an operator in front of SGLang's loaded modules (collective: every rank binds the same set, in order).

An operator goes in as an instance-level ``forward`` on the module its role names (ops/registry.py ROLES): the
module keeps its class (SGLang tests isinstance on the decoder's self_attn / mlp), its own forward is kept as
``aa_orig_forward``, and the wrapper runs the operator only while a route has set ``aa_active`` -- every other
forward (SGLang's own model loop under GLM53_FUSED=0 never sets it) is SGLang's. The adapter may still decline a
routed call (a row count it does not serve, a mode it does not run) by returning None.

``GLM53_ROUTE_CHECK=1`` (debug): every bound operator logs "<op> fired" on its first served call.
"""
from __future__ import annotations

import logging
import os
import types

from .. import config
from .registry import load, plan

logger = logging.getLogger(__name__)

ROUTE_CHECK = os.environ.get('GLM53_ROUTE_CHECK', '0') != '0'


def _routed_forward(self, *args, **kwargs):
    if self.aa_active:
        out = self.aa_run(*args, **kwargs)
        if out is not None:
            self.aa_calls += 1
            if self.aa_calls == 1 and ROUTE_CHECK:
                logger.info('nv_glm53_dp4tp4 %s fired: layer %d', self.aa_op, self.aa_layer)
            return out
    return self.aa_orig_forward(*args, **kwargs)


def wrap(mod, name, layer_id, run):
    """Put ``run`` (the adapter's call: SGLang's forward arguments in, SGLang's return value or None out) in front
    of ``mod.forward``."""
    assert not hasattr(mod, 'aa_orig_forward'), f'layer {layer_id}: {type(mod).__name__} already bound'
    mod.aa_orig_forward = mod.forward                    # the class's forward, bound to this instance
    mod.aa_op, mod.aa_layer, mod.aa_run, mod.aa_active, mod.aa_calls = name, layer_id, run, False, 0
    mod.forward = types.MethodType(_routed_forward, mod)


def targets(model, role):
    """(layer id, SGLang module) of every module a role's operator stands in for. ``model`` is the target's
    DeepseekV2Model for the target roles, the draft's DeepseekModelNextN for the mtp_* roles."""
    from sglang.srt.models import deepseek_v2 as _sgl
    if role in ('mtp_attn', 'mtp_moe'):
        layer = model.decoder
        attr, cls = ('self_attn', _sgl.DeepseekV2AttentionMLA) if role == 'mtp_attn' else ('mlp', _sgl.DeepseekV2MoE)
        mod = getattr(layer, attr)
        assert isinstance(mod, cls), f'NextN {attr}: {type(mod).__name__}, not {cls.__name__}'
        return [(config.MTP_LAYER, mod)]
    want = {'attn_idx': ('self_attn', _sgl.DeepseekV2AttentionMLA, config.INDEXED_LAYERS),
            'attn_noidx': ('self_attn', _sgl.DeepseekV2AttentionMLA, config.SHARED_LAYERS),
            'moe': ('mlp', _sgl.DeepseekV2MoE, range(config.DENSE_LAYERS, config.LAYERS)),
            'ffn': ('mlp', _sgl.DeepseekV2MLP, range(config.DENSE_LAYERS)),
            'layer': (None, _sgl.DeepseekV2DecoderLayer, range(config.LAYERS)),
            'layer_idx': (None, _sgl.DeepseekV2DecoderLayer,
                          [i for i in config.INDEXED_LAYERS if not config.dense(i)]),
            'layer_noidx': (None, _sgl.DeepseekV2DecoderLayer,
                            [i for i in config.SHARED_LAYERS if not config.dense(i)])}
    attr, cls, layers = want[role]
    out = []
    for i in layers:
        mod = model.layers[i] if attr is None else getattr(model.layers[i], attr)
        assert isinstance(mod, cls), f'layer {i} {attr or "layer"}: {type(mod).__name__}, not {cls.__name__}'
        out.append((i, mod))
    return out


def bind(model, policy, role, ctx, skip=frozenset()):
    """Bind the role's operator (policy.operators[role]) over every module of the role but those of the layers in
    ``skip`` (held by a layer operator). ``ctx`` is what the adapter may need of the server beyond the modules
    (``runner``: the target's ModelRunner -- its KV pools --, None when the route was built without one). Returns
    {operator name: layer ids} and the prologues (callables of the routed forward -- ``fwd.positions``,
    ``fwd.forward_batch``, ``fwd.device`` --, run once per routed forward before layer 0: per-forward planning,
    CUDA-graph re-arms)."""
    names = plan(role, policy)
    if not names:
        return {}, []
    mods = [(i, mod) for i, mod in targets(model, role) if i not in skip]
    if not mods:
        return {}, []
    from .adapters import ADAPTERS
    name = names[0]
    if name not in ADAPTERS:
        raise RuntimeError(f'{name}: no adapter in nv_glm53_dp4tp4/ops/adapters.py')
    module, rows = load(name)
    adapter = ADAPTERS[name]
    runs = adapter.make(module, frozenset(rows), mods, ctx)
    assert len(runs) == len(mods), f'{name}: {len(runs)} runs for {len(mods)} modules'
    for (i, mod), run in zip(mods, runs):
        wrap(mod, name, i, run)
    prologue = getattr(adapter, 'prologue', None)
    prologues = [] if prologue is None else [lambda fwd, m=module: prologue(m, fwd)]
    return {name: [i for i, _ in mods]}, prologues


def bound_modules(model):
    """Every module an operator was bound to (a route arms them around its forward)."""
    return [mod for mod in model.modules() if hasattr(mod, 'aa_orig_forward')]
