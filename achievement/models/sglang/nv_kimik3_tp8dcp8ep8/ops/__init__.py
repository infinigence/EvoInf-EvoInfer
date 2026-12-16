"""Binding an operator in front of SGLang's loaded modules (collective: every rank binds the same set, in order).

An operator goes in as an instance-level ``forward`` on the module its role names (ops/registry.py ROLES): the
module keeps its class (SGLang tests isinstance on the decoder's self_attn / mlp), its own forward is kept as
``aa_orig_forward``, and the wrapper runs the operator only while the route's loop has set ``aa_active`` -- every
other forward (prefill, idle, SGLang's own model loop under K3_FUSED=0 is never reached with it set) is SGLang's.
The adapter may still decline a routed call (a row count it does not serve) by returning None.

``K3_ROUTE_CHECK=1`` (debug): every bound operator logs "<op> fired" on its first served call.
"""
from __future__ import annotations

import logging
import os
import types

from .. import config
from .registry import load, plan

logger = logging.getLogger(__name__)

ROUTE_CHECK = os.environ.get('K3_ROUTE_CHECK', '0') != '0'


def _routed_forward(self, *args, **kwargs):
    if self.aa_active:
        out = self.aa_run(*args, **kwargs)
        if out is not None:
            self.aa_calls += 1
            if self.aa_calls == 1 and ROUTE_CHECK:
                logger.info('nv_kimik3_tp8dcp8ep8 %s fired: layer %d', self.aa_op, self.aa_layer)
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
    """(layer id, SGLang module) of every module a role's operator stands in for."""
    from sglang.srt.models import kimi_k3 as _sgl
    want = {'mla': ('self_attn', _sgl.KimiK3MLAAttention, config.MLA_LAYERS),
            'kda': ('self_attn', _sgl.KimiK3DeltaAttention, config.KDA_LAYERS),
            'moe': ('mlp', _sgl.KimiK3MoE, range(config.DENSE_LAYERS, config.LAYERS)),
            'mlp': ('mlp', _sgl.KimiK3MLP, range(config.DENSE_LAYERS)),
            'layer': (None, _sgl.KimiK3DecoderLayer, range(config.LAYERS))}
    attr, cls, layers = want[role]
    out = []
    for i in layers:
        mod = model.layers[i] if attr is None else getattr(model.layers[i], attr)
        assert isinstance(mod, cls), f'layer {i} {attr or "layer"}: {type(mod).__name__}, not {cls.__name__}'
        out.append((i, mod))
    return out


def bind(model, policy, role):
    """Bind the role's operator (policy.operators[role]) over every module of the role. Returns {operator name:
    layer ids} and the prologues (callables of the device, run once per routed forward before layer 0: CUDA-graph
    re-arms)."""
    names = plan(role, policy)
    if not names:
        return {}, []
    from . import dsl_compat
    dsl_compat.install()            # before any operator tree compiles (cutlass-dsl 4.8: SGLang 0.5.23)
    from .adapters import ADAPTERS
    name = names[0]
    if name not in ADAPTERS:
        raise RuntimeError(f'{name}: no adapter in nv_kimik3_tp8dcp8ep8/ops/adapters.py')
    module, rows = load(name)
    adapter = ADAPTERS[name]
    bound, prologues = [], []
    for i, mod in targets(model, role):
        run = adapter.make(mod, module, frozenset(rows), i)
        if run is None:             # the adapter does not serve this module (e.g. a block-write layer)
            continue
        wrap(mod, name, i, run)
        bound.append(i)
    finish = getattr(adapter, 'finish', None)
    if finish is not None:          # collective: every rank bound the same modules in the same order
        finish(module)
    prologue = getattr(adapter, 'prologue', None)
    if prologue is not None:
        prologues.append(lambda device, m=module: prologue(m, device))
    return {name: bound}, prologues


def bound_modules(model):
    """Every module an operator was bound to (the route arms them inside its loop)."""
    return [mod for mod in model.modules() if hasattr(mod, 'aa_orig_forward')]
