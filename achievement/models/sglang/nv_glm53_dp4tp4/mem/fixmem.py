"""fixmem: SGLang's attention weights released once the operators hold their own copies.

With the default operators (ops/registry.py OPERATORS: the _fm layer operators on every MoE layer 3 .. 77,
nvfp4/dp4_attn_idx_fm on the dense layers 0 .. 2) every target layer's attention has a re-laid-out copy of its
weights in an operator; SGLang's own tensors are then read only by the forwards the operators decline (prefill /
extend, eager verifies, wider graphs). ``GLM53_FIXMEM`` (on unless ``0``) makes the copies at load --
GlmMoeDsaForCausalLM.load_weights, after SGLang's post_load_weights (w_kc / w_vc split out of kv_b_proj) and before
the scheduler sizes the KV pool -- one layer at a time, and releases SGLang's tensors as it goes:

  fused_qkv_a_proj_with_mqa, q_b_proj, o_proj, kv_b_proj, w_kc, w_vc   every target layer
  indexer.wq_b, indexer.wk_weights_proj                                  the full-indexer layers

Their modules keep their parameters (shapes, dtypes, strides), re-pointed at a shared scratch of one layer's size
(Scratch; two with PREFETCH, layer i on scratch i % 2). Before SGLang's own attention forward of a layer runs
(rows > 0), the layer's tensors are written into its scratch from the operator's copy -- the copy's layout inverted (the operator's ``restore``) and kv_b_proj
recomposed from w_kc | w_vc, both exact (checked against SGLang's tensors at load, before each release) -- so those
forwards keep SGLang's numerics at ~0.4 GB of device copies per layer. The operators' forwards (every captured verify
of 1 .. 32 requests per DP rank, the dense layers' verifies) never read the scratch.

The KV pool is then sized against the memory the copies leave (the scheduler's _profile_available_bytes): at
SGLang's default --mem-fraction-static the pool is stock's. ``GLM53_FIXMEM=0`` keeps SGLang's tensors (the
operators' prepare makes its copies at bind, as before).
"""
from __future__ import annotations

import collections
import gc
import logging
import os
import time
import types
from types import SimpleNamespace

import torch

from .. import config

logger = logging.getLogger(__name__)

FIXMEM = os.environ.get('GLM53_FIXMEM', '1') != '0'
# the weights' layout for the operators (both: SGLang's KV pool at stock size, the same operators and numerics):
#   relayout  the operators' tile-major copies (one per layer, made at load) and SGLang's attention tensors released,
#             refilled from the copies for SGLang's own attention forwards (prefill / extend, eager verifies)
#   native    the operators read SGLang's row-major tensors in place: nothing copied, nothing released; only the
#             full-indexer layers' q_a | kv_a + wk | weights_proj and q_b + wq_b pairs are colocated (each tensor
#             re-pointed, its shape / strides / values unchanged, into one buffer: the operators' fused GEMMs read the
#             pair as one weight)
#   auto      (default) relayout on a PD-disaggregated decode node (server_args.disaggregation_mode == 'decode': no
#             prefill, the restores never run), native elsewhere (a mixed or prefill node: SGLang's own layout, no
#             restore on every prefill) -- resolve_layout, from the target's __init__, before any operator is imported
LAYOUT = os.environ.get('GLM53_WEIGHT_LAYOUT', 'auto')
assert LAYOUT in ('auto', 'relayout', 'native'), f'GLM53_WEIGHT_LAYOUT={LAYOUT}: auto, relayout or native'
# what native changes besides the layout (only where the env does not say otherwise): the indexed layers' operator
# is dp4_layer_idx_fm (dp4_layer_idx_v2 has no native form: it would copy its weights next to SGLang's), and the
# whole-NextN draft operators stay off (no native form: their tiled copies, or SGLang's NextN released behind a
# restore on every prefill; their engine gain is ~1.00x)
NATIVE_DEFAULTS = {'GLM53_OP_LAYER_IDX': 'nvfp4/dp4_layer_idx_fm', 'GLM53_FUSED_MTP_EXTEND': '0',
                   'GLM53_FUSED_MTP_CHAIN': '0'}


def resolve_layout(server_args=None, env=None):
    """GLM53_WEIGHT_LAYOUT=auto made relayout or native from the node's role, written back into ``env`` (the operator
    kernels read it at import) with native's defaults (NATIVE_DEFAULTS, setdefault). Returns (layout, why)."""
    global LAYOUT
    env = os.environ if env is None else env
    want = env.get('GLM53_WEIGHT_LAYOUT', 'auto')
    assert want in ('auto', 'relayout', 'native'), f'GLM53_WEIGHT_LAYOUT={want}: auto, relayout or native'
    if want == 'auto':
        if server_args is None:
            server_args = config.server_args()
        mode = str(getattr(server_args, 'disaggregation_mode', 'null') or 'null').lower()
        layout, why = ('relayout' if mode == 'decode' else 'native'), f'auto, disaggregation_mode={mode}'
    else:
        layout, why = want, f'GLM53_WEIGHT_LAYOUT={want}'
    if env is os.environ:
        import sys
        late = [n for n, m in list(sys.modules.items()) if n.startswith('nv_glm53_dp4tp4.ops.fused.nvfp4.')
                and hasattr(m, 'NATIVE') and m.NATIVE != (layout == 'native')]
        assert not late, f'fixmem: {late} imported before the layout was resolved ({layout})'
    env['GLM53_WEIGHT_LAYOUT'] = layout
    if layout == 'native':
        for k, v in NATIVE_DEFAULTS.items():
            env.setdefault(k, v)
    if env is os.environ:
        LAYOUT = layout
    return layout, why
PREFETCH = os.environ.get('GLM53_FIXMEM_PREFETCH', '1') != '0'
# the restores by ops/untile.py's Triton kernels (0: the operators' own restore, torch copies) and kv_b_proj recomposed
# only for the forwards that read it (the DSA backend's use_mha: MHA_ONE_SHOT prefills of <= 2048 keys)
FAST = os.environ.get('GLM53_FIXMEM_FAST', '1') != '0'

# role -> the operator fixmem knows how to release under (its attention module holds the copies)
_OPS = {'layer_idx': ('nvfp4/dp4_layer_idx_fm', 'nvfp4/dp4_layer_idx_v2'),
        'layer_noidx': ('nvfp4/dp4_layer_noidx_fm', 'nvfp4/dp4_layer_noidx_v2'),
        'attn_idx': ('nvfp4/dp4_attn_idx_fm',)}
_BOUND = {}             # role -> the name of _OPS[role] the policy binds (_why_not)


class Scratch:
    """One layer's SGLang attention tensors, shared by every released layer: the modules' parameters point here."""

    def __init__(self, dev):
        H, LH, QL, KL, R, N, V = (config.HIDDEN, config.LOCAL_HEADS, config.Q_LORA, config.KV_LORA, config.ROPE,
                                  config.NOPE, config.V_DIM)
        e = lambda *shape: torch.empty(*shape, dtype=torch.bfloat16, device=dev)
        self.fused_qkv_a = e(QL + KL + R, H)
        self.q_b = e(LH * (N + R), QL)
        self.kc = e(LH, KL, N)              # w_kc's storage: SGLang's w_kc is kc.transpose(1, 2) [64, 192, 512]
        self.vc = e(LH, V, KL)              # w_vc's storage: SGLang's w_vc is vc.transpose(1, 2) [64, 512, 256]
        self.o_proj = e(H, LH * V)
        self.kv_b = e(LH * (N + V), KL)
        self.wq_b = e(config.INDEX_HEADS * config.INDEX_DIM, QL)
        self.wk_weights_proj = e(config.INDEX_DIM + config.INDEX_HEADS, H)
        self.bytes = sum(t.numel() * 2 for t in vars(self).values() if isinstance(t, torch.Tensor))

    def compose_kv_b(self, fast=False):
        """kv_b_proj from w_kc | w_vc (deepseek_weight_loader.post_load_weights' split, inverted): per head its 192
        nope rows (w_kc[h]) then its 256 v rows (w_vc[h]^T)."""
        LH, N, V, KL = config.LOCAL_HEADS, config.NOPE, config.V_DIM, config.KV_LORA
        kvb = self.kv_b.view(LH, N + V, KL)
        if fast:
            from .untile import kv_b_nope
            kv_b_nope(self.kc, kvb)
        else:
            kvb[:, :N].copy_(self.kc.transpose(1, 2))
        kvb[:, N:].copy_(self.vc)


def fast_pairs(w, S):
    """[(tiled copy [nt, KB, tm, 64], scratch rows [n, K], first row)] of one layer's operator copies -- the
    operators' restore mapping (dp4_attn_noidx_fm: the blocked dict; dp4_attn_idx(_fm): the _Layer's tile_weights)."""
    if isinstance(w, dict):
        t = lambda x, K: x.view(-1, K // 64, 128, 64)
        H, QL = config.HIDDEN, config.Q_LORA
        return [(t(w['qkv'], H), S.fused_qkv_a, 0), (t(w['qb'], QL), S.q_b, 0),
                (t(w['kc'], config.NOPE), S.kc.view(-1, config.NOPE), 0),
                (t(w['vc'], config.KV_LORA), S.vc.view(-1, config.KV_LORA), 0),
                (t(w['o'], config.LOCAL_HEADS * config.V_DIM), S.o_proj, 0)]
    qa = config.Q_LORA
    return [(w.w_qa, S.fused_qkv_a[:qa], 0), (w.w_kvw, S.fused_qkv_a[qa:], 0),
            (w.w_kvw, S.wk_weights_proj, S.fused_qkv_a.shape[0] - qa), (w.w_q2, S.q_b, 0),
            (w.w_q2, S.wq_b, S.q_b.shape[0]), (w.w_kc, S.kc.view(-1, config.NOPE), 0),
            (w.w_vc, S.vc.view(-1, config.KV_LORA), 0), (w.w_o, S.o_proj, 0)]


def restore_fast(w, S):
    from .untile import untile
    for W, dst, r0 in fast_pairs(w, S):
        untile(W, dst, r0)


def _need_kv_b():
    """Whether this forward's attention reads kv_b_proj: the DSA backend's MHA_ONE_SHOT prefills (use_mha)."""
    try:
        from sglang.srt.model_executor.forward_context import get_attn_backend
        b = get_attn_backend()
        b = getattr(b, 'primary', b)
        return bool(getattr(b, 'use_mha', True))
    except Exception:                                   # noqa: BLE001  (no backend context: compose it)
        return True


def _sgl_tensors(attn, indexed):
    """(owner, attribute, scratch name) of every SGLang tensor fixmem releases on a layer."""
    out = [(attn.fused_qkv_a_proj_with_mqa, 'weight', 'fused_qkv_a'), (attn.q_b_proj, 'weight', 'q_b'),
           (attn.o_proj, 'weight', 'o_proj'), (attn.kv_b_proj, 'weight', 'kv_b'), (attn, 'w_kc', 'w_kc'),
           (attn, 'w_vc', 'w_vc')]
    if indexed:
        out += [(attn.indexer.wq_b, 'weight', 'wq_b'), (attn.indexer.wk_weights_proj, 'weight', 'wk_weights_proj')]
    return out


def _scratch_view(S, name):
    if name == 'w_kc':
        return S.kc.transpose(1, 2)
    if name == 'w_vc':
        return S.vc.transpose(1, 2)
    return getattr(S, name)


def _why_not(lm):
    """Why fixmem may not release this model's attention tensors, or None."""
    from ..ops.registry import plan
    from ..model.forward.route import check_shape
    policy = lm.aa_policy
    if not policy.enabled:
        return 'GLM53_FUSED=0'
    for role, names in _OPS.items():
        bound = plan(role, policy)
        if len(bound) != 1 or bound[0] not in names:
            return f'role {role} binds {bound}, not one of {list(names)}'
        _BOUND[role] = bound[0]
    if plan('layer', policy):
        return 'the whole-layer role is bound'
    why = check_shape(lm)
    if why is not None:
        return why
    from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod
    from sglang.srt.models import deepseek_v2 as _sgl
    meta = Scratch('meta')                     # the scratch's shapes and strides, no memory
    for i, layer in enumerate(lm.model.layers):
        attn = layer.self_attn
        if not isinstance(attn, _sgl.DeepseekV2AttentionMLA):
            return f'layer {i}: {type(attn).__name__}'
        if config.indexed(i) and not hasattr(attn.indexer, 'wk_weights_proj'):
            return f'layer {i}: the indexer\'s wk / weights_proj are not fused (wk_weights_proj)'
        for owner, attr, _ in _sgl_tensors(attn, config.indexed(i)):
            t = getattr(owner, attr, None)
            if not isinstance(t, torch.Tensor) or t.dtype != torch.bfloat16:
                return f'layer {i} {attr}: not a BF16 tensor'
            if attr == 'weight' and not isinstance(getattr(owner, 'quant_method', None), UnquantizedLinearMethod):
                return f'layer {i}: {type(owner).__name__} is quantized ({type(owner.quant_method).__name__})'
        for owner, attr, name in _sgl_tensors(attn, config.indexed(i)):
            t, v = getattr(owner, attr), _scratch_view(meta, name)
            if tuple(t.shape) != tuple(v.shape) or t.stride() != v.stride():
                return f'layer {i} {name}: {tuple(t.shape)} / {t.stride()}, the scratch\'s {tuple(v.shape)} / {v.stride()}'
    return None


def _op_attention(role):
    """The attention module of the operator a role binds: where its copies live (weights_for / adopt / restore)."""
    from ..ops.registry import load
    module, _ = load(_BOUND[role])
    return {'layer_idx': lambda m: m.attn, 'layer_noidx': lambda m: m.ATT, 'attn_idx': lambda m: m}[role](module)


def _layer_ops():
    """[(layer id, its operator's attention module)] for the 78 target layers (ops/registry.py roles)."""
    ops = {}
    for i in range(config.LAYERS):
        if config.dense(i):
            assert config.indexed(i), f'dense layer {i} without an indexer: no operator holds its attention'
            ops[i] = 'attn_idx'
        else:
            ops[i] = 'layer_idx' if config.indexed(i) else 'layer_noidx'
    mods = {role: _op_attention(role) for role in set(ops.values())}
    return [(i, mods[ops[i]]) for i in range(config.LAYERS)]


class _Filler:
    """The layers' restores before SGLang's attention of each (see PREFETCH): ``fills[i](S)`` writes layer i's tensors
    into scratch S (the operator's restore, then kv_b_proj). Prefetched: layer i's into scratch i % 2 on the side
    stream, after the last attention that read that scratch (layer i - 2's); the layer's attention waits for it. Inside
    a CUDA-graph capture (the warm-ups' fallbacks) every restore is the caller stream's."""

    def __init__(self, scratches, dev):
        self.S, self.fills = scratches, {}
        self.side = torch.cuda.Stream(device=dev) if len(scratches) > 1 else None
        self.ready, self.done = {}, [None] * len(scratches)
        self.pending = None

    def _issue(self, i, main):
        k = i % len(self.S)
        with torch.cuda.stream(self.side):
            if self.done[k] is not None:
                self.side.wait_event(self.done[k])
            else:
                self.side.wait_stream(main)
            self.fills[i](self.S[k])
            ev = torch.cuda.Event()
            ev.record(self.side)
        self.ready[i] = ev

    def before(self, i):
        main = torch.cuda.current_stream()
        if self.side is None or torch.cuda.is_current_stream_capturing():
            self.fills[i](self.S[i % len(self.S)])
            return
        if self.pending != i:                       # not prefetched: the forward's first SGLang attention
            # A CUDA graph replay on ``main`` skips ``after()`` and leaves ``self.done``
            # pointing at already-signaled events from an earlier eager pass. Clear them
            # so ``self.side`` synchronizes with ``main`` before overwriting ``S[k]``.
            self.done = [None] * len(self.S)
            self._issue(i, main)
        main.wait_event(self.ready.pop(i))
        self.pending = i + 1 if (i + 1) in self.fills else None
        if self.pending is not None:
            self._issue(self.pending, main)

    def after(self, i):
        if self.side is None or torch.cuda.is_current_stream_capturing():
            return
        ev = torch.cuda.Event()
        ev.record(torch.cuda.current_stream())
        self.done[i % len(self.S)] = ev


RESTORES = collections.Counter()      # (forward mode, rows, capturing) -> layer restores (SGLang attention forwards)
_RESTORES_LOGGED = [0]


def _count_restore(i, kwargs, args, hs):
    """Every restore is a forward the operators declined; on a PD decode node there should be none. Counted per
    (mode, rows, capturing) and logged at the first, then every 780 (10 forwards of 78 layers)."""
    fb = kwargs.get('forward_batch', args[2] if len(args) > 2 else None)
    mode = getattr(getattr(fb, 'forward_mode', None), 'name', '?')
    key = (mode, int(hs.shape[0]) if isinstance(hs, torch.Tensor) else -1, torch.cuda.is_current_stream_capturing())
    RESTORES[key] += 1
    n = sum(RESTORES.values())
    if n == 1 or n - _RESTORES_LOGGED[0] >= 780:
        _RESTORES_LOGGED[0] = n
        logger.warning('nv_glm53_dp4tp4 fixmem: %d layer restores so far (SGLang attention forwards the operators '
                       'declined), last layer %d; by (mode, rows, capturing): %s', n, i, dict(RESTORES.most_common(8)))


def _materializing(attn, i, filler):
    """attn.forward, the layer's SGLang tensors written into its scratch first (rows > 0). ops.wrap, binding later,
    keeps it as the module's own forward (aa_orig_forward): only the forwards its operator declines get here."""
    orig = attn.forward

    def forward(*args, **kwargs):
        hs = kwargs.get('hidden_states', args[1] if len(args) > 1 else None)
        if isinstance(hs, torch.Tensor) and hs.shape[0] == 0:
            return orig(*args, **kwargs)
        _count_restore(i, kwargs, args, hs)
        filler.before(i)
        out = orig(*args, **kwargs)
        filler.after(i)
        return out

    attn.forward = forward
    attn.aa_fixmem = True


def _dst(S):
    return SimpleNamespace(fused_qkv_a=S.fused_qkv_a, q_b=S.q_b, kc=S.kc, vc=S.vc, o_proj=S.o_proj, wq_b=S.wq_b,
                           wk_weights_proj=S.wk_weights_proj)


def _colocate(lm):
    """GLM53_WEIGHT_LAYOUT=native: each full-indexer layer's pairs (fused_qkv_a, wk_weights_proj) and (q_b_proj, wq_b)
    moved into one buffer each, the second's rows right after the first's -- every parameter re-pointed at its own
    rows (shape, strides and values unchanged), one layer's buffers at a time (peak: one layer's, ~0.1 GB)."""
    dev = lm.model.layers[0].self_attn.o_proj.weight.device
    t0 = time.perf_counter()
    alloc0, moved = torch.cuda.memory_allocated(dev), 0
    with torch.no_grad():
        for i in config.INDEXED_LAYERS:
            attn = lm.model.layers[i].self_attn
            for pair in ((attn.fused_qkv_a_proj_with_mqa, attn.indexer.wk_weights_proj),
                         (attn.q_b_proj, attn.indexer.wq_b)):
                a, b = (m.weight for m in pair)
                assert a.is_contiguous() and b.is_contiguous() and a.shape[1:] == b.shape[1:] and a.dtype == b.dtype
                joint = torch.empty((a.shape[0] + b.shape[0],) + tuple(a.shape[1:]), dtype=a.dtype, device=dev)
                joint[:a.shape[0]].copy_(a)
                joint[a.shape[0]:].copy_(b)
                for m, rows in zip(pair, (joint[:a.shape[0]], joint[a.shape[0]:])):
                    assert torch.equal(m.weight, rows)
                    m.weight.data = rows
                moved += joint.numel() * joint.element_size()
                del a, b, joint
    torch.cuda.synchronize(dev)
    summary = dict(layout='native', colocated_gib=moved / 2**30,
                   allocated_delta_gib=(torch.cuda.memory_allocated(dev) - alloc0) / 2**30,
                   seconds=time.perf_counter() - t0)
    lm.aa_fixmem = SimpleNamespace(summary=summary)
    logger.info('nv_glm53_dp4tp4 fixmem: native layout, the operators read SGLang\'s weights in place; %d full-indexer '
                'layers\' q_a | kv_a + wk | weights_proj and q_b + wq_b colocated (%.2f GiB moved), allocated %+.2f GiB '
                '(%.1f s)', len(config.INDEXED_LAYERS), summary['colocated_gib'], summary['allocated_delta_gib'],
                summary['seconds'])
    return summary


def log_native_copies():
    """After bind (route.TargetRoute): the bytes the native layout's operators copied all the same (two weights they
    read as one not colocated) -- 0 when _colocate ran."""
    if LAYOUT != 'native':
        return
    import sys
    copied = sum(m.COPIED[0] for name, m in sys.modules.items()
                 if name.startswith('nv_glm53_dp4tp4.ops.fused.nvfp4.') and name.endswith('kernel') and hasattr(m, 'COPIED'))
    (logger.info if copied == 0 else logger.warning)(
        'nv_glm53_dp4tp4 fixmem: native layout, the operators copied %.3f GiB of weights', copied / 2**30)


def release(lm):
    """Make the operators' copies and release SGLang's attention tensors (see the module docstring); under
    GLM53_WEIGHT_LAYOUT=native colocate the pairs the operators read as one weight instead. Every rank, at load.
    Returns a summary dict, or None when fixmem stays off."""
    if not FIXMEM:
        logger.info('nv_glm53_dp4tp4 fixmem: GLM53_FIXMEM=0, SGLang\'s attention weights stay')
        return None
    if getattr(lm, 'aa_fixmem', None) is not None:
        raise RuntimeError('fixmem: the target\'s weights were loaded twice (a reload after release is not supported)')
    why = _why_not(lm)
    if why is not None:
        logger.warning('nv_glm53_dp4tp4 fixmem: off (%s), SGLang\'s attention weights stay', why)
        return None
    assert LAYOUT != 'auto', 'fixmem: the layout is resolved in the target\'s __init__ (resolve_layout)'
    if LAYOUT == 'native':
        return _colocate(lm)
    from ..ops.adapters import weights_ns
    dev = lm.model.layers[0].self_attn.o_proj.weight.device
    t0 = time.perf_counter()
    torch.cuda.synchronize(dev)
    gc.collect()
    torch.cuda.empty_cache()
    free0, alloc0 = torch.cuda.mem_get_info(dev)[0], torch.cuda.memory_allocated(dev)
    scratches = [Scratch(dev) for _ in range(2 if PREFETCH else 1)]
    filler = _Filler(scratches, dev)
    released = copied = 0
    with torch.no_grad():
        for i, op in _layer_ops():
            attn = lm.model.layers[i].self_attn
            indexed = config.indexed(i)
            sgl = _sgl_tensors(attn, indexed)
            ns = weights_ns(attn, i, indexed)
            before = torch.cuda.memory_allocated(dev)
            w = op.weights_for(ns)
            copied += torch.cuda.memory_allocated(dev) - before
            del ns
            # the copy inverted must be SGLang's tensors exactly, before they go; the layer's scratch: i % 2
            S = scratches[i % len(scratches)]
            if FAST:
                restore_fast(w, S)
            else:
                op.restore(w, _dst(S))
            S.compose_kv_b(fast=FAST)
            for owner, attr, name in sgl:
                t, v = getattr(owner, attr), _scratch_view(S, name)
                assert tuple(t.shape) == tuple(v.shape) and t.stride() == v.stride(), (i, attr, t.stride(), v.stride())
                assert torch.equal(t, v), f'fixmem: layer {i} {name}: the operator copy does not restore SGLang\'s'
            op.adopt(i, w)
            before = torch.cuda.memory_allocated(dev)
            for owner, attr, name in sgl:
                t, v = getattr(owner, attr), _scratch_view(S, name)
                if isinstance(t, torch.nn.Parameter):
                    t.data = v
                else:
                    setattr(owner, attr, v)
            del t, sgl
            released += before - torch.cuda.memory_allocated(dev)

            def fill(S, op=op, w=w):
                if FAST:
                    restore_fast(w, S)
                else:
                    op.restore(w, _dst(S))
                if not FAST or _need_kv_b():
                    S.compose_kv_b(fast=FAST)
            filler.fills[i] = fill
            _materializing(attn, i, filler)
    torch.cuda.synchronize(dev)
    gc.collect()
    torch.cuda.empty_cache()
    free1, alloc1 = torch.cuda.mem_get_info(dev)[0], torch.cuda.memory_allocated(dev)
    summary = dict(layers=config.LAYERS, released_gib=released / 2**30, copies_gib=copied / 2**30,
                   scratch_gib=sum(x.bytes for x in scratches) / 2**30, allocated_delta_gib=(alloc1 - alloc0) / 2**30,
                   device_free_gib=(free0 / 2**30, free1 / 2**30), seconds=time.perf_counter() - t0)
    lm.aa_fixmem = SimpleNamespace(scratches=scratches, filler=filler, summary=summary)
    logger.info('nv_glm53_dp4tp4 fixmem: SGLang\'s attention weights released on %d layers: %.2f GiB released, '
                '%.2f GiB operator copies, %.2f GiB scratch (%s), allocated %+.2f GiB, device free %.2f -> %.2f GiB '
                '(%.1f s)', config.LAYERS, summary['released_gib'], summary['copies_gib'], summary['scratch_gib'],
                ('prefetched x2' if PREFETCH else 'one, synchronous') + (', fast restores' if FAST else ''),
                summary['allocated_delta_gib'], *summary['device_free_gib'], summary['seconds'])
    return summary
