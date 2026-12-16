"""nvfp4/noidx_layer: a shared layer's whole iteration in place of the DeepseekV2DecoderLayer call, inside our loop.

    pre, residual  (layer i's input seam, as SGLang's LayerCommunicator.prepare_attn leaves them)
      -> attention over the handed selection -> allreduce + residual + RMSNorm(post_attention_layernorm)
      -> the NVFP4 MoE -> allreduce + residual + RMSNorm(layer i + 1's input_layernorm)
      -> pre_next, residual_next  (layer i + 1's input seam, already done)

So it is not a module override like the other target operators: ``verify_forward`` calls it in place of layer i,
and layer i + 1 must not run its own input seam. The layer after a fused one is either
  * another fused layer: our loop hands it (pre_next, residual_next) directly, or
  * SGLang's decoder layer (an indexed layer, or layer 77): its LayerCommunicator.prepare_attn is wrapped per
    instance (``_prepare_attn``) to pass the pair through when our loop flags the call (``hand_over``). The tail of
    prepare_attn still runs (the attention-input communicate fn, an identity at attention TP = TP, and the
    AttentionInputs the decoder clears after attention); only the allreduce + residual + norm is skipped.
Before a fused layer whose previous layer was SGLang's, our loop runs that layer's own prepare_attn (``seam_input``:
the flashinfer allreduce fusion of the previous MLP's partial + residual add + input_layernorm), which is exactly
what the decoder would have handed self_attn.

The operator has two attention plans, picked by ``target.length`` the way idx_layer's are (ops/idx_layer.py): the
128k cache while ``target.length + M <= 128K``, the whole ``target.capacity`` cache beyond.

  short given  (layout.op_capacity: the served context reaches past 128k) both plans; before every call the glue sets
               ``target.length`` on the host from route.long_prefix, 0 or route.SHORT, so a captured graph holds one
               plan and the per-mode graphs hold both
  short None   the 128k plan only: ``target.capacity`` is at most 128K and the route's limit is lowered to it (the
               speculative page past 128k would need the second plan, which ``target.length = 0`` never picks)

``run`` is the package's ``kernel.run`` without its ``@torch.inference_mode()`` (``__wrapped__``, called under our
loop's no_grad), as idx_layer's. Its root projection L2-prefetches the layer's later attention weights from an address
table the package makes on the first EAGER call of each (layer, M, plan) (``kernel._STATE['pfr']``); a graph
captured before that call holds no prefetch, so ``run`` counts such captures (``missed``, logged).

``GLM53_NOIDX_LAYER_CHECK=1`` (eager forwards only, debug), as idx_layer's check: the first ``CHECK_CALLS`` calls of
every (layer, M, plan) also run the path without the operator on the same input -- SGLang's decoder layer with
attn_noidx and moe_nvfp4 bound, then layer i + 1's input seam (the model's ``_old_idx_layer``) -- and log the cosine
and max relative error of pre_next and residual_next. The operator runs second, so the rows it writes are its own.
"""
from __future__ import annotations

import logging
import os
import types
from types import SimpleNamespace

import torch
import torch.distributed as dist

from sglang.srt.distributed import get_tp_group
from sglang.srt.model_executor.runner_utils.capture_mode import get_is_capture_mode

from .. import config
from ..mem import layout
from ..model.forward import route
from ..compat import RESIDUAL_STREAM, AttentionInputs, get_attn_tp_context, rb as _rb
from .registry import layer_plan, load
from . import ROUTE_CHECK
from .moe import _check as _check_moe
from .weights import cos_sin as _cos_sin

logger = logging.getLogger(__name__)

CHECK = os.environ.get('GLM53_NOIDX_LAYER_CHECK', '0') != '0'
CHECK_CALLS = int(os.environ.get('GLM53_NOIDX_LAYER_CHECK_CALLS', '2'))
SET = os.environ.get('GLM53_NOIDX_LAYER_SET', '')   # the operator's switches, as GLM53_IDX_LAYER_SET (ops/idx_layer.py)


def _target(attn, capacity, cos_sin, layers):
    cfg = SimpleNamespace(hidden=config.HIDDEN, q_lora=config.Q_LORA, kv_lora=config.KV_LORA, rope=config.ROPE,
                          nope=config.NOPE, v_dim=config.V_DIM, index_topk=config.INDEX_TOPK)
    return SimpleNamespace(cfg=cfg, local_heads=config.LOCAL_HEADS, softmax_scale=float(attn.scaling),
                           eps=config.EPS, capacity=capacity, page_size=config.PAGE_SIZE, cos_sin=cos_sin,
                           device=attn.o_proj.weight.device, layers=layers, length=0)


def _layer(layer, pool, capacity):
    attn, mlp = layer.self_attn, layer.mlp
    _check_moe(mlp)
    assert layer.input_layernorm.variance_epsilon == config.EPS == layer.post_attention_layernorm.variance_epsilon
    kv = pool.kv_buffer[layer.layer_id - pool.start_layer]
    assert kv.dtype == torch.uint8 and tuple(kv.shape[1:]) == (1, config.KV_ROW_BYTES), kv.shape
    assert kv.shape[0] >= layout.BASE + capacity
    assert tuple(attn.w_kc.shape) == (config.LOCAL_HEADS, config.NOPE, config.KV_LORA)
    assert tuple(attn.w_vc.shape) == (config.LOCAL_HEADS, config.KV_LORA, config.V_DIM)
    e, g, s = mlp.experts, mlp.gate, mlp.shared_experts
    return SimpleNamespace(
        qkv=SimpleNamespace(weight=attn.fused_qkv_a_proj_with_mqa.weight),
        q_b=SimpleNamespace(weight=attn.q_b_proj.weight), o_proj=SimpleNamespace(weight=attn.o_proj.weight),
        q_norm=attn.q_a_layernorm.weight, k_norm=attn.kv_a_layernorm.weight, w_kc=attn.w_kc, w_vc=attn.w_vc,
        norm_in=layer.input_layernorm.weight, norm_post=layer.post_attention_layernorm.weight,
        kv=kv[layout.BASE:layout.BASE + capacity], indexer=None,
        mlp=SimpleNamespace(
            router_w=g.weight, router_bias=g.e_score_correction_bias, act_scale_inv=e.w13_input_scale_quant,
            w13=e.w13_weight, w13_scale=e.w13_weight_scale, w2=e.w2_weight, w2_scale=e.w2_weight_scale,
            g1_scale_c=e.g1_scale_c, g1_alphas=e.g1_alphas, g2_alphas=e.g2_alphas,
            shared_gate_up=SimpleNamespace(weight=s.gate_up_proj.weight),
            shared_down=SimpleNamespace(weight=s.down_proj.weight)))


def _prepare_attn(self, hidden_states, residual, forward_batch, quant_format='', post_residual_addition=None):
    """(0.5.19) LayerCommunicator.prepare_attn of a layer that follows a fused one. Flagged by our loop: the input seam
    already ran inside the operator, so (hidden_states, residual) are (pre, residual) as they are."""
    if not self.aa_seamed:
        return self.aa_orig_prepare_attn(hidden_states, residual, forward_batch, quant_format=quant_format,
                                         post_residual_addition=post_residual_addition)
    self.aa_seamed = False
    assert residual is not None and post_residual_addition is None and not get_attn_tp_context().input_scattered
    # the tail of LayerCommunicator.prepare_attn (0.5.19), after its norm
    hidden_states = self._communicate_simple_fn(hidden_states=hidden_states, forward_batch=forward_batch,
                                                context=self._context)
    if self.qkv_latent_func is not None:
        get_attn_tp_context().set_attn_inputs(AttentionInputs(hidden_states, forward_batch, self.qkv_latent_func))
    return hidden_states, residual


def _boundary_prepare(self, hidden_states, forward_batch, **call):
    """(0.5.23) StageBoundary.prepare of the attention stage of a layer that follows a fused one. Flagged by our loop
    with the residual the operator wrote (``aa_seamed``): the input seam (the previous MLP's all-reduce, the residual
    add, input_layernorm) already ran inside the operator, so ``hidden_states`` is the attention input as it is. What
    StageBoundary._prepare does after its read still runs: the path's attention-input adapter (it hands the attention
    its qkv_latent_func inputs) and the stream write of the residual, which the layer's FFN prepare reads."""
    residual = self.aa_seamed
    if residual is None:
        return self.aa_orig_prepare(hidden_states, forward_batch, **call)
    self.aa_seamed = None
    assert not call.get('post_residual_addition') and call.get('capture') is None \
        and call.get('capture_gathered') is None, f'a seamed layer with {sorted(call)}'
    hidden_states, steps = self._select(hidden_states, forward_batch)
    entry = steps.entry
    assert entry.input_move is None and self.declaration.row_transport is None, 'seamed layer: rows move at entry'
    if entry.attn_input_adapter is not None:
        hidden_states = entry.attn_input_adapter(hidden_states, forward_batch, self.plan.qkv_latent_func)
    stream = _rb.stream_of(forward_batch)
    assert stream.pending is None and stream.transport is None, 'seamed layer: a contribution is still pending'
    stream.write(residual)
    return hidden_states


def install_handover(layers, j):
    """SGLang's layer j may take (pre, residual) from a fused layer j - 1 as its input seam (``aa_seamed``).
    Idempotent: noidx_layer and attn_full_1m's whole layer may both precede the same layer."""
    if RESIDUAL_STREAM:
        b = layers[j].attn_boundary
        if hasattr(b, 'aa_orig_prepare'):
            return
        assert all(layers[i].attn_boundary is not b for i in range(len(layers)) if i != j), \
            f'layer {j}: its attention boundary is shared with another layer'
        b.aa_orig_prepare, b.aa_seamed = b.prepare, None
        b.prepare = types.MethodType(_boundary_prepare, b)
        return
    comm = layers[j].layer_communicator
    if hasattr(comm, 'aa_orig_prepare_attn'):
        return
    assert comm._sp_variant is None, f'layer {j}: sequence-parallel communicator'
    comm.aa_orig_prepare_attn, comm.aa_seamed = comm.prepare_attn, False
    comm.prepare_attn = types.MethodType(_prepare_attn, comm)


class LayerOps:
    """noidx_layer bound over every shared target layer but the last. ``fused[i]``: iteration i is the operator."""

    def __init__(self, model, policy, pool, capacity, short=None):
        self.name, self.fused, self.calls, self.missed, self.checked = None, [False] * config.LAYERS, 0, 0, {}
        self.short = short
        idx = [i for i in range(config.LAYERS) if layer_plan(config.indexed(i), i == config.LAYERS - 1, policy)]
        if not idx:
            return
        assert policy.attn_full, 'noidx_layer takes the selection in the operators\' format: bind attn_full too'
        tp = get_tp_group()
        assert tp.world_size == config.TP and dist.get_world_size() == config.TP, \
            'noidx_layer rendezvous on WORLD: TP8 with no DP / PP is required'
        self.name = layer_plan(False, False, policy)[0]
        self.module, rows = load(self.name)
        self.rows = set(rows)
        self.layers = layers = model.layers
        if short is None:
            capacity = min(capacity, layout.SHORT_CAPACITY)            # the 128k plan only (target.length stays 0)
            route.set_limit(capacity)
        else:
            assert short == layout.SHORT_CAPACITY == self.module.ENGINE_CAPACITY < capacity, (capacity, short)
        attn0 = layers[idx[0]].self_attn
        self.ns = [_layer(layers[i], pool, capacity) for i in idx]
        for ns, i in zip(self.ns, idx):
            ns.next_norm_in = layers[i + 1].input_layernorm.weight
        self.target = _target(attn0, capacity, _cos_sin(attn0.rotary_emb, capacity, attn0.o_proj.weight.device),
                              self.ns)
        self.index = {i: j for j, i in enumerate(idx)}                  # engine layer id -> the operator's layer index
        self._run = self.module.run.__wrapped__                         # without @torch.inference_mode()
        from .idx_layer import apply_switches
        apply_switches(self.module, SET, self.name)
        self.module.prepare(self.target)                                # collective: every rank, same order
        for i in idx:
            self.fused[i] = True
        for i in idx:                      # SGLang's layers after a fused one take its pair as their input seam
            if not self.fused[i + 1] or CHECK:
                install_handover(layers, i + 1)
            if CHECK:                      # the check's reference runs layer i itself from the pair
                install_handover(layers, i)
        logger.info('nv_glm53_tp8 %s prepared for %d layers, M in %s: capacity %d, %s', self.name, len(idx),
                    sorted(self.rows), capacity, '128k plan only' if short is None else f'128k plan to {short}, then whole')

    @property
    def bound(self):
        return {self.name: [i for i, f in enumerate(self.fused) if f]} if self.name else {}

    def seam_input(self, i, hidden, residual, forward_batch):
        """Layer i's own input seam, as SGLang's decoder runs it -> (pre, residual). The decoder clears the
        AttentionInputs the seam leaves after its attention; the operator does not read them, so clear here.
        0.5.23: layer i's attn_boundary.prepare (it completes the previous layer's pending output into the residual
        stream and norms it), and the residual it wrote -- borrowed from the stream, which our loop rewrites before
        SGLang's next layer reads it (hand_over)."""
        layer = self.layers[i]
        if RESIDUAL_STREAM:
            pre = layer.attn_boundary.prepare(hidden, forward_batch, quant_format=layer._resolve_gfx95_quant_format())
            residual = _rb.written_residual(forward_batch)
        else:
            pre, residual = layer.layer_communicator.prepare_attn(hidden, residual, forward_batch)
        get_attn_tp_context().clear_attn_inputs()
        return pre, residual

    def run(self, i, pre, residual, positions, selection, forward_batch, check=None):
        """(pre_next, residual_next) of layer i. ``check``: the path without the operator as a callable of (pre,
        residual) -> (pre_next, residual_next, selection), for GLM53_NOIDX_LAYER_CHECK."""
        self.calls += 1
        M = pre.shape[0]
        if self.calls == 1 and ROUTE_CHECK:
            logger.info('nv_glm53_tp8 %s fired: layer %d M=%d mode=%s', self.name, i, M, forward_batch.forward_mode.name)
        long = self.short is not None and route.long_prefix(forward_batch)
        want, key = None, (i, M, long)
        if (check is not None and CHECK and self.checked.get(key, 0) < CHECK_CALLS and not get_is_capture_mode()
                and not torch.cuda.is_current_stream_capturing()):
            self.checked[key] = self.checked.get(key, 0) + 1
            want = check(pre.clone(), residual.clone())
        if self.short is not None:                                      # kernel.run: the 128k plan while length + M <= 128K
            self.target.length = self.short if long else 0
        j, k = self.index[i], self.module
        if k.ROOT_PF and torch.cuda.is_current_stream_capturing():
            cap = k.ENGINE_CAPACITY if self.target.length + M <= k.ENGINE_CAPACITY else self.target.capacity
            if (j, M, cap, k.ROOT_PF_MASK, k.ROOT_PF_CHUNK) not in k._STATE.get('pfr', {}):
                self.missed += 1
                if self.missed == 1:
                    logger.warning('nv_glm53_tp8 %s: graph captured before an eager call of layer %d M=%d (plan %d): '
                                   'no root prefetch in it', self.name, i, M, cap)
        # [layer, fused] attention over the selection, both seams, the MoE, ending with layer i + 1's input seam
        out = self._run(self.target, j, pre, residual, positions.to(torch.int64), selection)
        if want is not None:
            _report(i, M, out, want, long)
        return out

    def hand_over(self, j, residual=None):
        """SGLang's layer j takes (pre, residual) from the operator as its input seam on its next call (0.5.23: the
        residual goes into the stream there; 0.5.19: our loop passes it to the layer)."""
        if RESIDUAL_STREAM:
            assert residual is not None
            self.layers[j].attn_boundary.aa_seamed = residual
        else:
            self.layers[j].layer_communicator.aa_seamed = True


def _report(i, M, got, want, long=False):
    """idx_layer's check line (ops/idx_layer.py) for a shared layer: no selection of its own, so overlap 1."""
    def cmp(a, b):
        a, b = a.float().reshape(M, -1), b.float().reshape(M, -1)
        cos = torch.nn.functional.cosine_similarity(a, b, dim=-1).min().item()
        rel = ((a - b).norm(dim=-1) / b.norm(dim=-1).clamp_min(1e-12)).max().item()
        return cos, rel
    (c0, r0), (c1, r1) = cmp(got[0], want[0]), cmp(got[1], want[1])
    logger.info('nv_glm53_tp8 noidx_layer check: layer %d M=%d pre_next cos %.6f rel %.4f, residual_next cos %.6f rel '
                '%.4f, selection overlap min %.4f, plan %s', i, M, c0, r0, c1, r1, 1.0, 'long' if long else 'short')


def bind(model, policy, pool, capacity, short=None):
    """Returns ({operator name: layer ids}, LayerOps or None). ``capacity`` / ``short``: layout.op_capacity's."""
    ops = LayerOps(model, policy, pool, capacity, short)
    return ops.bound, (ops if ops.name else None)
