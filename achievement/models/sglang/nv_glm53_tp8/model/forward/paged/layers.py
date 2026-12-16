"""  nvfp4/paged_idx_layer    the full-indexer MoE layers 6, 10, ..., 74 -> (pre_next, residual_next, selection)
  nvfp4/paged_noidx_layer  the shared MoE layers 3..77 but those, over the handed selection -> (pre_next, residual_next)

    pre, residual  (layer i's input seam)
      -> attention -> allreduce + residual + RMSNorm(post_attention_layernorm)
      -> the NVFP4 MoE + BF16 shared expert -> allreduce + residual + RMSNorm(layer i + 1's input_layernorm)
      -> pre_next, residual_next  (layer i + 1's input seam, done)

Layer 77 is the last: its "next input seam" is the model's final norm (DeepseekV2Model.norm, the same fused residual
add + RMSNorm), so its pre_next is the final hidden state and the loop skips ``model.norm``. As on the batch-1 route
(ops/layer.py), the first fused layer takes its pair from its own input seam (SGLang's LayerCommunicator
.prepare_attn: the previous layer's MLP all-reduce fused with the residual add and the norm), and an SGLang layer after
a fused one gets the flagged passthrough (``install_handover``).

What the operators read are glm52's TargetModel / layer namespaces (what the task benchmark hands them,
glm_paged_common.build), built here from SGLang's modules by reference: model/forward/paged/route._layer's attention and indexer
over the whole KV / index pools, both norms, ``next_norm_in``, and the MoE tensors as ops/moe.py checks them. Each
operator keeps its own copies on top (packed attention weights, ~2 GB per rank each) and its own seams over symmetric
memory on WORLD: ``prepare`` is collective, every rank in the same order, before any forward.

Shapes: B <= config.PAGED_MAX_REQUESTS requests of n in config.PAGED_VERIFY_N rows. Both operators build a plan per
(B, n) -- paged_idx_layer per block-table width W too -- and compile it on first use; a compile inside SGLang's CUDA-graph
warm-up or capture never returns (bs_attn_noidx). So ``warm`` runs every (B, n) the graphs will
ask for once at bind, eagerly, in SGLang's padding form (positions 0, slot 0, seq_lens 1, page table zeros: page 0 is
reserved, its rows the only ones written), with the fixed width W the route always hands them (route.PagedRoute.width).

``run`` is the operators' ``kernel.run`` without its ``@torch.inference_mode()`` (``__wrapped__``, under the loop's
no_grad), so their outputs stay ordinary tensors for what follows.
"""
from __future__ import annotations

import logging
from types import SimpleNamespace

import torch
import torch.distributed as dist

from .... import config
from ....compat import get_attn_tp_context
from ....ops import ROUTE_CHECK, traced
from ....ops.moe import _check as _check_moe
from ....ops.registry import load, paged_layer_plan

logger = logging.getLogger(__name__)


def _mlp(mlp):
    """The MoE tensors as the operators take them (ops/moe.py's moe_nvfp4 interface)."""
    _check_moe(mlp)
    e, g, s = mlp.experts, mlp.gate, mlp.shared_experts
    return SimpleNamespace(
        router_w=g.weight, router_bias=g.e_score_correction_bias, act_scale_inv=e.w13_input_scale_quant,
        w13=e.w13_weight, w13_scale=e.w13_weight_scale, w2=e.w2_weight, w2_scale=e.w2_weight_scale,
        g1_scale_c=e.g1_scale_c, g1_alphas=e.g1_alphas, g2_alphas=e.g2_alphas,
        shared_gate_up=SimpleNamespace(weight=s.gate_up_proj.weight),
        shared_down=SimpleNamespace(weight=s.down_proj.weight))


def _namespace(model, i, pool, indexed):
    """glm52's layer namespace of target layer i: attention (+ indexer), both norms, the next seam's norm, the MoE."""
    from .route import _layer as _attention
    layer = model.layers[i]
    ns = _attention(layer.self_attn, pool, i, indexed)
    assert layer.input_layernorm.variance_epsilon == config.EPS == layer.post_attention_layernorm.variance_epsilon
    ns.norm_in, ns.norm_post = layer.input_layernorm.weight, layer.post_attention_layernorm.weight
    nxt = model.layers[i + 1].input_layernorm if i + 1 < config.LAYERS else model.norm
    assert nxt.variance_epsilon == config.EPS
    ns.next_norm_in = nxt.weight
    ns.mlp = _mlp(layer.mlp)
    return ns


class PagedLayers:
    """paged_idx_layer / paged_noidx_layer bound over the target's MoE layers. ``fused[i]``: the role ('idx' /
    'noidx') of iteration i, or None (SGLang's layer)."""

    def __init__(self, model, policy, pool, cos_sin):
        self.layers, self.fused, self.ops, self.calls = model.layers, [None] * config.LAYERS, {}, {}
        roles = {}
        for i in range(config.LAYERS):
            plan = paged_layer_plan(config.indexed(i), i < config.DENSE_LAYERS, policy)
            if plan:
                roles.setdefault(plan[0], []).append(i)
        if not roles:
            return
        assert dist.get_world_size() == config.TP, 'the paged layer operators rendezvous on WORLD: TP8, no DP / PP'
        attn0 = model.layers[0].self_attn
        dev = attn0.o_proj.weight.device
        for name in ('nvfp4/paged_idx_layer', 'nvfp4/paged_noidx_layer'):
            ids = roles.get(name)
            if not ids:
                continue
            role = 'noidx' if 'noidx' in name else 'idx'
            module, _ = load(name)
            target = SimpleNamespace(layers=[_namespace(model, i, pool, role == 'idx') for i in ids], eps=config.EPS,
                                     softmax_scale=float(attn0.scaling), cos_sin=cos_sin, device=dev)
            module.prepare(target)                                       # collective: every rank, same order
            self.ops[role] = SimpleNamespace(name=name, module=module, target=target, run=module.run.__wrapped__,
                                             index={i: j for j, i in enumerate(ids)})
            for i in ids:
                self.fused[i] = role
            logger.info('nv_glm53_tp8 %s prepared for %d layers (%d..%d)', name, len(ids), ids[0], ids[-1])
        from ....ops.layer import install_handover
        for i, role in enumerate(self.fused):              # SGLang's layer after a fused one takes its pair as its seam
            if role and i + 1 < config.LAYERS and not self.fused[i + 1]:
                install_handover(self.layers, i + 1)

    @property
    def bound(self):
        return {op.name: [i for i, r in enumerate(self.fused) if r == role] for role, op in self.ops.items()}

    @property
    def ids(self):
        return [i for i, r in enumerate(self.fused) if r]

    @staticmethod
    def serves(B, n):
        return 1 <= B <= config.PAGED_MAX_REQUESTS and n in config.PAGED_VERIFY_N

    def prologue(self, M):
        """Once per (captured) forward, before the first layer: the operators' MoE scratch re-arms."""
        for op in self.ops.values():
            op.module.prologue(op.target, M)

    def seam_input(self, i, hidden, residual, forward_batch):
        """Layer i's own input seam, as SGLang's decoder runs it -> (pre, residual) (ops/layer.py)."""
        pre, residual = self.layers[i].layer_communicator.prepare_attn(hidden, residual, forward_batch)
        get_attn_tp_context().clear_attn_inputs()
        return pre, residual

    def run(self, i, pre, residual, batch, selection, mode=None):
        """(pre_next, residual_next, selection or None) of layer i. ``batch``: (positions, out_cache_loc, seq_lens,
        block_table) as the route hands every paged operator; ``selection``: the one handed down (shared layers)."""
        role = self.fused[i]
        op = self.ops[role]
        n = self.calls[role] = self.calls.get(role, 0) + 1
        if n == 1 and ROUTE_CHECK:
            logger.info('nv_glm53_tp8 %s fired: layer %d M=%d B=%d mode=%s', op.name, i, pre.shape[0],
                        batch[2].shape[0], mode)
        j = op.index[i]
        if role == 'idx':
            # [layer, fused, paged] indexer attention, both seams, the MoE, ending with layer i + 1's input seam
            return traced(f'{op.name} layer {i}', lambda: op.run(op.target, j, pre, residual, *batch),
                          pre=pre, residual=residual, positions=batch[0], out_cache_loc=batch[1], seq_lens=batch[2],
                          block_table=batch[3])
        # [layer, fused, paged, shared layer] the same over the handed physical selection
        out = traced(f'{op.name} layer {i}', lambda: op.run(op.target, j, pre, residual, *batch, selection),
                     pre=pre, residual=residual, positions=batch[0], out_cache_loc=batch[1], seq_lens=batch[2],
                     block_table=batch[3], selection=selection)
        return out[0], out[1], None

    def warm(self, shapes, width):
        """Every (B, n) plan built and compiled now, eagerly (collective: every rank, the same shapes in the same
        order), in SGLang's padding form; ``width``: the block-table width every routed forward hands them."""
        if not self.ops:
            return
        dev = self.layers[0].self_attn.o_proj.weight.device
        g = torch.Generator(device=dev).manual_seed(0)       # the same values on every rank (replicated inputs)
        for B, n in shapes:
            M = B * n
            # real-looking activations (SGLang's dummy batches carry token 0's embedding, the tasks' padding rows
            # stale real hidden), the batch in SGLang's padding form
            pre = torch.randn(M, config.HIDDEN, generator=g, device=dev).to(torch.bfloat16)
            residual = torch.randn(M, config.HIDDEN, generator=g, device=dev).to(torch.bfloat16)
            batch = (torch.zeros(M, dtype=torch.int64, device=dev), torch.zeros(M, dtype=torch.int64, device=dev),
                     torch.ones(B, dtype=torch.int32, device=dev),
                     torch.zeros(B, width, dtype=torch.int32, device=dev))
            selection = torch.full((M, config.INDEX_TOPK), -1, dtype=torch.int32, device=dev)
            self.prologue(M)
            for role in ('idx', 'noidx'):
                op = self.ops.get(role)
                if op is None:
                    continue
                logger.info('nv_glm53_tp8 paged layers warm: %s B=%d n=%d', op.name, B, n)
                if role == 'idx':
                    selection = op.run(op.target, 0, pre, residual, *batch)[2].clone()
                    logger.info('nv_glm53_tp8 paged layers warm: selection valid entries per row %s',
                                (selection >= 0).sum(1)[:n].tolist())
                else:
                    op.run(op.target, 0, pre, residual, *batch, selection)
                torch.cuda.synchronize(dev)
        dist.barrier()
        logger.info('nv_glm53_tp8 paged layers warmed: %s at block-table width %d', sorted(shapes), width)
