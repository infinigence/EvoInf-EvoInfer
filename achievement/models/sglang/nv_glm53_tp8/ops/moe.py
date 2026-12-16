"""nvfp4/moe_nvfp4 in place of DeepseekV2MoE.forward on layers 3..77 (ModelOpt NVFP4 routed experts, BF16 shared expert).

The operator (nv_glm53_tp8/ops/fused/nvfp4/moe_nvfp4.py): one persistent CuTe-DSL launch, one CTA per SM -- router GEMM,
sigmoid + bias top-8 (DeepSeekV3 noaux_tc, weights renormalized, routed scale 2.5), static NVFP4 activation quant,
routed GEMM1 -> SwiGLU -> requant -> GEMM2, the BF16 shared expert, the weighted combine and the shared add. It
takes the experts exactly as SGLang's ModelOptNvFp4FusedMoEMethod leaves them for the flashinfer_trtllm runner
(modelopt_quant.py process_weights_after_loading + align_fp4_moe_weights_for_flashinfer_trtllm): w13 in the w31
(up | gate) order the loader stores for TRT-LLM, row-shuffled and scale-interleaved, and the per-expert scalars
g1_scale_c / g1_alphas / g2_alphas with w13_input_scale_quant = 1 / a1 -- the same tensors SGLang hands
trtllm_fp4_block_scale_moe (FlashInferTrtllmFp4MoeQuantInfo). The shared expert must be SGLang's separate BF16
DeepseekV2MLP (--disable-shared-experts-fusion): gate_up_proj.weight [512, 6144] gate | up, down_proj.weight
[6144, 256].

Contract with the decoder layer, as DeepseekV2MoE.forward_normal keeps it: the output is TP-reduced unless
``should_skip_post_experts_all_reduce(is_tp_path=True)`` (the next layer's fused seam reduces) or, on SGLang 0.5.23,
the block was built with ``reduce_results=False`` (the layer's FFN boundary owns the sum). The MoE instance
keeps its class (the decoder tests isinstance(self.mlp, DeepseekV2MoE) for its output-buffer context), so the
operator goes in as an instance-level ``forward`` that delegates to the class's for anything not routed here.

CUDA graphs: a host-side parity and an AQ epoch are kernel arguments, so ``rearm(device)`` once per forward
before layer 3 (the model loop's prologue).
"""
from __future__ import annotations

import logging
import types

import torch

from sglang.srt.distributed import tensor_model_parallel_all_reduce
from sglang.srt.layers.moe.utils import should_skip_post_experts_all_reduce

from .. import config
from .registry import load, moe_plan
from . import ROUTE_CHECK, traced

logger = logging.getLogger(__name__)


def _check(mlp):
    e, g = mlp.experts, mlp.gate
    E, I, H = config.EXPERTS, config.MOE_INTER // config.TP, config.HIDDEN
    assert mlp.num_fused_shared_experts == 0 and mlp.shared_experts is not None, \
        'shared expert fused into the routed experts: launch with --disable-shared-experts-fusion'
    assert hasattr(e, 'g1_scale_c'), 'experts not post-processed for flashinfer_trtllm (no g1_scale_c)'
    assert e.w13_weight.dtype == torch.uint8 and tuple(e.w13_weight.shape) == (E, 2 * I, H // 2), e.w13_weight.shape
    assert e.w2_weight.dtype == torch.uint8 and tuple(e.w2_weight.shape) == (E, H, I // 2), e.w2_weight.shape
    assert e.w13_weight_scale.dtype == torch.float8_e4m3fn and e.w13_weight_scale.numel() == E * 2 * I * H // 16
    assert e.w2_weight_scale.dtype == torch.float8_e4m3fn and e.w2_weight_scale.numel() == E * H * I // 16
    for name in ('g1_scale_c', 'g1_alphas', 'g2_alphas'):
        t = getattr(e, name)
        assert t.dtype == torch.float32 and t.numel() == E, (name, t.dtype, t.shape)
    assert e.w13_input_scale_quant.dtype == torch.float32 and e.w13_input_scale_quant.numel() == 1
    assert g.weight.dtype == torch.bfloat16 and tuple(g.weight.shape) == (E, H)
    assert g.e_score_correction_bias is not None and g.e_score_correction_bias.dtype == torch.float32
    su, sd = mlp.shared_experts.gate_up_proj.weight, mlp.shared_experts.down_proj.weight
    assert su.dtype == torch.bfloat16 and tuple(su.shape) == (2 * I, H), su.shape
    assert sd.dtype == torch.bfloat16 and tuple(sd.shape) == (H, I), sd.shape
    assert mlp.routed_scaling_factor == config.ROUTED_SCALE


def _fused_forward(self, hidden_states, forward_batch=None, gemm_output_zero_allocator=None, *args, **kwargs):
    M = hidden_states.shape[0]
    if not self.active or M not in self.rows or args or kwargs:
        return self.aa_orig_forward(hidden_states, forward_batch, gemm_output_zero_allocator, *args, **kwargs)
    # [MoE block, fused, nvfp4] router, routed NVFP4 experts, BF16 shared expert, combine and add: one launch
    self.calls += 1
    if self.calls == 1 and ROUTE_CHECK:
        logger.info('nv_glm53_tp8 moe_nvfp4 fired: M=%d mode=%s', M, forward_batch.forward_mode.name)
    e, g, s = self.experts, self.gate, self.shared_experts
    out = traced(f'moe layer {self.layer_id}', lambda: self.module.run(
        hidden_states, g.weight, g.e_score_correction_bias, e.w13_input_scale_quant,
        e.w13_weight, e.w13_weight_scale, e.w2_weight, e.w2_weight_scale,
        e.g1_scale_c, e.g1_alphas, e.g2_alphas,
        s.gate_up_proj.weight, s.down_proj.weight), pre=hidden_states, mode=forward_batch.forward_mode.name)
    # 0.5.19: the block reduces unless the next seam does; 0.5.23 builds the decoder's MoE with reduce_results=False
    # (the layer's FFN boundary owns the sum: deferred into the next prepare's fused all-reduce + add + norm, or
    # completed at its exit), so the partial goes out as SGLang's forward_normal returns it
    if (self.tp_size > 1 and getattr(self, 'reduce_results', True)
            and not should_skip_post_experts_all_reduce(is_tp_path=True)):
        out = tensor_model_parallel_all_reduce(out)
    return out


def bind(model, policy, name=None, skip=()):
    """Put the operator in front of every MoE layer's forward. Returns {operator name: layer ids} and the prologues.
    ``name``: another operator of moe_nvfp4's interface in its place (the paged route's nvfp4/bs_moe); ``skip``: layer
    ids left as SGLang's (a whole-iteration operator owns them)."""
    from sglang.srt.models.deepseek_v2 import DeepseekV2MoE
    names = moe_plan(policy)
    if names and name is not None:
        names = [name]
    ids = [i for i in range(config.DENSE_LAYERS, config.LAYERS) if i not in skip]
    if not names or not ids:
        return {}, []
    module, rows = load(names[0])
    bound = []
    for i in ids:
        mlp = model.layers[i].mlp
        assert isinstance(mlp, DeepseekV2MoE), f'layer {i} is not MoE'
        _check(mlp)
        mlp.aa_orig_forward = mlp.forward                    # the class's forward, bound to this instance
        mlp.module, mlp.rows, mlp.active, mlp.calls = module, set(rows), False, 0
        mlp.forward = types.MethodType(_fused_forward, mlp)
        bound.append(i)
    return {names[0]: bound}, [lambda device, m=module: m.rearm(device)]
