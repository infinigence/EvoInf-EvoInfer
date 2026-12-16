"""nvfp4/ffn_fp8 in place of the dense layers' DeepseekV2MLP (layers 0..2, ModelOpt per-tensor FP8).

The operator (nv_glm53_tp8/ops/fused/nvfp4/ffn_fp8.py): static FP8 quant -> gate|up GEMM -> SwiGLU -> static FP8 requant ->
down GEMM in one clustered CuTe-DSL launch, M <= 16, TP8 shapes (6144 x 2*1536 / 1536 x 6144), returning this
rank's BF16 partial. Its weights are exactly what SGLang's ModelOptFp8LinearMethod.process_weights_after_loading
leaves on the two linears (modelopt_quant.py:593): ``weight`` is the [K, N] transposed view of the requantized
[N, K]-contiguous e4m3 buffer (so ``.t()`` is the row-major [N, K] the operator streams), ``weight_scale`` the
one max scale (a scalar on sm100, where flashinfer bmm applies), ``input_scale`` the static activation scale.

Contract with the decoder layer: DeepseekV2MLP returns the TP-reduced output unless the decoder published
``fuse_mlp_allreduce`` / ``mlp_reduce_scatter`` (then RowParallelLinear skips the allreduce and the next layer's
seam reduces, linear.py:1671). This module keeps that contract around the operator's partial: it allreduces
exactly when SGLang's RowParallelLinear would have.

CUDA graphs: the operator flips a host-side parity per call, so a replay with 3 dense calls would read a stale
activation buffer -- ``rearm(device)`` once per forward, before layer 0, is the model loop's job (prologue).
"""
from __future__ import annotations

import logging

import torch
from torch import nn

from sglang.srt.distributed import tensor_model_parallel_all_reduce
from sglang.srt.layers.moe.utils import should_skip_mlp_all_reduce

from .. import config
from .registry import load
from . import ROUTE_CHECK

logger = logging.getLogger(__name__)


class FusedFfn(nn.Module):
    """Stands in for ``layer.mlp`` of a dense layer. ``active`` is set by the model loop around a routed forward;
    off it, every call is the original MLP's."""

    def __init__(self, mlp, module, rows):
        super().__init__()
        self.mlp, self.module, self.rows = mlp, module, set(rows)
        self.active, self.calls = False, 0
        gu, dn = mlp.gate_up_proj, mlp.down_proj
        assert gu.weight.dtype == torch.float8_e4m3fn and dn.weight.dtype == torch.float8_e4m3fn, 'not per-tensor FP8'
        assert gu.input_scale.numel() == 1 and dn.input_scale.numel() == 1

        def one_scale(scale, what):
            """The requantized max scale. On the flashinfer-bmm path it is the scalar; on the cutlass path SGLang
            broadcasts that same scalar to a channelwise [N, 1] (convert_to_channelwise), so every channel is equal."""
            flat = scale.detach().float().flatten()
            assert torch.all(flat == flat[0]), f'{what}: channelwise FP8 scales differ, not one max scale'
            return flat[:1].clone()
        # the [N, K] row-major views the operator streams; they alias SGLang's parameters, nothing is copied
        self.gate_up_w, self.down_w = gu.weight.t(), dn.weight.t()
        assert self.gate_up_w.is_contiguous() and self.down_w.is_contiguous()
        assert self.gate_up_w.shape == (2 * config.DENSE_INTER // config.TP, config.HIDDEN), self.gate_up_w.shape
        assert self.down_w.shape == (config.HIDDEN, config.DENSE_INTER // config.TP), self.down_w.shape
        self.gate_up_s, self.gate_up_a = one_scale(gu.weight_scale, 'gate_up'), gu.input_scale.reshape(1).float()
        self.down_s, self.down_a = one_scale(dn.weight_scale, 'down'), dn.input_scale.reshape(1).float()
        self.reduce = mlp.down_proj.reduce_results and mlp.down_proj.tp_size > 1

    def forward(self, x, forward_batch=None, gemm_output_zero_allocator=None, **kwargs):
        if not self.active or x.shape[0] not in self.rows or kwargs:
            return self.mlp(x, forward_batch, gemm_output_zero_allocator, **kwargs)
        # [dense MLP, fused] static FP8 quant, gate|up GEMM, SwiGLU, static FP8 requant, down GEMM: one launch
        self.calls += 1
        if self.calls == 1 and ROUTE_CHECK:
            logger.info('nv_glm53_tp8 ffn_fp8 fired: M=%d mode=%s', x.shape[0], forward_batch.forward_mode.name)
        out = self.module.run(x, self.gate_up_w, self.gate_up_s, self.gate_up_a, self.down_w, self.down_s, self.down_a)
        if self.reduce and not should_skip_mlp_all_reduce():
            out = tensor_model_parallel_all_reduce(out)
        return out

    def rearm(self, device):
        self.module.rearm(device)


def bind(model, policy, name=None):
    """Wrap every dense layer's MLP. Returns {operator name: layer ids} and the per-forward prologues. ``name``:
    another operator of ffn_fp8's interface in its place (the paged route's nvfp4/bs_ffn)."""
    from sglang.srt.models.deepseek_v2 import DeepseekV2MLP
    names = [n for n in ('nvfp4/ffn_fp8',) if n in __import__('nv_glm53_tp8.ops.registry', fromlist=['ffn_plan']).ffn_plan(policy)]
    if names and name is not None:
        names = [name]
    if not names:
        return {}, []
    module, rows = load(names[0])
    wrapped = []
    for i in range(config.DENSE_LAYERS):
        layer = model.layers[i]
        assert isinstance(layer.mlp, DeepseekV2MLP), f'layer {i} is not dense'
        layer.mlp = FusedFfn(layer.mlp, module, rows)
        wrapped.append(i)
    return {names[0]: wrapped}, [lambda device, m=module: m.rearm(device)]
