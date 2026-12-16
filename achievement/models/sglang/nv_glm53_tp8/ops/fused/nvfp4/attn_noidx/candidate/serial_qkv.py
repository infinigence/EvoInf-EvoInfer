"""Diagnostic entry: serialize rmsinv -> gemm_qkv, retaining all other PDL launches."""
from __future__ import annotations

import torch
import cutlass.cute as cute
from cutlass import BFloat16, Float32, Int32

from . import _Plan, _plan_key, _run_attention, build, kernels

_PLANS = {}
_KERNELS = {}


class SerialQkv(kernels.Bf16GemmUNKS):

    @cute.experimental.jit
    def __call__(self, weight: cute.Tensor, activation: cute.Tensor, scale: cute.Tensor,
                 output: cute.Tensor, partials: cute.Tensor, semaphore: cute.Tensor, stream):
        assert self.ksplit > 1
        weight_view = cute.make_tensor(weight.iterator, cute.make_layout(
            (self.n_out, self.K, 1), stride=(self.K, 1, 0)))
        activation_view = cute.make_tensor(activation.iterator, cute.make_layout(
            (self.rows, self.K, 1), stride=(self.b_stride, 1, 0)))
        output_view = cute.make_tensor(output.iterator, cute.make_layout(
            (self.n_out, self.rows, 1), stride=(1, self.n_out, 0)))
        scale_view = cute.make_tensor(scale.iterator, cute.make_layout(
            (self.n_out, self.rows, 1), stride=(0, 1, 0)))
        partial_view = cute.make_tensor(partials.iterator, cute.make_layout(
            (self.cta_m, self.cta_n, self.ksplit, self.blocks),
            stride=(1, self.cta_m, self.cta_m * self.cta_n,
                    self.ksplit * self.cta_m * self.cta_n)))
        self.kernel(weight_view, activation_view, output_view, scale_view, scale,
                    activation, partial_view, semaphore).launch(
            grid=(self.blocks, self.ksplit, 1), block=(256, 1, 1),
            smem=cute.Int64(kernels._utils.get_smem_capacity_in_bytes('sm_100')),
            stream=stream, use_pdl=False)


def kernels_for(metadata):
    shipped = build.kernels_for(metadata)
    key = tuple(sorted(metadata.items())) + tuple(sorted(build.TUNE.items()))
    if key in _KERNELS:
        return _KERNELS[key]
    assert build.TUNE['pdl'] == 4, 'serial-qkv diagnostic requires the shipped PDL=4 regime'
    assert 'rmsinv' in shipped and not shipped.get('_rfold'), 'serial-qkv diagnostic requires RmsInv'
    rows, hidden = metadata['M'], metadata['hidden']
    width = metadata['q_lora'] + metadata['kv_lora'] + metadata['rope']
    gemm = SerialQkv(rows, width, hidden, stages=build.TUNE['umma_stages'],
                     cta_k=build.TUNE['qkv_ck'], pc=build.TUNE['umma_pc'],
                     ksplit=build.TUNE['qkv_ksplit'], eps=metadata['eps'])
    partial_count, semaphore_count = shipped['_uks']['qkv']
    assert partial_count == gemm.blocks * gemm.ksplit * gemm.cta_m * gemm.cta_n
    assert semaphore_count == gemm.blocks * 128
    compiled = build._compile(
        gemm, build._flat(BFloat16, width * hidden), build._flat(BFloat16, rows * hidden),
        build._flat(Float32, rows), build._flat(BFloat16, rows * width),
        build._flat(Float32, partial_count), build._flat(Int32, semaphore_count))
    result = dict(shipped, gemm_qkv=compiled)
    _KERNELS[key] = result
    return result


@torch.inference_mode()
def run_attention(inputs, weights, caches, metadata):
    key = _plan_key(weights, metadata)
    plan = _PLANS.get(key)
    if plan is None or plan.owner is not weights:
        plan = _Plan(weights, metadata)
        plan.k = kernels_for(metadata)
        _PLANS[key] = plan
    return _run_attention(inputs, caches, metadata, plan)
