#!/usr/bin/env python3
"""One-GPU check of nvfp4/ffn_fp8 against SGLang's own dense MLP on the real loaded weights.

Loads layer 0..2's gate_up_proj / down_proj the way SGLang does (ModelOptFp8LinearMethod create_weights + weight
loading + process_weights_after_loading) for a TP8 shard -- rank r's column / row slices, read straight from the
safetensors -- then for M in 1..9 runs the operator and SGLang's apply (static_quant_fp8 + bmm_fp8 + SiluAndMul +
static_quant_fp8 + bmm_fp8) on the same input and reports cosine / max |diff| / rel L2, plus a torch fp32 reference
from the dequantized weights. Also runs the operator twice on the same input to check the parity / rearm logic.

    scripts/lazy_lock_run.sh out/ffn.log scripts/exec.sh env CUDA_VISIBLE_DEVICES=0 \\
        python3 -m nv_glm53_tp8.ops.debug.check.ffn --rank 0 --layer 0

The TP shard is emulated: rank r of 8 takes gate rows [r*1536, (r+1)*1536) and up rows likewise of the [12288, 6144]
checkpoint tensors (MergedColumnParallelLinear), and down columns [r*1536, (r+1)*1536) (RowParallelLinear). No
torch.distributed is initialized; the operator's result is the partial of that rank, as is the reference.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import torch
import torch.nn.functional as F
from safetensors import safe_open

from .... import config

MODEL = os.environ.get('MODEL_PATH', '')


def tensor(name):
    if not MODEL:
        raise RuntimeError('set MODEL_PATH to the GLM-5.3-NVFP4 checkpoint directory')
    idx = json.load(open(f'{MODEL}/model.safetensors.index.json'))['weight_map']
    with safe_open(f'{MODEL}/{idx[name]}', 'pt', device='cpu') as f:
        return f.get_tensor(name)


def report(tag, got, ref):
    got, ref = got.float().flatten(), ref.float().flatten()
    cos = F.cosine_similarity(got, ref, dim=0).item()
    rel = ((got - ref).norm() / ref.norm().clamp_min(1e-12)).item()
    print(f'{tag:34s} cos {cos:.6f}  rel-L2 {rel:.3e}  max|d| {(got - ref).abs().max().item():.3e}')
    return cos


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument('--rank', type=int, default=0)
    p.add_argument('--layer', type=int, default=0)
    p.add_argument('--seed', type=int, default=0)
    args = p.parse_args(argv)
    dev = torch.device('cuda')
    torch.manual_seed(args.seed)
    r, I = args.rank, config.DENSE_INTER // config.TP
    pre = f'model.layers.{args.layer}.mlp.'

    # ----------------------------------------------------------------- the shard's checkpoint bytes
    gate = tensor(pre + 'gate_proj.weight')[r * I:(r + 1) * I].to(dev)       # e4m3 [1536, 6144]
    up = tensor(pre + 'up_proj.weight')[r * I:(r + 1) * I].to(dev)
    down = tensor(pre + 'down_proj.weight')[:, r * I:(r + 1) * I].to(dev)     # e4m3 [6144, 1536]
    sg, su, sd = (tensor(pre + f'{n}.weight_scale').float().to(dev) for n in ('gate_proj', 'up_proj', 'down_proj'))
    ag, au, ad = (tensor(pre + f'{n}.input_scale').float().to(dev) for n in ('gate_proj', 'up_proj', 'down_proj'))
    print(f'layer {args.layer} rank {r}: weight scales gate {sg.item():.5f} up {su.item():.5f} down {sd.item():.5f}; '
          f'input scales gate {ag.item():.5f} up {au.item():.5f} down {ad.item():.5f}')

    # ----------------------------------------------------------------- SGLang's post-load layout
    from sglang.srt.layers.quantization.utils import requantize_with_max_scale
    from sglang.kernels.ops.quantization.fp8_kernel import static_quant_fp8
    from flashinfer import bmm_fp8
    w_gu = torch.cat((gate, up), 0)
    s_gu, w_gu = requantize_with_max_scale(w_gu, torch.stack((sg, su)).reshape(2), [I, I])
    a_gu = torch.maximum(ag, au).reshape(1)
    gate_up_w, gate_up_s = w_gu.contiguous(), s_gu.reshape(1).float()          # [N, K] row-major, one scale
    down_w, down_s, a_dn = down.contiguous(), sd.reshape(1), ad.reshape(1)

    def sglang_mlp(x):
        q, s = static_quant_fp8(x.contiguous(), a_gu, repeat_scale=False)
        gu = bmm_fp8(q.unsqueeze(0), gate_up_w.t().unsqueeze(0), s.reshape(1), gate_up_s, torch.bfloat16,
                     backend='cublas').view(x.shape[0], 2 * I)
        act = F.silu(gu[:, :I]) * gu[:, I:]
        q, s = static_quant_fp8(act.contiguous(), a_dn, repeat_scale=False)
        return bmm_fp8(q.unsqueeze(0), down_w.t().unsqueeze(0), s.reshape(1), down_s, torch.bfloat16,
                       backend='cublas').view(x.shape[0], config.HIDDEN)

    def torch_ref(x):
        """fp32 math on the dequantized weights with the two STATIC activation quantizations the kernels do
        (clip to +-448 * scale, round to e4m3): without them the reference differs from every FP8 path alike."""
        def quant(t, scale):
            return (t / scale).clamp(-448, 448).to(torch.float8_e4m3fn).float() * scale
        gu = quant(x.float(), a_gu) @ (w_gu.float() * s_gu).t()
        act = F.silu(gu[:, :I]) * gu[:, I:]
        return quant(act, a_dn) @ (down.float() * sd).t()

    # ----------------------------------------------------------------- the operator
    from ...registry import load
    module, rows = load('nvfp4/ffn_fp8')
    worst = 1.0
    for M in rows:
        # inputs at the scale the static quantization expects (OMOE's nvfp4_check: ~a quarter of the FP8 range)
        x = (torch.randn(M, config.HIDDEN, device=dev) * a_gu.item() * 448 * 0.25).to(torch.bfloat16)
        module.rearm(dev)
        got = module.run(x, gate_up_w, gate_up_s, a_gu, down_w, down_s, a_dn)
        torch.cuda.synchronize()
        ref_sgl, ref_t = sglang_mlp(x), torch_ref(x)
        worst = min(worst, report(f'M={M} op vs sglang MLP', got, ref_sgl))
        report(f'M={M} op vs torch fp32', got, ref_t)
        report(f'M={M} sglang MLP vs torch fp32', ref_sgl, ref_t)
        # the parity logic: calls 2 and 3 (odd / even parity, no rearm), then a call after a rearm, all on the same x
        again = [module.run(x, gate_up_w, gate_up_s, a_gu, down_w, down_s, a_dn) for _ in range(2)]
        module.rearm(dev)
        again.append(module.run(x, gate_up_w, gate_up_s, a_gu, down_w, down_s, a_dn))
        torch.cuda.synchronize()
        for k, a in enumerate(again, 2):
            if not torch.equal(got, a):
                report(f'M={M} call {k}{" (after rearm)" if k == 4 else ""} vs call 1', a, got)
    print(f'worst cos op vs sglang: {worst:.6f}  ->', 'PASS' if worst > 0.999 else 'FAIL')
    return 0 if worst > 0.999 else 1


if __name__ == '__main__':
    sys.exit(main())
