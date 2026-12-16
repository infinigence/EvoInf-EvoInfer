#!/usr/bin/env python3
"""One-GPU check of nvfp4/moe_nvfp4 against SGLang's own MoE path on the real loaded weights of one layer.

Builds rank r's TP8 shard of layer L's MoE the way SGLang does for the flashinfer_trtllm runner -- the loader's w31
(up | gate) storage, ``_compute_gemm1_alphas`` / ``_compute_g1_scale_c`` and
``prepare_static_weights_for_trtllm_fp4_moe`` called on the same inputs -- then for M in 1..9 compares the operator
with (a) SGLang's kernel path: fp4_quantize + trtllm_fp4_block_scale_moe (in-kernel finalize, DeepSeekV3 routing,
routed scale 2.5) plus the BF16 shared expert, and (b) an fp32 reference on the dequantized experts with
sigmoid + bias top-8 routing, renormalized, times 2.5, plus the shared expert. Repeated calls probe the parity /
epoch logic.

    scripts/lock1_run.sh 5 out/m3/lock.log scripts/exec.sh python3 -m nv_glm53_tp8.ops.debug.check.moe --rank 0 --layer 3

Shard: routed expert e's gate / up rows [r*256, (r+1)*256) and down columns likewise (packed FP4: half the bytes,
scale columns a sixteenth); the shared expert's gate / up rows and down columns [r*256, (r+1)*256) of its 2048.
No torch.distributed; the outputs compared are that rank's partial sums, as in the engine before the allreduce.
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
E2M1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
_INDEX = None


def tensor(name, device='cpu'):
    global _INDEX
    if not MODEL:
        raise RuntimeError('set MODEL_PATH to the GLM-5.3-NVFP4 checkpoint directory')
    if _INDEX is None:
        _INDEX = json.load(open(f'{MODEL}/model.safetensors.index.json'))['weight_map']
    with safe_open(f'{MODEL}/{_INDEX[name]}', 'pt', device=device) as f:
        return f.get_tensor(name)


def nvfp4_dequant(packed, scale, scale_2):
    """packed uint8 [.., K/2] (two e2m1 per byte, low nibble first), scale e4m3 [.., K/16], scale_2 fp32 -> fp32."""
    lo, hi = (packed & 0xF).long(), (packed >> 4).long()
    nibbles = torch.stack((lo, hi), dim=-1).reshape(*packed.shape[:-1], -1)
    values = E2M1.to(packed.device)[nibbles & 7] * torch.where(nibbles & 8 > 0, -1.0, 1.0)
    return values * scale.float().repeat_interleave(16, dim=-1) * scale_2.float()


def report(tag, got, ref):
    got, ref = got.float().flatten(), ref.float().flatten()
    cos = F.cosine_similarity(got, ref, dim=0).item()
    rel = ((got - ref).norm() / ref.norm().clamp_min(1e-12)).item()
    print(f'{tag:36s} cos {cos:.6f}  rel-L2 {rel:.3e}  max|d| {(got - ref).abs().max().item():.3e}')
    return cos


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument('--rank', type=int, default=0)
    p.add_argument('--layer', type=int, default=3)
    p.add_argument('--seed', type=int, default=0)
    args = p.parse_args(argv)
    dev = torch.device('cuda')
    torch.manual_seed(args.seed)
    r, E, I, H, K = args.rank, config.EXPERTS, config.MOE_INTER // config.TP, config.HIDDEN, config.TOP_K
    pre = f'model.layers.{args.layer}.mlp.'
    rows, cols = slice(r * I, (r + 1) * I), slice(r * I // 2, (r + 1) * I // 2)
    scols = slice(r * I // 16, (r + 1) * I // 16)

    # ----------------------------------------------------------------- this rank's checkpoint bytes, SGLang's w31 order
    gate = torch.stack([tensor(f'{pre}experts.{e}.gate_proj.weight')[rows] for e in range(E)]).to(dev)   # u8 [E, 256, 3072]
    up = torch.stack([tensor(f'{pre}experts.{e}.up_proj.weight')[rows] for e in range(E)]).to(dev)
    gate_s = torch.stack([tensor(f'{pre}experts.{e}.gate_proj.weight_scale')[rows] for e in range(E)]).to(dev)
    up_s = torch.stack([tensor(f'{pre}experts.{e}.up_proj.weight_scale')[rows] for e in range(E)]).to(dev)
    down = torch.stack([tensor(f'{pre}experts.{e}.down_proj.weight')[:, cols] for e in range(E)]).to(dev)     # u8 [E, 6144, 128]
    down_s = torch.stack([tensor(f'{pre}experts.{e}.down_proj.weight_scale')[:, scols] for e in range(E)]).to(dev)
    s2 = {n: torch.stack([tensor(f'{pre}experts.{e}.{n}.weight_scale_2') for e in range(E)]).float().to(dev)
          for n in ('gate_proj', 'up_proj', 'down_proj')}
    a = {n: torch.stack([tensor(f'{pre}experts.{e}.{n}.input_scale') for e in range(E)]).float().to(dev)
         for n in ('gate_proj', 'up_proj', 'down_proj')}
    w13 = torch.cat((up, gate), 1).contiguous()                       # the loader swaps w1 <-> w3 for trtllm: [up ; gate]
    w13_s = torch.cat((up_s, gate_s), 1).contiguous()
    w13_s2 = torch.stack((s2['up_proj'], s2['gate_proj']), 1)         # col 0 = the stored "gate" slot = up
    w2, w2_s, w2_s2 = down.contiguous(), down_s.contiguous(), s2['down_proj']
    a1 = torch.maximum(a['gate_proj'], a['up_proj']).max()           # SGLang: layer.w13_input_scale.max()
    a2 = a['down_proj'].max()
    router_w = tensor(pre + 'gate.weight').to(dev)                                            # bf16 [256, 6144]
    bias = tensor(pre + 'gate.e_score_correction_bias').float().to(dev)
    sh_gate = tensor(pre + 'shared_experts.gate_proj.weight')[rows].to(dev)
    sh_up = tensor(pre + 'shared_experts.up_proj.weight')[rows].to(dev)
    sh_down = tensor(pre + 'shared_experts.down_proj.weight')[:, rows].to(dev).contiguous()
    shared_gu = torch.cat((sh_gate, sh_up), 0).contiguous()           # [512, 6144] gate | up (MergedColumnParallelLinear)
    print(f'layer {args.layer} rank {r}: a1 {a1.item():.5f} a2 {a2.item():.5f}  w13_scale_2 mean {w13_s2.mean().item():.5f}  '
          f'w2_scale_2 mean {w2_s2.mean().item():.5f}')

    # ----------------------------------------------------------------- SGLang's post-load tensors, by SGLang's functions
    from sglang.srt.layers.quantization.modelopt_quant import _compute_gemm1_alphas
    from sglang.srt.layers.quantization.utils import prepare_static_weights_for_trtllm_fp4_moe
    from sglang.srt.layers.moe.moe_runner.flashinfer_trtllm import _compute_g1_scale_c
    g1_alphas, g1_alphas_up = _compute_gemm1_alphas(w13_s2, a1, True)
    g2_alphas = (a2 * w2_s2).float()
    act_scale_inv, w2_in_q = (1 / a1).float().reshape(1), (1 / a2).float()
    k13, k13s, k2, k2s = prepare_static_weights_for_trtllm_fp4_moe(w13, w2, w13_s, w2_s, H, I, E, is_gated=True)
    k13, k13s, k2, k2s = (t.contiguous() for t in (k13, k13s, k2, k2s))
    g1_scale_c = _compute_g1_scale_c(w2_in_q, g1_alphas, g1_alphas_up, True, activation=None).contiguous()
    g1_alphas, g2_alphas = g1_alphas.contiguous(), g2_alphas.contiguous()
    print(f'kernel tensors: w13 {tuple(k13.shape)} {k13.dtype}  w13_scale {tuple(k13s.shape)} {k13s.dtype}  '
          f'w2 {tuple(k2.shape)}  w2_scale {tuple(k2s.shape)}')

    # ----------------------------------------------------------------- SGLang's kernel path
    from flashinfer.fused_moe import trtllm_fp4_block_scale_moe
    from flashinfer.fused_moe.core import ActivationType
    from sglang.srt.layers.quantization.fp4_utils import fp4_quantize
    from sglang.srt.layers.moe.utils import RoutingMethodType
    routing = dict(num_experts=E, top_k=K, n_group=1, topk_group=1, intermediate_size=I, local_expert_offset=0,
                   local_num_experts=E, routed_scaling_factor=config.ROUTED_SCALE,
                   routing_method_type=int(RoutingMethodType.DeepSeekV3), activation_type=ActivationType.Swiglu)

    def shared_bf16(x):
        gu = F.linear(x, shared_gu)
        return F.linear(F.silu(gu[:, :I]) * gu[:, I:], sh_down)

    def sglang_moe(x):
        M = x.shape[0]
        logits = F.linear(x, router_w).float()
        packed, sf = fp4_quantize(x, act_scale_inv, 16, False, False)
        out = trtllm_fp4_block_scale_moe(
            routing_logits=logits, routing_bias=bias, hidden_states=packed.view(M, -1),
            hidden_states_scale=sf.view(torch.float8_e4m3fn).view(M, -1),
            gemm1_weights=k13, gemm1_weights_scale=k13s, gemm1_bias=None, gemm1_alpha=None, gemm1_beta=None,
            gemm1_clamp_limit=None, gemm2_weights=k2, gemm2_weights_scale=k2s, gemm2_bias=None,
            output1_scale_scalar=g1_scale_c, output1_scale_gate_scalar=g1_alphas, output2_scale_scalar=g2_alphas,
            tune_max_num_tokens=1 << (M - 1).bit_length(), **routing)[0]
        return out + shared_bf16(x)

    # ----------------------------------------------------------------- fp32 reference on dequantized experts
    w13_ref = torch.cat((nvfp4_dequant(gate, gate_s, s2['gate_proj'][:, None, None]),
                         nvfp4_dequant(up, up_s, s2['up_proj'][:, None, None])), 1)          # [E, 512, 6144] gate ; up
    w2_ref = nvfp4_dequant(down, down_s, s2['down_proj'][:, None, None])                     # [E, 6144, 256]

    def torch_ref(x):
        xf = x.float()
        scores = torch.sigmoid(F.linear(xf, router_w.float()))
        idx = (scores + bias).topk(K, dim=-1).indices
        w = scores.gather(1, idx)
        w = w / w.sum(-1, keepdim=True) * config.ROUTED_SCALE
        xq = ((xf / a1).clamp(-448 * 6 / 6, 448 * 6 / 6))                                    # the static NVFP4 input range
        out = torch.zeros_like(xf)
        for t in range(x.shape[0]):
            for j in range(K):
                e = idx[t, j].item()
                gu = w13_ref[e] @ xf[t]
                h = F.silu(gu[:I]) * gu[I:]
                out[t] += w[t, j] * (w2_ref[e] @ h)
        gu = F.linear(xf, sh_gate.float())
        return out + F.linear(F.silu(gu) * F.linear(xf, sh_up.float()), sh_down.float()), idx

    # ----------------------------------------------------------------- the operator
    from ...registry import load
    module, rows_m = load('nvfp4/moe_nvfp4')
    worst = 1.0
    for M in rows_m:
        x = (torch.randn(M, H, device=dev) * a1.item() * 448 * 6 * 0.25).to(torch.bfloat16)
        module.rearm(dev)
        got = module.run(x, router_w, bias, act_scale_inv, k13, k13s, k2, k2s, g1_scale_c, g1_alphas, g2_alphas,
                         shared_gu, sh_down)
        torch.cuda.synchronize()
        ref_sgl = sglang_moe(x)
        ref_t, _ = torch_ref(x)
        worst = min(worst, report(f'M={M} op vs sglang trtllm MoE + shared', got, ref_sgl))
        report(f'M={M} op vs torch fp32', got, ref_t)
        report(f'M={M} sglang vs torch fp32', ref_sgl, ref_t)
        again = [module.run(x, router_w, bias, act_scale_inv, k13, k13s, k2, k2s, g1_scale_c, g1_alphas, g2_alphas,
                            shared_gu, sh_down) for _ in range(2)]
        module.rearm(dev)
        again.append(module.run(x, router_w, bias, act_scale_inv, k13, k13s, k2, k2s, g1_scale_c, g1_alphas,
                                g2_alphas, shared_gu, sh_down))
        torch.cuda.synchronize()
        for k, a_ in enumerate(again, 2):
            if not torch.equal(got, a_):
                report(f'M={M} call {k}{" (after rearm)" if k == 4 else ""} vs call 1', a_, got)
    print(f'worst cos op vs sglang: {worst:.6f}  ->', 'PASS' if worst > 0.99 else 'FAIL')
    return 0 if worst > 0.99 else 1


if __name__ == '__main__':
    sys.exit(main())
