"""GLM-5.3-NVFP4 MoE block, one TP8 rank, for verify batches of M = 1 .. 128 rows (CuTe-DSL, Blackwell).

Contract (sglang_aa/common/moe.py's moe_nvfp4 call): run(pre, router_w, routing_bias, act_scale_inv, gemm1_weights,
gemm1_weights_scale, gemm2_weights, gemm2_weights_scale, output1_scale_scalar, output1_scale_gate_scalar,
output2_scale_scalar, shared_gate_up_weight, shared_down_weight) -> hidden [M, 6144] bf16 (this rank's partial);
rearm(device) once per forward, before its calls.

Co-residency: every launch is a persistent kernel with one CTA per SM that spins on cross-CTA flags; it assumes no
other kernel runs concurrently on another stream (the engine runs the MoE block alone).
"""
import torch

from . import bsmoe_big
from . import bsmoe_small

CHUNK = 16
SMALL_MAXM = 16           # one moe_nvfp4 launch serves M <= 16 (its MMA N tile): 29 / 34 / 38 / 40 us at M = 10 / 12 / 15 / 16


def _chunks(M):
    n = -(-M // CHUNK)
    base, extra = divmod(M, n)
    sizes = [base + (1 if i < extra else 0) for i in range(n)]
    out, lo = [], 0
    for s in sizes:
        out.append((lo, lo + s))
        lo += s
    return out


@torch.no_grad()
def run(pre, router_w, routing_bias, act_scale_inv, gemm1_weights, gemm1_weights_scale, gemm2_weights,
        gemm2_weights_scale, output1_scale_scalar, output1_scale_gate_scalar, output2_scale_scalar,
        shared_gate_up_weight, shared_down_weight, compile_only=False, out=None, push=None, **kwargs):
    M = pre.shape[0]
    assert pre.is_contiguous() and pre.dtype == torch.bfloat16 and pre.shape[1] == bsmoe_small.HID
    if M > SMALL_MAXM:
        return bsmoe_big.run(pre, router_w, routing_bias, act_scale_inv, gemm1_weights, gemm1_weights_scale,
                             gemm2_weights, gemm2_weights_scale, output1_scale_scalar, output1_scale_gate_scalar,
                             output2_scale_scalar, shared_gate_up_weight, shared_down_weight, out=out,
                             compile_only=compile_only, push=push)
    if out is None:
        out = torch.empty(M, bsmoe_small.HID, dtype=torch.bfloat16, device=pre.device)
    chunks = _chunks(M)
    assert push is None or len(chunks) == 1      # push: this rank's one-shot seam slot (multicast byte address)
    for lo, hi in chunks:
        bsmoe_small.run(pre[lo:hi], router_w, routing_bias, act_scale_inv, gemm1_weights, gemm1_weights_scale,
                        gemm2_weights, gemm2_weights_scale, output1_scale_scalar, output1_scale_gate_scalar,
                        output2_scale_scalar, shared_gate_up_weight, shared_down_weight, out=out[lo:hi],
                        compile_only=compile_only, push=push)
    return out


def rearm(device):
    bsmoe_small.rearm(device)
    bsmoe_big.rearm(device)
