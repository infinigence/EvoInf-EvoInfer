"""FP8 (E4M3FN) arithmetic used by the operator, in plain PyTorch.

Every function here is a definition, not an optimization: `spec.py` refers to these by name.
All rounding is round-to-nearest-even; every cast saturates at +-448 (a bare ``.to(float8)``
turns |x| >= 480 into NaN, so the clamp is part of the definition).
"""
from __future__ import annotations

import torch

FP8 = torch.float8_e4m3fn
FP8_MAX = 448.0
BLOCK = 128                      # quantization block / group size everywhere in this operator


def cast_fp8(x: torch.Tensor) -> torch.Tensor:
    """Saturating round-to-nearest-even cast to E4M3FN. Input must be finite."""
    return x.clamp(-FP8_MAX, FP8_MAX).to(FP8)


def pow2_ceil(x: torch.Tensor) -> torch.Tensor:
    """Smallest power of two >= x, for positive float32 x (exact bit manipulation)."""
    assert x.dtype == torch.float32
    bits = x.view(torch.int32)
    exp = ((bits >> 23) & 0xFF) + ((bits & 0x7FFFFF) != 0).to(torch.int32)
    return (exp.clamp(1, 254) << 23).view(torch.float32)


def quant_groups_pow2(x: torch.Tensor, group: int = BLOCK, amax_floor: float = 1e-10):
    """Dynamic per-row, per-group activation quantization with power-of-two scales.

    x [R, K] (K divisible by group) -> (q FP8 [R, K], scale FP32 [R, K // group]) with
        amax  = max(|x_group|, amax_floor)                (float32)
        scale = pow2_ceil(amax * float32(1 / 448))        (the dequantization scale)
        q     = cast_fp8(x / scale)                       (division by a power of two is exact)
    so that  x ~= q * scale.
    """
    rows, k = x.shape
    assert k % group == 0
    xf = x.float().view(rows, k // group, group)
    inv_max = torch.ones((), dtype=torch.float32, device=x.device) / FP8_MAX
    amax = xf.abs().amax(dim=-1).clamp_min(amax_floor)
    scale = pow2_ceil(amax * inv_max)
    q = cast_fp8(xf / scale.unsqueeze(-1)).view(rows, k)
    return q, scale


def dequant_groups(q: torch.Tensor, scale: torch.Tensor, group: int = BLOCK) -> torch.Tensor:
    """(q FP8 [R, K], scale [R, K // group]) -> float32 [R, K]."""
    rows, k = q.shape
    return (q.float().view(rows, k // group, group) * scale.unsqueeze(-1)).view(rows, k)


def dequant_block_weight(weight: torch.Tensor, scale: torch.Tensor, block: int = BLOCK) -> torch.Tensor:
    """Block-quantized weight (FP8 [N, K], scale FP32 [ceil(N/block), ceil(K/block)]) -> float32 [N, K].
    N need not be a multiple of the block size (the last block is partial)."""
    n, k = weight.shape
    assert scale.shape == ((n + block - 1) // block, (k + block - 1) // block), (weight.shape, scale.shape)
    s = scale.repeat_interleave(block, dim=0)[:n].repeat_interleave(block, dim=1)[:, :k]
    return weight.float() * s


def fp8_block_linear(x: torch.Tensor, w_dequant: torch.Tensor) -> torch.Tensor:
    """y = dequant(quant_groups_pow2(x)) @ W^T, accumulated in float32, returned in x.dtype.

    This is the exact-arithmetic meaning of the block-FP8 linear: the activation IS quantized
    (the quantization error is part of the operator), the product is then evaluated accurately.
    """
    q, s = quant_groups_pow2(x)
    return (dequant_groups(q, s) @ w_dequant.t()).to(x.dtype)
