"""    run(target, i, pre, residual, positions, out_cache_loc, seq_lens, block_table, selection) -> (pre_next, residual_next)

        attended              = attention(pre, positions, out_cache_loc, selection)    this rank's 8 heads, partial
        normed, residual_out  = seam(attended, residual, norm_post)                    all-reduce + residual + RMSNorm
        hidden                = moe(normed)                                            NVFP4 routed + BF16 shared, partial
        pre_next, residual_next = seam(hidden, residual_out, next_norm_in)
"""
from __future__ import annotations

import os

import torch
import torch.distributed as dist

from .nxl import attn as ATT
from .nxl import moe as MOE
from .nxl import seam as SEAM

_ST: dict = {}
# the producers (gemm_o, the M > 16 MoE finalize) push their partials into the two-shot seam's scatter buffers
PUSH = os.environ.get('NXL_PUSH', '1') == '1'
# ... and below the two-shot rows: gemm_o and the MoE finalize multimem-store their rows into the one-shot seam's slots
# (noidx_gemm push_mc, bsmoe_small / bsmoe_big push)
PUSH1 = PUSH and os.environ.get('NXL_PUSH1', '1') == '1'
TWO_SHOT_MIN = int(os.environ.get('NXL_TWO_SHOT_MIN', '21'))

# (B, n) shapes compiled in prepare(): the execution batch sizes of the paged route at k = 3 / 4 (n = k + 1 rows per
# request); others are built on first use
SHAPES = ATT.PREPARE_SHAPES


def _moe_args(mlp):
    return (mlp.router_w, mlp.router_bias, mlp.act_scale_inv, mlp.w13, mlp.w13_scale, mlp.w2, mlp.w2_scale,
            mlp.g1_scale_c, mlp.g1_alphas, mlp.g2_alphas, mlp.shared_gate_up.weight, mlp.shared_down.weight)


def prepare(model) -> None:
    """Collective, once, before any forward: the seams' symmetric buffers, every attention plan and every MoE kernel."""
    dev = model.device
    group = dist.group.WORLD
    seams = SEAM.Seams(group, dev, two_shot_min=TWO_SHOT_MIN)
    layer = model.layers[0]
    seams.compile(layer.norm_post, float(model.eps))
    if PUSH:
        ATT.PUSH_RANK, ATT.PUSH_MIN_M, ATT.PUSH1 = seams.rank, seams.two_shot_min, PUSH1
    ATT.prepare(model)
    for M in sorted({B * n for B, n in SHAPES}):
        dummy = torch.zeros(M, SEAM.HID, dtype=torch.bfloat16, device=dev)
        MOE.run(dummy, *_moe_args(layer.mlp), compile_only=True, push=_moe_push(seams, M))
    torch.cuda.synchronize(dev)
    dist.barrier(group=group)
    _ST.update(seams=seams, eps=float(model.eps), bufs={})


def _moe_push(seams, M):
    """The MoE's finalize push into the second seam: bsmoe_big (M > 16) stores into the two-shot scatter buffers or,
    below the two-shot rows with PUSH1, multicasts into the one-shot slots, as bsmoe_small's finalize does."""
    two_shot = M >= seams.two_shot_min
    if PUSH and M > MOE.SMALL_MAXM and two_shot:
        return (seams.rank, seams.push_table("moe"))
    if PUSH1 and M > MOE.SMALL_MAXM:
        return (seams.rank, seams.push_table_mc("moe"), True)
    if PUSH1 and not two_shot:
        return seams.slot_mc_addr("moe")
    return None


def prologue(model, M: int) -> None:
    """Once per captured forward: the MoE kernels' scratch re-arm (bsmoe_small's host parity / epoch are frozen by a
    graph)."""
    MOE.rearm(model.device)


@torch.inference_mode()
def run(target, i, pre, residual, positions, out_cache_loc, seq_lens, block_table, selection):
    st = _ST
    layer = target.layers[i]
    eps = st["eps"]
    seams = st["seams"]
    M = pre.shape[0]
    # persistent per (layer, M) buffers: with the producers pushing, a seam no longer waits for its producer grid, so
    # no buffer of this call may be recycled by the allocator while an earlier kernel could still touch it; the
    # returned rows stay valid across calls to the other layers (a later call to this layer overwrites them)
    bufs = st["bufs"].get((i, M))
    if bufs is None:
        bufs = st["bufs"][i, M] = [torch.empty(M, SEAM.HID, dtype=torch.bfloat16, device=pre.device) for _ in range(5)]
    normed, residual_out, hidden, pre_next, residual_next = bufs
    two_shot = M >= seams.two_shot_min
    a_push = PUSH and (two_shot or PUSH1)
    table = (seams.push_table("attn") if two_shot else seams.push_table_mc("attn")) if a_push else None
    attended = ATT.run(target, i, pre, positions, out_cache_loc, seq_lens, block_table, selection, push=table)
    seams("attn", attended, residual, layer.norm_post, eps, out_res=residual_out, out_norm=normed, pushed=a_push)
    m_push = _moe_push(seams, M)
    MOE.run(normed, *_moe_args(layer.mlp), push=m_push, out=hidden)
    seams("moe", hidden, residual_out, layer.next_norm_in, eps, out_res=residual_next, out_norm=pre_next,
          pushed=m_push is not None)
    return pre_next, residual_next
