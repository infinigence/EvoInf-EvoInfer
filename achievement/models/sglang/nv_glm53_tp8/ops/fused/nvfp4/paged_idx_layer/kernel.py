"""    run(target, i, pre, residual, positions, out_cache_loc, seq_lens, block_table) -> (pre_next, residual_next, selection)

        attended, selection = attention(pre, ...)                     DSA indexer top-2048 + sparse MLA, this rank's
                                                                      8 heads: a partial [M, 6144]
        normed, residual_out = seam(attended, residual, norm_post)    all-reduce + residual add + RMSNorm
        hidden = moe(normed)                                          routed NVFP4 experts + BF16 shared expert, partial
        pre_next, residual_next = seam(hidden, residual_out, next_norm_in)
"""
from __future__ import annotations

import os

import torch
import torch.distributed as dist

from .gip_attn import kernel as attn_op
from .gip_moe import kernel as moe_op
from .gip_seam.seam import SeamBuffers, SeamOp, split_buffers

_STATE: dict = {}
DEBUG: dict | None = None        # dev tools only: when a dict, run() records its intermediates (clones) into it
# the O projection multicasts its partial into the post-attention seam's slots (no seam push phase)
PUSH_ATTN = int(os.environ.get("GIP_PUSH_ATTN", "0"))
SEAM2_MIN = int(os.environ.get("GIP_SEAM2_MIN", "40"))
# the request-partitioned indexer (gip_attn.kernel PART_RANK / GATHER)
PART = int(os.environ.get("GIP_PART", "1"))


def prepare(model) -> None:
    """Once per rank, all ranks together: the symmetric seam buffers and the attention's packed weights."""
    dev = model.device
    bufs = SeamBuffers(dist.group.WORLD, dev)
    seam = SeamOp(bufs)
    _STATE.update(bufs=bufs, seam=seam)
    if PUSH_ATTN:
        attn_op.PUSH_ADDR = torch.tensor([seam.push_addr('attn')], dtype=torch.int64, device=dev)
        attn_op.PUSH_MAX_M = SEAM2_MIN - 1          # the two-shot seams (M >= SEAM2_MIN) are not pushed
    if PART:
        attn_op.PART_RANK = bufs.rank
        attn_op.GATHER = seam.gather_sel
        attn_op.SPLIT_BUFS = split_buffers(bufs)
    attn_op.prepare(model)


def prologue(model, M: int) -> None:
    """Once per captured forward: the MoE kernels' scratch back at its call-entry state (graph-frozen host counters)."""
    moe_op.rearm(model.device)


@torch.inference_mode()
def run(target, i, pre, residual, positions, out_cache_loc, seq_lens, block_table):
    st = _STATE
    if not st:
        prepare(target)
    layer, mlp = target.layers[i], target.layers[i].mlp
    M = pre.shape[0]
    eps = float(target.eps)
    attended, selection = attn_op.run(target, i, pre, positions, out_cache_loc, seq_lens, block_table)
    normed = torch.empty_like(pre)
    residual_out = torch.empty_like(residual)
    two = M >= SEAM2_MIN
    st['seam']('attn', attended, residual, layer.norm_post, eps, residual_out, normed,
               pushed=bool(PUSH_ATTN) and not two, twoshot=two)
    hidden = moe_op.run(normed, mlp.router_w, mlp.router_bias, mlp.act_scale_inv,
                        mlp.w13, mlp.w13_scale, mlp.w2, mlp.w2_scale,
                        mlp.g1_scale_c, mlp.g1_alphas, mlp.g2_alphas,
                        mlp.shared_gate_up.weight, mlp.shared_down.weight)
    pre_next = torch.empty(M, pre.shape[1], dtype=pre.dtype, device=pre.device)
    residual_next = torch.empty_like(residual)
    st['seam']('moe', hidden, residual_out, layer.next_norm_in, eps, residual_next, pre_next, twoshot=two)
    if DEBUG is not None:
        DEBUG.update(attended=attended.clone(), normed=normed.clone(), residual_out=residual_out.clone(),
                     hidden=hidden.clone())
    return pre_next, residual_next, selection
