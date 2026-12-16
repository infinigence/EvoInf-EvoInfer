"""One GLM-5.3 full-indexer MoE layer's decode iteration on eight sm103 GPUs (TP8), CuTe-DSL throughout.

    run(target, i, pre, residual, positions) -> (pre_next, residual_next, selection)

        attended, selection = attention(pre, positions)                 the DSA indexer's top-2048 + sparse MLA,
                                                                        this rank's 8 heads: a partial [M, 6144]
        normed, residual_out = seam(attended, residual, norm_post)      all-reduce + residual add + RMSNorm
        hidden = moe(normed)                                            routed NVFP4 experts + shared expert, partial
        pre_next, residual_next = seam(hidden, residual_out, next_norm_in)
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.distributed as dist

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from .allreduce_norm import HID, SeamBuffers, SeamOp, GatherOp  # noqa: E402
from . import moe_nvfp4 as moe_op  # noqa: E402
from . import attn_build  # noqa: E402
from .indexer_split import CandBuffers  # noqa: E402

FP8 = torch.float8_e4m3fn
_STATE: dict = {}

SEAM_THREADS = 768
SEAM_SLEEP = 32


def prepare(target) -> None:
    """Once per rank, all ranks together: the symmetric seam / candidate buffers, the MoE's push address, the layers' packed
    weights."""
    group = dist.group.WORLD
    dev = target.device
    bufs = SeamBuffers(group, dev)
    cands = CandBuffers(group, dev, bufs.world, candk=1024)
    # the attention's output GEMM pushes this rank's partial straight into every rank's seam slot (multicast) and into the
    # local own-copy buffer (attn_build.PUSH_HID, kernels.Bf16Gemm push); the post-attention seam then polls the slots
    attn_build.PUSH_HID = HID
    push_attn = torch.tensor([bufs.push_base('attn'), bufs.push_local_base('attn')], dtype=torch.int64, device=dev)
    # the replicated q_a | kv_a GEMM split over the ranks by column tiles; the latent `u` [M, 2624] all-gathered over NVLS
    cfg = target.cfg
    u_width = cfg.q_lora + cfg.kv_lora + cfg.rope
    attn_build.QKV_SPLIT = (bufs.world, bufs.rank)
    t0, t1 = attn_build.qkv_split_tiles(u_width // 16, bufs.world, bufs.rank)
    gather = GatherOp(group, dev, u_width, t0 * 16, (t1 - t0) * 16)
    moe_op.set_push(dev, bufs.push_base('moe'), bufs.push_local_base('moe'))
    moe_op.TMA_POLICY = "evict_first"
    moe_op.TMA_POLICY_SHARED = "evict_last"
    moe_op.PUSH16 = False
    moe_op.ROUTE_ASSIGN = 2
    moe_op.G1_SPLIT_OVER = 2
    _STATE.update(bufs=bufs, cands=cands, seam=SeamOp(bufs), rank=bufs.rank, world=bufs.world, push_attn=push_attn, gather=gather,
                  packs=[attn_build.LayerPack(target, layer) for layer in target.layers], plans={},
                  cap_slice=target.capacity // bufs.world)
    assert target.capacity % (bufs.world * 64) == 0


def _plan(target, i, M):
    short = target.length + M <= 128 * 1024
    key = (i, M, bool(short))
    plan = _STATE['plans'].get(key)
    if plan is None:
        layer = target.layers[i]
        md = attn_build.metadata(target, layer, M)
        if short:
            # rank=-1/world=1 selects the original contiguous cache-page view;
            # the resulting selection entries are real positions, so no
            # candidate exchange or position de-interleave is needed below.
            cap, rank, world = 128 * 1024, -1, 1
        else:
            cap, rank, world = _STATE['cap_slice'], _STATE['rank'], _STATE['world']
        k = attn_build.kernels_for(md, cap, rank, world)
        plan = (md, k, attn_build.PlanScratch(md, k, target.device), bool(short), cap)
        _STATE['plans'][key] = plan
    return plan


def _attention(target, i, pre, positions, M):
    """The attention block: this rank's partial `attended` [M, 6144] and the merged selection [M, 2048]; writes this step's
    rows into layer i's two caches."""
    st = _STATE
    P = st['packs'][i]
    layer = target.layers[i]
    md, k, S, short, cap_slice = _plan(target, i, M)
    dev = pre.device
    hidden, q_lora, kv_lora, rope = md['hidden'], md['q_lora'], md['kv_lora'], md['rope']
    H, nope, v_dim, ih, idim, topk = md['local_heads'], md['nope'], md['v_dim'], md['index_heads'], md['index_dim'], md['index_topk']
    u_width, v_width, o_in = q_lora + kv_lora + rope, H * (nope + rope) + ih * idim, H * v_dim
    f32, bf16, i32 = torch.float32, torch.bfloat16, torch.int32
    kv, ixc = layer.kv, layer.indexer.cache
    x = pre.view(-1)
    kv8 = kv.view(-1).view(FP8)
    kv_words = kv.view(-1).view(i32)
    # 1. q_a | kv_a linear (packed activation), the latent norms + KV row write + index key | gate GEMM
    u = torch.empty(M * u_width, dtype=bf16, device=dev)
    k['pack_qkv'](x, S.qkv_packed)
    k['gemm_qkv_packed'](P.bf['qkv'], S.qkv_packed, u)          # this rank's column tiles of the latent
    if k['qkv_cols'] is not None:
        st['gather'](u, M)                                      # the other ranks' columns (multicast push + Lamport poll)
    kg = torch.empty(M * (idim + ih), dtype=bf16, device=dev)
    k['norms_wk'](u, P.nw, P.cos_sin, positions, S.ql_packed, kv8, P.bf['wk'], S.qkv_packed, kg)
    # 2. q_b | wq_b over the producer-packed q latent; index query / key (+ index cache write), absorbed query, query rope
    v = torch.empty(M * v_width, dtype=bf16, device=dev)
    k['gemm_q2_packed'](P.bf['q2'], S.ql_packed, v)
    iq8 = torch.empty(k['iq8_len'], dtype=FP8, device=dev)
    gates = torch.empty(M * ih, dtype=f32, device=dev)
    mq8 = torch.empty(M * H * (kv_lora + rope), dtype=FP8, device=dev)
    local_topk = k.get('local_topk', topk)
    sel_storage = torch.empty(M * topk, dtype=i32, device=dev)
    sel_local = sel_storage[:M * local_topk]
    score = torch.empty(M * cap_slice, dtype=i32, device=dev)
    HHF = torch.empty(k['fused_total'], dtype=i32, device=dev)
    k['index_kc_mla'](v, kg, P.ln_w, P.ln_b, P.cos_sin, positions, P.fp8_max, iq8, gates, ixc.view(-1).view(FP8),
                      ixc.view(-1).view(f32), P.bf['kc'], mq8, sel_storage, HHF)
    # 3. this rank's slice of the prefix: index scores (keys), the slice's top-2048 (virtual indices)
    k['index_scores'](iq8, gates, ixc.view(-1).view(i32), ixc.view(-1).view(f32), positions, score, HHF)
    k['topk_fused'](score, positions, sel_local, HHF, kv_words)
    # 4. Long prefixes exchange the eight virtual slices.  The contiguous
    # short-prefix plan already emitted real positions and can feed MLA
    # directly, avoiding the multicast candidate round trip.
    if short:
        selection = sel_local.view(M, topk)
    else:
        selection = torch.empty(M, topk, dtype=i32, device=dev)
        st['cands'].merge(M, sel_local, score, positions, cap_slice, selection.view(-1))
    # 5. sparse MLA over the selected rows, value projection, output projection
    compp = torch.empty(M * H * kv_lora, dtype=bf16, device=dev)
    k['attn_mla'](mq8, kv_words, selection.view(-1), positions, compp, S.mla_part, S.mla_stat, S.mla_ctr, P.wvc, compp)
    k['gemm_vc_packed_out'](P.bf['vc'], compp, S.o_in_packed)
    attended = torch.empty(M, hidden, dtype=bf16, device=dev)
    if k['o_push']:
        k['gemm_o_packed'](P.bf['o'], S.o_in_packed, attended.view(-1), st['push_attn'])
    else:
        k['gemm_o_packed'](P.bf['o'], S.o_in_packed, attended.view(-1))
    return attended, selection


@torch.inference_mode()
def run(target, i, pre, residual, positions):
    st = _STATE
    layer, mlp, M = target.layers[i], target.layers[i].mlp, pre.shape[0]
    eps = float(target.eps)
    attended, selection = _attention(target, i, pre, positions, M)
    # post-attention seam: all-reduce + residual add + RMSNorm(norm_post) -> the MoE input and residual_out. gemm_o pushed
    # the partial into the slots and the own-copy buffer: no wait on the producer grid, no push phase (pushed / nowait / own_buf)
    normed, residual_out = st['seam']('attn', M, attended, residual, layer.norm_post, eps, pushed=True, trig_late=False,
                                      nowait=True, threads=SEAM_THREADS, sleep_ns=SEAM_SLEEP, own_local=True, own_buf=True)
    # MoE: its finalize pushes this rank's partial into the next seam's slots (and the local own-copy buffer)
    hidden = moe_op.run(normed, mlp.router_w, mlp.router_bias, mlp.act_scale_inv,
                        mlp.w13, mlp.w13_scale, mlp.w2, mlp.w2_scale,
                        mlp.g1_scale_c, mlp.g1_alphas, mlp.g2_alphas,
                        mlp.shared_gate_up.weight, mlp.shared_down.weight)
    # the next layer's input seam: all-reduce + residual add + RMSNorm(next_norm_in) -> pre_next, residual_next
    pre_next, residual_next = st['seam']('moe', M, hidden, residual_out, layer.next_norm_in, eps, pushed=True, trig_late=False,
                                         nowait=True, threads=SEAM_THREADS, sleep_ns=SEAM_SLEEP, own_local=True, own_buf=True,
                                         resid_late=True)
    return pre_next, residual_next, selection
