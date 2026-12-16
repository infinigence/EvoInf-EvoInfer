"""Kimi-K3 KDA decoder layer, including TP8/EP8 collectives, in CuTe DSL."""

import os
import sys

import torch
import torch.distributed as dist

_DIRECTORY = os.path.dirname(os.path.abspath(__file__))
if _DIRECTORY not in sys.path:
    sys.path.insert(0, _DIRECTORY)

from .op_kda import kernel as kda_op  # noqa: E402
from .op_moe import kernel as moe_op  # noqa: E402
from . import k3_agg  # noqa: E402
from . import k3_agg2  # noqa: E402
from . import k3_exact
from . import k3_comm  # noqa: E402
from . import k3_seam  # noqa: E402
from . import k3_tail  # noqa: E402
from .seams import SymmetricBuffer  # noqa: E402


def _gather_buffer(target, numel, dtype, fill):
    """A symmetric buffer filled with the sentinel ``fill``: (tensor, local address, multicast address)."""
    from torch._C._distributed_c10d import _SymmetricMemory

    with torch.inference_mode(False):
        buf = _SymmetricMemory.empty_strided_p2p((numel,), [1], dtype, target.device, target.group_name)
    buf.fill_(fill)
    h = _SymmetricMemory.rendezvous(buf)
    assert h.multicast_ptr
    return buf, buf.data_ptr(), int(h.multicast_ptr)


# the attention-side aggregation kernel: 2 = k3_agg2 (14 consumer warps, packed FMAs), 1 = k3_agg
AGG = int(os.environ.get("K3_AGG", "1"))
EXACT = os.environ.get("K3_EXACT", "1") == "1"
WBLOCKS_AB = os.environ.get("K3_WBLOCKS_AB", "0") == "1"


def aggregate(prefix, bank, nvb, cw, ow, out):
    if EXACT:
        return k3_exact.aggregate(prefix, bank, nvb, cw, ow, out)
    return (k3_agg2 if AGG == 2 else k3_agg).aggregate(prefix, bank, nvb, cw, ow, out)


# the o_proj all-reduce + h and the MLP-side aggregation as one reduce-scatter / all-gather kernel (k3_seam)
SEAM1 = os.environ.get("K3_SEAM1", "1") == "1"
# the MoE tail token-split: latent reduce-scatter + RMSNorm, the up GEMM of this rank's rows with the shared
# reduce-scatter and x in its epilogue and h_next all-gathered by multicast stores (k3_tail)
TAIL = os.environ.get("K3_TAIL", "1") == "1"
# seam 1's exit barrier: "gpu" (two-level, one sys release per GPU) or "cta" (a sys release per CTA)
SEAM1_EXIT = os.environ.get("K3_SEAM1_EXIT", "gpu")


def prepare(target):
    target.k3_buffers = {name: SymmetricBuffer(target, width)
                         for name, width in (("attention", 7168), ("shared", 7168), ("latent", 3584))}
    target.k3_y = k3_comm.SymBuf(target.device, target.group_name, target.max_rows * 7168)
    target.k3_hn = [k3_comm.SymBuf(target.device, target.group_name, target.max_rows * 7168)
                    for _ in target.layers]
    # the Lamport exits (k3_seam.LAMPORT) need the sentinel in y before the first seam and in every h_next copy before
    # its UpFused (the seam re-arms h_next per call, UpFused re-arms y for the next call, prologue y per forward)
    _rearm(target.k3_y)
    for sb in target.k3_hn:
        _rearm(sb)
    target.k3_tail_flags = k3_comm.SymBuf(target.device, target.group_name, 64)
    target.k3_normed = torch.empty((target.max_rows // 8, 3584), dtype=torch.bfloat16, device=target.device)
    target.k3_part = torch.empty(k3_tail.M_TILES * 128 * 64, dtype=torch.float32, device=target.device)
    target.k3_shsum = torch.empty((target.max_rows // 8, 7168), dtype=torch.bfloat16, device=target.device)
    r = target.rank
    target.k3_front_local = [
        torch.cat((w["w_front"][:1536], w["w_front"][1536 + 112 * r:1536 + 112 * (r + 1)],
                   w["w_front"][2432 + 448 * r:2432 + 448 * (r + 1)])).contiguous() for w in target.layers]
    target.k3_experts_all = [_load_all_experts(target, i) for i in range(len(target.layers))] \
        if moe_op.BALANCED_EP else [None] * len(target.layers)
    target.k3_shard = [_shard_layouts(weights, target.k3_experts_all[index])
                       for index, weights in enumerate(target.layers)]
    lg = _gather_buffer(target, target.max_rows * 896, torch.int32, -2147483648)
    qg = _gather_buffer(target, target.max_rows * 3584, torch.uint8, 0x80)
    sg = _gather_buffer(target, target.max_rows * 128, torch.uint8, 0xFF)
    target.k3_gather = (lg, qg, sg)
    target.k3_scratch = {
        name: torch.empty((target.max_rows, 7168), dtype=torch.bfloat16, device=target.device)
        for name in ("attention", "mlp")}
    target.k3_score_weights = [
        {name: (weights[f"{name}_res_norm"].float() * weights[f"{name}_res_proj"].float()).to(torch.bfloat16)
         for name in ("attn", "mlp")}
        for weights in target.layers]
    torch.cuda.synchronize(target.device)
    dist.barrier(group=target.cpu_group)


def _to_blocks(weights):
    """MXFP4 expert weights [E, R, C] (uint8 pairs; R a multiple of 128 rows, C of 64 bytes) re-laid so that every
    TMA box of the expert kernel (128 rows x 64 bytes = 128 K elements) is one contiguous 8 KB block:
    [E][R / 128][C / 64][128][64], returned with the original shape (the same bytes, permuted: k3m_moe.WBLOCKS)."""
    expert_count, row_count, column_bytes = weights.shape
    assert weights.dtype == torch.uint8 and row_count % 128 == 0 and column_bytes % 64 == 0
    output = torch.empty_like(weights)
    experts_per_chunk = 32
    for expert_start in range(0, expert_count, experts_per_chunk):
        expert_end = min(expert_count, expert_start + experts_per_chunk)
        chunk_count = expert_end - expert_start
        output[expert_start:expert_end] = (
            weights[expert_start:expert_end].view(chunk_count, row_count // 128, 128, column_bytes // 64, 64)
            .permute(0, 1, 3, 2, 4).reshape(chunk_count, row_count, column_bytes))
    return output


def _load_all_experts(target, i):
    """Gather the supplied expert shards during setup without changing their representation (the MXFP4 weights
    re-laid in block order when k3m_moe.WBLOCKS: a permutation of the same bytes)."""
    weights = target.layers[i]
    result = {}
    for name in ("w13", "w13_scale", "w2", "w2_scale", "gemm1_alpha", "gemm1_beta"):
        local = weights[name].contiguous()
        shape = (target.world * local.shape[0], *local.shape[1:])
        gathered = torch.empty(shape, dtype=local.dtype, device=target.device)
        dist.all_gather_into_tensor(gathered, local, group=target.group)
        if name in ("w13", "w2"):
            if moe_op.k3m_moe.WBLOCKS or WBLOCKS_AB:
                result[name + "_blk"] = _to_blocks(gathered)
            if (not moe_op.k3m_moe.WBLOCKS) or WBLOCKS_AB:
                result[name + "_row"] = gathered
            else:
                del gathered
            continue
        result[name] = gathered
    torch.cuda.synchronize(target.device)
    return result


def _shard_layouts(weights, expert_arrays):
    """This rank's own expert shard in the layout(s) the expert kernel may read on the static EP8 path (the balanced
    path reads k3_experts_all; the row tensors double as run_front's shape-checked arguments there)."""
    out = {"w13_row": weights["w13"], "w2_row": weights["w2"]}
    if moe_op.k3m_moe.WBLOCKS or WBLOCKS_AB:
        if expert_arrays is None:
            out["w13_blk"], out["w2_blk"] = _to_blocks(weights["w13"]), _to_blocks(weights["w2"])
        else:
            offset = int(weights["local_expert_offset"])
            count = weights["w13"].shape[0]
            out["w13_blk"] = expert_arrays["w13_blk"][offset:offset + count]
            out["w2_blk"] = expert_arrays["w2_blk"][offset:offset + count]
    return out


_SIDE = {}


def _side_stream(device):
    if device not in _SIDE:
        _SIDE[device] = torch.cuda.Stream(device)
    return _SIDE[device]


def _rearm(sb):
    """This rank's copy of a symmetric all-gather buffer filled with the Lamport sentinel (BF16 -0.0)."""
    sb.buf.view(torch.int16).fill_(k3_seam.SENT_I16)


def prologue(target):
    kda_op.rearm(target.device)
    if k3_seam.LAMPORT:
        _rearm(target.k3_y)             # (a mode switch or a first forward: the first seam's y must be armed)


def run(target, i, h, bank, ctx):
    weights = target.layers[i]
    rows = h.shape[0]
    buffers = target.k3_buffers
    normalized = target.k3_scratch["attention"][:rows]
    aggregate(h, bank, weights["nvb"], target.k3_score_weights[i]["attn"], weights["input_norm"], normalized)
    prefix = buffers["attention"].view(rows)
    kda_op.run(normalized, weights["w_qkvg"], weights["w_bfa"], weights["w_fb"], weights["conv_w"],
               weights["A_log"], weights["dt_bias"], weights["o_norm"], weights["w_o"], ctx["conv_state"],
               ctx["ssm_state"], ctx["cache_indices"], ctx["conv_window"], ctx["ring_rawv"], ctx["ring_rawk"],
               ctx["ring_g"], ctx["ring_beta"], out=prefix)
    hn = target.k3_hn[i]
    if SEAM1:
        ysb = target.k3_y
        seam_module = k3_exact if EXACT else k3_seam
        seam_module.seam1(target.rank, weights["nvb"], buffers["attention"].handle.multicast_ptr,
                      buffers["attention"].storage, ysb.mc, h, bank, target.k3_score_weights[i]["mlp"],
                      weights["post_attn_norm"], ysb.flags, ysb.flags_mc, rows // 8, x_local=TAIL,
                      exit_mode=SEAM1_EXIT, y_loc=ysb.buf, hn_loc=hn.buf)
        moe_input = ysb.buf[:rows * 7168].view(rows, 7168)
    else:
        buffers["attention"].reduce(rows, "residual", h)
        moe_input = target.k3_scratch["mlp"][:rows]
        aggregate(prefix, bank, weights["nvb"], target.k3_score_weights[i]["mlp"], weights["post_attn_norm"],
                  moe_input)
    latent, shared = buffers["latent"].view(rows), buffers["shared"].view(rows)
    split = moe_op.SPLIT_SHARED and moe_op.EXPERTS == "v2"
    main = torch.cuda.current_stream()
    side = _side_stream(target.device)
    forked = split
    tf, bs = target.k3_tail_flags, rows // 8

    def fork():
        # the shared partial is complete: its all-reduce (with the tail: the reduce-scatter of this rank's rows)
        # runs on the side stream beside the routed experts
        side.wait_stream(main)
        with torch.cuda.stream(side):
            if TAIL:
                k3_tail.shared_rs(target.rank, buffers["shared"].handle.multicast_ptr, target.k3_shsum, tf.flags,
                                  tf.flags_mc, bs)
            else:
                buffers["shared"].reduce(rows)

    lg, qg, sg = target.k3_gather
    gs = {"rank": target.rank, "w_front_local": target.k3_front_local[i], "lg": lg[1], "lg_mc": lg[2], "qg": qg[1],
          "qg_mc": qg[2], "sg": sg[1], "sg_mc": sg[2], "experts_all": target.k3_experts_all[i]}
    shard = target.k3_shard[i]
    sfx = "_blk" if (moe_op.k3m_moe.WBLOCKS and "w13_blk" in shard) else "_row"
    moe_op.run_front(moe_input, weights["w_front"], weights["e_bias"], shard["w13" + sfx], weights["w13_scale"],
                     weights["gemm1_alpha"], weights["gemm1_beta"], shard["w2" + sfx], weights["w2_scale"],
                     weights["w_shared_down"], weights["local_expert_offset"], latent, shared,
                     fork=fork if forked else None, gs=gs)
    if forked:
        main.wait_stream(side)
    if TAIL:
        if not k3_tail.UP_LN_FUSED:
            k3_tail.latent_norm(target.rank, buffers["latent"].handle.multicast_ptr, weights["norm_w"],
                                target.k3_normed, tf.flags, tf.flags_mc, bs)
        # ZERO_TAIL: the KDA block's FP32 reduce-add target (all N rows) is zeroed here for the next call instead of
        # by the core / o_proj (both flags must agree: nothing else zeroes it when op_kda's is on)
        zp = kda_op.p32r(bs, target.device) if kda_op.ZERO_TAIL else None
        assert zp is None or k3_tail.ZERO_TAIL, "K3_ZERO_TAIL needs k3_tail.ZERO_TAIL (UpFused zeroes P32R)"
        k3_tail.up_fused(target.rank, weights["w_up"], target.k3_normed, target.k3_part,
                         buffers["shared"].handle.multicast_ptr, buffers["attention"].storage, hn.mc, tf.flags,
                         tf.flags_mc, bs, shsum=target.k3_shsum if split else None,
                         lat_mc=buffers["latent"].handle.multicast_ptr, norm_w=weights["norm_w"],
                         hn_loc=hn.buf, y_loc=target.k3_y.buf,
                         zero_ptr=zp if zp is not None else 0, zero_bytes=zp.numel() * 4 if zp is not None else 0)
        return hn.buf[:rows * 7168].view(rows, 7168)
    if not forked:
        buffers["shared"].reduce(rows)
    buffers["latent"].reduce(rows, "norm", weights["norm_w"])
    return moe_op.run_back(latent, shared, prefix, weights["norm_w"], weights["w_up"], normalized=True)
