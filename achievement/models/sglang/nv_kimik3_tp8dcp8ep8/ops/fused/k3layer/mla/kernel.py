"""One Kimi-K3 MLA decoder layer at TP8 + DCP8 + EP8 for the DSPARK verify, every kernel in CuTe-DSL.

Per call (this rank r, N = 8 bs rows):

  Aggregate(h, bank)                              -> x_norm                     seams.Aggregate
  op_mla.run_attn(x_norm, ..., cp_rank r)         the attention of all 96 heads over this rank's KV slice; its
                                                  records (partial O, LSE) stay local, head-major
  op_mla.run_uvsend                               every record projected through its head's W_UV (512 -> 128)
                                                  into a symmetric buffer: the exchanged records are 4x smaller
  Arrive                                          every rank's projected records complete (one ordered meeting)
  op_mla.run_out(..., uv_cb=CombGate)             g_proj; seams.CombGate pulls this rank's 12 heads' projected
                                                  records and LSEs from the 8 ranks, combines them and applies
                                                  the gate; o_proj partial, written into the symmetric x buffer
  ReduceX                                         x = allreduce(partial) + h, in place (NVLS)
  Aggregate(x, bank)                              -> y
  op_moe.run_front(y, ...)                        -> latent / shared partials in their symmetric buffers
  ReduceMoE                                       shared = allreduce, latent = RMSNorm(allreduce) * norm_w
  op_moe.run_back(latent, shared, x, ...)         -> h_next = latent @ up^T + shared + x
"""
from __future__ import annotations

import os
import sys

import torch

_DIR = os.path.dirname(os.path.abspath(__file__))
if _DIR not in sys.path:
    sys.path.insert(0, _DIR)

from .op_mla import kernel as mla_op  # noqa: E402
from .op_moe import kernel as moe_op  # noqa: E402
from . import seams  # noqa: E402
from . import vmm  # noqa: E402
from cutlass import Int32, Int64  # noqa: E402

HIDDEN, LATENT, HEADS_LOCAL, REC = 7168, 3584, 12, 528
WORKSPACE_BYTES = 150 * 1024 * 1024
REC_BYTES = REC * 2
BLOCK = 6 << 20                              # one source's records in a receive buffer (<= 510 rows of 12 records)
COPY_PSTRIDE = BLOCK // REC_BYTES            # K3_A2A=copy: the receive blocks' stride in records (6120)
SPAN_RECORDS = 1 << 19                       # window peer stride: 2^19 records = 257 granules of 2 MB
SPAN = SPAN_RECORDS * REC_BYTES
WINDOW_ELEMENTS = (7 * SPAN + BLOCK) // 2    # BF16 elements a window's tensor spans (< 2^31)
A2A = os.environ.get("K3_A2A", "uv")       # uv (default) | window | pull | copy (see the module docstring)
VMM = os.environ.get("K3_VMM", "blocks")     # window physical memory: torch symmetric buffers ("retain"), one
                                             # own POSIX-FD allocation ("posix") or one per block ("blocks")

_STATE = {}


class _State:
    def __init__(self, target):
        dev, rank = target.device, target.rank
        self.rank = rank
        self.workspace = torch.zeros(WORKSPACE_BYTES, dtype=torch.int8, device=dev)
        self.x_norm = torch.empty((target.max_rows, HIDDEN), dtype=torch.bfloat16, device=dev)
        self.y = torch.empty((target.max_rows, HIDDEN), dtype=torch.bfloat16, device=dev)
        if A2A == "window" and VMM == "posix":
            self.recv = vmm.PosixBuffer(target, 8 * BLOCK)
        elif A2A == "window" and VMM == "blocks":
            self.recv = vmm.PosixBlocks(target, BLOCK)
        elif A2A not in ("pull", "uv"):
            self.recv = seams.Symmetric(target, 8 * BLOCK)
        self.xbuf = seams.Symmetric(target, target.max_rows * HIDDEN * 2)
        self.lat = seams.Symmetric(target, target.max_rows * LATENT * 2)
        self.sh = seams.Symmetric(target, target.max_rows * HIDDEN * 2)
        self.flags = {name: seams.Flags(target) for name in ("a2a", "x", "moe")}
        # cw = bf16(score_norm * proj) per layer and aggregation, as SGLang's get_cw caches it
        self.cw = {(i, kind): (w[f"{kind}_res_norm"].float() * w[f"{kind}_res_proj"].float()).to(torch.bfloat16)
                   for i, w in enumerate(target.layers) for kind in ("attn", "mlp")}
        if A2A == "window" and VMM == "blocks":
            size = self.recv.size
            self.send_window = vmm.Window(dev.index, SPAN, [(("handle", self.recv.theirs[p]), 0, size)
                                                            for p in range(8)])
            self.recv_window = vmm.Window(dev.index, SPAN, [(("handle", self.recv.mine[s]), 0, size)
                                                            for s in range(8)])
            self.send = vmm.tensor(self.send_window.base, WINDOW_ELEMENTS, torch.bfloat16, dev.index)
            self.recv_view = vmm.tensor(self.recv_window.base, WINDOW_ELEMENTS, torch.bfloat16, dev.index)
        elif A2A == "window":
            if VMM == "posix":
                peers = [("handle", h) for h in self.recv.handles]
            else:
                peers = self.recv.peers
            self.send_window = vmm.Window(dev.index, SPAN, [(peers[p], rank * BLOCK, BLOCK) for p in range(8)])
            self.recv_window = vmm.Window(dev.index, SPAN, [(peers[rank], s * BLOCK, BLOCK) for s in range(8)])
            self.send = vmm.tensor(self.send_window.base, WINDOW_ELEMENTS, torch.bfloat16, dev.index)
            self.recv_view = vmm.tensor(self.recv_window.base, WINDOW_ELEMENTS, torch.bfloat16, dev.index)
        elif A2A == "uv":
            # head-major records stay local (the owners read only their LSEs); the exchange is the W_UV-projected
            # records (op_mla.run_uvsend: 256 bytes instead of 1056 per record), pulled by each owner's CombGate
            self.send_sym = seams.Symmetric(target, 8 * target.max_rows * HEADS_LOCAL * REC_BYTES)
            self.send = self.send_sym.tensor
            self.uv_sym = seams.Symmetric(target, 96 * target.max_rows * 128 * 2)
            self.w_vc_all = [_gather_vc(target, w) for w in target.layers]
        elif A2A == "pull":
            # every rank's packed send buffer is symmetric: the combine pulls this rank's chunk from each
            self.send_sym = seams.Symmetric(target, 8 * target.max_rows * HEADS_LOCAL * REC_BYTES)
            self.send = self.send_sym.tensor
            self.recv_view = self.send
        else:
            self.send = torch.empty(8 * target.max_rows * HEADS_LOCAL * REC, dtype=torch.bfloat16, device=dev)
            self.recv_view = self.recv.tensor


def _gather_vc(target, w):
    """Every head's W_UV rows [96, 128, 512] (kv_b_proj's V rows: the storage under w_vc's transposed view),
    gathered once from every rank's 12 heads through symmetric memory (K3_A2A=uv: each rank projects its own
    partials of all 96 heads before the exchange)."""
    vc = w["w_vc"].transpose(1, 2).contiguous()                         # [12, 128, 512]
    sym = seams.Symmetric(target, vc.numel() * 2)
    sym.tensor[:vc.numel()].copy_(vc.view(-1))
    torch.cuda.synchronize(target.device)
    torch.distributed.barrier(group=target.cpu_group)
    full = torch.empty((96, 128, 512), dtype=torch.bfloat16, device=target.device)
    for p in range(8):
        full[12 * p:12 * (p + 1)].copy_(sym.handle.get_buffer(p, (12, 128, 512), torch.bfloat16))
    torch.cuda.synchronize(target.device)
    torch.distributed.barrier(group=target.cpu_group)
    return full


def prepare(target):
    mla_op.CP_RANK = target.rank
    state = _State(target)
    _STATE[target.device] = state
    mla_op._scratch(target.device)
    mla_op._gproj_stream(target.device)
    mla_op._side_stream(target.device)
    moe_op._ws(target.device)
    for w in target.layers:
        moe_op.prepare_weights(w)
    for name in ("arrive", "copy", "reduce_x", "reduce_moe") + (("comb_gate",) if A2A == "uv" else ()):
        seams.compiled(name)
    for w in target.layers:
        seams.compiled("aggregate", w["nvb"])
    torch.cuda.synchronize(target.device)
    torch.distributed.barrier(group=target.cpu_group)


def _aggregate(st, i, prefix, bank, w, kind, out):
    norm = w["input_norm" if kind == "attn" else "post_attn_norm"]
    seams.compiled("aggregate", w["nvb"])(seams.ptr(prefix), seams.ptr(bank), seams.ptr(st.cw[(i, kind)]),
                                         seams.ptr(norm), seams.ptr(out), Int32(prefix.shape[0]), seams.stream())
    return out


def run(target, i, h, bank, ctx):
    w = target.layers[i]
    st = _STATE[target.device]
    N = h.shape[0]
    rank = Int32(st.rank)
    x_norm = _aggregate(st, i, h, bank, w, "attn", st.x_norm[:N])

    # the attention, its records stored into their owners' receive buffers
    if A2A == "window":
        mla_op.run_attn(x_norm, w["w_qkv_a"], w["q_a_norm"], w["kv_a_norm"], w["w_q_b"], w["w_kc"], ctx["kv_cache"],
                        ctx["out_cache_loc"], ctx["block_tables"], ctx["seq_lens"], ctx["causal_seqs"],
                        w["max_seq_len"], w["bmm1_scale"], st.workspace, st.send, pstride=SPAN_RECORDS)
        seams.compiled("arrive")(*st.flags["a2a"].args, seams.stream())
    elif A2A == "uv":
        send = st.send[:8 * N * HEADS_LOCAL * REC]
        mla_op.run_attn(x_norm, w["w_qkv_a"], w["q_a_norm"], w["kv_a_norm"], w["w_q_b"], w["w_kc"], ctx["kv_cache"],
                        ctx["out_cache_loc"], ctx["block_tables"], ctx["seq_lens"], ctx["causal_seqs"],
                        w["max_seq_len"], w["bmm1_scale"], st.workspace, send, pstride=12 * N)
        mla_op.run_uvsend(send, st.w_vc_all[i], st.uv_sym.tensor, N)
        seams.compiled("arrive")(*st.flags["a2a"].args, seams.stream())
    elif A2A == "pull":
        send = st.send[:8 * N * HEADS_LOCAL * REC]
        mla_op.run_attn(x_norm, w["w_qkv_a"], w["q_a_norm"], w["kv_a_norm"], w["w_q_b"], w["w_kc"], ctx["kv_cache"],
                        ctx["out_cache_loc"], ctx["block_tables"], ctx["seq_lens"], ctx["causal_seqs"],
                        w["max_seq_len"], w["bmm1_scale"], st.workspace, send, pstride=12 * N)
        seams.compiled("arrive")(*st.flags["a2a"].args, seams.stream())
    else:
        send = st.send[:8 * N * HEADS_LOCAL * REC]
        mla_op.run_attn(x_norm, w["w_qkv_a"], w["q_a_norm"], w["kv_a_norm"], w["w_q_b"], w["w_kc"], ctx["kv_cache"],
                        ctx["out_cache_loc"], ctx["block_tables"], ctx["seq_lens"], ctx["causal_seqs"],
                        w["max_seq_len"], w["bmm1_scale"], st.workspace, send, pstride=12 * N)
        seams.compiled("copy")(Int64(send.data_ptr()), seams.ptr(st.recv.peers_dev, Int64),
                               Int64(COPY_PSTRIDE * REC_BYTES), rank, Int32(N * HEADS_LOCAL * REC_BYTES),
                               *st.flags["a2a"].args, seams.stream())

    # the o_proj partial straight into the symmetric buffer, then x = allreduce + h in place
    x = st.xbuf.tensor[:N * HIDDEN].view(N, HIDDEN)
    if A2A == "uv":
        def comb_gate(g32, xg):
            seams.compiled("comb_gate")(seams.ptr(st.uv_sym.peers_dev, Int64), seams.ptr(st.send_sym.peers_dev, Int64),
                                        Int64(g32.data_ptr()), Int64(xg.data_ptr()), Int32(N), rank, seams.stream())
        mla_op.run_out(st.send, x_norm, w["w_vc"], w["w_g"], w["w_o"], out=x, uv_cb=comb_gate)
    elif A2A == "pull":
        mla_op.run_out(st.send, x_norm, w["w_vc"], w["w_g"], w["w_o"], out=x, peers=st.send_sym.peers_dev)
    else:
        mla_op.run_out(st.recv_view, x_norm, w["w_vc"], w["w_g"], w["w_o"],
                       pstride=SPAN_RECORDS if A2A == "window" else COPY_PSTRIDE, out=x)
    seams.compiled("reduce_x")(Int64(st.xbuf.mc), Int64(h.data_ptr()), Int32(N), rank, *st.flags["x"].args,
                               seams.stream())

    y = _aggregate(st, i, x, bank, w, "mlp", st.y[:N])
    latent = st.lat.tensor[:N * LATENT].view(N, LATENT)
    shared = st.sh.tensor[:N * HIDDEN].view(N, HIDDEN)
    moe_op.run_front(y, w["w_front"], w["e_bias"], w["w13"], w["w13_scale"], w["gemm1_alpha"], w["gemm1_beta"],
                     w["w2"], w["w2_scale"], w["w_shared_down"], w["local_expert_offset"], latent, shared)
    seams.compiled("reduce_moe")(Int64(st.lat.mc), Int64(st.sh.mc), Int64(w["norm_w"].data_ptr()), Int32(N), rank,
                                 *st.flags["moe"].args, seams.stream())
    return moe_op.run_back(latent, shared, x, w["norm_w"], w["w_up"], normalized=True)
