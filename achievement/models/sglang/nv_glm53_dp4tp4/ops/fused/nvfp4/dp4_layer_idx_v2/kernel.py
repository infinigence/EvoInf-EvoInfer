"""GLM-5.3-NVFP4 full-indexer decoder layer at DP4 TP4 (attention TP 1 on this rank's own requests, the MoE TP4 over
every rank's rows), one rank of four, for EAGLE verify batches of bs = 1 .. 32 requests x 6 rows per rank:

    run(target, i, pre, residual, positions, out_cache_loc, seq_lens, block_table) -> (pre_next, residual_next, selection)

The o_proj is split over the ranks at the narrow widths: over its N up to TP_O_MAXM rows per rank (o_in and the
residual all-gathered, this rank's 1536 columns of every row multicast, the seam of all 4 M rows on every rank:
SeamAllL is the MoE input, no gather round), over its K (the heads) within the pairs {0, 1} / {2, 3} up to the
TPK_PLAN widths (OinA2A: each member's half of every o_in row; GemmKS: half of the weight for the pair's 2 M rows, FP32
partials pushed to their owners; KSeamP: the two FP32 partials summed, one BF16 rounding, + the seam + the gather).
"""
from __future__ import annotations

import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch  # noqa: E402

from . import dp4l_comm  # noqa: E402
from .dp4_attn_idx import kernel as attn  # noqa: E402
from .dp4_moe import moe_dp4 as moe  # noqa: E402

HID = 6144
RS_PUSH = int(os.environ.get("RS_PUSH", "1"))   # the MoE's finalize pushes partial rows to their owners (else ld_reduce)
TP_O_MAXM = int(os.environ.get("TP_O_MAXM", "48"))   # rows per rank up to which the o_proj runs tensor-parallel
LAMG = int(os.environ.get("LAMG", "1"))     # the Lamport gather (SeamGatherL) on the data-parallel o_proj path
BLK13 = int(os.environ.get("BLK13", "1"))
LAMRS = int(os.environ.get("LAMRS", "1"))   # the Lamport reduce-scatter (RsSumL; the MoE pushes -0.0 as +0.0)
LAMSA = int(os.environ.get("LAMSA", "1"))   # the TP o_proj path's slices handed to SeamAll Lamport-style (SeamAllL)
OIN_REL_MAXM = int(os.environ.get("OIN_REL_MAXM", "12"))   # TP path up to this M: OinBcast's CTAs release a
                            # cumulative counter, GemmTP(cum) waits for it (no fence + release by GemmTP's first CTA)
PF_E_SMALL = int(os.environ.get("PF_E_SMALL", str(moe.PF_E)))   # the MoE's entry prefetch (PF_E) at 4 M <= 192 rows
TPK_PLAN = [tuple(int(v) for v in e.split(":")) for e in re.split(r"[,/]", os.environ.get("TPK_PLAN", "96:2"))
            if e]


def tpk_group(M):
    return next((G for mx, G in TPK_PLAN if M <= mx), 0) if M <= dp4l_comm.TPK_MAXM else 0


NOFIN = int(os.environ.get("NOFIN", "1"))
ERT_MAXM = int(os.environ.get("ERT_MAXM", "192"))


def ert_on(M):
    return TP_O_MAXM < M <= ERT_MAXM and bool(LAMG and LAMRS and RS_PUSH)
EP_PLAN = [tuple(int(v) for v in e.split(":"))
           for e in re.split(r"[,/]", os.environ.get("EP_PLAN", "48:0/144:8/192:11")) if e]


def ep_rb(M):
    return next((r for mx, r in EP_PLAN if M <= mx), 0) if NOFIN and LAMRS else 0


_ST = {}
_OUT = {}             # M -> (pre_next, residual_next): valid until the next full-indexer layer's call with M rows (fixmem: shared by the layers)


def prepare(target) -> None:
    attn.prepare(target)
    _ST["comm"] = dp4l_comm.Comm(target, float(target.layers[0].eps), lam_sa=bool(LAMSA), oin_rel_maxm=OIN_REL_MAXM)
    # every layer's W13 re-laid out once (its one copy; the tensor's identity recorded: run() never re-makes it)
    _ST["w13b"] = [(lay.mlp.w13.data_ptr(), moe.block_w13(lay.mlp.w13)) if BLK13 else None for lay in target.layers]
    groups = sorted({tpk_group(M) for M in range(TP_O_MAXM + 6, dp4l_comm.TPK_MAXM + 1, 6)} - {0})
    if groups:
        attn.prepare_ks(target, target.rank, groups)
    if NOFIN and LAMRS:
        for r in sorted({ep_rb(M) for M in range(6, dp4l_comm.MAXM + 1, 6)}):
            for g in (False, True):
                _ST["comm"].rsl(g, 512 * r)
        for r in sorted({ep_rb(M) for M in range(6, dp4l_comm.MAXM + 1, 6) if ert_on(M)}):
            _ST["comm"].rsl(True, 512 * r, True)


def _w13b(i, w13):
    ent = _ST["w13b"][i]
    if ent is None:
        return None
    assert ent[0] == w13.data_ptr(), "layer %d's W13 was replaced after prepare (re-run prepare)" % i
    return ent[1]


def begin_forward(target, positions, out_cache_loc, seq_lens, block_table) -> None:
    attn.begin_forward(target, positions, out_cache_loc, seq_lens, block_table)


@torch.inference_mode()
def run(target, i, pre, residual, positions, out_cache_loc, seq_lens, block_table):
    if "comm" not in _ST:
        prepare(target)
    comm = _ST["comm"]
    layer = target.layers[i]
    M = pre.shape[0]
    assert M <= dp4l_comm.MAXM and pre.is_contiguous() and residual.is_contiguous()
    lam = False
    if M <= min(TP_O_MAXM, dp4l_comm.TP_MAXM):
        # small batches: the o_proj tensor-parallel over the four ranks (each streams a quarter of its weight): o_in
        # and the residual rows all-gathered, this rank's 1536 columns of every row multicast to every rank, then
        # every rank computes the seam of all 4 M rows itself (its MoE input, no all-gather round)
        o_in, selection = attn.run(target, i, pre, positions, out_cache_loc, seq_lens, block_table, skip_o=True)
        comm.oin_bcast(o_in, residual, M)
        ctr_addr, f_rel, f_wait, y_mc = comm.tp_args(M)
        attn.o_tp(target, i, comm.rank, M, comm.gathered_oin(M), ctr_addr, f_rel, f_wait, y_mc, lam=bool(LAMSA),
                  cum=comm.oin_rel(M))
        comm.seam_all(layer.norm_post, M)
    elif tpk_group(M) and LAMG:
        # mid batches: the o_proj split over its K within groups of G ranks (OinA2A -> GemmKS -> KSeamP), the seam
        # and the Lamport gather fused into KSeamP
        G = tpk_group(M)
        o_in, selection = attn.run(target, i, pre, positions, out_cache_loc, seq_lens, block_table, skip_o=True)
        comm.oin_a2a(o_in, M, G)
        attn.o_ks(target, i, comm.rank, M, G, comm.gok, comm.hrk.buffer_ptrs, dp4l_comm.TPK_MAXM)
        comm.kseam(residual, layer.norm_post, M, G, xl=ert_on(M))
        lam = True
    else:
        attended, selection = attn.run(target, i, pre, positions, out_cache_loc, seq_lens, block_table)
        lam = bool(LAMG)
        if lam:
            comm.seam_gather_l(attended, residual, layer.norm_post, M, xl=ert_on(M))
        else:
            comm.seam_gather(attended, residual, layer.norm_post, M)
    m = layer.mlp
    nofin = bool(NOFIN and LAMRS and RS_PUSH)
    erb = ep_rb(M) if nofin else 0
    if RS_PUSH:
        moe.run(comm.gathered_l(M) if lam else comm.gathered(M), m.router_w, m.router_bias, m.act_scale_inv, m.w13,
                m.w13_scale, m.w2, m.w2_scale, m.g1_scale_c, m.g1_alphas, m.g2_alphas, m.shared_gate_up,
                m.shared_down, push=comm.push_targets(), lamport=bool(LAMRS), gemm1_blocked=_w13b(i, m.w13),
                pf_e=PF_E_SMALL if 4 * M <= 192 else moe.PF_E, no_fin=nofin, ep_rb=erb,
                early=comm.early_args() if ert_on(M) else None)
    else:
        moe.run(comm.gathered(M), m.router_w, m.router_bias, m.act_scale_inv, m.w13, m.w13_scale, m.w2, m.w2_scale,
                m.g1_scale_c, m.g1_alphas, m.g2_alphas, m.shared_gate_up, m.shared_down, out=comm.partial(M),
                gemm1_blocked=_w13b(i, m.w13))
    out = _OUT.get(M)
    if out is None:
        out = (torch.empty(M, HID, dtype=torch.bfloat16, device=pre.device),
               torch.empty(M, HID, dtype=torch.bfloat16, device=pre.device))
        _OUT[M] = out
    pre_next, res_next = out
    if RS_PUSH:
        if LAMRS:
            comm.rs_sum_l(layer.norm_next, pre_next, res_next, M, lamport_gather=lam,
                          push_col0=512 * erb if nofin else -1, acc=moe.acc_f16_ptr(pre.device) if nofin else 0,
                          ert=ert_on(M))
        else:
            comm.rs_sum(layer.norm_next, pre_next, res_next, M, lamport=lam)
    else:
        comm.rs_seam(layer.norm_next, pre_next, res_next, M)
    return pre_next, res_next, selection
