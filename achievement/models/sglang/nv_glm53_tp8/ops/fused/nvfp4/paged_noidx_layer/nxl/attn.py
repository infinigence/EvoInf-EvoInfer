"""    run(target, i, pre, positions, out_cache_loc, seq_lens, block_table, selection) -> attended [M, 6144] BF16

The chain (every launch PDL-chained; weights stream before each GEMM's griddepcontrol.wait):
    1 gemm_qkv   u = pre @ [q_a | kv_a]^T                       tcgen05 BF16, split-K by red.global.add.f32 into
                 the FP32 u, which latent re-zeroes after reading                           noidx_gemm.Gemm
    2 latent     q latent norm, kv latent norm -> FP8, k RoPE -> FP8, pool rows at out_cache_loc   noidx_simt
    3 gemm_qb    q = q_latent @ q_b^T                           [M, 8 heads x (192 nope | 64 rope)]
    4 gemm_kc    q8[:, h, :512] = fp8(q_nope[:, h] @ w_kc[h])   batched over the 8 heads, FP8 epilogue; its
                 epilogue warps also write q8[:, h, 512:] = fp8(rope(q_rope[:, h])) during the mainloop
    0 ubuild     per request: the union of its rows' selected slots with a row bit mask per slot (the rows of a
                 request share most of their selection); on a side stream forked at the call's start and joined
                 before 6, so it runs beside 1 .. 5 (it reads only the selection, a graph input)
    6 attn       K_b CTAs per request over the union: gather each slot once, FP8 logits for all the request's
                 rows x 8 heads, membership mask, online softmax, P x V -> partials
    7 merge      per (row, head): combine the request's K_b partials -> compressed [M, 8, 512] BF16
    8 gemm_vc    o_in[:, h] = compressed[:, h] @ w_vc[h]        batched over the heads
    9 gemm_o     attended = o_in @ o_proj^T

Nothing depends on the batch's lengths or slots on the host: the plan is chosen by the shapes only (M = pre.shape[0],
B = seq_lens.numel(), n = M / B).
"""
from __future__ import annotations

import os

os.environ.setdefault('CUTE_DSL_ARCH', 'sm_103a')

import cutlass
import torch
from cutlass import BFloat16, Float8E4M3FN, Float32, Int32, Int64

from . import noidx_attn as A
from . import noidx_attn2 as A2
from . import noidx_gemm as G
from . import noidx_prep as PR
from . import noidx_simt as S
from . import attn_split as SPLIT
from . import attn_union as UNI

# attention path per plan: 'chunk' (per row x 128-entry chunk, mma.sync, no dedup: noidx_simt.AttnChunk) or 'ws'
# (per-request union, warp-specialized tcgen05 + TMA gather4: noidx_attn2.AttnUnionWS); 'tc' / 'simt' are older
# union kernels kept for comparison.
# NOIDX_ATTN forces one path for every plan (diagnostics / sweeps only).
ATTN = os.environ.get('NOIDX_ATTN', '')


def attn_path(M, B):
    if ATTN:
        return ATTN
    # the reference runs one KV group per row from M = 75 (ncta = min(.., 148 // M) = 1): there the per-row serial
    # split kernel is slowest and the union path (attn_union.py: the request's union gathered once, the reference's
    # exact single-group numerics) replaces it
    if UNION and M > 74 and M % B == 0 and M // B in (4, 5):
        return 'union'
    return 'split'
A.IKET = os.environ.get('NOIDX_IKET', '') == 'attn'
A2.IKET = os.environ.get('NOIDX_IKET', '') == 'attn2'
S.IKET = os.environ.get('NOIDX_IKET', '') == 'simt'
SKIP_MERGE = os.environ.get('NOIDX_SKIP_MERGE', '') == '1'
G.IKET = os.environ.get('NOIDX_IKET', '') == 'gemm'
QB_KS = int(os.environ.get('NOIDX_QB_KS', '1'))          # gemm_qb split-K (cluster DSMEM reduction when > 1)
QKV_EXACT = os.environ.get('NOIDX_QKV_EXACT', '1') == '1'
FUSED_A_EXACT = os.environ.get('NOIDX_FUSED_A_EXACT', '1') == '1'
QKV_NS = int(os.environ.get('NOIDX_QKV_NS', '0'))         # qkv activation-row split for M > 16 (bit-identical;
#                                                           0 = by M: 3 from M = 96, 2 from M = 48)
ROPE_FUSE = os.environ.get('NOIDX_ROPE_FUSE', '1') == '1'  # query RoPE in gemm_kc's epilogue (else the QRope launch)
KC_LATE = os.environ.get('NOIDX_KC_LATE', '0') == '1'
CH_DIGITS = int(os.environ.get('NOIDX_CH_DIGITS', '1'))   # chunk path: FP8 digits of P (P x V MMAs per digit)
CH_PRE = os.environ.get('NOIDX_CH_PRE', '1') == '1'        # chunk path: selection + rows loaded before the PDL wait
CH_M8DSM = os.environ.get('NOIDX_CH_M8DSM', '1') == '1'    # chunk path: M = 8 as 16-CTA clusters at 2 CTAs / SM
CH_SPIN = os.environ.get('NOIDX_CH_SPIN', '1') == '1'      # chunk path without clusters: spin barrier + parallel merge
OPF = os.environ.get('NOIDX_OPF', '1') == '1'
OPF_MIN = int(os.environ.get('NOIDX_OPF_MIN', '8'))
# q_b / vc split their activation rows over 2 CTAs per weight tile from these widths (noidx_gemm nsplit)
NSPLIT = os.environ.get('NOIDX_NSPLIT', '1') == '1'
NS_QB = int(os.environ.get('NOIDX_NS_QB', '24'))
NS_VC = int(os.environ.get('NOIDX_NS_VC', '48'))
# development sweeps: the row split of q_b / vc from NS_QB / NS_VC rows (default 2), and an M-independent qkv split
NS_QB_N = int(os.environ.get('NOIDX_NS_QB_N', '2'))
NS_VC_N = int(os.environ.get('NOIDX_NS_VC_N', '2'))
WS_BF16 = os.environ.get('NOIDX_WS_BF16', '1') == '1'
# self_pf: a GEMM's idle warp 3 prefetches the post-ring part of its own weight strip into L2 at kernel start (q_b,
# o where vc does not prefetch o_proj, qkv)
SPF_QB = os.environ.get('NOIDX_SPF_QB', '1') == '1'
SPF_O = os.environ.get('NOIDX_SPF_O', '1') == '1'
SPF_QKV = os.environ.get('NOIDX_SPF_QKV', '1') == '1'
QKV_BULK_MIN = int(os.environ.get('NOIDX_QKV_BULK_MIN', '49'))
UPF = os.environ.get('NOIDX_UPF', '0') == '1'              # union path: UnionBuild prefetches every union row into L2
VC_EARLY_MAX = int(os.environ.get('NOIDX_VC_EARLY_MAX', '5'))
O_EARLY_MAX = int(os.environ.get('NOIDX_O_EARLY_MAX', '64'))
QBPF = os.environ.get('NOIDX_QBPF', '0') == '1'            # chunk path: gemm_qb's warp 3 prefetches the selected rows
QBK = os.environ.get('NOIDX_QBK', '0') == '1'
NS_QK = int(os.environ.get('NOIDX_NS_QK', '1000'))
# swap-AB qkv / q_b for 16 < M <= SWAP_MAXM (noidx_gemm swap: the activation rows as the MMA's 64-row A operand, a
# SWAP_N_*-row weight strip as B): n_out / SWAP_N CTAs with SWAP_N instead of 64 weight rows each -- the full-K
# GEMMs are bound by the bytes each SM pulls from L2, so the strip count, not the MMA shape, sets their time
SWAP_MAXM = int(os.environ.get('NOIDX_SWAP_MAXM', '0'))
SWAP_N_QKV = int(os.environ.get('NOIDX_SWAP_N_QKV', '32'))
SWAP_N_QB = int(os.environ.get('NOIDX_SWAP_N_QB', '16'))
# ... and qkv's M <= 16 fused_a emulation (4 ordered K chunks over a cluster) with SWAP_N_SMALL-row weight strips
# (0 = off): 33 strips x 4 chunks = 132 CTAs of 80 rows instead of 21 x 4 of 128
SWAP_N_SMALL = int(os.environ.get('NOIDX_SWAP_N_SMALL', '0'))

QK_MODE = os.environ.get('NOIDX_QK_MODE', '')               # force one gemm_qk mode on every chunk width (sweeps)


def qk_mode(M, B):
    if not QBK or attn_path(M, B) != 'chunk':
        return None
    if QK_MODE:
        return None if QK_MODE == 'off' else QK_MODE
    if M <= 8:
        return 'lnf'
    if M <= 11:
        return 'early5'
    if M <= 14:
        return 'late5'
    return 'late8'

H, HEAD, NOPE, ROPE, LATENT, VDIM = 8, 256, 192, 64, 512, 256
HIDDEN, Q_LORA, KV_LORA = 6144, 2048, 512
U_W = Q_LORA + KV_LORA + ROPE                   # 2624
TOPK = 2048

_STATE = {}
_COMPILED = {}
_PLANS = {}


def _compiled(key, build):
    hit = _COMPILED.get(key)
    if hit is None:
        hit = _COMPILED[key] = build()
    return hit


class _Gemm:
    """A compiled Gemm and its split-K scratch."""

    def __init__(self, dev, n_out, K, cta_n, x_dtype=BFloat16, **kw):
        cfg = G.Gemm(n_out, K, cta_n, **kw)
        key = ('gemm', n_out, K, cta_n, tuple(sorted((k, str(v)) for k, v in kw.items())))
        self.fn = _compiled(key, lambda: G.compile_gemm(cfg, x_dtype))
        self.cfg = cfg
        self.P = torch.empty(cfg.part_elems, dtype=torch.float32, device=dev)
        self.S = torch.zeros(cfg.sem_elems, dtype=torch.int32, device=dev)
        self.cs0 = torch.zeros(1, dtype=torch.float32, device=dev)       # placeholders (read by rope / kv_pf only)
        self.pos0 = torch.zeros(1, dtype=torch.int64, device=dev)
        self.pfs0 = torch.zeros(0, dtype=torch.int32, device=dev)
        self.pfkv0 = torch.zeros(16, dtype=torch.uint8, device=dev)
        self.kn0 = torch.zeros(16, dtype=torch.bfloat16, device=dev)
        self.zb0 = torch.zeros(0, dtype=torch.uint8, device=dev)
        self.push0 = torch.zeros(8, dtype=torch.int64, device=dev)

    def __call__(self, W, X, Y, rows, cs=None, pos=None, pfs=None, pfkv=None, kn=None, loc=None, zb=None, push=None):
        self.fn(W, X, Y, self.P, self.S, self.cs0 if cs is None else cs, self.pos0 if pos is None else pos,
                self.pfs0 if pfs is None else pfs, self.pfkv0 if pfkv is None else pfkv,
                self.kn0 if kn is None else kn, self.pos0 if loc is None else loc, self.zb0 if zb is None else zb,
                self.push0 if push is None else push, rows)


KBMAX = int(os.environ.get('NOIDX_KBMAX', '16'))


def kb_for(B):
    return max(1, min(KBMAX, 148 // B))


class _Plan:
    def __init__(self, target, M, B):
        dev = target.layers[0].qkv.weight.device
        self.M, self.B, self.nb = M, B, 0
        n = self.n = M // B
        assert n * B == M
        kb = self.kb = kb_for(B)
        cta_n = max(16, (M + 15) // 16 * 16)
        self.qk_mode = mode = qk_mode(M, B)
        self.qk_on = mode is not None
        self.lnf = mode == 'lnf'
        if QKV_EXACT and 16 < M <= SWAP_MAXM:
            # full K per output element as below (bit-identical), the rows as the MMA's A operand
            self.qkv = _Gemm(dev, U_W, HIDDEN, SWAP_N_QKV, cta_m=64, ksplit=1, nsplit=(M + 63) // 64,
                             out_dtype=Float32, self_pf=SPF_QKV, swap=True)
        elif QKV_EXACT and M > 16:
            qkv_ns = QKV_NS if QKV_NS > 0 else (3 if M >= 96 else (2 if M >= 48 else 1))
            qkv_n = max(16, ((M + qkv_ns - 1) // qkv_ns + 15) // 16 * 16)
            self.qkv = _Gemm(dev, U_W, HIDDEN, qkv_n, cta_m=64, ksplit=1, nsplit=qkv_ns, out_dtype=Float32,
                             self_pf=SPF_QKV)
        elif QKV_EXACT and FUSED_A_EXACT and SWAP_N_SMALL > 0:
            # the fused_a emulation below with the rows as the MMA's A operand (the same K chunks and sum order)
            self.qkv = _Gemm(dev, U_W, HIDDEN, SWAP_N_SMALL, cta_m=64, ksplit=4, dsm=True, out_dtype=Float32,
                             self_pf=SPF_QKV, swap=True)
        elif QKV_EXACT and FUSED_A_EXACT:
            # the reference's dsv3_fused_a_gemm (M <= 16): K in 4 contiguous chunks, summed ((p0 + p1) + p2) + p3
            self.qkv = _Gemm(dev, U_W, HIDDEN, cta_n, cta_m=128, ksplit=4, dsm=True, out_dtype=Float32,
                             self_pf=SPF_QKV)
        else:
            self.qkv = _Gemm(dev, U_W, HIDDEN, cta_n, cta_m=128, ksplit=6, out_dtype=Float32, self_pf=SPF_QKV,
                             red_bulk=M >= QKV_BULK_MIN)
        qb_ks = QB_KS
        self.qb_pf = QBPF and attn_path(M, B) == 'chunk'
        if self.qk_on:
            qk_ns = 2 if M >= NS_QK else 1
            qk_n = max(16, ((M + qk_ns - 1) // qk_ns + 15) // 16 * 16)
            lnkw = dict(lnq=True, x_row=U_W, eps=_STATE['eps'], x_dtype=Float32) if self.lnf else {}
            qk_st = None if mode == 'late8' else (5 if qk_n <= 16 else 4) - (1 if self.lnf else 0)
            self.qk = _Gemm(dev, H * S.KV_ROW, Q_LORA, qk_n, cta_m=64, out_dtype=Float8E4M3FN, qrope=True,
                            nsplit=qk_ns, self_pf=SPF_QB, early_trigger=mode in ('lnf', 'early5'), stages=qk_st,
                            **lnkw)
        else:
            qb_ns = NS_QB_N if (NSPLIT and M >= NS_QB) else 1
            qb_n = max(16, ((M + qb_ns - 1) // qb_ns + 15) // 16 * 16)
            if QKV_EXACT and FUSED_A_EXACT and M <= 16:
                qb_ks = 4                                      # the reference's fused_a GEMM at M <= 16 (see qkv)
            # late_trigger with split-K: a CTA's few k-tiles fit its stage ring, so the weight loop alone would let
            # it trigger before its PDL wait -- the attention's pre-wait gather of this call's own pool rows relies
            # on q_b triggering only after LatentNorms (their writer) completed
            if qb_ks == 1 and not self.qb_pf and 16 < M <= SWAP_MAXM:
                # swap-AB (see qkv): its 16 k-tiles still exceed the stage ring, so the PDL trigger after the weight
                # loop still waits for LatentNorms (the attention's pre-wait gathers rely on it)
                self.qb = _Gemm(dev, H * HEAD, Q_LORA, SWAP_N_QB, cta_m=64, nsplit=(M + 63) // 64, self_pf=SPF_QB,
                                swap=True)
            else:
                self.qb = _Gemm(dev, H * HEAD, Q_LORA, qb_n, cta_m=64, ksplit=qb_ks, dsm=qb_ks > 1, kv_pf=self.qb_pf,
                                nsplit=qb_ns, self_pf=SPF_QB, late_trigger=qb_ks > 1)
            self.kc = _Gemm(dev, LATENT, NOPE, cta_n, batch=H, cta_m=64, cta_k=64, x_row=H * HEAD, x_batch=HEAD,
                            y_row=H * S.KV_ROW, y_batch=S.KV_ROW, out_dtype=Float8E4M3FN, rope=ROPE_FUSE,
                            late_trigger=KC_LATE and attn_path(M, B) == 'chunk' and M <= 7)
        vc_ns = NS_VC_N if (NSPLIT and M >= NS_VC) else 1
        vc_n = max(16, ((M + vc_ns - 1) // vc_ns + 15) // 16 * 16)
        vc_early = M <= VC_EARLY_MAX
        self.vc = _Gemm(dev, VDIM, LATENT, vc_n, batch=H, cta_m=64, ksplit=1, x_row=H * LATENT, x_batch=LATENT,
                        y_row=H * VDIM, y_batch=VDIM, w_pf=OPF and M >= OPF_MIN, nsplit=vc_ns, zero_buf=self.lnf,
                        early_trigger=vc_early)
        self.opf = OPF and M >= OPF_MIN
        self.o_push = PUSH_RANK >= 0 and (M >= PUSH_MIN_M or PUSH1)
        self.o = _Gemm(dev, HIDDEN, H * VDIM, cta_n, cta_m=64, ksplit=1, self_pf=SPF_O and not self.opf,
                       early_trigger=M <= O_EARLY_MAX, push_rank=PUSH_RANK if self.o_push else -1,
                       push_mc=self.o_push and M < PUSH_MIN_M)
        st = _STATE
        self.latent, self.qrope = st['latent'], st['qrope']
        eff = S.fake_flat
        self.attn_kind = kind = attn_path(M, B)
        # this call's own pool rows can still be in flight when the attention launches (gemm_qk writes them under LNF;
        # with QK_EARLY it fires launch_dependents at its start, LatentNorms' writes possibly still running): the
        # attention's pre-wait gathers then re-load / defer the request's own verify slots
        own = mode in ('lnf', 'early5')
        if kind == 'union':
            ukb = kb
            self.u_map = _compiled(('u_map', n), lambda: S.compile_obj(
                UNI.UnionMap(n), eff(Int32), eff(Int64, align=8), eff(Int32), eff(Int32), eff(Int32), Int32(1)))
            self.u_qk = _compiled(('u_qk', n, ukb), lambda: S.compile_obj(
                UNI.UnionQK(n, ukb), eff(Float8E4M3FN), eff(Int32), eff(Int32), eff(Int32), eff(Float32), Int32(1)))
            self.u_coef = _compiled(('u_coef', n), lambda: S.compile_obj(
                UNI.RowCoef(n, st['scale']), eff(Float32), eff(Int32), eff(Int64, align=8), eff(Float32),
                eff(Float32), Int32(1)))
            self.u_pv = _compiled(('u_pv', n, ukb, UNION_DIGITS), lambda: S.compile_obj(
                UNI.UnionPV(n, ukb, digits=UNION_DIGITS), eff(Int32), eff(Int32), eff(Int32), eff(Float32),
                eff(Float32), eff(Float32), eff(Int32), eff(BFloat16), Int32(1)))
            ucap = UNI.union_cap(n)
            q = n * H
            self.u_keys = torch.zeros(B * ucap + 2 * TOPK, dtype=torch.int32, device=dev)
            self.u_cnt = torch.zeros(B, dtype=torch.int32, device=dev)
            self.u_umap = torch.zeros(M * TOPK, dtype=torch.int32, device=dev)
            self.u_L = torch.zeros(B * q * ucap, dtype=torch.float32, device=dev)
            self.u_C = torch.zeros(B * q * ucap, dtype=torch.float32, device=dev)       # zero at rest
            self.u_l = torch.zeros(M * H, dtype=torch.float32, device=dev)
            self.u_part = torch.zeros(B * ukb * q * LATENT, dtype=torch.float32, device=dev)
            self.u_pcnt = torch.zeros(B, dtype=torch.int32, device=dev)
        if kind == 'split':
            # partials / stats for up to 8 KV groups per row (bf16 O / 448, (m, l)), the per-row merge counters
            self.split_part = torch.empty(M * 8 * H * LATENT, dtype=torch.bfloat16, device=dev)
            self.split_stats = torch.empty(M * 8 * H * 2, dtype=torch.float32, device=dev)
            self.split_cnt = torch.zeros(M, dtype=torch.int32, device=dev)
        if kind not in ('chunk', 'split', 'union'):
            self.ubuild = _compiled(('ubuild', n, UPF), lambda: S.compile_obj(
                S.UnionBuild(n, l2pf=UPF), eff(Int32), eff(cutlass.Uint8), eff(Int32), eff(Int32), eff(Int32),
                Int32(1)))
        if kind == 'chunk':
            if M <= 7:
                mb, dsm = 0, True                              # <= 7 clusters: co-resident at 1 CTA / SM
            elif M * 16 <= 148 and not CH_M8DSM:
                mb, dsm = 0, False
            elif M <= 14:
                mb, dsm = 2, True                              # <= 14 clusters at 2 CTAs / SM
            else:
                mb, dsm = 2, False
            # without clusters: the row's CTAs meet at a spin barrier and merge in parallel when the whole grid is
            # co-resident (rows x 16 CTAs within 148 SMs x CTAs per SM -- 2 at the 64-register cap), else the
            # last-arriving CTA merges its row alone (any grid size: n = 1 batches reach M = 20 here)
            spin = CH_SPIN and not dsm and M * 16 <= 148 * (2 if mb == 2 else 1)
            own_n = n if own else 0
            ch = S.AttnChunk(H, TOPK, st['scale'], min_blocks=mb, dsm=dsm, digits=CH_DIGITS, pregather=CH_PRE,
                             spin=spin, own_n=own_n)
            self.nb = ch.nb
            self.attn = _compiled(('attn_chunk', mb, dsm, CH_DIGITS, CH_PRE, spin, own_n), lambda: S.compile_obj(
                ch, eff(Float8E4M3FN), eff(Int32), eff(Int32), eff(Float32), eff(Float32), eff(Int32), eff(BFloat16),
                eff(Int64, align=8), Int32(1)))
            self.merge = None                                  # fused into AttnChunk (last-arriver merge)
        elif kind in ('split', 'union'):
            self.attn = None                                   # split_fn(ncta): compiled in prepare for every ncta
            self.merge = None
        elif kind == 'ws':
            part_ty = BFloat16 if WS_BF16 else Float32
            self.attn = _compiled(('attn_union_ws', n, kb, WS_BF16, own), lambda: S.compile_obj(
                A2.AttnUnionWS(n, kb, H, st['scale'], S.union_cap(n), own=own), eff(Float8E4M3FN), eff(cutlass.Uint8),
                Int32(1), eff(Int32), eff(Int32), eff(part_ty), eff(Float32), eff(Int32), eff(BFloat16),
                eff(Int64, align=8), Int32(1)))
        elif ATTN == 'tc':
            self.attn = _compiled(('attn_union_tc', n, kb), lambda: S.compile_obj(
                A.AttnUnionTC(n, kb, H, st['scale'], S.union_cap(n)), eff(Float8E4M3FN), eff(Int32), eff(Int32),
                eff(Int32), eff(Float32), eff(Float32), Int32(1)))
        else:
            self.attn = _compiled(('attn_union', n, kb), lambda: S.compile_obj(
                S.AttnUnion(n, kb, H, st['scale']), eff(Float8E4M3FN), eff(Int32), eff(Int32), eff(Int32), eff(Int32),
                eff(Float32), eff(Float32), Int32(1)))
        if kind in ('tc', 'simt') and ATTN in ('tc', 'simt'):
            self.merge = _compiled(('union_merge', n, kb), lambda: S.compile_obj(
                S.UnionMerge(n, kb, H), eff(Float32), eff(Float32), eff(BFloat16), Int32(1)))
        elif kind == 'ws':
            self.merge = None                                  # fused into AttnUnionWS (request barrier + merge)
        cap = S.union_cap(n)
        pad = 2 * (S.union_cap(n) // kb + 256)            # AttnUnion's slice staging may read past the last request
        self.ukeys = torch.zeros(B * cap + pad, dtype=torch.int32, device=dev)
        self.umask = torch.zeros(B * cap + pad, dtype=torch.int32, device=dev)
        self.ucnt = torch.zeros(B, dtype=torch.int32, device=dev)
        self.cnt = torch.zeros(2 * M, dtype=torch.int32, device=dev)     # fused-merge counters, zero at rest
        self.side = torch.cuda.Stream(device=dev)
        self.ev_fork, self.ev_join = torch.cuda.Event(), torch.cuda.Event()
        bf, f32 = torch.bfloat16, torch.float32
        self.u = torch.zeros(M * U_W, dtype=f32, device=dev)  # zero at rest (LatentNorms / gemm_vc re-zero it)
        self.ql = torch.empty(M * Q_LORA, dtype=bf, device=dev)
        self.q = torch.empty(M * H * HEAD, dtype=bf, device=dev)
        self.q8 = torch.empty(M * H * S.KV_ROW, dtype=torch.float8_e4m3fn, device=dev)
        parts = M * self.nb if kind == 'chunk' else (1 if kind in ('split', 'union') else B * kb * n)
        self.part = torch.empty(parts * H * LATENT, dtype=(bf if (kind == 'ws' and WS_BF16) else f32), device=dev)
        self.stats = torch.empty(parts * H * 2, dtype=f32, device=dev)
        self.comp = torch.empty(M * H * LATENT, dtype=bf, device=dev)
        self.o_in = torch.empty(M * H * VDIM, dtype=bf, device=dev)
        self.out = [torch.empty(M, HIDDEN, dtype=bf, device=dev) for _ in target.layers]


def prepare(target) -> None:
    eps, scale = float(target.eps), float(target.softmax_scale)
    ff = S.fake_flat
    st = _STATE
    st['eps'] = eps
    st['latent'] = S.compile_obj(S.LatentNorms(eps), ff(Float32), ff(BFloat16), ff(BFloat16), ff(Float32),
                                 ff(Int64, align=8), ff(Int64, align=8), ff(BFloat16), ff(Int32), Int32(1))
    st['qrope'] = S.compile_obj(S.QRope(), ff(BFloat16), ff(Float32), ff(Int64, align=8), ff(Float8E4M3FN),
                                Int32(1))
    st['scale'] = scale
    st['weights'] = []
    fold = S.compile_obj(PR.FoldQK(qnorm=False), ff(BFloat16), ff(BFloat16), ff(BFloat16), ff(BFloat16)) if QBK else None
    foldn = S.compile_obj(PR.FoldQK(qnorm=True), ff(BFloat16), ff(BFloat16), ff(BFloat16), ff(BFloat16)) if QBK else None
    for layer in target.layers:
        st['weights'].append(dict(
            qkv=layer.qkv.weight.reshape(-1), qb=layer.q_b.weight.reshape(-1),
            kc=layer.w_kc.transpose(1, 2).reshape(-1),        # [H, 512, 192]: contiguous already (K-major storage)
            vc=layer.w_vc.transpose(1, 2).reshape(-1),        # [H, 256, 512]: contiguous already
            o=layer.o_proj.weight.reshape(-1), qn=layer.q_norm.reshape(-1), kn=layer.k_norm.reshape(-1)))
        w = st['weights'][-1]
        if MOE_L2 > 0:
            w['moe_l2'] = moe_l2_table(layer.mlp, layer.qkv.weight.device)
        assert w['kc'].data_ptr() == layer.w_kc.data_ptr()
        assert w['vc'].data_ptr() == layer.w_vc.data_ptr()
        if QBK:
            # W_qk [H * 576, 2048]: w_kc absorbed into Q-B's nope rows, the rope rows copied (weights only, once)
            w['qk'] = torch.empty(H * S.KV_ROW * Q_LORA, dtype=torch.bfloat16, device=w['qb'].device)
            fold(w['qb'], w['kc'], w['qn'], w['qk'])
            w['qkn'] = torch.empty(H * S.KV_ROW * Q_LORA, dtype=torch.bfloat16, device=w['qb'].device)
            foldn(w['qb'], w['kc'], w['qn'], w['qkn'])               # q_norm folded in too (the lnf mode)
    torch.cuda.synchronize()
    st['cs'] = target.cos_sin.reshape(-1)
    st['no_l2'] = torch.zeros(0, dtype=torch.int64, device=target.layers[0].qkv.weight.device)
    st['sms'] = torch.cuda.get_device_properties(target.layers[0].qkv.weight.device).multi_processor_count
    for ncta in range(1, 9):
        split_fn(ncta)
    for B, n in PREPARE_SHAPES:
        _plan(target, B * n, B)
    torch.cuda.synchronize()


# (requests, rows per request) of the plans prepare() builds: verify at k = 3 / 4 (n = 4 / 5) for the execution batch
# sizes of the paged route (up to 24 requests); a shape outside this set is still built on first use (outside capture)
PREPARE_SHAPES = tuple((B, n) for n in (4, 5) for B in (1, 4, 8, 10, 12, 16, 20, 24))
if os.environ.get('NXL_SHAPES'):          # development runs only: e.g. NXL_SHAPES=1x4,1x5
    PREPARE_SHAPES = tuple(tuple(int(v) for v in s.split('x')) for s in os.environ['NXL_SHAPES'].split(','))


TMEM3 = tuple(int(v) for v in os.environ.get('NXL_TMEM3', '1,2,3,4,5,6,7').split(',') if v)
# the three-stage attention's MMA warp L2-prefetches the layer's MoE weights the MoE streams first (MOE_L2 = 1: default
# priority, 2: evict_last, 0: off) from MOE_L2_MIN rows: W13 tiles [0, MOE_L2_TILES) of experts [0, MOE_L2_EXPERTS) and
# their scales, in 64 KB bulk prefetches (input-independent addresses, fixed per layer)
MOE_L2 = int(os.environ.get('NXL_MOE_L2', '0'))
MOE_L2_MIN = int(os.environ.get('NXL_MOE_L2_MIN', '40'))
MOE_L2_EXPERTS = int(os.environ.get('NXL_MOE_L2_EXPERTS', '128'))
MOE_L2_TILES = int(os.environ.get('NXL_MOE_L2_TILES', '1'))


def moe_l2_table(mlp, dev):
    """int64 (address, bytes) pairs for AttnTmem3's l2pf: W13 tile t (rows 128 t .. 128 t + 127, contiguous) of each
    expert, then its scales (the (expert, tile) block of 24 k-tiles x 2 KB, contiguous)."""
    E, rows13, row13 = mlp.w13.shape
    assert mlp.w13.is_contiguous() and mlp.w13_scale.is_contiguous() and rows13 == 512 and row13 == HIDDEN // 2
    piece, out = 65536, []
    for e in range(min(E, MOE_L2_EXPERTS)):
        for t in range(MOE_L2_TILES):
            base = mlp.w13.data_ptr() + (e * rows13 + t * 128) * row13
            out += [(base + o, piece) for o in range(0, 128 * row13, piece)]
            out.append((mlp.w13_scale.data_ptr() + (e * 4 + t) * 24 * 2048, 24 * 2048))
    return torch.tensor(out, dtype=torch.int64, device=dev).reshape(-1)


def split_fn(ncta):
    """Reference-ordered attention with a TMA/TMEM pipeline and ordered KV-group reduction."""
    eff = S.fake_flat
    if ncta in TMEM3:
        from .attn_tmem3 import AttnTmem3
        configuration = AttnTmem3(H, _STATE['scale'], ncta, producer_warps=8, l2pf=MOE_L2)
        return _compiled(('attn_split3', ncta, MOE_L2), lambda: S.compile_obj(
            configuration, eff(Float8E4M3FN), eff(Int32), eff(Int32), eff(Int64, align=8), eff(BFloat16),
            eff(Float32), eff(Int32), eff(BFloat16), eff(Int64, align=8), Int32(1)))
    elif ncta == 1:
        from .attn_tmem import AttnTmem
        configuration = AttnTmem(H, _STATE['scale'], ncta, producer_warps=8)
    else:
        from .attn_groups import AttnGroupsTmem
        configuration = AttnGroupsTmem(H, _STATE['scale'], ncta, producer_warps=8)
    return _compiled(('attn_split', ncta, SPLIT_BALANCED), lambda: S.compile_obj(
        configuration, eff(Float8E4M3FN), eff(Int32), eff(Int32),
        eff(Int64, align=8), eff(BFloat16), eff(Float32), eff(Int32), eff(BFloat16), Int32(1)))


# the union attention for the single-group (M > 74) calls; UNION_DIGITS: E4M3 digits of its PV coefficients
UNION = os.environ.get('NXL_UNION', '0') == '1'
UNION_DIGITS = int(os.environ.get('NXL_UNION_DIGITS', '3'))

# the seam push (kernel.prepare): this rank, and the smallest M of the two-shot seam (gemm_o pushes from there)
PUSH_RANK = -1
PUSH_MIN_M = 16
PUSH1 = False             # gemm_o pushes below PUSH_MIN_M too, by multicast into the one-shot seam (kernel.PUSH1)

# the reference's tile split over a row's KV groups: contiguous ceil(nt / ncta)-tile groups (False) or balanced
SPLIT_BALANCED = os.environ.get('NOIDX_SPLIT_BALANCED', '0') == '1'


def _plan(target, M, B):
    plan = _PLANS.get((M, B))
    if plan is None:
        plan = _PLANS[(M, B)] = _Plan(target, M, B)
    return plan


@torch.inference_mode()
def run(target, i, pre, positions, out_cache_loc, seq_lens, block_table, selection, out=None, push=None):
    if not _STATE:
        prepare(target)
    M, B = pre.shape[0], seq_lens.shape[0]
    P = _plan(target, M, B)
    W = _STATE['weights'][i]
    cs = _STATE['cs']
    kv32 = target.layers[i].kv.view(-1).view(torch.int32)
    assert target.layers[i].kv.shape[0] < (1 << S.UnionBuild.KEY_BITS), 'pool slots must fit the packed hash key'
    sel = selection.reshape(-1)
    cur = torch.cuda.current_stream()
    union = P.attn_kind not in ('chunk', 'split', 'union')
    if P.attn_kind == 'union':
        # the request unions + per-entry union indices on a side stream, beside the projections (graph inputs only)
        P.ev_fork.record(cur)
        P.side.wait_event(P.ev_fork)
        with torch.cuda.stream(P.side):
            P.u_map(sel, positions, P.u_keys, P.u_cnt, P.u_umap, B)
        P.ev_join.record(P.side)
    if union:
        P.ev_fork.record(cur)
        P.side.wait_event(P.ev_fork)
        with torch.cuda.stream(P.side):
            P.ubuild(sel, target.layers[i].kv.view(-1), P.ukeys, P.umask, P.ucnt, B)
        P.ev_join.record(P.side)
    P.qkv(W['qkv'], pre.reshape(-1), P.u, M)
    if P.lnf:
        P.qk(W['qkn'], P.u, P.q8, M, cs, positions, pfkv=target.layers[i].kv.view(-1), kn=W['kn'], loc=out_cache_loc)
    elif P.qk_on:
        P.latent(P.u, W['qn'], W['kn'], cs, positions, out_cache_loc, P.ql, kv32, M)
        P.qk(W['qk'], P.ql, P.q8, M, cs, positions)
    else:
        P.latent(P.u, W['qn'], W['kn'], cs, positions, out_cache_loc, P.ql, kv32, M)
        if P.qb_pf:
            P.qb(W['qb'], P.ql, P.q, M, pfs=sel, pfkv=target.layers[i].kv.view(-1))
        else:
            P.qb(W['qb'], P.ql, P.q, M)
        P.kc(W['kc'], P.q, P.q8, M, cs, positions)
        if not ROPE_FUSE:
            P.qrope(P.q, cs, positions, P.q8, M)
    if union:
        cur.wait_event(P.ev_join)
    if P.attn_kind == 'union':
        cur.wait_event(P.ev_join)
        P.u_qk(P.q8, kv32, P.u_keys, P.u_cnt, P.u_L, B)
        P.u_coef(P.u_L, P.u_umap, positions, P.u_C, P.u_l, M)
        P.u_pv(kv32, P.u_keys, P.u_cnt, P.u_C, P.u_l, P.u_part, P.u_pcnt, P.comp, B)
    elif P.attn_kind == 'split':
        ncta = SPLIT.split_ctas(M, block_table.shape[1], _STATE['sms'])
        if ncta in TMEM3:
            pft = W['moe_l2'] if (MOE_L2 > 0 and M >= MOE_L2_MIN) else _STATE['no_l2']
            split_fn(ncta)(P.q8, kv32, sel, positions, P.split_part, P.split_stats, P.split_cnt, P.comp, pft, M)
        else:
            split_fn(ncta)(P.q8, kv32, sel, positions, P.split_part, P.split_stats, P.split_cnt, P.comp, M)
    elif P.attn_kind == 'chunk':
        P.attn(P.q8, kv32, sel, P.part, P.stats, P.cnt, P.comp, out_cache_loc, M)
    elif P.attn_kind == 'ws':
        kv = target.layers[i].kv
        P.attn(P.q8, kv.view(-1), kv.shape[0], P.ukeys, P.ucnt, P.part, P.stats, P.cnt, P.comp, out_cache_loc, B)
    elif P.attn_kind == 'tc':
        P.attn(P.q8, kv32, P.ukeys, P.ucnt, P.part, P.stats, B)
    else:
        P.attn(P.q8, kv32, P.ukeys, P.umask, P.ucnt, P.part, P.stats, B)
    if P.merge is not None and not SKIP_MERGE:             # SKIP_MERGE: diagnostic only (timing; wrong output)
        P.merge(P.part, P.stats, P.comp, M)
    zb = P.u.view(torch.uint8) if P.lnf else None
    if P.opf:
        P.vc(W['vc'], P.comp, P.o_in, M, pfkv=W['o'].view(torch.uint8), zb=zb)
    else:
        P.vc(W['vc'], P.comp, P.o_in, M, zb=zb)
    if out is None:
        out = P.out[i]
    P.o(W['o'], P.o_in, out.view(-1), M, push=push if P.o_push else None)
    return out
