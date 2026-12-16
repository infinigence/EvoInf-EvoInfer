"""    run(target, i, pre, residual, positions, out_cache_loc, seq_lens, block_table, selection) -> (pre_next, residual_next)

The o_proj is split over the four ranks at the narrow widths: over its N up to TP_MAX_M rows per rank (comm_tp: o_in
all-gathered, a quarter of the weight's rows for all 4 M rows, the seam of all 4 M rows on every rank = the MoE input),
over its K (the heads) up to TPK_MAX_M within groups of G ranks (comm_tpk: a 1 / G slice of each o_in row to each
group peer, 1 / G of the weight for the group's G M rows, the partials reduce-scattered by a Lamport push into the
seam + gather above): G = 4 at bs9-10, the pairs {0, 1} / {2, 3} at bs11-16.

Symmetric memory (torch _SymmetricMemory over target.group_name, rendezvous in prepare): GL (two buffers alternating
per call, 4 x 192 rows each), P (4 x 192 rows), the Lamport receive buffer R (4 x 192 rows), DEC (two sets of 4 x 192
rows x 8 words), the flag words. Nothing depends on the batch's lengths on the host: the plan is chosen by M only (and
the GL / DEC / XL phase by a device word toggled once per executed layer).
"""
from __future__ import annotations

import os
import sys

os.environ.setdefault('CUTE_DSL_ARCH', 'sm_103a')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch  # noqa: E402
from cutlass import Float32  # noqa: E402

from . import comm2 as CM  # noqa: E402  (flag words, the large-M reduce-scatter's counters)
from . import comm6 as LAM  # noqa: E402  (the Lamport sentinel, R's slot count)
from . import comm9 as LG  # noqa: E402
from . import comm_tp as TP  # noqa: E402
from . import comm_tpk as TPK  # noqa: E402
LAMPORT_MAX_M = int(os.environ.get('DP4_LAMPORT_MAX_M', '192'))
# the o_proj tensor-parallel over the four ranks up to this many rows per rank (comm_tp: each rank streams a quarter
# of the 201 MB weight for all 4 M rows; o_in and the residual all-gathered, the slices multicast, the seam of all
# 4 M rows on every rank -- the MoE input without an all-gather round); its split-K
TP_MAX_M = int(os.environ.get('DP4_TP_MAX_M', '48'))
TP_KS = int(os.environ.get('DP4_TP_KS', '12'))
TP_RES_EARLY = os.environ.get('DP4_TP_RES_EARLY', '1') == '1'
TPK_PLAN = [tuple(int(v) for v in e.split(':')) for e in os.environ.get('DP4_TPK_PLAN', '60:4,96:2').split(',')
            if e]
TPK_MAX_M = max([mx for mx, _ in TPK_PLAN] or [0])
TPK_KS = int(os.environ.get('DP4_TPK_KS', '3'))
NOFIN = os.environ.get('DP4_NOFIN', '1') == '1'
EP_PLAN = [tuple(int(v) for v in e.split(':')) for e in os.environ.get('DP4_EP_PLAN', '48:2,162:2,192:4').split(',')
           if e] if NOFIN else []
EARLY_RT = os.environ.get('DP4_EARLY_RT', '1') == '1'
# 'lo-hi,...': the rows-per-rank ranges (inclusive) routed early
EARLY_RT_PLAN = [tuple(int(v) for v in e.split('-')) for e in os.environ.get('DP4_EARLY_RT_PLAN', '54-192').split(',')
                 if e]


def ep_groups(M):
    return next((ng for mx, ng in EP_PLAN if M <= mx), 1)


def early_rt(M):
    return EARLY_RT and M > TP_MAX_M and any(lo <= M <= hi for lo, hi in EARLY_RT_PLAN)

from .dp4_attn_noidx import kernel as ATT  # noqa: E402
from .dp4_attn_noidx import dp4_gemm2 as G2  # noqa: E402
from .dp4_moe import moe_dp4 as MOE  # noqa: E402


def ep_col0(ng):
    """The early push's columns: the first ng - 1 row-block groups (the reduce-scatter pushes the rest)."""
    return (ng - 1) * (MOE.N_RB // ng) * 128 * MOE.T_TILES

HID = 6144
MAX_ROWS = 6 * 32                       # rows per rank: 32 requests x 6
_S = {}


def tpk_group(M):
    return next((G for mx, G in TPK_PLAN if M <= mx), 0)


def _symm(numel, dtype, target):
    from torch._C._distributed_c10d import _SymmetricMemory
    t = _SymmetricMemory.empty_strided_p2p((numel,), [1], dtype, target.device, target.group_name)
    h = _SymmetricMemory.rendezvous(t)
    assert h.multicast_ptr != 0, 'NVLS multicast is required'
    return t, h


def prepare(target) -> None:
    dev = target.device
    world, rank = target.world, target.rank
    assert world == 4
    with torch.inference_mode():
        ATT.prepare(target)
        # Two sentinel-filled gather slots alternate on every executed layer. LatentNorms toggles the device
        # phase; capture never freezes it. Call k's slot is reused at k + 2 only after the intervening exchange
        # observed this rank past its k-th reduce-scatter/refill. This also covers repeated odd-length graphs.
        gln = world * MAX_ROWS * HID
        gl, hgl = _symm(2 * gln, torch.bfloat16, target)
        gl.view(torch.int16).fill_(LAM.SENTINEL)
        p, hp = _symm(world * MAX_ROWS * HID, torch.bfloat16, target)
        fl, hf = _symm(CM.FLAG_WORDS, torch.int32, target)
        fl.zero_()
        # the Lamport reduce-scatter's receive buffer R [4 sources][MAX_ROWS][HID], every element -0.0 at rest
        r, hr = _symm(world * LAM.MAX_ROWS * HID, torch.bfloat16, target)
        r.view(torch.int16).fill_(LAM.SENTINEL)
        st = torch.zeros(CM.ST_WORDS, dtype=torch.int32, device=dev)
        _S.update(gl=gl, hgl=hgl, gl_mc=hgl.multicast_ptr, gln=gln,
                  call_phase=ATT._STATE['epoch'].data_ptr() + 4, r=r, hr=hr, r_ptrs=list(hr.buffer_ptrs),
                  p=p, hp=hp, fl=fl, hf=hf, st=st, rank=rank, world=world, p_mc=hp.multicast_ptr,
                  fl_mc=hf.multicast_ptr, fl_ptr=fl.data_ptr(), st_ptr=st.data_ptr(), eps=float(target.eps))
        if TP_MAX_M > 0:
            # the tensor-parallel o_proj path's Lamport buffers (all -0.0 at rest): the gathered o_in GO, residual
            # GRES and attention output ATT; the local split-K sum Y32 (zero at rest) and MoE input XT
            tpr = world * TP_MAX_M
            go, hgo = _symm(tpr * TP.OIN, torch.bfloat16, target)
            gres, hgres = _symm(tpr * HID, torch.bfloat16, target)
            att, hatt = _symm(tpr * HID, torch.bfloat16, target)
            for t in (go, gres, att):
                t.view(torch.int16).fill_(LAM.SENTINEL)
            _S.update(go=go, hgo=hgo, gres=gres, hgres=hgres, att=att, hatt=hatt, go_mc=hgo.multicast_ptr,
                      gres_mc=hgres.multicast_ptr, att_mc=hatt.multicast_ptr,
                      y32=torch.zeros(tpr * TP.TP_COLS, dtype=torch.float32, device=dev),
                      xt=torch.empty(tpr * HID, dtype=torch.bfloat16, device=dev))
            _S['obc'] = TP.compile_oin_bcast(TP_RES_EARLY)
            _S['tps'] = TP.compile_tp_seam()
            _S['rs_lt'] = {1: TP.compile_reduce_seam_lt(NOFIN)}
            for ng in sorted({ep_groups(mm) for mm in range(6, TP_MAX_M + 1, 6)} - {1}):
                _S['rs_lt'][ng] = TP.compile_reduce_seam_lt(True, ep_col0(ng))
            # one TP GEMM per activation bucket (compiled before any capture) and this rank's slice of every layer's
            # o_proj weight: rows [1536 r, 1536 r + 1536), contiguous in the row-major and the blocked layouts alike
            _S['tpg'] = {}
            for mm in range(6, TP_MAX_M + 1, 6):
                nb = ATT.n_bucket(4 * mm)
                if nb not in _S['tpg']:
                    _S['tpg'][nb] = ATT._Gemm(dev, TP.TP_COLS, TP.OIN, nb, ksplit=TP_KS, out_dtype=Float32,
                                              blocked=ATT.BLOCKED)
            sl = TP.TP_COLS * TP.OIN
            _S['tpw'] = [ATT._STATE['weights'][k]['o'][rank * sl:(rank + 1) * sl] for k in range(len(target.layers))]
        if TPK_MAX_M > TP_MAX_M:
            # the K-split path's Lamport buffers (all -0.0 at rest): the o_in slices GOK [G M][16384 / G], the
            # partials' receive slots RK [4 sources][TPK_MAX_M][HID]; the local FP32 partial Y32K (zero at rest)
            gs = sorted({G for _, G in TPK_PLAN})
            ymax = max(G * mx for mx, G in TPK_PLAN)
            assert ymax <= 256
            gok, hgok = _symm(TPK_MAX_M * TP.OIN, torch.bfloat16, target)
            rk, hrk = _symm(4 * TPK_MAX_M * HID, torch.bfloat16, target)
            for t in (gok, rk):
                t.view(torch.int16).fill_(LAM.SENTINEL)
            _S.update(gok=gok, hgok=hgok, gok_ptrs=list(hgok.buffer_ptrs), rk=rk, hrk=hrk,
                      rk_ptrs=list(hrk.buffer_ptrs), y32k=torch.zeros(ymax * HID, dtype=torch.float32, device=dev))
            _S['a2a'] = {G: TPK.compile_oin_a2a(G) for G in gs}
            _S['kseam'] = {(G, xl): TPK.compile_kseam(G, TPK_MAX_M, xl=xl)
                           for G, xl in {(tpk_group(mm), early_rt(mm)) for mm in range(TP_MAX_M + 6, TPK_MAX_M + 1, 6)}}
            _S['tpkg'] = {}
            for mm in range(TP_MAX_M + 6, TPK_MAX_M + 1, 6):
                G = tpk_group(mm)
                nb = ATT.n_bucket(G * mm)
                if (G, nb) not in _S['tpkg']:
                    stride = dict(kt_stride=TP.OIN // 64) if ATT.BLOCKED else dict(w_ld=TP.OIN)
                    _S['tpkg'][G, nb] = ATT._Gemm(dev, HID, TPK.kg(G), nb, ksplit=TPK_KS, out_dtype=Float32,
                                                  blocked=ATT.BLOCKED, **stride)
            first = (lambda G: (rank % G) * (TPK.kg(G) // 64) * 128 * 64) if ATT.BLOCKED else \
                (lambda G: (rank % G) * TPK.kg(G))
            _S['tpkw'] = {G: [ATT._STATE['weights'][k]['o'][first(G):] for k in range(len(target.layers))]
                          for G in gs}
        if any(early_rt(mm) for mm in range(6, MAX_ROWS + 1, 6)):
            # XL [2][MAX_ROWS][HID] (local), CNTX: one counter per parity (own 128-byte lines, zero at rest), DEC
            # [2][4 MAX_ROWS][8] int32 (symmetric, -1 at rest)
            dec, hdec = _symm(2 * world * MAX_ROWS * 8, torch.int32, target)
            dec.fill_(-1)
            _S.update(xl=torch.empty(2, MAX_ROWS * HID, dtype=torch.bfloat16, device=dev),
                      cntx=torch.zeros(64, dtype=torch.int32, device=dev), dec=dec, hdec=hdec,
                      dec_mc=hdec.multicast_ptr)
        _S['seam'] = {xl: LG.compile_seam_gather_l(xl)
                      for xl in {early_rt(mm) for mm in range(TPK_MAX_M + 6, MAX_ROWS + 1, 6)}}
        _S['rs_lam'] = {1: LG.compile_reduce_seam_l(NOFIN)}
        assert LAM.MAX_ROWS == MOE.R_ROWS
        for ng in sorted({ep_groups(mm) for mm in range(TP_MAX_M + 6, MAX_ROWS + 1, 6)} - {1}):
            _S['rs_lam'][ng] = LG.compile_reduce_seam_l(True, ep_col0(ng))
        _S['rs_dec'] = {ng: LG.compile_reduce_seam_l(NOFIN or ng > 1, ep_col0(ng) if ng > 1 else 0, dec=True)
                        for ng in sorted({ep_groups(mm) for mm in range(TP_MAX_M + 6, MAX_ROWS + 1, 6) if early_rt(mm)})}
        _S['acc'] = MOE.acc_f16_ptr(dev)
        _S['rs'] = LG.compile_reduce_seam_m()
        # fixmem: the layers' outputs in two buffers by layer parity (layer k's are read by the next layer only, which
        # writes the other parity's), the last layer's its own (the model's hidden states, read after the forward)
        bufs = [torch.empty(MAX_ROWS, HID, dtype=torch.bfloat16, device=dev) for _ in range(6)]
        nl = len(target.layers)
        _S['pre'] = [bufs[4] if k == nl - 1 else bufs[k % 2] for k in range(nl)]
        _S['res'] = [bufs[5] if k == nl - 1 else bufs[2 + k % 2] for k in range(nl)]
        _S['w13b'] = [MOE.block_w13(w.mlp.w13) for w in target.layers]
        # prepare's compile runs of the early-push variant push into a local scratch, not into the peers' R
        _S['scratch_r'] = torch.empty(4 * LAM.MAX_ROWS * HID, dtype=torch.bfloat16, device=dev)
        m = target.layers[0].mlp
        for n in (4 * 6, 4 * 6 * 2, 4 * 6 * 3, 4 * 6 * 4, 4 * 6 * 8, 4 * 6 * 32):
            x = torch.zeros(n, HID, dtype=torch.bfloat16, device=dev)
            ep = ep_groups(n // 4) if n // 4 <= LAMPORT_MAX_M else 1
            MOE.run(x, m.router_w, m.router_bias, m.act_scale_inv, m.w13, m.w13_scale, m.w2, m.w2_scale,
                    m.g1_scale_c, m.g1_alphas, m.g2_alphas, m.shared_gate_up, m.shared_down,
                    gemm1_blocked=_S['w13b'][0], fin=not (NOFIN and n // 4 <= LAMPORT_MAX_M), ep_groups=ep,
                    r_ptrs=(_S['scratch_r'].data_ptr(),) * 4, rank=0, mrank=n // 4)
        if 'xl' in _S:
            # the early-router variants: compiled only (a launch would wait for a seam)
            byng = {ep_groups(mm): mm for mm in range(TP_MAX_M + 6, MAX_ROWS + 1, 6) if early_rt(mm)}
            for mm in byng.values():
                n = 4 * mm
                x = torch.zeros(n, HID, dtype=torch.bfloat16, device=dev)
                MOE.run(x, m.router_w, m.router_bias, m.act_scale_inv, m.w13, m.w13_scale, m.w2, m.w2_scale,
                        m.g1_scale_c, m.g1_alphas, m.g2_alphas, m.shared_gate_up, m.shared_down,
                        gemm1_blocked=_S['w13b'][0], fin=not NOFIN, ep_groups=ep_groups(mm),
                        r_ptrs=(_S['scratch_r'].data_ptr(),) * 4, rank=0, mrank=mm,
                        early=(_S['xl'][0], _S['cntx'].data_ptr(), _S['dec_mc'], _S['dec'].data_ptr()),
                        compile_only=True, call_phase=_S['call_phase'])
        torch.cuda.synchronize(dev)
    import torch.distributed as dist
    dist.barrier(group=target.cpu_group)


def run(target, i, pre, residual, positions, out_cache_loc, seq_lens, block_table, selection):
    with torch.inference_mode():
        if pre.shape[0] <= TP_MAX_M:
            o_in = ATT.run(target, i, pre, positions, out_cache_loc, seq_lens, block_table, selection, skip_o=True)
            return tp_after(target, i, o_in, residual)
        if TP_MAX_M < pre.shape[0] <= TPK_MAX_M:
            o_in = ATT.run(target, i, pre, positions, out_cache_loc, seq_lens, block_table, selection, skip_o=True)
            return tpk_after(target, i, o_in, residual)
        attn = ATT.run(target, i, pre, positions, out_cache_loc, seq_lens, block_table, selection)
        return after_attention(target, i, attn, residual)


def tp_after(target, i, o_in, residual):
    """The small widths' chain after W_vc: o_in gathered, the tensor-parallel o_proj, the seam of all 4 M rows on
    every rank (the MoE input), the MoE, the Lamport reduce-scatter + next seam (comm_tp)."""
    S = _S
    M = residual.shape[0]
    R = S['rank']
    w = target.layers[i]
    res_next = S['res'][i][:M]
    pre_next = S['pre'][i][:M]
    n = 4 * M
    m = w.mlp
    go = S['go'].data_ptr()
    S['obc'](o_in, residual.view(-1), S['go_mc'], S['gres_mc'], go, R, M)
    S['tpg'][ATT.n_bucket(n)](S['tpw'][i], S['go'], S['y32'], n)
    S['tps'](S['y32'], w.norm_post, res_next.view(-1), S['xt'], S['att_mc'], S['att'].data_ptr(),
             S['gres'].data_ptr(), go, R, S['eps'], M)
    ep = ep_groups(M)
    MOE.run(S['xt'][:n * HID].view(n, HID), m.router_w, m.router_bias, m.act_scale_inv, m.w13, m.w13_scale, m.w2,
            m.w2_scale, m.g1_scale_c, m.g1_alphas, m.g2_alphas, m.shared_gate_up, m.shared_down,
            out=S['p'][:n * HID].view(n, HID), gemm1_blocked=S['w13b'][i], fin=not NOFIN, ep_groups=ep,
            r_ptrs=S['r_ptrs'], rank=R, mrank=M)
    S['rs_lt'][ep](res_next.view(-1), w.norm_next, pre_next.view(-1), S['acc'] if NOFIN else S['p'].data_ptr(),
                   *S['r_ptrs'], R, S['eps'], M)
    return pre_next, res_next


def tpk_after(target, i, o_in, residual):
    """The mid widths' chain after W_vc: the o_in slices exchanged within the group, the K-split o_proj of the
    group's G M rows, its partials reduce-scattered into the seam + Lamport gather, the MoE, the Lamport
    reduce-scatter + next seam (comm_tpk)."""
    S = _S
    M = residual.shape[0]
    R = S['rank']
    w = target.layers[i]
    res_next = S['res'][i][:M]
    pre_next = S['pre'][i][:M]
    n = 4 * M
    m = w.mlp
    glv = S['gl'][:n * HID]
    gl = glv.data_ptr()
    G = tpk_group(M)
    S['a2a'][G](o_in, *S['gok_ptrs'], R, M)
    S['tpkg'][G, ATT.n_bucket(G * M)](S['tpkw'][G][i], S['gok'], S['y32k'], G * M)
    er = early_rt(M)
    early, xl_a, cx_a, dec_l = _early() if er else (None, 0, 0, 0)
    S['kseam'][G, er](S['y32k'], residual.view(-1), w.norm_post, res_next.view(-1), S['gok'].data_ptr(),
                      *S['rk_ptrs'], S['gl_mc'], gl, R, S['eps'], M, xl_a, cx_a, S['call_phase'])
    ep = ep_groups(M)
    MOE.run(glv.view(n, HID), m.router_w, m.router_bias, m.act_scale_inv, m.w13, m.w13_scale, m.w2, m.w2_scale,
            m.g1_scale_c, m.g1_alphas, m.g2_alphas, m.shared_gate_up, m.shared_down,
            out=S['p'][:n * HID].view(n, HID), gemm1_blocked=S['w13b'][i], fin=not NOFIN, ep_groups=ep,
            r_ptrs=S['r_ptrs'], rank=R, mrank=M, early=early, call_phase=S['call_phase'])
    rs = S['rs_dec'][ep] if er else S['rs_lam'][ep]
    rs(res_next.view(-1), w.norm_next, pre_next.view(-1), S['acc'] if NOFIN else S['p'].data_ptr(), *S['r_ptrs'], gl, R,
       S['eps'], M, dec_l, cx_a, S['call_phase'])
    return pre_next, res_next


def _early():
    """Base addresses of both router slots; each consumer selects the current phase on-device."""
    S = _S
    xl_a = S['xl'][0].data_ptr()
    cx_a = S['cntx'].data_ptr()
    dec_l = S['dec'].data_ptr()
    return (S['xl'][0], cx_a, S['dec_mc'], dec_l), xl_a, cx_a, dec_l


def after_attention(target, i, attn, residual):
    """The seams, collectives and MoE after ATT.run, which advances the replay-time phase."""
    with torch.inference_mode():
        S = _S
        M = attn.shape[0]
        R = S['rank']
        w = target.layers[i]
        res_next = S['res'][i][:M]
        pre_next = S['pre'][i][:M]
        n = 4 * M
        m = w.mlp
        glv = S['gl'][:n * HID]
        gl = glv.data_ptr()
        lam = M <= LAMPORT_MAX_M
        er = lam and early_rt(M)
        early, xl_a, cx_a, dec_l = _early() if er else (None, 0, 0, 0)
        S['seam'][er](attn.view(-1), residual.view(-1), w.norm_post, res_next.view(-1),
                      S['gl_mc'], gl, R, S['eps'], M, xl_a, cx_a, S['call_phase'])
        ep = ep_groups(M) if lam else 1
        MOE.run(glv.view(n, HID), m.router_w, m.router_bias, m.act_scale_inv, m.w13, m.w13_scale, m.w2, m.w2_scale,
                m.g1_scale_c, m.g1_alphas, m.g2_alphas, m.shared_gate_up, m.shared_down,
                out=S['p'][:n * HID].view(n, HID), gemm1_blocked=S['w13b'][i], fin=not (NOFIN and lam), ep_groups=ep,
                r_ptrs=S['r_ptrs'], rank=R, mrank=M, early=early, call_phase=S['call_phase'])
        if lam:
            (S['rs_dec'] if er else S['rs_lam'])[ep](res_next.view(-1), w.norm_next, pre_next.view(-1),
                                                     S['acc'] if NOFIN else S['p'].data_ptr(), *S['r_ptrs'], gl, R,
                                                     S['eps'], M, dec_l, cx_a, S['call_phase'])
        else:
            S['rs'](res_next.view(-1), w.norm_next, pre_next.view(-1), S['p_mc'], S['fl_mc'], S['fl_ptr'],
                    S['st_ptr'], gl, R, S['eps'], M, S['call_phase'])
        return pre_next, res_next
