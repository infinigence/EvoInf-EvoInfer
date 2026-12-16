"""The candidate.

    run_attention(inputs, weights, caches, metadata) -> (attended, selection)

The single-row-group qkv path packs its BF16 activation with CuTe before its
GEMM. Both launches are timed; packing preserves every input bit and writes all
padding rows on every call. The other BF16 projections retain direct inputs.
"""
from __future__ import annotations

import torch

from ..attention_task import fp8

from . import build

IS_REFERENCE_PASSTHROUGH = False
FP8 = torch.float8_e4m3fn

_PLANS = {}

_SCR_ALIGN = 1 << 21
_SCR_GRAIN = 4096
_ESIZE = {torch.float32: 4, torch.bfloat16: 2, torch.int32: 4, FP8: 1}


def _scratch_layout(md, k):
    """name -> (numel, dtype) of every per-call scratch tensor run_attention can ask for under plan `k`.
    Metadata and TUNE only (setup). Outputs (`attended`, `selection`) are NOT scratch and stay per call."""
    d = md
    M, cap, H, topk = d['M'], d['capacity'], d['local_heads'], d['index_topk']
    ih, idim, kv_lora, rope, q_lora, nope = (d['index_heads'], d['index_dim'], d['kv_lora'], d['rope'],
                                              d['q_lora'], d['nope'])
    f32, bf16, i32 = torch.float32, torch.bfloat16, torch.int32
    nb = (cap // 16 + 255) // 256
    lay = {'u': (M * (q_lora + kv_lora + rope), bf16), 'ql': (M * q_lora, bf16), 'kg': (M * (idim + ih), bf16),
           'ss': (M * ((q_lora + kv_lora) // 128), f32), 'v': (M * (H * (nope + rope) + ih * idim), bf16),
           'iq8': (k.get('iq8_len', M * ih * idim), FP8), 'gates': (M * ih, f32), 'mq8': (M * H * (kv_lora + rope), FP8),
           'absorbed': (M * H * kv_lora, bf16),
           'score': (M * cap, i32 if build.TUNE['topk'] in (3, 4, 5, 6) else f32),
           'HH': (M * (build.K.RS3_HB if 'topk_hist3_0' in k else 1024), i32),
           'CUT': (M * 4, i32), 'CUT2': (M * 4, i32), 'BC': (M * nb * 2, i32), 'MK': (M * (cap // 16), i32),
           'logits': (M * H * topk, f32), 'stats': (M * H * ((min(cap, topk) + 15) // 16) * 2, f32),
           'digits': (M * build.TUNE['digits'] * (topk // 32 * 256), FP8), 'compp': (M * H * kv_lora, bf16),
           'o_in_t': (M * H * d['v_dim'], bf16)}
    if 'topk_zero' in k:                          # the topk = 4 chain's 64K-bin histograms and offsets
        lay.update({'H1': (M * 65536, i32), 'H2': (M * 65536, i32), 'OFF': (M * nb * 2, i32)})
    if 'topk_fused' in k:                         # fused_rs: histograms | barrier counters | block counts
        lay['HHF'] = (k['fused_total'], i32)
    return lay


def _scratch(P, name, numel, dtype, dev):
    if P.scr is not None:
        t = P.scr[name]
        assert t.numel() == numel and t.dtype == dtype, (name, t.numel(), numel, t.dtype, dtype)
        return t
    return torch.empty(numel, dtype=dtype, device=dev)


class _Plan:
    """Everything derived from `weights` / `metadata` only (setup, built on first use)."""

    def __init__(self, weights, md):
        self.owner = weights
        self.md = md
        ix = weights['indexer']
        dev = weights['q_norm'].device
        M, cap = md['M'], md['capacity']
        if not 1 <= M <= 16:
            raise ValueError(f'candidate: M = {M} is not supported (1 <= M <= 16)')
        if cap % 64 != 0 or cap < M:
            raise ValueError(f'candidate: capacity = {cap} must be a positive multiple of the 64-token page')
        try:
            self.k = build.kernels_for(md)
        except AssertionError as exc:
            raise RuntimeError(f'candidate: no kernel plan for M = {M}, capacity = {cap}: {exc}') from exc
        self.nw = torch.cat((weights['q_norm'].float(), weights['k_norm'].float())).contiguous()
        self.cos_sin = weights['cos_sin'].reshape(-1)
        self.fp8_max = torch.tensor([fp8.FP8_MAX], dtype=torch.float32, device=dev)
        self.ln_w, self.ln_b = ix['k_norm_w'].contiguous(), ix['k_norm_b'].contiguous()
        # Tensor-Core BF16 GEMMs: lane-packed BF16 weights, [batch, n_out, K] with K the contracted dim.
        # q2 = q_b | indexer wq_b, one GEMM over the shared q latent (their outputs are adjacent columns of `v`).
        q2_w = torch.cat((weights['q_b']['weight'], ix['wq_b']['weight']), dim=0)
        self.bf = {}
        self.w5, self.g5p, self.g5c = {}, {}, {}
        for name, w3 in (('qkv', weights['qkv']['weight'].unsqueeze(0)), ('q2', q2_w.unsqueeze(0)),
                         ('o', weights['o_proj']['weight'].unsqueeze(0)), ('wk', ix['wk_weights'].unsqueeze(0)),
                         ('kc', weights['w_kc'].transpose(1, 2)), ('vc', weights['w_vc'].transpose(1, 2))):
            w3 = w3.to(torch.bfloat16).contiguous()
            if 'gemm5_' + name in self.k:
                # Bf16GemmT5 (TUNE['g5'], M > 8): reads the ORIGINAL row-major [n_out, K] weight;
                # FP32 K-split partials + per-strip counters are plan scratch (counters zeroed
                # here once; the kernel's last block resets them, so graph replay stays clean).
                n_out, kin = w3.shape[1], w3.shape[2]
                strips = (n_out + 127) // 128
                ks = {'qkv': build.TUNE['g5_qkv'], 'q2': build.TUNE['g5_q2'], 'o': build.TUNE['g5_o']}[name]
                self.w5[name] = w3.view(-1)
                self.g5p[name] = torch.empty(strips * ks * 128 * 16, dtype=torch.int32, device=dev)
                self.g5c[name] = torch.zeros(strips, dtype=torch.int32, device=dev)
            wp = torch.empty(w3.numel(), dtype=torch.bfloat16, device=dev)
            self.k['pack_w_' + name](w3.view(-1), wp)
            self.bf[name] = wp
        # Packed-activation scratch (plan-owned, fully rewritten by every call, zero rows included):
        # one 8-row lane-packed tile per row group -- 1 tile at M <= 8, 2 at M = 9..16.
        rgroups = (M + build.K.MMA_ROWS_B - 1) // build.K.MMA_ROWS_B
        self.qkv_packed = self.q2_packed = None
        if 'pack_qkv' in self.k or 'pack_gemm_qkv' in self.k:
            self.qkv_packed = torch.empty(rgroups * build.K.MMA_ROWS_B * md['hidden'],
                                          dtype=torch.bfloat16, device=dev)
        self.qkv_flags = torch.zeros(self.k['fpack_flags'], dtype=torch.int32, device=dev) if 'pack_gemm_qkv' in self.k else None
        if 'pack_q2' in self.k:
            self.q2_packed = torch.empty(rgroups * build.K.MMA_ROWS_B * md['q_lora'],
                                         dtype=torch.bfloat16, device=dev)
        self.wk_packed = bool(build.TUNE['wk_pack'] & 1) and ('pack_qkv' in self.k or 'pack_gemm_qkv' in self.k)
        assert not self.wk_packed or self.qkv_packed is not None
        self.ql_packed = self.o_in_packed = None
        if ('gemm_q2_packed' in self.k or 'q2_kcmla' in self.k) and 'pack_q2' not in self.k:   # q2_kcmla: the fused launch reads it
            self.ql_packed = torch.zeros(rgroups * build.K.MMA_ROWS_B * md['q_lora'], dtype=torch.bfloat16, device=dev)
        self.tail_flags = torch.zeros(self.k['tail_flags'], dtype=torch.int32, device=dev) if 'tail_fused' in self.k else None
        self.q2k_flags = torch.zeros(self.k['q2k_flags'], dtype=torch.int32, device=dev) if 'q2_kcmla' in self.k else None
        if 'gemm_vc_packed_out' in self.k or 'tail_fused' in self.k:
            self.o_in_packed = torch.zeros(rgroups * build.K.MMA_ROWS_B * md['local_heads'] * md['v_dim'],
                                           dtype=torch.bfloat16, device=dev)
        self.mla_part = self.mla_stat = self.mla_ctr = None
        self.wvc = weights['w_vc'].contiguous().view(-1)           # mla_vc: the row-major [H, kv_lora, v_dim] weight (a view: setup)
        if 'attn_mla' in self.k:
            S = self.k['mla_splits']
            self.mla_part = torch.zeros(M * S * md["local_heads"] * md["kv_lora"], dtype=torch.float32, device=dev)
            self.mla_stat = torch.empty(M * S * 16, dtype=torch.float32, device=dev)
            self.mla_ctr = torch.zeros(M, dtype=torch.int32, device=dev)
        self.scr = self.scr_arena = None
        if build.TUNE['scr']:
            lay = _scratch_layout(md, self.k)
            offs, total = {}, 0
            for name, (numel, dtype) in lay.items():
                offs[name] = total
                total += -(-(numel * _ESIZE[dtype]) // _SCR_GRAIN) * _SCR_GRAIN
            self.scr_arena = torch.empty(total + _SCR_ALIGN, dtype=torch.uint8, device=dev)
            base = (-self.scr_arena.data_ptr()) % _SCR_ALIGN
            self.scr = {name: self.scr_arena[base + offs[name]:base + offs[name] + numel * _ESIZE[dtype]].view(dtype)
                        for name, (numel, dtype) in lay.items()}


def _plan(weights, md):
    key = id(weights)
    hit = _PLANS.get(key)
    if hit is None or hit.owner is not weights:
        hit = _PLANS[key] = _Plan(weights, md)
    return hit


@torch.inference_mode()
def run_attention(inputs, weights, caches, metadata):
    d = metadata
    P = _plan(weights, d)
    k = P.k
    pre, pos = inputs['pre'], inputs['positions']
    kv, ixc = caches['kv'], caches['indexer']
    dev = pre.device
    M, hidden, q_lora, kv_lora, rope = d['M'], d['hidden'], d['q_lora'], d['kv_lora'], d['rope']
    H, nope, v_dim, ih, idim, topk = d['local_heads'], d['nope'], d['v_dim'], d['index_heads'], d['index_dim'], d['index_topk']
    f32, bf16 = torch.float32, torch.bfloat16
    u_width, v_width, o_in = q_lora + kv_lora + rope, H * (nope + rope) + ih * idim, H * v_dim
    fuse = bool(build.TUNE['fuse'])
    x = pre.view(-1)

    u = _scratch(P, 'u', M * u_width, bf16, dev)
    if 'pack_gemm_qkv' in k:
        k['pack_gemm_qkv'](x, P.qkv_packed, P.bf['qkv'], u, P.qkv_flags)
    elif 'pack_qkv' in k:
        if k.get('pack_pf'):
            k['pack_qkv'](x, P.qkv_packed, P.bf['qkv'])           # pack_pf: the packer prefetches the qkv weights' first chunks
        else:
            k['pack_qkv'](x, P.qkv_packed)
        k['gemm_qkv_packed'](P.bf['qkv'], P.qkv_packed, u)
    elif 'gemm5_qkv' in k:
        k['gemm5_qkv'](P.w5['qkv'], x, u, P.g5p['qkv'], P.g5c['qkv'])
    else:
        k['gemm_qkv'](P.bf['qkv'], x, u)

    # norms (q latent written row-major BF16), KV rows written at `positions`; with wk_in_norms the index
    # key | gate GEMM over `pre` shares the launch
    # with prod_pack bit 0 the norms write the q latent straight into the plan's lane-packed q2 operand
    ql = P.ql_packed if P.ql_packed is not None else _scratch(P, 'ql', M * q_lora, bf16, dev)
    kg = _scratch(P, 'kg', M * (idim + ih), bf16, dev)
    kv8 = kv.view(-1).view(FP8)
    if 'norms_wk' in k:
        # the wk GEMM's activation: `pre` itself, or (wk_pack bit 0) the lane-packed operand pack_qkv wrote two
        # launches ago -- the same values, read with one 8-byte load per fragment instead of the guarded direct view
        k['norms_wk'](u, P.nw, P.cos_sin, pos, ql, kv8, P.bf['wk'], P.qkv_packed if P.wk_packed else x, kg)
    else:
        if 'latent_norms2' in k:
            k['latent_norms2'](u, P.nw, P.cos_sin, pos, ql, kv8)
        else:
            nss = (q_lora + kv_lora) // 128
            ss = _scratch(P, 'ss', M * nss, f32, dev)
            k['sumsq'](u, ss)
            k['latent_norms'](u, ss, P.nw, P.cos_sin, pos, ql, kv8)
        k['gemm_wk'](P.bf['wk'], x, kg)

    # 2. per-head query | index query projection (one GEMM); then index query/key (+ index cache write) and the
    #    absorbed-query GEMM share a launch
    v = _scratch(P, 'v', M * v_width, bf16, dev)
    if 'q2_kcmla' in k:
        pass
    elif 'pack_q2' in k:
        k['pack_q2'](ql, P.q2_packed)                     # M > 8 row groups, lane-packed (rg_pack bit 1)
        k['gemm_q2_packed'](P.bf['q2'], P.q2_packed, v)
    elif 'gemm_q2_packed' in k:
        k['gemm_q2_packed'](P.bf['q2'], ql, v)            # `ql` IS the packed operand: the norms wrote it (prod_pack bit 0)
    elif 'gemm5_q2' in k:
        k['gemm5_q2'](P.w5['q2'], ql, v, P.g5p['q2'], P.g5c['q2'])
    else:
        k['gemm_q2'](P.bf['q2'], ql, v)
    # iq8: M * 32 rows, or (scores_anym) padded to whole 96-row chunks for the T5Q pass. TMA/MMA read the padded
    # operand; only the constexpr epilogue rows m < M produce score stores. build.kernels_for sets the length.
    iq8 = _scratch(P, 'iq8', k.get('iq8_len', M * ih * idim), FP8, dev)
    gates = _scratch(P, 'gates', M * ih, f32, dev)
    mq8 = _scratch(P, 'mq8', M * H * (kv_lora + rope), FP8, dev)
    selection = torch.empty(M, topk, dtype=torch.int32, device=dev)
    forced = 'forced_selection' in k
    ix_args = (v, kg, P.ln_w, P.ln_b, P.cos_sin, pos, P.fp8_max, iq8, gates, ixc.view(-1).view(FP8), ixc.view(-1).view(f32))
    if 'q2_kcmla' in k:
        k['q2_kcmla'](P.bf['q2'], ql, *ix_args, P.bf['kc'], mq8, selection.view(-1), P.q2k_flags)
    elif fuse:
        HHF_early = None
        score_early = None
        if k.get('ikm_takes_hhf'):
            score_early = _scratch(P, 'score', M * d['capacity'], torch.int32 if build.TUNE['topk'] in (3, 4, 5, 6) else f32, dev)
            HHF_early = _scratch(P, 'HHF', k['fused_total'], torch.int32, dev)
        k['index_kc_mla'](*ix_args, P.bf['kc'], mq8, selection.view(-1), HHF_early if HHF_early is not None else selection.view(-1))
    else:
        absorbed = _scratch(P, 'absorbed', M * H * kv_lora, bf16, dev)
        k['index_query_key'](*ix_args)
        k['gemm_kc'](P.bf['kc'], v, absorbed)
        k['mla_query'](absorbed, v, P.cos_sin, pos, mq8)
        if forced:
            k['forced_selection'](pos, selection.view(-1))

    # 3. selection at 10K / 100K: index scores (as digit planes) and exact top-k
    if not forced:
        # index scores; with TopK3/TopKRS the same storage receives the 2-bit digit planes of the score keys
        score = (score_early if score_early is not None else
                 _scratch(P, 'score', M * d['capacity'], torch.int32 if build.TUNE['topk'] in (3, 4, 5, 6) else f32, dev)).view(M, d['capacity'])
        i32 = torch.int32
        rs3 = 'topk_hist3_0' in k
        fused = 'topk_fused' in k
        # rs3: the score pass zeroes the radix histogram HH (M * RS3_HB ints); fused_rs: it zeroes HHF (histograms |
        # barrier counters | block counts of kernels.TopKRSFused); otherwise the pass kernels that take the extra
        # argument receive the planes tensor in its place and never touch it
        HH = _scratch(P, 'HH', M * build.K.RS3_HB, i32, dev) if rs3 else None
        HHF = (HHF_early if HHF_early is not None else _scratch(P, 'HHF', k['fused_total'], i32, dev)) if fused else None
        hh_arg = ((HH if rs3 else (HHF if fused else score.view(-1))),) if k.get('scores_takes_hh') else ()
        k['index_scores'](iq8, gates, ixc.view(-1).view(torch.int32), ixc.view(-1).view(f32), pos, score.view(-1), *hh_arg)
        if fused:
            k['topk_fused'](score.view(-1), pos, selection.view(-1), HHF, kv.view(-1).view(torch.int32))
        elif rs3:
            # 3-level radix select: hist0, hist1(+decide0), hist2(+decide1), decide2, count, emitf -- 6 launches
            CUT = _scratch(P, 'CUT', M * 4, i32, dev)
            CUT2 = _scratch(P, 'CUT2', M * 4, i32, dev)
            nb = (d['capacity'] // 16 + 255) // 256
            BC = _scratch(P, 'BC', M * nb * 2, i32, dev)
            MK = _scratch(P, 'MK', M * (d['capacity'] // 16), i32, dev)
            if k.get('rs3k'):
                # + shortk: the level-0 launch's extra blocks select the short rows (TopK3M) into `selection`
                k['topk_hist3_0'](score.view(-1), pos, CUT2, HH, selection.view(-1))
            else:
                k['topk_hist3_0'](score.view(-1), pos, CUT2, HH)
            k['topk_hist3_1'](score.view(-1), pos, CUT2, HH)
            k['topk_hist3_2'](score.view(-1), pos, CUT2, HH)
            k['topk_decide3'](HH, pos, CUT, CUT2)
            k['topk_count'](score.view(-1), pos, CUT, BC, MK)
            k['topk_emitf'](pos, CUT, BC, MK, selection.view(-1))
        elif 'topk_histf_1' in k:
            # decide-fold radix select (TUNE['topk'] = 6): hist levels 1-3 carry the previous
            # level's decide as a redundant per-block prologue, so the four-level select is
            # 8 launches (zero, hist0, histf1-3, decide3, count, emitf) instead of 11.
            i32 = torch.int32
            HH = _scratch(P, 'HH', M * 1024, i32, dev)
            CUT = _scratch(P, 'CUT', M * 4, i32, dev)
            CUT2 = _scratch(P, 'CUT2', M * 4, i32, dev)
            nb = (d['capacity'] // 16 + 255) // 256
            BC = _scratch(P, 'BC', M * nb * 2, i32, dev)
            MK = _scratch(P, 'MK', M * (d['capacity'] // 16), i32, dev)
            if 'topk_prefix_zero' in k:
                k['topk_prefix_zero'](score.view(-1), pos, selection.view(-1), HH)
            else:
                k['topk_zero8'](HH)
            k['topk_hist8_0'](score.view(-1), pos, CUT, CUT2, HH)
            k['topk_histf_1'](score.view(-1), pos, CUT, CUT2, HH)
            k['topk_histf_2'](score.view(-1), pos, CUT, CUT2, HH)
            k['topk_histf_3'](score.view(-1), pos, CUT, CUT2, HH)
            k['topk_decide8_3'](HH, pos, CUT, CUT2)
            k['topk_count'](score.view(-1), pos, CUT, BC, MK)
            k['topk_emitf'](pos, CUT, BC, MK, selection.view(-1))
        elif 'topk_zero8' in k:
            # 8-bit/level radix select (TUNE['topk'] = 5): four smem-first 256-bin histogram levels,
            # each with a trivial 256-bin decide; count also stores the per-tile masks (MK) and the
            # emit launch folds the scan in and reads them (TopKRSCountM / TopKRSEmitF).
            i32 = torch.int32
            HH = _scratch(P, 'HH', M * 1024, i32, dev)
            CUT = _scratch(P, 'CUT', M * 4, i32, dev)
            CUT2 = _scratch(P, 'CUT2', M * 4, i32, dev)
            nb = (d['capacity'] // 16 + 255) // 256
            BC = _scratch(P, 'BC', M * nb * 2, i32, dev)
            MK = _scratch(P, 'MK', M * (d['capacity'] // 16), i32, dev)
            k['topk_zero8'](HH)
            k['topk_hist8_0'](score.view(-1), pos, CUT, CUT2, HH)
            k['topk_decide8_0'](HH, pos, CUT, CUT2)
            k['topk_hist8_1'](score.view(-1), pos, CUT, CUT2, HH)
            k['topk_decide8_1'](HH, pos, CUT, CUT2)
            k['topk_hist8_2'](score.view(-1), pos, CUT, CUT2, HH)
            k['topk_decide8_2'](HH, pos, CUT, CUT2)
            k['topk_hist8_3'](score.view(-1), pos, CUT, CUT2, HH)
            k['topk_decide8_3'](HH, pos, CUT, CUT2)
            k['topk_count'](score.view(-1), pos, CUT, BC, MK)
            k['topk_emitf'](pos, CUT, BC, MK, selection.view(-1))
        elif 'topk_zero' in k:
            # multi-launch radix select (TUNE['topk'] = 4): eight launches over the whole machine
            # instead of TopK3M's one block per row. Scratch is Int32, per call, written before read.
            i32 = torch.int32
            H1 = _scratch(P, 'H1', M * 65536, i32, dev)
            H2 = _scratch(P, 'H2', M * 65536, i32, dev)
            CUT = _scratch(P, 'CUT', M * 4, i32, dev)
            nb = (d['capacity'] // 16 + 255) // 256
            BC = _scratch(P, 'BC', M * nb * 2, i32, dev)
            OFF = _scratch(P, 'OFF', M * nb * 2, i32, dev)
            k['topk_zero'](H1, H2)
            k['topk_hist1'](score.view(-1), pos, CUT, H1)
            k['topk_decide1'](H1, pos, CUT, H2)
            k['topk_hist2'](score.view(-1), pos, CUT, H2)
            k['topk_decide2'](H2, pos, CUT, H1)
            k['topk_count'](score.view(-1), pos, CUT, BC)
            k['topk_scan'](BC, pos, CUT, OFF, selection.view(-1))
            k['topk_emit'](score.view(-1), pos, CUT, OFF, selection.view(-1))
        else:
            k['topk'](score.view(-1), pos, selection.view(-1))

    # 4. sparse attention on the Tensor Core: FP8 logits read in place from the paged cache, block softmax
    #    (probabilities as three exact FP8 digits), FP8 value accumulation; output [M, H, kv_lora] row-major BF16
    sel_flat = selection.view(-1)
    logits = _scratch(P, 'logits', M * H * topk, f32, dev)
    compp = _scratch(P, 'compp', M * H * kv_lora, bf16, dev)
    if 'attn_mla' in k:
        k['attn_mla'](mq8, kv.view(-1).view(torch.int32), sel_flat, pos, compp, P.mla_part, P.mla_stat, P.mla_ctr, P.wvc,
                      P.o_in_packed if k.get('mla_vc') else compp)
    elif fuse and 'attn_logits_stats' in k:
        # logits + per-tile softmax statistics; the value kernel builds the probability digits itself (no softmax launch)
        stats = _scratch(P, 'stats', M * H * ((min(d['capacity'], topk) + 15) // 16) * 2, f32, dev)
        k['attn_logits_stats'](mq8, kv.view(-1).view(torch.int32), sel_flat, logits, stats)
        k['attn_values_stats'](logits, stats, kv.view(-1).view(torch.int32) if build.TUNE['no_softmax'] in (2, 3) else kv8,
                               sel_flat, pos, compp)
    else:
        k['attn_logits'](mq8, kv.view(-1).view(torch.int32), sel_flat, logits, pos)
        digits = _scratch(P, 'digits', M * build.TUNE['digits'] * (topk // 32 * 256), FP8, dev)
        k['attn_softmax'](logits, sel_flat, digits.view(torch.int32) if build.TUNE['softmax4'] else digits)
        k['attn_values'](digits, kv.view(-1).view(torch.int32 if build.TUNE['values_kind'] in (3, 4, 5) else FP8), sel_flat, pos, compp)

    # 5. value projection (per head) and output projection: two BF16 GEMMs, no re-quantization
    attended = torch.empty(M, hidden, dtype=bf16, device=dev)
    if k.get('mla_vc'):
        k['gemm_o_packed'](P.bf['o'], P.o_in_packed, attended.view(-1))     # the MLA launch wrote the packed operand
    elif 'tail_fused' in k:
        k['tail_fused'](P.bf['vc'], compp, P.o_in_packed, P.bf['o'], attended.view(-1), P.tail_flags)
    elif 'gemm_vc_packed_out' in k:
        # prod_pack bit 1: the value projection writes the lane-packed operand of the packed o_proj GEMM
        k['gemm_vc_packed_out'](P.bf['vc'], compp, P.o_in_packed)
        k['gemm_o_packed'](P.bf['o'], P.o_in_packed, attended.view(-1))
    else:
        o_in_t = _scratch(P, 'o_in_t', M * o_in, bf16, dev)
        k['gemm_vc'](P.bf['vc'], compp, o_in_t)
        if 'gemm5_o' in k:
            k['gemm5_o'](P.w5['o'], o_in_t, attended.view(-1), P.g5p['o'], P.g5c['o'])
        else:
            k['gemm_o'](P.bf['o'], o_in_t, attended.view(-1))
    return attended, selection
