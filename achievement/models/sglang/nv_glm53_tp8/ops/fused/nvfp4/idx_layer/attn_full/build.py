"""Compilation of the candidate's CuTe kernels (setup, never timed).

Kernels are compiled once per metadata with FAKE tensors (no device is needed to compile) and the
TVM-FFI calling convention, so the compiled functions take torch tensors directly and launch on
torch's current CUDA stream (which is what lets a CUDA graph capture them).
"""
from __future__ import annotations

import os

os.environ.setdefault('CUTE_DSL_ARCH', 'sm_103a')            # the task's hardware; lets setup compile without a device

import cutlass
import cutlass.cute as cute
from cutlass import BFloat16, Float8E4M3FN, Float32, Int32, Int64

from . import spec

from . import kernels as K

_CACHE = {}

TUNE = {'qkv': 24, 'q2': 8, 'o': 8, 'q2_rg1': 8, 'o_rg1': 8, 'qkv_pack': 1, 'rg_pack': 3, 'prod_pack': 3, 'values': 16, 'digits': 3, 'wk': 16, 'kc': 4, 'vc': 32, 'vc_rg1': 8, 'logits': 6, 'scores': 1, 'topk': 6, 'fuse': 1, 'wk_in_norms': 1, 'values_kind': 5, 'no_softmax': 0, 'softmax4': 0,
        'pdl': 4, 'topk_fit': 1, 'scores2': 0, 'pdl_mask': 7, 'values_pf': 1, 'ln2w': 1024, 'ikm': 0,
        'smax_pf': 0, 'smaxb': 0,
        'tf': 0,
        'mla_fused': 128,
        'mla_cluster': 16,
        'mla_push': 1,
        'mla_vc': 0,
        'mla_gather': 3,
        'mla_zero_dead': 2,
        'mla_flat': 0, 'mla_flat_m9': 0,
        'mla_fnw': 0,
        'mla_fused_rg2': 256, 'mla_cluster_rg2': 8,
        'tail_fused': 0,
        'q2_kcmla': 0,
        'scores_pf': 0,
        'scores_t5q_pf': 0,
        'scores_smem': 0,
        'scores_dense': 5,
        'g5': 2, 'g5_qkv': 6, 'g5_q2': 1, 'g5_o': 0, 'g5fix': 0,
        'g5_cap': 0,
        'fx': 1,
        'posx': 2,
        'shortk': 1,
        'prew': 2,
        'rs3': 0,
        'fused_rs': 1,
        'scores_pers': 444,
        'scores_pers2': 592,
        # M3 diagnostic: its 96 real query rows fit one T5Q chunk. Reuse that staged B chunk for every span.
        'scores_m3_onechunk': 0,
        'scores_anym': 1,
        'pack_blk': 0,
        'topk_pf': 1,
        'topk_dynfit': 1,
        'scores_tmem': 0,
        'rs_fence': 0,
        'rs_arrive': 0,
        'frs_l0_warpzero': 1,
        'rs_spin_max': 0,                                         # DIAGNOSTIC: bounded row-barrier spin (kernels.RS_SPIN_MAX)
        't5q_diag': 0,                                            # DIAGNOSTIC: bounded mbarrier waits in T5Q, timeouts logged in HHF
        't5q_tma_warp': 1,
        't5q_lag': 0,                                             # DIAGNOSTIC: delay warp 1 before its first B wait
        't5q_relinq': 2,
        'frs_emit2': 1,
        't5q_pipe': 0,
        't5q_dyn': 0,
        'frs_short_keys': 0,
        'frs_hist0': 0,
        'ph_flush': 0,
        'pack_pf': 0,
        'pack_pf_early': 0,
        'qkv_wil': 0,
        'qkv_smem': 0,
        'qkv_smem_blk': 0,
        'qkv_smem_rel': 1,
        't5q_wait': 0,
        'frs_contig': 1,
        'keys_fmt': 0,
        'scr': 0,
        'wk_pack': 3, 'wk_pipe': 6,
        'rgf': 0,
        'qkv_pf': 0,
        'qkv_ws': 2, 'qkv_wd': 8, 'qkv_wd_rg1': 0,
        'w_l2': 0,
        'qkv_ws_rg1': 0, 'qkv_force_ws': 0,
        'q2o_ws': 1, 'q2o_wd': 8,
        'q2o_pipe': 0,
        'q2o_ifold': 0,
        'topk_w': 0,
        'frs_long_min': 16384,
        'qkv_fpack': 0,
        'fsel_kcmla': 0,
        'scores_carve': 0, 'scores_minb': 0,
        'topk_hoist': 0,
        'zhh_fx': 0,
        'logits_posx': 0,
        'logits_hoist': 0,
        'sel_pf': 0,
        'frs_look': 0,
        'frs_sumpoll': 2,
        'frs_cluster': 0,
        'frs_leader': 0,
        'ss': 0,
        'pass_hist': 2,
        'q2o_sfold': 3, 'q2o_sfold_bd': 2, 'q2o_sfold_ws': 2, 'q2o_sfold_ws_rg1': 1, 'q2o_sfold_reg': 1, 'q2o_sfold_hoist': 0,
        'topk_look': 0, 'o_swap': 0,
        'qkv_direct': 0,
        'qkv_ifold': 0, 'qkv_ifold_wd': 0,
        'vc_clamp': 1, 'kc_clamp': 0,
        'vc_hoist': 0}
for _kv in filter(None, os.environ.get('ATTN_CAND_TUNE', '').split(',')):
    _name, _val = _kv.split('=')
    assert _name in TUNE, _name
    TUNE[_name] = int(_val)


def _flat(dtype, n=None, align=16):
    """Fake flat contiguous tensor. n=None -> dynamic length."""
    n = cute.sym_int() if n is None else n
    return cute.runtime.make_fake_compact_tensor(dtype, (n,), stride_order=(0,), assumed_align=align)


def _mat(dtype, shape, align=16):
    """Fake contiguous (row-major) matrix."""
    return cute.runtime.make_fake_compact_tensor(dtype, shape, stride_order=tuple(range(len(shape) - 1, -1, -1)),
                                                 assumed_align=align)


def _compile(obj, *fakes):
    stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
    return cute.compile(obj, *fakes, stream, options='--enable-tvm-ffi')


def configure(md):
    K.PDL = bool(TUNE['pdl'])                                 # read at trace time by every kernel (pdl_start / launch attribute)
    K.PDL_PREFETCH = TUNE['pdl'] >= 2
    K.PDL_WK_NOWAIT = TUNE['pdl'] >= 3
    K.PDL_GEMM_PF = TUNE['pdl'] >= 4
    K.PDL_LOGITS_PF = TUNE['pdl'] >= 5
    K.PDL_SCORES = bool(TUNE['pdl_mask'] & 1)
    K.PDL_TOPK = bool(TUNE['pdl_mask'] & 2)
    K.PDL_LOGITS = bool(TUNE['pdl_mask'] & 4)
    K.POSX = bool(TUNE['posx'])                               # score-pass spans stop at the live prefix (kernels.prefix_exit)
    K.POSX_RADIX = TUNE['posx'] == 1                          # 1: the radix-select blocks exit too; 2: score pass only
    K.SHORTK = bool(TUNE['shortk'] and TUNE['topk'] == 6 and md['capacity'] > 16384)
    K.PREW = int(TUNE['prew'])
    K.RS_FENCE = bool(TUNE['rs_fence'])
    K.RS_SUMPOLL = int(TUNE['frs_sumpoll'])
    K.RS_CLUSTER = bool(TUNE['frs_cluster'])
    K.RS_EMIT2 = bool(TUNE['frs_emit2'])
    K.RS_LEADER = bool(TUNE['frs_leader'])
    K.TOPK_PF = int(TUNE['topk_pf'])
    K.RS_ARRIVE_RET = bool(TUNE['rs_arrive'])
    K.RS_L0_WARPZERO = bool(TUNE['frs_l0_warpzero'])         # fused select level-0 private histogram initialization
    K.RS_SPIN_MAX = int(TUNE['rs_spin_max'])
    K.T5Q_WAIT = int(TUNE['t5q_wait'])
    K.T5Q_TMA_WARP = bool(TUNE['t5q_tma_warp'])
    K.T5Q_LAG = bool(TUNE['t5q_lag'])
    K.T5Q_RELINQ = int(TUNE['t5q_relinq'])
    K.T5Q_PIPE = bool(TUNE['t5q_pipe']) and bool(TUNE['t5q_tma_warp'])
    K.T5Q_DYN = bool(TUNE['t5q_dyn'])
    K.PACK_PF_EARLY = bool(TUNE['pack_pf_early'])
    K.PH_FLUSH_VEC = bool(TUNE['ph_flush'])
    assert not K.T5Q_DYN or (TUNE['t5q_tma_warp'] and TUNE['t5q_relinq'] and not TUNE['t5q_pipe'] and not TUNE['t5q_lag']
                             and not TUNE['scores_m3_onechunk'] and TUNE['pass_hist']), \
        't5q_dyn needs t5q_tma_warp, t5q_relinq, pass_hist; excludes t5q_pipe / t5q_lag / scores_m3_onechunk'
    K.TOPK_DYNFIT = bool(TUNE['topk_dynfit'])
    K.SCORES_CARVE = int(TUNE['scores_carve'])
    K.TOPK_HOIST = bool(TUNE['topk_hoist'])
    K.ZHH_FX = bool(TUNE['zhh_fx'])
    K.LOGITS_POSX = bool(TUNE['logits_posx'])
    K.SEL_PF = int(TUNE['sel_pf'])
    assert K.KV_ROW_WORDS * 4 == spec.KV_ROW_BYTES, 'kernels.KV_ROW_WORDS must be the FP8 KV row in Int32 words'
    K.SCORES_MINB = int(TUNE['scores_minb'])
    K.MLA_FNW = bool(TUNE['mla_fnw'])


def kernels_for(md):
    """dict of compiled kernels for one metadata dict (cached on the static dims)."""
    key = tuple(sorted((k, v) for k, v in md.items() if k not in ('context',))) + tuple(sorted(TUNE.items()))
    hit = _CACHE.get(key)
    if hit is not None:
        return hit
    configure(md)
    rs3 = bool(TUNE['rs3'] and TUNE['topk'] == 6 and md['capacity'] > 16384)
    rs3k = rs3 and K.SHORTK                                   # the short-prefix select rides in rs3's level-0 hist launch                                # positions word before the PDL wait (kernels.pos_then_pdl_start; 2 = dead blocks exit before it)
    fused = None
    if TUNE['fused_rs'] and TUNE['topk'] == 6 and md['capacity'] > 16384:
        assert not rs3, 'fused_rs and rs3 are exclusive'
        keys_ok = bool(TUNE['scores_pers2']) and TUNE['scores_dense'] in (4, 5)
        keys_fmt = (TUNE['keys_fmt'] in (1, 3) or TUNE['pass_hist'] in (2, 3, 4, 5, 6)) and keys_ok   # 2 / 3 = DIAGNOSTIC halves (pass only / select only)
        pass_hist = bool(TUNE['pass_hist']) and keys_ok           # 1 = planes path (select_c), 2 = keys path (select_k)
        short_keys = bool(TUNE['frs_short_keys']) and pass_hist and keys_fmt and not TUNE['topk_w']
        hist0 = bool(TUNE['frs_hist0']) and pass_hist and keys_fmt and not short_keys and not TUNE['topk_w'] and TUNE['fused_rs'] == 1 \
            and not TUNE['frs_look']
        assert hist0 == bool(TUNE['frs_hist0']), 'frs_hist0 needs pass_hist (keys path), fused_rs 1, no short_keys / topk_w / frs_look'
        assert not (pass_hist and (TUNE['ss'] or TUNE['q2_kcmla'] or TUNE['fsel_kcmla'] or TUNE['frs_cluster'] or TUNE['frs_leader']
                                   or not TUNE['frs_sumpoll'] or int(TUNE['frs_long_min']) != 16384)), \
            'pass_hist needs frs_sumpoll, frs_long_min 16384; exclusive with ss / q2_kcmla / fsel_kcmla / frs_cluster / frs_leader'
        K.SS_FORCE = TUNE['ss'] == 2                                # DIAGNOSTIC: the sampling select's streaming fallback, always
        if TUNE['ss']:
            assert keys_ok and not keys_fmt and not TUNE['fsel_kcmla'], 'ss needs scores_pers2 + scores_dense 4/5, no keys_fmt / fsel_kcmla'
            fused = K.TopKSample(md['M'], md['capacity'], md['index_topk'])
        else:
            fused = K.TopKRSFused(md['M'], md['capacity'], md['index_topk'], short_radix={1: 0, 2: 1, 3: 2, 4: 3, 5: 4}[TUNE['fused_rs']],
                                  contig=bool(TUNE['frs_contig']), keys_fmt=keys_fmt, topk_w=int(TUNE['topk_w']),
                                  forced_elsewhere=bool(TUNE['fsel_kcmla']) and bool(TUNE['fuse']),
                                  long_min=int(TUNE['frs_long_min']), short_look=bool(TUNE['frs_look']),
                                  cluster=16 if K.RS_CLUSTER else 0, pass_hist=pass_hist, ph_form=int(TUNE['pass_hist']),
                                  short_keys=short_keys, hist0=hist0)
    K.PDL_VALUES_PF = bool(TUNE['values_pf'])               # AttnValuesT: whole gather before the wait (see kernels.py)
    K.PDL_IKM_KEY = bool(TUNE['ikm'] & 1)                     # index_kc_mla: the index-key block does not wait (kg is 2 grids back)
    K.PDL_IKM_FORCED = bool(TUNE['ikm'] & 2)                  # index_kc_mla: forced-selection blocks do not wait (pos is a graph input)
    # PDL_IKM_KEY relies on gemm_q2 (the grid between norms_wk and index_kc_mla) waiting before it triggers, which
    # both Bf16Gemm bodies do (pdl_start / body_pf: wait, then launch_dependents); PDL_WK_NOWAIT's wk blocks trigger
    # early but norms_wk completion is what gemm_q2's own wait returns on, so the argument is unaffected.
    # PDL_WK_NOWAIT: the wk blocks read `pre`, a graph input. The norms launch can only start once gemm_qkv has
    # triggered, and every gemm_qkv block waits on ITS predecessor before triggering, so `pre` is complete.
    # (On FP8 the same argument ran through quant_pre; that launch no longer exists.)
    M, hidden, q_lora, kv_lora, rope = md['M'], md['hidden'], md['q_lora'], md['kv_lora'], md['rope']
    H, nope, v_dim = md['local_heads'], md['nope'], md['v_dim']
    ih, idim, topk, cap = md['index_heads'], md['index_dim'], md['index_topk'], md['capacity']
    u_width = q_lora + kv_lora + rope
    v_width = H * (nope + rope) + ih * idim                   # fused q_b | wq_b output
    kg_width = idim + ih
    page_bytes = spec.PAGE * spec.INDEX_ROW_BYTES
    out = {}
    o_in = H * v_dim
    rg1 = M <= K.MMA_ROWS_B                                   # single row group: the m6 half of the grid
    #        batch  n_out     K       segs          activation (row-major)   width        head stride
    bf = {'qkv': (1, u_width, hidden, TUNE['qkv'], hidden, 0),            # pre                  [M, hidden]
          'q2': (1, v_width, q_lora, TUNE['q2_rg1'] if rg1 else TUNE['q2'], q_lora, 0),  # q_latent [M, q_lora] -> q_b | wq_b
          'o': (1, hidden, o_in, TUNE['o_rg1'] if rg1 else TUNE['o'], o_in, 0),          # value projection out [M, H * v_dim]
          'wk': (1, kg_width, hidden, TUNE['wk'], hidden, 0),             # pre                  [M, hidden]
          'kc': (H, kv_lora, nope, TUNE['kc'], v_width, nope + rope),     # q_b columns of v     [M, v_width], per head
          'vc': (H, v_dim, kv_lora, TUNE['vc_rg1'] if rg1 else TUNE['vc'], H * kv_lora, kv_lora)}  # attention output [M, H, kv_lora]
    vc_tf = bool(TUNE['tf'] & 1)
    assert not TUNE['vc_hoist'] or (TUNE['vc_clamp'] and TUNE['pdl'] >= 4), 'vc_hoist needs clamped body_pf'
    for name, (batch, n_out, kin, segs, width, hstride) in bf.items():
        wil = (name == 'qkv' and (bool(TUNE['qkv_wil']) or bool(TUNE['qkv_smem_blk'])) and not TUNE['qkv_fpack'] and not TUNE['qkv_direct'] and not TUNE['w_l2']
               and ('gemm5_qkv' not in out) and int(TUNE['qkv_ws_rg1'] or TUNE['qkv_ws']) > 1)
        out['pack_w_' + name] = _compile(K.PackWeightBf16(batch, n_out, kin,
                                                          interleave=((kin // K.BF_K) // segs) * int(TUNE['qkv_ws_rg1'] or TUNE['qkv_ws']) if wil else 0),
                                         _flat(BFloat16, batch * n_out * kin),
                                         _flat(BFloat16, batch * n_out * kin))
        out['gemm_' + name] = _compile(K.Bf16Gemm(M, batch, n_out, kin, segs, True, width, hstride, tf=vc_tf and name == 'vc',
                                                  clamp=(name == 'vc' and bool(TUNE['vc_clamp'])) or (name == 'kc' and bool(TUNE['kc_clamp'])),
                                                  hoist_b=name == 'vc' and bool(TUNE['vc_hoist'])),
                                       _flat(BFloat16, batch * n_out * kin), _flat(BFloat16, M * width),
                                       _flat(BFloat16, M * batch * n_out))
    if TUNE['g5'] and (M > K.MMA_ROWS_B or TUNE['g5'] == 3):
        for name, ks in (('qkv', TUNE['g5_qkv']), ('q2', TUNE['g5_q2']), ('o', TUNE['g5_o'])):
            if TUNE['g5'] == 2 and cap > TUNE['g5_cap'] and name != 'o':
                continue                          # above g5_cap (default 2176: 10K/100K): o-only (see above)
            if ks:
                _, n_out, kin, _, width, _ = bf[name]
                cls = K.Bf16GemmT5V2 if TUNE['g5'] in (2, 3) else K.Bf16GemmT5
                g5 = cls(M, n_out, kin, ks, fix=TUNE['g5fix'])
                out['gemm5_' + name] = _compile(g5, _flat(BFloat16, n_out * kin),
                                                _flat(BFloat16, M * width), _flat(BFloat16, M * n_out),
                                                _flat(Int32, g5.strips * ks * 128 * 16),
                                                _flat(Int32, g5.strips))
    def _packer(batch, gem=None):
        if TUNE['pack_blk'] > 1:
            assert not TUNE['pack_pf'], 'pack_pf: the one-warp packer (pack_blk 0)'
            return K.PackRowsBf16W(batch, hidden, M, TUNE['pack_blk'])
        if TUNE['pack_pf'] and gem is not None:
            assert gem.wseg > 1 and not gem.fold and not gem.ifold, 'pack_pf: the body_ws qkv linear (whole segments per warp)'
            n_chunks = gem.wseg * gem.seg_kb
            assert 0 < TUNE['pack_pf'] <= n_chunks
            return K.PackRowsBf16(batch, hidden, M, pf_slices=gem.tiles * gem.warps, pf_slice_elems=n_chunks * K.WARP * 8,
                                  pf_lines=int(TUNE['pack_pf']) * 4)
        return K.PackRowsBf16(batch, hidden, M)
    def _compile_packer(pk, batch):
        if getattr(pk, 'pf', False):
            out['pack_pf'] = True
            return _compile(pk.call_pf, _flat(BFloat16, M * hidden), _flat(BFloat16, batch * K.MMA_ROWS_B * hidden),
                            _flat(BFloat16, hidden * u_width))
        return _compile(pk, _flat(BFloat16, M * hidden), _flat(BFloat16, batch * K.MMA_ROWS_B * hidden))
    if TUNE['qkv_pack'] and rg1 and 'gemm5_qkv' not in out:
        gem_qkv = K.Bf16Gemm(M, 1, u_width, hidden, TUNE['qkv'], True, pf_depth=TUNE['qkv_pf'],
                             wseg=TUNE['qkv_ws_rg1'] or TUNE['qkv_ws'], wdepth=TUNE['qkv_wd_rg1'] or TUNE['qkv_wd'],
                             force_ws=bool(TUNE['qkv_force_ws']), w_l2=TUNE['w_l2'] & 1,
                             w_interleave=(bool(TUNE['qkv_wil']) or bool(TUNE['qkv_smem_blk'])) and not TUNE['w_l2'] and int(TUNE['qkv_ws_rg1'] or TUNE['qkv_ws']) > 1,
                             w_smem=int(TUNE['qkv_smem']) if (not TUNE['w_l2'] and not TUNE['qkv_wil'] and not TUNE['qkv_smem_blk'] and int(TUNE['qkv_ws_rg1'] or TUNE['qkv_ws']) > 1) else 0,
                             w_smem_blk=int(TUNE['qkv_smem_blk']) if (not TUNE['w_l2'] and int(TUNE['qkv_ws_rg1'] or TUNE['qkv_ws']) > 1) else 0,
                             w_smem_rel=int(TUNE['qkv_smem_rel']) if TUNE['qkv_smem_blk'] else 1)
        out['pack_qkv'] = _compile_packer(_packer(1, gem_qkv), 1)
        out['gemm_qkv_packed'] = _compile(
            gem_qkv,
            _flat(BFloat16, hidden * u_width),
            _flat(BFloat16, K.MMA_ROWS_B * hidden),
            _flat(BFloat16, M * u_width))
    rgroups = (M + K.MMA_ROWS_B - 1) // K.MMA_ROWS_B
    if TUNE['rg_pack'] & 1 and not rg1 and 'gemm5_qkv' not in out:
        ifold = bool(TUNE['qkv_ifold'])
        gem_qkv = K.Bf16Gemm(M, 1, u_width, hidden, TUNE['qkv'], True, fold=bool(TUNE['rgf'] & 1) and not ifold,
                             pf_depth=TUNE['qkv_pf'], wseg=TUNE['qkv_ws'],
                             wdepth=(TUNE['qkv_ifold_wd'] if ifold and TUNE['qkv_ifold_wd'] else TUNE['qkv_wd']), ifold=ifold,
                             w_l2=TUNE['w_l2'] & 1,
                             w_interleave=(bool(TUNE['qkv_wil']) or bool(TUNE['qkv_smem_blk'])) and not TUNE['w_l2'] and not ifold and not (TUNE['rgf'] & 1) and TUNE['qkv_ws'] > 1,
                             w_smem=int(TUNE['qkv_smem']) if (not TUNE['w_l2'] and not TUNE['qkv_wil'] and not TUNE['qkv_smem_blk'] and not ifold and not (TUNE['rgf'] & 1) and TUNE['qkv_ws'] > 1) else 0,
                             w_smem_blk=int(TUNE['qkv_smem_blk']) if (not TUNE['w_l2'] and not ifold and not (TUNE['rgf'] & 1) and TUNE['qkv_ws'] > 1) else 0,
                             w_smem_rel=int(TUNE['qkv_smem_rel']) if TUNE['qkv_smem_blk'] else 1)
        out['pack_qkv'] = _compile_packer(_packer(rgroups, gem_qkv), rgroups)
        out['gemm_qkv_packed'] = _compile(
            gem_qkv,
            _flat(BFloat16, hidden * u_width),
            _flat(BFloat16, rgroups * K.MMA_ROWS_B * hidden),
            _flat(BFloat16, M * u_width))
    if TUNE['qkv_fpack'] and 'pack_qkv' in out and 'gemm_qkv_packed' in out and not TUNE['qkv_direct']:
        gem = K.Bf16Gemm(M, 1, u_width, hidden, TUNE['qkv'], True, pf_depth=TUNE['qkv_pf'], wseg=TUNE['qkv_ws'],
                         wdepth=(TUNE['qkv_wd_rg1'] or TUNE['qkv_wd']) if rg1 else TUNE['qkv_wd'])
        fp = K.FusedPackQkv(gem, hidden, M)
        out.pop('pack_qkv'); out.pop('gemm_qkv_packed')
        out['pack_gemm_qkv'] = _compile(fp, _flat(BFloat16, M * hidden), _flat(BFloat16, rgroups * K.MMA_ROWS_B * hidden),
                                        _flat(BFloat16, hidden * u_width), _flat(BFloat16, M * u_width), _flat(Int32, fp.NF, align=4))
        out['fpack_flags'] = fp.NF
    if TUNE['qkv_direct'] and 'gemm5_qkv' not in out:
        out.pop('pack_qkv', None)
        out.pop('gemm_qkv_packed', None)
        out['gemm_qkv'] = _compile(
            K.Bf16Gemm(M, 1, u_width, hidden, TUNE['qkv'], True, hidden, 0, wseg=TUNE['qkv_ws'], wdepth=TUNE['qkv_wd'],
                       clamp=True),
            _flat(BFloat16, hidden * u_width), _flat(BFloat16, M * hidden), _flat(BFloat16, M * u_width))
    prod_q2 = bool(TUNE['prod_pack'] & 1) and 'gemm5_q2' not in out
    prod_o = bool(TUNE['prod_pack'] & 2) and 'gemm5_o' not in out
    swap_o = bool(TUNE['o_swap']) and not rg1
    assert not swap_o or prod_o, 'o_swap requires producer packing and a warp-MMA output projection'
    q2o_ws = 1 if rg1 else TUNE['q2o_ws']
    q2o_pipe = int(TUNE['q2o_pipe'])
    q2o_wd = q2o_pipe if q2o_pipe else TUNE['q2o_wd']
    sf = int(TUNE['q2o_sfold']) if (not rg1 or TUNE['q2o_sfold'] & 8) else 0
    sf_ws, sf_bd = int(TUNE['q2o_sfold_ws_rg1'] if rg1 else TUNE['q2o_sfold_ws']), int(TUNE['q2o_sfold_bd'])
    sf_reg = bool(TUNE['q2o_sfold_reg'])                # weights hoisted into registers instead of the cp.async stage
    sf_hoist = int(TUNE['q2o_sfold_hoist'])             # register form: fragments issued pre-wait (0 = all)
    assert not (sf & 4) or (TUNE['vc_clamp'] and not TUNE['vc_hoist'] and not vc_tf), 'q2o_sfold bit 2 needs the clamped vc'
    if prod_q2:
        out['gemm_q2_packed'] = _compile(
            K.Bf16Gemm(M, 1, v_width, q_lora, TUNE['q2_rg1'] if rg1 else TUNE['q2'], True, fold=bool(TUNE['rgf'] & 2),
                       wseg=sf_ws if sf & 1 else q2o_ws, wdepth=q2o_wd, ifold=bool(TUNE['q2o_ifold'] & 1) and not rg1,
                       force_ws=bool(q2o_pipe) and not (TUNE['q2o_ifold'] & 1 and not rg1),
                       sfold=bool(sf & 1), sfold_bd=sf_bd, sfold_reg=sf_reg, sfold_hoist=sf_hoist),
            _flat(BFloat16, q_lora * v_width),
            _flat(BFloat16, rgroups * K.MMA_ROWS_B * q_lora),
            _flat(BFloat16, M * v_width))
    elif TUNE['rg_pack'] & 2 and not rg1 and 'gemm5_q2' not in out:
        out['pack_q2'] = _compile(K.PackRowsBf16(rgroups, q_lora, M),
                                  _flat(BFloat16, M * q_lora),
                                  _flat(BFloat16, rgroups * K.MMA_ROWS_B * q_lora))
        out['gemm_q2_packed'] = _compile(
            K.Bf16Gemm(M, 1, v_width, q_lora, TUNE['q2'], True, fold=bool(TUNE['rgf'] & 2),
                       wseg=q2o_ws, wdepth=TUNE['q2o_wd']),
            _flat(BFloat16, q_lora * v_width),
            _flat(BFloat16, rgroups * K.MMA_ROWS_B * q_lora),
            _flat(BFloat16, M * v_width))
    if prod_o:
        out['gemm_vc_packed_out'] = _compile(
            K.Bf16Gemm(M, H, v_dim, kv_lora, TUNE['vc_rg1'] if rg1 else TUNE['vc'], True, H * kv_lora, kv_lora,
                       packed_out=not swap_o, packed_a_out=swap_o, tf=vc_tf, clamp=bool(TUNE['vc_clamp']),
                       hoist_b=bool(TUNE['vc_hoist']), sfold=bool(sf & 4),
                       sfold_bd=min(sf_bd, kv_lora // (K.BF_K * (TUNE['vc_rg1'] if rg1 else TUNE['vc']))),
                       sfold_reg=sf_reg, sfold_hoist=sf_hoist),
            _flat(BFloat16, H * v_dim * kv_lora), _flat(BFloat16, M * H * kv_lora),
            _flat(BFloat16, rgroups * K.MMA_ROWS_B * o_in))
        output_gemm = (K.Bf16GemmPackedSwap(M, hidden, o_in, TUNE['o']) if swap_o else
                       K.Bf16Gemm(M, 1, hidden, o_in, TUNE['o_rg1'] if rg1 else TUNE['o'], True,
                                  fold=bool(TUNE['rgf'] & 4), wseg=sf_ws if sf & 2 else q2o_ws, wdepth=q2o_wd,
                                  ifold=bool(TUNE['q2o_ifold'] & 2) and not rg1,
                                  force_ws=bool(q2o_pipe) and not (TUNE['q2o_ifold'] & 2 and not rg1),
                                  sfold=bool(sf & 2), sfold_bd=sf_bd, sfold_reg=sf_reg, sfold_hoist=sf_hoist))
        out['gemm_o_packed'] = _compile(
            output_gemm,
            _flat(BFloat16, hidden * o_in), _flat(BFloat16, rgroups * K.MMA_ROWS_B * o_in),
            _flat(BFloat16, M * hidden))
        if TUNE['tail_fused'] and rg1 and not swap_o and not (sf & 4) and not (sf & 2) and not q2o_pipe:
            vc_obj = K.Bf16Gemm(M, H, v_dim, kv_lora, TUNE['vc_rg1'], True, H * kv_lora, kv_lora, packed_out=True,
                                clamp=bool(TUNE['vc_clamp']), hoist_b=bool(TUNE['vc_hoist']))
            fvo = K.FusedVcO(vc_obj, output_gemm)
            out.pop('gemm_vc_packed_out'); out.pop('gemm_o_packed')
            out['tail_fused'] = _compile(fvo, _flat(BFloat16, H * v_dim * kv_lora), _flat(BFloat16, M * H * kv_lora),
                                         _flat(BFloat16, rgroups * K.MMA_ROWS_B * o_in), _flat(BFloat16, hidden * o_in),
                                         _flat(BFloat16, M * hidden), _flat(Int32, fvo.NF, align=4))
            out['tail_flags'] = fvo.NF
        if swap_o:
            out['pack_w_o'] = _compile(K.PackWeightBf16B(hidden, o_in),
                                       _flat(BFloat16, hidden * o_in), _flat(BFloat16, hidden * o_in))
    nss = (q_lora + kv_lora) // 128
    out['sumsq'] = _compile(K.SumSquares(M, u_width, nss), _flat(BFloat16, M * u_width), _flat(Float32, M * nss))
    out['latent_norms'] = _compile(
        K.LatentNorms(M, q_lora, kv_lora, rope, md['eps'], spec.KV_ROW_BYTES),
        _flat(BFloat16, M * u_width), _flat(Float32, M * nss), _flat(Float32, q_lora + kv_lora),
        _flat(Float32, cap * rope), _flat(Int64, M, align=8), _flat(BFloat16, M * q_lora),
        _flat(Float8E4M3FN, cap * spec.KV_ROW_BYTES))
    assert not prod_q2 or (TUNE['ln2w'] and q_lora == 2048 and kv_lora + rope <= 1024), \
        'prod_pack bit 0 stores the packed q latent from LatentNorms2W (ln2w != 0) only'
    if q_lora == 2048 and kv_lora + rope <= 1024:
        ln2 = (K.LatentNorms2W(M, q_lora, kv_lora, rope, md['eps'], spec.KV_ROW_BYTES, TUNE['ln2w'], ql_packed=prod_q2)
               if TUNE['ln2w'] else K.LatentNorms2(M, q_lora, kv_lora, rope, md['eps'], spec.KV_ROW_BYTES))
        ql_len = rgroups * K.MMA_ROWS_B * q_lora if prod_q2 else M * q_lora   # producer-packed operand | row-major
        ln2_fakes = (_flat(BFloat16, M * u_width), _flat(Float32, q_lora + kv_lora), _flat(Float32, cap * rope), _flat(Int64, M, align=8),
                     _flat(BFloat16, ql_len), _flat(Float8E4M3FN, cap * spec.KV_ROW_BYTES))
        out['latent_norms2'] = _compile(ln2, *ln2_fakes)
        if TUNE['wk_in_norms']:
            wk_packed = bool(TUNE['wk_pack'] & 1) and ('pack_qkv' in out or 'pack_gemm_qkv' in out)
            wk_pipe = TUNE['wk_pipe'] if TUNE['wk_pack'] & 2 else 0
            wk_gem = (K.Bf16Gemm(M, 1, kg_width, hidden, ln2.BLOCK // 32, True) if wk_packed
                      else K.Bf16Gemm(M, 1, kg_width, hidden, ln2.BLOCK // 32, True, hidden, 0,
                                      clamp=bool(TUNE['qkv_direct'])))
            wk_x = _flat(BFloat16, rgroups * K.MMA_ROWS_B * hidden) if wk_packed else _flat(BFloat16, M * hidden)
            out['norms_wk'] = _compile(K.FusedNormsWk(ln2, wk_gem, tf=bool(TUNE['tf'] & 2), pipe=wk_pipe), *ln2_fakes,
                                       _flat(BFloat16, kg_width * hidden), wk_x, _flat(BFloat16, M * kg_width))
    NCH = K.IndexScoresT5.NCH
    t5_fit = (M * ih) % NCH == 0 and (M * ih) // NCH >= 2         # M = 6 / 9: whole chunks, two in flight (unpadded)
    anym = bool(TUNE['scores_anym']) and TUNE['scores_dense'] in (4, 5) and bool(TUNE['scores_pers2']) and cap > 16384
    dense_ok = t5_fit or anym
    dense_q = bool(TUNE['scores_dense']) and cap > topk and dense_ok   # 1K builds stay byte-identical
    iq_rows = max(2, -(-(M * ih) // NCH)) * NCH if (dense_q and not t5_fit) else M * ih
    out['iq8_len'] = iq_rows * idim
    out['index_query'] = _compile(
        K.IndexQuery(M, ih, idim, rope, v_width, H * (nope + rope), kg_width, idim, md['gate_scale'], dense=dense_q),
        _flat(BFloat16, M * v_width), _flat(BFloat16, M * kg_width), _flat(Float32, cap * rope), _flat(Int64, M, align=8),
        _flat(Float32, 1, align=4), _flat(Float8E4M3FN, iq_rows * idim), _flat(Float32, M * ih))
    out['index_key'] = _compile(
        K.IndexKey(M, idim, rope, kg_width, md['ln_eps'], spec.PAGE, page_bytes),
        _flat(BFloat16, M * kg_width), _flat(Float32, idim), _flat(Float32, idim), _flat(Float32, cap * rope),
        _flat(Int64, M, align=8), _flat(Float32, 1, align=4), _flat(Float8E4M3FN, cap // spec.PAGE * page_bytes),
        _flat(Float32, cap // spec.PAGE * page_bytes // 4))
    out['index_query_key'] = _compile(
        K.IndexQueryKey(M, ih, idim, rope, v_width, H * (nope + rope), kg_width, idim,
                        md['gate_scale'], md['ln_eps'], spec.PAGE, page_bytes, dense=dense_q),
        _flat(BFloat16, M * v_width), _flat(BFloat16, M * kg_width), _flat(Float32, idim),
        _flat(Float32, idim), _flat(Float32, cap * rope), _flat(Int64, M, align=8),
        _flat(Float32, 1, align=4), _flat(Float8E4M3FN, iq_rows * idim), _flat(Float32, M * ih),
        _flat(Float8E4M3FN, cap // spec.PAGE * page_bytes), _flat(Float32, cap // spec.PAGE * page_bytes // 4))
    out['mla_query'] = _compile(
        K.MlaQuery(M, H, kv_lora, nope, rope, v_width),
        _flat(BFloat16, M * H * kv_lora), _flat(BFloat16, M * v_width), _flat(Float32, cap * rope), _flat(Int64, M, align=8),
        _flat(Float8E4M3FN, M * H * (kv_lora + rope)))
    row = spec.KV_ROW_BYTES
    packed = topk // 32 * 256
    valid_max = min(cap, topk)                                # slots that can ever be valid (metadata only)
    if TUNE['mla_fused']:
        mla_T = int(TUNE['mla_fused_rg2'] or TUNE['mla_fused']) if not rg1 else int(TUNE['mla_fused'])
        mla_S = topk // mla_T
        mla_vc = int(TUNE['mla_vc'])                                  # 0 / 1 (split-K tail) / 2 (all-gather tail)
        assert not mla_vc or (TUNE['mla_push'] and (TUNE['prod_pack'] & 2)), 'mla_vc needs mla_push and the packed o_proj operand'
        mla_flat = bool(TUNE['mla_flat']) and (not TUNE['mla_flat_m9'] or not rg1)   # flat at every M, or at M > 8 only
        mla_C = 0 if mla_flat else int((TUNE['mla_cluster_rg2'] or TUNE['mla_cluster']) if not rg1 else TUNE['mla_cluster'])
        mla_P = 0 if mla_flat else int(TUNE['mla_push'])
        assert not (mla_flat and mla_vc), 'mla_flat: no vc tail'
        out['attn_mla'] = _compile(K.AttnMlaSplit(M, H, row, spec.KV_LATENT, topk, md['softmax_scale'], mla_T, valid_max,
                                                   cluster=mla_C, push=mla_P, vc=mla_vc, v_dim=v_dim,
                                                   bulk_gather=int(TUNE['mla_gather']), flat=mla_flat,
                                                   zero_dead=int(TUNE['mla_zero_dead'])),
                                   _flat(Float8E4M3FN, M * H * row), _flat(Int32, cap * row // 4), _flat(Int32, M * topk),
                                   _flat(Int64, M, align=8), _flat(BFloat16, M * H * spec.KV_LATENT),
                                   _flat(Float32, M * mla_S * H * spec.KV_LATENT), _flat(Float32, M * mla_S * 16), _flat(Int32, M, align=4),
                                   _flat(BFloat16, H * spec.KV_LATENT * v_dim),
                                   _flat(BFloat16, ((M + K.MMA_ROWS_B - 1) // K.MMA_ROWS_B) * K.MMA_ROWS_B * H * v_dim if mla_vc else M * H * spec.KV_LATENT))
        out['mla_splits'] = mla_S
        if mla_vc:
            out['mla_vc'] = True
    else:
        logits_cls = K.AttnLogitsH if TUNE['logits_hoist'] else K.AttnLogits
        out['attn_logits'] = _compile(logits_cls(M, H, row, topk, md['softmax_scale'], TUNE['logits'], valid_max, cap <= topk), _flat(Float8E4M3FN, M * H * row),
                                      _flat(Int32, cap * row // 4), _flat(Int32, M * topk), _flat(Float32, M * H * topk),
                                      _flat(Int64, M, align=8))
        digits = TUNE['digits']
        if TUNE['softmax4']:
            out['attn_softmax'] = _compile(K.AttnSoftmaxDigits4(M, H, topk, digits, valid_max), _flat(Float32, M * H * topk),
                                           _flat(Int32, M * topk), _flat(Int32, M * digits * packed // 4))
        elif TUNE['smax_pf'] or TUNE['smaxb']:                    # sel loads pre-wait, trigger first; smaxb overrides the block size
            out['attn_softmax'] = _compile(K.AttnSoftmaxDigitsP(M, H, topk, digits, valid_max, TUNE['smaxb']),
                                           _flat(Float32, M * H * topk), _flat(Int32, M * topk),
                                           _flat(Float8E4M3FN, M * digits * packed))
        else:
            out['attn_softmax'] = _compile(K.AttnSoftmaxDigits(M, H, topk, digits, valid_max), _flat(Float32, M * H * topk), _flat(Int32, M * topk),
                                           _flat(Float8E4M3FN, M * digits * packed))
        values_segs = TUNE['values'] if valid_max > 1536 else min(32, 2 * TUNE['values'])
        if TUNE['values_kind'] in (3, 4, 5):                        # transposing variants read the cache as Int32 words
            cls = {3: K.AttnValues3, 4: K.AttnValuesT, 5: K.AttnValuesTH}[TUNE['values_kind']]
            values_kw = {'tf': bool(TUNE['tf'] & 4)} if TUNE['values_kind'] == 5 else {}
            out['attn_values'] = _compile(cls(M, H, row, spec.KV_LATENT, topk, values_segs, digits, valid_max, **values_kw),
                                          _flat(Float8E4M3FN, M * digits * packed),
                                          _flat(Int32, cap * row // 4), _flat(Int32, M * topk), _flat(Int64, M, align=8),
                                          _flat(BFloat16, M * H * spec.KV_LATENT))
        else:
            out['attn_values'] = _compile(K.AttnValues(M, H, row, spec.KV_LATENT, topk, values_segs, digits, valid_max),
                                          _flat(Float8E4M3FN, M * digits * packed),
                                          _flat(Float8E4M3FN, cap * row), _flat(Int32, M * topk), _flat(Int64, M, align=8),
                                          _flat(BFloat16, M * H * spec.KV_LATENT))
        if TUNE['no_softmax']:
            n_tiles = (valid_max + 15) // 16
            out['attn_logits_stats'] = _compile(K.AttnLogitsStats(M, H, row, topk, md['softmax_scale'], TUNE['logits'], valid_max),
                                                _flat(Float8E4M3FN, M * H * row), _flat(Int32, cap * row // 4), _flat(Int32, M * topk),
                                                _flat(Float32, M * H * topk), _flat(Float32, M * H * n_tiles * 2))
            if TUNE['no_softmax'] in (2, 3):
                # 3 = the two-level statistics prologue (warp partials through shared memory, one barrier; fewer live
                # registers than 2's quad-direct burst -- kernels.AttnValuesStatsTH.__init__)
                out['attn_values_stats'] = _compile(K.AttnValuesStatsTH(M, H, row, spec.KV_LATENT, topk, values_segs, digits, valid_max,
                                                                        two_level=TUNE['no_softmax'] == 3),
                                                    _flat(Float32, M * H * topk), _flat(Float32, M * H * n_tiles * 2),
                                                    _flat(Int32, cap * row // 4), _flat(Int32, M * topk), _flat(Int64, M, align=8),
                                                    _flat(BFloat16, M * H * spec.KV_LATENT))
            else:
                out['attn_values_stats'] = _compile(K.AttnValuesStats(M, H, row, spec.KV_LATENT, topk, values_segs, digits, valid_max),
                                                    _flat(Float32, M * H * topk), _flat(Float32, M * H * n_tiles * 2),
                                                    _flat(Float8E4M3FN, cap * row), _flat(Int32, M * topk), _flat(Int64, M, align=8),
                                                    _flat(BFloat16, M * H * spec.KV_LATENT))
    if cap > topk:
        fx_budget = topk if (TUNE['fx'] and (cap <= 16384 or K.SHORTK or fused is not None) and TUNE['topk'] in (3, 4, 5, 6)) else 0
        # the ints the pass zeroes at its entry: HHF under fused_rs, the rs3 histogram under rs3, none otherwise
        # ss: the sampling select's HHF is zeroed only over its flags / counts / diag prefix (samples and candidate regions
        # are written before they are read)
        zhh = (fused.ZERO_TOTAL if isinstance(fused, K.TopKSample) else fused.TOTAL) if fused is not None else (K.RS3_HB * M if rs3 else 0)
        # pass_hist: the pass zeroes only [SYNC_OFF, TOTAL) -- the histograms [0, SYNC_OFF) are zeroed by FusedIndexKcMla (hh_zero);
        # t5q_dyn: and not the 16 counter / diag ints at SYNC_OFF either (FusedIndexKcMla zeroes them: the pass's CTAs grab from the counter)
        zoff = fused.SYNC_OFF if (fused is not None and getattr(fused, 'pass_hist', False)) else 0
        if K.T5Q_DYN and fused is not None:
            zoff += 16
        zhh = zhh - zoff
        if dense_q:                                   # scores_dense set AND M a multiple of 3 (see dense_ok)
            assert TUNE['topk'] in (3, 4, 5, 6), 'IndexScoresT5 emits digit planes only'
            if TUNE['scores_dense'] == 2 and cap > 16384 and M * ih == 192:
                scores_obj = K.IndexScoresT6(M, ih, idim, cap, spec.PAGE, page_bytes)
            elif (TUNE['scores_dense'] == 4 and cap > 16384 or TUNE['scores_dense'] == 5) and TUNE['scores_pers2'] and cap > 16384:
                scores_obj = K.IndexScoresT5Q(M, ih, idim, cap, spec.PAGE, page_bytes, forced_exit=fx_budget,
                                              zero_hh=zhh, G=TUNE['scores_pers2'],
                                              keys_fmt=fused is not None and (TUNE['keys_fmt'] in (1, 2) or TUNE['pass_hist'] in (2, 3, 4, 5, 6)),
                                              diag_off=(fused.SYNC_OFF + 8) if (fused is not None and TUNE['t5q_diag']) else 0,
                                              one_chunk=bool(M == 3 and TUNE['scores_m3_onechunk']),
                                              prefetch_a=bool(TUNE['scores_t5q_pf']),
                                              keys_min=(K.SS_KEYS_MIN if isinstance(fused, K.TopKSample) else
                                                        (topk if getattr(fused, 'short_keys', False) else 0)),   # binding rows: positions >= topk
                                              hist_min=(topk if (getattr(fused, 'short_keys', False) or getattr(fused, 'hist0', False))
                                                        else 16384),   # short_keys / hist0: every binding row gets a level-0 histogram
                                              pass_hist=bool(fused is not None and getattr(fused, 'pass_hist', False)),
                                              zero_off=zoff, hist_alias=TUNE['pass_hist'] == 4,
                                              dyn_ctr=(fused.SYNC_OFF + 1) if (K.T5Q_DYN and fused is not None) else -1)   # +8..+15 = the t5q_diag record
            elif (TUNE['scores_dense'] == 4 and cap > 16384 or TUNE['scores_dense'] == 5) and TUNE['scores_pers'] and cap > 16384:
                scores_obj = K.IndexScoresT5P(M, ih, idim, cap, spec.PAGE, page_bytes, forced_exit=fx_budget,
                                              zero_hh=zhh, G=TUNE['scores_pers'])
            elif (TUNE['scores_dense'] == 4 and cap > 16384 or TUNE['scores_dense'] == 5) and TUNE['scores_tmem']:
                scores_obj = K.IndexScoresT5C(M, ih, idim, cap, spec.PAGE, page_bytes, forced_exit=fx_budget,
                                              zero_hh=zhh)
                scores_obj.TMEM_COLS = TUNE['scores_tmem']
            elif TUNE['scores_dense'] == 4 and cap > 16384 or TUNE['scores_dense'] == 5:
                scores_obj = K.IndexScoresT5T(M, ih, idim, cap, spec.PAGE, page_bytes, forced_exit=fx_budget,
                                              zero_hh=zhh)
            elif TUNE['scores_dense'] >= 2 and cap > 16384:
                # late tmem alloc; 3 = T5L at BOTH M (persistent kills the topk overlap, t6whole)
                scores_obj = K.IndexScoresT5L(M, ih, idim, cap, spec.PAGE, page_bytes)
            else:
                scores_obj = K.IndexScoresT5(M, ih, idim, cap, spec.PAGE, page_bytes)
        elif TUNE['scores_smem'] and cap > 16384:
            scores_obj = K.IndexScoresS(M, ih, idim, cap, spec.PAGE, page_bytes, TUNE['topk'] in (3, 4, 5, 6))
        elif TUNE['scores_pf']:
            scores_obj = K.IndexScoresP(M, ih, idim, cap, spec.PAGE, page_bytes, TUNE['topk'] in (3, 4, 5, 6))
        elif TUNE['scores2']:
            scores_obj = K.IndexScores2(M, ih, idim, cap, spec.PAGE, page_bytes, TUNE['topk'] in (3, 4, 5, 6), rows_block=TUNE['scores2'] == 2)
        else:
            scores_obj = K.IndexScores(M, ih, idim, cap, spec.PAGE, page_bytes, TUNE['scores'], TUNE['topk'] in (3, 4, 5, 6),
                                       forced_exit=fx_budget, zero_hh=zhh)
        out['scores_takes_hh'] = isinstance(scores_obj, (K.IndexScoresT5T, K.IndexScores))   # T5P is a T5T
        assert not (rs3 or fused is not None) or out['scores_takes_hh'], 'rs3 / fused_rs need a pass kernel that zeroes HH'
        assert not isinstance(fused, K.TopKSample) or (isinstance(scores_obj, K.IndexScoresT5Q) and scores_obj.keys_min > 0), \
            'ss: the sampling select reads keys, which only the T5Q pass in keys_min mode writes'
        assert not (fused is not None and getattr(fused, 'pass_hist', False)) or (isinstance(scores_obj, K.IndexScoresT5Q) and scores_obj.pass_hist), \
            'pass_hist: the select expects the level-0 histograms from the T5Q pass'
        hh_fake = (_flat(Int32, fused.TOTAL if fused is not None else (M * K.RS3_HB if rs3 else M * cap)),) if out['scores_takes_hh'] else ()
        out['index_scores'] = _compile(scores_obj,
                                       _flat(Float8E4M3FN, iq_rows * idim),
                                       _flat(Float32, M * ih), _flat(Int32, cap // spec.PAGE * page_bytes // 4),
                                       _flat(Float32, cap // spec.PAGE * page_bytes // 4), _flat(Int64, M, align=8),
                                       _flat(Int32 if TUNE['topk'] in (3, 4, 5, 6) else Float32, M * cap), *hh_fake)
    if cap > topk:
        planes = TUNE['topk'] in (3, 4, 5, 6)                        # TopK3/TopKRS read digit planes from IndexScores
        # TopK / TopK2 / TopK3 all put the whole row in one block with a fixed slice per thread, which caps them
        # near 16K of capacity (TopK3: one 16-token tile per thread, <= 1024 tiles). The 100K points of this grid
        # have 6404 tiles per row, so they take TopK3M (TPT tiles per thread, same algorithm and same result).
        assert cap <= 16384 or planes, ('at 100K only the digit-plane top-k has a kernel that spans the row: '
                                        "set TUNE['topk'] = 3 (kernels.TopK3M)")
        if cap > 16384:
            topk_obj = K.TopK3M(M, cap, topk)
        elif planes:
            topk_obj = K.TopK3(M, cap, topk, fit=bool(TUNE['topk_fit']), look=bool(TUNE['topk_look']))
        else:
            topk_obj = {1: K.TopK, 2: K.TopK2}[TUNE['topk']](M, cap, topk)
        out['topk'] = _compile(topk_obj,
                               _flat(Int32 if planes else Float32, M * cap), _flat(Int64, M, align=8), _flat(Int32, M * topk))
        if TUNE['topk'] == 5 and cap > 16384:
            # 8-bit/level radix select (kernels.py "8-bit/level radix-select top-k"); count/scan/
            # emit and the CUT contract are the 16/16 TopKRS ones, only zero/hist/decide differ.
            nb = K.TopKRSBase(M, cap, topk).NB
            h8 = (_flat(Int32, M * cap), _flat(Int64, M, align=8), _flat(Int32, M * 4),
                  _flat(Int32, M * 4), _flat(Int32, M * 1024))
            out['topk_zero8'] = _compile(K.TopKRS8Zero(M, cap, topk), _flat(Int32, M * 1024))
            for lvl in range(4):
                out[f'topk_hist8_{lvl}'] = _compile(K.TopKRS8Hist(M, cap, topk, lvl), *h8)
                out[f'topk_decide8_{lvl}'] = _compile(K.TopKRS8Decide(M, cap, topk, lvl),
                                                      _flat(Int32, M * 1024), _flat(Int64, M, align=8),
                                                      _flat(Int32, M * 4), _flat(Int32, M * 4))
            tiles = cap // 16
            out['topk_count'] = _compile(K.TopKRSCountM(M, cap, topk), _flat(Int32, M * cap),
                                         _flat(Int64, M, align=8), _flat(Int32, M * 4), _flat(Int32, M * nb * 2),
                                         _flat(Int32, M * tiles))
            out['topk_emitf'] = _compile(K.TopKRSEmitF(M, cap, topk), _flat(Int64, M, align=8),
                                         _flat(Int32, M * 4), _flat(Int32, M * nb * 2), _flat(Int32, M * tiles),
                                         _flat(Int32, M * topk))
        if rs3:
            # 3-level radix select (kernels "3-level radix-select top-k"): hist0, hist1(+dec0), hist2(+dec1), decide2,
            # then the unchanged TopKRSCountM / TopKRSEmitF; HH (M * RS3_HB ints) is zeroed by the score pass.
            nb = K.TopKRSBase(M, cap, topk).NB
            h3 = (_flat(Int32, M * cap), _flat(Int64, M, align=8), _flat(Int32, M * 4), _flat(Int32, M * K.RS3_HB))
            if rs3k:
                out['topk_hist3_0'] = _compile(K.TopKRS3Hist0K(M, cap, topk), *h3, _flat(Int32, M * topk))
                out['rs3k'] = True
            else:
                out['topk_hist3_0'] = _compile(K.TopKRS3Hist(M, cap, topk, 0), *h3)
            for lvl in (1, 2):
                out[f'topk_hist3_{lvl}'] = _compile(K.TopKRS3Hist(M, cap, topk, lvl), *h3)
            out['topk_decide3'] = _compile(K.TopKRS3Decide(M, cap, topk), _flat(Int32, M * K.RS3_HB),
                                           _flat(Int64, M, align=8), _flat(Int32, M * 4), _flat(Int32, M * 4))
            tiles = cap // 16
            out['topk_count'] = _compile(K.TopKRSCountM(M, cap, topk), _flat(Int32, M * cap),
                                         _flat(Int64, M, align=8), _flat(Int32, M * 4), _flat(Int32, M * nb * 2),
                                         _flat(Int32, M * tiles))
            out['topk_emitf'] = _compile(K.TopKRSEmitF(M, cap, topk), _flat(Int64, M, align=8),
                                         _flat(Int32, M * 4), _flat(Int32, M * nb * 2), _flat(Int32, M * tiles),
                                         _flat(Int32, M * topk))
        elif fused is not None:
            out['topk_fused'] = _compile(fused, _flat(Int32, M * cap), _flat(Int64, M, align=8),
                                         _flat(Int32, M * topk), _flat(Int32, fused.TOTAL),
                                         _flat(Int32, cap * spec.KV_ROW_BYTES // 4))
            out['fused_total'] = fused.TOTAL
        elif TUNE['topk'] == 6 and cap > 16384:
            # decide-fold 8-bit radix select (kernels.TopKRS8HistF): hist levels 1-3 fold the
            # previous level's decide in as a redundant per-block prologue, removing three
            # decide launches; level-0 hist, decide 3, CountM and EmitF are the topk=5 kernels
            # unchanged, so cuts, count and selection are bit-identical to topk=5.
            nb = K.TopKRSBase(M, cap, topk).NB
            h8 = (_flat(Int32, M * cap), _flat(Int64, M, align=8), _flat(Int32, M * 4),
                  _flat(Int32, M * 4), _flat(Int32, M * 1024))
            if TUNE['shortk']:
                out['topk_prefix_zero'] = _compile(K.TopK3PrefixZero(M, cap, topk),
                    _flat(Int32, M * cap), _flat(Int64, M, align=8),
                    _flat(Int32, M * topk), _flat(Int32, M * 1024))
            else:
                out['topk_zero8'] = _compile(K.TopKRS8Zero(M, cap, topk), _flat(Int32, M * 1024))
            out['topk_hist8_0'] = _compile(K.TopKRS8Hist(M, cap, topk, 0), *h8)
            for lvl in (1, 2, 3):
                out[f'topk_histf_{lvl}'] = _compile(K.TopKRS8HistF(M, cap, topk, lvl), *h8)
            out['topk_decide8_3'] = _compile(K.TopKRS8Decide(M, cap, topk, 3),
                                             _flat(Int32, M * 1024), _flat(Int64, M, align=8),
                                             _flat(Int32, M * 4), _flat(Int32, M * 4))
            tiles = cap // 16
            out['topk_count'] = _compile(K.TopKRSCountM(M, cap, topk), _flat(Int32, M * cap),
                                         _flat(Int64, M, align=8), _flat(Int32, M * 4), _flat(Int32, M * nb * 2),
                                         _flat(Int32, M * tiles))
            out['topk_emitf'] = _compile(K.TopKRSEmitF(M, cap, topk), _flat(Int64, M, align=8),
                                         _flat(Int32, M * 4), _flat(Int32, M * nb * 2), _flat(Int32, M * tiles),
                                         _flat(Int32, M * topk))
        if TUNE['topk'] == 4 and cap > 16384:
            nb = K.TopKRSBase(M, cap, topk).NB
            hist = (_flat(Int32, M * cap), _flat(Int64, M, align=8), _flat(Int32, M * 4), _flat(Int32, M * 65536))
            out['topk_zero'] = _compile(K.TopKRSZero(M, cap, topk), _flat(Int32, M * 65536), _flat(Int32, M * 65536))
            out['topk_hist1'] = _compile(K.TopKRSHist(M, cap, topk, 1), *hist)
            out['topk_decide1'] = _compile(K.TopKRSDecide(M, cap, topk, 1), _flat(Int32, M * 65536),
                                           _flat(Int64, M, align=8), _flat(Int32, M * 4), _flat(Int32, M * 65536))
            out['topk_hist2'] = _compile(K.TopKRSHist(M, cap, topk, 2), *hist)
            out['topk_decide2'] = _compile(K.TopKRSDecide(M, cap, topk, 2), _flat(Int32, M * 65536),
                                           _flat(Int64, M, align=8), _flat(Int32, M * 4), _flat(Int32, M * 65536))
            out['topk_count'] = _compile(K.TopKRSCount(M, cap, topk), _flat(Int32, M * cap),
                                         _flat(Int64, M, align=8), _flat(Int32, M * 4), _flat(Int32, M * nb * 2))
            out['topk_scan'] = _compile(K.TopKRSScan(M, cap, topk), _flat(Int32, M * nb * 2),
                                        _flat(Int64, M, align=8), _flat(Int32, M * 4), _flat(Int32, M * nb * 2),
                                        _flat(Int32, M * topk))
            out['topk_emit'] = _compile(K.TopKRSEmit(M, cap, topk), _flat(Int32, M * cap),
                                        _flat(Int64, M, align=8), _flat(Int32, M * 4), _flat(Int32, M * nb * 2),
                                        _flat(Int32, M * topk))
        out['key_planes'] = _compile(K.KeyPlanes(M, cap), _flat(Float32, M * cap), _flat(Int32, M * cap))
    if cap <= topk:
        out['forced_selection'] = _compile(K.ForcedSelection(M, topk), _flat(Int64, M, align=8), _flat(Int32, M * topk))
    if TUNE['fuse']:
        iqk = K.IndexQueryKey(M, ih, idim, rope, v_width, H * (nope + rope), kg_width, idim,
                              md['gate_scale'], md['ln_eps'], spec.PAGE, page_bytes, dense=dense_q)
        out['index_kc'] = _compile(
            K.FusedIndexKc(iqk, K.Bf16Gemm(M, H, kv_lora, nope, 4, True, v_width, nope + rope)),
            _flat(BFloat16, M * v_width), _flat(BFloat16, M * kg_width), _flat(Float32, idim),
            _flat(Float32, idim), _flat(Float32, cap * rope), _flat(Int64, M, align=8),
            _flat(Float32, 1, align=4), _flat(Float8E4M3FN, iq_rows * idim), _flat(Float32, M * ih),
            _flat(Float8E4M3FN, cap // spec.PAGE * page_bytes), _flat(Float32, cap // spec.PAGE * page_bytes // 4),
            _flat(BFloat16, H * kv_lora * nope), _flat(BFloat16, M * H * kv_lora))
        mla = K.MlaQuery(M, H, kv_lora, nope, rope, v_width)
        # index query/key + w_kc GEMM with FP8 attention-query output + query rope (+ forced selection at 1K): one launch
        # pass_hist: the launch also receives HHF (the select's scratch) and zeroes its histogram region; without the knob the
        # argument is the selection tensor (never touched: hh_zero = 0)
        ikm_hh = _flat(Int32, fused.TOTAL) if (fused is not None and getattr(fused, 'pass_hist', False)) else _flat(Int32, M * topk)
        out['ikm_takes_hhf'] = bool(fused is not None and getattr(fused, 'pass_hist', False))
        out['index_kc_mla'] = _compile(
            K.FusedIndexKcMla(iqk, K.Bf16Gemm(M, H, kv_lora, nope, 4, True, v_width, nope + rope, kv_lora + rope,
                                              clamp=bool(TUNE['kc_clamp'])), mla,
                              K.ForcedSelection(M, topk) if cap <= topk else
                              (K.ForcedSelection(M, topk, guarded=True) if (TUNE['fsel_kcmla'] and fused is not None) else None),
                              hh_zero=M if (fused is not None and getattr(fused, 'pass_hist', False)) else 0,
                              tf=bool(TUNE['tf'] & 8),
                              ctr_zero=fused.SYNC_OFF if (K.T5Q_DYN and fused is not None) else -1),
            _flat(BFloat16, M * v_width), _flat(BFloat16, M * kg_width), _flat(Float32, idim),
            _flat(Float32, idim), _flat(Float32, cap * rope), _flat(Int64, M, align=8),
            _flat(Float32, 1, align=4), _flat(Float8E4M3FN, iq_rows * idim), _flat(Float32, M * ih),
            _flat(Float8E4M3FN, cap // spec.PAGE * page_bytes), _flat(Float32, cap // spec.PAGE * page_bytes // 4),
            _flat(BFloat16, H * kv_lora * nope), _flat(Float8E4M3FN, M * H * (kv_lora + rope)), _flat(Int32, M * topk), ikm_hh)
        if TUNE['q2_kcmla'] and 'gemm_q2_packed' in out and prod_q2 and 'pack_q2' not in out:
            q2_obj = K.Bf16Gemm(M, 1, v_width, q_lora, TUNE['q2_rg1'] if rg1 else TUNE['q2'], True, fold=bool(TUNE['rgf'] & 2),
                                wseg=sf_ws if sf & 1 else q2o_ws, wdepth=q2o_wd, ifold=bool(TUNE['q2o_ifold'] & 1) and not rg1,
                                force_ws=bool(q2o_pipe) and not (TUNE['q2o_ifold'] & 1 and not rg1),
                                sfold=bool(sf & 1), sfold_bd=sf_bd, sfold_reg=sf_reg, sfold_hoist=sf_hoist)
            kc_obj = K.Bf16Gemm(M, H, kv_lora, nope, 4, True, v_width, nope + rope, kv_lora + rope, clamp=bool(TUNE['kc_clamp']))
            fq = K.FusedQ2KcMla(q2_obj, iqk, kc_obj, mla,
                                K.ForcedSelection(M, topk) if cap <= topk else
                                (K.ForcedSelection(M, topk, guarded=True) if (TUNE['fsel_kcmla'] and fused is not None) else None),
                                persist=TUNE['q2_kcmla'] == 2)
            out.pop('gemm_q2_packed'); out.pop('index_kc_mla')
            out['q2_kcmla'] = _compile(
                fq, _flat(BFloat16, q_lora * v_width), _flat(BFloat16, rgroups * K.MMA_ROWS_B * q_lora),
                _flat(BFloat16, M * v_width), _flat(BFloat16, M * kg_width), _flat(Float32, idim),
                _flat(Float32, idim), _flat(Float32, cap * rope), _flat(Int64, M, align=8),
                _flat(Float32, 1, align=4), _flat(Float8E4M3FN, iq_rows * idim), _flat(Float32, M * ih),
                _flat(Float8E4M3FN, cap // spec.PAGE * page_bytes), _flat(Float32, cap // spec.PAGE * page_bytes // 4),
                _flat(BFloat16, H * kv_lora * nope), _flat(Float8E4M3FN, M * H * (kv_lora + rope)), _flat(Int32, M * topk),
                _flat(Int32, fq.NF, align=4))
            out['q2k_flags'] = fq.NF
        mla_fakes = (_flat(BFloat16, M * H * kv_lora), _flat(BFloat16, M * v_width), _flat(Float32, cap * rope),
                     _flat(Int64, M, align=8), _flat(Float8E4M3FN, M * H * (kv_lora + rope)))
        if cap <= topk:
            out['mla_forced'] = _compile(K.FusedMlaForced(mla, K.ForcedSelection(M, topk)), *mla_fakes, _flat(Int32, M * topk))
        elif not dense_q:
            # unused by run_attention; its embedded IndexScores reads the lane-packed iq8, which
            # does not exist when scores_dense writes iq8 row-major -- skip rather than compile a trap
            out['mla_scores'] = _compile(
                K.FusedMlaScores(mla, K.IndexScores(M, ih, idim, cap, spec.PAGE, page_bytes, 1, TUNE['topk'] in (3, 4, 5, 6))), *mla_fakes,
                _flat(Float8E4M3FN, M * ih * idim), _flat(Float32, M * ih), _flat(Int32, cap // spec.PAGE * page_bytes // 4),
                _flat(Float32, cap // spec.PAGE * page_bytes // 4), _flat(Int32 if TUNE['topk'] in (3, 4, 5, 6) else Float32, M * cap))
    _CACHE[key] = out
    return out
