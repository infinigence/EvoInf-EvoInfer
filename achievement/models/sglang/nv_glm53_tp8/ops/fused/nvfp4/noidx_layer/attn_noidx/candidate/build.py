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

from ..attention_task import spec

from . import kernels as K
from . import kernels_shared as KS


class _Removed:

    def __init__(self, name):
        self._name = name

    def __getattr__(self, attr):
        raise ImportError(f'kernel variant module {self._name} is not shipped (TUNE flag selecting {attr} is off)')


KLU = _Removed('kernels_logits_umma')
KLS = _Removed('kernels_logits_swizzle')
KLD = _Removed('kernels_logits_divisible')
KFA = _Removed('kernels_fused_attn')
KCP = _Removed('kernels_kcpack')
KVU = _Removed('kernels_values_umma')
KVD = _Removed('kernels_values_divisible')
KQN = _Removed('kernels_qnorm')
KWL = _Removed('kernels_wl2')
KWT = _Removed('kernels_wtma')
KTG = _Removed('kernels_tg4')
KTGL = _Removed('kernels_tg4l')
KPK = _Removed('kernels_pkv')
KQ2N = _Removed('kernels_q2norm')

_CACHE = {}

PUSH_HID = 0
PUSH_SEAM_WORLD = 0
# pf (solution): the number of weight regions gemm_o's CTAs bulk-prefetch into L2 after their push (kernels.Bf16GemmUPush
# npf); candidate.PUSH_ADDR then carries 1 + 2 * PUSH_NPF Int64 words (multicast address, then (address, bytes) pairs)
PUSH_NPF = 0
PUSH_LOCAL = 0
QKV_SPLIT_WORLD = 0
QKV_SPLIT_RANK = 0
# v2: the winning split-K CTA multicasts its finished tile into the gather buffers from the epilogue
# (kernels.Bf16GemmUKSPush); candidate.GATHER_ADDR (Int64 [1]) carries the multicast byte base, and the gather kernel
# then only polls (GatherOp pushed mode)
QKV_SPLIT_PUSH = 0
# v3: no gather kernel at all -- gemm_q2's DMA_B warp and the fused latent-norm CTAs poll the LOCAL gather buffer (which
# is then gemm_q2's B operand / the norm CTAs' `u`) for the pushed tiles (kernels.Bf16GemmU gpoll); the seam kernel
# after gemm_o refills the buffer's rows with the sentinel. Needs QKV_SPLIT_PUSH.
QKV_SPLIT_FUSE = 0


def qkv_split_tiles(n_tiles: int, world: int, rank: int):
    """Column-tile range [t0, t1) of `rank` among `world` ranks over `n_tiles` tiles (the first ranks take one more)."""
    base, extra = divmod(n_tiles, world)
    t0 = rank * base + min(rank, extra)
    return t0, t0 + base + (1 if rank < extra else 0)

TUNE = {'qkv': 8, 'q2': 16, 'o': 8, 'qkv_rg': 24, 'q2_rg': 32, 'o_rg': 16, 'vc_rg': 16,
        # Iteration 38: thread-0 logits timestamp/SM-ID observer. Diagnostic
        # only; no acceptance timing or scheduling policy uses these records.
        'schedtrace': 0,
        # Iteration 13: permits isolated shared-memory / FP8 UMMA witnesses.
        # No operator dispatch changes; diagnostics are never called by a plan.
        'ummadiag': 0,
        # Iteration 22: TMA gather4 logits at long contexts, preserving
        # warp-MMA/reduction; independent stage witness precedes gates.
        'tg4': 0,
        # Iteration 23: isolated explicit-four-coordinate gather4 witness.
        # Diagnostic entry only; never selected by the operator plan.
        'tg4x': 0,
        # Iteration 26: isolated inline-PTX gather4 transport witness.
        # Descriptor export only; no operator dispatch changes.
        'tg4i': 0,
        'tg4l': 0,
        # Iteration 24: slot-ordered global KV buffer shared by logits/values.
        # One producer after latent_norms2, before q2; long contexts only.
        'pkv': 0,
        # Iteration 25: q2 epilogue reads the shared activation ring for
        # query 1/rms; appended CTAs perform key norm/RoPE/cache stores.
        'q2norm': 0,
        # Iteration 15: isolated FP8 pointer-divisibility witness only.
        # No operator dispatch change; diagnostic runner requires opt-in.
        'ummaaddr': 0,
        'values': 16, 'digits': 3, 'kc': 4, 'vc': 8, 'logits': 6,
        'values_kind': 6, 'softmax4': 0, 'pdl': 4, 'rms': 1024, 'rmsw': 768, 'logits_pf': 2,
        'ln2w': 512, 'rmsw_pf': 1, 'smax_pf': 1, 'smaxb': 512, 'tf': 8, 'vsplit': 0,
        'ln2q': 2,
        'q2_ea': 2,
        'nopn': 0,
        # qkv_pf (this turn's diagnostic): on the pre-normalized entry only, qkv's BF16
        # activation is a caller-owned graph input.  Let the UMMA DMA_B warp issue its
        # TMA reads without the incoming PDL wait, analogous to rmsw_pf's safe input
        # hoist.  Default off until both entries and graph replay are measured.
        'qkv_pf': 0,
        'ln2f': 0,
        'fa2_pfo': 0,
        'fa2_qs': 0,
        'fa2_trig': 0,
        'fa2_trig_m': 62,
        'fa2_pitch': 4,
        'fa2_lgsw': 0,
        'fa2_flag': 0,
        'kcf': 0, 'kcf_pc': 0, 'kcf_q2stages': 0,
        'kcq': 1,
        'kcq_pc': 0,
        'kcq_stages': 0, 'kcq_lazy': 0,
        'kcq_pf': 0,
        'kcq_m': 188,
        'm1_fa2': 2,
        'qkv_first': 0,
        'rmsw_vst': 1,
        'q2_wide': 0,
        'rgfuse': 0,
        'tail': 0,
        'tin': 0,
        'qkv_tail': 8, 'q2_tail': 16, 'o_tail': 4, 'vc_tail': 8,
        'ktail': 0, 'qkv_ks': 4, 'q2_ks': 4, 'o_ks': 4, 'vc_ks': 4,
        'umma': 15, 'umma1': 7, 'umma_stages': 10,
        'qkv_ck': 256, 'q2_ck': 256, 'o_ck': 256, 'vc_ck': 128,
        'w_tiled': 0,
        'uks_dsmem': 0,
        'nfold': 1,
        'rfold': 0,
        'rfold_m': 0,
        'rsm': 9,
        'rsm6_m': 0,
        'rsm7': 0,
        'rsm_ctav': 1,
        'rsm_nrs': 1,
        'rsm_ctaf': 0,
        'mv_smem': 0,
        'mv_tpc': 1,
        'mv_tpc_m': 1020,
        'mv_il': 1,
        'mv_slim': 0,
        'vo_fuse': 0,
        'po': 0, 'po_ck': 128, 'po_stages': 6, 'po_pf': 1, 'po_pf_delay': 0, 'po_fork': 0, 'po_nomerge': 0, 'po_mvseq': 1,
        'mv_mma': 2,
        'mv_tma': 0,
        'mv_bz': 8,
        'mv_wopf': 0,
        'm1_rsm9': 1,
        'mv_rb': 0,
        'mv_rows': 0,
        'mv_tc': 0, 'mv_tc_m': 0, 'mv_tc_trig': 0, 'mv_tc_minb': 0,
        'fa2_carve': 0, 'fa2_minb': 0,
        'hold': 0, 'hold_kb': 16, 'hold_us': 20, 'hold_at': 0,
        'fa2_gbar': 0,                                   # 1 = one word; 2 = tree (row words + root)
        'fa2_tail': 0, 'fa2_tail_m': 0, 'fa2_tail_mma': 0, 'fa2_tail_slab': 0,   # slab: 0 after the gather (the better one), 1 after P x V
        'fa2_wo': 0,   # hold_at: 0 = fork after gemm_qkv, 1 = fork right before the attention launch                   # fa2_minb: min_blocks_per_mp of the attention launch (kernels_fa2.FusedAttnRange)
        'nfold_m': 1022,
        'uks_par': 0,
        'rinv_pf': 0,
        'umma_pc': 0,
        'qfold': 1,
        'qkv_ksplit': 3,
        # qcta (codex20h iteration 18): one CTA-coherent split-K arrival
        # for qkv, preserving every partial and the fixed combine order.
        # Prerequisite for a later norm fusion; separately gated, default off.
        'qcta': 0,
        'qnorm': 0,
        # Iteration 20: otherwise idle UMMA warp 3 prefetches immutable
        # qkv/q2/o weight sectors beyond the TMA ring into L2. No new
        # operand, barrier, trigger or arithmetic. Separately gated.
        'wl2': 0,
        # Iteration 21: tile-level TMA L2 lookahead in warp 3; separate
        # descriptor, unchanged normal loads and synchronization.
        'wtma': 0,
        'q2_ksplit': 0,
        'o_ksplit': 0,
        'vwide': 0,
        # vumma (codex20h iteration 12): FP8 UMMA values over all three
        # probability digits, 64 latent columns and four deterministic
        # 512-slot partials. One launch; long contexts only; default off.
        'vumma': 0,
        # vummadiv: MN/K-major typed FP8 staging keeps the pointer swizzle;
        # structural values experiment, separately gated, default off.
        'vummadiv': 0,
        'vacp': 0,
        'vacp9': 0,
        'kcu': 0,
        'm1_rows': 2,
        'm1_nopad': 3,
        'selmask': 1,
        'lmask': 0,
        'lbound': 1,
        # lvg (codex20h iteration 5): one 16-byte key load per lane plus a
        # four-lane register transpose for AttnLogitsPHB's original fragments.
        # Requires the bounded, pre-wait logits path; default off pending gates.
        'lvg': 0,
        # lacp (codex20h iteration 6): bounded key strips go directly to
        # warp-owned shared memory through 16-byte cp.async; non-transposed
        # ldmatrix forms PHB's identical FP8 A fragments. New structural
        # gather experiment, mutually exclusive with lvg and default off.
        'lacp': 0,
        'lumma': 0,
        # Iteration 14: corrected FP8 UMMA logits. Typed copies keep the
        # shared-pointer swizzle lost by lumma's Int32 recasts. Default off.
        'lummasw': 0,
        # Iteration 16: UMMA logits with the iteration-15 validated aligned
        # pointer offsets; preserves the original swizzled shared pointers.
        'lummadiv': 0,
        # fattn (codex20h iteration 10): retain two reference 128-slot KV
        # tiles in one CTA across QK, online FP8 softmax and PV, then merge
        # the reference CTA partials. Long contexts only; default off.
        'fattn': 0,
        # vcswap (codex20h iteration 7): M=9 value projection puts all decode
        # rows in warp-MMA A and eight output columns in packed B. Four fixed
        # K segments, no row groups, BF16 weights. Default off pending gates.
        'vcswap': 0,
        # kcswap (codex20h iteration 8): M=9 absorbed query puts all decode
        # rows in warp-MMA A and weights in B; retains the fused FP8/RoPE
        # launch and its wait-then-trigger fence. Default off pending gates.
        'kcswap': 0,
        # kcpack (codex20h iteration 11): M=9 UMMA kc emits BF16-rounded,
        # packed FP8 and RoPE in the producer; the logits kernel is unchanged.
        'kcpack': 0,
        'spad': 1,
        'szero': 1,
        'sfree': 0,
        'fa2': 1, 'fa2_tok': 128,
        'fa2_ds': 0,
        'fa2_mv': 1,
        'fa2_online': 0,
        'iket': 0,
        'lzero': 1}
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


def umma_diagnostics():
    """Explicit diagnostic entry, outside run_attention and its timed call."""
    assert TUNE['ummadiag'] == 1, 'isolated UMMA diagnostics require ummadiag=1'
    from .kernels_umma_diag import UmmaWitness
    result = {}
    for kind in ('bf16', 'values', 'logits'):
        for scalar in ((True,) if kind == 'bf16' else (False, True)):
            obj = UmmaWitness(kind, scalar)
            dtype = BFloat16 if kind == 'bf16' else Float8E4M3FN
            name = kind + ('-scalar' if scalar else '-mirror')
            result[name] = _compile(obj, _flat(dtype, 64 * obj.depth),
                                    _flat(dtype, obj.n * obj.depth),
                                    _flat(Float32, 64 * obj.depth),
                                    _flat(Float32, obj.n * obj.depth),
                                    _flat(Float32, 64 * obj.n))
    # The accepted BF16 TMA/UMMA implementation is an independent control.
    result['bf16-shipped'] = _compile(K.Bf16GemmU(8, 64, 128, stages=2, cta_k=64),
                                     _flat(BFloat16, 64 * 128), _flat(BFloat16, 8 * 128),
                                     _flat(BFloat16, 8 * 64))
    return result


def gather4_diagnostic_kernel(cap, rows):
    """Opt-in isolated copy witness, outside run_attention and its timed call."""
    assert TUNE['tg4x'] == 1, 'isolated gather4 diagnostics require tg4x=1'
    from .kernels_tg4x import Gather4ExplicitWitness
    return Gather4ExplicitWitness(cap, rows)


def gather4_inline_diagnostic_kernel(cap, rows):
    """Opt-in instruction witness, outside run_attention and its timed call."""
    assert TUNE['tg4i'] == 1, 'isolated inline gather4 diagnostics require tg4i=1'
    from .kernels_tg4i import Gather4InlineWitness
    return Gather4InlineWitness(cap, rows)


def kernels_for(md, *, prenormalized=False, single_row=False):
    """dict of compiled kernels for one metadata dict (cached on the static dims)."""
    # Context controls these metadata dispatches, so distinguish their plans.
    key = tuple(sorted((k, v) for k, v in md.items() if k != 'context' or TUNE['vacp9'] or TUNE['lumma'] or TUNE['lummasw'] or TUNE['lummadiv'] or TUNE['fattn'] or TUNE['vumma'] or TUNE['vummadiv'] or TUNE['tg4'] or TUNE['pkv'])) + tuple(sorted(TUNE.items()))
    key = (key, prenormalized, single_row, PUSH_HID, PUSH_SEAM_WORLD, PUSH_NPF, PUSH_LOCAL, QKV_SPLIT_WORLD, QKV_SPLIT_RANK, QKV_SPLIT_PUSH,
           QKV_SPLIT_FUSE)
    hit = _CACHE.get(key)
    if hit is not None:
        return hit
    K.PDL = bool(TUNE['pdl'])                                 # read at trace time by every kernel
    from . import kernels_fa2 as _KF2
    _KF2.IKET = bool(TUNE['iket'])                             # diagnostic instrumentation, default off
    KS.IKET = bool(TUNE['iket'])
    K.IKET = bool(TUNE['iket'])
    K.PDL_PREFETCH = TUNE['pdl'] >= 2
    K.PDL_WK_NOWAIT = False                                   # no wk GEMM in this island
    K.PDL_GEMM_PF = TUNE['pdl'] >= 4                          # every Bf16Gemm: weight fragments before the wait
    K.PDL_LOGITS_PF = False                                   # forced-selection-only variant; the selection is an input
    K.PDL_TF = False
    tf = TUNE['tf']
    #                                                           4 = kc_mla (rope + kc GEMM), 8 = gemm_vc
    K.PDL_SCORES = True
    K.PDL_TOPK = True
    K.PDL_LOGITS = True
    M, hidden, q_lora, kv_lora, rope = md['M'], md['hidden'], md['q_lora'], md['kv_lora'], md['rope']
    H, nope, v_dim, topk, cap = md['local_heads'], md['nope'], md['v_dim'], md['topk'], md['capacity']
    u_width = q_lora + kv_lora + rope
    v_width = H * (nope + rope)                               # q_b output only (no fused indexer projection here)
    if TUNE['q2_wide']:
        assert TUNE['q2_wide'] > v_width and TUNE['q2_wide'] % 64 == 0
        assert TUNE['qfold'] and not any(TUNE[k] for k in ('qnorm', 'q2norm', 'kcu', 'kcswap', 'kcpack', 'ln2f',
                                                           'q2_ksplit', 'rgfuse', 'tail', 'tin')), \
            'q2_wide is a diagnostic on the shipped qfold q2 / kc_mla pair only'
        v_width = TUNE['q2_wide']
    o_in = H * v_dim
    out = {}
    if TUNE['q2_wide']:
        out['_q2wide'] = v_width                              # runtime marker AND the padded width (candidate/__init__.py)
    _nopad = bool(single_row) and bool(TUNE['m1_nopad'])
    if single_row and not _nopad:
        # M = 1 entry: `M` here is the PADDED row count (TUNE['m1_rows']); the plan below is the
        # ordinary plan at that M except that LatentNorms2W writes only row 0's cache row.
        assert M >= 2 and TUNE['ln2w'], 'single-row padding requires >= 2 compute rows and LatentNorms2W'
        out['pad_single_row'] = _compile(
            KS.PadSingleRow(hidden, topk, M),
            _flat(BFloat16, hidden), _flat(Int64, 1, align=8), _flat(Int32, topk),
            _flat(BFloat16, M * hidden), _flat(Int64, M, align=8), _flat(Int32, M * topk))

    _umma_sel = 0 if M < 2 else (TUNE['umma'] if M > K.MMA_ROWS_B else TUNE['umma1'])
    _nfold = not prenormalized and bool(TUNE['nfold']) and bool(_umma_sel & 1) \
        and (not TUNE['nfold_m'] or bool(TUNE['nfold_m'] & (1 << (1 if single_row else M))))
    # rfold (iteration 16): gemm_qkv's epilog computes the 1/rms itself — no RmsInv launch at
    # all; run_attention still allocates the FP32 [M] scratch the kernel writes and reads.
    _rfold = _nfold and (bool(TUNE['rfold']) or bool(TUNE['rfold_m'] & (1 << (1 if single_row else M))))
    _rsm = _nfold and bool(TUNE['rsm']) and not _rfold
    _rsm_cta = _rsm and (int(TUNE['rsm']) in (6, 7, 8, 9) or bool(TUNE['rsm6_m'] & (1 << (1 if single_row else M)))) \
        and not (single_row and bool(TUNE['m1_nopad']) and not TUNE['m1_rsm9'])
    _rsm_src_cs = _rsm_cta and single_row and bool(TUNE['m1_nopad']) and bool(TUNE['m1_rsm9'])
    _rsm_cta_v = {7: 2, 8: 3, 9: 4}.get(int(TUNE['rsm']), 2 if TUNE['rsm7'] else int(TUNE['rsm_ctav']))
    _rsm_cta_wide = _rsm_cta and _rsm_cta_v == 2                 # v2: the whole CTA per row
    _rsm_cta_cp = _rsm_cta and _rsm_cta_v == 3                   # v3: one vectorized copy per row slot
    _rsm_cta_rows = _rsm_cta and _rsm_cta_v == 4                 # v4: one norm CTA per row, counter publication
    assert not (_rsm and _rfold), 'rsm and rfold are alternative norm fusions'
    assert not (_rfold and single_row and TUNE['m1_nopad']), 'rfold reads mX, the unpadded plan\'s dummy staging buffer'
    assert not _rsm or TUNE['qkv_ksplit'] > 1, 'rsm needs the qkv split-K handoff'
    _qkvf = (bool(TUNE['qkv_first']) and TUNE['qkv_first'] != 4 and not prenormalized and not _nfold
             and bool(_umma_sel & 1) and TUNE['qkv_ksplit'] > 1 and not TUNE['ln2f'] and bool(TUNE['rmsw'])
             and bool(TUNE['rmsw_pf']))
    if _qkvf:
        assert TUNE['pdl'], 'qkv_first: the flag handshake needs PDL (rmsnorm must start while gemm_qkv waits)'
        assert not TUNE['qnorm'] and not TUNE['rsm'] and not TUNE['rfold'], 'qkv_first: the plain qkv instance only'
    if prenormalized:
        out['_prenormalized'] = True
    elif _rsm:
        out['_rsm'] = True                                    # skip the standalone RmsInv launch
    elif _nfold and _rfold:
        out['_rfold'] = True                                  # not a kernel: skip the RmsInv launch
    elif _nfold:
        rinv = (KS.RmsInvP if TUNE['rinv_pf'] else KS.RmsInv)(M, hidden, md['eps'])
        rinv.tf = bool(tf & 1)
        out['rmsinv'] = _compile(rinv, _flat(BFloat16, M * hidden), _flat(Float32, M))
    elif _qkvf:
        # the padded M = 1 plan reads the UNPADDED single row for every padded row (src_rows = 1): no dependency on
        # pad_single_row's `hidden` copy is left in the flag chain
        rcls = KS.RmsNormWF(M, hidden, md['eps'], TUNE['rmsw'], src_rows=1 if single_row else 0)
        rcls.tf = bool(tf & 1)
        out['_qkv_first'] = True                              # runtime marker (candidate/__init__.py): qkv, then rmsnorm
    else:
        rcls = (KS.RmsNormWP if TUNE['rmsw_pf'] else KS.RmsNormW)(M, hidden, md['eps'], TUNE['rmsw']) \
            if TUNE['rmsw'] else KS.RmsNorm(M, hidden, md['eps'], TUNE['rms'])
        rcls.tf = bool(tf & 1)
        if TUNE['rmsw'] and TUNE['rmsw_pf']:
            assert TUNE['rmsw_pf'] in (1, 2, 3, 4), 'rmsw_pf is 0 (RmsNormW) or the hoist level 1 / 2 / 3 / 4'
            rcls.level = int(TUNE['rmsw_pf'])
            rcls.vst = bool(TUNE['rmsw_vst'])
        out['rmsnorm'] = _compile(rcls, _flat(BFloat16, M * hidden), _flat(Float32, hidden),
                                  _flat(BFloat16, M * hidden))

    # Every GEMM of the call is a Tensor-Core BF16 GEMM (FP32 accumulate) in DIRECT mode: it reads its
    # row-major BF16 activation through a strided CuTe view. There is no activation quantizer
    # (rmsnorm's fused one, quant_o), no block-FP8 linear and no lane-packed activation left.
    # Direct mode is also what runs at M = 9: Bf16Gemm tiles M in row groups of MMA_ROWS_B = 8.
    # Seg counts are per row-group count (see the TUNE block): *_rg when the GEMMs run 2+ groups.
    multirow = M > K.MMA_ROWS_B
    # tail bit set: the main grid is the single-row-group shape again, so the gemm takes its
    # SINGLE-row seg count (measured best for 1-rgroup blocks); otherwise multirow takes *_rg.
    _tailbit = {'qkv': 1, 'q2': 2, 'o': 4, 'vc': 8}
    tailmask = TUNE['tail'] if multirow else 0
    tinmask = TUNE['tin'] if multirow else 0
    ktailmask = TUNE['ktail'] if multirow else 0
    assert (tailmask & tinmask) == 0, 'tail and tin are mutually exclusive per gemm'
    assert (ktailmask & (tailmask | tinmask)) == 0, 'ktail is mutually exclusive with tail/tin per gemm'

    def _segs(name):
        if multirow and ((tailmask | tinmask | ktailmask) & _tailbit[name]):
            return TUNE[name + '_tail']
        if multirow:
            return TUNE[name + '_rg']
        return TUNE[name]
    #        batch  n_out     K                     activation (row-major)   width        head stride
    bf = {'qkv': (1, u_width, hidden, hidden, 0),                       # pre                  [M, hidden]
          'q2': (1, v_width, q_lora, q_lora, 0),                        # q latent             [M, q_lora]
          'o': (1, hidden, o_in, o_in, 0),                              # value projection out [M, H * v_dim]
          'vc': (H, v_dim, kv_lora, H * kv_lora, kv_lora)}              # attention output     [M, H, kv_lora]
    kt_scratch = {}
    uks_scratch = {}                                          # UMMA split-K scratch sizes, per gemm
    wt_tiled = {}
    _wt_bit = {'qkv': 1, 'q2': 2, 'o': 4}
    assert not (TUNE['w_tiled'] & 2), 'w_tiled bit 2 (q2) is not wired: the q2 instances keep the plain weight layout'

    def _uks_scratch(gem, uks):
        # split-K scratch: FP32 tile partials + the per-(tile, epilog thread) semaphore
        # (must be zeroed at setup; every launch re-arms it)
        planes = 2 if gem.rsm else 1                         # accumulator and norm partials
        extra = (384 + gem.blocks * uks * int(getattr(gem, 'nr_stride', 1))) if getattr(gem, 'rsm_cta', False) else 0
        return planes * gem.blocks * uks * gem.cta_m * gem.cta_n, gem.blocks * 128 + extra
    ummamask = _umma_sel                                      # 0 at M < 2 (see the M = 1 note above)
    assert (ummamask & ~15) == 0, 'umma bits: 1=qkv, 2=q2, 4=o, 8=vc'
    assert (ummamask & (tailmask | tinmask | ktailmask)) == 0, 'umma replaces the whole gemm'
    _qfold = bool(TUNE['qfold']) and bool(ummamask & 2)
    _qnorm = bool(TUNE['qnorm']) and not single_row
    _q2norm = bool(TUNE['q2norm']) and not single_row
    _ln2f = bool(TUNE['ln2f'])
    if _ln2f:
        assert _qfold and TUNE['ln2w'] and not _nfold and not (_qnorm or _q2norm) and TUNE['qkv_ksplit'] > 1 \
            and (ummamask & 1) and TUNE['qkv_ck'] == 256 and not (TUNE['wl2'] or TUNE['wtma'] or TUNE['qcta']), \
            'ln2f requires the shipped qfold / ln2w / qkv split-K UMMA chain with nfold off'
    if _q2norm:
        assert M in (6, 9) and _qfold and TUNE['q2_ck'] == 256
        assert TUNE['q2_ksplit'] == 0 and TUNE['ln2w'] == 512
        assert not any(TUNE[key] for key in ('qnorm', 'wl2', 'wtma', 'pkv', 'kcu'))
        assert not (tf & 4), 'q2norm requires the kc cache-publication fence'
        out['_q2norm'] = True
    _wl2 = bool(TUNE['wl2']) and not single_row
    _wtma = bool(TUNE['wtma']) and not single_row
    assert not (_wl2 and _wtma), 'wl2 and wtma are alternative lookahead mechanisms'
    if _wl2 or _wtma:
        assert M in (6, 9) and _nfold and _qfold and (ummamask & 7) == 7
        assert TUNE['qkv_ksplit'] == 3 and not (TUNE['q2_ksplit'] or TUNE['o_ksplit'])
        assert not (_qnorm or _rfold or _rsm or TUNE['qcta'])
        assert all(TUNE[name + '_ck'] == 256 for name in ('qkv', 'q2', 'o'))
        out['_wtma' if _wtma else '_wl2'] = True
    if _qnorm:
        assert M in (6, 9) and _nfold and _qfold and TUNE['qkv_ksplit'] == 3
        assert not (_rfold or _rsm or TUNE['qcta'] or (tf & 4) or TUNE['kcu'])
        assert TUNE['ln2w'] == 512 and TUNE['spad'] and TUNE['szero']
    _m1_fused = not single_row or bool(TUNE['m1_fa2'])      # the padded M = 1 plan may take the fused chain (m1_fa2)
    # The reassociation probe is scoped to the real M>=2 plans.  Keep the padded
    # M=1 adapter on its proven MergeVcRange path even when the probe disables
    # fa2_mv for the other widths; its no-pad contract relies on that path.
    _fa2mv = bool(TUNE['fa2']) and _m1_fused and (bool(TUNE['fa2_mv']) or
                                                  (single_row and bool(TUNE['vo_fuse'])))
    _vo_fuse = bool(TUNE['vo_fuse']) and bool(TUNE['fa2']) and _m1_fused and not _fa2mv and not single_row
    if _vo_fuse:
        assert not TUNE['fa2_flag'] and not TUNE['fa2_online']
    _kcf_m = bool(TUNE['kcf'] & (1 << M)) and bool(TUNE['fa2']) and not single_row
    assert not _kcf_m or (TUNE['ln2q'] == 2 and not any(TUNE[k] for k in ('kcu', 'kcswap', 'kcpack', 'fa2_ds', 'fa2_online'))), \
        'kcf is the H44 fusion on the shipped ln2q=2 / fa2 chain'
    _po = bool(TUNE['po']) and bool(TUNE['fa2']) and _m1_fused and _fa2mv and bool(ummamask & 4) and not _vo_fuse \
        and TUNE['o_ksplit'] <= 1 and not _wtma and not _wl2
    for name, (batch, n_out, kin, width, hstride) in bf.items():
        if _vo_fuse and name in ('vc', 'o'):
            # The probe replaces both linears by `gemm_vo` below.
            continue
        if _po and name == 'o':
            continue                                          # po: Bf16GemmUO, compiled in the fa2 block below
        if name == 'vc' and _fa2mv:
            assert not TUNE['vcswap'] and not ((tailmask | tinmask | ktailmask) & 8)
            continue
        if name == 'vc' and TUNE['vcswap'] and M == 9 and not single_row:
            assert not ((tailmask | tinmask | ktailmask) & 8), 'vcswap replaces the whole value projection'
            out['pack_w_vc'] = _compile(K.PackWeightBf16B(batch, n_out, kin),
                                         _flat(BFloat16, batch * n_out * kin), _flat(BFloat16, batch * n_out * kin))
            gem = K.Bf16GemmVcSwap(M, batch, n_out, kin)
            gem.tf = bool(tf & 8)
            out['gemm_vc'] = _compile(gem, _flat(BFloat16, batch * n_out * kin), _flat(BFloat16, M * width),
                                      _flat(BFloat16, M * batch * n_out))
            out['_vcswap'] = True
            continue
        if ummamask & _tailbit[name]:
            # tcgen05/UMMA path: the RAW [batch, n_out, K] weight is the TMA operand — no
            # PackWeightBf16 (candidate/__init__.py stores the unpacked matrix when the pack
            # kernel is absent). batch > 1 (vc) rides the kernel's L dimension.
            assert width == batch * kin and (batch == 1 or hstride == kin)
            if name == 'qkv' and _nfold:
                if TUNE['qkv_ksplit'] > 1:
                    uks = TUNE['qkv_ksplit']
                    if _qnorm:
                        gem = KQN.Bf16GemmUNQNorm(M, n_out, kin, stages=TUNE['umma_stages'],
                                                cta_k=TUNE[name + '_ck'], pc=TUNE['umma_pc'],
                                                ksplit=uks, eps=md['eps'])
                        np_, ns = _uks_scratch(gem, uks)
                        ns += 2 * 128  # query and key/rope region counters
                        uks_scratch['qkv'] = (np_, ns)
                        out['gemm_qkv'] = _compile(
                            gem, _flat(BFloat16, n_out * kin), _flat(BFloat16, M * kin),
                            _flat(Float32, M), _flat(BFloat16, M * n_out),
                            _flat(Float32, np_), _flat(Int32, ns),
                            _flat(Float32, q_lora + kv_lora), _flat(Float32, cap * rope),
                            _flat(Int64, M, align=8), _flat(Float32, M),
                            _flat(Float8E4M3FN, cap * spec.KV_ROW_BYTES))
                        out['_qnorm'] = True
                        continue
                    qcls = K.Bf16GemmUNCTA if TUNE['qcta'] and not single_row else K.Bf16GemmUNKS
                    if _nopad:
                        qcls = K.Bf16GemmUNKSPad                  # m1_nopad v2 / v3: the GEMM pads its own activation
                    if _wl2:
                        qcls = KWL.Bf16GemmUNKSWL2
                    if _wtma:
                        qcls = KWT.Bf16GemmUNKSWTMA
                    if qcls is K.Bf16GemmUNCTA:
                        out['_qcta'] = True
                    gem = qcls(M, n_out, kin, stages=TUNE['umma_stages'], cta_k=TUNE[name + '_ck'],
                               pc=TUNE['umma_pc'], ksplit=uks, rfold=_rfold, rsm=(_rsm and not _rsm_cta), eps=md['eps'],
                               **({'direct': int(TUNE['m1_nopad']) >= 3} if _nopad else {}),
                               rsm_vec=bool(_rsm and not _rsm_cta and int(TUNE['rsm']) in (2, 6)),
                               rsm_mma=bool(_rsm and int(TUNE['rsm']) in (3, 4)),  # rsm=3 = the MMA warp reduces
                               rsm_ilp=bool(_rsm and int(TUNE['rsm']) == 4),     # rsm=4 = ... with 8 ILP accumulators
                               rsm_w3=bool(_rsm and int(TUNE['rsm']) == 5))      # rsm=5 = the idle warp 3 reduces
                    gem.uks_par = bool(TUNE['uks_par'])
                    gem.rsm_cta = bool(_rsm_cta)
                    gem.rsm_cta_wide = bool(_rsm_cta_wide)   # rsm=7 / rsm7=1: its v2 row loop (whole CTA per row)
                    gem.rsm_cta_cp = bool(_rsm_cta_cp)       # rsm=8 / rsm_ctav=3: its v3 (one copy per row slot)
                    gem.rsm_cta_rows = bool(_rsm_cta_rows)   # rsm=9 / rsm_ctav=4: its v4 (one norm CTA per row)
                    gem.rsm_src_cs = bool(_rsm_src_cs)
                    gem.nr_stride = int(TUNE['rsm_nrs'])     # READY words one 128-byte line apart (32) or packed (1)
                    gem.w_tiled = bool(TUNE['w_tiled'] & 1) and not single_row
                    if gem.w_tiled:
                        wt_tiled['qkv'] = gem.cta_k
                    gem.uks_dsmem = bool(TUNE['uks_dsmem']) and not single_row
                    assert not gem.uks_dsmem or (_rsm_cta_rows and not gem.rsm), 'uks_dsmem needs the per-row norm CTAs (rsm=9): no norm planes in the combine'
                    assert not gem.uks_dsmem or (gem.blocks + -(-M // uks)) * uks <= 148, 'uks_dsmem: every cluster CTA (GEMM + packed norm) resident at once'
                    if _rsm_cta_rows and TUNE['rsm_ctaf']:
                        gem.rsm_cta_first, gem.bidx_off = True, M   # the norm CTAs first in the grid (kernels.py)
                        if gem.uks_dsmem:
                            gem.bidx_off = -(-M // uks)
                    assert not (_rsm_cta_wide or _rsm_cta_rows) or kin % 2048 == 0, 'rsm_cta v2 / v4: K in whole 256-thread x 8-element passes'
                    assert not _rsm_cta_rows or gem.blocks + M <= 148, 'rsm_cta v4: every GEMM and norm CTA resident at once'
                    assert not _rsm_cta or (gem.blocks * uks <= 256 and gem.blocks + 1 + 0 <= 148), 'rsm_cta: one ready word per thread, all CTAs resident'
                    np_, ns = uks_scratch['qkv'] = _uks_scratch(gem, uks)
                    if _nopad:
                        out['gemm_qkv'] = _compile(gem, _flat(BFloat16, n_out * kin), _flat(BFloat16, M * kin),
                                                   _flat(Float32, M), _flat(BFloat16, M * n_out),
                                                   _flat(Float32, np_), _flat(Int32, ns), _flat(BFloat16, kin))
                        continue
                    out['gemm_qkv'] = _compile(gem, _flat(BFloat16, n_out * kin), _flat(BFloat16, M * kin),
                                               _flat(Float32, M), _flat(BFloat16, M * n_out),
                                               _flat(Float32, np_), _flat(Int32, ns))
                    continue
                gem = K.Bf16GemmUN(M, n_out, kin, stages=TUNE['umma_stages'], cta_k=TUNE[name + '_ck'],
                                   pc=TUNE['umma_pc'], rfold=_rfold, eps=md['eps'])
                out['gemm_qkv'] = _compile(gem, _flat(BFloat16, n_out * kin), _flat(BFloat16, M * kin),
                                           _flat(Float32, M), _flat(BFloat16, M * n_out))
                continue
            if name == 'q2' and _qfold:
                if _q2norm:
                    gem = KQ2N.Bf16GemmQ2Norm(M, n_out, kin, stages=TUNE['umma_stages'],
                                              cta_k=TUNE['q2_ck'], pc=TUNE['umma_pc'],
                                              b_stride=u_width, eps=md['eps'])
                    out['gemm_q2'] = _compile(
                        gem, _flat(BFloat16, n_out * kin), _flat(BFloat16, M * u_width),
                        _flat(Float32, M), _flat(BFloat16, M * n_out),
                        _flat(Float32, q_lora + kv_lora), _flat(Float32, cap * rope),
                        _flat(Int64, M, align=8), _flat(Float8E4M3FN, cap * spec.KV_ROW_BYTES))
                    continue
                # strided B: the q latent is columns 0..q_lora of `u` (row stride u_width)
                if TUNE['q2_ksplit'] > 1:
                    uks = TUNE['q2_ksplit']
                    gem = K.Bf16GemmUNKS(M, n_out, kin, stages=TUNE['umma_stages'], cta_k=TUNE[name + '_ck'],
                                         pc=TUNE['umma_pc'], b_stride=u_width, ksplit=uks)
                    np_, ns = uks_scratch['q2'] = _uks_scratch(gem, uks)
                    out['gemm_q2'] = _compile(gem, _flat(BFloat16, n_out * kin), _flat(BFloat16, M * u_width),
                                              _flat(Float32, M), _flat(BFloat16, M * n_out),
                                              _flat(Float32, np_), _flat(Int32, ns))
                    continue
                if TUNE['ln2q']:
                    assert not (_wtma or _wl2 or _q2norm or _ln2f or TUNE['nopn']) \
                        and TUNE['q2_ksplit'] <= 1, 'ln2q is the isolated H22 fusion on the shipped q2 instance'
                    assert TUNE['ln2w'], 'ln2q reproduces LatentNorms2W\'s formulas'
                    assert not (tf & 2), 'ln2q removes the latent_norms2 launch whose trigger bit 2 selects'
                    assert TUNE['kcq'] in (0, 1, 2, 3), 'kcq is a bitmask over M: 1 = M 6, 2 = M 9'
                    assert (TUNE['kcq_m'] & 0b1001000011) == 0, 'kcq_m: bit M for M in {2, 3, 4, 5, 7, 8} only'
                    _kcq = (bool(TUNE['kcq'] & (1 if M == 6 else 2 if M == 9 else 0)) or bool(TUNE['kcq_m'] & (1 << M))
                            or (single_row and int(TUNE['m1_fa2']) >= 2)) and bool(TUNE['fa2']) and _m1_fused
                    if _kcq:
                        assert int(TUNE['ln2q']) == 2 and not any(TUNE[k] for k in (
                            'kcu', 'kcswap', 'kcpack', 'rgfuse', 'fa2_ds', 'fa2_online', 'q2_wide')) \
                            and not ((tailmask | tinmask) & 16) and not (tf & 4), \
                            'kcq is the isolated H23 fusion on the shipped ln2q=2 / fa2 chain'
                        gem = K.Bf16GemmUNQK(M, n_out, kin, stages=TUNE['umma_stages'], cta_k=TUNE[name + '_ck'],
                                             pc=TUNE['kcq_pc'], b_stride=u_width, q_lora=q_lora,
                                             kv_lora=kv_lora, rope=rope, width=u_width,
                                             kv_row=spec.KV_ROW_BYTES, eps=md['eps'], mode=2,
                                             H=H, nope=nope, stages_cap=int(TUNE['kcq_stages']),
                                             lazy=bool(TUNE['kcq_lazy']), pf=bool(TUNE['kcq_pf']), q2_ea=int(TUNE['q2_ea']),
                                             cache_rows=1 if _nopad else 0)
                        if QKV_SPLIT_WORLD > 0 and QKV_SPLIT_PUSH and QKV_SPLIT_FUSE:
                            gem.gpoll = True                          # v3: B / `u` = the local gather buffer, polled
                            out['_qkv_fused'] = True
                        out['gemm_q2'] = _compile(
                            gem, _flat(BFloat16, n_out * kin), _flat(BFloat16, M * u_width),
                            _flat(Float32, M), _flat(BFloat16, M * n_out),
                            _flat(Float32, q_lora + kv_lora), _flat(Float32, cap * rope),
                            _flat(Int64, 1 if _nopad else M, align=8), _flat(Float8E4M3FN, cap * spec.KV_ROW_BYTES),
                            _flat(Int32, gem.blocks + 2),
                            _flat(BFloat16, H * kv_lora * nope), _flat(Float32, M * 3 * H * kv_lora),
                            _flat(Float8E4M3FN, M * H * rope))
                        out['_ln2q'] = gem.blocks + 2
                        out['_kcq'] = True                        # runtime marker (candidate/__init__.py)
                        continue
                    gem = K.Bf16GemmUNQ(M, n_out, kin, stages=TUNE['umma_stages'], cta_k=TUNE[name + '_ck'],
                                        pc=(int(TUNE['kcf_pc']) if _kcf_m else TUNE['umma_pc']), b_stride=u_width,
                                        q_lora=q_lora, kv_lora=kv_lora, rope=rope, width=u_width,
                                        kv_row=spec.KV_ROW_BYTES, eps=md['eps'], mode=int(TUNE['ln2q']),
                                        q2_ea=(int(TUNE['q2_ea']) if int(TUNE['ln2q']) == 2 else 0),
                                        stages_cap=(int(TUNE['kcf_q2stages']) if _kcf_m else 0),
                                        cache_rows=1 if _nopad else 0)
                    out['gemm_q2'] = _compile(
                        gem, _flat(BFloat16, n_out * kin), _flat(BFloat16, M * u_width),
                        _flat(Float32, M), _flat(BFloat16, M * n_out),
                        _flat(Float32, q_lora + kv_lora), _flat(Float32, cap * rope),
                        _flat(Int64, 1 if _nopad else M, align=8), _flat(Float8E4M3FN, cap * spec.KV_ROW_BYTES),
                        _flat(Int32, gem.blocks + 2))
                    out['_ln2q'] = gem.blocks + 2                 # the semaphore length (zeroed at setup)
                    continue
                q2cls = (KWT.Bf16GemmUNWTMA if _wtma else
                         KWL.Bf16GemmUNWL2 if _wl2 else K.Bf16GemmUN)
                gem = q2cls(M, n_out, kin, stages=TUNE['umma_stages'], cta_k=TUNE[name + '_ck'],
                            pc=TUNE['umma_pc'], b_stride=u_width)
                out['gemm_q2'] = _compile(gem, _flat(BFloat16, n_out * kin), _flat(BFloat16, M * u_width),
                                          _flat(Float32, M), _flat(BFloat16, M * n_out))
                continue
            if (name == 'o' or (name == 'qkv' and not _nfold)) and TUNE[name + '_ksplit'] > 1:
                uks = TUNE[name + '_ksplit']
                if name == 'qkv' and _ln2f:
                    gem = K.Bf16GemmUKSL(M, n_out, kin, stages=TUNE['umma_stages'], cta_k=TUNE[name + '_ck'],
                                         pc=TUNE['umma_pc'], ksplit=uks, eps=md['eps'],
                                         cache_rows=1 if single_row else M)
                    np_, ns = _uks_scratch(gem, uks)
                    ns += gem.blocks + 2
                    uks_scratch[name] = (np_, ns)
                    out['gemm_' + name] = _compile(gem, _flat(BFloat16, n_out * kin), _flat(BFloat16, M * kin),
                                                   _flat(BFloat16, M * n_out),
                                                   _flat(Float32, np_), _flat(Int32, ns),
                                                   _flat(Float32, q_lora + kv_lora), _flat(Float32, cap * rope),
                                                   _flat(Int64, M, align=8), _flat(Float32, M),
                                                   _flat(Float8E4M3FN, cap * spec.KV_ROW_BYTES))
                    out['_ln2f'] = True                       # runtime marker (candidate/__init__.py)
                    continue
                _padq = _nopad and name == 'qkv'              # m1_nopad v2 on the unfused / pre-normalized qkv
                _split = name == 'qkv' and QKV_SPLIT_WORLD > 0
                n_full = n_out
                if _split:
                    # qkv split (solution): this rank's column tiles only; the output lands in `u` at the tiles' offset
                    assert n_out % 64 == 0 and not _qkvf and not _ln2f
                    t0, t1 = qkv_split_tiles(n_out // 64, QKV_SPLIT_WORLD, QKV_SPLIT_RANK)
                    n_out = (t1 - t0) * 64
                _gpush = _split and QKV_SPLIT_PUSH > 0
                if _gpush:
                    assert not _padq or int(TUNE['m1_nopad']) >= 3, 'gpush: the padded single-row plan needs b_direct'
                    gcls = K.Bf16GemmUKSPadPush if _padq else K.Bf16GemmUKSPush
                else:
                    gcls = K.Bf16GemmUKSPad if _padq else K.Bf16GemmUKS
                gem = gcls(M, n_out, kin, stages=TUNE['umma_stages'], cta_k=TUNE[name + '_ck'],
                    pc=TUNE['umma_pc'], ksplit=uks,
                                    input_pf=bool(TUNE['qkv_pf']) and prenormalized and name == 'qkv',
                                    **({'direct': int(TUNE['m1_nopad']) >= 3} if _padq else {}))
                if _split:
                    gem.c_pitch = n_full
                    out['_qkv_split'] = (t0 * 64, n_out, n_full)   # (column offset, local width, full width)
                    if _gpush:
                        gem.gpush_c0 = t0 * 64
                        out['_qkv_push'] = True
                gem.uks_par = bool(TUNE['uks_par'])
                gem.w_tiled = bool(TUNE['w_tiled'] & _wt_bit.get(name, 0)) and not single_row
                gem.uks_dsmem = bool(TUNE['uks_dsmem']) and not single_row and name == 'qkv'
                if gem.w_tiled:
                    wt_tiled[name] = gem.cta_k
                np_, ns = _uks_scratch(gem, uks)
                if _qkvf and name == 'qkv':
                    gem.set_flag_wait(M, bounded=TUNE['qkv_first'] == 2)   # 2 = the bounded DIAGNOSTIC poll
                    gem.flag_nopoll = TUNE['qkv_first'] == 3               # 3 = NO poll (nsys-only diagnostic)
                    ns += gem.flag_slots
                elif TUNE['qkv_first'] == 4 and name == 'qkv' and not prenormalized:
                    gem.fire_top = True
                uks_scratch[name] = (np_, ns)
                # qkv split: the output argument is the flat `u` from this rank's first column on (M * n_full - c0)
                y_n = (M * n_full - t0 * 64) if _split else (M * n_out)
                gp = (_flat(Int64, 2, align=8),) if _gpush else ()
                if _padq:
                    out['gemm_' + name] = _compile(gem, _flat(BFloat16, n_out * kin), _flat(BFloat16, M * kin),
                                                   _flat(BFloat16, y_n),
                                                   _flat(Float32, np_), _flat(Int32, ns), _flat(BFloat16, kin), *gp)
                    continue
                out['gemm_' + name] = _compile(gem, _flat(BFloat16, n_out * kin), _flat(BFloat16, M * kin),
                                               _flat(BFloat16, y_n),
                                               _flat(Float32, np_), _flat(Int32, ns), *gp)
                continue
            if name == 'o' and PUSH_HID and not _wtma and not _wl2:
                # push (solution): gemm_o multicasts its tile into the seam's slot buffer (rows < push_rows: the padded
                # single-row plan pushes row 0 only); the multicast address rides in an Int64[1] tensor
                prow = 1 if single_row else M
                gem = K.Bf16GemmUPush(M, n_out, kin, push_rows=prow, push_hid=PUSH_HID, seam_world=PUSH_SEAM_WORLD,
                                      seam_eps=md['eps'], npf=PUSH_NPF, push_local=bool(PUSH_LOCAL),
                                      stages=TUNE['umma_stages'], batch=batch, cta_k=TUNE[name + '_ck'], pc=TUNE['umma_pc'])
                if PUSH_SEAM_WORLD:
                    out['gemm_o'] = _compile(gem.call_seam, _flat(BFloat16, batch * n_out * kin), _flat(BFloat16, M * width),
                                             _flat(BFloat16, M * batch * n_out), _flat(Int64, 1 + int(bool(PUSH_LOCAL)) + 2 * PUSH_NPF, align=8),
                                             _flat(BFloat16, PUSH_SEAM_WORLD * 16 * PUSH_HID), _flat(BFloat16, prow * PUSH_HID),
                                             _flat(BFloat16, PUSH_HID), _flat(BFloat16, prow * PUSH_HID),
                                             _flat(BFloat16, prow * PUSH_HID), _flat(Int32, 1, align=4))
                    out['_seam_o'] = True                     # runtime marker: gemm_o takes the seam tensors too
                else:
                    out['gemm_o'] = _compile(gem, _flat(BFloat16, batch * n_out * kin), _flat(BFloat16, M * width),
                                             _flat(BFloat16, M * batch * n_out), _flat(Int64, 1 + int(bool(PUSH_LOCAL)) + 2 * PUSH_NPF, align=8))
                out['_push_o'] = True                         # runtime marker (candidate/__init__.py)
                continue
            ucls = (KWT.Bf16GemmUWTMA if _wtma and name == 'o' else
                    KWL.Bf16GemmUWL2 if _wl2 and name == 'o' else K.Bf16GemmU)
            gem = ucls(M, n_out, kin, stages=TUNE['umma_stages'], batch=batch,
                       cta_k=TUNE[name + '_ck'], pc=TUNE['umma_pc'],
                       input_pf=bool(TUNE['qkv_pf']) and prenormalized and name == 'qkv')
            if ucls is K.Bf16GemmU and batch == 1 and not single_row:
                gem.w_tiled = bool(TUNE['w_tiled'] & _wt_bit.get(name, 0))
                if gem.w_tiled:
                    wt_tiled[name] = gem.cta_k
            out['gemm_' + name] = _compile(gem, _flat(BFloat16, batch * n_out * kin), _flat(BFloat16, M * width),
                                           _flat(BFloat16, M * batch * n_out))
            continue
        out['pack_w_' + name] = _compile(K.PackWeightBf16(batch, n_out, kin), _flat(BFloat16, batch * n_out * kin),
                                         _flat(BFloat16, batch * n_out * kin))
        kt = TUNE[name + '_ks'] if (ktailmask & _tailbit[name]) else 0
        cls = K.Bf16GemmKT if kt else K.Bf16Gemm
        gem = cls(M, batch, n_out, kin, _segs(name), True, width, hstride,
                  rgfuse=bool(TUNE['rgfuse']), tail=bool(tailmask & _tailbit[name]),
                  tin=bool(tinmask & _tailbit[name]), ktail=kt)
        gem.tf = bool(tf & 8) if name == 'vc' else False
        if kt:
            # ktail scratch: FP32 partials per (weight tile, K slice, tail row, out col) and the
            # per-out-col split-K semaphore (must be zeroed at setup; every launch re-arms it)
            np_, ns = batch * gem.tiles * kt * (M - K.MMA_ROWS_B) * K.MMA_ROWS_A, batch * gem.tiles * K.MMA_ROWS_A
            kt_scratch[name] = (np_, ns)
            out['gemm_' + name] = _compile(gem, _flat(BFloat16, batch * n_out * kin), _flat(BFloat16, M * width),
                                           _flat(BFloat16, M * batch * n_out),
                                           _flat(Float32, np_), _flat(Int32, ns))
        else:
            out['gemm_' + name] = _compile(gem, _flat(BFloat16, batch * n_out * kin), _flat(BFloat16, M * width),
                                           _flat(BFloat16, M * batch * n_out))
    if _vo_fuse:
        # compp is row-major [M, H*KV_LATENT].  The setup path constructs
        # `vo[out, h*KV_LATENT+k] = sum_v o_proj[out,h*v_dim+v] * w_vc[h,k,v]`.
        # The runtime GEMM therefore has the same FP32 accumulation / BF16 output seam
        # as the original output projection, with only the reassociated weight rounded
        # once at setup.
        gem = K.Bf16GemmU(M, hidden, H * kv_lora, stages=TUNE['umma_stages'],
                          cta_k=TUNE['o_ck'], pc=TUNE['umma_pc'])
        out['gemm_vo'] = _compile(gem, _flat(BFloat16, hidden * H * kv_lora),
                                  _flat(BFloat16, M * H * kv_lora), _flat(BFloat16, M * hidden))
        out['_vo_fuse'] = True
    if kt_scratch:
        out['_kt'] = kt_scratch                                   # not a kernel: scratch sizes for _Plan
    if uks_scratch:
        out['_uks'] = uks_scratch                                 # not a kernel: UMMA split-K scratch sizes
    if wt_tiled:
        out['_w_tiled'] = wt_tiled                                # not a kernel: the setup re-lays these weights out (w_tiled)
    if _qkvf:
        _np_q, _ns_q = uks_scratch['qkv']
        rcls.flag_off = _ns_q - K.Bf16GemmU.flag_slots
        out['rmsnorm'] = _compile(rcls, _flat(BFloat16, (1 if single_row else M) * hidden), _flat(Float32, hidden),
                                  _flat(BFloat16, M * hidden), _flat(Int32, _ns_q))

    # q / k RMSNorm + RoPE + the KV cache write, one launch (ln2w = block size of the warp-per-group
    # variant, 0 = the two-1024-thread-block LatentNorms2). The q latent is plain BF16 here.
    assert q_lora == 2048 and kv_lora + rope <= 1024
    assert not _qfold or TUNE['ln2w'], 'qfold is implemented on the LatentNorms2W variant only'
    ln2 = KS.LatentNorms2W(M, q_lora, kv_lora, rope, md['eps'], spec.KV_ROW_BYTES, TUNE['ln2w'],
                           qfold=_qfold, cache_rows=1 if single_row else M) \
        if TUNE['ln2w'] else K.LatentNorms2(M, q_lora, kv_lora, rope, md['eps'], spec.KV_ROW_BYTES)
    ln2.tf = bool(tf & 2)
    if not (_qnorm or _q2norm or _ln2f or TUNE['ln2q']):
        out['latent_norms2'] = _compile(
            ln2,
            _flat(BFloat16, M * u_width), _flat(Float32, q_lora + kv_lora), _flat(Float32, cap * rope),
            _flat(Int64, M, align=8),
            _flat(Float32, M) if _qfold else _flat(BFloat16, M * q_lora),
            _flat(Float8E4M3FN, cap * spec.KV_ROW_BYTES))
    if TUNE['nopn']:
        assert 1 <= TUNE['nopn'] <= 8, 'nopn is the turn-8 node-cost probe (1..8 inserted nodes)'
        out['noop_node'] = _compile(KS.NoOpNode(M, TUNE['ln2w'] or 512),
                                    _flat(Float32, q_lora + kv_lora))   # `nw`, never dereferenced
        out['_nopn'] = int(TUNE['nopn'])
    if _qfold:
        out['_qfold'] = True                                  # runtime marker (candidate/__init__.py)
    if TUNE['hold']:
        out['hold'] = _compile(KS.HolderProbe(int(TUNE['hold']), int(TUNE['hold_kb']), int(TUNE['hold_us'])),
                               _flat(Int32, int(TUNE['hold'])))
        out['_hold'] = int(TUNE['hold'])
        out['_hold_at'] = int(TUNE['hold_at'])

    # w_kc absorption (FP8 query output) + query rope, one launch. The kc GEMM reads the q_b output
    # `v` [M, v_width] directly, one head every (nope + rope) columns; its `fp8_row` output path is
    # unchanged by the port (the attention query is FP8 on both checkpoint formats).
    # kcu (iteration 18): the whole launch is instead ONE batched tcgen05 pass writing BF16
    # `absorbed` (raw w_kc, no packed copy); the FP8 pack + rope move into AttnLogitsPHK below.
    _kcswap = bool(TUNE['kcswap']) and M == 9 and not single_row
    assert not _kcswap or not (TUNE['kcu'] or TUNE['rgfuse'] or ((tailmask | tinmask) & 16) or (tf & 4)), \
        'kcswap replaces kc row groups and preserves wait-then-trigger ordering'
    _kcpack = bool(TUNE['kcpack']) and M == 9 and not single_row
    assert not _kcpack or not (TUNE['kcu'] or _kcswap or TUNE['rgfuse'] or ((tailmask | tinmask) & 16) or (tf & 4)), \
        'kcpack replaces kc row groups and preserves wait-then-trigger ordering'
    if _kcpack:
        out['kc_mla'] = _compile(KCP.KcPacked(M, H, kv_lora, nope, rope),
                                 _flat(BFloat16, H * kv_lora * nope), _flat(BFloat16, M * v_width),
                                 _flat(Float32, cap * rope), _flat(Int64, M, align=8),
                                 _flat(Float8E4M3FN, M * H * (kv_lora + rope)))
        out['_kcpack'] = True
    elif _kcswap:
        out['pack_w_kc'] = _compile(K.PackWeightBf16B(H, kv_lora, nope), _flat(BFloat16, H * kv_lora * nope),
                                    _flat(BFloat16, H * kv_lora * nope))
        gem_kc = K.Bf16GemmKcSwap(M, H, kv_lora, nope, v_width, nope + rope, kv_lora + rope)
        mla = K.MlaQuery(M, H, kv_lora, nope, rope, v_width)
        out['kc_mla'] = _compile(KS.FusedKcMlaSwap(gem_kc, mla),
                                 _flat(BFloat16, H * kv_lora * nope), _flat(BFloat16, M * v_width),
                                 _flat(Float32, cap * rope), _flat(Int64, M, align=8),
                                 _flat(Float8E4M3FN, M * H * (kv_lora + rope)))
        out['_kcswap'] = True
    elif TUNE['kcu']:
        assert TUNE['logits_pf'] == 2, 'kcu is implemented on the AttnLogitsPH variant only'
        gem_kcu = K.Bf16GemmUKc(M, kv_lora, nope, stages=TUNE['umma_stages'], cta_k=64, batch=H,
                                b_row=v_width, b_head=nope + rope)
        out['gemm_kc_u'] = _compile(gem_kcu, _flat(BFloat16, H * kv_lora * nope),
                                    _flat(BFloat16, M * v_width), _flat(BFloat16, M * H * kv_lora))
        out['_kcu'] = True                                    # runtime marker (candidate/__init__.py)
    else:
        out['pack_w_kc'] = _compile(K.PackWeightBf16(H, kv_lora, nope), _flat(BFloat16, H * kv_lora * nope),
                                    _flat(BFloat16, H * kv_lora * nope))
        gem_kc = K.Bf16Gemm(M, H, kv_lora, nope, TUNE['kc'], True, v_width, nope + rope, kv_lora + rope,
                            rgfuse=bool(TUNE['rgfuse']), tail=bool(tailmask & 16), tin=bool(tinmask & 16))
        gem_kc.tf = bool(tf & 4)
        mla = K.MlaQuery(M, H, kv_lora, nope, rope, v_width)
        kc_mla = KS.FusedKcMla(gem_kc, mla)
        kc_mla.tf = bool(tf & 4)
        out['kc_mla'] = _compile(kc_mla,
                                 _flat(BFloat16, H * kv_lora * nope), _flat(BFloat16, M * v_width),
                                 _flat(Float32, cap * rope), _flat(Int64, M, align=8),
                                 _flat(Float8E4M3FN, M * H * (kv_lora + rope)))

    # sparse attention over the input selection (never forced: the order is the engine's)
    row = spec.KV_ROW_BYTES
    packed = topk // 32 * 256
    valid_max = min(cap, topk)                                # slots that can ever be valid (metadata only)
    _lummadiv = bool(TUNE['lummadiv']) and md['context'] >= 10240 and not single_row
    _lummasw = bool(TUNE['lummasw']) and md['context'] >= 10240 and not single_row
    _lumma = bool(TUNE['lumma']) and md['context'] >= 10240 and not single_row
    _tg4 = bool(TUNE['tg4']) and md['context'] >= 10240 and not single_row
    _tg4l = bool(TUNE['tg4l']) and md['context'] >= 10240 and not single_row
    if _tg4l:
        assert TUNE['lbound'] and TUNE['selmask'] and TUNE['logits_pf'] == 2 and TUNE['logits'] == 6
        assert not any(TUNE[key] for key in (
            'tg4', 'pkv', 'lumma', 'lummasw', 'lummadiv', 'kcu', 'lmask', 'lvg', 'lacp',
            'fattn', 'vumma', 'vummadiv', 'kcswap', 'kcpack', 'qnorm', 'q2norm')) and not (tf & 4), \
            'tg4l requires the shipped logits arithmetic and kc visibility fence'
    _pkv = bool(TUNE['pkv']) and md['context'] >= 10240 and not single_row
    if _pkv:
        assert _qfold and TUNE['lbound'] and TUNE['selmask'] and TUNE['logits_pf'] == 2
        assert TUNE['values_kind'] == 6 and TUNE['digits'] == 3
        assert not any(TUNE[flag] for flag in (
            'tg4', 'lumma', 'lummasw', 'lummadiv', 'kcu', 'lmask', 'lvg', 'lacp',
            'fattn', 'vumma', 'vummadiv', 'kcswap', 'kcpack', 'vacp', 'vacp9',
            'vsplit', 'vwide', 'qnorm')) and not (tf & 4), \
            'pkv requires the shipped cache writer and kc wait-then-trigger fence'
        out['pack_kv'] = _compile(KPK.PackSelectedKV(M, topk, cap),
                                  _flat(Int32, cap * row // 4), _flat(Int32, M * topk),
                                  _flat(Int64, M, align=8), _flat(Int32, M * topk * row // 4))
        out['attn_logits'] = _compile(
            KPK.AttnLogitsPacked(M, H, row, topk, md['softmax_scale'], TUNE['logits'], valid_max, False, cap=cap),
            _flat(Float8E4M3FN, M * H * row), _flat(Int32, M * topk * row // 4),
            _flat(Int32, M * topk), _flat(Float32, M * H * topk))
        out['_pkv'] = True
        out['_lbound'] = True
    elif _tg4l:
        out['attn_logits'] = _compile(
            KTGL.AttnLogitsTG4L(M, H, row, topk, md['softmax_scale'], TUNE['logits'], valid_max, False, cap=cap),
            _flat(Float8E4M3FN, M * H * row), _flat(Int32, cap * row // 4),
            _flat(Int32, M * topk), _flat(Float32, M * H * topk))
        out['_tg4l'] = True
        out['_lbound'] = True
    elif _tg4:
        assert TUNE['lbound'] and TUNE['selmask'] and TUNE['logits_pf'] == 2 and TUNE['logits'] == 6
        assert not (TUNE['lumma'] or TUNE['lummasw'] or TUNE['lummadiv'] or TUNE['kcu'] or
                    TUNE['lmask'] or TUNE['lvg'] or TUNE['lacp'] or TUNE['fattn'] or TUNE['vumma'] or
                    TUNE['vummadiv'] or TUNE['kcswap'] or TUNE['kcpack'] or (tf & 4)), \
            'tg4 requires the shipped logits arithmetic and kc visibility fence'
        out['attn_logits'] = _compile(
            KTG.AttnLogitsTG4(M, H, row, topk, md['softmax_scale'], TUNE['logits'], valid_max, False, cap=cap),
            _flat(Float8E4M3FN, M * H * row), _flat(Int32, cap * row // 4),
            _flat(Int32, M * topk), _flat(Float32, M * H * topk))
        out['_tg4'] = True
        out['_lbound'] = True
    elif _lummadiv:
        assert TUNE['lbound'] and TUNE['selmask'] and TUNE['logits_pf'] == 2
        assert not (TUNE['lumma'] or TUNE['lummasw'] or TUNE['kcu'] or TUNE['lmask'] or
                    TUNE['lvg'] or TUNE['lacp'] or TUNE['fattn'] or TUNE['vumma'] or
                    TUNE['kcswap'] or TUNE['kcpack'] or (tf & 4)), \
            'lummadiv requires the shipped attention producer and consumer chain'
        out['attn_logits'] = _compile(
            KLD.AttnLogitsUMMADiv(M, H, row, topk, md['softmax_scale'], valid_max, cap),
            _flat(Float8E4M3FN, M * H * row), _flat(Int32, cap * row // 4),
            _flat(Int32, M * topk), _flat(Float32, M * H * topk))
        out['_lummadiv'] = True
        out['_lbound'] = True
    elif _lummasw:
        assert TUNE['lbound'] and TUNE['selmask'] and TUNE['logits_pf'] == 2
        assert not (TUNE['lumma'] or TUNE['kcu'] or TUNE['lmask'] or TUNE['lvg'] or
                    TUNE['lacp'] or TUNE['fattn'] or TUNE['vumma'] or (tf & 4)), \
            'lummasw requires the shipped attention producer and consumer chain'
        out['attn_logits'] = _compile(
            KLS.AttnLogitsUMMASw(M, H, row, topk, md['softmax_scale'], valid_max, cap),
            _flat(Float8E4M3FN, M * H * row), _flat(Int32, cap * row // 4),
            _flat(Int32, M * topk), _flat(Float32, M * H * topk))
        out['_lummasw'] = True
        out['_lbound'] = True
    elif _lumma:
        assert TUNE['lbound'] and TUNE['selmask'] and TUNE['logits_pf'] == 2
        assert not (TUNE['kcu'] or TUNE['lmask'] or TUNE['lvg'] or TUNE['lacp'] or (tf & 4)), \
            'lumma preserves the shipped kc visibility fence and replaces the logits gather'
        out['attn_logits'] = _compile(
            KLU.AttnLogitsUMMA(M, H, row, topk, md['softmax_scale'], valid_max, cap),
            _flat(Float8E4M3FN, M * H * row), _flat(Int32, cap * row // 4),
            _flat(Int32, M * topk), _flat(Float32, M * H * topk))
        out['_lumma'] = True
        out['_lbound'] = True
    elif TUNE['kcu']:
        out['attn_logits'] = _compile(
            KS.AttnLogitsPHK(M, H, row, topk, md['softmax_scale'], TUNE['logits'], valid_max,
                             kv_lora, nope, rope, v_width),
            _flat(BFloat16, M * H * kv_lora), _flat(BFloat16, M * v_width), _flat(Float32, cap * rope),
            _flat(Int64, M, align=8),
            _flat(Int32, cap * row // 4), _flat(Int32, M * topk), _flat(Float32, M * H * topk))
    else:
        lcls = {0: K.AttnLogits, 1: KS.AttnLogitsP, 2: KS.AttnLogitsPH}[TUNE['logits_pf']]
        assert not (TUNE['lmask'] and TUNE['lbound']), 'lmask and lbound are alternative logits gathers; set at most one'
        if TUNE['lbound']:
            assert TUNE['logits_pf'] == 2, 'lbound is implemented on AttnLogitsPH only'
            assert not (TUNE['lvg'] and TUNE['lacp']), 'lvg and lacp are alternative logits gathers'
            if TUNE['schedtrace']:
                assert TUNE['schedtrace'] == 1 and not (TUNE['lacp'] or TUNE['lvg'])
                from .kernels_schedtrace import AttnLogitsScheduleTrace
                trace_words = M * ((valid_max + K.MMA_ROWS_A - 1) // K.MMA_ROWS_A) * 5
                out['attn_logits'] = _compile(
                    AttnLogitsScheduleTrace(M, H, row, topk, md['softmax_scale'], TUNE['logits'], valid_max, False, cap=cap),
                    _flat(Float8E4M3FN, M * H * row), _flat(Int32, cap * row // 4),
                    _flat(Int32, M * topk), _flat(Float32, M * H * topk), _flat(Int64, trace_words))
                out['_schedtrace'] = trace_words
            else:
                bounded_cls = KS.AttnLogitsPHBC if TUNE['lacp'] else (KS.AttnLogitsPHBV if TUNE['lvg'] else KS.AttnLogitsPHB)
                out['attn_logits'] = _compile(bounded_cls(M, H, row, topk, md['softmax_scale'], TUNE['logits'], valid_max, False, cap=cap),
                                              _flat(Float8E4M3FN, M * H * row),
                                              _flat(Int32, cap * row // 4), _flat(Int32, M * topk), _flat(Float32, M * H * topk))
            out['_lbound'] = True                             # runtime marker (probe / variant_bits read it)
            if TUNE['lvg']:
                out['_lvg'] = True
            if TUNE['lacp']:
                out['_lacp'] = True
        elif TUNE['lmask']:
            assert TUNE['logits_pf'] == 2 and TUNE['selmask'], 'lmask is implemented on AttnLogitsPH under selmask only'
            out['attn_logits'] = _compile(KS.AttnLogitsPHA(M, H, row, topk, md['softmax_scale'], TUNE['logits'], valid_max, False),
                                          _flat(Float8E4M3FN, M * H * row),
                                          _flat(Int32, cap * row // 4), _flat(Int32, M * topk), _flat(Int64, M, align=8),
                                          _flat(Float32, M * H * topk))
            out['_lmask'] = True                              # runtime marker (candidate/__init__.py)
        else:
            out['attn_logits'] = _compile(lcls(M, H, row, topk, md['softmax_scale'], TUNE['logits'], valid_max, False),
                                          _flat(Float8E4M3FN, M * H * row),
                                          _flat(Int32, cap * row // 4), _flat(Int32, M * topk), _flat(Float32, M * H * topk))
    if TUNE['lmask']:
        assert out.get('_lmask'), 'lmask is not implemented on the kcu chain'
    if TUNE['schedtrace']:
        assert out.get('_schedtrace'), 'schedtrace requires the shipped bounded logits chain'
    if TUNE['lbound']:
        assert out.get('_lbound'), 'lbound is not implemented on the kcu chain'
    _sfree = bool(TUNE['sfree'])
    if _sfree:
        assert TUNE['selmask'] and TUNE['lbound'] and TUNE['logits_pf'] == 2 and TUNE['values_kind'] == 6 \
            and TUNE['digits'] == 3 and TUNE['logits'] == 6, 'sfree requires the shipped attention chain'
        assert not any(TUNE[key] for key in (
            'kcu', 'lmask', 'lvg', 'lacp', 'schedtrace', 'pkv', 'tg4', 'tg4l', 'lumma', 'lummasw', 'lummadiv',
            'fattn', 'vumma', 'vummadiv', 'vacp', 'vacp9', 'vsplit', 'vwide', 'softmax4')), \
            'sfree replaces the logits / softmax / values kernels of the shipped chain only'
        from .kernels_sfree import AttnLogitsPHBS
        st_tiles = (valid_max + K.MMA_ROWS_A - 1) // K.MMA_ROWS_A
        out['attn_logits'] = _compile(
            AttnLogitsPHBS(M, H, row, topk, md['softmax_scale'], TUNE['logits'], valid_max, False, cap=cap),
            _flat(Float8E4M3FN, M * H * row), _flat(Int32, cap * row // 4), _flat(Int32, M * topk),
            _flat(Int64, M, align=8), _flat(Float32, M * H * topk), _flat(Float32, M * H * st_tiles * 2))
        out['_sfree'] = M * H * st_tiles * 2                  # runtime marker AND the ST scratch size (candidate/__init__.py)
    _fa2 = bool(TUNE['fa2']) and _m1_fused
    if _fa2:
        assert TUNE['selmask'] and TUNE['lbound'] and TUNE['logits_pf'] == 2 and TUNE['values_kind'] == 6 \
            and TUNE['digits'] in (2, 3), 'fa2 requires the count-masked, bounded attention chain and 2 or 3 digits'
        assert not any(TUNE[key] for key in (
            'sfree', 'kcu', 'lmask', 'lvg', 'lacp', 'schedtrace', 'pkv', 'tg4', 'tg4l', 'lumma', 'lummasw', 'lummadiv',
            'fattn', 'vumma', 'vummadiv', 'vacp', 'vacp9', 'vsplit', 'vwide', 'softmax4')), \
            'fa2 replaces the logits / softmax / values kernels of the shipped chain only'
        assert not (tf & 4), 'fa2 gathers the KV rows before its PDL wait: kc_mla must wait before it triggers'
        from .kernels_fa2 import FusedAttnRange, FusedAttnOnlineRange, MergeAttnRange, MergeVcRange
        o_gem = K.Bf16GemmU(M, hidden, o_in, stages=TUNE['umma_stages'], cta_k=TUNE['o_ck'], pc=TUNE['umma_pc'])
        _fa2_online = bool(TUNE['fa2_online']) and M == 6
        if _fa2_online:
            assert TUNE['fa2_tok'] == 128 and not TUNE['fa2_ds'] and not TUNE['fa2_pfo'] and not TUNE['fa2_qs'] \
                and TUNE['fa2_trig'] == 0 and TUNE['digits'] == 3, 'fa2_online is the isolated H17 probe'
            fa = FusedAttnOnlineRange(M, H, row, spec.KV_LATENT, topk, cap, md['softmax_scale'], tok=64,
                                      digits=TUNE['digits'])
        else:
            _fa2flag = int(TUNE['fa2_flag'])
            assert _fa2flag in (0, 1, 2), 'fa2_flag: 0 off, 1 flag wait, 2 flag wait + trigger at the top'
            _fa2tail = bool(TUNE['fa2_tail']) and _fa2mv and not _fa2flag and not _kcf_m and not TUNE['fa2_gbar'] \
                and (not TUNE['fa2_tail_m'] or bool(TUNE['fa2_tail_m'] & (1 << (1 if single_row else M)))) \
                and TUNE['fa2_tok'] == 128 and not _po and not TUNE['mv_slim'] and not TUNE['mv_rb'] \
                and not TUNE['mv_rows'] and not TUNE['mv_tc']
            assert not _fa2flag or _fa2mv, 'fa2_flag (H43) is implemented on the MergeVcRange chain only'
            _kcf = _kcf_m and not out.get('_kcq')
            assert not _kcf or TUNE['fa2_tok'] == 128, 'kcf: 16 blocks per row (2 per head) at tok = 128'
            fa = FusedAttnRange(M, H, row, spec.KV_LATENT, topk, cap, md['softmax_scale'], TUNE['fa2_tok'],
                                TUNE['digits'], stage_direct=bool(TUNE['fa2_ds']),
                                pfo=TUNE['fa2_pfo'], o_n=hidden, o_k=o_in, o_cta_m=o_gem.cta_m, o_cta_k=o_gem.cta_k,
                                o_stages=o_gem.stages, qstage=bool(TUNE['fa2_qs']),
                                trig=(2 if (TUNE['fa2_trig_m'] & (1 << (1 if single_row else M))) else TUNE['fa2_trig']),
                                pitch_pad=TUNE['fa2_pitch'], kcq=bool(out.get('_kcq')),
                                logits_swizzle=bool(TUNE['fa2_lgsw']), flag=bool(_fa2flag), kcf=_kcf,
                                nope=nope, v_width=H * (nope + rope), gbar=int(TUNE['fa2_gbar']),
                                tail=_fa2tail, tail_mma=bool(TUNE['fa2_tail_mma']), tail_slab=int(TUNE['fa2_tail_slab']),
                                wo_probe=int(TUNE['fa2_wo']))
            if TUNE['fa2_gbar']:
                assert M * fa.nb <= 148, 'fa2_gbar: every block resident at once'
            if _fa2tail:
                assert M * fa.nb <= 148 and fa.smem_bytes <= 232448, 'fa2_tail: one block per SM, every block resident'
        if _fa2_online:
            assert not TUNE['fa2_flag'] and not _kcf_m, 'fa2_flag / kcf are not implemented on the online probe'
            _fa2flag = 0
            _kcf = False
            _fa2tail = False
        if out.get('_kcq'):
            q_fake, r_fake = _flat(Float32, M * 3 * H * kv_lora), _flat(Float8E4M3FN, M * H * rope)
        else:
            q_fake, r_fake = _flat(Float8E4M3FN, M * H * row), _flat(Float8E4M3FN, M * H * row)   # R8 = a dummy (Q)
        nflag = M * fa.nb + 3 * M
        if _nopad:
            fa.src_rows = 1                               # m1_nopad: `pos` / `sel` are the unpadded single row
        if _po or TUNE['fa2_carve']:
            fa.carveout = 100 if _po else int(TUNE['fa2_carve'])
        fa.min_blocks = int(TUNE['fa2_minb'])
        out['attn_fa2'] = _compile(fa, q_fake, r_fake, _flat(Int32, cap * row // 4),
                                   _flat(Int32, (1 if _nopad else M) * topk), _flat(Int64, 1 if _nopad else M, align=8),
                                   _flat(Float32, M * fa.nb * H * spec.KV_LATENT), _flat(Float32, M * fa.nb * H * 2),
                                   _flat(BFloat16, hidden * o_in), _flat(Int32, nflag),
                                   _flat(BFloat16, M * H * (nope + rope)), _flat(BFloat16, H * kv_lora * nope),
                                   _flat(Float32, cap * rope),
                                   _flat(BFloat16, H * v_dim * kv_lora), _flat(BFloat16, M * H * v_dim))   # Wvc, Y (tail)
        if _fa2tail:
            out['_fa2tail'] = True                            # runtime marker: no merge launch; attn_fa2 writes o_in
        if _kcf:
            out['_kcf'] = True                                # runtime marker: no kc_mla launch; attn_fa2 writes mq8
        if _fa2mv and _fa2tail:
            # fa2_tail: the attention launch does the merge + projection; the plan keeps w_vc in its ORIGINAL layout
            # (the `_fa2mv` marker), which the tail reads as [H, latent, v_dim] exactly like MergeVcRange
            assert 'gemm_vc' not in out and 'pack_w_vc' not in out
            out['_fa2mv'] = True
        elif _fa2mv:
            assert 'gemm_vc' not in out and 'pack_w_vc' not in out
            _mv_rb = bool(TUNE['mv_rb']) and not TUNE['mv_slim']
            _mv_tpc = 1 if _mv_rb else (2 if (int(TUNE['mv_tpc']) == 2 or bool(TUNE['mv_tpc_m'] & (1 << (1 if single_row else M)))) else 1)
            from .kernels_fa2 import PO_SEM_WORDS, MergeVcRows, MergeVcTC
            _mv_rows = int(TUNE['mv_rows'])
            _mv_tc = bool(TUNE['mv_tc']) and (not TUNE['mv_tc_m'] or bool(TUNE['mv_tc_m'] & (1 << (1 if single_row else M)))) \
                and not (TUNE['mv_slim'] or _fa2flag or _po or _mv_rb or _mv_rows)
            if _mv_tc:
                mvt = MergeVcTC(M, H, spec.KV_LATENT, v_dim, topk, fa.nb, fa.tok, src_rows=1 if _nopad else 0,
                                trig_top=bool(TUNE['mv_tc_trig']))
                mvt.min_blocks = int(TUNE['mv_tc_minb'])      # register cap for co-residency with the attention block
                out['attn_fa2_mergevc'] = _compile(mvt,
                                                   _flat(Float32, M * fa.nb * H * spec.KV_LATENT), _flat(Float32, M * fa.nb * H * 2),
                                                   _flat(Int64, 1 if _nopad else M, align=8), _flat(BFloat16, H * v_dim * kv_lora),
                                                   _flat(BFloat16, M * H * v_dim), _flat(Int32, nflag),
                                                   _flat(Int32, PO_SEM_WORDS), _flat(BFloat16, M * H * spec.KV_LATENT),
                                                   _flat(BFloat16, hidden * o_in))
                out['_fa2mv'] = True
                out['_mv_tc'] = True                          # runtime marker
                mv = mvt
            elif _mv_rows and not (TUNE['mv_slim'] or _fa2flag or _po or _mv_rb):
                R = (-(-M // (148 // 32))) if _mv_rows == 1 else min(_mv_rows, M)   # 4 row groups of 32 CTAs fit 148 SMs
                R = max(1, min(R, M, 4))
                mvr = MergeVcRows(M, H, spec.KV_LATENT, v_dim, topk, fa.nb, fa.tok, R, src_rows=1 if _nopad else 0)
                assert mvr.grid <= 148, 'mv_rows: one CTA per SM by construction'
                out['attn_fa2_mergevc'] = _compile(mvr,
                                                   _flat(Float32, M * fa.nb * H * spec.KV_LATENT), _flat(Float32, M * fa.nb * H * 2),
                                                   _flat(Int64, 1 if _nopad else M, align=8), _flat(BFloat16, H * v_dim * kv_lora),
                                                   _flat(BFloat16, M * H * v_dim), _flat(Int32, nflag),
                                                   _flat(Int32, PO_SEM_WORDS), _flat(BFloat16, M * H * spec.KV_LATENT),
                                                   _flat(BFloat16, hidden * o_in))
                out['_fa2mv'] = True
                out['_mv_rows'] = R                           # runtime marker: rows per merge CTA
                mv = mvr                                      # (the po block below is not reached: _po is False here)
            else:
                mv = None
            _mv_umma = int(TUNE['mv_mma']) == 6 and _mv_tpc == 2 and not (TUNE['mv_slim'] or _fa2flag or _po or _mv_rb)
            if mv is None and _mv_umma:
                from .kernels_mvumma import MergeVcUmma
                mv = MergeVcUmma(M, H, spec.KV_LATENT, v_dim, topk, fa.nb, fa.tok, src_rows=1 if _nopad else 0)
                out['_mv_umma'] = True                        # runtime marker
            elif mv is None:
                mv = MergeVcRange(M, H, spec.KV_LATENT, v_dim, topk, fa.nb, fa.tok,
                              flag=bool(_fa2flag), trig_top=_fa2flag >= 2,
                              src_rows=1 if _nopad else 0, smem_pad=int(TUNE['mv_smem']),
                              tpc=_mv_tpc,
                              interleave=bool(TUNE['mv_il']),
                              slim=bool(TUNE['mv_slim']) and _mv_tpc == 2,
                              publish=_po,
                              seq_stage=bool(_po and TUNE['po_mvseq'] and _mv_tpc == 2 and not TUNE['mv_slim'] and not TUNE['mv_mma']),   # the one-slab 84 KB CTA
                              mma=0 if TUNE['mv_slim'] else ((2 if int(TUNE['mv_mma']) == 6 else int(TUNE['mv_mma'])) if TUNE['mv_mma'] else (1 if _mv_rb else 0)),
                              rb=_mv_rb,
                              tma=int(TUNE['mv_tma']) if (int(TUNE['mv_mma']) in (2, 3) and not TUNE['mv_slim']) else 0,
                              bz=int(TUNE['mv_bz']),
                              wo_pf=int(TUNE['mv_wopf']), wo_bytes=hidden * o_in * 2)
                if int(TUNE['mv_mma']) >= 2 and not TUNE['mv_slim']:
                    out['_mv_mma2'] = 2 if int(TUNE['mv_mma']) == 6 else int(TUNE['mv_mma'])
                if _po:
                    mv.carveout = 100                         # po: the 228 KB carveout (co-residency with gemm_o's CTAs)
            if not (out.get('_mv_tc') or out.get('_mv_rows')):
                # osem: po's flag words + the rb counters (Int32 [PO_SEM_WORDS], plan-owned, zeroed once); CSG: the rb
                # per-row cs scratch (BF16 [M H latent], per call). Both ride on every fa2_mv chain (never dereferenced when off).
                out['attn_fa2_mergevc'] = _compile(mv,
                                                   _flat(Float32, M * fa.nb * H * spec.KV_LATENT), _flat(Float32, M * fa.nb * H * 2),
                                                   _flat(Int64, 1 if _nopad else M, align=8), _flat(BFloat16, H * v_dim * kv_lora),
                                                   _flat(BFloat16, M * H * v_dim), _flat(Int32, nflag),
                                                   _flat(Int32, PO_SEM_WORDS), _flat(BFloat16, M * H * spec.KV_LATENT),
                                                   _flat(BFloat16, hidden * o_in))
                out['_fa2mv'] = True
                if _mv_rb:
                    out['_mv_rb'] = True                      # runtime marker (candidate/__init__.py allocates CSG)
            if _fa2flag:
                out['_fa2flag'] = True                        # runtime marker: the flag wait is on
            if _po:
                po_ck = int(TUNE['po_ck'])
                gem_o = K.Bf16GemmUO(M, hidden, o_in, stages=int(TUNE['po_stages']), cta_k=po_ck, pc=TUNE['umma_pc'])
                SM_SMEM, BLOCK_RESERVE = 233472, 1024

                def _po_fits(s):
                    need = s * (gem_o.cta_m + gem_o.cta_n) * po_ck * 2 + 2048 + BLOCK_RESERVE
                    return (need + fa.smem_bytes + BLOCK_RESERVE <= SM_SMEM
                            and (bool(TUNE['po_nomerge']) or need + mv.smem_bytes + BLOCK_RESERVE <= SM_SMEM))
                s_fit = max((s for s in range(2, gem_o.stages + 1) if _po_fits(s)), default=0)
                assert s_fit >= 2, 'po: no ring depth lets a gemm_o CTA co-reside with the attention / merge CTAs'
                assert gem_o.blocks < 148, 'po: the waiting GEMM CTAs must never fill the machine'
                gem_o.set_po(s_fit, pf=int(TUNE['po_pf']), pf_delay=int(TUNE['po_pf_delay']))
                out['gemm_o'] = _compile(gem_o, _flat(BFloat16, hidden * o_in), _flat(BFloat16, M * o_in),
                                         _flat(BFloat16, M * hidden), _flat(Int32, PO_SEM_WORDS))
                out['_po'] = {'stages': s_fit, 'cta_k': po_ck, 'smem': int(gem_o.smem_request), 'fork': int(TUNE['po_fork']),
                              'attn_smem': int(fa.smem_bytes), 'merge_smem': int(mv.smem_bytes), 'blocks': gem_o.blocks}
        else:
            out['attn_fa2_merge'] = _compile(MergeAttnRange(M, H, spec.KV_LATENT, topk, fa.nb, fa.tok),
                                             _flat(Float32, M * fa.nb * H * spec.KV_LATENT), _flat(Float32, M * fa.nb * H * 2),
                                               _flat(Int64, M, align=8), _flat(BFloat16, M * H * spec.KV_LATENT))
        if _fa2_online:
            out['_fa2_online'] = True
        if _nopad:
            assert out.get('_kcq') and _fa2mv and ('rmsnorm' not in out) and ('latent_norms2' not in out), \
                'm1_nopad needs the fused chain (kcq + fa2_mv) and no launch that reads the padded hidden / pos rows'
            out['_m1_nopad'] = True                       # runtime marker (candidate/__init__.py): no pad launch
        out['_fa2nflag'] = nflag
        #                                                       (the compiled attn_fa2 checks the argument's length)
        out['_fa2'] = fa.nb                                   # runtime marker AND the blocks per row (candidate/__init__.py)
    if TUNE['lvg']:
        assert out.get('_lvg'), 'lvg requires lbound and the shipped logits chain'
    if TUNE['lacp']:
        assert out.get('_lacp'), 'lacp requires lbound and the shipped logits chain'
    if TUNE['spad']:
        out['_spad'] = True                                   # runtime marker (candidate/__init__.py)
    if TUNE['szero']:
        out['_szero'] = True                                  # runtime marker (candidate/__init__.py)
    if TUNE['lzero']:
        out['_lzero'] = True                                  # runtime marker (candidate/__init__.py)
    digits = TUNE['digits']
    if _sfree:
        out['_selmask'] = True
    elif TUNE['selmask']:
        assert not TUNE['softmax4'] and (TUNE['smax_pf'] or TUNE['smaxb']) and TUNE['values_kind'] == 6 \
            and TUNE['vwide'] <= 1 and not TUNE['vsplit'], 'selmask is implemented on AttnSoftmaxDigitsP / AttnValuesTPH only'
        out['attn_softmax'] = _compile(KS.AttnSoftmaxDigitsPA(M, H, topk, digits, valid_max, TUNE['smaxb']),
                                       _flat(Float32, M * H * topk),
                                       _flat(Int32, M * topk), _flat(Int64, M, align=8), _flat(Float8E4M3FN, M * digits * packed))
        out['_selmask'] = True                                # runtime marker (candidate/__init__.py)
    elif TUNE['softmax4']:
        out['attn_softmax'] = _compile(K.AttnSoftmaxDigits4(M, H, topk, digits, valid_max), _flat(Float32, M * H * topk),
                                       _flat(Int32, M * topk), _flat(Int32, M * digits * packed // 4))
    elif TUNE['smax_pf'] or TUNE['smaxb']:                    # sel loads pre-wait; smaxb != 0 also forces the block size
        out['attn_softmax'] = _compile(KS.AttnSoftmaxDigitsP(M, H, topk, digits, valid_max, TUNE['smaxb']),
                                       _flat(Float32, M * H * topk),
                                       _flat(Int32, M * topk), _flat(Float8E4M3FN, M * digits * packed))
    else:
        out['attn_softmax'] = _compile(K.AttnSoftmaxDigits(M, H, topk, digits, valid_max), _flat(Float32, M * H * topk),
                                       _flat(Int32, M * topk), _flat(Float8E4M3FN, M * digits * packed))
    compp = M * H * spec.KV_LATENT
    values_segs = TUNE['values'] if valid_max > 1536 else min(32, 2 * TUNE['values'])
    if TUNE['values_kind'] in (3, 4, 5, 6, 7):                  # transposing variants read the cache as Int32 words
        cls = {3: K.AttnValues3, 4: K.AttnValuesT, 5: KS.AttnValuesTP, 6: KS.AttnValuesTPH,
               7: KS.AttnValuesTPH2}[TUNE['values_kind']]
        if TUNE['selmask']:                                     # selmask: slot-index predicate on the value gather
            cls = KS.AttnValuesTPHA
        if _pkv:
            cls = KPK.AttnValuesPacked
        scoped_vacp = bool(TUNE['vacp9']) and not single_row and M == 9
        if TUNE['vacp'] or scoped_vacp:
            assert TUNE['selmask'] and TUNE['values_kind'] == 6 and TUNE['vwide'] <= 1 \
                and not TUNE['vsplit'], 'vacp requires the shipped count-masked values path'
            cls = KS.AttnValuesTPHAC
            out['_vacp'] = True
            if scoped_vacp:
                out['_vacp9'] = True
        if _sfree:
            from .kernels_sfree import AttnValuesTPHAS
            v_obj = AttnValuesTPHAS(M, H, row, spec.KV_LATENT, topk, values_segs, digits, valid_max)
            out['attn_values'] = _compile(v_obj,
                                          _flat(Float32, M * H * topk), _flat(Float32, out['_sfree']),
                                          _flat(Int32, cap * row // 4), _flat(Int32, M * topk), _flat(Int64, M, align=8),
                                          _flat(BFloat16, compp))
        elif TUNE['vwide'] > 1:                                 # vwide: vt latent tiles per block (iteration 17)
            assert TUNE['values_kind'] == 6 and not TUNE['vsplit'], 'vwide requires values_kind=6, vsplit=0'
            v_obj = KS.AttnValuesTPHW(M, H, row, spec.KV_LATENT, topk, values_segs, digits, valid_max, TUNE['vwide'])
            out['attn_values'] = _compile(v_obj,
                                          _flat(Float8E4M3FN, M * digits * packed),
                                          _flat(Int32, cap * row // 4), _flat(Int32, M * topk), _flat(Int64, M, align=8),
                                          _flat(BFloat16, compp))
        else:
            v_obj = cls(M, H, row, spec.KV_LATENT, topk, values_segs, digits, valid_max)
            out['attn_values'] = _compile(v_obj,
                                          _flat(Float8E4M3FN, M * digits * packed),
                                          _flat(Int32, (M * topk if _pkv else cap) * row // 4), _flat(Int32, M * topk), _flat(Int64, M, align=8),
                                          _flat(BFloat16, compp))
        if TUNE['vsplit'] and valid_max > 1536:
            vs = KS.AttnValuesTPHS(M, H, row, spec.KV_LATENT, topk, values_segs, digits, valid_max)
            tiles = spec.KV_LATENT // 16
            out['attn_values_split'] = _compile(vs,
                                                _flat(Float8E4M3FN, M * digits * packed),
                                                _flat(Int32, cap * row // 4), _flat(Int32, M * topk), _flat(Int64, M, align=8),
                                                _flat(BFloat16, compp),
                                                _flat(Float32, M * tiles * 2 * 32 * 4), _flat(Int32, M * tiles * 32))
    else:
        out['attn_values'] = _compile(K.AttnValues(M, H, row, spec.KV_LATENT, topk, values_segs, digits, valid_max),
                                      _flat(Float8E4M3FN, M * digits * packed),
                                      _flat(Float8E4M3FN, cap * row), _flat(Int32, M * topk), _flat(Int64, M, align=8),
                                      _flat(BFloat16, compp))
    if TUNE['vummadiv'] and md['context'] >= 10240 and not single_row:
        assert TUNE['selmask'] and TUNE['digits'] == 3 and TUNE['values_kind'] == 6
        assert not (TUNE['vumma'] or TUNE['vsplit'] or TUNE['vwide'] or TUNE['vacp'] or TUNE['vacp9']
                    or TUNE['fattn'] or TUNE['lumma'] or TUNE['lummasw'] or TUNE['lummadiv']
                    or TUNE['kcu'] or TUNE['kcswap'] or TUNE['kcpack'] or (tf & 4)), \
            'vummadiv requires the shipped attention producer chain'
        out['attn_values_div'] = _compile(KVD.AttnValuesUMMADiv(M, H, topk, cap),
                                         _flat(Float8E4M3FN, M * digits * packed),
                                         _flat(Int32, cap * row // 4), _flat(Int32, M * topk), _flat(Int64, M, align=8),
                                         _flat(BFloat16, compp), _flat(Float32, M * 8 * 4 * 512),
                                         _flat(Int32, M * 8 * 128))
        out['_vummadiv'] = True
    if TUNE['vumma'] and md['context'] >= 10240 and not single_row:
        assert TUNE['selmask'] and TUNE['digits'] == 3 and TUNE['values_kind'] == 6
        assert not (TUNE['vsplit'] or TUNE['vwide'] or TUNE['vacp'] or TUNE['vacp9'] or TUNE['fattn']
                    or TUNE['lumma'] or TUNE['kcu'] or (tf & 4)), 'vumma requires the shipped attention producer chain'
        out['attn_values_umma'] = _compile(KVU.AttnValuesUMMA(M, H, topk, cap),
                                          _flat(Float8E4M3FN, M * digits * packed),
                                          _flat(Int32, cap * row // 4), _flat(Int32, M * topk), _flat(Int64, M, align=8),
                                          _flat(BFloat16, compp), _flat(Float32, M * 8 * 4 * 512),
                                          _flat(Int32, M * 8 * 128))
        out['_vumma'] = True
    if TUNE['fattn'] and md['context'] >= 10240 and not single_row:
        assert not (TUNE['kcu'] or TUNE['lumma'] or TUNE['lvg'] or TUNE['lacp'] or (tf & 4)), \
            'fattn retains the shipped kc visibility fence and owns the complete attention stage'
        assert TUNE['selmask'] and TUNE['lbound'] and TUNE['digits'] == 3
        partials, stats = M * 8 * H * kv_lora, M * 8 * H * 2
        out['attn_fused'] = _compile(KFA.FusedSparseAttention(M, H, topk, cap, md['softmax_scale']),
                                    _flat(Float8E4M3FN, M * H * row), _flat(Int32, cap * row // 4),
                                    _flat(Int32, M * topk), _flat(Int64, M, align=8),
                                    _flat(Float32, partials), _flat(Float32, stats))
        out['attn_merge'] = _compile(KFA.MergeSparseAttention(M), _flat(Float32, partials),
                                    _flat(Float32, stats), _flat(BFloat16, compp))
        out['_fattn'] = True
    _CACHE[key] = out
    return out
