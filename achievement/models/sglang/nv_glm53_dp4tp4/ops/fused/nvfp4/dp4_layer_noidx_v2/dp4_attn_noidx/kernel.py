"""    run(target, i, pre, positions, out_cache_loc, seq_lens, block_table, selection) -> attended [M, 6144] BF16

The chain (every launch on the caller's stream PDL-chained; weights stream before each GEMM's griddepcontrol.wait):
    1 gemm_qkv   u = pre @ [q_a | kv_a]^T            tcgen05 BF16, split-K by red.global.add.f32 into the FP32 u
                                                     (zero at rest: LatentNorms re-zeroes what it read)  dp4_gemm.Gemm
    2 latent     q latent RMSNorm -> ql (BF16); kv RMSNorm -> the 656-byte pool row at out_cache_loc (4 tile scales,
                 e4m3 latent, BF16 RoPE'd k_pe; slot 0 never written) and its shadow row           dp4_prep.LatentNorms
    0 kvprep     side stream, forked at the call's start and joined before 5: every distinct selected slot of each
                 request but its verify slots (deduplicated per request in shared memory) -> shadow[slot] = its latent
                 re-quantized to the layer's static scale sigma_g                               dp4_prep.KVPrepReq2
    3 gemm_qb    q = ql @ q_b^T                       [M, 64 heads x (192 nope | 64 rope)]
    4 gemm_kc    qy[:, h] = q_nope[:, h] @ w_kc[h] (BF16, 512) | rope(q_rope[:, h]) (BF16, 64, in the epilogue);
                 one CTA pair per head (both 256-row tiles, two TMEM accumulators): 64 clusters, one wave
    5 attn       per (split, row): 64 heads over the row's selected slots, FP8 latent + BF16 rope scores, online
                 softmax, FP8 P x V, last-arriver merge of the splits -> comp [M, 64, 512] BF16  dp4_attn.AttnRow;
                 M > 148: rows [0, 148) whole in one launch, the rest split 148 // rest ways in a second
    6 gemm_vc    o_in[:, h] = comp[:, h] @ w_vc[h]    batched over the 64 heads
    7 gemm_o     attended = o_in @ o_proj^T            3 K-splits (144 CTAs, one wave), each adding its BF16 partial into
                                                     attended by bulk reductions (zeroed on the side stream)

Nothing depends on the batch's lengths or slots on the host: the plan is chosen by M = pre.shape[0] only.
"""
from __future__ import annotations

import math
import os

os.environ.setdefault('CUTE_DSL_ARCH', 'sm_103a')

import torch  # noqa: E402
from cutlass import BFloat16, Float32, Int32, Int64  # noqa: E402
import cutlass  # noqa: E402

from . import dp4_attn as AT  # noqa: E402
from . import dp4_attn16 as AT16  # noqa: E402
from . import dp4_gemm2 as G2  # noqa: E402
from . import dp4_prep as PR  # noqa: E402

AT.IKET = os.environ.get('DP4_IKET', '') == 'attn'
G2.IKET = os.environ.get('DP4_IKET', '') == 'gemm'
AT.NOGATHER = os.environ.get('DP4_NOGATHER', '') == '1'  # diagnostic only (wrong output)
PR.SHADOW_EVICT_LAST = os.environ.get('DP4_SHADOW_EL', '1') == '1'  # development knob
if os.environ.get('DP4_RING_CAP'):                                   # development knob: GEMM operand ring budget
    G2.RING_CAP = int(os.environ['DP4_RING_CAP'])
ATTN16 = os.environ.get('DP4_ATTN16', '0') == '1'
PR.SHADOW16 = ATTN16
KVQ_HBITS = int(os.environ.get('DP4_KVQ_HBITS', '12'))
KVQ_B4 = int(os.environ.get('DP4_KVQ_B4', '0'))

HEADS, HEAD, NOPE, ROPE, LATENT, VDIM = 64, 256, 192, 64, 512, 256
HIDDEN, Q_LORA, KV_LORA = 6144, 2048, 512
U_W = Q_LORA + KV_LORA + ROPE                   # 2624
TOPK = 2048
QY_W = LATENT + ROPE                            # 576: the kc GEMM's output row per head

_STATE = {}
_COMPILED = {}
_PLANS = {}


def _compiled(key, build):
    hit = _COMPILED.get(key)
    if hit is None:
        hit = _COMPILED[key] = build()
    return hit


class _Gemm:
    """A compiled 2-CTA Gemm2 (dp4_gemm2) and its placeholders."""

    def __init__(self, dev, n_out, K, cta_n, **kw):
        cfg = G2.Gemm2(n_out, K, cta_n, **kw)
        key = ('gemm2', n_out, K, cta_n, tuple(sorted((k, str(v)) for k, v in kw.items())))
        self.fn = _compiled(key, lambda: G2.compile_gemm2(cfg))
        self.cfg = cfg
        self.cs0 = torch.zeros(1, dtype=torch.float32, device=dev)       # placeholders (read by rope only)
        self.pos0 = torch.zeros(1, dtype=torch.int64, device=dev)

    def __call__(self, W, X, Y, rows, cs=None, pos=None):
        self.fn(W, X, Y, self.cs0 if cs is None else cs, self.pos0 if pos is None else pos, rows)


# the activation rows' MMA width N (cta_group::2: N % 32): a few buckets, so prepare() compiles 6 widths per GEMM
N_BUCKETS = (32, 64, 96, 128, 192, 256)


def n_bucket(M):
    return next(n for n in N_BUCKETS if n >= M)


NS_FORCE = int(os.environ.get('DP4_NS', '0'))        # diagnostics only: force the attention's split count
# L2 prefetch, issued by the attention, of the bytes the GEMMs after it read first (development knobs: DP4_PF_O bytes
# per o_proj row-split stream, DP4_PF_V the whole w_vc)
PF_O = os.environ.get('DP4_PF_O', '')
PF_V = os.environ.get('DP4_PF_V', '0') == '1'
# o_proj's blocked weights: the first DP4_PF_OBLK 16 KB blocks of each of its 48 x 3 (tile, split) streams
PF_OBLK = int(os.environ.get('DP4_PF_OBLK', '0'))
# the split rows' merge by every split CTA (1 / ns each) instead of the last arriver alone
PMERGE = os.environ.get('DP4_PMERGE', '1') == '1'
QKV_KSPLIT = int(os.environ.get('DP4_QKV_KSPLIT', '6'))
QKV_KSPLIT_SMALL = int(os.environ.get('DP4_QKV_KSPLIT_SMALL', '4'))
QKV_KSPLIT_M = int(os.environ.get('DP4_QKV_KSPLIT_M', '48'))
OTF = os.environ.get('DP4_OTF', '0') == '1'
ATMA = os.environ.get('DP4_ATMA', '0') == '1'
QFAST = os.environ.get('DP4_QFAST', '1') == '1'
QFAST_M = int(os.environ.get('DP4_QFAST_M', '48'))   # ... for plans of at most this many rows (bs <= 8)


def pf_o_bytes(M):
    if PF_O:
        return int(PF_O)
    return 0
ATTN_TWICE = os.environ.get('DP4_ATTN_TWICE', '') == '1'   # diagnostics only
KVP_MODE = os.environ.get('DP4_KVP_MODE', 'side')
KVP_CTAS = int(os.environ.get('DP4_KVP_CTAS', str(1 << 20)))
KVP_IMPL = os.environ.get('DP4_KVP_IMPL', 'req2')
KVP_REQ_CTAS = int(os.environ.get('DP4_KVP_REQ_CTAS', '320'))
KVQ2_THREADS = int(os.environ.get('DP4_KVQ2_THREADS', '512'))
KVQ2_CTAS = int(os.environ.get('DP4_KVQ2_CTAS', '296'))
KVQ2_CTAS_SMALL = int(os.environ.get('DP4_KVQ2_CTAS_SMALL', '148'))
KVQ2_SMALL_M = int(os.environ.get('DP4_KVQ2_SMALL_M', '120'))
KVQ2_J_SMALL = int(os.environ.get('DP4_KVQ2_J_SMALL', '10'))
KVQ2_J = int(os.environ.get('DP4_KVQ2_J', '0'))                     # development: a fixed J
KVQ2_PERSIST = int(os.environ.get('DP4_KVQ2_PERSIST', '148'))
KVQ2_PERSIST_M = tuple(int(x) for x in os.environ.get('DP4_KVQ2_PERSIST_M', '0,1000').split(','))
# o_proj split-K: 'red16' 3 splits reduced by cp.reduce.async.bulk .add.noftz.bf16 into out (zeroed on the side stream;
# 144 CTAs in one wave); 'dsm' 2 splits over DSMEM in 4-CTA clusters (96 CTAs)
O_MODE = os.environ.get('DP4_O_MODE', 'red16')


def kvp_partitions(M):
    """KVPrepReq's partitions per request J (a power of two): about KVP_REQ_CTAS CTAs in all."""
    R = max(1, M // 6)
    J = 1
    while J < 64 and 2 * J * R <= KVP_REQ_CTAS:
        J *= 2
    return J


VC_PDL = os.environ.get('DP4_VC_PDL', '1') == '1'     # development knob: vc PDL-chained to the attention
# the weights in tile-major blocks (dp4_gemm2.block_weight, made in prepare: lossless): a sequential DRAM stream per CTA.
# fixmem: GLM53_WEIGHT_LAYOUT=native -- SGLang's row-major tensors read in place (no copy), the default unless
# DP4_BLOCKED says otherwise
NATIVE = os.environ.get('GLM53_WEIGHT_LAYOUT', 'relayout') == 'native'
BLOCKED = os.environ.get('DP4_BLOCKED', '0' if NATIVE else '1') == '1'
O_RED = int(os.environ.get('DP4_O_RED', '0'))
KC_VEC = os.environ.get('DP4_KC_VEC', '1') == '1'
KC_MT = int(os.environ.get('DP4_KC_MT', '2'))        # kc: 256-row weight tiles per CTA pair (2: one wave of 64 pairs)
PRIO_HI = int(os.environ.get('DP4_PRIO_HI', '-5'))
PRIO_LO = int(os.environ.get('DP4_PRIO_LO', '0'))
PRIO_MIN_M = int(os.environ.get('DP4_PRIO_MIN_M', '0'))     # 'prio' mode from this M on ('side' below)
QB_JOIN_M = int(os.environ.get('DP4_QB_JOIN_M', '100000'))


WAVE2_SPLIT = os.environ.get('DP4_WAVE2_SPLIT', '1') == '1'
WAVE2_LATE = os.environ.get('DP4_WAVE2_LATE', '1') == '1'     # the second launch waits for the first only at exit
WAVE2_NS = int(os.environ.get('DP4_WAVE2_NS', '0'))           # development: force the second launch's splits
SMS = 148


def attn_launches(M):
    """[(first row, rows, splits)] of the attention's launches for M rows."""
    rest = M - SMS
    if WAVE2_SPLIT and not NS_FORCE and 0 < rest and SMS // rest >= 2:
        if M >= 168:
            return [(0, M, WAVE2_NS or min(16, SMS // rest))]
        return [(0, SMS, 1), (SMS, rest, WAVE2_NS or min(16, SMS // rest))]
    return [(0, M, attn_splits(M))]


def attn_splits(M):
    """Splits of a row's 16 selection sub-tiles (one CTA per SM): one wave of 148 SMs up to M = 74, else whole rows
    (logs: ns 1 / 2 / 4 at M = 72: 142 / 131 / 149 us per call, at M = 240: 269 / 291 / 305)."""
    if NS_FORCE:
        return NS_FORCE
    return max(1, min(16, 148 // M)) if M <= 74 else 1


class _Plan:
    def __init__(self, target, M):
        dev = target.layers[0].q_b.device
        self.M = M
        N = n_bucket(M)
        # grids (CTAs): qkv 11 pairs x 6 splits (red into u) = 132; q_b 128; kc 4 x 64 heads (2 per SM); vc 2 x 64;
        # o_proj 24 pairs x 2 splits as 4-CTA clusters (DSMEM split-K; 6-CTA clusters: only 22 fit at once)
        self.qkv = _Gemm(dev, U_W, HIDDEN, N, ksplit=QKV_KSPLIT_SMALL if M <= QKV_KSPLIT_M else QKV_KSPLIT,
                         out_dtype=Float32, blocked=BLOCKED)
        self.qb = _Gemm(dev, HEADS * HEAD, Q_LORA, N, blocked=BLOCKED)
        self.kc = _Gemm(dev, LATENT, NOPE, N, batch=HEADS, x_row=HEADS * HEAD, x_batch=HEAD, y_row=HEADS * QY_W,
                        y_batch=QY_W, rope=True, mt=KC_MT, vec_store=KC_VEC, blocked=BLOCKED)
        self.vc = _Gemm(dev, VDIM, LATENT, N, batch=HEADS, x_row=HEADS * LATENT, x_batch=LATENT, y_row=HEADS * VDIM,
                        y_batch=VDIM, pdl=VC_PDL, blocked=BLOCKED)
        if O_RED:
            self.o = _Gemm(dev, HIDDEN, HEADS * VDIM, N, ksplit=O_RED, out_dtype=Float32)
            self.o32 = torch.zeros(M * HIDDEN, dtype=torch.float32, device=dev)   # zero at rest (Bf16Out)
        elif O_MODE == 'red16':
            self.o = _Gemm(dev, HIDDEN, HEADS * VDIM, N, ksplit=3, red16=True, blocked=BLOCKED)
        else:
            self.o = _Gemm(dev, HIDDEN, HEADS * VDIM, N, ksplit=2)
        self.launches = attn_launches(M)
        self.kvj = kvp_partitions(M)
        self.kvlgj = self.kvj.bit_length() - 1
        R = max(1, M // 6)
        if M <= KVQ2_SMALL_M:
            self.kvj2 = KVQ2_J or max(1, min(KVQ2_J_SMALL, KVQ2_CTAS_SMALL // R))
        else:
            self.kvj2 = KVQ2_J or max(1, min(64, KVQ2_CTAS // R))
        self.kvq_ctas = KVQ2_PERSIST if KVQ2_PERSIST_M[0] <= M <= KVQ2_PERSIST_M[1] else 1 << 20
        pfo = pf_o_bytes(M)
        def build(ns, late):
            whole_rows = SMS if M >= 168 and ns > 1 and not NS_FORCE and WAVE2_SPLIT else 0
            if ATTN16:
                return _compiled(('attn16', ns, late, PMERGE, whole_rows), lambda: PR.compile_obj(
                    AT16.AttnRow16(ns, _STATE['scale'], late_wait=late, pmerge=PMERGE, whole_rows=whole_rows),
                    PR.fake_flat(BFloat16),
                    PR.fake_flat(cutlass.Uint8), PR.fake_flat(cutlass.Uint8), Int32(1), PR.fake_flat(Int32),
                    PR.fake_flat(BFloat16), PR.fake_flat(Float32), PR.fake_flat(Int32), PR.fake_flat(BFloat16),
                    PR.fake_flat(Int32), Int32(1), Int32(1)))
            qf = QFAST and M <= QFAST_M
            whole_rows = SMS if M >= 168 and ns > 1 and not NS_FORCE and WAVE2_SPLIT else 0
            return _compiled(('attn', ns, pfo, PF_V, late, PF_OBLK, PMERGE, OTF, ATMA, qf, whole_rows), lambda: PR.compile_obj(
                AT.AttnRow(ns, _STATE['scale'], pf_o=pfo, pf_v=PF_V, late_wait=late, pf_blk=PF_OBLK,
                           pmerge=PMERGE, otf=OTF, tma=ATMA, qfast=qf, whole_rows=whole_rows),
                PR.fake_flat(BFloat16),
                PR.fake_flat(cutlass.Uint8), PR.fake_flat(cutlass.Uint8), Int32(1), PR.fake_flat(Int32),
                PR.fake_flat(BFloat16), PR.fake_flat(Float32), PR.fake_flat(Int32), PR.fake_flat(BFloat16),
                PR.fake_flat(Int32), PR.fake_flat(BFloat16), PR.fake_flat(BFloat16), Float32(1.0), Int32(1), Int32(1)))
        self.attns = [(m0, rows, ns, build(ns, WAVE2_LATE and m0 > 0)) for m0, rows, ns in self.launches]
        bf, f32 = torch.bfloat16, torch.float32
        # the plan's own state: u zero at rest (LatentNorms re-zeroes it); cnt the rows' merge counters -- PMERGE's are
        # cumulative, never re-armed, each call's target the next multiple of this plan's ns: never shared between
        # plans (a plan of another ns would wait for a target its arrivals never reach)
        self.u = torch.zeros(M * U_W, dtype=f32, device=dev)
        self.cnt = torch.zeros(M, dtype=torch.int32, device=dev)
        # fixmem: the plan's pure scratch -- written before it is read within one call -- as slices of one arena per
        # buffer, shared by every plan (the widths' graphs never run at once) -- _bind_arena()
        self.nlayers = len(target.layers)
        npart = max([rows * ns for _, rows, ns in self.launches if ns > 1] or [1])  # one launch's (row, split) items
        self.specs = dict(ql=(M * Q_LORA, bf, False), q=(M * HEADS * HEAD, bf, False),
                          qy=(M * HEADS * QY_W, bf, False), part=(npart * HEADS * LATENT, bf, False),
                          stats=(npart * HEADS * 2, f32, False),
                          comp=(M * HEADS * LATENT, bf, False), o_in=(M * HEADS * VDIM, bf, False),
                          out=(M * HIDDEN, bf, False))                   # attended, one for every layer
        self.side = _side_stream(dev)                                           # KVPrep
        if KVP_MODE == 'prio':
            self.hi = torch.cuda.Stream(device=dev, priority=PRIO_HI)            # the chain (development mode)
        self.ev_fork, self.ev_join, self.ev_done = torch.cuda.Event(), torch.cuda.Event(), torch.cuda.Event()


_SIDE = {}


def _side_stream(dev):
    key = dev.index if dev.index is not None else torch.cuda.current_device()
    if key not in _SIDE:
        import cuda.bindings.runtime as rt
        with torch.cuda.device(key):
            err, h = rt.cudaStreamCreateWithFlags(rt.cudaStreamNonBlocking)
        assert err == rt.cudaError_t.cudaSuccess, err
        _SIDE[key] = torch.cuda.ExternalStream(int(h), device=torch.device('cuda', key))
    return _SIDE[key]


def _sigma_g(kv_a_norm):
    g = kv_a_norm.float().abs().max().item()
    return math.sqrt(KV_LORA) * g * (1.0 + 2.0 ** -7) / 448.0


def _ensure_pool(dev, slots):
    """Per-slot scratch (shadow rows, epoch tags) for a pool of `slots` rows: grown outside any capture."""
    st = _STATE
    if st.get('slots', 0) < slots:
        assert not torch.cuda.is_current_stream_capturing(), 'pool scratch must be sized before graph capture'
        st['shadow'] = torch.empty(slots * PR.sh_row(), dtype=torch.uint8, device=dev)
        st['tag'] = torch.zeros(slots if KVP_IMPL == 'tag' else 1, dtype=torch.int32, device=dev)
        st['epoch'][:1].zero_()  # pool growth must not reset the layer communication phase (word 1)
        st['slots'] = slots


def prepare(target) -> None:
    eps, scale = float(target.eps), float(target.softmax_scale)
    ff = PR.fake_flat
    st = _STATE
    st['eps'], st['scale'] = eps, scale
    dev = target.layers[0].q_b.device
    st['latent'] = PR.compile_obj(PR.LatentNorms(eps), ff(Float32), ff(BFloat16), ff(BFloat16), ff(Float32),
                                  ff(Int64, align=8), ff(Int64, align=8), ff(BFloat16), ff(cutlass.Uint8),
                                  ff(cutlass.Uint8), Float32(1.0), Int32(1), ff(Int32))
    if KVP_IMPL == 'req2':
        st['kvprep'] = PR.compile_obj(PR.KVPrepReq2(threads=KVQ2_THREADS), ff(Int32), ff(Int64, align=8),
                                      ff(cutlass.Uint8), ff(cutlass.Uint8), Float32(1.0), Int32(1), Int32(1), Int32(1))
    elif KVP_IMPL == 'req':
        st['kvprep'] = PR.compile_obj(PR.KVPrepReq(hbits=KVQ_HBITS, b4=KVQ_B4), ff(Int32), ff(Int64, align=8), ff(cutlass.Uint8),
                                      ff(cutlass.Uint8), Float32(1.0), Int32(1), Int32(1), Int32(1))
    else:
        st['kvprep'] = PR.compile_obj(PR.KVPrep(max_ctas=KVP_CTAS), ff(Int32), ff(Int64, align=8), ff(cutlass.Uint8),
                                      ff(Int32), ff(Int32), ff(cutlass.Uint8), Float32(1.0), Int32(1))
    st['epoch'] = torch.zeros(4, dtype=torch.int32, device=dev)
    st['bf16out'] = PR.compile_obj(PR.Bf16Out(), ff(Float32), ff(BFloat16), Int32(1))
    st['weights'] = []
    adopted = st.get('by_id', {})
    for layer in target.layers:
        if layer.layer_id in adopted:                       # fixmem: made by weights_for before SGLang's were released
            st['weights'].append(adopted[layer.layer_id])
            continue
        sg = 1.0 if ATTN16 else _sigma_g(layer.kv_a_norm)  # the BF16 shadow has no static scale
        kc = layer.w_kc.transpose(1, 2)                     # [64, 512, 192]: contiguous already (K-major storage)
        vc = layer.w_vc.transpose(1, 2)                     # [64, 256, 512]: contiguous already
        assert kc.is_contiguous() and vc.is_contiguous()
        if BLOCKED:
            blk = G2.block_weight
            st['weights'].append(dict(
                qkv=blk(layer.fused_qkv_a.contiguous()), qb=blk(layer.q_b.contiguous()), kc=blk(kc), vc=blk(vc),
                o=blk(layer.o_proj.contiguous()), qn=layer.q_a_norm.reshape(-1), kn=layer.kv_a_norm.reshape(-1),
                sigma=sg, inv_sigma=1.0 / sg))
        else:
            st['weights'].append(dict(
                qkv=layer.fused_qkv_a.reshape(-1), qb=layer.q_b.reshape(-1), kc=kc.reshape(-1), vc=vc.reshape(-1),
                o=layer.o_proj.reshape(-1), qn=layer.q_a_norm.reshape(-1), kn=layer.kv_a_norm.reshape(-1),
                sigma=sg, inv_sigma=1.0 / sg))
    st['cs'] = target.cos_sin.reshape(-1)
    st['slots'] = 0
    _ensure_pool(dev, max(int(layer.kv.shape[0]) for layer in target.layers))
    st['preparing'] = True
    for B in PREPARE_B:
        _plan(target, 6 * B)
    st['preparing'] = False
    _bind_arena(list(_PLANS.values()))
    torch.cuda.synchronize()


# ------------------------------------------------------------------------------------------------------- fixmem
def weights_for(layer) -> dict:
    """fixmem: one layer's weights as prepare() makes them (blocked copies, the norms by reference, sigma), from the
    layer namespace's SGLang tensors -- made one layer at a time at load, so SGLang's own can be released right after
    (adopt() keeps them for prepare())."""
    assert BLOCKED and not ATTN16, 'fixmem needs the blocked weights (DP4_BLOCKED=1) and the FP8 attention core'
    sg = _sigma_g(layer.kv_a_norm)
    kc = layer.w_kc.transpose(1, 2)
    vc = layer.w_vc.transpose(1, 2)
    assert kc.is_contiguous() and vc.is_contiguous()
    blk = G2.block_weight
    return dict(qkv=blk(layer.fused_qkv_a.contiguous()), qb=blk(layer.q_b.contiguous()), kc=blk(kc), vc=blk(vc),
                o=blk(layer.o_proj.contiguous()), qn=layer.q_a_norm.reshape(-1), kn=layer.kv_a_norm.reshape(-1),
                sigma=sg, inv_sigma=1.0 / sg)


def adopt(layer_id: int, w: dict) -> None:
    _STATE.setdefault('by_id', {})[layer_id] = w


def _unblock_into(dst, flat, L=1, cta_k=64):
    """block_weight's inverse into ``dst`` [L, rows, K] (contiguous): the blocked flat copy's whole 128-row tiles and
    the last partial one, copied through views (no temporary)."""
    rows, K = dst.shape[-2:]
    dst = dst.view(L, rows, K)
    nt, kt = (rows + 127) // 128, K // cta_k
    src = flat.view(L, nt, kt, 128, cta_k)
    full = rows // 128
    if full:
        dst[:, :full * 128].view(L, full, 128, kt, cta_k).copy_(src[:, :full].permute(0, 1, 3, 2, 4))
    if rows % 128:
        dst[:, full * 128:].view(L, rows % 128, kt, cta_k).copy_(src[:, full].permute(0, 2, 1, 3)[:, :rows % 128])


def restore(w: dict, dst) -> None:
    """fixmem: SGLang's tensors from the layer's copies, into ``dst`` (fused_qkv_a [2624, 6144], q_b [16384, 2048],
    kc [64, 512, 192] = w_kc's storage, vc [64, 256, 512] = w_vc's storage, o_proj [6144, 16384]; all contiguous)."""
    _unblock_into(dst.fused_qkv_a, w['qkv'])
    _unblock_into(dst.q_b, w['qb'])
    _unblock_into(dst.kc, w['kc'], HEADS)
    _unblock_into(dst.vc, w['vc'], HEADS)
    _unblock_into(dst.o_proj, w['o'])


# DP4_PREPARE_B (development only) restricts the prepared widths, e.g. '2,12,32'; the layer serves 1 .. 32 requests
PREPARE_B = tuple(int(b) for b in os.environ['DP4_PREPARE_B'].split(',')) if os.environ.get('DP4_PREPARE_B') \
    else tuple(range(1, 33))


_ARENA = {}


def _bind_arena(plans):
    """fixmem: every plan's buffers as slices of one arena per buffer name, sized for the largest plan (grown
    outside any capture when a later plan needs more: the earlier plans keep the old arena by reference)."""
    need = {}
    for P in plans:
        for name, (numel, dtype, zero) in P.specs.items():
            need[name] = (max(numel, need.get(name, (0,))[0]), dtype, zero)
    for name, (numel, dtype, zero) in need.items():
        cur = _ARENA.get(name)
        if cur is None or cur.numel() < numel:
            assert not torch.cuda.is_current_stream_capturing(), 'plan buffers must be sized before graph capture'
            dev = _STATE['epoch'].device
            _ARENA[name] = (torch.zeros if zero else torch.empty)(numel, dtype=dtype, device=dev)
    for P in plans:
        for name, (numel, _, _) in P.specs.items():
            t = _ARENA[name][:numel]
            if name == 'out':
                P.out = [t.view(P.M, HIDDEN)] * P.nlayers
            else:
                setattr(P, name, t)


def _plan(target, M):
    plan = _PLANS.get(M)
    if plan is None:
        plan = _PLANS[M] = _Plan(target, M)
        if not _STATE.get('preparing'):
            _bind_arena([plan])
    return plan


@torch.inference_mode()
def run(target, i, pre, positions, out_cache_loc, seq_lens, block_table, selection, skip_o=False):
    """skip_o: stop after W_vc and return o_in [M * 16384] (the caller runs the o_proj: its tensor-parallel form)."""
    if 'weights' not in _STATE:
        prepare(target)
    M = pre.shape[0]
    P = _plan(target, M)
    st = _STATE
    W = st['weights'][i]
    kv = target.layers[i].kv
    _ensure_pool(kv.device, kv.shape[0])
    kv8 = kv.view(-1)
    sel = selection.reshape(-1)
    cur = torch.cuda.current_stream()
    # KVPrep has no producer in this call (its own verify slots' shadow rows are LatentNorms'): forked at the call's
    # start, but captured after qkv so the graph launches qkv's CTAs first
    def kvprep():
        if OTF:                                        # the attention re-quantizes the pool rows itself
            return
        if KVP_IMPL == 'req2':
            st['kvprep'](sel, out_cache_loc, kv8, st['shadow'], W['inv_sigma'], M, P.kvj2, P.kvq_ctas)
        elif KVP_IMPL == 'req':
            st['kvprep'](sel, out_cache_loc, kv8, st['shadow'], W['inv_sigma'], M, P.kvj, P.kvlgj)
        else:
            st['kvprep'](sel, out_cache_loc, kv8, st['tag'], st['epoch'], st['shadow'], W['inv_sigma'], M * TOPK)

    mode = KVP_MODE
    if mode == 'prio' and M < PRIO_MIN_M:
        mode = 'side'
    if mode not in ('side', 'prio') and O_MODE == 'red16' and not O_RED:
        P.out[i].zero_()                               # development modes: on the caller's stream
    if mode == 'pre':
        kvprep()
    P.ev_fork.record(cur)
    main = cur
    if mode == 'prio':
        # the critical chain on a high-priority stream, KVPrep on the lowest: the CTA scheduler serves the chain's
        # grids first and KVPrep's CTAs fill the remaining SM slots
        main = P.hi
        main.wait_event(P.ev_fork)
    with torch.cuda.stream(main):
        P.qkv(W['qkv'], pre.reshape(-1), P.u, M)
        if mode in ('side', 'prio'):
            P.side.wait_event(P.ev_fork)
            with torch.cuda.stream(P.side):
                kvprep()
                if O_MODE == 'red16' and not O_RED and not skip_o:
                    P.out[i].zero_()                   # o_proj's split-K reductions add into it
            P.ev_join.record(P.side)
        st['latent'](P.u, W['qn'], W['kn'], st['cs'], positions, out_cache_loc, P.ql, kv8, st['shadow'],
                     W['inv_sigma'], M, st['epoch'])
        qb_join = mode in ('side', 'prio') and M >= QB_JOIN_M
        if qb_join:
            main.wait_event(P.ev_join)
        P.qb(W['qb'], P.ql, P.q, M)
        P.kc(W['kc'], P.q, P.qy, M, st['cs'], positions)
        if mode == 'serial':
            kvprep()
        if mode in ('side', 'prio') and not qb_join:
            main.wait_event(P.ev_join)
        for m0, rows, _, attn in P.attns:
            if ATTN16:
                attn(P.qy, st['shadow'], kv8, kv.shape[0], sel, P.part, P.stats, P.cnt, P.comp, st['epoch'], rows, m0)
            else:
                attn(P.qy, st['shadow'], kv8, kv.shape[0], sel, P.part, P.stats, P.cnt, P.comp, st['epoch'], W['o'],
                     W['vc'], W['sigma'], rows, m0)
        P.vc(W['vc'], P.comp, P.o_in, M)
        out = P.out[i]
        if skip_o:
            out = P.o_in
        if skip_o:
            pass
        elif O_RED:
            P.o(W['o'], P.o_in, P.o32, M)
            st['bf16out'](P.o32, out.view(-1), M * HIDDEN // 8)
        else:
            P.o(W['o'], P.o_in, out.view(-1), M)
    if mode == 'prio':
        P.ev_done.record(main)
        cur.wait_event(P.ev_done)
    return out
