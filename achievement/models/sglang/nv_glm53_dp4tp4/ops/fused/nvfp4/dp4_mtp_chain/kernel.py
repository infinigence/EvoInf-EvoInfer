"""    run(draft, ids, positions, prev_hidden, out_cache_loc, seq_lens, block_table, selection) -> hidden [M, 6144]

Symmetric memory (torch _SymmetricMemory over draft.group_name, rendezvous in prepare): GH, GR, GO, ATT and the
reduce-scatter receive buffer R. Lamport payloads use -0.0 as their empty sentinel, with numerical -0.0 sent as +0.0.
The local qkv buffer uses the same protocol at M <= 16 to overlap latent normalization with the producer's tail.
The optional whole-projection DP path uses SeamGather and two alternating GL buffers. Plans depend on M only;
the seed, ids, hidden state, positions and current draft.kv are read on each call. No index-cache writes.
"""
from __future__ import annotations

import os
import sys

os.environ.setdefault('CUTE_DSL_ARCH', 'sm_103a')
_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import torch  # noqa: E402
import cutlass  # noqa: E402
import cutlass.cute as cute  # noqa: E402
from cutlass import BFloat16, Float32, Int32, Int64  # noqa: E402

from .dpc import attn_fm as FM  # noqa: E402
from .dpc import comm as CM  # noqa: E402
from .dpc import comm_tp as TPC  # noqa: E402
from .dpc import eh as EH  # noqa: E402
from .dpc import gemm2 as G2  # noqa: E402
from .dpc import l2pf as L2P  # noqa: E402
from .dpc import moe as MOE  # noqa: E402
from .dpc import prep as PR  # noqa: E402
from .dpc import vc_comb as VCC  # noqa: E402

H = 6144
MMAX = 32                         # rows (requests) per rank
HEADS, HEAD, NOPE, ROPE, LAT, VDIM = 64, 256, 192, 64, 512, 256
Q_LORA, U_W = 2048, 2624
QY_W = LAT + ROPE                 # 576
TOPK = 2048
SMS = 148
RS_KSPLIT = int(os.environ.get('DPC_RS_KSPLIT', '12'))
# the tensor-parallel eh_proj / o_proj (comm_tp: each rank streams 1536 of their 6144 output rows for all 4 M gathered
# rows) up to this many rows per rank; the DP path (whole weights on every rank) above it
TP_MAX_M = int(os.environ.get('DPC_TP_MAX_M', '32'))
# GEMMs on the M = 128 2-CTA MMA (64 weight rows per CTA: twice the CTAs of the per-CTA-bandwidth-bound skinny GEMMs):
# eh = eh_tp, o = o_tp, qkv = qkv_a's one-chain structure (M > 16; the 4-split one has 88 CTAs already)
G64 = set(v for v in os.environ.get('DPC_G64', 'eh,o,qkv').split(',') if v)
COMB_CAP_M = tuple(int(v) for v in os.environ.get('DPC_COMB_CAP_M', '3,8').split(','))
LN_POLL = os.environ.get('DPC_LN_POLL', '1') == '1'
ROUTE_SMALL = os.environ.get('DPC_ROUTE_SMALL', '1') == '1'
ROUTE_NARROW_M = int(os.environ.get('DPC_ROUTE_NARROW_M', '8'))
TP_STAGES_N32 = int(os.environ.get('DPC_TP_STAGES_N32', '22'))
PF_KC = os.environ.get('DPC_PF_KC', '1') == '1'
QKV_STAGES_M64 = int(os.environ.get('DPC_QKV_STAGES_M64', '22'))
VC_MC = os.environ.get('DPC_VC_MC', '1') == '1'
VC_COMB = os.environ.get('DPC_VC_COMB', '1') == '1'
KV_PREFETCH = os.environ.get('DPC_KV_PREFETCH', '0') == '1'
G_STG_SPEC = os.environ.get('DPC_G_STG', '1:0/0,2-32:6/6')
QB_KC = os.environ.get('DPC_QB_KC', '1') == '1'
RS_PARTS_SPEC = os.environ.get('DPC_RS_PARTS', '1-9:4,10-18:2,19-32:1')
PF_HELP = set(v for v in os.environ.get('DPC_PF_HELP', 'o').split(',') if v)
PF_MIN_M = int(os.environ.get('DPC_PF_MIN_M', '8'))
# ... these helpers forked at the call's start (EhGather's HBM-idle window, in consumption order) instead of at
# their default spots (qkv after EhGather, qb after EhReturn)
PF_START = set(v for v in os.environ.get('DPC_PF_START', '').split(',') if v)
PF_EXP = int(os.environ.get('DPC_PF_EXP', '6'))
PF_EXP_MIN_M = int(os.environ.get('DPC_PF_EXP_MIN_M', '24'))
G1_SK_MAX_M = int(os.environ.get('DPC_G1_SK_MAX_M', '4'))


def rs_parts(M):
    for item in RS_PARTS_SPEC.split(','):
        rng, parts = item.split(':')
        lo, _, hi = rng.partition('-')
        if int(lo) <= M <= int(hi or lo):
            return int(parts)
    return 1


def g_stg(M, mode):
    """The ring-depth table's entry for M rows per rank and grouped GEMM `mode` (1 / 2); 0 = as many as fit."""
    for item in G_STG_SPEC.split(','):
        rng, depths = item.split(':')
        lo, _, hi = rng.partition('-')
        if int(lo) <= M <= int(hi or lo):
            return int(depths.split('/')[mode - 1])
    return 0

EH_SPLITS = (0, 64, 128, 192)                       # eh_proj, K 12288: cuBLAS split-K 3 (every M)
O_SPLITS = (0, 86, 172, 256)                        # o_proj, K 16384: cuBLAS split-K 3 at 5504 / 11008 (every M)
QKV_SPLITS_SMALL = (0, 24, 48, 72, 96)              # qkv_a, K 6144, M <= 16: dsv3_fused_a_gemm's 4 K quarters
QKV_FUSED_A_MAX_M = 16                              # M > 16: the TGV GEMM, one chain (q_b / w_kc / w_vc: one chain)


# the split-K partials' ordered sum: dsm (the split CTA pairs of a tile in one cluster, DSMEM reads after a cluster
# barrier) or lsum (FP32 partials through global scratch + an arrival counter); the same FP32 adds in split order
SPLIT_SUM = os.environ.get('DPC_SPLIT_SUM', 'dsm')
EO_MC = os.environ.get('DPC_EO_MC', '1') == '1' and SPLIT_SUM == 'dsm'


def _splits_kw(bounds):
    S = len(bounds) - 1
    return dict(ksplit=S, lsum=SPLIT_SUM == 'lsum', kbounds=bounds) if S > 1 else {}

_S = {}
_COMPILED = {}


def _compiled(key, build):
    hit = _COMPILED.get(key)
    if hit is None:
        hit = _COMPILED[key] = build()
    return hit


class _Gemm:
    """A compiled 2-CTA Gemm2 and its placeholders (dp4_attn_noidx/kernel.py's)."""

    def __init__(self, dev, n_out, K, cta_n, **kw):
        cfg = G2.Gemm2(n_out, K, cta_n, **kw)
        key = ('gemm2', n_out, K, cta_n, tuple(sorted((k, str(v)) for k, v in kw.items())))
        self.fn = _compiled(key, lambda: G2.compile_gemm2(cfg))
        self.cfg = cfg
        self.cs0 = torch.zeros(1, dtype=torch.float32, device=dev)       # placeholders (read by rope only)
        self.pos0 = torch.zeros(1, dtype=torch.int64, device=dev)

    def __call__(self, W, X, Y, rows, cs=None, pos=None, W2=None, Y2=None):
        if W2 is not None:
            self.fn(W, X, Y, self.cs0 if cs is None else cs, self.pos0 if pos is None else pos, W2, Y2, rows)
        else:
            self.fn(W, X, Y, self.cs0 if cs is None else cs, self.pos0 if pos is None else pos, rows)


def _pf_for(g):
    """The compiled L2 prefetch helper of a blocked Gemm2 (its tiles, K tiles, block bytes, split bounds, prologue)."""
    cfg = g.cfg
    assert cfg.blocked and cfg.batch == 1 and cfg.mt == 1
    kb = cfg.kbounds or (0, cfg.k_tiles)
    key = ('l2pf', cfg.tiles, cfg.k_tiles, cfg.TR * cfg.cta_k * 2, kb, cfg.stages)
    return _compiled(key, lambda: _compile_addr(L2P.WeightPrefetch(cfg.tiles, cfg.k_tiles, cfg.TR * cfg.cta_k * 2, kb,
                                                                   cfg.stages)))


N_BUCKETS = (32, 64, 96, 128)


def n_bucket(n):
    return next(b for b in N_BUCKETS if b >= n)


def vcc_rows(M, nsm=SMS):
    """VcComb's build for M rows: its own for M <= 4 (the latency-bound widths keep every W_vc tile in the ring), else
    the widest M with the same split count (one build per split count: its staging holds rows x splits chunks)."""
    ns = max(len(r) for r in FM.split_table(M, nsm))
    if M <= 4:
        return ns, M
    return ns, max(m for m in range(5, MMAX + 1) if max(len(r) for r in FM.split_table(m, nsm)) == ns)


def attn_splits(M):
    """Splits of a row's 64 selection stages: one wave of 148 SMs."""
    return max(1, min(16, SMS // M))


def _fake_args(obj):
    import inspect
    fn = type(obj).__call__
    fn = getattr(fn, '__wrapped__', fn)
    args = []
    for name, par in inspect.signature(fn).parameters.items():
        if name in ('self', 'stream'):
            continue
        ann = str(par.annotation)
        if 'Tensor' in ann:
            args.append(cute.runtime.make_fake_compact_tensor(Int32, (cute.sym_int(),), stride_order=(0,),
                                                              assumed_align=16))
        else:
            args.append(Int64(0) if 'Int64' in ann else Int32(1))
    return args


def _compile_addr(obj):
    stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
    return cute.compile(obj, *_fake_args(obj), stream, options='--enable-tvm-ffi')


def _symm(numel, dtype, draft):
    from torch._C._distributed_c10d import _SymmetricMemory
    t = _SymmetricMemory.empty_strided_p2p((numel,), [1], dtype, draft.device, draft.group_name)
    try:
        h = _SymmetricMemory.rendezvous(t)
    except Exception:  # noqa: BLE001 - older torch: the group must be enabled for symmetric memory first
        from torch.distributed._symmetric_memory import enable_symm_mem_for_group
        enable_symm_mem_for_group(draft.group_name)
        h = _SymmetricMemory.rendezvous(t, draft.group_name)
    assert h.multicast_ptr != 0, 'NVLS multicast is required'
    return t, h


class _Plan:
    def __init__(self, S, M):
        dev = S['dev']
        self.M = M
        N = 32
        # the sparse MLA: FlashMLA's split schedule for M rows (num_sm_parts = the device's SMs), its arithmetic
        tab = FM.split_table(M, S['nsm'])
        self.ns = max(len(r) for r in tab)
        bmax = max(b1 - b0 for r in tab for b0, b1 in r)
        flat = [v for r in tab for sp in range(self.ns) for v in (r[sp] if sp < len(r) else (0, 0))]
        self.fm_tab = torch.tensor(flat, dtype=torch.int32, device=dev)
        fl = PR.fake_flat
        self.attn = _compiled(('attn_fm', self.ns, bmax), lambda: PR.compile_obj(
            FM.AttnFM(self.ns, bmax, S['scale']), fl(BFloat16), fl(cutlass.Uint8), fl(Int32, align=4),
            fl(Int32, align=4), fl(Float32), fl(Float32), fl(Int64, align=16), fl(BFloat16, align=16), Int32(1)))
        cap = (M * HEADS + SMS - 1) // SMS if COMB_CAP_M[0] <= M <= COMB_CAP_M[1] else 0
        self.comb = _compiled(('attn_comb', self.ns, cap), lambda: PR.compile_obj(
            FM.AttnCombine(self.ns, cap), fl(Float32), fl(Float32), fl(Int32, align=4), fl(BFloat16), Int32(1)))
        self.vcc = None
        if VC_COMB:
            vns, vrows = vcc_rows(M, S['nsm'])
            assert vns == self.ns
            self.vcc = _compiled(('vcc', vns, vrows), lambda: VCC.compile_vc_comb(VCC.VcComb(vns, vrows)))
        n4 = 4 * M
        self.rs = _Gemm(dev, MOE.RSW, H, n_bucket(n4), ksplit=RS_KSPLIT, out_dtype=Float32, blocked=True)
        nch = min(8, (n4 + 15) // 16)
        st = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
        fl = PR.fake_flat
        stg = tuple(min(g_stg(M, mode), MOE.Grouped.max_stages(mode, nch)) for mode in (1, 2))

        sk = M <= G1_SK_MAX_M

        def grouped(mode):
            return cute.compile(MOE.Grouped(mode, SMS, stg=stg[mode - 1], nch=nch, sk=sk and mode == 1),
                                fl(BFloat16), fl(BFloat16), fl(Int32), fl(Int32), fl(Int32), fl(Int32), fl(Int32),
                                fl(Int32), fl(BFloat16), fl(Float32), fl(Float32), fl(Int32), Int32(1), st,
                                options='--enable-tvm-ffi')
        self.g1 = _compiled(('g1', nch, stg[0], sk), lambda: grouped(1))
        self.g2 = _compiled(('g2', nch, stg[1]), lambda: grouped(2))
        # qkv_a: the reference's structure at M rows (fused_a's 4 quarters up to 16, one chain above)
        qb = QKV_SPLITS_SMALL if M <= QKV_FUSED_A_MAX_M else (0, H // 64)
        self.qkv64 = M > QKV_FUSED_A_MAX_M and 'qkv' in G64
        self.lnpoll = LN_POLL and M <= QKV_FUSED_A_MAX_M and SPLIT_SUM == 'dsm'
        self.qkv = _Gemm(dev, U_W, H, 32, blocked=True, **_splits_kw(qb), **({'m64': True} if self.qkv64 else {}),
                         **({'unz': True} if self.lnpoll else {}),
                         **({'stage_cap': QKV_STAGES_M64} if self.qkv64 else {}))
        self.tp = M <= TP_MAX_M
        if self.tp:
            mc = dict(mc=True, y_row=H) if EO_MC else {}
            mc['stage_cap'] = TP_STAGES_N32
            self.eh_tp = _Gemm(dev, TPC.TPC, 2 * H, n_bucket(n4), blocked=True, **_splits_kw(EH_SPLITS),
                               **({'m64': True} if 'eh' in G64 else {}), **mc)
            self.o_tp = _Gemm(dev, TPC.TPC, TPC.OIN, n_bucket(n4), blocked=True, **_splits_kw(O_SPLITS),
                              **({'m64': True} if 'o' in G64 else {}), **mc)
        self.pfe = None
        if self.tp and PF_EXP > 0 and M >= PF_EXP_MIN_M:
            ebytes = MOE.G1T * (H // MOE.BK) * 128 * MOE.BK * 2
            self.pfe = _compiled(('l2pf_range', PF_EXP * ebytes), lambda: _compile_addr(L2P.RangePrefetch(PF_EXP * ebytes, SMS)))
        self.pf = {}
        if self.tp and M >= PF_MIN_M:
            for key, g in (('eh', self.eh_tp), ('o', self.o_tp), ('qkv', self.qkv), ('qb', S['g_qb'])):
                if key in PF_HELP:
                    self.pf[key] = _pf_for(g)


def prepare(draft) -> None:
    dev = draft.device
    L = draft.layer
    S = _S
    S['dev'] = dev
    S['rank'] = draft.rank
    S['eps'] = float(draft.eps)
    S['scale'] = float(draft.softmax_scale)
    assert draft.world == 4
    bf, f32, i32 = torch.bfloat16, torch.float32, torch.int32
    z = lambda *s, dt=bf: torch.zeros(*s, dtype=dt, device=dev)  # noqa: E731
    with torch.inference_mode():
        blk = G2.block_weight
        # ---- weights: lossless re-layouts (tile-contiguous TMA boxes)
        S['w_eh'] = blk(L.eh_proj.contiguous())
        S['w_qkv'] = blk(L.fused_qkv_a.contiguous())
        if 'qkv' in G64:
            S['w_qkv64'] = blk(L.fused_qkv_a.contiguous(), rows=64)      # the M > 16 plans' 64-row tiles
        S['w_qb'] = blk(L.q_b.contiguous())
        kc = L.w_kc.transpose(1, 2)                         # [64, 512, 192]: contiguous already (K-major storage)
        vc = L.w_vc.transpose(1, 2)                         # [64, 256, 512]
        assert kc.is_contiguous() and vc.is_contiguous()
        S['w_kc'] = blk(kc)
        S['w_vc'] = blk(vc)
        S['w_o'] = blk(L.o_proj.contiguous())
        r = draft.rank
        S['w_eh_tp'] = blk(L.eh_proj[TPC.TPC * r: TPC.TPC * (r + 1)].contiguous(), rows=64 if 'eh' in G64 else 128)
        S['w_o_tp'] = blk(L.o_proj[TPC.TPC * r: TPC.TPC * (r + 1)].contiguous(), rows=64 if 'o' in G64 else 128)
        mlp = L.mlp
        S['w_rs'] = blk(torch.cat([mlp.router_w, mlp.shared_gate_up]).contiguous())
        S['bias'] = mlp.router_bias.float().contiguous()
        S['W1t'], S['W2t'] = MOE.pack_experts(mlp, dev)
        S['embed'] = L.embed
        assert L.embed.is_contiguous() and L.embed.dtype == bf
        for k in ('enorm', 'hnorm', 'norm_in', 'norm_post', 'head_norm', 'q_a_norm', 'kv_a_norm'):
            S[k] = getattr(L, k).contiguous().reshape(-1)
        S['cs'] = draft.cos_sin.contiguous().reshape(-1)
        # ---- per-call scratch (MMAX rows); the FP32 reduction targets are zero at rest (their consumers re-zero)
        S['comb'] = z(MMAX, 2 * H)
        S['residual'] = z(MMAX, H)
        S['pre'] = z(MMAX, H)
        S['u'] = z(MMAX * U_W)
        S['u'].view(torch.int16).fill_(CM.SENTINEL)
        S['ql'] = z(MMAX * Q_LORA)
        S['q'] = z(MMAX * HEADS * HEAD)
        S['qy'] = z(MMAX * HEADS * QY_W)
        S['nsm'] = torch.cuda.get_device_properties(dev).multi_processor_count
        npart = max(m * max(len(r) for r in FM.split_table(m, S['nsm'])) for m in range(1, MMAX + 1))
        S['part'] = z(npart * HEADS * LAT, dt=f32)          # the splits' FP32 partials (FlashMLA's o_accum)
        S['stats'] = z(npart * HEADS, dt=f32)               # their lse
        S['comp'] = z(MMAX * HEADS * LAT)
        S['o_in'] = z(MMAX * HEADS * VDIM)
        S['attn'] = z(MMAX * H)                             # o_proj's BF16 output
        # the ordered split-K GEMMs' FP32 partials (one GEMM at a time) and their tile counters (zero at rest)
        S['lsum_cs'] = z(3 * 4 * MMAX * H, dt=f32)
        S['lsum_pos'] = {k: torch.zeros(64, dtype=torch.int64, device=dev) for k in ('eh', 'qkv', 'o', 'eh_tp', 'o_tp')}
        S['res_mid'] = z(MMAX, H)
        S['rsb'] = z(MOE.MMAX * MOE.RSW, dt=f32)
        S['meta'] = z(MOE.META, dt=i32)
        S['explist'] = z(MOE.NEX + 3, dt=i32)
        S['seg'] = z(MOE.NEX + 3, dt=i32)
        S['ecnt'] = z(MOE.NEX + 3, dt=i32)
        S['slot_tok'] = z(MOE.SLOTS, dt=i32)
        S['tab'] = z(MOE.TAB, dt=i32)
        S['h'] = z(MOE.SLOTS * MOE.INTER)
        S['y'] = z(MOE.SLOTS * H)
        S['outs'] = [z(MMAX, H), z(MMAX, H)]
        S['flip'] = 0
        S['dummy'] = z(4, dt=i32)
        # ---- symmetric buffers: GL [2][4 x MMAX rows][H], R [4 sources][MMAX][H], every element -0.0 at rest
        gln = 4 * MMAX * H
        gl, hgl = _symm(2 * gln, bf, draft)
        gl.view(torch.int16).fill_(CM.SENTINEL)
        r, hr = _symm(4 * CM.MAX_ROWS * H, bf, draft)
        r.view(torch.int16).fill_(CM.SENTINEL)
        S.update(gl=gl, hgl=hgl, gl_mc=hgl.multicast_ptr, gln=gln, lpar=0, r=r, hr=hr, r_ptrs=list(hr.buffer_ptrs))
        # the TP path: GH (prev_hidden + id rows), GR (residual), GO (o_in), ATT (o_proj output), all 4 x MMAX rows
        for name, width in (('gh', TPC.GHW), ('gr', H), ('go', TPC.OIN), ('att', H)):
            t_, h_ = _symm(4 * MMAX * width, bf, draft)
            t_.view(torch.int16).fill_(CM.SENTINEL)
            S[name], S['h' + name] = t_, h_
            S[name + '_mc'] = h_.multicast_ptr
        t_, h_ = _symm(4 * MMAX * H, bf, draft)
        t_.zero_()
        S['ghh'], S['hghh'], S['ghh_mc'] = t_, h_, h_.multicast_ptr
        S['last_out'] = None
        S['comb4'] = z(4 * MMAX, 2 * H)
        S['ey'] = z(4 * MMAX * TPC.TPC)                     # the TP eh_proj / o_proj slices (BF16)
        S['oy'] = z(4 * MMAX * TPC.TPC)
        S['xt'] = z(4 * MMAX, H)
        # ---- kernels (every width's plan compiled here, before any capture)
        S['ehnorm'] = _compile_addr(EH.EhNorm(S['eps']))
        S['innorm'] = _compile_addr(EH.InNorm(S['eps'], bf16_in=True))
        S['latent'] = PR.compile_obj(PR.LatentNorms(S['eps'], bf16_in=True, kv_prefetch=KV_PREFETCH),
                                     PR.fake_flat(BFloat16), PR.fake_flat(BFloat16), PR.fake_flat(BFloat16),
                                     PR.fake_flat(Float32), PR.fake_flat(Int64, align=8), PR.fake_flat(Int64, align=8),
                                     PR.fake_flat(BFloat16), PR.fake_flat(cutlass.Uint8), PR.fake_flat(Int32, align=4),
                                     Int32(1))
        S['latent_p'] = PR.compile_obj(PR.LatentNorms(S['eps'], bf16_in=True, kv_prefetch=KV_PREFETCH, poll=True),
                                     PR.fake_flat(BFloat16), PR.fake_flat(BFloat16), PR.fake_flat(BFloat16),
                                     PR.fake_flat(Float32), PR.fake_flat(Int64, align=8), PR.fake_flat(Int64, align=8),
                                     PR.fake_flat(BFloat16), PR.fake_flat(cutlass.Uint8), PR.fake_flat(Int32, align=4),
                                     Int32(1))
        S['route'] = _compile_addr(MOE.Route(2.5, tpr=16))
        S['route_n'] = _compile_addr(MOE.Route(2.5, tpr=32))
        S['route_s'] = _compile_addr(MOE.Route(2.5, tpr=8, ctas=4))
        S['seam'] = CM.compile_seam_gather(bf16_in=True)
        S['reduce'] = CM.compile_reduce_seam(MOE.SH0, MOE.TAB_W)
        S['reduce_tp'] = {parts: CM.compile_reduce_seam(MOE.SH0, MOE.TAB_W, rearm_gl=False, solo=True, parts=parts)
                          for parts in sorted(set(rs_parts(M) for M in range(1, MMAX + 1)))}
        S['ehg'] = _compile_addr(TPC.EhGather(S['eps']))
        S['ehr'] = _compile_addr(TPC.EhReturn(S['eps'], push=not EO_MC))
        S['oinb'] = _compile_addr(TPC.OinBcast(push=not VC_MC))
        S['tps'] = _compile_addr(TPC.TPSeam(S['eps'], push=not EO_MC))
        N = 32
        S['g_eh'] = _Gemm(dev, H, 2 * H, N, blocked=True, **_splits_kw(EH_SPLITS))
        kc_bytes = HEADS * LAT * NOPE * 2                               # W_kc, blocked (12.6 MB)
        qb_ctas = 2 * ((HEADS * HEAD + 255) // 256)                     # q_b's grid (m128 pairs)
        S['g_qb'] = _Gemm(dev, HEADS * HEAD, Q_LORA, N, blocked=True,
                          **({'kc_cont': True} if QB_KC else ({'pf_bytes': kc_bytes // qb_ctas} if PF_KC else {})))
        assert QB_KC or not PF_KC or S['g_qb'].cfg.tiles * S['g_qb'].cfg.csplit == qb_ctas and kc_bytes % qb_ctas == 0
        S['qb_pf'] = torch.tensor([_a(S['w_kc']), 0], dtype=torch.int64, device=dev)
        S['g_kc'] = _Gemm(dev, LAT, NOPE, N, batch=HEADS, x_row=HEADS * HEAD, x_batch=HEAD, y_row=HEADS * QY_W,
                          y_batch=QY_W, rope=True, mt=2, vec_store=True, blocked=True)
        S['g_vc'] = _Gemm(dev, VDIM, LAT, N, batch=HEADS, x_row=HEADS * LAT, x_batch=LAT, y_row=HEADS * VDIM,
                          y_batch=VDIM, blocked=True)
        if VC_MC:
            S['g_vc_mc'] = _Gemm(dev, VDIM, LAT, N, batch=HEADS, x_row=HEADS * LAT, x_batch=LAT, y_row=HEADS * VDIM,
                                 y_batch=VDIM, blocked=True, vec_store=True, mc=True)
        # (the multicast VA of GO, this rank): the mc epilogue's row base
        S['vc_mc'] = torch.tensor([S['go_mc'], S['rank']], dtype=torch.int64, device=dev)
        # the eh / o slices' targets: GR / ATT columns [1536 rank, +1536) (multicast VAs)
        S['eh_mc'] = torch.tensor([S['gr_mc'] + 2 * TPC.TPC * S['rank'], 0], dtype=torch.int64, device=dev)
        S['o_mc'] = torch.tensor([S['att_mc'] + 2 * TPC.TPC * S['rank'], 0], dtype=torch.int64, device=dev)
        S['g_o'] = _Gemm(dev, H, HEADS * VDIM, N, blocked=True, **_splits_kw(O_SPLITS))
        S['side'] = torch.cuda.Stream(device=dev)
        S['tpart'] = z(SMS * 8 * 16 * 128, dt=f32)
        S['tflag'] = z(MOE.E * MOE.G1T + 64, dt=i32)
        # every width's plan (DPC_PREPARE_M, development only: a comma list of widths)
        widths = [int(v) for v in os.environ['DPC_PREPARE_M'].split(',')] if os.environ.get('DPC_PREPARE_M') \
            else range(1, MMAX + 1)
        S['plans'] = {M: _Plan(S, M) for M in widths}
        torch.cuda.synchronize(dev)
    import torch.distributed as dist
    dist.barrier(group=draft.cpu_group)


def _a(t):
    return int(t.data_ptr())


@torch.inference_mode()
def run(draft, ids, positions, prev_hidden, out_cache_loc, seq_lens, block_table, selection):
    S = _S
    if not S:
        prepare(draft)
    M = int(ids.shape[0])
    assert 1 <= M <= MMAX and seq_lens.dtype == torch.int32
    P = S['plans'][M]
    R = S['rank']
    eps = S['eps']
    d = S['dummy']
    kv8 = draft.kv.view(-1)
    hid = prev_hidden if prev_hidden.is_contiguous() else prev_hidden.contiguous()
    sel = selection.reshape(-1)
    out = S['outs'][S['flip']]
    S['flip'] ^= 1
    n4 = 4 * M
    push = 0 if (S['last_out'] is not None and hid.data_ptr() == S['last_out']) else 1
    S['last_out'] = out.data_ptr()
    if P.tp:
        return _run_tp(S, P, draft, ids, positions, hid, out_cache_loc, seq_lens, sel, kv8, out, M, push)
    # ---- the eh glue
    S['ehnorm'](d, _a(ids), _a(hid), _a(S['embed']), _a(S['enorm']), _a(S['hnorm']), _a(S['comb']), M)
    S['g_eh'](S['w_eh'], S['comb'].view(-1), S['residual'].view(-1), M, S['lsum_cs'], S['lsum_pos']['eh'])
    S['innorm'](d, _a(S['residual']), _a(S['norm_in']), _a(S['residual']), _a(S['pre']), M)
    _attention(S, P, positions, out_cache_loc, seq_lens, sel, kv8, M)
    S['g_o'](S['w_o'], S['o_in'], S['attn'], M, S['lsum_cs'], S['lsum_pos']['o'])
    # ---- the post-attention seam + all-gather, the MoE, the reduce-scatter + shared_head.norm
    par = S['lpar']
    S['lpar'] = par ^ 1
    gl_loc = _a(S['gl']) + 2 * par * S['gln']
    gl_mc = S['gl_mc'] + 2 * par * S['gln']
    S['seam'](S['attn'], S['residual'].view(-1), S['norm_post'], S['res_mid'].view(-1), gl_mc, gl_loc, R, eps, M)
    X = S['gl'][par * S['gln']: par * S['gln'] + n4 * H]
    _moe(S, P, X, n4)
    S['reduce'](S['res_mid'].view(-1), S['head_norm'], out.view(-1), _a(S['y']), _a(S['tab']), *S['r_ptrs'], gl_loc,
                S['ghh_mc'], R, eps, M)
    return out[:M]


def _attention(S, P, positions, out_cache_loc, seq_lens, sel, kv8, M, tp=False, fork=None):
    """pre -> o_in: qkv, latent norms + the pool row, q_b, W_kc + RoPE, the sparse MLA over the seed, W_vc."""
    P.qkv(S['w_qkv64'] if P.qkv64 else S['w_qkv'], S['pre'].view(-1), S['u'], M, S['lsum_cs'], S['lsum_pos']['qkv'])
    S['latent_p' if P.lnpoll else 'latent'](S['u'], S['q_a_norm'], S['kv_a_norm'], S['cs'], positions, out_cache_loc,
                                            S['ql'], kv8, sel, M)
    if QB_KC:
        S['g_qb'](S['w_qb'], S['ql'], S['q'], M, S['cs'], positions, W2=S['w_kc'], Y2=S['qy'])
    else:
        S['g_qb'](S['w_qb'], S['ql'], S['q'], M, None, S['qb_pf'])
        S['g_kc'](S['w_kc'], S['q'], S['qy'], M, S['cs'], positions)
    if fork is not None:
        fork('o', S['w_o_tp'])                 # o_tp's weights warm during the attention core + VcComb + OinBcast
    P.attn(S['qy'], kv8, sel, P.fm_tab, S['part'], S['stats'], kv8.view(torch.int64), kv8.view(torch.bfloat16), M)
    if tp and P.vcc is not None:
        P.vcc(S['w_vc'], S['part'], S['stats'], S['o_in'], S['vc_mc'], M)
        return
    P.comb(S['part'], S['stats'], P.fm_tab, S['comp'], M)
    if VC_MC and tp:
        S['g_vc_mc'](S['w_vc'], S['comp'], S['o_in'], M, None, S['vc_mc'])
    else:
        S['g_vc'](S['w_vc'], S['comp'], S['o_in'], M)


def _moe(S, P, X, n4):
    """The gathered rows X [4 M, 6144] -> this rank's expert rows y (routed pairs, the shared expert's rows)."""
    d = S['dummy']
    P.rs(S['w_rs'], X, S['rsb'], n4)
    rk = 'route' if n4 > 4 * ROUTE_NARROW_M else ('route_s' if ROUTE_SMALL and n4 <= 32 else 'route_n')
    S[rk](d, _a(S['rsb']), _a(S['bias']), _a(S['meta']), _a(S['explist']),
                                                   _a(S['seg']), _a(S['ecnt']),
               _a(S['slot_tok']), _a(S['tab']), _a(S['h']), n4)
    P.g1(S['W1t'].view(-1), X, S['meta'], S['explist'], S['seg'], S['ecnt'], S['slot_tok'], S['tab'], S['h'],
         S['rsb'], S['tpart'], S['tflag'], n4)
    P.g2(S['W2t'].view(-1), S['h'], S['meta'], S['explist'], S['seg'], S['ecnt'], S['slot_tok'], S['tab'], S['y'],
         S['rsb'], S['tpart'], S['tflag'], n4)


def _run_tp(S, P, draft, ids, positions, hid, out_cache_loc, seq_lens, sel, kv8, out, M, push):
    """The tensor-parallel path (comm_tp): eh_proj and o_proj N-split over the ranks for all 4 M rows."""
    R = S['rank']
    eps = S['eps']
    d = S['dummy']
    n4 = 4 * M
    cur = torch.cuda.current_stream() if (P.pf or P.pfe is not None) else None
    side = S['side']

    def fork(key, w):
        if key in P.pf:
            side.wait_stream(cur)
            with torch.cuda.stream(side):
                P.pf[key](d, _a(w))
    fork('eh', S['w_eh_tp'])                   # during EhGather
    w_qkv = S['w_qkv64'] if P.qkv64 else S['w_qkv']
    if 'qkv' in PF_START:
        fork('qkv', w_qkv)                     # also in EhGather's window
    if 'qb' in PF_START:
        fork('qb', S['w_qb'])
    S['ehg'](d, _a(ids), _a(hid), _a(S['embed']), _a(S['enorm']), _a(S['hnorm']), S['gh_mc'], _a(S['gh']),
             _a(S['ghh']), _a(S['comb4']), R, M, push)
    if 'qkv' not in PF_START:
        fork('qkv', w_qkv)                     # during eh_tp's stream + EhReturn
    P.eh_tp(S['w_eh_tp'], S['comb4'].view(-1), S['ey'], n4, S['lsum_cs'], S['eh_mc'] if EO_MC else S['lsum_pos']['eh_tp'])
    S['ehr'](d, _a(S['ey']), S['gr_mc'], _a(S['gr']), _a(S['norm_in']), _a(S['residual']), _a(S['pre']), R, M)
    if 'qb' not in PF_START:
        fork('qb', S['w_qb'])                  # during qkv's stream + LatentNorms
    _attention(S, P, positions, out_cache_loc, seq_lens, sel, kv8, M, tp=True, fork=fork)
    S['oinb'](d, _a(S['o_in']), S['go_mc'], _a(S['go']), R, M)
    P.o_tp(S['w_o_tp'], S['go'][: n4 * TPC.OIN], S['oy'], n4, S['lsum_cs'], S['o_mc'] if EO_MC else S['lsum_pos']['o_tp'])
    if P.pfe is not None:
        side.wait_stream(cur)
        with torch.cuda.stream(side):
            P.pfe(d, _a(S['W1t']))
    S['tps'](d, _a(S['oy']), S['att_mc'], _a(S['att']), _a(S['go']), _a(S['gr']), _a(S['norm_post']),
             _a(S['res_mid']), _a(S['xt']), R, M)
    X = S['xt'][:n4].view(-1)
    _moe(S, P, X, n4)
    S['reduce_tp'][rs_parts(M)](S['res_mid'].view(-1), S['head_norm'], out.view(-1), _a(S['y']), _a(S['tab']),
                                *S['r_ptrs'], 0, S['ghh_mc'], R, eps, M)
    if P.pf or P.pfe is not None:
        cur.wait_stream(side)                  # the side branch joined before the call returns
    return out[:M]
