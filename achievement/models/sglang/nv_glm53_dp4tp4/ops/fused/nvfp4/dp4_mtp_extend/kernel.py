"""    prepare(draft)                     collective, once: weights re-laid out, symmetric buffers, kernels compiled
    begin_forward(draft, ...)          the attention's per-forward score schedule
    run(draft, ids, positions, prev_hidden, out_cache_loc, seq_lens, block_table) -> (hidden [M, 6144], selection)
"""
from __future__ import annotations

import inspect
import os
import sys
from types import SimpleNamespace

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch  # noqa: E402

from . import dp4l_comm  # noqa: E402
from . import moe_bf16 as moe  # noqa: E402
from .dp4_attn_idx import kernel as attn  # noqa: E402
from .mtpk import common as mcommon  # noqa: E402
from .mtpk import eh as meh  # noqa: E402
from .mtpk import finorm  # noqa: E402
from .mtpk import gemm as mgemm  # noqa: E402

H = 6144
MAXM = 192
WORLD = 4
TP_O_MAXM = int(os.environ.get("TP_O_MAXM", "48"))
# on the same path the eh_proj tensor-parallel too: every rank's combined rows multicast (EhNormMC), this rank's 1536
# output columns of all 4 M rows (GemmTP, cuBLAS's split-K: the same bits) multicast into every rank's Lamport gres
TP_EH = int(os.environ.get("TP_EH", "1"))
EH_TP_MS = int(os.environ.get("EH_TP_MS", "2"))
EH_TP_MS_MIN = int(os.environ.get("EH_TP_MS_MIN", "48"))
# ... in 64-row weight tiles (tcgen05 M = 64: 24 tiles, twice the CTAs; every output's K chain and the split-K sum
# order unchanged: the same bits) -- the TP eh_proj streams ~1 MB of weights per CTA at ~100 GB/s per SM otherwise
EH_TP_TM = int(os.environ.get("EH_TP_TM", "128"))
# the one-chain eh_proj (mgroup, M > 64)'s pipeline stages: 9 (216 KB of the 224 KB budget) keeps 12 % more weight /
# token bytes in flight per SM than the default 8 at 200 KB (the same K chains: the same bits)
EH_MAXST = int(os.environ.get("EH_MAXST", "8"))
# ... or as the paired-CTA GEMM in 3 token groups (idx_gemm.Gemm2Cta(msplit)): the pair shares the token operand (each CTA
# loads half the group's rows), one K chain per output (the same bits), BF16 rows stored directly
EH_2CTA_S1 = int(os.environ.get("EH_2CTA_S1", "0"))
# the own-row routing (non-TP path): each rank routes its own M normed rows (router GEMM + top-8) while the gather's
# peer rows are in flight, the records / counts are exchanged by multicast, every rank builds the same table from all
# four (dp4l_comm.SeamGatherOwn / GatherPoll, moe_bf16.RouteTop8X / RouteTable4); the gather poll before the table
OWNR = int(os.environ.get("OWNR", "0"))
# the routing in two passes: token-parallel top-8 (one warp per token, global rank atomics) + a one-CTA table
# (moe_bf16.RouteTop8 / RouteTable) instead of the 8-CTA cluster Route (issue-bound: 3 tokens per warp)
ROUTE2 = int(os.environ.get("ROUTE2", "1"))
ROUTER_KS = int(os.environ.get("ROUTER_KS", "8"))      # the router GEMM's cluster split-K
# RouteTop8 + RouteTable as one kernel with a grid barrier (moe_bf16.RouteFused): each warp scatters its own token
ROUTE_FUSED = int(os.environ.get("ROUTE_FUSED", "0"))
ROUTE_FUSED_MINR = int(os.environ.get("ROUTE_FUSED_MINR", "384"))   # from this many gathered rows (below: two passes)
# the grouped expert GEMMs with independent weight / token rings (moe_bf16.GroupedR2: ~10 weight stages in flight)
MOE_R2 = int(os.environ.get("MOE_R2", "0"))
MOE_FUSED = int(os.environ.get("MOE_FUSED", "0"))
MOE_WIDE = int(os.environ.get("MOE_WIDE", "0"))
MOE_G1 = os.environ.get("MOE_G1", "r3w")           # "r3w" | "base"
MOE_G1_MINR = int(os.environ.get("MOE_G1_MINR", "0"))   # r3w from this many gathered rows (below: Grouped, gather4)
MOE_R3_SB = int(os.environ.get("MOE_R3_SB", "0"))       # GroupedR3's token-ring stages (0: 3 at nch >= 6, else 4)
MOE_G2W = int(os.environ.get("MOE_G2W", "1"))
# RouteTable's unit order: the heavy units (>= 5 chunks) interleaved with MOE_ILV light ones each (0: heavy first)
MOE_ILV = int(os.environ.get("MOE_ILV", "3"))
MOE_EARLY2 = int(os.environ.get("MOE_EARLY2", "1"))
# G2's epilogue stages each item's (token, weight) pairs in shared memory before its accumulator wait (one load round
# trip per item instead of one per 16-token chunk: moe_bf16.Grouped(stage2))
MOE_G2_STAGE = int(os.environ.get("MOE_G2_STAGE", "0"))
# eh_proj above 64 rows where cuBLAS runs one K chain: EH_KS_BIG > 0 = a cluster split-K of that many parts instead of
# 3 token groups re-reading every weight tile (0: cuBLAS's bits, mgroup)
EH_KS_BIG = int(os.environ.get("EH_KS_BIG", "0"))
EH_2CTA = int(os.environ.get("EH_2CTA", "0"))
EH_2CTA_ALL = int(os.environ.get("EH_2CTA_ALL", "0"))  # 1: at every non-TP width (else only where cuBLAS runs one chain)
EH_2CTA_EXACT = int(os.environ.get("EH_2CTA_EXACT", "1"))
_ST = {}


EH_SPLIT = {6 * i: 3 for i in range(1, 14)}
EH_SPLIT.update({84: 2, 90: 2, 96: 3, 102: 3, 108: 3, 114: 1, 120: 1, 126: 2, 132: 1, 138: 1, 144: 1, 150: 2, 156: 2,
                 162: 1, 168: 1, 174: 1, 180: 1, 186: 1, 192: 1})


def _eh_split(M):
    return EH_SPLIT.get(M, 1)


def _bucket(M):
    return max(16, (M + 15) // 16 * 16)


def _compile_addr(obj):
    """Compile a kernel object's __call__ from its annotations (a GPU tensor first, so the TVM-FFI environment stream
    is found; Int64 addresses and Int32 scalars after it)."""
    import cutlass.cute as cute
    from cutlass import Int32, Int64
    fn = type(obj).__call__
    fn = getattr(fn, "__wrapped__", fn)
    args = []
    for name, par in inspect.signature(fn).parameters.items():
        if name in ("self", "stream"):
            continue
        ann = str(par.annotation)
        if "Tensor" in ann:
            args.append(mcommon.flat(Int32))
        else:
            args.append(Int64(0) if "Int64" in ann else Int32(1))
    stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
    return cute.compile(obj, *args, stream, options=f"--enable-tvm-ffi --gpu-arch {mcommon.ARCH}")


class _State:
    pass


def _gemm(st, key, factory, out_f32=False):
    fn = st.gemms.get(key)
    if fn is None:
        from cutlass import BFloat16, Float32, Int32
        fn = mcommon.compile_fn(factory(), mcommon.flat(BFloat16), mcommon.flat(BFloat16),
                                mcommon.flat(Float32 if out_f32 else BFloat16), Int32(1))
        st.gemms[key] = fn
    return fn


def _eh_gemm(st, M):
    """eh_proj with cuBLAS's split for this M (EH_SPLIT); one chain (S = 1) above 64 rows: 3 token groups per weight
    tile (mgroup: 144 CTAs, every output still one full-K chain -- the same bits), else all rows in one group."""
    S = _eh_split(M)
    if EH_KS_BIG and S == 1 and M > 64:
        S = EH_KS_BIG                    # a cluster split-K instead (each weight byte read once; not cuBLAS's bits)
    mg = S == 1 and M > 64
    npad = _bucket((M + 2) // 3) if mg else _bucket(M)
    mst = EH_MAXST if mg else 8
    return _gemm(st, ("eh", npad, S, mg, mst), lambda: mgemm.GemmSwapAB(
        H, 2 * H, 2 * H, 2 * H, H, npad, S, wtiled=True, push=0, max_stages=mst, mgroup=mg,
        smem_budget=(224 if mst > 8 else 200) * 1024))


def _eh_2cta(st, M):
    """Paired-CTA EH with ordered global split reduction.

    Exact mode preserves the reference's K partitions for this row count;
    the older experimental mode overrides the split count and is disabled.
    """
    from cutlass import BFloat16, Float32, Int32
    from .dp4_attn_idx import idx_gemm
    npad = _bucket(M)
    splits = _eh_split(M) if EH_2CTA_EXACT else EH_2CTA
    key = ("eh2cta", npad, splits)
    fn = st.gemms.get(key)
    if fn is None:
        fl = mcommon.flat
        g = idx_gemm.Gemm2Cta(H, 2 * H, 2 * H, 2 * H, H, npad, splits)
        fn = mcommon.compile_fn(g.call_gs, fl(BFloat16), fl(BFloat16), fl(BFloat16), fl(Float32), fl(Int32), Int32(1))
        st.gemms[key] = fn
    return fn


def _eh_2cta_s1(st, M):
    """The one-chain eh_proj (cuBLAS's S = 1 widths above 64 rows) as Gemm2Cta in 3 token groups."""
    from cutlass import BFloat16, Float32, Int32
    from .dp4_attn_idx import idx_gemm
    npad = _bucket((M + 2) // 3)
    ms = -(-M // npad)
    key = ("eh2cta_s1", npad, ms)
    fn = st.gemms.get(key)
    if fn is None:
        fl = mcommon.flat
        g = idx_gemm.Gemm2Cta(H, 2 * H, 2 * H, 2 * H, H, npad, 1, msplit=ms)
        fn = mcommon.compile_fn(g.call_gs, fl(BFloat16), fl(BFloat16), fl(BFloat16), fl(Float32), fl(Int32), Int32(1))
        st.gemms[key] = fn
    return fn


def _eh_tp(st, M):
    """The tensor-parallel eh_proj: this rank's 12 output tiles (1536 columns) of all 4 M gathered rows, cuBLAS's
    split for the per-rank M (EH_SPLIT: the K parts summed in order, as the single-rank GEMM: the same bits), each row
    slice multimem.st'ed into every rank's Lamport gres (-0.0 sent as +0.0); its producers wait for EhNormMC's
    cumulative counters (idx_gemm.GemmTP(cum))."""
    from cutlass import BFloat16, Float32, Int32, Int64
    from .dp4_attn_idx import idx_gemm
    S = _eh_split(M)
    ms = EH_TP_MS if WORLD * M >= EH_TP_MS_MIN else 1
    npad = _bucket(-(-WORLD * M // ms))
    ms = -(-WORLD * M // npad)
    from .dp4_attn_idx import idx_gemm as _ig
    tm = EH_TP_TM
    key = ("eh_tp", npad, S, ms, _ig.A_RR, tm)
    fn = st.gemms.get(key)
    if fn is None:
        g = idx_gemm.GemmTP(1536, 2 * H, 2 * H, 2 * H, H, npad, S, lam_out=True, cum=True, msplit=ms, tm=tm)
        fn = mcommon.compile_fn(g.call_tp, mcommon.flat(BFloat16), mcommon.flat(BFloat16), mcommon.flat(Float32),
                                mcommon.flat(Int32), Int64(0), Int64(0), Int64(0), Int64(0), Int32(0), Int32(1))
        st.gemms[key] = fn
    return fn, S


def _fused(st, R):
    """GEMM1 + GEMM2 in one persistent kernel (moe_bf16.GroupedFused), built for min(NB / 16, ceil(R / 16)) chunks."""
    nch = min(moe.NB // 16, (R + 15) // 16)
    fn = st.grouped.get(("fused", nch, MOE_WIDE))
    if fn is None:
        from cutlass import BFloat16, Float32, Int32
        fl = mcommon.flat
        fn = mcommon.compile_fn(moe.GroupedFused(st.sms, nch, wide=bool(MOE_WIDE)), fl(BFloat16), fl(BFloat16),
                                fl(BFloat16), fl(BFloat16), fl(Int32), fl(Int32), fl(Int32), fl(Float32), fl(Float32),
                                fl(Int32), Int32(1))
        st.grouped[("fused", nch, MOE_WIDE)] = fn
    return fn


def _router_gemm(st, R):
    """The router logits of the R gathered rows (fp32): 2 weight tiles x token groups x a 4-way cluster split-K."""
    npad = 128 if R > 128 else _bucket(R)
    ks = ROUTER_KS
    return _gemm(st, ("router", npad, ks), lambda: mgemm.GemmSwapAB(moe.E, H, H, H, moe.E, npad, ks, wtiled=True,
                                                                    push=0, max_stages=8, out_f32=True, mgroup=True),
                 out_f32=True)


def _build(draft):
    from cutlass import BFloat16, Float32, Int32, Int64
    fl = mcommon.flat
    st = _State()
    dev = draft.device
    L = draft.layer
    st.eps = float(draft.eps)
    st.rank = draft.rank
    bf16, f32, i32 = torch.bfloat16, torch.float32, torch.int32
    z = lambda *s, dt=bf16: torch.zeros(*s, dtype=dt, device=dev)  # noqa: E731
    st.sms = torch.cuda.get_device_properties(dev).multi_processor_count
    # the attention operator's view of the layer (its target.layers[0]); the pools are re-bound on every call
    st.lay = SimpleNamespace(fused_qkv_a=L.fused_qkv_a, q_a_norm=L.q_a_norm, kv_a_norm=L.kv_a_norm, q_b=L.q_b,
                             w_kc=L.w_kc, w_vc=L.w_vc, o_proj=L.o_proj, indexer=L.indexer, kv=draft.kv,
                             index_cache=draft.index_cache)
    st.tgt = SimpleNamespace(layers=[st.lay], cos_sin=draft.cos_sin, eps=draft.eps, softmax_scale=draft.softmax_scale,
                             rank=draft.rank, world=draft.world, device=dev, group_name=draft.group_name,
                             cpu_group=draft.cpu_group)
    attn.prepare(st.tgt)
    st.comm = dp4l_comm.Comm(st.tgt, st.eps)
    # ---------------- the glue's weights
    st.embed = L.embed
    assert st.embed.is_contiguous() and st.embed.dtype == bf16
    st.enorm, st.hnorm = L.enorm.contiguous(), L.hnorm.contiguous()
    st.norm_in, st.norm_post = L.norm_in.contiguous(), L.norm_post.contiguous()
    st.head_norm = L.head_norm.contiguous()
    assert L.eh_proj.shape == (H, 2 * H) and L.eh_proj.dtype == bf16
    st.w_eh = mgemm.tile_weights(L.eh_proj.contiguous())
    from .dp4_attn_idx import idx_gemm
    st.w_eh_tp = idx_gemm.tile_weights(L.eh_proj[1536 * st.rank: 1536 * (st.rank + 1)].contiguous())
    st.w_eh_tp64 = idx_gemm.tile_weights(L.eh_proj[1536 * st.rank: 1536 * (st.rank + 1)].contiguous(), tm=64)
    # ---------------- the MoE's weights (this rank's TP4 slice)
    mlp = L.mlp
    assert mlp.router_w.shape == (moe.E, H)
    st.w_router = mgemm.tile_weights(mlp.router_w.contiguous())
    st.bias = mlp.router_bias.float().contiguous()
    st.W1t, st.W2t = moe.pack_experts(mlp, dev)
    # ---------------- buffers
    st.combined = z(MAXM, 2 * H)
    st.residual, st.pre = z(MAXM, H), z(MAXM, H)
    st.logits = z(WORLD * MAXM * moe.E, dt=f32)
    st.meta = z(moe.META, dt=i32)
    st.units = z(moe.UMAX * moe.UW, dt=i32)
    st.slot_tok = z(moe.SLOTS, dt=i32)
    st.slot_w = z(moe.SLOTS, dt=f32)
    st.ecnt = z(moe.E + 16, dt=i32)                  # RouteTop8's per-expert counters: zero at rest
    st.rec = z(moe.RMAX * moe.TOPK_E * 2, dt=i32)
    st.done1 = z(moe.UMAX + 16, dt=i32)                # GroupedFused's per-unit G1 completion counts (RouteTable zeroes)
    st.h = z(moe.SLOTS, moe.INTER)
    st.acc = z(WORLD * MAXM, H, dt=f32)            # the MoE partial (fp32): zero at rest, re-zeroed by the RS
    st.out = [z(MAXM, H), z(MAXM, H)]                # hidden, alternating per call (a call's input is the last one's)
    st.opar = 0
    st.dummy = z(4, dt=i32)
    st.eh_part = z(3 * 12 * WORLD * 48 * 128, dt=f32)      # the TP eh_proj's split-K partials
    st.eh_cnt = z(64, dt=i32)                              # its per-tile arrival counters (zero at rest)
    if EH_2CTA or EH_2CTA_EXACT:
        st.eh2_part = z((3 if EH_2CTA_EXACT else EH_2CTA) * 192 * H, dt=f32)
        st.eh2_cnt = z(64, dt=i32)
    # ---------------- kernels (the M-bucketed GEMMs on first use)
    st.gemms = {}
    st.f_ehnorm = _compile_addr(meh.EhNorm(st.eps))
    st.f_ehmc = _compile_addr(meh.EhNormMC(st.eps))
    st.f_rms = finorm.compile_rmsnorm(H)
    st.f_route = mcommon.compile_fn(moe.Route(2.5), fl(Float32), fl(Float32), fl(Int32), fl(Int32), fl(Int32),
                                    fl(Float32), Int32(1))
    st.f_rt8 = mcommon.compile_fn(moe.RouteTop8(2.5), fl(Float32), fl(Float32), fl(Int32), fl(Int32), Int32(1))
    st.rtabs = {}
    st.rbar = z(4, dt=i32)                                 # RouteFused's grid barrier / re-zero counters (zero at rest)
    st.rarr = z(4, dt=i32)                                 # RouteTop8X's arrival counter (zero at rest)
    st.f_rt8x = mcommon.compile_fn(moe.RouteTop8X(2.5), fl(Float32), fl(Float32), fl(Int32), fl(Int32), Int64(0),
                                   Int32(0), Int32(1))
    if ROUTE_FUSED:
        st.f_rfused = mcommon.compile_fn(moe.RouteFused(2.5, MOE_ILV), fl(Float32), fl(Float32), fl(Int32), fl(Int32),
                                         fl(Int32), fl(Int32), fl(Int32), fl(Float32), fl(Int32), Int32(1))
    st.grouped = {}
    return st


def _rtab(st):
    """RouteTable for the current settings (MOE_ILV, moe.MOE_GLAST), compiled on first use (an eager call)."""
    key = (MOE_ILV, bool(moe.MOE_GLAST), bool(moe.MOE_RR))
    fn = st.rtabs.get(key)
    if fn is None:
        from cutlass import Float32, Int32
        fl = mcommon.flat
        fn = mcommon.compile_fn(moe.RouteTable(MOE_ILV, glast=key[1], rr=key[2]), fl(Int32), fl(Int32), fl(Int32),
                                fl(Int32),
                                fl(Int32), fl(Float32), fl(Int32), Int32(1))
        st.rtabs[key] = fn
    return fn


def _rtab4(st):
    """RouteTable4 for the current settings, compiled on first use (an eager call)."""
    key = ("x", MOE_ILV, bool(moe.MOE_GLAST), bool(moe.MOE_RR))
    fn = st.rtabs.get(key)
    if fn is None:
        from cutlass import Float32, Int32
        fl = mcommon.flat
        fn = mcommon.compile_fn(moe.RouteTable4(MOE_ILV, glast=key[2], rr=key[3]), fl(Int32), fl(Int32), Int32(0),
                                fl(Int32), fl(Int32), fl(Int32), fl(Float32), fl(Int32), Int32(1))
        st.rtabs[key] = fn
    return fn


def _grouped(st, mode, R):
    """The grouped expert GEMM of `mode` built for min(8, ceil(R / 16)) token chunks per unit (more weight stages at
    small widths). (W, X, meta, units, slot_tok, slot_w, dst, R): g1's dst = the SwiGLU rows h, g2's = the fp32 acc."""
    nch = min(moe.NB // 16, (R + 15) // 16)
    r3w = mode == 1 and MOE_G1 == "r3w" and R >= MOE_G1_MINR
    early = bool(MOE_EARLY2) and bool(ROUTE2) and not MOE_FUSED and (mode == 1 or MOE_G2W) and not MOE_R2
    stage2 = mode == 2 and MOE_G2W and bool(MOE_G2_STAGE)
    gkey = (mode, nch, r3w, early, stage2, bool(moe.MOE_RR))
    fn = st.grouped.get(gkey)
    if fn is None:
        from cutlass import BFloat16, Float32, Int32
        fl = mcommon.flat
        if r3w:
            obj = moe.GroupedR3(1, st.sms, nch, wide=True, sb=MOE_R3_SB, early=early)
        elif mode == 2 and MOE_G2W:
            obj = moe.Grouped(2, st.sms, nch, wide=True, early=early, stage2=stage2)
        else:
            obj = moe.GroupedR2(mode, st.sms, nch) if MOE_R2 else moe.Grouped(mode, st.sms, nch, early=early)
        fn = mcommon.compile_fn(obj, fl(BFloat16), fl(BFloat16), fl(Int32), fl(Int32),
                                fl(Int32), fl(Float32), fl(BFloat16 if mode == 1 else Float32), fl(Int32), Int32(1))
        st.grouped[gkey] = fn
    return fn


def prepare(draft):
    _ST["st"] = _build(draft)
    torch.cuda.synchronize()


def _get(draft):
    st = _ST.get("st")
    if st is None:
        st = _ST["st"] = _build(draft)
    return st


def begin_forward(draft, positions, out_cache_loc, seq_lens, block_table):
    st = _get(draft)
    st.lay.kv, st.lay.index_cache = draft.kv, draft.index_cache
    attn.begin_forward(st.tgt, positions, out_cache_loc, seq_lens, block_table)


@torch.inference_mode()
def run(draft, ids, positions, prev_hidden, out_cache_loc, seq_lens, block_table):
    st = _get(draft)
    M = int(ids.numel())
    assert 1 <= M <= MAXM and M % 6 == 0
    st.lay.kv, st.lay.index_cache = draft.kv, draft.index_cache
    hid = prev_hidden if prev_hidden.is_contiguous() else prev_hidden.contiguous()
    comm = st.comm
    tp = M <= TP_O_MAXM
    tp_eh = tp and bool(TP_EH)
    # ---- the glue: embedding + enorm | hnorm, eh_proj, input RMSNorm
    if tp_eh:
        gc_mc, f_cnt, tgt = comm.eh_mc_args(M)
        st.f_ehmc(st.dummy, ids.data_ptr(), hid.data_ptr(), st.embed.data_ptr(), st.enorm.data_ptr(),
                  st.hnorm.data_ptr(), gc_mc, f_cnt, tgt, M)
        fn, S = _eh_tp(st, M)
        ctr_addr, f_rel, f_wait, y_mc = comm.eh_tp_args(M)
        from cutlass import Int64
        w_tp = st.w_eh_tp64 if EH_TP_TM == 64 else st.w_eh_tp
        fn(w_tp.view(-1), comm.gathered_comb(M), st.eh_part[: S * 1536 * WORLD * M], st.eh_cnt,
           Int64(ctr_addr), Int64(f_rel), Int64(f_wait), Int64(y_mc), 1536 * comm.rank, WORLD * M)
        comm.poll_res(st.residual, M)
    else:
        st.f_ehnorm(st.dummy, ids.data_ptr(), hid.data_ptr(), st.embed.data_ptr(), st.enorm.data_ptr(),
                    st.hnorm.data_ptr(), st.combined.data_ptr(), M)
        if EH_2CTA_S1 and _eh_split(M) == 1 and M > 64:
            _eh_2cta_s1(st, M)(st.w_eh.view(-1), st.combined.view(-1), st.residual.view(-1), st.eh2_part, st.eh2_cnt, M)
        elif ((EH_2CTA_EXACT and _eh_split(M) > 1)
                or (not EH_2CTA_EXACT and EH_2CTA and (EH_2CTA_ALL or (_eh_split(M) == 1 and M > 64)))):
            _eh_2cta(st, M)(st.w_eh.view(-1), st.combined.view(-1), st.residual.view(-1), st.eh2_part, st.eh2_cnt, M)
        else:
            _eh_gemm(st, M)(st.w_eh.view(-1), st.combined.view(-1), st.residual.view(-1), M)
    st.f_rms(st.residual[:M], st.norm_in, st.pre[:M], M, st.eps)
    # ---- the attention (writes this call's KV rows and index keys), the post-attention seam, the all-gather
    lam = not tp
    ownr = lam and bool(OWNR) and bool(ROUTE2) and not ROUTE_FUSED
    if lam and ownr:
        attended, selection = attn.run(st.tgt, 0, st.pre[:M], positions, out_cache_loc, seq_lens, block_table)
        comm.seam_gather_own(attended, st.residual[:M], st.norm_post, M)
        # this rank's own rows routed while the peers' rows land: logits [M, E], top-8 + the records exchange
        _router_gemm(st, M)(st.w_router.view(-1), comm.own_rows(M).view(-1), st.logits, M)
        from cutlass import Int64
        xr_mc, _ = comm.xr_args()
        st.f_rt8x(st.logits, st.bias, st.ecnt, st.rarr, Int64(xr_mc), comm.rank, M)
        comm.gather_poll(M)
        X = comm.gathered_l(M)
        _rtab4(st)(comm.xr, comm.ctr, dp4l_comm.OWN_T, st.meta, st.units, st.slot_tok, st.slot_w, st.done1, M)
    elif lam:
        attended, selection = attn.run(st.tgt, 0, st.pre[:M], positions, out_cache_loc, seq_lens, block_table)
        comm.seam_gather_l(attended, st.residual[:M], st.norm_post, M)
        X = comm.gathered_l(M)
    else:
        # small batches: o_in and the residual rows multicast, this rank's 1536 o_proj columns of all 4 M rows
        # multicast to every rank, the seam of all 4 M rows on every rank (its MoE input, no gather round)
        o_in, selection = attn.run(st.tgt, 0, st.pre[:M], positions, out_cache_loc, seq_lens, block_table,
                                   skip_o=True)
        comm.oin_bcast(o_in, st.residual[:M], M, res=not tp_eh)
        ctr_addr, f_rel, f_wait, y_mc = comm.tp_args(M)
        attn.o_tp(st.tgt, 0, comm.rank, M, comm.gathered_oin(M), ctr_addr, f_rel, f_wait, y_mc, lam=True,
                  cum=comm.oin_rel(M))
        comm.seam_all(st.norm_post, M, lam_res=tp_eh)
        X = comm.gathered(M)
    R = WORLD * M
    # ---- the MoE over the gathered rows -> st.acc (fp32 partial)
    if not ownr:                                               # (ownr: routed above, RouteTop8X / RouteTable4)
        _router_gemm(st, R)(st.w_router.view(-1), X.view(-1), st.logits, R)
    if ownr:
        pass
    elif ROUTE2 and ROUTE_FUSED and R >= ROUTE_FUSED_MINR:
        st.f_rfused(st.logits, st.bias, st.ecnt, st.rbar, st.meta, st.units, st.slot_tok, st.slot_w, st.done1, R)
    elif ROUTE2:
        st.f_rt8(st.logits, st.bias, st.ecnt, st.rec, R)
        _rtab(st)(st.ecnt, st.rec, st.meta, st.units, st.slot_tok, st.slot_w, st.done1, R)
    else:
        st.f_route(st.logits, st.bias, st.meta, st.units, st.slot_tok, st.slot_w, R)
    if MOE_FUSED and ROUTE2:
        _fused(st, R)(st.W1t.view(-1), st.W2t.view(-1), X.view(-1), st.h.view(-1), st.meta, st.units, st.slot_tok,
                      st.slot_w, st.acc.view(-1), st.done1, R)
    else:
        _grouped(st, 1, R)(st.W1t.view(-1), X.view(-1), st.meta, st.units, st.slot_tok, st.slot_w, st.h.view(-1),
                           st.done1, R)
        _grouped(st, 2, R)(st.W2t.view(-1), st.h.view(-1), st.meta, st.units, st.slot_tok, st.slot_w,
                           st.acc.view(-1), st.done1, R)
    # ---- reduce-scatter + shared_head.norm
    out = st.out[st.opar]
    st.opar ^= 1
    comm.rs_sum_f(st.head_norm, out, st.acc, M, lamport_gather=lam)
    return out[:M], selection
