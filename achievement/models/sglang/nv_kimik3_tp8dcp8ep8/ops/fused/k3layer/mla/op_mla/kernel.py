"""Kimi-K3 MLA layer, rank 0 of TP8 + DCP8 + EP8, DSPARK verify (8 rows per request): every kernel in CuTe DSL.

run_attn  hidden -> qkv_a GEMM (split-K, TMA reduce-add into a zeroed FP32 buffer) -> NormKV (BF16 latent,
          RMSNorms, FP8 K + this rank's KV write, re-zero) -> q_b GEMM -> W_UK bmm (FP8 epilogue straight into
          the attention's Q) + QuantPE (q_pe -> FP8) -> split-KV FP8 attention over this rank's KV slice
          (attn_cute: equal-work tile schedule, 2-CTA pairs, K / V multicast), its epilogue writing straight
          into the send buffer's records
run_out   g_proj GEMM (split-K into a zeroed FP32 buffer; it reads only the layer input) beside Combine (recv,
          LSE-weighted, 8 partials; forked stream) -> UvGate (the W_UV bmm with the output gate
          x = o_v * sigmoid(g) in its epilogue, re-zeroes g's buffer) -> o_proj GEMM (64 weight rows per CTA)
          -> partial   (K3_UVG=0: Combine -> split-K W_UV on the fork, then Gate)

The caller's workspace (150 MB) holds run_attn's large intermediates.  The module owns a small per-device
scratch (``_scratch``): the split-K FP32 accumulators, allocated zeroed and re-zeroed by their consumers
(NormKV, Gate) so they are zero at every call -- qkv_a's, g_proj's and W_UV's -- and run_out's
intermediates (run_out gets no workspace).  The
calls of a forward run on one stream, one after another (SGLang's decode); nothing here supports two of them
running concurrently on different streams.
"""

from __future__ import annotations

import functools
import os
import sys

import torch

_DIR = os.path.dirname(os.path.abspath(__file__))
if _DIR not in sys.path:
    sys.path.insert(0, _DIR)

HEADS, H_LOCAL, ROWS = 96, 12, 8
Q_LORA, KV_LORA, ROPE, NOPE, VDIM = 1536, 512, 64, 128, 128
QKV_A = Q_LORA + KV_LORA + ROPE            # 2112
QDIM = HEADS * (NOPE + ROPE)               # 18432
HIDDEN = 7168
EPS = 1e-5
MAX_ROWS = 384                             # bs <= 48
CP_RANK = 0                                # this process's DCP rank: set before the first compile (NormKV, QbNorm
                                           # and the attention are built for it)
SPLIT_QKV_A = 4                            # 17 pairs of 64-row CTAs x 4 = 136 CTAs
SPLIT_G = 6                                # 12 pairs of 64-row CTAs x 6 = 144 CTAs
SPLIT_UV = 4                               # 12 heads x 4 = 48 pairs of 64-row CTAs

M_TILE = 128
NUM_Q_TILES = HEADS * ROWS // M_TILE       # 6
MC_PAIRS = int(os.environ.get("K3_MC_PAIRS", "1"))   # CTA pairs per attention cluster sharing K / V (1: 72 pairs on 144 SMs beat 3: 66 pairs with K / V multicast)
CLUSTER_CTAS = 2 * MC_PAIRS
CLUSTERS_PER_GROUP = NUM_Q_TILES // MC_PAIRS


def _TS(slot: int) -> int:
    """A kernel's trace slot when tracing (it keys the compile caches), else 0 (one shared variant)."""
    from . import trace_cute
    return slot if trace_cute.enabled() else 0


def _tr(slot: int):
    """trace_cute (buffer address, slot) for a kernel when K3_TRACE=1, else (0, 0)."""
    from . import trace_cute
    return (trace_cute.addr(), slot) if trace_cute.enabled() else (0, 0)


def _carveout():
    """Shared-memory carveout preference of every kernel (K3_CARVEOUT, percent; "" = driver default)."""
    v = os.environ.get("K3_CARVEOUT", "")
    return int(v) if v else None


def _early_start() -> bool:
    """K3_EARLY_START: W_UK triggers its dependents after its PDL wait (so the attention's launch implies q_b and
    every earlier kernel completed) and the attention waits only before its Q load: the schedule tables, the
    first K / V tiles (the KV rows NormKV wrote included) go out before it."""
    return os.environ.get("K3_EARLY_START", "0") == "1"


def _wuk_new() -> bool:
    return os.environ.get("K3_WUK", "1") == "1"


def _gsmem(N: int = 1000) -> int:
    if N <= 256:
        return int(os.environ.get("K3_GSMEM_KB_S", "200"))
    return int(os.environ.get("K3_GSMEM_KB", "160"))


_SIDE = {}


def _side_stream(device):
    st = _SIDE.get(device)
    if st is None:
        st = torch.cuda.Stream(device=device)
        _SIDE[device] = st
    return st


_GSTREAM = {}
_GFORK = {}


def _gearly() -> bool:
    """g_proj forked off the caller's stream right before the attention (K3_GEARLY, default 1): it reads only the
    layer input, so it may run on the SMs the attention leaves idle and those its tail frees, beside the
    attention, its reduction and (in the engine) the all-to-all; run_out joins it before UvGate."""
    return os.environ.get("K3_GEARLY", "1") == "1"


def _gfork() -> str:
    return os.environ.get("K3_GFORK", "attn")


def _gproj_stream(device):
    st = _GSTREAM.get(device)
    if st is None:
        st = torch.cuda.Stream(device=device)
        _GSTREAM[device] = st
    return st


def _byte_span(t):
    """The bytes a (possibly strided) tensor's elements span, as a flat uint8 view of its storage (no copy)."""
    span = 1 + sum((n - 1) * st for n, st in zip(t.shape, t.stride()))
    return torch.empty(0, dtype=torch.uint8, device=t.device).set_(
        t.untyped_storage(), t.storage_offset() * t.element_size(), (span * t.element_size(),), (1,))


def _capture_id(stream):
    """(capturing, capture id) of a stream (cudaStreamGetCaptureInfo); a query error gives a value no other
    stream matches (the caller then forks locally)."""
    from cuda.bindings import runtime as cudart
    r = cudart.cudaStreamGetCaptureInfo(stream.cuda_stream)
    if r[0] != cudart.cudaError_t.cudaSuccess:
        return None, id(stream)
    active = r[1] == cudart.cudaStreamCaptureStatus.cudaStreamCaptureStatusActive
    return active, (int(r[2]) if active else 0)


def _gorder() -> str:
    """Where g_proj (late PDL wait) sits in run_out: "late" after W_UV, "mid" right after Combine, "first"."""
    return os.environ.get("K3_GORDER", "swap")


def _cuv() -> bool:
    """Combine fused into the W_UV bmm (combuv_cute; K3_CUV=1)."""
    return os.environ.get("K3_CUV", "0") == "1"


def _uvg_on() -> bool:
    """W_UV with the output gate in its epilogue (uvgate_cute; default): no split-K W_UV, no Gate kernel.
    K3_UVG=0 restores Combine -> split-K W_UV (forked) and Gate."""
    return os.environ.get("K3_UVG", "1") == "1"


def _uvg_tile(N: int) -> int:
    """UvGate's token tile: K3_UVG_TILE_S for N <= 256 rows, K3_UVG_TILE past it."""
    if N <= 256:
        return int(os.environ.get("K3_UVG_TILE_S", "64"))
    return int(os.environ.get("K3_UVG_TILE", "64"))


def _uvorder() -> str:
    """Where UvGate runs: "main" (after joining Combine's branch) or "side" (behind Combine, after g_proj)."""
    return os.environ.get("K3_UVORDER", "main")


def _pf(name: str) -> bool:
    """L2 prefetch of the next kernels' weights from a latency-bound kernel (K3_PF=nk,...; default nk)."""
    return name in os.environ.get("K3_PF", "").split(",")


def _pg(name: str) -> bool:
    """Development switch (K3_PG=qkv,uv,g,o): that projection on PGemm also for N <= 256."""
    return name in os.environ.get("K3_PG", "").split(",")


def _iket(part: str) -> bool:
    return part in os.environ.get("K3_IKET", "").split(",")


def _bucket(rows: int) -> int:
    """GEMM N extent (one compiled variant per extent): the call's rows rounded up to 32, or to 64 past 256
    (two MMA N blocks, each split over the CTA pair: their halves must be multiples of 16 rows)."""
    if rows <= 256:
        return max(32, (rows + 31) // 32 * 32)
    return (rows + 63) // 64 * 64


# ------------------------------------------------------------------ compiled kernels

def _sym():
    import cutlass.cute as cute
    return cute.sym_int()


def _ft(dtype, shape, stride, align=16):
    import cutlass.cute as cute
    return cute.runtime.make_fake_tensor(dtype, shape, stride=stride, assumed_align=align)


def _fc(dtype, shape, align=16):
    import cutlass.cute as cute
    order = tuple(range(len(shape) - 1, -1, -1))
    return cute.runtime.make_fake_compact_tensor(dtype, shape, stride_order=order, assumed_align=align)


def _stream():
    import cutlass.cute as cute
    return cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)


_OPTS = "--enable-tvm-ffi --opt-level 3"


def _prio(name: str):
    """Launch priority of a kernel family (K3_PRIO=attn,comb,uvg,o: the greatest priority), else None."""
    if name in os.environ.get("K3_PRIO", "").split(","):
        from . import dsl_attrs
        return dsl_attrs.greatest_priority()
    return None


def _compile(*args, carve=None, prio=None, **kwargs):
    """cute.compile with this solution's kernel attributes (dsl_attrs: a shared-memory carveout preference,
    so another kernel's big-smem CTAs can run on the same SMs; ``carve`` overrides the K3_CARVEOUT default;
    ``prio``: the launches' priority)."""
    import cutlass.cute as cute
    from . import dsl_attrs
    with dsl_attrs.carveout(carve if carve is not None else _carveout()), dsl_attrs.priority(prio):
        return cute.compile(*args, **kwargs)


@functools.cache
def _gemm(n_tot: int, a_mn: bool, c_dtype: str, reduce: bool, min_k_tiles: int, late_wait: bool = False,
          cta_m: int = 128, tslot: int = 0, smem_kb: int = 0, k_blk: int = 64, prio_name: str = "",
          trigger_late: bool = False):
    import cutlass
    import cutlass.cute as cute
    from . import gemm_cute
    cdt = {"bf16": cutlass.BFloat16, "f32": cutlass.Float32, "f8": cutlass.Float8E4M3FN}[c_dtype]
    g = gemm_cute.SkinnyGemm(n_tot, a_major_mn=a_mn, c_dtype=cdt, reduce=reduce, min_k_tiles=min_k_tiles,
                             late_wait=late_wait, cta_m=cta_m, iket=_iket("gemm"), k_blk=k_blk,
                             smem_limit=(smem_kb or int(os.environ.get("K3_GEMM_SMEM_KB", "227"))) * 1024,
                             prewait=int(os.environ.get("K3_PREWAIT", "99")), trace=_tr(tslot))
    g.trigger_late = trigger_late
    s = _sym
    bf = cutlass.BFloat16
    A = _ft(bf, (s(), s(), s()), (1, s(), s()) if a_mn else (s(), 1, s()))
    B = _ft(bf, (s(), s(), s()), (s(), 1, s()))
    C = _ft(cdt, (s(), s(), s()), (1, s(), s()))
    return _compile(g, A, B, C, cutlass.Int32(1), _stream(), options=_OPTS + (" iket" if g.iket else ""),
                    prio=_prio(prio_name) if prio_name else None)


@functools.cache
def _ggemm(n_tile: int, cta_m: int, a_mn: bool, c_dtype: str, reduce: bool, min_k_tiles: int,
           late_wait: bool = False, tslot: int = 0, smem_kb: int = 0, prio_name: str = "", trigger_late: bool = False):
    import cutlass
    import cutlass.cute as cute
    from . import gemm_cute
    cdt = {"bf16": cutlass.BFloat16, "f32": cutlass.Float32, "f8": cutlass.Float8E4M3FN}[c_dtype]
    g = gemm_cute.PGemm(n_tile, cta_m=cta_m, a_major_mn=a_mn, c_dtype=cdt, reduce=reduce, late_wait=late_wait,
                        min_k_tiles=min_k_tiles, iket=_iket("gemm"), trace=_tr(tslot),
                        smem_limit=(smem_kb or 227) * 1024)
    g.trigger_late = trigger_late
    s = _sym
    bf = cutlass.BFloat16
    A = _ft(bf, (s(), s(), s()), (1, s(), s()) if a_mn else (s(), 1, s()))
    B = _ft(bf, (s(), s(), s()), (s(), 1, s()))
    C = _ft(cdt, (s(), s(), s()), (1, s(), s()))
    I = cutlass.Int32(1)
    return _compile(g, A, B, C, I, I, I, I, _stream(), options=_OPTS + (" iket" if g.iket else ""),
                    prio=_prio(prio_name) if prio_name else None)


def _gemm_run(A, B, C, *, N: int, M: int, K: int, L: int = 1, cta_m: int, split: int, c_dtype: str,
              a_mn: bool = False, late_wait: bool = False, max_pairs: int = 74, tslot: int = 0, smem_kb: int = 0,
              prio_name: str = "", trigger_late: bool = False):
    """C[l][n, m] (+)= A[l][m, :] . B[l][n, :] with PGemm: n-tiles of <= 256 rows (multiples of 64 for 64-row
    CTAs), ``split`` K slices (TMA reduce-add into a zeroed FP32 C when > 1), items spread over <= max_pairs
    CTA pairs in contiguous runs (a pair's n-tiles of one weight slice back to back)."""
    from cutlass import Int32
    nt = 1 if N <= 256 else 2
    n_tile = -(-N // nt)
    n_tile = max(64, (n_tile + 63) // 64 * 64) if cta_m == 64 else max(32, (n_tile + 31) // 32 * 32)
    kt = K // 64
    fn = _ggemm(n_tile, cta_m, a_mn, c_dtype, split > 1, kt // split, late_wait, tslot, smem_kb, prio_name,
                trigger_late)
    items = -(-M // (2 * cta_m)) * nt * split * L
    pairs = min(max_pairs, items)
    per = -(-items // pairs)
    pairs = -(-items // per)
    fn(A, B, C, Int32(nt), Int32(split), Int32(pairs), Int32(per))


def _exact_kv() -> bool:
    """K3_EXACT_KV (default 1): the qkv_a GEMM's kv rows without split-K (see run_attn)."""
    return os.environ.get("K3_EXACT_KV", "1") == "1"


def _kv_par() -> bool:
    return os.environ.get("K3_KV_PAR", "1") == "1"


def _kv_gemm(w_kv, hidden, c_kv, N, late: bool = False):
    """c_kv [N, 576] (FP32, zeroed: one reduce-add, exact) = hidden @ w_kv^T with one K pass per element: 2-CTA
    PGemm items of 128 weight rows x K3_KV_NT activation rows over the whole K (5 weight pairs x ceil(N / nt)).
    ``late``: the operand loads do not wait for the previous grid (see _kv_par)."""
    from cutlass import Int32
    nt_rows = int(os.environ.get("K3_KV_NT", "64"))
    n_tiles = -(-N // nt_rows)
    fn = _ggemm(nt_rows, 64, False, "f32", True, _kt(HIDDEN), late, _TS(0))
    items = -(-w_kv.shape[0] // 128) * n_tiles
    fn(w_kv.unsqueeze(2), hidden.unsqueeze(2), c_kv.t().unsqueeze(2), Int32(n_tiles), Int32(1), Int32(items),
       Int32(1))


def _bucket64(rows: int) -> int:
    """N extent (<= 256) of a 64-weight-row-per-CTA GEMM: the atom's half per CTA must be a multiple of 32."""
    assert rows <= 256
    return max(64, (rows + 63) // 64 * 64)


@functools.cache
def _pgemm(n_tot: int, k_tiles: int, a_mn: bool, c_dtype: str, tslot: int = 0):
    import cutlass
    import cutlass.cute as cute
    from . import gemm_cute
    cdt = {"bf16": cutlass.BFloat16, "f32": cutlass.Float32, "f8": cutlass.Float8E4M3FN}[c_dtype]
    g = gemm_cute.PersistentGemm(n_tot, k_tiles, a_major_mn=a_mn, c_dtype=cdt,
                                 iket=_iket("gemm"), trace=_tr(tslot))
    s = _sym
    bf = cutlass.BFloat16
    A = _ft(bf, (s(), s(), s()), (1, s(), s()) if a_mn else (s(), 1, s()))
    B = _ft(bf, (s(), s(), s()), (s(), 1, s()))
    C = _ft(cdt, (s(), s(), s()), (1, s(), s()))
    return _compile(g, A, B, C, cutlass.Int32(1), _stream(), options=_OPTS + (" iket" if g.iket else ""))


def _nk_early(N: int) -> bool:
    """NormKV releases q_b at its start (q_b's CTAs resident and prefetching weights while the rows are normalized)
    for N <= K3_NK_EARLY rows: only while every NormKV CTA fits beside qkv_a's (else q_b launches late anyway and
    its CTAs slow NormKV's tail)."""
    return N <= int(os.environ.get("K3_NK_EARLY", "192"))


def _nk_name(N: int) -> str:
    """NormKV's variant for N rows: past K3_NK_RPC_N rows, K3_NK_RPC rows per CTA (with the early trigger: the
    fewer CTAs all fit beside qkv_a's)."""
    if N > int(os.environ.get("K3_NK_RPC_N", "1000")):
        return f"normkv_early_r{int(os.environ.get('K3_NK_RPC', '3'))}"
    return "normkv_early" if _nk_early(N) else "normkv"


def _qbn_on(N: int) -> bool:
    """NormKV folded into q_b's prologue (qbnorm_cute; K3_QBN=1): one launch, a grid barrier before q_b's
    activation loads; for N <= K3_QBN_MAXN rows."""
    return os.environ.get("K3_QBN", "0") == "1" and N <= int(os.environ.get("K3_QBN_MAXN", "256"))


@functools.cache
def _qbn(n_tot: int, tslot: int = 0):
    import cutlass
    from . import qbnorm_cute
    from cutlass import Float32
    g = qbnorm_cute.QbNormGemm(n_tot, _attn_obj(), max_rows=MAX_ROWS, min_k_tiles=_kt(Q_LORA),
                               prewait=int(os.environ.get("K3_QBN_PREWAIT", "99")), trace=_tr(tslot),
                               poll_lane0=os.environ.get("K3_QBN_POLL", "1") == "1",
                               zero_lat=os.environ.get("K3_QBN_ZERO", "1") == "1",
                               sleep_ns=int(os.environ.get("K3_QBN_SLEEP", "0")),
                               arrive=os.environ.get("K3_QBN_ARR", "rel"),
                               bar_kind=os.environ.get("K3_QBN_BAR", "atomic"), cp_rank=CP_RANK)
    s = _sym
    bf, f8 = cutlass.BFloat16, cutlass.Float8E4M3FN
    sb = s()
    seq = lambda: _fc(cutlass.Int32, (sb,), align=4)
    vec = lambda: _fc(cutlass.Int32, (s(),), align=4)
    A = _ft(bf, (s(), s(), s()), (s(), 1, s()))
    B = _ft(bf, (s(), s(), s()), (s(), 1, s()))
    C = _ft(bf, (s(), s(), s()), (1, s(), s()))
    return _compile(g, A, B, C, _fc(Float32, (s(),)), _fc(bf, (s(),)), _fc(bf, (Q_LORA,)), _fc(bf, (KV_LORA,)),
                    _fc(cutlass.Int64, (s(),), align=8), _fc(f8, (s(),)), Float32(EPS), seq(), seq(), seq(),
                    seq(), vec(), vec(), vec(), vec(), vec(), vec(), vec(), vec(), _fc(cutlass.Int64, (s(),), align=8),
                    _fc(cutlass.Int32, (sb, s())), _stream(), options=_OPTS)


@functools.cache
def _wuk(tslot: int = 0, reset_bar: bool = False):
    import cutlass
    from . import wuk_cute
    from cutlass import Int32
    s = _sym
    bf = cutlass.BFloat16
    t = s()
    k = wuk_cute.WukGemm(trace=_tr(tslot), iket=_iket("wuk"), reset_bar=reset_bar,
                         sched=os.environ.get("K3_WUK_SCHED", "snake"), late_trigger=_early_start())
    return _compile(k, _ft(bf, (t, NOPE, HEADS), (QDIM, 1, NOPE + ROPE)), _ft(bf, (KV_LORA, NOPE, HEADS), (1, KV_LORA, NOPE * KV_LORA)),
                    _fc(bf, (s(),)), _fc(cutlass.Float8E4M3FN, (s(),)), Int32(1), _fc(cutlass.Int64, (s(),), align=8),
                    _stream(), options=_OPTS + (" iket" if k.iket else ""))


@functools.cache
def _uvg(n_tile: int, tslot: int = 0):
    import cutlass
    from . import uvgate_cute
    from cutlass import Int32
    s = _sym
    bf = cutlass.BFloat16
    k = uvgate_cute.UvGate(n_tile=n_tile, trace=_tr(tslot))
    return _compile(k, _ft(bf, (VDIM, KV_LORA, H_LOCAL), (KV_LORA, 1, VDIM * KV_LORA)),
                    _ft(bf, (s(), KV_LORA, H_LOCAL), (H_LOCAL * KV_LORA, 1, KV_LORA)),
                    _fc(cutlass.Float32, (s(),)), _fc(bf, (s(),)), Int32(1), _stream(), options=_OPTS,
                    prio=_prio("uvg"))


def _combt_cfg(N: int = 0):
    """CombineT (bulk-copy combine, combt_cute) instead of elem_cute.Combine for N >= K3_COMBT_MIN rows (default
    257: past 256 rows, when g_proj no longer co-runs, it streams recv at DRAM speed; at <= 256 rows the
    per-thread-load Combine is as fast): K3_COMBT="stages,ctas" ("" = off)."""
    v = os.environ.get("K3_COMBT", "4,148")
    if not v or N < int(os.environ.get("K3_COMBT_MIN", "257")):
        return None
    return tuple(int(x) for x in v.split(","))


@functools.cache
def _combt(stages: int, ctas: int, tslot: int = 0, pull: bool = False):
    import cutlass
    from . import combt_cute
    from cutlass import Int32
    k = combt_cute.CombineT(stages=stages, ctas=ctas, trace=_tr(tslot), pull=pull)
    return _compile(k, _fc(cutlass.Int32, (_sym(),)), _fc(cutlass.Int32, (_sym(),)), Int32(1), Int32(1),
                    _fc(cutlass.Int64, (8,), align=8), Int32(1), _stream(), carve=100, options=_OPTS,
                    prio=_prio("comb"))


_NO_PEERS = {}


def _no_peers(device):
    t = _NO_PEERS.get(device)
    if t is None:
        t = torch.zeros(8, dtype=torch.int64, device=device)
        _NO_PEERS[device] = t
    return t


def _combine(recv, comb, N, w_o, pstride, peers=None):
    """recv: flat BF16, record (p, t, h) at p * pstride + 12 t + h (pstride = 12 N: the packed buffer); or
    ``peers`` (int64 [8]: every rank's packed send buffer, addresses in this process): this rank's records are
    pulled from them (chunk CP_RANK) by CombineT in pull mode, whatever N."""
    from cutlass import Int32
    if peers is not None:
        st, ctas = (int(x) for x in os.environ.get("K3_PULL_CFG", "4,148").split(","))
        _combt(st, ctas, _TS(7), True)(comb.view(torch.int32).view(-1), comb.view(torch.int32).view(-1), Int32(N),
                                       Int32(12 * N), peers, Int32(CP_RANK))
        return
    cfg = _combt_cfg(N)
    cv = os.environ.get("K3_COMB2", "0")
    if cv in ("1", "3"):
        assert pstride == 12 * N, "Combine2 / Combine3 read the packed receive buffer only"
        _elem("combine2" if cv == "1" else "combine3")(recv.view(torch.float32).view(-1), recv.view(torch.int32).view(-1),
                          comb.view(torch.int32).view(-1), Int32(N))
    elif cfg:
        _combt(cfg[0], cfg[1], _TS(7))(recv.view(torch.int32).view(-1), comb.view(torch.int32).view(-1), Int32(N),
                                       Int32(pstride), _no_peers(comb.device), Int32(0))
    else:
        _elem("combine")(recv.view(torch.float32).view(-1), recv.view(-1), comb.view(-1), Int32(N), Int32(pstride),
                         w_o.view(torch.uint8).view(-1))


@functools.cache
def _combuv(n_tot: int, tslot: int = 0):
    import cutlass
    from . import combuv_cute
    from cutlass import Int32
    s = _sym
    k = combuv_cute.CombUV(n_tot, trace=_tr(tslot))
    return _compile(k, _ft(cutlass.BFloat16, (VDIM, KV_LORA, H_LOCAL), (KV_LORA, 1, VDIM * KV_LORA)),
                    _fc(cutlass.Int32, (s(),), align=4),
                    _ft(cutlass.Float32, (VDIM, s(), H_LOCAL), (1, H_LOCAL * VDIM, VDIM)), Int32(1), _stream(),
                    options=_OPTS)


def _kt(k: int, split: int = 1) -> int:
    """The fewest 64-wide k-tiles any CTA of a ``split``-way split-K over ``k`` owns."""
    return (k // 64) // split


@functools.cache
def _elem(name: str):
    import cutlass
    import cutlass.cute as cute
    from cutlass import Float32, Int32
    from . import elem_cute as E
    from . import trace_cute as T
    s = _sym
    bf, f8 = cutlass.BFloat16, cutlass.Float8E4M3FN
    rows = s()
    st = _stream()

    def tr(obj, slot):
        obj.trace = _tr(slot)
        return obj

    if name.startswith("normkv"):
        # "normkv", "normkv_early", "normkv_early_r<R>" (R rows per CTA)
        rpc = int(name.split("_r")[1]) if "_r" in name else 1
        sb = s()
        seq = lambda: _fc(cutlass.Int32, (sb,), align=4)
        vec = lambda: _fc(cutlass.Int32, (s(),), align=4)
        ik = _iket("elem")
        return _compile(tr(E.NormKV(_attn_obj(), iket=ik, smem_kb=int(os.environ.get("K3_NK_SMEM", "8")),
                                    prefetch=_pf("nk"), sched_first=os.environ.get("K3_SCHED_FIRST", "1") == "1",
                                    early_trigger=name.startswith("normkv_early"), rows_per_cta=rpc,
                                    threads=int(os.environ.get("K3_NK_THREADS", "128")), cp_rank=CP_RANK),
                           T.NORMKV), _fc(Float32, (rows, QKV_A)),
                            _fc(bf, (rows, Q_LORA)),
                            _fc(bf, (Q_LORA,)), _fc(bf, (KV_LORA,)), _fc(cutlass.Int64, (rows,), align=8),
                            _fc(f8, (s(),)), Float32(EPS), seq(), seq(), seq(), seq(), vec(), vec(), vec(), vec(),
                            vec(), vec(), vec(), vec(), _fc(cutlass.Uint8, (s(),)), _fc(cutlass.Uint8, (s(),)),
                            _fc(cutlass.Int32, (sb, s())), st,
                            options=_OPTS + (" iket" if ik else ""))
    if name == "quantpe":
        return _compile(tr(E.QuantPE(), T.QUANTPE), _fc(bf, (rows, QDIM)), _fc(f8, (rows, HEADS, KV_LORA + ROPE)), st,
                            options=_OPTS)
    if name == "combine":
        # full carveout: Combine co-runs with g_proj (forked stream) on the same SMs
        cmb = E.Combine()
        cmb.prefetch = _pf("comb")
        cmb.passes = int(os.environ.get("K3_COMB_PASSES", "1"))
        return _compile(tr(cmb, T.COMBINE), _fc(Float32, (s(),)), _fc(bf, (s(),)), _fc(bf, (s(),)), Int32(1),
                        Int32(1), _fc(cutlass.Uint8, (s(),)), st,
                        carve=100 if _gorder() in ("stream", "swap") and _gsmem() else None,
                            options=_OPTS, prio=_prio("comb"))
    if name == "combine3":
        return _compile(tr(E.Combine3(), T.COMBINE), _fc(Float32, (s(),), align=4), _fc(cutlass.Int32, (s(),), align=4),
                        _fc(cutlass.Int32, (s(),), align=4), Int32(1), st,
                        carve=100 if _gorder() in ("stream", "swap") and _gsmem() else None, options=_OPTS)
    if name == "combine2":
        # full carveout: Combine co-runs with g_proj (forked stream) on the same SMs
        return _compile(tr(E.Combine2(), T.COMBINE), _fc(Float32, (s(),), align=4), _fc(cutlass.Int32, (s(),), align=4),
                        _fc(cutlass.Int32, (s(),)), Int32(1), st,
                        carve=100 if _gorder() in ("stream", "swap") and _gsmem() else None, options=_OPTS)
    if name == "l2pf":
        k = E.L2Prefetch(ctas=int(os.environ.get("K3_L2PF_CTAS", "4")))
        return _compile(k, _fc(cutlass.Uint8, (s(),)), _fc(cutlass.Uint8, (s(),)), st, options=_OPTS)
    if name == "gate":
        return _compile(tr(E.Gate(), T.GATE), _fc(Float32, (rows, Q_LORA)), _fc(Float32, (rows, Q_LORA)),
                            _fc(bf, (rows, Q_LORA)), st, options=_OPTS)
    raise KeyError(name)


@functools.cache
def _num_clusters() -> int:
    import cutlass.utils as cutlass_utils
    try:
        n = int(cutlass_utils.HardwareInfo().get_max_active_clusters(CLUSTER_CTAS))
    except Exception:
        n = 0
    if n <= 0:
        n = torch.cuda.get_device_properties(0).multi_processor_count // CLUSTER_CTAS
    g = int(os.environ.get("K3_GROUPS", "0"))      # experiment: cap the attention at g groups of 6 pairs
    if g > 0:
        n = min(n, g * CLUSTERS_PER_GROUP)
    return max(1, n)


@functools.cache
def _attn_obj():
    from . import attn_cute
    obj = attn_cute.K3MLADecode(num_clusters=_num_clusters(), cp_world=8, mc_pairs=MC_PAIRS,
                                external_schedule=True, iket=1 if _iket("attn") else 0,
                                trace=(_tr(0)[0], 5, 6, int(os.environ.get("K3_TRACE_SEG", "0"))), snap=int(os.environ.get("K3_SNAP", "0")),
                                k_stage=int(os.environ.get("K3_KSTAGE", "3")),
                                item_cost=int(os.environ.get("K3_ITEMCOST", "8")),
                                red_ctas=int(os.environ.get("K3_RED_CTAS", "1000000")),
                                red_rows=int(os.environ.get("K3_RED_ROWS", "32")),
                                compact_reduce=os.environ.get("K3_CRED", "1") == "1",
                                epi_v8=int(os.environ.get("K3_EPI8", "1")),
                                red_async=int(os.environ.get("K3_RED_ASYNC", "-2")),
                                red_prefetch=int(os.environ.get("K3_RED_PF", "0")),
                                shared_softmax=int(os.environ.get("K3_SHSM", "1")),
                                red_meta_early=int(os.environ.get("K3_RED_EARLY", "1")),
                                sched_v2=int(os.environ.get("K3_SCHED2", "1")),
                                seg_cost16=int(os.environ.get("K3_SEGCOST16", "80")),
                                red_pen16=int(os.environ.get("K3_REDPEN16", "48")),
                                red_ring=int(os.environ.get("K3_RED_RING", "3")),
                                red_minctas=int(os.environ.get("K3_RED_MINCTAS", "0")),
                                early_pages=int(os.environ.get("K3_EARLY_PAGES", "1")),
                                edge_pieces=int(os.environ.get("K3_EDGE_PIECES", "0")),
                                s_stage=int(os.environ.get("K3_SSTAGE", "3")),
                                epi_defer=int(os.environ.get("K3_EPI_DEFER", "0")),
                                epi_nat=int(os.environ.get("K3_EPI_NAT", "1")),
                                red_exit_early=int(os.environ.get("K3_RED_EXIT", "0")),
                                pair_merge=int(os.environ.get("K3_PAIR_MERGE", "1")),
                                pm_pf=os.environ.get("K3_PM_PF", "none"),
                                early_start=int(os.environ.get("K3_EARLY_KPRE", "1")) if _early_start() else 0,
                                rec_hm=int(os.environ.get("K3_A2A", "uv") == "uv"))
    return obj


@functools.cache
def _attn():
    import cutlass
    import cutlass.cute as cute
    from cutlass import Float32, Int32
    obj = _attn_obj()
    fp8 = cutlass.Float8E4M3FN
    s = _sym
    sb = s()
    sp = s()
    ql = _ft(fp8, (sb, ROWS, HEADS, KV_LORA), (s(), s(), s(), 1))
    qr = _ft(fp8, (sb, ROWS, HEADS, ROPE), (s(), s(), s(), 1))
    cl = _ft(fp8, (sp, 64, KV_LORA), (s(), s(), 1))
    kr = _ft(fp8, (sp, 64, ROPE), (s(), s(), 1))
    pt = _fc(cutlass.Int32, (sb, s()))
    send_b = _fc(cutlass.BFloat16, (s(),), align=4)
    send_f = _fc(Float32, (s(),), align=4)
    ss = s()
    acc_o = _fc(cutlass.BFloat16, (ss, M_TILE, KV_LORA), align=32)
    acc_m = _fc(Float32, (ss, M_TILE), align=32)
    acc_l = _fc(Float32, (ss, M_TILE), align=32)
    vec = lambda: _fc(cutlass.Int32, (s(),), align=4)
    seq = lambda: _fc(cutlass.Int32, (sb,), align=4)
    return _compile(obj, ql, qr, cl, kr, pt, send_b, send_f, acc_o, acc_m, acc_l, seq(), seq(), seq(), seq(),
                        vec(), vec(), vec(), vec(), vec(), vec(), vec(), vec(), vec(), Int32(0), Float32(1.0), Int32(1),
                        _stream(), prio=_prio("attn"),
                        options=_OPTS + (" iket" if obj.iket else ""))


# ------------------------------------------------------------------ workspace map

def _align(n, a=1024):
    return (n + a - 1) // a * a


def _layout():
    groups = _attn_obj().num_groups
    n_slots = NUM_Q_TILES * (48 + groups)
    regions = [
        ("qa", MAX_ROWS * Q_LORA * 2),
        ("q", MAX_ROWS * QDIM * 2),
        ("qf8", MAX_ROWS * HEADS * (KV_LORA + ROPE)),
        ("acc_o", n_slots * M_TILE * KV_LORA * 2),
        ("acc_m", n_slots * M_TILE * 4),
        ("acc_l", n_slots * M_TILE * 4),
        ("sched", (8 * 48 + 2 + 2 * (groups + 1) + 64 + 49 + 4 * (groups + 1)) * 4),
    ]
    off, out = 0, {}
    for name, size in regions:
        out[name] = (off, size)
        off = _align(off + size)
    return out, off, groups, n_slots


@functools.cache
def _layout_cached():
    return _layout()


def _region(ws, name, dtype, shape):
    layout, _, _, _ = _layout_cached()
    off, size = layout[name]
    n = 1
    for d in shape:
        n *= d
    nbytes = n * torch.empty((), dtype=dtype).element_size()
    assert nbytes <= size, (name, shape)
    return ws[off:off + nbytes].view(dtype).view(shape)


_SCRATCH: dict = {}


def _scratch(device):
    """Per-device scratch owned by this module (see the module docstring)."""
    sc = _SCRATCH.get(device)
    if sc is None:
        sc = {
            "lat32": torch.zeros((MAX_ROWS, QKV_A), dtype=torch.float32, device=device),
            "g32": torch.zeros((MAX_ROWS, Q_LORA), dtype=torch.float32, device=device),
            "ov32": torch.zeros((MAX_ROWS, Q_LORA), dtype=torch.float32, device=device),
            "comb": torch.empty((MAX_ROWS, H_LOCAL, KV_LORA), dtype=torch.bfloat16, device=device),
            "x": torch.empty((MAX_ROWS, Q_LORA), dtype=torch.bfloat16, device=device),
            # qbnorm_cute's grid barrier: [0] a counter growing by the grid's CTA count per call, or per-CTA
            # epoch words at [16 (c + 1)] (one 128-byte line each); zeroed once, never reset
            "gbar": torch.zeros((16 * 160,), dtype=torch.int64, device=device),
            # the attention's pair-merge flags (2 per partial slot: one per CTA of the pair): set by the group
            # publishing a partial, reset by the group merging it -- zero between calls
            "pflags": torch.zeros((2 * _layout_cached()[3],), dtype=torch.int32, device=device),
        }
        _SCRATCH[device] = sc
    return sc


# ------------------------------------------------------------------ the two calls

@torch.no_grad()
def run_attn(hidden, w_qkv_a, q_a_norm, kv_a_norm, w_q_b, w_kc, kv_cache, out_cache_loc, block_tables, seq_lens,
             causal_seqs, max_seq_len, bmm1_scale, workspace, send, pstride=None):
    """DCP rank CP_RANK's attention: ``out_cache_loc`` / ``causal_seqs`` as the engine hands them (global), ``send``
    flat BF16 with record (p, t, h) at p * pstride + 12 t + h (default: the packed [8, N, 12, 514] buffer)."""
    from cutlass import Float32, Int32
    N = hidden.shape[0]
    if pstride is None:
        pstride = 12 * N
    bs = N // ROWS
    nb = _bucket(N)
    ws = workspace.view(torch.int8).view(-1)
    lat32 = _scratch(hidden.device)["lat32"][:N]
    if _gearly() and _gfork() == "start":
        # g_proj's stream forked before qkv_a (see _gfork); run_out launches g_proj on it
        main = torch.cuda.current_stream()
        gs = _gproj_stream(hidden.device)
        gs.wait_stream(main)
        _GFORK[hidden.device] = (True,) + _capture_id(main)
    qa = _region(ws, "qa", torch.bfloat16, (N, Q_LORA))
    q = _region(ws, "q", torch.bfloat16, (N, QDIM))
    qf8 = _region(ws, "qf8", torch.float8_e4m3fn, (N, HEADS, KV_LORA + ROPE))

    # q_a | kv_a | k_rope, split-K partial sums reduced in L2
    # K3_DET_QKV=1 (testing only): no split-K, so the attention's inputs are bitwise reproducible
    det = os.environ.get("K3_DET_QKV", "0") == "1"
    par = _exact_kv() and not det and _kv_par()
    if _exact_kv() and not det:
        # the kv_a | k_rope rows (the KV cache's source) without split-K: one sequential K accumulation per
        # element, as cuBLAS's (the baseline's F.linear) -- the latent and so the FP8 KV rows come out bit for bit
        # (a split-K order flips BF16 roundings of ~0.4 % of the latent and, through one flipped E4M3 rounding of
        # an outlier, can cost a KV row 0.02 rel L2, the check's bound); the q_a rows split-K, before (K3_KV_PAR)
        # or after them
        if not par:
            _kv_gemm(w_qkv_a[Q_LORA:], hidden, lat32[:, Q_LORA:], N)
        w_q, c_q, m_q = w_qkv_a[:Q_LORA], lat32[:, :Q_LORA], Q_LORA
    else:
        w_q, c_q, m_q = w_qkv_a, lat32, QKV_A
    if N > 256 or _pg("qkv"):
        _gemm_run(w_q.unsqueeze(2), hidden.unsqueeze(2), c_q.t().unsqueeze(2), N=N, M=m_q, K=HIDDEN,
                  cta_m=int(os.environ.get("K3_QKV_CM", "64")),
                  split=1 if det else int(os.environ.get("K3_QKV_SPLIT", str(SPLIT_QKV_A))), c_dtype="f32",
                  tslot=_TS(0), trigger_late=par,
                  max_pairs=int(os.environ.get("K3_QKV_PAIRS", "74")) if par else 74)
    else:
        sk = 1 if det else int(os.environ.get("K3_QKV_SPLIT_S", "8"))
        _gemm(nb, False, "f32", True, _kt(HIDDEN, sk), tslot=_TS(0), trigger_late=par)(
            w_q.unsqueeze(2), hidden.unsqueeze(2), c_q.t().unsqueeze(2), sk)
    if par:
        _kv_gemm(w_qkv_a[Q_LORA:], hidden, lat32[:, Q_LORA:], N, late=True)
    pool = kv_cache.view(torch.float8_e4m3fn).view(-1)
    if _qbn_on(N):
        # NormKV's rows in q_b's prologue, then q_b (one launch)
        _qbn(nb, _TS(2))(w_q_b.unsqueeze(2), qa.unsqueeze(2), q.t().unsqueeze(2), lat32.view(-1), qa.view(-1),
                         q_a_norm, kv_a_norm, out_cache_loc, pool, Float32(EPS), seq_lens, causal_seqs,
                         *_sched_tables(ws, bs), _scratch(hidden.device)["gbar"], block_tables)
    else:
        _elem(_nk_name(N))(
            lat32, qa, q_a_norm, kv_a_norm, out_cache_loc, pool, Float32(EPS), seq_lens, causal_seqs,
            *_sched_tables(ws, bs), w_q_b.view(torch.uint8).view(-1), w_kc.view(torch.uint8).view(-1),
            block_tables)
        kbq = int(os.environ.get("K3_QB_KBLK", "64"))
        _gemm(nb, False, "bf16", False, _kt(Q_LORA) * 64 // kbq, tslot=_TS(2), k_blk=kbq)(
            w_q_b.unsqueeze(2), qa.unsqueeze(2), q.t().unsqueeze(2), 1)
    # absorbed W_UK: Q[t, h, :512] = fp8(bf16(q_nope[t, h] @ w_kc[h])), and Q[t, h, 512:] = fp8(q_pe[t, h])
    if _wuk_new():
        reset = _qbn_on(N) and os.environ.get("K3_QBN_BAR", "atomic") == "red"
        _wuk(_TS(3), reset)(q.as_strided((N, NOPE, HEADS), (QDIM, 1, NOPE + ROPE)), w_kc.permute(2, 1, 0),
                            q.view(-1), qf8.view(-1), Int32(N), _scratch(hidden.device)["gbar"])
    else:
        n_t = 1 if N <= 256 else 2
        _pgemm(_bucket((N + n_t - 1) // n_t), _kt(NOPE), True, "f8", tslot=_TS(3))(
            w_kc.permute(2, 1, 0), q.as_strided((N, NOPE, HEADS), (QDIM, 1, NOPE + ROPE)),
            qf8[..., :KV_LORA].permute(2, 0, 1), n_t)
        _elem("quantpe")(q, qf8)

    if _gearly() and _gfork() == "attn":
        # run_out's g_proj goes on this stream: ordered after everything so far (the layer input is complete,
        # the previous UvGate re-zeroed g32), not after the attention.  No join here: a fork that launches
        # nothing needs none at the end of a capture, and a join would turn W_UK -> attention into a full
        # dependency (no PDL overlap)
        main = torch.cuda.current_stream()
        gs = _gproj_stream(hidden.device)
        gs.wait_stream(main)
        _GFORK[hidden.device] = (True,) + _capture_id(main)
    # the attention writes its outputs straight into the send records
    _attention(qf8.view(bs, ROWS, HEADS, KV_LORA + ROPE), kv_cache, ws, block_tables, seq_lens, causal_seqs,
               float(bmm1_scale), send, pstride)
    return send


def _sched_tables(ws, b):
    """The attention's schedule tables (built by NormKV's extra CTA, read by the attention): kb, npg, req_cum,
    req_i0, req_nsp, req_slot, bounds, first_req, red_list (count + split requests), first_page (4 per group)."""
    layout, _, groups, _ = _layout_cached()
    sched = _region(ws, "sched", torch.int32, ((layout["sched"][1]) // 4,))
    out, p = [], 0
    for n in (b, b, b + 2, b, b, b, groups + 1, groups, b + 1, 4 * (groups + 1)):
        out.append(sched[p:p + n])
        p += n
    return out


def _attention(query, kv_cache, ws, block_tables, seq_lens, causal_seqs, bmm1_scale, send, pstride):
    from cutlass import Float32, Int32
    b = query.shape[0]
    _, _, _, n_slots = _layout_cached()
    acc_o = _region(ws, "acc_o", torch.bfloat16, (n_slots, M_TILE, KV_LORA))
    acc_m = _region(ws, "acc_m", torch.float32, (n_slots, M_TILE))
    acc_l = _region(ws, "acc_l", torch.float32, (n_slots, M_TILE))
    kvc = kv_cache.view(kv_cache.shape[0], 64, KV_LORA + ROPE)
    _attn()(query[..., :KV_LORA], query[..., KV_LORA:], kvc[..., :KV_LORA], kvc[..., KV_LORA:], block_tables,
            send.view(-1), send.view(torch.float32).view(-1), acc_o, acc_m, acc_l, seq_lens, causal_seqs,
            *_sched_tables(ws, b), _scratch(query.device)["pflags"], Int32(CP_RANK), Float32(bmm1_scale),
            Int32(pstride))


@torch.no_grad()
def run_uvsend(send, w_vc_all, uv, N):
    """K3_A2A=uv: W_UV of every head-major record this rank's attention wrote, before the exchange:
    uv[h][t][:128] = bf16(send record (h, t)[:512] @ w_vc_all[h]^T) for all 96 heads (one PGemm, L = 96; w_vc_all
    [96, 128, 512] the V rows of kv_b_proj, every head).  ``send`` / ``uv``: flat BF16."""
    from . import attn_cute
    rec = attn_cute.SEND_REC
    B = send.as_strided((N, KV_LORA, HEADS), (rec, 1, N * rec))
    A = w_vc_all.permute(1, 2, 0)
    C = uv[:HEADS * N * VDIM].view(HEADS, N, VDIM).permute(2, 1, 0)
    _gemm_run(A, B, C, N=N, M=VDIM, K=KV_LORA, L=HEADS, cta_m=64, split=1, c_dtype="bf16", tslot=_TS(8))


@torch.no_grad()
def run_out(recv, hidden, w_vc, w_g, w_o, pstride=None, out=None, peers=None, uv_cb=None):
    """``recv``: [8, N, 12, 514] (packed), or flat BF16 with record (p, t, h) at p * pstride + 12 t + h; ``out``:
    where o_proj writes the partial [N, 7168] (default: a fresh tensor)."""
    from cutlass import Int32
    N = hidden.shape[0]
    if pstride is None:
        pstride = 12 * N
    nb = _bucket(N)
    sc = _scratch(recv.device)
    g32, ov32, comb, x = sc["g32"][:N], sc["ov32"][:N], sc["comb"][:N], sc["x"][:N]
    def g_proj():
        # g_proj reads only the layer input: with its PDL wait at the end it overlaps whatever precedes run_out
        # (the engine's all-to-all; here the attention's reduction)
        cap = _gsmem(N) if _gorder() in ("stream", "swap") else 0
        # forked before qkv_a, g_proj's predecessor is the kernel before run_attn: its loads wait for it
        late = not (_gearly() and _gfork() == "start")
        if N > 256 or _pg("g"):
            _gemm_run(w_g.unsqueeze(2), hidden.unsqueeze(2), g32.t().unsqueeze(2), N=N, M=Q_LORA, K=HIDDEN,
                      cta_m=int(os.environ.get("K3_G_CM", "64")), split=int(os.environ.get("K3_G_SPLIT", str(SPLIT_G))),
                      c_dtype="f32", late_wait=late, tslot=_TS(9), smem_kb=cap,
                      max_pairs=int(os.environ.get("K3_G_PAIRS", "74")))
        else:
            # K3_XP=gstore (timing experiment, wrong results): split-K partials stored, not reduce-added
            red = os.environ.get("K3_XP", "") != "gstore"
            gsplit = int(os.environ.get("K3_G_SPLIT_S", "12"))
            _gemm(nb, False, "f32", red, _kt(HIDDEN, gsplit), late, tslot=_TS(9), smem_kb=cap)(
                w_g.unsqueeze(2), hidden.unsqueeze(2), g32.t().unsqueeze(2), gsplit)
    def _comb_uv():
        if _cuv():
            assert pstride == 12 * N, "CombUV reads the packed receive buffer only"
            # Combine fused into W_UV: o_v[t, h, v] = sum_c bf16(combine(recv))[t, h, c] w_vc[h, c, v]
            _combuv(nb, _TS(8))(w_vc.permute(2, 1, 0), recv.view(torch.int32).view(-1),
                                ov32.view(N, H_LOCAL, VDIM).permute(2, 0, 1), Int32(N))
        else:
            _elem("combine")(recv.view(torch.float32).view(-1), recv.view(-1), comb.view(-1), Int32(N),
                             Int32(pstride), w_o.view(torch.uint8).view(-1))
            if _gorder() == "mid":
                g_proj()
            # W_UV: o_v[t, h, v] = sum_c comb[t, h, c] w_vc[h, c, v]
            if N > 256 or _pg("uv"):
                _gemm_run(w_vc.permute(2, 1, 0), comb.permute(0, 2, 1), ov32.view(N, H_LOCAL, VDIM).permute(2, 0, 1),
                          N=N, M=VDIM, K=KV_LORA, L=H_LOCAL, cta_m=64, split=SPLIT_UV, c_dtype="f32", tslot=_TS(8))
            else:
                _gemm(nb, False, "f32", True, _kt(KV_LORA, SPLIT_UV), tslot=_TS(8))(
                    w_vc.permute(2, 1, 0), comb.permute(0, 2, 1), ov32.view(N, H_LOCAL, VDIM).permute(2, 0, 1),
                    SPLIT_UV)

    xp = os.environ.get("K3_XP", "")
    if _uvg_on() and _gearly():
        # g_proj on the stream run_attn forked before the attention (it has been running beside the attention's
        # tail), Combine on the caller's stream; UvGate once both are done, then o_proj.  Without that fork in
        # the same capture (run_out called alone / a separate capture) the stream is forked here.
        main = torch.cuda.current_stream()
        gs = _gproj_stream(recv.device)
        fork = _GFORK.pop(recv.device, None)
        if fork is None or (fork[1], fork[2]) != _capture_id(main) or _capture_id(gs) != _capture_id(main):
            gs.wait_stream(main)
        with torch.cuda.stream(gs):
            if N <= int(os.environ.get("K3_L2PF_MAXN", "0")):
                _elem("l2pf")(_byte_span(w_o), _byte_span(w_vc))
            if xp != "nogproj":
                g_proj()
        if uv_cb is not None:
            # K3_A2A=uv: the exchanged records are already W_UV-projected; the owner's combine and the gate in
            # one kernel (seams.CombGate) once g_proj is done
            main.wait_stream(gs)
            uv_cb(g32, x)
            return _o_proj(x, w_o, N, hidden.device, out)
        if xp != "nocomb":
            _combine(recv, comb, N, w_o, pstride, peers)
        uvg = _uvg(_uvg_tile(N), _TS(8))
        main.wait_stream(gs)
        uvg(w_vc.permute(2, 1, 0), comb.permute(0, 2, 1), g32.view(-1), x.view(-1), Int32(N))
        return _o_proj(x, w_o, N, recv.device, out)

    if _uvg_on():
        # g_proj on the caller's stream, Combine on the forked one; UvGate (W_UV + gate, re-zeroes g32) once both
        # are done, then o_proj
        main = torch.cuda.current_stream()
        side = _side_stream(recv.device)
        side.wait_stream(main)
        if xp != "nogproj":
            g_proj()
        with torch.cuda.stream(side):
            if xp != "nocomb":
                _combine(recv, comb, N, w_o, pstride)
        uvg = _uvg(int(os.environ.get("K3_UVG_TILE", "64")), _TS(8))
        uv_args = (w_vc.permute(2, 1, 0), comb.permute(0, 2, 1), g32.view(-1), x.view(-1), Int32(N))
        if _uvorder() == "side":
            side.wait_stream(main)
            with torch.cuda.stream(side):
                uvg(*uv_args)
            main.wait_stream(side)
        else:
            main.wait_stream(side)
            uvg(*uv_args)
        return _o_proj(x, w_o, N, recv.device, out)

    side = None
    if _gorder() == "stream":
        # g_proj needs only the layer input: it runs on a forked stream, concurrently with Combine and
        # W_UV (whose CTAs use no / little smem and co-reside on its SMs), and is joined before Gate.
        main = torch.cuda.current_stream()
        side = _side_stream(recv.device)
        side.wait_stream(main)
        with torch.cuda.stream(side):
            g_proj()
    if _gorder() == "first":
        g_proj()
    if _gorder() == "swap":
        # the reverse: g_proj on the caller's stream, Combine -> W_UV on the forked one
        main = torch.cuda.current_stream()
        side = _side_stream(recv.device)
        side.wait_stream(main)
        g_proj()
        with torch.cuda.stream(side):
            _comb_uv()
    else:
        _comb_uv()
    if _gorder() == "late":
        g_proj()
    if side is not None:
        torch.cuda.current_stream().wait_stream(side)
    _elem("gate")(g32, ov32, x)
    return _o_proj(x, w_o, N, recv.device, out)


def _o_proj(x, w_o, N, device, out=None):
    # o_proj: 64 weight rows per CTA (112 CTAs) while one n-tile covers the rows, else two n-tiles of <= 192 rows
    # on 56 pairs of 128-row CTAs (the second pass reads the weight slice from L2)
    partial = torch.empty((N, HIDDEN), dtype=torch.bfloat16, device=device) if out is None else out
    if N > 256 or _pg("o"):
        _gemm_run(w_o.unsqueeze(2), x.unsqueeze(2), partial.t().unsqueeze(2), N=N, M=HIDDEN, K=Q_LORA,
                  cta_m=64 if N <= 256 else 128, split=1, c_dtype="bf16", tslot=_TS(11), prio_name="o")
    else:
        _gemm(_bucket64(N), False, "bf16", False, _kt(Q_LORA), False, 64, tslot=_TS(11), prio_name="o")(
            w_o.unsqueeze(2), x.unsqueeze(2), partial.t().unsqueeze(2), 1)
    return partial
