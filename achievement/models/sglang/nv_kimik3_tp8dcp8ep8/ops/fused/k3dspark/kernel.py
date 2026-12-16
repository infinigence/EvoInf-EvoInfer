"""One Kimi-K3 DSPARK draft round on this rank (TP8), every kernel and collective in CuTe DSL.

    prepare(target)      once per rank, all ranks together: symmetric memory, buffers, kernel objects
    run(target, inp)     -> (draft_tokens [bs, 7] int64, corrected_logits [bs, 7, 163840] bf16)

Per call (one stream, PDL-chained kernels; see each module):

  inject   fc split over the ranks (rank r computes ctx columns [896 r, +896) with a split-K tcgen05 GEMM into an
           f32 sum) -> CastPublish (bf16, this rank's block of the symmetric gather buffer, flag) -> GatherNorm
           (hidden_norm over the row gathered from the eight ranks) -> the stacked KV GEMM (split-K f32) ->
           InjectWrite (k_norm + rope + E4M3 into the pool at the verify slots, first commit_lens rows)
  forward  EmbedNorm (the ids' rows from their owner ranks' shards + input norm -> x0, h) then per layer: qkv GEMM
           (split-K f32) -> QKPrep (q / k norm + rope, Q -> E4M3, block K / V -> pool) -> Attention (split-KV,
           mma.sync) -> Merge -> o_proj GEMM (bf16 into the site's AR buffer) -> ARNorm (NVLS two-shot all-reduce
           fused with the residual add + post norm: rank r's rows multicast into every rank's x0 / h) -> gate_up
           GEMM (polls the site's flag, split-K f32) -> SiluMul -> down GEMM (bf16) -> ARNorm (the next input norm,
           the final norm after layer 4) -> ...
  propose  lm_head GEMM (polls the last flag; this rank's 20480 vocabulary rows, bf16) -> 7 markov Step kernels
           (sharded by vocabulary, tagged (score, index) exchange, corrected logits multicast into every rank's
           output) -> Finish
"""
from __future__ import annotations

import functools
import os
import sys

import torch

_DIR = os.path.dirname(os.path.abspath(__file__))
if _DIR not in sys.path:
    sys.path.insert(0, _DIR)
os.environ.setdefault("CUTE_DSL_ARCH", "sm_103a")

from . import comm  # noqa: E402
from . import attn as attn_mod  # noqa: E402
from . import attn2  # noqa: E402
from . import attn3  # noqa: E402
from . import attn4  # noqa: E402
from . import markov  # noqa: E402
from . import rows  # noqa: E402

HIDDEN = 7168
LAYERS = 5
GAMMA = 7
VOCAB = 163840
VOCAB_LOCAL = 20480
MAX_BS = 44
MAX_ROWS = MAX_BS * GAMMA
MAX_INJ = MAX_BS * 8
FC_COLS = HIDDEN // 8           # 896 ctx columns per rank
FC_SPLIT = 16                   # fc (K = 35840)
KV_SPLIT = 8                    # w_kv (K = 7168)
QKV_SPLIT = 8                   # qkv (K = 7168, N = 768)
GU_SPLIT = 4                    # gate_up (K = 7168, N = 3584)
SUM_ORDER = "asc"               # "asc" | "desc" | "tree": the partials' summation order
KV_STACK = 1280
QKV = 768
GU = 3584
INTER = 1792
WORLD = 8
SCALE_LOG2 = (64 ** -0.5) * 1.4426950408889634
OPTS = "--enable-tvm-ffi --opt-level 3"

_STATE = {}


# ----------------------------------------------------------------------------------------------- compiles
def _sym():
    import cutlass.cute as cute
    return cute.sym_int()


def _ft(dtype, shape, stride, align=16):
    import cutlass.cute as cute
    return cute.runtime.make_fake_tensor(dtype, shape, stride=stride, assumed_align=align)


def _stream():
    import cutlass.cute as cute
    return cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)


def _fake_args(obj):
    """Placeholder arguments for a raw-pointer kernel object's __call__ from its annotations."""
    import inspect
    import cutlass.cute as cute
    from cutlass import Float32, Int32, Int64
    fn = type(obj).__call__
    fn = getattr(fn, "__wrapped__", fn)
    fake = cute.runtime.make_fake_compact_tensor(Int32, (cute.sym_int(),), stride_order=(0,), assumed_align=16)
    args = []
    for name, par in inspect.signature(fn).parameters.items():
        if name in ("self", "stream"):
            continue
        ann = str(par.annotation)
        if "Tensor" in ann:
            args.append(fake)
        elif "Int64" in ann:
            args.append(Int64(0))
        elif "Float32" in ann:
            args.append(Float32(1.0))
        else:
            args.append(Int32(1))
    return args


def _compile_obj(obj):
    import cutlass.cute as cute
    return cute.compile(obj, *_fake_args(obj), _stream(), options="--enable-tvm-ffi")


@functools.cache
def _gemm(n_tot: int, c_dtype: str, reduce: bool, min_k_tiles: int, cta_m: int, partials: bool = False):
    """SkinnyGemm: C[rows, features] (+)= act[rows, :] . W[features, :]^T for n_tot (bucketed) rows."""
    import cutlass
    import cutlass.cute as cute
    from . import gemm
    cdt = {"bf16": cutlass.BFloat16, "f32": cutlass.Float32}[c_dtype]
    g = gemm.SkinnyGemm(n_tot, a_major_mn=False, c_dtype=cdt, reduce=reduce, min_k_tiles=min_k_tiles, cta_m=cta_m,
                        partials=partials)
    s = _sym
    bf = cutlass.BFloat16
    A = _ft(bf, (s(), s(), s()), (s(), 1, s()))
    B = _ft(bf, (s(), s(), s()), (s(), 1, s()))
    C = _ft(cdt, (s(), s(), s()), (1, s(), s()))
    return cute.compile(g, A, B, C, cutlass.Int32(1), cutlass.Int64(0), cutlass.Int64(0), cutlass.Int64(0),
                        cutlass.Int64(0), _stream(), options=OPTS)


@functools.cache
def _pgemm(n_tile: int, cta_m: int, c_dtype: str, min_k_tiles: int):
    import cutlass
    import cutlass.cute as cute
    from . import gemm
    cdt = {"bf16": cutlass.BFloat16, "f32": cutlass.Float32}[c_dtype]
    g = gemm.PGemm(n_tile, cta_m=cta_m, a_major_mn=False, c_dtype=cdt, reduce=False, min_k_tiles=min_k_tiles)
    s = _sym
    bf = cutlass.BFloat16
    A = _ft(bf, (s(), s(), s()), (s(), 1, s()))
    B = _ft(bf, (s(), s(), s()), (s(), 1, s()))
    C = _ft(cdt, (s(), s(), s()), (1, s(), s()))
    I = cutlass.Int32(1)
    return cute.compile(g, A, B, C, I, I, I, I, cutlass.Int64(0), cutlass.Int64(0), cutlass.Int64(0), cutlass.Int64(0),
                        _stream(), options=OPTS)


CTA_M_SMALL = int(os.environ.get("K3D_CTAM", "64"))


def _bucket(rows: int) -> tuple[int, int]:
    """(n_tot, cta_m) of the SkinnyGemm for ``rows`` activation rows: 64-row CTAs up to 256 rows (n_tot a multiple
    of 64), 128-row CTAs past it (a multiple of 64 too: two MMA N blocks split over the pair)."""
    if rows <= 256:
        return max(64, (rows + 63) // 64 * 64), CTA_M_SMALL
    return (rows + 63) // 64 * 64, 128


def _linear(W, X, C, *, K: int, split: int, c_dtype: str, flag: int = 0, epoch: int = 0, arrive=(0, 0),
            partials: bool = False):
    """C[rows, M] (+)= X[rows, K] . W[M, K]^T with the SkinnyGemm of the rows' bucket; split-K ``split`` ways
    (TMA reduce-add into the zeroed f32 C when > 1); ``flag`` != 0: poll that flag before loading X; ``arrive`` =
    (counter, flag_mc): the last CTA bumps flag_mc when every store is done. ``partials``: C is [split, rows, M]
    and slice z receives K-slice z's partial sum (the consumer adds them in a fixed order)."""
    from cutlass import Int64
    rows_n = X.shape[0]
    n_tot, cta_m = _bucket(rows_n)
    kt = K // 64
    fn = _gemm(n_tot, c_dtype, split > 1 and not partials, kt // split, cta_m, partials)
    mC = C.permute(2, 1, 0) if (partials or C.dim() == 3) else C.t().unsqueeze(2)
    fn(W.unsqueeze(2), X.unsqueeze(2), mC, split, Int64(flag), Int64(epoch), Int64(arrive[0]), Int64(arrive[1]))


def _linear_persistent(W, X, C, *, K: int, c_dtype: str, max_pairs: int = 74, flag: int = 0, epoch: int = 0):
    """The lm_head: many weight tiles over a fixed grid of CTA pairs (PGemm), n-tiles of <= 256 rows."""
    from cutlass import Int32, Int64
    rows_n, M = X.shape[0], W.shape[0]
    nt = 1 if rows_n <= 256 else 2
    n_tile = max(32, (-(-rows_n // nt) + 31) // 32 * 32)
    kt = K // 64
    fn = _pgemm(n_tile, 128, c_dtype, kt)
    items = -(-M // 256) * nt
    pairs = min(max_pairs, items)
    per = -(-items // pairs)
    pairs = -(-items // per)
    fn(W.unsqueeze(2), X.unsqueeze(2), C.t().unsqueeze(2), Int32(nt), Int32(1), Int32(pairs), Int32(per),
       Int64(flag), Int64(epoch), Int64(0), Int64(0))


# ------------------------------------------------------------------------------------------------- state
class _State:
    pass


def _addr(t):
    return int(t.data_ptr())


def _build(target):
    dev, rank, w = target.device, target.rank, target.w
    st = _State()
    st.rank, st.device = rank, dev
    st.sms = torch.cuda.get_device_properties(dev).multi_processor_count
    st.attn_v = int(os.environ.get("K3D_ATTN", "2"))
    st.attn_pq = int(os.environ.get("K3D_PQ", "0"))
    st.fused_ar = os.environ.get("K3D_AR", "1") == "1"
    st.G = st.sms if st.attn_v >= 2 else 2 * st.sms
    assert w["cos_sin_cache"].dtype == torch.float32 and w["cos_sin_cache"].shape[1] == 64
    assert w["k_norm_stacked"].dtype == torch.float32
    st.symm = comm.Symm(target)
    f32, bf16, i32, i64 = torch.float32, torch.bfloat16, torch.int32, torch.int64
    z = lambda *s, dt=bf16: torch.zeros(*s, dtype=dt, device=dev)  # noqa: E731
    st.dummy = z(4, dt=i32)
    st.epoch = z(4, dt=i32)
    st.counters = z(64, dt=i32)                       # last-CTA counters: 0 fc, 1 .. 10 AR sites, 11 markov
    st.part = os.environ.get("K3D_PART", "1") == "1"
    st.fc_split = int(os.environ.get("K3D_FCS", str(FC_SPLIT)))
    st.kv_split = int(os.environ.get("K3D_KVS", str(KV_SPLIT)))
    st.qkv_split = int(os.environ.get("K3D_QKVS", str(QKV_SPLIT)))
    st.gu_split = int(os.environ.get("K3D_GUS", str(GU_SPLIT)))
    st.sum_order = os.environ.get("K3D_ORDER", SUM_ORDER)
    nsl = lambda split: split if (st.part and split > 2) else 1   # noqa: E731  slices the consumer sums
    st.fc_ns, st.kv_ns, st.qkv_ns, st.gu_ns = nsl(st.fc_split), nsl(st.kv_split), nsl(st.qkv_split), nsl(st.gu_split)
    st.fc32 = z(st.fc_ns, MAX_INJ, FC_COLS, dt=f32)
    st.ctx = z(MAX_INJ, HIDDEN)
    st.kv32 = z(st.kv_ns, MAX_INJ, KV_STACK, dt=f32)
    st.x0 = st.symm.tensor("x0", bf16, (MAX_ROWS, HIDDEN))
    st.h = st.symm.tensor("h", bf16, (MAX_ROWS, HIDDEN))
    st.qkv32 = z(st.qkv_ns, MAX_ROWS, QKV, dt=f32)
    st.q8 = z(MAX_ROWS * 8 * 64, dt=torch.uint8)
    nseg = 4 * (st.G + MAX_BS)
    st.part_o = z(nseg * 2 * 32 * 64, dt=f32)
    st.part_ml = z(nseg * 2 * 32 * 2, dt=f32)
    st.o = z(MAX_ROWS, 512)
    st.gu32 = z(st.gu_ns, MAX_ROWS, GU, dt=f32)
    st.act = z(MAX_ROWS, INTER)
    st.base = z(MAX_ROWS, VOCAB_LOCAL)
    st.tokens = z(MAX_BS, GAMMA, dt=i64)
    st.best = z(GAMMA * 48, dt=i64)                   # packed (score, index) maxima per step and request
    st.markov_v = int(os.environ.get("K3D_MK", "1"))  # 1: one persistent kernel for the 7 steps, 0: 7 kernels
    st.gemm_arrive = os.environ.get("K3D_GARR", "0") == "1"
    st.trace = z((comm.AR_SITES + GAMMA) * 8, dt=i64) if os.environ.get("K3D_TRACE", "0") == "1" else None
    st.fc_w = w["fc"][rank * FC_COLS:(rank + 1) * FC_COLS].contiguous()
    st.ar_in = [st.symm.tensor(f"ar_in{s}", bf16, (MAX_ROWS, HIDDEN)) for s in range(comm.AR_SITES)]
    st.ar_out = [st.symm.tensor(f"ar_out{s}", bf16, (MAX_ROWS, HIDDEN)) for s in range(comm.AR_SITES)]
    st.logits = st.symm.tensor("logits", bf16, (MAX_BS, GAMMA, VOCAB))
    st.k = {
        "embed": _compile_obj(rows.EmbedNorm()),
        "addnorm": _compile_obj(rows.AddNorm()),
        "cast": _compile_obj(rows.CastPublish(st.fc_ns, st.sum_order)),
        "gather": _compile_obj(rows.GatherNorm()),
        "inject": _compile_obj(rows.InjectWrite(st.kv_ns, st.sum_order)),
        "qk": _compile_obj(rows.QKPrep(st.qkv_ns, st.sum_order)),
        "silu": _compile_obj(rows.SiluMul(st.gu_ns, st.sum_order)),
        "attn": _compile_obj(attn2.Attention2(st.G, 0, st.attn_pq) if st.attn_v == 2 else
                             {1: attn_mod.Attention, 3: attn3.Attention3, 4: attn4.Attention4}[st.attn_v](st.G)),
        "merge": _compile_obj({1: attn_mod.Merge, 2: attn2.Merge2, 3: attn3.Merge3, 4: attn4.Merge4}[st.attn_v](st.G)),
        "ar": _compile_obj(comm.AllReduce(148)),
        "arnorm": _compile_obj(comm.ARNorm(st.trace is not None)),
        "step": _compile_obj(markov.Step()),
        "stepall": _compile_obj(markov.StepAll(st.trace is not None)),
        "finish": _compile_obj(markov.Finish()),
    }
    torch.cuda.synchronize(dev)
    return st


def prepare(target):
    _STATE[target.device] = _build(target)


def _state(target):
    st = _STATE.get(target.device)
    if st is None:
        st = _STATE[target.device] = _build(target)
    return st


# --------------------------------------------------------------------------------------------------- run
def _ar_arrive(st, site):
    """The (counter, flag_mc) pair the GEMM feeding all-reduce site ``site`` bumps from its tail, or (0, 0)."""
    if not (st.fused_ar and st.gemm_arrive):
        return (0, 0)
    return (_addr(st.counters) + 4 * (24 + site), st.symm.flag_mc(comm.FLAG_AR_A + 2 * site))


def _ar_site(st, site, N, w_norm):
    """The all-reduce of site ``site`` (its partial in ar_in[site]) followed by residual add + norm with w_norm
    into x0 / h. Returns the flag the consumer GEMM polls (0: already complete when it runs)."""
    sy, d, A = st.symm, st.dummy, _addr
    fa, fb = comm.FLAG_AR_A + 2 * site, comm.FLAG_AR_A + 2 * site + 1
    counter = A(st.counters) + 4 * (1 + site)
    if st.fused_ar:
        r0 = (N * st.rank) // WORLD
        r1 = (N * (st.rank + 1)) // WORLD
        st.k["arnorm"](d, sy.mc(f"ar_in{site}"), sy.local("x0"), sy.mc("x0"), sy.mc("h"), A(w_norm), sy.flag_mc(fa),
                       sy.flag_local(fa), sy.flag_mc(fb), counter, A(st.epoch), r0, r1 - r0,
                       0 if st.gemm_arrive else 1, (A(st.trace) + site * 64) if st.trace is not None else 0)
        return sy.flag_local(fb)
    st.k["ar"](d, sy.mc(f"ar_in{site}"), sy.mc(f"ar_out{site}"), sy.flag_mc(fa), sy.flag_local(fa), sy.flag_mc(fb),
               counter, A(st.epoch), st.rank, N * HIDDEN * 2)
    st.k["addnorm"](d, sy.flag_local(fb), A(st.epoch), A(st.ar_out[site]), A(st.x0), A(w_norm), A(st.h), N)
    return 0


@torch.no_grad()
def run(target, inp):
    st = _state(target)
    w, sy, d, A = target.w, st.symm, st.dummy, _addr
    bs = inp["block_ids"].shape[0]
    N = bs * GAMMA
    ninj = inp["target_hidden"].shape[0]
    kc, vc = inp["k_cache"], inp["v_cache"]
    table = A(w["cos_sin_cache"])
    ep = A(st.epoch)
    # ---------------------------------------------------------------- inject
    if ninj > 0:
        _linear(st.fc_w, inp["target_hidden"], st.fc32[:, :ninj], K=HIDDEN * 5, split=st.fc_split, c_dtype="f32",
                partials=st.fc_ns > 1)
        st.k["cast"](d, A(st.fc32), sy.local("fc"), st.rank * FC_COLS, HIDDEN, A(st.counters), sy.flag_mc(comm.FLAG_FC),
                     MAX_INJ * FC_COLS, ninj)
        st.k["gather"](d, sy.flag_local(comm.FLAG_FC), ep, A(sy.fc_ptrs), A(w["hidden_norm"]), A(st.ctx), ninj)
        _linear(w["w_kv_stacked"], st.ctx[:ninj], st.kv32[:, :ninj], K=HIDDEN, split=st.kv_split, c_dtype="f32",
                partials=st.kv_ns > 1)
        st.k["inject"](d, A(st.kv32), A(inp["inj_loc_2d"]), A(inp["commit_lens"]), A(inp["inj_positions"]),
                       A(w["k_norm_stacked"]), table, *[A(t) for t in kc], *[A(t) for t in vc], MAX_INJ * KV_STACK,
                       ninj)
    # ---------------------------------------------------------------- forward
    layers = w["layers"]
    st.k["embed"](d, A(inp["block_ids"]), A(sy.embed_ptrs), A(layers[0]["input_norm"]), A(st.x0), A(st.h), N)
    flag = 0
    for i, L in enumerate(layers):
        _linear(L["w_qkv"], st.h[:N], st.qkv32[:, :N], K=HIDDEN, split=st.qkv_split, c_dtype="f32", flag=flag,
                epoch=ep, partials=st.qkv_ns > 1)
        st.k["qk"](d, A(st.qkv32), A(inp["positions"]), A(L["q_norm"]), A(L["k_norm"]), table, A(inp["cache_loc"]),
                   A(kc[i]), A(vc[i]), A(st.q8), MAX_ROWS * QKV, N)
        st.k["attn"](d, A(st.q8), A(kc[i]), A(vc[i]), A(inp["page_table"]), A(inp["cache_seqlens"]), A(st.part_o),
                     A(st.part_ml), bs, inp["page_table"].shape[1], SCALE_LOG2)
        st.k["merge"](d, A(st.part_o), A(st.part_ml), A(inp["cache_seqlens"]), A(st.o), bs)
        _linear(L["w_o"], st.o[:N], st.ar_in[2 * i][:N], K=512, split=1, c_dtype="bf16", arrive=_ar_arrive(st, 2 * i))
        flag = _ar_site(st, 2 * i, N, L["post_attn_norm"])
        _linear(L["w_gate_up"], st.h[:N], st.gu32[:, :N], K=HIDDEN, split=st.gu_split, c_dtype="f32", flag=flag,
                epoch=ep, partials=st.gu_ns > 1)
        st.k["silu"](d, A(st.gu32), A(st.act), MAX_ROWS * GU, N)
        _linear(L["w_down"], st.act[:N], st.ar_in[2 * i + 1][:N], K=INTER, split=1, c_dtype="bf16",
                arrive=_ar_arrive(st, 2 * i + 1))
        w_next = layers[i + 1]["input_norm"] if i + 1 < LAYERS else w["norm"]
        flag = _ar_site(st, 2 * i + 1, N, w_next)
    # ---------------------------------------------------------------- propose
    _linear_persistent(w["lm_head"], st.h[:N], st.base[:N], K=HIDDEN, c_dtype="bf16", flag=flag, epoch=ep)
    if st.markov_v == 1:
        st.k["stepall"](d, ep, sy.local("tok"), sy.mc("tok"), A(inp["block_ids"]), A(st.tokens), A(w["markov_w1"]),
                        A(w["markov_w2"]), A(st.base), A(inp["exp_noise"]), A(inp["temperatures"]),
                        A(inp["greedy_mask"]), sy.mc("logits"), A(st.best), A(st.counters) + 4 * 16,
                        sy.flag_mc(comm.FLAG_LOGITS), st.rank, bs,
                        (A(st.trace) + comm.AR_SITES * 64) if st.trace is not None else 0)
    else:
        for s in range(GAMMA):
            st.k["step"](d, s, ep, sy.local("tok"), sy.mc("tok"), A(inp["block_ids"]), A(st.tokens),
                         A(w["markov_w1"]), A(w["markov_w2"]), A(st.base), A(inp["exp_noise"]),
                         A(inp["temperatures"]), A(inp["greedy_mask"]), sy.mc("logits"), A(st.best),
                         A(st.counters) + 4 * 11, sy.flag_mc(comm.FLAG_LOGITS), st.rank, bs)
    st.k["finish"](d, ep, sy.local("tok"), A(st.tokens), sy.flag_local(comm.FLAG_LOGITS), bs)
    return st.tokens[:bs], st.logits[:bs]
