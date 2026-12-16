"""Kimi-K3 latent MoE block, rank-local at TP8 + DCP8 + EP8, for the DSPARK verify (N = 8 x bs rows), in CuTe-DSL.

Every kernel is launched with programmatic dependent launch: its prologue (barrier init, TMEM alloc, descriptor
prefetch) overlaps the previous kernel and it waits (griddepcontrol.wait) before reading what that kernel wrote. The
routed-expert kernel is persistent with a grid barrier and per-expert flag spins: it assumes it owns every SM (no
other kernel runs concurrently with it -- the engine's MoE layer runs alone on its stream).
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import cuda.bindings.driver as cuda  # noqa: E402
import cutlass  # noqa: E402
import cutlass.cute as cute  # noqa: E402
import torch  # noqa: E402
from cutlass.cute.runtime import make_ptr  # noqa: E402
from cutlass.cutlass_dsl import Int32  # noqa: E402

from . import k3m_experts  # noqa: E402
from . import k3m_gemm  # noqa: E402
from . import k3m_moe  # noqa: E402
from . import k3m_moe2  # noqa: E402
from . import k3m_norm  # noqa: E402
from . import k3m_route  # noqa: E402

HIDDEN, LATENT, FRONT, SHARED_LOCAL, TOPK = 7168, 3584, 6016, 768, 16
N_MAX = k3m_experts.MAX_TOKENS
EXPERTS = os.environ.get("K3_EXPERTS", "auto")
EXPERTS_V2 = EXPERTS in ("v2", "v4", "auto")
AUTO_MIN_N = int(os.environ.get("K3_AUTO_MIN_N", 160))
GEMM_2SM = os.environ.get("K3_GEMM", "2sm") == "2sm"
ROUTE_WS = os.environ.get("K3_ROUTE", "ws") == "ws"
FRONT_NTILE = 128                       # SkinnyGemm (1-CTA) path
FRONT_SPLIT = 1                         # SkinnyGemm (1-CTA) path only
# atomic finalize (k3m_moe.ATOMIC_FIN): the expert kernels add the routing-weighted GEMM2 rows into latent (zeroed by
# the route kernel), and the front GEMM zeroes their per-call counters (bucket counts, ctl) for this call
ATOMIC_FIN = k3m_moe.ATOMIC_FIN
assert k3m_moe2.ATOMIC_FIN == ATOMIC_FIN and k3m_route.ATOMIC_FIN == ATOMIC_FIN


def _front_split(N):
    """(k_split, K partition) of the front GEMM at N rows (see above): kpart 1 = ceil chunks, 0 = floor."""
    if N > 64:
        return 1, 0
    if N == 56:
        return 2, 0
    return 3, 1


def _r32(n):
    return (n + 31) // 32 * 32


def _plan(kind, N):
    """(n_mma, n_sub, k_split) of a 2-CTA GEMM for N token rows: token tiles instead of K-splits (see FRONT_SPLIT).
    front (M 6016 = 24 CTA pairs): 3 token tiles -> 72 pairs (144 CTAs); shared / up (M 7168 = 28 pairs): 2 token
    tiles -> 56 pairs (112 CTAs)."""
    tiles = int(os.environ.get("K3_FRONT_TILES", 3)) if kind == "front" else int(os.environ.get("K3_UP_TILES", 2))
    ks, kpart = _front_split(N) if kind == "front" else (1, 0)
    if N < 32 * tiles or ks > 1:
        tiles = 1
    n_tile = max(32, _r32(-(-N // tiles)))
    n_sub = -(-n_tile // 256)                     # MMAs per k-step (n_mma <= 256)
    return _r32(-(-n_tile // n_sub)), n_sub, ks, kpart


_WS = {}
_FN = {}
_OUT = {}
_TILED = {}


def tiled_weights(w13, w2):
    key = (w13.data_ptr(), w2.data_ptr())
    t = _TILED.get(key)
    if t is None:
        def tile(w, rows, kbytes):
            e = w.numel() // (rows * kbytes)
            v = w.view(torch.uint8).reshape(e, rows // 128, 128, kbytes // 64, 64)
            return v.permute(0, 1, 3, 2, 4).contiguous().view(-1)
        t = (tile(w13, 2 * k3m_moe.INTER, LATENT // 2), tile(w2, LATENT, k3m_moe.INTER // 2))
        _TILED[key] = t
    return t


def prepare_weights(w):
    """Per-layer weight re-layouts (prepare): the tile-major expert weights when K3_W_TILED=1."""
    if k3m_moe.W_TILED:
        tiled_weights(w["w13"], w["w2"])


def _p(dtype, t, align=16):
    return make_ptr(dtype, t.data_ptr(), cute.AddressSpace.gmem, assumed_align=align)


def _null(dtype, align=16):
    return make_ptr(dtype, 0, cute.AddressSpace.gmem, assumed_align=align)


def _stream():
    return cuda.CUstream(torch.cuda.current_stream().cuda_stream)


def _ws(device):
    key = (device.type, device.index)
    ws = _WS.get(key)
    if ws is None:
        P = k3m_experts.P_MAX
        u8 = dict(dtype=torch.uint8, device=device)
        ws = {
            "F": torch.empty(max(FRONT_SPLIT * N_MAX, 3 * 64) * FRONT, dtype=torch.float32, device=device),
            "topk": torch.empty(N_MAX * TOPK, dtype=torch.int32, device=device),
            "xq": torch.empty(N_MAX * LATENT, **u8),
            "xs": torch.empty(N_MAX * (LATENT // 32) + 64, **u8),
            "act": torch.empty(N_MAX * SHARED_LOCAL, dtype=torch.bfloat16, device=device),
            "act2": torch.empty(P * k3m_experts.INTER, **u8),
            "act2_sf": torch.empty(P * k3m_experts.SFB2_ROW + 64, **u8),
            "y": torch.empty(P * k3m_experts.HIDDEN, dtype=torch.float32, device=device),
            "pos": torch.zeros(P, dtype=torch.int32, device=device),
            "cnt": torch.zeros(128, dtype=torch.int32, device=device),
            "normed": torch.empty(N_MAX * LATENT, dtype=torch.bfloat16, device=device),
            # v2 expert kernel (k3m_moe): buckets written by the route kernel, chunk-aligned act2, compact y
            "bcnt": torch.zeros(k3m_moe.NUM_LOCAL, dtype=torch.int32, device=device),
            "bx": torch.empty(k3m_moe.NUM_LOCAL * k3m_moe.CAP * LATENT, **u8),
            "bsf": torch.empty(k3m_moe.NUM_LOCAL * k3m_moe.NCH * k3m_moe.NKB1 * 512, **u8),
            "bsf2": torch.empty(k3m_moe2.NUM_LOCAL * k3m_moe2.NCH * k3m_moe2.SFB_BLK * k3m_moe2.NKB1 * 512, **u8),
            "btok": torch.zeros(k3m_moe.NUM_LOCAL * k3m_moe.CAP, dtype=torch.int32, device=device),
            "pinfo": torch.empty(N_MAX * TOPK, dtype=torch.int32, device=device),
            "pwt": torch.empty(N_MAX * TOPK, dtype=torch.int32, device=device),
            "nloc": torch.empty(N_MAX, dtype=torch.int32, device=device),
            "act2v": torch.empty(max(k3m_moe.MAX_CHUNKS * k3m_moe.CH, k3m_moe2.MAX_CHUNKS * k3m_moe2.CH)
                                 * k3m_moe.INTER, **u8),
            "a2sf": torch.empty(max(k3m_moe.MAX_CHUNKS, k3m_moe2.MAX_CHUNKS * k3m_moe2.SFB_BLK) * k3m_moe.NKB2 * 512,
                                **u8),
            "yv": torch.empty(k3m_moe.MAX_PAIRS * k3m_moe.HIDDEN, dtype=torch.bfloat16, device=device),
            "ctl": torch.zeros(256, dtype=torch.int32, device=device),
            "grid": torch.cuda.get_device_properties(device).multi_processor_count,
        }
        _WS[key] = ws
        if k3m_route.PROBE:
            k3m_route.PROBE_ADDR = ws["btok"].data_ptr()
    return ws


def _compile(name):
    fn = _FN.get(name)
    if fn is not None:
        return fn
    s = _stream()
    i32, u8, f32, bf16 = cutlass.Int32, cutlass.Uint8, cutlass.Float32, cutlass.BFloat16
    if isinstance(name, tuple):
        # 2-CTA GEMM variant: (kind, n_mma, n_sub, k_split, K partition)
        kind, n_mma, n_sub, ks, kpart = name
        M, K, epi = {"front": (FRONT, HIDDEN, k3m_gemm.EPI_F32), "shared": (HIDDEN, SHARED_LOCAL, k3m_gemm.EPI_BF16),
                     "up": (HIDDEN, LATENT, k3m_gemm.EPI_ADD3)}[kind]
        zero = (k3m_moe.NUM_LOCAL, 256) if (kind == "front" and ATOMIC_FIN and EXPERTS_V2) else ()
        k = k3m_gemm.Gemm2Sm(M, K, n_mma, ks, epi, n_sub=n_sub, kpart=kpart, zero=zero)
        out_t = f32 if epi == k3m_gemm.EPI_F32 else bf16
        fn = cute.compile(k, _null(bf16), _null(bf16), _null(out_t), _null(bf16), _null(bf16), Int32(0), s)
    elif name == "front":
        k = k3m_gemm.SkinnyGemm(FRONT, HIDDEN, FRONT_NTILE, FRONT_SPLIT, k3m_gemm.EPI_F32)
        fn = cute.compile(k, _null(bf16), _null(bf16), _null(f32), _null(bf16), _null(bf16), Int32(0), s)
    elif name == "shared":
        k = k3m_gemm.SkinnyGemm(HIDDEN, SHARED_LOCAL, 128, 1, k3m_gemm.EPI_BF16)
        fn = cute.compile(k, _null(bf16), _null(bf16), _null(bf16), _null(bf16), _null(bf16), Int32(0), s)
    elif name == "up":
        k = k3m_gemm.SkinnyGemm(HIDDEN, LATENT, 128, 1, k3m_gemm.EPI_ADD3)
        fn = cute.compile(k, _null(bf16), _null(bf16), _null(bf16), _null(bf16), _null(bf16), Int32(0), s)
    elif name in ("route_ws", "route_ws2", "route_ws3", "route_ws_a"):
        # route_wsS: sums the S front GEMM partials (split order); route_ws_a: auto mode (both scale layouts)
        S = int(name[-1]) if name[-1].isdigit() else FRONT_SPLIT
        # (the 2-CTA kernel's scale layout always goes to bsf2: chunks of k3m_moe2.CH, see RouteKernelWS.sf2_block)
        k = k3m_route.RouteKernelWS(S, ch=k3m_moe.CH,
                                    ch2=k3m_moe2.CH if (name == "route_ws_a" or EXPERTS == "v4") else 0)
        fn = cute.compile(k, _null(f32), _null(f32), _null(bf16), _null(i32), _null(u8), _null(u8), _null(i32),
                          _null(i32), _null(u8), _null(i32), _null(bf16), Int32(0), Int32(0), s)
    elif name in ("route", "route_b"):
        k = k3m_route.RouteKernel(FRONT_SPLIT, bucket=name == "route_b")
        fn = cute.compile(k, _null(f32), _null(f32), _null(i32), _null(u8), _null(u8), _null(bf16), _null(bf16),
                          _null(i32), _null(u8), _null(u8), _null(i32), _null(i32), _null(i32), _null(i32), Int32(0),
                          Int32(0), s)
    elif name == "norm":
        k = k3m_norm.RmsNormKernel()
        fn = cute.compile(k, _null(bf16), _null(bf16), _null(bf16), Int32(0), s)
    elif name == "moe2":
        k = k3m_moe2.K3MoeV4(auto=EXPERTS == "auto")
        fp4, e4, sf = cutlass.Float4E2M1FN, cutlass.Float8E4M3FN, cutlass.Float8E8M0FNU
        fn = cute.compile(k, _null(i32), _null(e4), _null(sf), _null(i32), _null(i32), _null(fp4, 32), _null(sf),
                          _null(f32), _null(f32), _null(fp4, 32), _null(sf), _null(e4), _null(sf), _null(bf16),
                          _null(i32), _null(bf16), _null(i32), Int32(0), Int32(0), s)
    elif name in ("moe", "moe_a"):
        k = k3m_moe.K3MoeV2(defer=name == "moe_a")
        fp4 = cutlass.Float4E2M1FN
        e4 = cutlass.Float8E4M3FN
        fn = cute.compile(k, _null(i32), _null(e4), _null(u8), _null(i32), _null(i32), _null(i32), _null(i32),
                          _null(fp4, 32), _null(u8), _null(f32), _null(f32), _null(fp4, 32), _null(u8), _null(e4),
                          _null(u8), _null(bf16), _null(i32), _null(bf16), _null(bf16), _null(bf16), _null(bf16),
                          Int32(0), Int32(0), s)
    elif name == "experts":
        k = k3m_experts.K3EpMoeKernel()
        fp4 = cutlass.Float4E2M1FN
        fn = cute.compile(k, _null(i32), _null(u8), _null(u8), _null(fp4, 32), _null(u8), _null(f32), _null(f32),
                          _null(fp4, 32), _null(u8), _null(u8), _null(u8), _null(f32), _null(i32), _null(i32),
                          _null(cutlass.Uint32), Int32(0), Int32(0), Int32(0), s)
    else:
        raise KeyError(name)
    _FN[name] = fn
    return fn


_G2_KINDS = os.environ.get("K3_G2_KINDS", "front,shared,up").split(",")


def _gemm(kind, N):
    """The compiled GEMM for kind at N rows (2-CTA plan per N, or the 1-CTA SkinnyGemm)."""
    if GEMM_2SM and kind in _G2_KINDS:
        return _compile((kind,) + _plan(kind, N))
    return _compile(kind)


def _check_front(x, w_front, e_bias, w13, w13_scale, gemm1_alpha, gemm1_beta, w2, w2_scale, w_shared_down, latent,
                 shared):
    N = x.shape[0]
    if not (0 < N <= N_MAX):
        raise ValueError(f"k3dcpepmoe kernel serves 1 .. {N_MAX} rows, got {N}")
    for t in (x, w_front, e_bias, w13, w13_scale, gemm1_alpha, gemm1_beta, w2, w2_scale, w_shared_down, latent, shared):
        if not t.is_contiguous():
            raise ValueError("k3dcpepmoe kernel expects contiguous tensors")


@torch.no_grad()
def run_front(x, w_front, e_bias, w13, w13_scale, gemm1_alpha, gemm1_beta, w2, w2_scale, w_shared_down,
              local_expert_offset, latent, shared):
    _check_front(x, w_front, e_bias, w13, w13_scale, gemm1_alpha, gemm1_beta, w2, w2_scale, w_shared_down, latent,
                 shared)
    N = x.shape[0]
    ws = _ws(x.device)
    s = _stream()
    bf16, f32, u8, i32 = cutlass.BFloat16, cutlass.Float32, cutlass.Uint8, cutlass.Int32
    F = ws["F"]
    off = int(local_expert_offset)
    if k3m_moe.W_TILED:
        w13, w2 = tiled_weights(w13, w2)
    if ATOMIC_FIN and EXPERTS_V2 and GEMM_2SM:
        assert not k3m_gemm.G2_PROBE and ROUTE_WS
        d1, d2 = _p(bf16, ws["bcnt"]), _p(bf16, ws["ctl"])      # (int32 words zeroed by CTA 0)
    else:
        d1, d2 = _p(bf16, ws["btok"]) if k3m_gemm.G2_PROBE else _null(bf16), _null(bf16)
    _gemm("front", N)(_p(bf16, w_front), _p(bf16, x), _p(f32, F), d1, d2, Int32(N), s)
    fp4 = cutlass.Float4E2M1FN
    if EXPERTS_V2:
        e4 = cutlass.Float8E4M3FN
        auto = EXPERTS == "auto" and N >= AUTO_MIN_N       # (the 2-CTA kernel may take the call)
        if ROUTE_WS:
            fs = _plan("front", N)[2] if GEMM_2SM else FRONT_SPLIT
            _compile("route_ws_a" if auto else "route_ws" if fs == 1 else f"route_ws{fs}")(
                                 _p(f32, F), _p(f32, e_bias), _p(bf16, ws["act"]), _p(i32, ws["bcnt"]),
                                 _p(u8, ws["bx"]), _p(u8, ws["bsf"]),
                                 _p(i32, ws["pinfo"]), _p(i32, ws["pwt"]), _p(u8, ws["bsf2"]), _p(i32, ws["btok"]),
                                 _p(bf16, latent), Int32(N), Int32(off), s)
        else:
            _compile("route_b")(_p(f32, F), _p(f32, e_bias), _null(i32), _null(u8), _null(u8), _p(bf16, ws["act"]),
                                _p(bf16, latent), _p(i32, ws["bcnt"]), _p(u8, ws["bx"]), _p(u8, ws["bsf"]),
                                _p(i32, ws["btok"]), _p(i32, ws["pinfo"]), _p(i32, ws["pwt"]), _p(i32, ws["nloc"]),
                                Int32(N), Int32(off), s)
        if EXPERTS in ("v2", "auto"):
            _compile("moe_a" if auto else "moe")(_p(i32, ws["bcnt"]), _p(e4, ws["bx"]), _p(u8, ws["bsf"]),
                            _p(i32, ws["btok"]),
                            _p(i32, ws["pinfo"]), _p(i32, ws["pwt"]), _p(i32, ws["nloc"]), _p(fp4, w13, 32),
                            _p(u8, w13_scale), _p(f32, gemm1_alpha), _p(f32, gemm1_beta), _p(fp4, w2, 32),
                            _p(u8, w2_scale), _p(e4, ws["act2v"]), _p(u8, ws["a2sf"]), _p(bf16, ws["yv"]),
                            _p(i32, ws["ctl"]), _p(bf16, latent), _p(bf16, w_shared_down), _p(bf16, ws["act"]),
                            _p(bf16, shared), Int32(N), Int32(ws["grid"]), s)
        if EXPERTS == "v4" or auto:
            sf = cutlass.Float8E8M0FNU
            _compile("moe2")(_p(i32, ws["bcnt"]), _p(e4, ws["bx"]), _p(sf, ws["bsf2"]), _p(i32, ws["pinfo"]),
                             _p(i32, ws["pwt"]), _p(fp4, w13, 32), _p(sf, w13_scale), _p(f32, gemm1_alpha),
                             _p(f32, gemm1_beta), _p(fp4, w2, 32), _p(sf, w2_scale), _p(e4, ws["act2v"]),
                             _p(sf, ws["a2sf"]), _p(bf16, ws["yv"]), _p(i32, ws["ctl"]), _p(bf16, latent),
                             _p(i32, ws["btok"]), Int32(N), Int32(ws["grid"]), s)
        if EXPERTS == "v4" or not k3m_moe.SHARED_PHASE:
            # (otherwise the shared expert's down GEMM runs as a phase of the 1-CTA expert kernel)
            _gemm("shared", N)(_p(bf16, w_shared_down), _p(bf16, ws["act"]), _p(bf16, shared), _null(bf16),
                               _null(bf16), Int32(N), s)
        return latent, shared
    _compile("route")(_p(f32, F), _p(f32, e_bias), _p(i32, ws["topk"]), _p(u8, ws["xq"]), _p(u8, ws["xs"]),
                      _p(bf16, ws["act"]), _null(bf16), _null(i32), _null(u8), _null(u8), _null(i32), _null(i32),
                      _null(i32), _null(i32), Int32(N), Int32(off), s)
    _compile("experts")(_p(i32, ws["topk"]), _p(u8, ws["xq"]), _p(u8, ws["xs"]), _p(fp4, w13, 32), _p(u8, w13_scale),
                        _p(f32, gemm1_alpha), _p(f32, gemm1_beta), _p(fp4, w2, 32), _p(u8, w2_scale),
                        _p(u8, ws["act2"]), _p(u8, ws["act2_sf"]), _p(f32, ws["y"]), _p(i32, ws["pos"]),
                        _p(i32, ws["cnt"]), _p(cutlass.Uint32, latent), Int32(N), Int32(int(local_expert_offset)),
                        Int32(ws["grid"]), s)
    _gemm("shared", N)(_p(bf16, w_shared_down), _p(bf16, ws["act"]), _p(bf16, shared), _null(bf16), _null(bf16),
                       Int32(N), s)
    return latent, shared


@torch.no_grad()
def run_back(latent_sum, shared_sum, prefix, norm_w, w_up, normalized=False):
    N = latent_sum.shape[0]
    if not (0 < N <= N_MAX):
        raise ValueError(f"k3dcpepmoe kernel serves 1 .. {N_MAX} rows, got {N}")
    ws = _ws(latent_sum.device)
    s = _stream()
    bf16 = cutlass.BFloat16
    key = (w_up.data_ptr(), N)
    out = _OUT.get(key)
    if out is None:
        out = torch.empty((N, HIDDEN), dtype=torch.bfloat16, device=latent_sum.device)
        _OUT[key] = out
    normed = latent_sum
    if not normalized:
        _compile("norm")(_p(bf16, latent_sum), _p(bf16, norm_w), _p(bf16, ws["normed"]), Int32(N), s)
        normed = ws["normed"]
    _gemm("up", N)(_p(bf16, w_up), _p(bf16, normed), _p(bf16, out), _p(bf16, shared_sum), _p(bf16, prefix),
                   Int32(N), s)
    return out
