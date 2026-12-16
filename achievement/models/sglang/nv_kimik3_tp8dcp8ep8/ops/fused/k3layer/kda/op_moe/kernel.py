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
from . import k3m_route_gs  # noqa: E402
from . import k3m_assign  # noqa: E402

HIDDEN, LATENT, FRONT, SHARED_LOCAL, TOPK = 7168, 3584, 6016, 768, 16
N_MAX = k3m_experts.MAX_TOKENS
EXPERTS = os.environ.get("K3_EXPERTS", "v2")
EXPERTS_V2 = EXPERTS in ("v2", "v4", "auto")
AUTO_MIN_N = int(os.environ.get("K3_AUTO_MIN_N", 160))
GEMM_2SM = os.environ.get("K3_GEMM", "2sm") == "2sm"
ROUTE_WS = os.environ.get("K3_ROUTE", "ws") == "ws"
# split shared: the shared expert's down GEMM runs as its own kernel right after the route kernel, then the caller's
# fork() (e.g. the shared all-reduce on a side stream), then the routed experts without their shared phase
SPLIT_SHARED = os.environ.get("K3_SPLIT_SHARED", "1") == "1"
# front split over the ranks (k3m_route_gs; not FRONT_SPLIT below: that is the 1-CTA path's split-K): rank r's front GEMM computes only gate | up | its 112 router logits | its
# 448 latent columns (w_front_local, 2096 rows: a third of the replicated GEMM) and the gathered route kernel
# all-gathers logits and MXFP8 latent rows over NVLS (data as flag); N > 64, EXPERTS 'v2' only
FRONT_RSPLIT = os.environ.get("K3_FRONT_RSPLIT", "1") == "1"
# shared overlap (with FRONT_RSPLIT and SPLIT_SHARED): the shared down GEMM runs beside the gathered route kernel
# instead of after it -- the route kernel releases a per-token-tile counter once its warps 1-3 have stored the row's
# SiTU act, the GEMM (launched early by PDL, no griddepcontrol.wait before its mainloop) streams its weights, waits
# for its tile's act rows, and waits for the route grid only at its end (k3m_gemm.Gemm2Sm act_wait)
SHARED_OVERLAP = os.environ.get("K3_SHARED_OVERLAP", "1") == "1"
FRONT_RSPLIT_TILES = int(os.environ.get("K3_FRONT_RSPLIT_TILES", 6))
FL = k3m_route_gs.FL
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
    if kind == "shared1":
        tiles = 1           # the shared down GEMM on ONE token tile: 28 pairs = 56 CTAs (SITU_FIRST: leaves SMs free)
    ks, kpart = _front_split(N) if kind == "front" else (1, 0)
    if N < 32 * tiles or ks > 1:
        tiles = 1
    n_tile = max(32, _r32(-(-N // tiles)))
    n_sub = -(-n_tile // 256)                     # MMAs per k-step (n_mma <= 256)
    return _r32(-(-n_tile // n_sub)), n_sub, ks, kpart


_WS = {}
_FN = {}
_OUT = {}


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
            "Floc": torch.zeros(FS_SMAX * N_MAX * FL, dtype=torch.float32, device=device),   # (FS_RED: stays zero)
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
            "emap": torch.arange(k3m_moe.NUM_LOCAL, dtype=torch.int32, device=device),
            # balanced EP: global per-expert row counts (zeroed per call by the front GEMM), owner / local index per
            # expert (the assign kernel), and this rank's bucket counts (bcnt above is overwritten by it)
            # (+ the front GEMM's arrival / pass words at FRONT_DONE_SLOT, FRONT_DONE_SLOT + 1: FUSED_EP)
            "cnt_g": torch.zeros(N_EXPERTS + 128, dtype=torch.int32, device=device),
            "owner": torch.zeros(N_EXPERTS, dtype=torch.int32, device=device),
            "lidx": torch.zeros(N_EXPERTS, dtype=torch.int32, device=device),
            # SHARED_OVERLAP: per shared-GEMM token tile (arrivals, passes); reset by the GEMM itself
            "actc": torch.zeros(64, dtype=torch.int32, device=device),
            "grid": torch.cuda.get_device_properties(device).multi_processor_count,
        }
        _WS[key] = ws
        if k3m_route.PROBE:
            k3m_route.PROBE_ADDR = ws["btok"].data_ptr()
    return ws


def _compile(name):
    key = name
    if isinstance(name, str) and name.startswith("moe") and name != "moe2":
        key = name + ("_blk" if k3m_moe.WBLOCKS else "_row")
    fn = _FN.get(key)
    if fn is not None:
        return fn
    s = _stream()
    i32, u8, f32, bf16 = cutlass.Int32, cutlass.Uint8, cutlass.Float32, cutlass.BFloat16
    if isinstance(name, tuple):
        # 2-CTA GEMM variant: (kind, n_mma, n_sub, k_split, K partition[, G2_PRE_A])
        kind, n_mma, n_sub, ks, kpart = name[:5]
        M, K, epi = {"front": (FRONT, HIDDEN, k3m_gemm.EPI_F32), "shared": (HIDDEN, SHARED_LOCAL, k3m_gemm.EPI_BF16),
                     "shared1": (HIDDEN, SHARED_LOCAL, k3m_gemm.EPI_BF16),
                     "up": (HIDDEN, LATENT, k3m_gemm.EPI_ADD3)}[kind]
        zero = (k3m_moe.NUM_LOCAL, 256) if (kind == "front" and ATOMIC_FIN and EXPERTS_V2) else ()
        k = k3m_gemm.Gemm2Sm(M, K, n_mma, ks, epi, n_sub=n_sub, kpart=kpart, zero=zero, act_wait="aw" in name[5:])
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
    elif name in ("moe", "moe_a", "moe_ns", "moe_a_ns", "moe_ns_all"):
        # _all: the weight tensors hold all 896 experts (balanced EP), addressed through emap
        k = k3m_moe.K3MoeV2(defer=name.startswith("moe_a"), shared_phase="_ns" not in name,
                            n_experts_w=N_EXPERTS if name.endswith("_all") else k3m_moe.NUM_LOCAL)
        fp4 = cutlass.Float4E2M1FN
        e4 = cutlass.Float8E4M3FN
        fn = cute.compile(k, _null(i32), _null(e4), _null(u8), _null(i32), _null(i32), _null(i32), _null(i32),
                          _null(fp4, 32), _null(u8), _null(f32), _null(f32), _null(fp4, 32), _null(u8), _null(e4),
                          _null(u8), _null(bf16), _null(i32), _null(bf16), _null(bf16), _null(bf16), _null(bf16),
                          _null(i32), Int32(0), Int32(0), s)
    elif name == "experts":
        k = k3m_experts.K3EpMoeKernel()
        fp4 = cutlass.Float4E2M1FN
        fn = cute.compile(k, _null(i32), _null(u8), _null(u8), _null(fp4, 32), _null(u8), _null(f32), _null(f32),
                          _null(fp4, 32), _null(u8), _null(u8), _null(u8), _null(f32), _null(i32), _null(i32),
                          _null(cutlass.Uint32), Int32(0), Int32(0), Int32(0), s)
    else:
        raise KeyError(name)
    _FN[key] = fn
    return fn


def _compile_gs(name):
    """The front-split kernels: ("fs_gemm", n_mma, n_sub, k_split, pre_a, red, zero_n) | ("route_gs", rank, act_ctr,
    k_split, zero_f, carveout, rows_per_cta, global_ep) | ("assign", rank, wait_rows, parallel) | ("bucket", rank)."""
    fn = _FN.get(name)
    if fn is not None:
        return fn
    s = _stream()
    i32, u8, f32, bf16 = cutlass.Int32, cutlass.Uint8, cutlass.Float32, cutlass.BFloat16
    if name[0] == "fs_gemm":
        # (name[4]: k3m_gemm.G2_PRE_A at compile time -- the weight loads of the first ring fill before the PDL wait;
        # name[5]: the K-splits reduce-add into one slab (EPI_F32_RED) instead of storing k_split slabs; name[6]: the
        # int32 words CTA 0 zeroes in d1 (the expert counters: 112 local buckets, or 896 global counts); name[7]: the
        # d1 word every CTA release-adds to at its end (FUSED_EP: the fused route kernel polls it), 0 = none)
        k = k3m_gemm.Gemm2Sm(FL, HIDDEN, name[1], name[3], k3m_gemm.EPI_F32_RED if name[5] else k3m_gemm.EPI_F32,
                             n_sub=name[2], kpart=0, zero=(name[6], 256), arrive=name[7] if len(name) > 7 else 0)
        fn = cute.compile(k, _null(bf16), _null(bf16), _null(f32), _null(bf16), _null(bf16), Int32(0), s)
    elif name[0] == "assign":
        assign_class = k3m_assign.ParallelAssignKernel if len(name) > 3 and name[3] else k3m_assign.AssignKernel
        fn = cute.compile(assign_class(name[1], wait_rows=name[2]), _null(i32), _null(i32), _null(i32),
                          _null(i32), _null(i32), _null(i32), Int32(0), s)
    elif name[0] == "bucket":
        fn = cute.compile(k3m_assign.BucketKernel(name[1]), _null(i32), _null(i32), _null(i32), _null(i32), _null(u8),
                          _null(u8), _null(u8), _null(u8), _null(i32), Int32(0), s)
    else:
        # (name[8]: FUSED_EP -- the assignment and the bucket copies inside the route kernel, which waits for the
        # front GEMM's arrivals at cnt_g[FRONT_DONE_SLOT])
        fused = len(name) > 8 and name[8]
        # (name[9]: the front GEMM's arrival slot the row CTAs poll instead of griddepcontrol.wait, 0 = wait;
        # name[10]: warps 1-3 compute the SiTU act (False: a SiTU kernel did; SITU_FIRST))
        k = k3m_route_gs.RouteKernelGS(name[1], ch=k3m_moe.CH, act_ctr=name[2], k_split=name[3], zero_f=name[4],
                                       carveout=name[5], rows_per_cta=name[6], global_ep=name[7], fused_ep=fused,
                                       front_slot=name[9] if len(name) > 9 else 0,
                                       situ=name[10] if len(name) > 10 else True)
        fn = cute.compile(k, _null(f32), _null(f32), _null(bf16), _null(i32), _null(u8), _null(u8), _null(i32),
                          _null(i32), _null(u8), _null(i32), _null(bf16), _null(i32), _null(i32), _null(u8),
                          _null(u8), _null(u8), _null(u8), Int32(0), Int32(0), _null(i32), Int32(1), Int32(0),
                          _null(i32), _null(i32), s)
    _FN[name] = fn
    return fn


FRONT_RSPLIT_PLAN = os.environ.get("K3_FRONT_RSPLIT_PLAN", "sk")
# "sk" plan: FS_TILES token tiles x FS_SPLITS K-splits (every CTA pair streams its 128 weight rows for a whole token
# tile: the 30 MB weight slice crosses the L2 -> SM port FS_TILES times instead of 5 .. 8 times); the route kernel sums
# the FS_SPLITS FP32 partials in split order
FS_TILES = int(os.environ.get("K3_FS_TILES", 2))
FS_SPLITS = int(os.environ.get("K3_FS_SPLITS", 4))
FS_SMAX = 8                             # Floc holds up to this many partials
FS_RED = os.environ.get("K3_FS_RED", "0") == "1"
# rows per CTA of the gathered route kernel (k3m_route_gs.RouteKernelGS rows_per_cta): 2 keeps the grid <= 192 CTAs
# so every CTA is placed beside the front GEMM's CTAs and the shared down GEMM's CTAs can land as the GEMM retires
ROUTE_ROWS = int(os.environ.get("K3_ROUTE_ROWS", "1"))
BALANCED_EP = os.environ.get("K3_BALANCED_EP", "1") == "1"
N_EXPERTS = 896
# balanced EP kernel order: "late" = route -> assign -> bucket -> shared GEMM -> experts (plain PDL chain);
# "early" = route -> shared GEMM -> assign (waits for the route kernel's row counter, not for the GEMM) -> bucket ->
# experts: the shared GEMM's CTAs replace the front GEMM's and run under the assign / bucket kernels
BEP_ORDER = os.environ.get("K3_BEP_ORDER", "early")
ASSIGN_PARALLEL = os.environ.get("K3_ASSIGN_PARALLEL", "1") == "1"
FUSED_EP = os.environ.get("K3_FUSED_EP", "1") == "1"
FUSED_EP_MAX_ROWS = int(os.environ.get("K3_FUSED_EP_MAX_ROWS", "320"))
FRONT_DONE_SLOT = N_EXPERTS


def _fs_plan(N):
    if FRONT_RSPLIT_PLAN == "sk" and N > 64:
        tiles = FS_TILES if N >= 32 * FS_TILES else 1
        n_tile = max(32, _r32(-(-N // tiles)))
        n_sub = -(-n_tile // 256)
        return _r32(-(-n_tile // n_sub)), n_sub, min(FS_SPLITS, FS_SMAX)
    if FRONT_RSPLIT_PLAN == "auto" and N > 64:
        return ((32, 1) if N <= 256 else (64, 1)) + (1,)
    tiles = FRONT_RSPLIT_TILES if N >= 32 * FRONT_RSPLIT_TILES else 1
    n_tile = max(32, _r32(-(-N // tiles)))
    n_sub = -(-n_tile // 256)
    return _r32(-(-n_tile // n_sub)), n_sub, 1


_G2_KINDS = os.environ.get("K3_G2_KINDS", "front,shared,shared1,up").split(",")
SITU_FIRST = os.environ.get("K3_SITU_FIRST", "0") == "1"


def _gemm(kind, N, act_wait=False):
    """The compiled GEMM for kind at N rows (2-CTA plan per N, or the 1-CTA SkinnyGemm)."""
    if GEMM_2SM and kind in _G2_KINDS:
        return _compile((kind,) + _plan(kind, N) + ((k3m_gemm.G2_PRE_A,) if kind == "front" else ())
                        + (("aw",) if act_wait else ()))
    assert not act_wait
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
              local_expert_offset, latent, shared, fork=None, gs=None, split_shared=None):
    """gs (FRONT_RSPLIT): {"rank", "w_front_local", "lg", "lg_mc", "qg", "qg_mc", "sg", "sg_mc"} (addresses)."""
    assert not k3m_moe.WBLOCKS or EXPERTS == "v2", "K3_WBLOCKS needs K3_EXPERTS=v2"
    _check_front(x, w_front, e_bias, w13, w13_scale, gemm1_alpha, gemm1_beta, w2, w2_scale, w_shared_down, latent,
                 shared)
    N = x.shape[0]
    ws = _ws(x.device)
    s = _stream()
    bf16, f32, u8, i32 = cutlass.BFloat16, cutlass.Float32, cutlass.Uint8, cutlass.Int32
    F = ws["F"]
    off = int(local_expert_offset)
    if ATOMIC_FIN and EXPERTS_V2 and GEMM_2SM:
        assert not k3m_gemm.G2_PROBE and ROUTE_WS
        d1, d2 = _p(bf16, ws["bcnt"]), _p(bf16, ws["ctl"])      # (int32 words zeroed by CTA 0)
    else:
        d1, d2 = _p(bf16, ws["btok"]) if k3m_gemm.G2_PROBE else _null(bf16), _null(bf16)
    split_front = gs is not None and FRONT_RSPLIT and N > 64 and EXPERTS == "v2" and ATOMIC_FIN and GEMM_2SM
    balanced = split_front and BALANCED_EP and gs.get("experts_all") is not None
    fs_plan = _fs_plan(N) if split_front else None
    fs_red = split_front and FS_RED and fs_plan[2] > 1
    fused = balanced and FUSED_EP and N <= FUSED_EP_MAX_ROWS
    situ_first = (balanced and SITU_FIRST and not fused and not fs_red and GEMM_2SM and "shared1" in _G2_KINDS)
    if balanced:
        d1 = _p(bf16, ws["cnt_g"])                      # (the front GEMM zeroes the 896 global counts instead)
    if split_front:
        Fl = ws["Floc"]
        _compile_gs(("fs_gemm",) + fs_plan + (k3m_gemm.G2_PRE_A, fs_red, N_EXPERTS if balanced else k3m_moe.NUM_LOCAL,
                                              FRONT_DONE_SLOT if situ_first else 0))(
            _p(bf16, gs["w_front_local"]), _p(bf16, x), _p(f32, Fl), d1, d2, Int32(N), s)
        front_n_tile = fs_plan[0] * fs_plan[1]
        front_ctas = 2 * ((FL + 255) // 256) * ((N + front_n_tile - 1) // front_n_tile) * fs_plan[2]
    else:
        _gemm("front", N)(_p(bf16, w_front), _p(bf16, x), _p(f32, F), d1, d2, Int32(N), s)
    fp4 = cutlass.Float4E2M1FN
    if EXPERTS_V2:
        e4 = cutlass.Float8E4M3FN
        auto = EXPERTS == "auto" and N >= AUTO_MIN_N       # (the 2-CTA kernel may take the call)
        split = (SPLIT_SHARED if split_shared is None else split_shared) and EXPERTS == "v2"
        # (never beside the 2-CTA kernel: its grid barrier)
        overlap = split and split_front and SHARED_OVERLAP and GEMM_2SM and "shared" in _G2_KINDS
        assert not (balanced and BEP_ORDER == "early") or overlap, "BEP_ORDER early needs the act-wait shared GEMM"
        act_tile = 1
        if overlap:
            pl = _plan("shared", N)
            act_tile = pl[0] * pl[1]                    # rows per token tile of the shared GEMM
        if split_front:
            u8p = lambda a: make_ptr(u8, a, cute.AddressSpace.gmem, assumed_align=16)
            i32p = lambda a: make_ptr(i32, a, cute.AddressSpace.gmem, assumed_align=16)
            assert not fused or (overlap and ROUTE_ROWS == 1), "FUSED_EP needs the act-wait shared GEMM, one row per CTA"
            if situ_first:
                # the shared expert's path before the route kernel (SITU_FIRST): act from the F_loc partials, the
                # one-token-tile shared GEMM (plain PDL on the SiTU kernel), its reduce-scatter forked; the route
                # kernel below then polls the front GEMM's arrivals and computes no SiTU
                assert split and ROUTE_ROWS == 1
                from .. import k3_situ
                k3_situ.situ(Fl, ws["act"], N, FL, k_split=1 if fs_red else fs_plan[2])
                _gemm("shared1", N)(_p(bf16, w_shared_down), _p(bf16, ws["act"]), _p(bf16, shared), _null(bf16),
                                    _null(bf16), Int32(N), s)
                if fork is not None:
                    fork()
                overlap = False
            def launch_route():
                _compile_gs(("route_gs", gs["rank"], overlap, 1 if fs_red else fs_plan[2], fs_red,
                             k3m_route_gs.CARVEOUT, ROUTE_ROWS, balanced, fused,
                             FRONT_DONE_SLOT if situ_first else 0, not situ_first))(
                    _p(f32, ws["Floc"]), _p(f32, e_bias), _p(bf16, ws["act"]),
                    _p(i32, ws["cnt_g"] if balanced else ws["bcnt"]),
                    _p(u8, ws["xq"] if (balanced and not fused) else ws["bx"]),
                    _p(u8, ws["xs"] if (balanced and not fused) else ws["bsf"]), _p(i32, ws["pinfo"]),
                    _p(i32, ws["pwt"]), _p(u8, ws["bsf2"]), _p(i32, ws["btok"]), _p(bf16, latent), i32p(gs["lg"]),
                    i32p(gs["lg_mc"]), u8p(gs["qg"]), u8p(gs["qg_mc"]), u8p(gs["sg"]), u8p(gs["sg_mc"]), Int32(N),
                    Int32(off), _p(i32, ws["actc"]), Int32(act_tile), Int32(front_ctas if (fused or situ_first) else 0),
                    _p(i32, ws["emap"]), _p(i32, ws["bcnt"]), s)
            launch_route()
            def assign_bucket():
                _compile_gs(("assign", gs["rank"], BEP_ORDER == "early", ASSIGN_PARALLEL))(
                    _p(i32, ws["cnt_g"]), _p(i32, ws["owner"]), _p(i32, ws["lidx"]), _p(i32, ws["emap"]),
                    _p(i32, ws["bcnt"]), _p(i32, ws["actc"]), Int32(N), s)
                _compile_gs(("bucket", gs["rank"]))(_p(i32, ws["pinfo"]), _p(i32, ws["pwt"]), _p(i32, ws["owner"]),
                                                     _p(i32, ws["lidx"]), _p(u8, ws["xq"]), _p(u8, ws["xs"]),
                                                     _p(u8, ws["bx"]), _p(u8, ws["bsf"]), _p(i32, ws["btok"]),
                                                     Int32(N), s)
            if balanced and not fused and (BEP_ORDER != "early" or situ_first):
                assign_bucket()
        elif ROUTE_WS:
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
        if split and not situ_first:
            _gemm("shared", N, act_wait=overlap)(_p(bf16, w_shared_down), _p(bf16, ws["act"]), _p(bf16, shared),
                                                 _p(bf16, ws["actc"]) if overlap else _null(bf16), _null(bf16),
                                                 Int32(N), s)
            if balanced and not fused and BEP_ORDER == "early":
                assign_bucket()
            if fork is not None:
                fork()
        if EXPERTS in ("v2", "auto"):
            if balanced:
                ea = gs["experts_all"]
                sfx = "_blk" if k3m_moe.WBLOCKS else "_row"
                w13, w13_scale, w2, w2_scale = ea["w13" + sfx], ea["w13_scale"], ea["w2" + sfx], ea["w2_scale"]
                gemm1_alpha, gemm1_beta = ea["gemm1_alpha"], ea["gemm1_beta"]
                assert split and not auto
            _compile(("moe_a" if auto else "moe") + ("_ns" if split else "") + ("_all" if balanced else ""))(
                            _p(i32, ws["bcnt"]), _p(e4, ws["bx"]), _p(u8, ws["bsf"]),
                            _p(i32, ws["btok"]),
                            _p(i32, ws["pinfo"]), _p(i32, ws["pwt"]), _p(i32, ws["nloc"]), _p(fp4, w13, 32),
                            _p(u8, w13_scale), _p(f32, gemm1_alpha), _p(f32, gemm1_beta), _p(fp4, w2, 32),
                            _p(u8, w2_scale), _p(e4, ws["act2v"]), _p(u8, ws["a2sf"]), _p(bf16, ws["yv"]),
                            _p(i32, ws["ctl"]), _p(bf16, latent), _p(bf16, w_shared_down), _p(bf16, ws["act"]),
                            _p(bf16, shared), _p(i32, ws["emap"]), Int32(N), Int32(ws["grid"]), s)
        if EXPERTS == "v4" or auto:
            sf = cutlass.Float8E8M0FNU
            _compile("moe2")(_p(i32, ws["bcnt"]), _p(e4, ws["bx"]), _p(sf, ws["bsf2"]), _p(i32, ws["pinfo"]),
                             _p(i32, ws["pwt"]), _p(fp4, w13, 32), _p(sf, w13_scale), _p(f32, gemm1_alpha),
                             _p(f32, gemm1_beta), _p(fp4, w2, 32), _p(sf, w2_scale), _p(e4, ws["act2v"]),
                             _p(sf, ws["a2sf"]), _p(bf16, ws["yv"]), _p(i32, ws["ctl"]), _p(bf16, latent),
                             _p(i32, ws["btok"]), Int32(N), Int32(ws["grid"]), s)
        if (EXPERTS == "v4" or not k3m_moe.SHARED_PHASE) and not split:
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
    normed = latent_sum if normalized else ws["normed"]
    if not normalized:
        _compile("norm")(_p(bf16, latent_sum), _p(bf16, norm_w), _p(bf16, normed), Int32(N), s)
    _gemm("up", N)(_p(bf16, w_up), _p(bf16, normed), _p(bf16, out), _p(bf16, shared_sum), _p(bf16, prefix),
                   Int32(N), s)
    return out

