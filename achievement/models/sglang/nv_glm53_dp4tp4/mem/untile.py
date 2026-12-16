"""fixmem's fast restores (ops/fixmem.py): the operators' tile-major weight copies back to SGLang's row-major tensors.

Every copy the _fm operators keep is the same layout -- dp4_gemm2.block_weight and idx_gemm.tile_weights alike:
[tiles][K / 64][tm rows][64] BF16, each (tile, k-block) one contiguous tm x 128-byte block -- so one Triton kernel
inverts them all: ``untile(W, dst, r0)`` writes rows [r0, r0 + dst.shape[0]) of the tiled W [nt, KB, tm, 64] into the
row-major dst [n, K = 64 KB]. Each program moves a BR-row x 64-column piece: 128-byte rows, contiguous on both sides.
``kv_b_nope`` is kv_b_proj's w_kc half from w_kc's storage (a tiled transpose). The torch copies the operators'
``restore`` does are the reference (ops/fixmem.py checks every layer's fast restore against SGLang's tensors at load).
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl

BK = 64


@triton.jit
def _untile_kernel(src, dst, n, r0, K, tile_stride, TM: tl.constexpr, BR: tl.constexpr, BKC: tl.constexpr):
    pr = tl.program_id(0)
    kb = tl.program_id(1)
    r = pr * BR + tl.arange(0, BR)
    s = r + r0
    t = (s // TM).to(tl.int64)
    off = s % TM
    c = tl.arange(0, BKC)
    m = (r < n)[:, None]
    v = tl.load(src + t[:, None] * tile_stride + kb * (TM * BKC) + off[:, None] * BKC + c[None, :], mask=m)
    tl.store(dst + r[:, None].to(tl.int64) * K + kb * BKC + c[None, :], v, mask=m)


def untile(W, dst, r0=0, br=64, warps=4):
    """Rows [r0, r0 + n) of the tiled copy W [nt, KB, tm, 64] into dst [n, K] (row-major, contiguous rows)."""
    nt, kb, tm, bk = W.shape
    n, K = dst.shape
    assert bk == BK and K == kb * BK and W.stride()[1:] == (tm * BK, BK, 1) and dst.stride() == (K, 1), \
        (tuple(W.shape), W.stride(), tuple(dst.shape), dst.stride())
    assert r0 + n <= nt * tm and W.dtype == dst.dtype
    _untile_kernel[(triton.cdiv(n, br), kb)](W, dst, n, r0, K, W.stride(0), TM=tm, BR=br, BKC=BK, num_warps=warps)


@triton.jit
def _kvb_nope_kernel(kc, kvb, NOPE: tl.constexpr, KL: tl.constexpr, ROWS: tl.constexpr, B: tl.constexpr):
    h = tl.program_id(0).to(tl.int64)
    cb = tl.program_id(1)
    nb = tl.program_id(2)
    c = cb * B + tl.arange(0, B)
    nn = nb * B + tl.arange(0, B)
    v = tl.load(kc + h * (KL * NOPE) + c[:, None] * NOPE + nn[None, :])             # kc[h, c, n]
    tl.store(kvb + h * (ROWS * KL) + nn[:, None] * KL + c[None, :], tl.trans(v))   # kv_b[h, n, c]


def kv_b_nope(kc, kvb, block=64):
    """kv_b_proj's nope rows from w_kc's storage: kvb [LH, N + V, KL][:, :N] = kc [LH, KL, N] transposed per head."""
    lh, kl, nope = kc.shape
    rows = kvb.shape[1]
    assert kc.is_contiguous() and kvb.is_contiguous() and kvb.shape == (lh, rows, kl) and nope % block == 0
    _kvb_nope_kernel[(lh, kl // block, nope // block)](kc, kvb, NOPE=nope, KL=kl, ROWS=rows, B=block, num_warps=4)
