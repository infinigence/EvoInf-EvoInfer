"""Blocked weights (gemm2.block_weight(rows=TR)): block (tile, kb) = the TR x 64 BF16 box at (tile * KT + kb) * TR * 128
bytes; compute CTA (tile, split s) streams blocks [kb_s, kb_{s+1}) of its tile, the first `npre` before its PDL wait.
"""
from __future__ import annotations

import cutlass
import cutlass.cute as cute
from cutlass import Int32, Int64

PIECE = 65536
PF_L2 = "{ .reg .u64 g; cvta.to.global.u64 g, {$r0}; cp.async.bulk.prefetch.L2.global [g], {$r1}; }"


class WeightPrefetch:
    """grid (tiles * splits,) x 32 threads: CTA b = (tile b // S, split b % S) prefetches bytes
    [(tile KT + kb_s + npre) blk, (tile KT + kb_{s+1}) blk) of the blocked weight at `base`; lane l issues pieces
    l, l + 32, .. (64 KB each, the last one shorter: a multiple of blk)."""

    def __init__(self, tiles: int, KT: int, blk: int, kbounds, npre: int):
        self.tiles, self.KT, self.blk = int(tiles), int(KT), int(blk)
        self.kb = tuple(int(v) for v in kbounds)
        self.S = len(self.kb) - 1
        self.npre = int(npre)
        assert self.blk % 16 == 0 and PIECE % self.blk == 0 and self.kb[0] == 0 and self.kb[-1] == self.KT
        # per split: (first block past the prologue, last block) -- empty when the ring holds the whole split
        self.ranges = [(min(b0 + self.npre, b1), b1) for b0, b1 in zip(self.kb, self.kb[1:])]
        self.max_pieces = max((b1 - a) * self.blk for a, b1 in self.ranges)
        self.max_pieces = (self.max_pieces + PIECE - 1) // PIECE
        self.rounds = (self.max_pieces + 31) // 32

    @cute.jit
    def __call__(self, dummy: cute.Tensor, base: Int64, stream):
        self.kernel(base).launch(grid=[self.tiles * self.S, 1, 1], block=[32, 1, 1], stream=stream)

    @cute.kernel
    def kernel(self, base: Int64):
        tidx, _, _ = cute.arch.thread_idx()
        bid, _, _ = cute.arch.block_idx()
        tile = bid // Int32(self.S)
        split = bid - tile * Int32(self.S)
        a = Int32(self.ranges[0][0])
        b = Int32(self.ranges[0][1])
        for s in cutlass.range_constexpr(1, self.S):
            if split == Int32(s):
                a = Int32(self.ranges[s][0])
                b = Int32(self.ranges[s][1])
        start = (tile * Int32(self.KT) + a).to(Int64) * Int64(self.blk)
        nbytes = (b - a) * Int32(self.blk)
        for r in cutlass.range_constexpr(self.rounds):
            off = (tidx + Int32(32 * r)) * Int32(PIECE)
            if off < nbytes:
                n = nbytes - off
                if n > Int32(PIECE):
                    n = Int32(PIECE)
                cute.arch.inline_ptx(PF_L2, read_only_args=[base + start + off.to(Int64), n])


class RangePrefetch:

    def __init__(self, nbytes: int, G: int = 148):
        assert nbytes % PIECE == 0
        self.nbytes, self.G = int(nbytes), int(G)
        self.pieces = nbytes // PIECE
        self.rounds = (self.pieces + 32 * self.G - 1) // (32 * self.G)

    @cute.jit
    def __call__(self, dummy: cute.Tensor, base: Int64, stream):
        self.kernel(base).launch(grid=[self.G, 1, 1], block=[32, 1, 1], stream=stream)

    @cute.kernel
    def kernel(self, base: Int64):
        tidx, _, _ = cute.arch.thread_idx()
        bid, _, _ = cute.arch.block_idx()
        for r in cutlass.range_constexpr(self.rounds):
            p = (bid + Int32(self.G * r)) * Int32(32) + tidx
            if p < Int32(self.pieces):
                cute.arch.inline_ptx(PF_L2, read_only_args=[base + p.to(Int64) * Int64(PIECE), Int32(PIECE)])
