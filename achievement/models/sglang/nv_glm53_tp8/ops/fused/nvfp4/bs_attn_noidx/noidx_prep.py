"""One-time weight preparation (prepare(), untimed): Q-B and the absorption matrix w_kc folded into one projection.

    FoldQK   W_qk [H * 576, 2048] BF16, row h * 576 + c:
                 c <  512   sum_d w_kc[h, d, c] * q_b[h * 256 + d, :]     (FP32 accumulate over the 192 nope dims,
                                                                             one rounding to BF16)
                 c >= 512   q_b[h * 256 + 192 + (c - 512), :]              (the head's rope rows, copied)
             so ql @ W_qk^T is the absorbed query (512) | the query rope (64) of every head, in q8's [M, H, 576] column
             order: gemm_qk replaces gemm_qb + gemm_kc (one PDL hop and one weight stream fewer on the critical path;
             the absorption of W_UK into W_UQ of DeepSeek-V2 MLA, as vLLM's VLLM_MLA_PERFORM_MATRIX_ABSORPTION did).
             With `qn` (the q_a RMSNorm weight) every column k is also scaled by qn[k] (in the same FP32 product, one
             rounding): rmsnorm(x) @ W_qk^T = rq * (x @ W_qk'^T), rq = rsqrt(mean(x^2) + eps) a per-row scalar, so the
             projection reads the raw latent x and applies rq in its epilogue (LatentNorms' q half folded away).
"""
from __future__ import annotations

import cutlass
import cutlass.cute as cute
from cutlass import BFloat16, Float32, Int32


class FoldQK:
    def __init__(self, H: int = 8, head: int = 256, nope: int = 192, latent: int = 512, rope: int = 64,
                 K: int = 2048, qnorm: bool = False):
        assert head == nope + rope and K % 256 == 0
        self.H, self.head, self.nope, self.latent, self.rope, self.K = H, head, nope, latent, rope, K
        self.row = latent + rope                       # 576 output rows per head
        self.qnorm = qnorm

    @cute.jit
    def __call__(self, qb: cute.Tensor, kc: cute.Tensor, qn: cute.Tensor, out: cute.Tensor, stream):
        """qb: q_b.weight [H * 256, K] BF16 flat; kc: w_kc stored [H, 512, 192] (d contiguous) flat; qn: q_norm [K]
        (read only with qnorm); out: W_qk flat."""
        self.kernel(qb, kc, qn, out).launch(grid=[self.K // 256, self.row, self.H], block=[256, 1, 1], stream=stream)

    @cute.kernel
    def kernel(self, qb: cute.Tensor, kc: cute.Tensor, qn: cute.Tensor, out: cute.Tensor):
        t, _, _ = cute.arch.thread_idx()
        kb, c, h = cute.arch.block_idx()
        k = kb * 256 + t
        dst = (h * self.row + c) * self.K + k
        acc = Float32(0.0)
        if c < self.latent:
            wrow = (h * self.latent + c) * self.nope
            qrow = h * self.head
            for d in cutlass.range(self.nope, unroll=4):
                acc = acc + kc[wrow + d].to(Float32) * qb[(qrow + d) * self.K + k].to(Float32)
        else:
            acc = qb[(h * self.head + self.nope + (c - self.latent)) * self.K + k].to(Float32)
        if cutlass.const_expr(self.qnorm):
            acc = acc * qn[k].to(Float32)
        out[dst] = acc.to(BFloat16)
