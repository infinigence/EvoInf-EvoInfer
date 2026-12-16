"""The q_a | kv_a | wk | gates projection for M <= 16 rows with the reference's exact summation order (CuTe-DSL, mma.sync).

    Y[m, n] = bf16( ((p0 + p1) + p2) + p3 ),   p_w = sum over k in [w K / 4, (w + 1) K / 4) of X[m, k] W[n, k]

Layout: W is re-laid out at setup (pack) fragment-major: for 16-row tile i and 16-k step s, lane l of a warp loads its
four A registers (rows g, g + 8 and k 2t, 2t + 1, 2t + 8, 2t + 9 of the tile; g = l >> 2, t = l & 3) as one 16-byte
vector at ((i * KS + s) * 32 + l) * 8. X is read row-major; rows >= M are zero.

CTA = 4 warps x 32 output columns (2 m16 tiles); warp w = K quarter w. Its fragments stream through an UNROLL-deep
register pipeline; the four partial tiles meet in shared memory and thread (row, column) adds them in warp order.
"""
from __future__ import annotations

import cutlass
import cutlass.cute as cute
from cutlass import BFloat16, Float32, Int32, Int64
from cutlass.cutlass_dsl import T, dsl_user_op
from cutlass._mlir.dialects import llvm

WARP = 32


@dsl_user_op
def mma_bf16_16816(a0: Int32, a1: Int32, a2: Int32, a3: Int32, b0: Int32, b1: Int32,
                   c0: Float32, c1: Float32, c2: Float32, c3: Float32, *, loc=None, ip=None):
    """mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 (A row-major 16 x 16, B col 16 x 8)."""
    res = llvm.inline_asm(llvm.StructType.get_literal([T.f32(), T.f32(), T.f32(), T.f32()]),
                          [Int32(a0).ir_value(loc=loc, ip=ip), Int32(a1).ir_value(loc=loc, ip=ip),
                           Int32(a2).ir_value(loc=loc, ip=ip), Int32(a3).ir_value(loc=loc, ip=ip),
                           Int32(b0).ir_value(loc=loc, ip=ip), Int32(b1).ir_value(loc=loc, ip=ip),
                           Float32(c0).ir_value(loc=loc, ip=ip), Float32(c1).ir_value(loc=loc, ip=ip),
                           Float32(c2).ir_value(loc=loc, ip=ip), Float32(c3).ir_value(loc=loc, ip=ip)],
                          "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {$0, $1, $2, $3}, {$4, $5, $6, $7}, "
                          "{$8, $9}, {$10, $11, $12, $13};",
                          "=f,=f,=f,=f,r,r,r,r,r,r,f,f,f,f", has_side_effects=False, is_align_stack=False,
                          asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip)
    return [Float32(llvm.extractvalue(T.f32(), res, [i], loc=loc, ip=ip)) for i in range(4)]


@dsl_user_op
def ld_nc_v4(ptr, *, loc=None, ip=None):
    """ld.global.nc.L1::no_allocate.v4.b32 (a weight fragment: read once)."""
    p = ptr.to_llvm_ptr(loc=loc, ip=ip) if hasattr(ptr, "to_llvm_ptr") else ptr
    res = llvm.inline_asm(llvm.StructType.get_literal([T.i32(), T.i32(), T.i32(), T.i32()]), [p],
                          "ld.global.nc.L1::no_allocate.v4.b32 {$0, $1, $2, $3}, [$4];", "=r,=r,=r,=r,l",
                          has_side_effects=False, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT,
                          loc=loc, ip=ip)
    return tuple(Int32(llvm.extractvalue(T.i32(), res, [i], loc=loc, ip=ip)) for i in range(4))


@dsl_user_op
def ld_b32(ptr, *, loc=None, ip=None) -> Int32:
    p = ptr.to_llvm_ptr(loc=loc, ip=ip) if hasattr(ptr, "to_llvm_ptr") else ptr
    return Int32(llvm.inline_asm(T.i32(), [p], "ld.global.b32 $0, [$1];", "=r,l", has_side_effects=False,
                                 is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip))


def pack(W):
    """W [N, K] bf16 (N % 32 == 0 after zero padding, K % 64 == 0) -> the fragment-major copy (see the docstring)."""
    import torch
    N, K = W.shape
    n_pad = (N + 31) // 32 * 32
    Wp = torch.zeros(n_pad, K, dtype=W.dtype, device=W.device)
    Wp[:N] = W
    KS = K // 16
    # [tile, kstep, row r, kk] (the two indexed modes adjacent: numpy-style advanced indexing would otherwise move the
    # indexed dimensions to the front)
    w = Wp.view(n_pad // 16, 16, KS, 16).permute(0, 2, 1, 3)
    lane = torch.arange(32, device=W.device)
    g, t = lane // 4, lane % 4
    rows = torch.stack([g, g, g + 8, g + 8, g, g, g + 8, g + 8], dim=1)            # a0 a0 a1 a1 a2 a2 a3 a3
    cols = torch.stack([2 * t, 2 * t + 1, 2 * t, 2 * t + 1, 2 * t + 8, 2 * t + 9, 2 * t + 8, 2 * t + 9], dim=1)
    frag = w[:, :, rows, cols]                                # [tile, kstep, lane, 8]
    return frag.contiguous().view(-1)


class FusedA:
    THREADS = 4 * WARP
    UNROLL = 8                       # k-steps per register stage

    def __init__(self, N: int, K: int, ld_y: int, tile_n: int, nchunk: int = 4):
        assert K % (nchunk * 16 * self.UNROLL) == 0 and tile_n in (8, 16) and nchunk in (1, 2, 4)
        self.N, self.K, self.ld_y = N, K, ld_y
        self.KS = K // 16
        # nchunk = 4: the reference's K quarters (warp w = quarter w); 1 / 2: DIAGNOSTIC forms (warps >= nchunk idle)
        self.nchunk = nchunk
        self.KQ = self.KS // nchunk                # k-steps per warp (its K chunk)
        self.n_iter = tile_n // 8
        self.ntiles = (N + 31) // 32

    @cute.jit
    def __call__(self, Wp: cute.Tensor, X: cute.Tensor, Y: cute.Tensor, M: Int32, stream):
        self.kernel(Wp, X, Y, M).launch(grid=[self.ntiles, 1, 1], block=[self.THREADS, 1, 1], stream=stream,
                                        use_pdl=True)

    @cute.jit
    def load_a(self, Wp: cute.Tensor, tile: Int32, s: Int32, lane: Int32):
        """The four A registers of 16-row tile `tile` at k-step s (16 bytes per lane)."""
        return ld_nc_v4(Wp.iterator + ((tile * self.KS + s) * WARP + lane) * 8)

    @cute.jit
    def load_b(self, X: cute.Tensor, M: Int32, nt: cutlass.Constexpr[int], s: Int32, g: Int32, t: Int32):
        """b0, b1 of the 8-row group nt at k-step s: X[8 nt + g, 16 s + 2t (+1)] and [.., 16 s + 2t + 8 (+9)]."""
        row = nt * 8 + g
        b0 = Int32(0)
        b1 = Int32(0)
        if row < M:
            base = row * self.K + s * 16 + 2 * t
            b0 = ld_b32(X.iterator + base)
            b1 = ld_b32(X.iterator + base + 8)
        return b0, b1

    @cute.kernel
    def kernel(self, Wp: cute.Tensor, X: cute.Tensor, Y: cute.Tensor, M: Int32):
        tid, _, _ = cute.arch.thread_idx()
        cta, _, _ = cute.arch.block_idx()
        lane = cute.arch.lane_idx()
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        g = lane >> 2
        t = lane & 3
        NI = self.n_iter
        U = self.UNROLL
        smem = cutlass.utils.SmemAllocator()
        # the four warps' partials: [warp][column 0..31][row 0..15]
        part = smem.allocate_tensor(Float32, cute.make_layout((4 * 32 * 16,)), byte_alignment=16)
        acc = cute.make_rmem_tensor((2 * NI * 4,), Float32)
        acc.fill(0.0)
        wk = warp if warp < self.nchunk else Int32(0)
        s0 = wk * self.KQ
        # the weights are inputs: the first stage's fragments before the PDL wait
        av = cute.make_rmem_tensor((U * 2 * 4,), Int32)
        for u in cutlass.range_constexpr(U):
            for mi in cutlass.range_constexpr(2):
                a = self.load_a(Wp, cta * 2 + mi, s0 + u, lane)
                for q in cutlass.range_constexpr(4):
                    av[(u * 2 + mi) * 4 + q] = a[q]
        cute.arch.griddepcontrol_wait()
        cute.arch.griddepcontrol_launch_dependents()
        for blk in cutlass.range(self.KQ // U):
            sb = s0 + blk * U
            bv = cute.make_rmem_tensor((U * NI * 2,), Int32)
            for u in cutlass.range_constexpr(U):
                for nt in cutlass.range_constexpr(NI):
                    b0, b1 = self.load_b(X, M, nt, sb + u, g, t)
                    bv[(u * NI + nt) * 2] = b0
                    bv[(u * NI + nt) * 2 + 1] = b1
            # the next stage's weight fragments (in flight under this stage's MMAs)
            an = cute.make_rmem_tensor((U * 2 * 4,), Int32)
            an.fill(0)
            if blk + 1 < self.KQ // U:
                for u in cutlass.range_constexpr(U):
                    for mi in cutlass.range_constexpr(2):
                        a = self.load_a(Wp, cta * 2 + mi, sb + U + u, lane)
                        for q in cutlass.range_constexpr(4):
                            an[(u * 2 + mi) * 4 + q] = a[q]
            for u in cutlass.range_constexpr(U):
                for nt in cutlass.range_constexpr(NI):
                    for mi in cutlass.range_constexpr(2):
                        o = (mi * NI + nt) * 4
                        d = mma_bf16_16816(av[(u * 2 + mi) * 4], av[(u * 2 + mi) * 4 + 1], av[(u * 2 + mi) * 4 + 2],
                                           av[(u * 2 + mi) * 4 + 3], bv[(u * NI + nt) * 2], bv[(u * NI + nt) * 2 + 1],
                                           acc[o], acc[o + 1], acc[o + 2], acc[o + 3])
                        for q in cutlass.range_constexpr(4):
                            acc[o + q] = d[q]
            for i in cutlass.range_constexpr(U * 2 * 4):
                av[i] = an[i]
        # partial tile of this warp into shared memory: D[col = 16 mi + g (+8)][row = 8 nt + 2t (+1)]
        for mi in cutlass.range_constexpr(2):
            for nt in cutlass.range_constexpr(NI):
                o = (mi * NI + nt) * 4
                c0 = mi * 16 + g
                r0 = nt * 8 + 2 * t
                part[(warp * 32 + c0) * 16 + r0] = acc[o]
                part[(warp * 32 + c0) * 16 + r0 + 1] = acc[o + 1]
                part[(warp * 32 + c0 + 8) * 16 + r0] = acc[o + 2]
                part[(warp * 32 + c0 + 8) * 16 + r0 + 1] = acc[o + 3]
        cute.arch.barrier()
        # thread (column c, rows): ((p0 + p1) + p2) + p3, bf16
        for e in cutlass.range_constexpr((32 * 16) // self.THREADS):
            idx = e * self.THREADS + tid
            c = idx % 32
            r = idx // 32
            n = cta * 32 + c
            if (r < M) & (n < self.N):
                v = part[c * 16 + r]
                if cutlass.const_expr(self.nchunk == 4):
                    v = Float32(0.0) + (((part[(0 * 32 + c) * 16 + r] + part[(1 * 32 + c) * 16 + r])
                                         + part[(2 * 32 + c) * 16 + r]) + part[(3 * 32 + c) * 16 + r])
                elif cutlass.const_expr(self.nchunk == 2):
                    v = Float32(0.0) + (part[(0 * 32 + c) * 16 + r] + part[(1 * 32 + c) * 16 + r])
                else:
                    v = Float32(0.0) + v
                Y[r * self.ld_y + n] = v.to(BFloat16)


CP_BULK_G2S = ("{ .reg .u64 g; cvta.to.global.u64 g, {$r1}; "
               "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [{$r0}], [g], {$r2}, "
               "[{$r3}], {$r4}; }")
LD_SHARED_V4 = "ld.shared.v4.b32 {{$w0}, {$w1}, {$w2}, {$w3}}, [{$r0}];"
EVICT_FIRST = 0x12F0000000000000          # L2 cache policy (CUTLASS CacheHintSm90::EVICT_FIRST): weights stream once


def pack2(W):
    """pack()'s fragments with a CTA's two 16-row tiles interleaved per k-step: [cta][kstep][tile 0/1][lane][8], so a
    warp's U consecutive k-steps of both tiles are one contiguous U KB piece (one bulk copy)."""
    N, K = W.shape
    KS = K // 16
    f = pack(W).view(-1, 2, KS, 32, 8)                        # [cta, tile, kstep, lane, 8]
    return f.permute(0, 2, 1, 3, 4).contiguous().view(-1)


class FusedA2(FusedA):
    """FusedA with the weight fragments streamed by 1-D bulk copies into a per-warp shared-memory ring (S stages of U
    k-steps, 1 KB each: both 16-row tiles of the CTA): deep memory-level parallelism (S U KB in flight per warp), the
    first stages issued before the PDL wait. The arithmetic is FusedA's, MMA for MMA."""
    U = 16                           # k-steps per stage
    S = 3                            # stages per warp

    def __init__(self, N: int, K: int, ld_y: int, tile_n: int):
        super().__init__(N, K, ld_y, tile_n, 4)
        assert self.KQ % self.U == 0
        self.NB = self.KQ // self.U  # stages per warp over its K quarter
        self.SB = self.U * 2 * WARP * 16          # bytes per stage

    @cute.kernel
    def kernel(self, Wp: cute.Tensor, X: cute.Tensor, Y: cute.Tensor, M: Int32):
        tid, _, _ = cute.arch.thread_idx()
        cta, _, _ = cute.arch.block_idx()
        lane = cute.arch.lane_idx()
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        g = lane >> 2
        t = lane & 3
        NI = self.n_iter
        U, S, NB, SB = self.U, self.S, self.NB, self.SB

        @cute.struct
        class SharedStorage:
            mbar: cute.struct.MemRange[cutlass.Int64, 4 * S]
            part: cute.struct.Align[cute.struct.MemRange[Float32, 4 * 32 * 16], 16]
            ring: cute.struct.Align[cute.struct.MemRange[Int32, 4 * S * SB // 4], 128]

        smem = cutlass.utils.SmemAllocator()
        st = smem.allocate(SharedStorage)
        mbar = st.mbar.data_ptr() + warp * S
        part = st.part.get_tensor(cute.make_layout((4 * 32 * 16,)))
        ring = st.ring.get_tensor(cute.make_layout((4 * S * SB // 4,)))
        rbase = warp * (S * SB // 4)                 # this warp's ring (Int32 words)
        # the warp's weight stream: CTA cta, k-steps [warp KQ, (warp + 1) KQ), 1 KB per k-step
        wsrc = Wp.iterator + (cta * self.KS + warp * self.KQ) * (2 * WARP * 8)
        if lane == 0:
            for s in cutlass.range_constexpr(S):
                cute.arch.mbarrier_init(mbar + s, 1)
            cute.arch.mbarrier_init_fence()
        cute.arch.sync_warp()
        # the weights are inputs: the first S stages before the PDL wait
        if lane == 0:
            for s in cutlass.range_constexpr(S):
                if s < NB:
                    cute.arch.mbarrier_arrive_and_expect_tx(mbar + s, SB)
                    cute.arch.inline_ptx(CP_BULK_G2S, read_only_args=[
                        (ring.iterator + (rbase + s * (SB // 4))).toint().to(Int32),
                        (wsrc + s * U * (2 * WARP * 8)).toint(), Int32(SB), (mbar + s).toint().to(Int32),
                        Int64(EVICT_FIRST)])
        acc = cute.make_rmem_tensor((2 * NI * 4,), Float32)
        acc.fill(0.0)
        cute.arch.griddepcontrol_wait()
        cute.arch.griddepcontrol_launch_dependents()
        s0 = warp * self.KQ
        for blk in cutlass.range(NB):
            stg = blk % S
            ph = (blk // S) & 1
            sb = s0 + blk * U
            bv = cute.make_rmem_tensor((U * NI * 2,), Int32)
            for u in cutlass.range_constexpr(U):
                for nt in cutlass.range_constexpr(NI):
                    b0, b1 = self.load_b(X, M, nt, sb + u, g, t)
                    bv[(u * NI + nt) * 2] = b0
                    bv[(u * NI + nt) * 2 + 1] = b1
            cute.arch.mbarrier_wait(mbar + stg, ph)
            for u in cutlass.range_constexpr(U):
                a = []
                for mi in cutlass.range_constexpr(2):
                    a.append(cute.arch.inline_ptx(LD_SHARED_V4, write_only_types=[Int32, Int32, Int32, Int32],
                                                  read_only_args=[(ring.iterator + (rbase + stg * (SB // 4)
                                                                   + ((u * 2 + mi) * WARP + lane) * 4)).toint().to(Int32)]))
                for nt in cutlass.range_constexpr(NI):
                    for mi in cutlass.range_constexpr(2):
                        o = (mi * NI + nt) * 4
                        d = mma_bf16_16816(a[mi][0], a[mi][1], a[mi][2], a[mi][3], bv[(u * NI + nt) * 2],
                                           bv[(u * NI + nt) * 2 + 1], acc[o], acc[o + 1], acc[o + 2], acc[o + 3])
                        for q in cutlass.range_constexpr(4):
                            acc[o + q] = d[q]
            # the stage is consumed: refill it with stage blk + S (every lane's shared reads precede the async write)
            cute.arch.sync_warp()
            if blk + S < NB:
                cute.arch.fence_view_async_shared()
                if lane == 0:
                    cute.arch.mbarrier_arrive_and_expect_tx(mbar + stg, SB)
                    cute.arch.inline_ptx(CP_BULK_G2S, read_only_args=[
                        (ring.iterator + (rbase + stg * (SB // 4))).toint().to(Int32),
                        (wsrc + (blk + S) * U * (2 * WARP * 8)).toint(), Int32(SB), (mbar + stg).toint().to(Int32),
                        Int64(EVICT_FIRST)])
        for mi in cutlass.range_constexpr(2):
            for nt in cutlass.range_constexpr(NI):
                o = (mi * NI + nt) * 4
                c0 = mi * 16 + g
                r0 = nt * 8 + 2 * t
                part[(warp * 32 + c0) * 16 + r0] = acc[o]
                part[(warp * 32 + c0) * 16 + r0 + 1] = acc[o + 1]
                part[(warp * 32 + c0 + 8) * 16 + r0] = acc[o + 2]
                part[(warp * 32 + c0 + 8) * 16 + r0 + 1] = acc[o + 3]
        cute.arch.barrier()
        for e in cutlass.range_constexpr((32 * 16) // self.THREADS):
            idx = e * self.THREADS + tid
            c = idx % 32
            r = idx // 32
            n = cta * 32 + c
            if (r < M) & (n < self.N):
                v = Float32(0.0) + (((part[(0 * 32 + c) * 16 + r] + part[(1 * 32 + c) * 16 + r])
                                     + part[(2 * 32 + c) * 16 + r]) + part[(3 * 32 + c) * 16 + r])
                Y[r * self.ld_y + n] = v.to(BFloat16)
