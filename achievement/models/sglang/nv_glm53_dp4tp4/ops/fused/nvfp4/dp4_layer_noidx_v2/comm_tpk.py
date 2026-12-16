"""Tensor-parallel o_proj split over the heads (its K) for the mid widths, within groups of G ranks (G = 4: all of
them; G = 2: the pairs {0, 1} and {2, 3}), every cross-rank hop Lamport (data as flag, buffers all -0.0 at rest, -0.0
sent as +0.0). Rank r = g0 + l of group g0 .. g0 + G - 1 owns K slice l of the o_proj: columns [KG l, KG l + KG) of
o_in and of the weight, KG = 16384 / G (64 / G heads):

    OinA2AL   grid (G M,) x 256, CTA b = (j, m) = (b // M, b % M), after griddepcontrol.wait (W_vc's o_in is
              complete): slice j of this rank's o_in row m (KG BF16) stored into row l M + m of rank g0 + j's GOK (a
              peer store; the own slice a local one); then the CTA polls local GOK row j M + m (rank g0 + j's row m)
              until no -0.0 is left. Per rank (G - 1) M x 32 / G KB of NVLink ingress (the N-split's multicast:
              4 M x 32 KB).
    o_proj K  (kernel.py) dp4_gemm2.Gemm2 red mode: Y32K [G M, 6144] += GOK [G M, KG] @ W_o[:, KG l : KG l + KG]^T,
              FP32 split-K by bulk reductions (zero at rest): this rank's partial of every row of its group
    KSeamL    grid (G M,) x 256, CTA b = (o, m), after griddepcontrol.wait (Y32K complete): Y32K row b rounded to BF16
              and stored into slot (l, m) of rank g0 + o's RK (the reduce-scatter's push); Y32K row b re-zeroed, GOK
              row b re-armed (the GEMM that read it has completed). CTAs b < M then poll local RK slots (s, b),
              s = 0 .. G - 1, sum them in rank order (FP32; one BF16 rounding: the o_proj output of own row b), re-arm
              them, and run comm9.SeamGatherL's arithmetic on row b: res_mid, x multicast into row r M + b of every
              rank's GL (all four ranks), the poll of GL rows s M + b. The MoE and the reduce-scatter after it are the
              DP path's (comm9).

Rounding: G BF16 partials (each the FP32 sum over a 1 / G of K) summed in FP32 and rounded once -- the DP path's
o_proj adds three BF16 partials by .bf16 bulk reductions.

Re-arm order (no fences): rank s writes GOK of rank r in call k + 1 only after its reduce-scatter of call k observed
rank r's push, sent by rank r after its KSeamL of call k (the GOK re-arm) completed; rank s writes RK of rank r in
call k + 1's KSeamL only after its OinA2AL of call k + 1 observed rank r's o_in slice of call k + 1, sent after rank
r's KSeamL of call k (the RK re-arm) completed -- kernel boundaries in both cases.
"""
from __future__ import annotations

import cutlass
import cutlass.cute as cute
from cutlass import BFloat16, Float32, Int32, Int64

from .call_phase import phase_offsets
from .comm import HID, THREADS, VPT, WARPS, _fake, _row_sumsq, ld_v4, mc_st_v4, pack_bf16x2, st_v4, unpack_bf16x2
from .comm6 import ld_v4_sys, poll_load, unzero2
from .comm_tp import OIN, SENT2, _poll, ld_v4_f32


def kg(G):
    return OIN // G                          # o_in / weight columns per rank of a group of G


@cute.jit
def _pick(r: Int32, a0: Int64, a1: Int64, a2: Int64, a3: Int64):
    v = a0
    if r == Int32(1):
        v = a1
    if r == Int32(2):
        v = a2
    if r == Int32(3):
        v = a3
    return v


class OinA2AL:
    def __init__(self, G: int):
        assert G in (2, 4)
        self.G = G

    @cute.jit
    def __call__(self, oin: cute.Tensor, g0: Int64, g1: Int64, g2: Int64, g3: Int64, rank: Int32, rows: Int32,
                 stream):
        self.kernel(oin, g0, g1, g2, g3, rank, rows).launch(
            grid=[self.G * rows, 1, 1], block=[THREADS, 1, 1], stream=stream, use_pdl=True)

    @cute.kernel
    def kernel(self, oin: cute.Tensor, g0: Int64, g1: Int64, g2: Int64, g3: Int64, rank: Int32, rows: Int32):
        G = self.G
        KG = kg(G)
        NV = KG // 8 // THREADS
        t, _, _ = cute.arch.thread_idx()
        b, _, _ = cute.arch.block_idx()
        j = b // rows
        m = b - j * rows
        lr = rank % Int32(G)
        gb = rank - lr
        dst = _pick(gb + j, g0, g1, g2, g3) + (((lr * rows + m) * Int32(KG)) * Int32(2)).to(Int64)
        loc = _pick(rank, g0, g1, g2, g3)
        cute.arch.griddepcontrol_wait()
        cute.arch.griddepcontrol_launch_dependents()
        src = oin.iterator.toint() + ((m * Int32(OIN) + j * Int32(KG)) * Int32(2)).to(Int64)
        ov = [ld_v4(src + ((t + Int32(THREADS * i)) * Int32(16)).to(Int64)) for i in range(NV)]
        for i in cutlass.range_constexpr(NV):
            st_v4(dst + ((t + Int32(THREADS * i)) * Int32(16)).to(Int64), unzero2(ov[i][0]), unzero2(ov[i][1]),
                  unzero2(ov[i][2]), unzero2(ov[i][3]))
        base = loc + (((j * rows + m) * Int32(KG)) * Int32(2)).to(Int64)
        _poll([base + ((t + Int32(THREADS * i)) * Int32(16)).to(Int64) for i in range(NV)])


class KSeamL:
    def __init__(self, G: int, kmax: int, xl: bool = False):
        assert G in (2, 4)
        self.G = G
        self.kmax = kmax                    # RK's slots per source (the largest M of the path)
        # xl: the own rows' x also into the local XL (the MoE's early router input: MoeKernel(early_rt)), each row CTA
        # counting itself on CNTX (release) once its row is stored
        self.xl = xl

    @cute.jit
    def __call__(self, y32: cute.Tensor, resid: cute.Tensor, w: cute.Tensor, res_mid: cute.Tensor, gok_loc: Int64,
                 k0: Int64, k1: Int64, k2: Int64, k3: Int64, g_mc: Int64, g_loc: Int64, rank: Int32, eps: Float32,
                 rows: Int32, xl: Int64, cntx: Int64, phase_ptr: Int64, stream):
        self.kernel(y32, resid, w, res_mid, gok_loc, k0, k1, k2, k3, g_mc, g_loc, rank, eps, rows, xl, cntx, phase_ptr).launch(
            grid=[self.G * rows, 1, 1], block=[THREADS, 1, 1], stream=stream, use_pdl=True)

    @cute.kernel
    def kernel(self, y32: cute.Tensor, resid: cute.Tensor, w: cute.Tensor, res_mid: cute.Tensor, gok_loc: Int64,
               k0: Int64, k1: Int64, k2: Int64, k3: Int64, g_mc: Int64, g_loc: Int64, rank: Int32, eps: Float32,
               rows: Int32, xl: Int64, cntx: Int64, phase_ptr: Int64):
        G = self.G
        KG = kg(G)
        NV = KG // 8 // THREADS
        t, _, _ = cute.arch.thread_idx()
        b, _, _ = cute.arch.block_idx()
        smem = cutlass.utils.SmemAllocator()
        red = smem.allocate_tensor(Float32, cute.make_layout((WARPS,)), byte_alignment=16)
        o = b // rows
        m = b - o * rows
        lr = rank % Int32(G)
        gb = rank - lr
        dst = _pick(gb + o, k0, k1, k2, k3) + ((lr * Int32(self.kmax) + m) * Int32(HID * 2)).to(Int64)
        cute.arch.griddepcontrol_wait()
        go, xo, co, _ = phase_offsets(phase_ptr)
        g_mc = g_mc + go
        g_loc = g_loc + go
        xl = xl + xo
        cntx = cntx + co
        cute.arch.griddepcontrol_launch_dependents()
        # the push: this rank's partial of row b (rank g0 + o's row m) into slot (l, m) of that rank's RK
        ya = y32.iterator.toint() + ((b * Int32(HID)) * Int32(4)).to(Int64)
        z = Int32(0)
        fs = []
        for i in cutlass.range_constexpr(VPT):
            a = ya + ((t + Int32(THREADS * i)) * Int32(32)).to(Int64)
            fs.append((ld_v4_f32(a), ld_v4_f32(a + Int64(16))))
        for i in cutlass.range_constexpr(VPT):
            f0, f1 = fs[i]
            st_v4(dst + ((t + Int32(THREADS * i)) * Int32(16)).to(Int64), unzero2(pack_bf16x2(f0[0], f0[1])),
                  unzero2(pack_bf16x2(f0[2], f0[3])), unzero2(pack_bf16x2(f1[0], f1[1])),
                  unzero2(pack_bf16x2(f1[2], f1[3])))
        for i in cutlass.range_constexpr(VPT):
            a = ya + ((t + Int32(THREADS * i)) * Int32(32)).to(Int64)
            st_v4(a, z, z, z, z)
            st_v4(a + Int64(16), z, z, z, z)
        # GOK row b back to -0.0: the GEMM that read it has completed (this grid's PDL wait)
        sw = Int32(SENT2)
        gk = gok_loc + ((b * Int32(KG)) * Int32(2)).to(Int64)
        for i in cutlass.range_constexpr(NV):
            st_v4(gk + ((t + Int32(THREADS * i)) * Int32(16)).to(Int64), sw, sw, sw, sw)
        if b < rows:
            # own row b: the G partials summed in rank order, the post-attention seam, the gather
            wb = w.iterator.toint()
            wv = [ld_v4(wb + ((t + Int32(THREADS * i)) * Int32(16)).to(Int64)) for i in range(VPT)]
            rowb = (b * Int32(HID * 2)).to(Int64)
            rb = resid.iterator.toint() + rowb
            rv = [ld_v4(rb + ((t + Int32(THREADS * i)) * Int32(16)).to(Int64)) for i in range(VPT)]
            own = _pick(rank, k0, k1, k2, k3)
            addrs = []
            for s in cutlass.range_constexpr(G):
                base = own + ((Int32(s * self.kmax) + b) * Int32(HID * 2)).to(Int64)
                for i in cutlass.range_constexpr(VPT):
                    addrs.append(base + ((t + Int32(THREADS * i)) * Int32(16)).to(Int64))
            qs = poll_load(addrs)
            sums = [[Float32(0.0)] * 8 for _ in range(VPT)]
            for s in cutlass.range_constexpr(G):
                for i in cutlass.range_constexpr(VPT):
                    q = qs[s * VPT + i]
                    for e in cutlass.range_constexpr(4):
                        lo, hi = unpack_bf16x2(q[e])
                        sums[i][2 * e] = sums[i][2 * e] + lo
                        sums[i][2 * e + 1] = sums[i][2 * e + 1] + hi
            for a in addrs:
                st_v4(a, sw, sw, sw, sw)
            h = []
            for i in cutlass.range_constexpr(VPT):
                for e in cutlass.range_constexpr(4):
                    ya0, ya1 = unpack_bf16x2(pack_bf16x2(sums[i][2 * e], sums[i][2 * e + 1]))
                    r0, r1 = unpack_bf16x2(rv[i][e])
                    h.append(ya0 + r0)
                    h.append(ya1 + r1)
            mb = res_mid.iterator.toint() + rowb
            for i in cutlass.range_constexpr(VPT):
                st_v4(mb + ((t + Int32(THREADS * i)) * Int32(16)).to(Int64),
                      pack_bf16x2(h[8 * i], h[8 * i + 1]), pack_bf16x2(h[8 * i + 2], h[8 * i + 3]),
                      pack_bf16x2(h[8 * i + 4], h[8 * i + 5]), pack_bf16x2(h[8 * i + 6], h[8 * i + 7]))
            tot = _row_sumsq(h, red, t)
            rstd = cute.math.rsqrt(tot / Float32(HID) + eps)
            gm = g_mc + ((rank * rows + b) * Int32(HID * 2)).to(Int64)
            xb = xl + (b * Int32(HID * 2)).to(Int64)
            for i in cutlass.range_constexpr(VPT):
                y = []
                for e in cutlass.range_constexpr(4):
                    w0, w1 = unpack_bf16x2(wv[i][e])
                    y.append(unzero2(pack_bf16x2((h[8 * i + 2 * e] * rstd) * w0,
                                                 (h[8 * i + 2 * e + 1] * rstd) * w1)))
                mc_st_v4(gm + ((t + Int32(THREADS * i)) * Int32(16)).to(Int64), y[0], y[1], y[2], y[3])
                if cutlass.const_expr(self.xl):
                    st_v4(xb + ((t + Int32(THREADS * i)) * Int32(16)).to(Int64), y[0], y[1], y[2], y[3])
            if cutlass.const_expr(self.xl):
                cute.arch.barrier()                  # every thread's XL stores of the row issued
                if t == 0:
                    cute.arch.inline_ptx("red.release.gpu.global.add.s32 [{$r0}], {$r1};", read_only_args=[cntx, Int32(1)])
            gaddrs = []
            for r in cutlass.range_constexpr(4):
                base = g_loc + ((Int32(r) * rows + b) * Int32(HID * 2)).to(Int64)
                for i in cutlass.range_constexpr(VPT):
                    gaddrs.append(base + ((t + Int32(THREADS * i)) * Int32(16)).to(Int64))
            _poll(gaddrs)


def compile_oin_a2a(G: int):
    stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
    return cute.compile(OinA2AL(G), _fake(BFloat16), Int64(0), Int64(0), Int64(0), Int64(0), Int32(0), Int32(1),
                        stream, options='--enable-tvm-ffi')


def compile_kseam(G: int, kmax: int, xl: bool = False):
    stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
    return cute.compile(KSeamL(G, kmax, xl), _fake(Float32), _fake(BFloat16), _fake(BFloat16), _fake(BFloat16), Int64(0),
                        Int64(0), Int64(0), Int64(0), Int64(0), Int64(0), Int64(0), Int32(0), Float32(1e-5), Int32(1),
                        Int64(0), Int64(0), Int64(0), stream, options='--enable-tvm-ffi')
