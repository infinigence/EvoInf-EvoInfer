"""run_out's LSE combine fed by 1-D bulk copies (CuTe DSL): recv [8, rows, 12, 514] -> comb [rows, 12, 512] BF16,
the same arithmetic as elem_cute.Combine (SGLang's _dcp_lse_combine_kernel: NaN / +inf LSE -> -inf, weights
exp(lse - max), acc / sum), in the same order -- only the loads differ.

A unit is (row t, head quad q): the 8 peers' records of heads 4q .. 4q + 3 are one 4112-byte run each, 16-byte
aligned (record (p, t, h) starts at (p pstride + 12 t + h) 1028 bytes, pstride a multiple of 4, a row of 12 records is 12336 = 16 * 771
bytes and 4 records 4112 = 16 * 257), so a unit is 8 bulk copies into one 32896-byte shared-memory stage.  The
grid is persistent: CTA c takes units c, c + G, ...; lane 0 of the producer warp keeps ``stages`` units in flight
(one mbarrier per stage counts their bytes), four consumer warps per head of the unit: lane j of
warp part c owns the BF16 pairs (words) 64 c + j + 32 k (k < 2) of every record (conflict-free word loads), then
writes them as 32-bit stores (a warp covers 128 contiguous bytes of comb per instruction).  The old kernel's 64 word loads per lane through L1 are
gone: one thread issues the whole CTA's memory traffic."""

from __future__ import annotations

import math

import cuda.bindings.driver as cuda

import cutlass
import cutlass.cute as cute
import cutlass.utils as utils
from cutlass import Float32, Int32
from cutlass.cute.nvgpu import cpasync

from . import trace_cute

LOG2_E = 1.4426950408889634
PEERS, HEADS = 8, 12
REC_W = 264
ROW_W = HEADS * REC_W          # 3084 words: one (peer, row) of the receive buffer
QUAD_W = 4 * REC_W             # 1028 words = 4112 bytes: one peer's part of a unit
UNIT_W = PEERS * QUAD_W        # 8224 words = 32896 bytes


@cute.jit
def _bf16x2_to_f32(w):
    """The two BF16 of a word as FP32 (exact: a BF16 is the top half of its FP32)."""
    lo = cute.arch.inline_ptx("shl.b32 {$w0}, {$r0}, 16;", write_only_types=[Float32], read_only_args=[w])
    hi = cute.arch.inline_ptx("and.b32 {$w0}, {$r0}, 0xffff0000;", write_only_types=[Float32], read_only_args=[w])
    return lo, hi


@cute.jit
def _f32x2_to_bf16x2(lo, hi):
    """RNE BF16 of two FP32 packed into one word, ``lo`` in the low half."""
    return cute.arch.inline_ptx("cvt.rn.bf16x2.f32 {$w0}, {$r1}, {$r0};", write_only_types=[Int32],
                                read_only_args=[lo, hi])


class CombineT:
    # consumer warps 0 .. 15: warp c combines head 4q + c // 4 of the unit, words 64 (c % 4) .. 64 (c % 4) + 63
    consumer_warps = 16
    producer_warp = 16
    threads = 17 * 32

    def __init__(self, stages: int = 4, ctas: int = 148, use_pdl: bool = True, trace=(0, 0), pull: bool = False):
        self.stages = stages
        self.ctas = ctas
        self.use_pdl = use_pdl
        self.trace = trace
        # pull: peer p's records come straight from its own packed send buffer [8, rows, 12, 514] (``mPeers[p]``,
        # its address in this process), chunk ``rank``: the DCP exchange and the combine in one pass, every
        # 4112-byte run one NVLink bulk read (``mRecv`` / ``pstride`` unused)
        self.pull = pull

    @cute.jit
    def _ev(self, ev: cutlass.Constexpr):
        if cutlass.const_expr(self.trace[0] != 0):
            bx, _, _ = cute.arch.block_idx()
            trace_cute.event(self.trace[0], self.trace[1], ev, bx)

    @cute.jit
    def __call__(self, mRecv: cute.Tensor, mOut: cute.Tensor, rows: Int32, pstride: Int32, mPeers: cute.Tensor,
                 rank: Int32, stream: cuda.CUstream):
        """mRecv: the receive buffer as flat 32-bit words (peer stride ``pstride`` records: 12 rows packed); mOut:
        comb as flat 32-bit words (BF16 pairs)."""

        @cute.struct
        class SharedStorage:
            full: cute.struct.MemRange[cutlass.Int64, self.stages]
            empty: cute.struct.MemRange[cutlass.Int64, self.stages]

        grid = cutlass.min(Int32(self.ctas), rows * 3)
        self.kernel(mRecv, mOut, rows, pstride, mPeers, rank, SharedStorage).launch(
            grid=(grid, 1, 1), block=(self.threads, 1, 1), stream=stream, use_pdl=self.use_pdl)

    @cute.kernel
    def kernel(self, mRecv: cute.Tensor, mOut: cute.Tensor, rows: Int32, pstride: Int32, mPeers: cute.Tensor,
               rank: Int32, SharedStorage: cutlass.Constexpr):
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        tidx, _, _ = cute.arch.thread_idx()
        bx, _, _ = cute.arch.block_idx()
        gx, _, _ = cute.arch.grid_dim()
        lane = tidx % 32
        n_units = rows * 3

        smem = utils.SmemAllocator()
        storage = smem.allocate(SharedStorage)
        sBuf = smem.allocate_tensor(element_type=Int32, layout=cute.make_layout(self.stages * UNIT_W),
                                    byte_alignment=128)
        full = storage.full.data_ptr()
        empty = storage.empty.data_ptr()
        # full[s]: the producer's arrive + the unit's bytes; empty[s]: one arrive per consumer warp
        if tidx == 0:
            for s in cutlass.range_constexpr(self.stages):
                cute.arch.mbarrier_init(full + s, 1)
                cute.arch.mbarrier_init(empty + s, self.consumer_warps)
        cute.arch.mbarrier_init_fence()
        cute.arch.barrier()
        if tidx == 0:
            self._ev(0)
        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()
            cute.arch.griddepcontrol_launch_dependents()
        if tidx == 0:
            self._ev(1)

        if warp == self.producer_warp:
            if lane == 0:
                atom = cute.make_copy_atom(cpasync.CopyBulkG2SOp(), Int32, num_bits_per_copy=QUAD_W * 32)
                peers = []
                if cutlass.const_expr(self.pull):
                    for p in cutlass.range_constexpr(PEERS):
                        peers.append(cutlass.Int64(mPeers[p]))
                i = Int32(0)
                u = bx
                while u < n_units:
                    t = u // 3
                    q = u - 3 * t
                    s = i % self.stages
                    k = i // self.stages
                    # use k of stage s waits for the consumers' release of use k - 1 (passes at once for k = 0)
                    cute.arch.mbarrier_wait(empty + s, (k & 1) ^ 1)
                    cute.arch.mbarrier_arrive_and_expect_tx(full + s, UNIT_W * 4)
                    for p in cutlass.range_constexpr(PEERS):
                        if cutlass.const_expr(self.pull):
                            rec = cutlass.Int64(rank * rows * HEADS + t * HEADS + q * 4)
                            sptr = cute.make_ptr(Int32, peers[p] + rec * (REC_W * 4), cute.AddressSpace.gmem,
                                                 assumed_align=16)
                            src = cute.make_tensor(sptr, cute.make_layout(QUAD_W))
                        else:
                            src = cute.make_tensor(mRecv.iterator + (p * pstride * REC_W + t * ROW_W + q * QUAD_W),
                                                   cute.make_layout(QUAD_W))
                        dst = cute.make_tensor(sBuf.iterator + (s * UNIT_W + p * QUAD_W), cute.make_layout(QUAD_W))
                        cute.copy(atom, src, dst, mbar_ptr=full + s)
                    i = i + 1
                    u = u + gx
        else:
            neg_inf = Float32(-math.inf)
            sF = cute.make_tensor(cute.recast_ptr(sBuf.iterator, dtype=Float32), sBuf.layout)
            i = Int32(0)
            u = bx
            while u < n_units:
                t = u // 3
                q = u - 3 * t
                hq = warp // 4
                part = warp - 4 * hq
                h = 4 * q + hq
                s = i % self.stages
                cute.arch.mbarrier_wait(full + s, (i // self.stages) & 1)
                base = s * UNIT_W + hq * REC_W
                lse = cute.make_rmem_tensor(cute.make_layout(PEERS), Float32)
                for p in cutlass.range_constexpr(PEERS):
                    lse[p] = sF[base + p * QUAD_W + 256]
                m = neg_inf
                for p in cutlass.range_constexpr(PEERS):
                    x = lse[p]
                    if cute.math.isnan(x) or x == Float32(math.inf):
                        x = neg_inf
                    lse[p] = x
                    m = cute.arch.fmax(m, x)
                if m == neg_inf:
                    m = Float32(0.0)
                wsum = Float32(0.0)
                for p in cutlass.range_constexpr(PEERS):
                    lse[p] = cute.math.exp2((lse[p] - m) * Float32(LOG2_E), fastmath=True)
                    wsum = wsum + lse[p]
                wofs = 64 * part + lane
                obase = (t * HEADS + h) * 256 + wofs
                for kk in cutlass.range_constexpr(2):
                    a0 = Float32(0.0)
                    a1 = Float32(0.0)
                    for p in cutlass.range_constexpr(PEERS):
                        lo, hi = _bf16x2_to_f32(sBuf[base + p * QUAD_W + wofs + 32 * kk])
                        a0 = a0 + lse[p] * lo
                        a1 = a1 + lse[p] * hi
                    mOut[obase + 32 * kk] = _f32x2_to_bf16x2(a0 / wsum, a1 / wsum)
                # every lane's shared-memory reads of the stage are done before the release
                cute.arch.sync_warp()
                if lane == 0:
                    cute.arch.mbarrier_arrive(empty + s)
                i = i + 1
                u = u + gx
        if tidx == 0:
            self._ev(3)
