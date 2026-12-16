"""The sparse MLA of one verify row in BF16 (FlashMLA's numerics): warp-specialized tcgen05 pipeline over the row's
selected slots. Derived from dp4_attn.AttnRow (the FP8 version: FP8 Q, a static-scale FP8 shadow K / V and FP8 P put
the attention ~4 % (rel L2) off SGLang's FlashMLA, which the layer's NVFP4 MoE amplifies past the layer checks).

    AttnRow16 grid (ns, M): CTA (s, m) owns stages [s T / ns, (s + 1) T / ns) of row m's T = 2048 / 32 selection stages
              (32 keys each) and all 64 heads of the row (query q = head q). Inputs per call:
                qy      BF16 [M, 64, 576]: q_abs = q_nope W_kc (512) | rope(q_pe) (64)   (the kc GEMM's output)
                shadow  [slots, 1024] BF16: the selected keys' latent dequantized, bf16(e4m3 x tile scale) (KVPrep /
                        LatentNorms) -- FlashMLA's dequantization
                kv      the pool [slots, 656]: the RoPE part (BF16, bytes 528 .. 655) is read in place
                sel     int32 [M, 2048] physical slots, -1 = padding (masked, anywhere in the row)

Every operand BF16, FP32 accumulation (kind::f16): S = q . k (one TMEM accumulator: 8 latent blocks + the rope block),
P = 2^((S - m_ref) c2) rounded to BF16 (c2 = softmax scale log2 e, m_ref the lazy max), O = sum P V / sum P (the sum of
the FP32 P). The same roundings as FlashMLA's sparse FP8 decode: BF16 q, k = bf16(k8 s_t), BF16 P.

Warps (416 threads), FA4-style role split (one 16-query TMEM quadrant qd per softmax / correction warp):
    0 .. 3    softmax: warp qd, lane l: query qq = 16 qd + l // 4 + 8 (l % 2), the stage's 16 keys of parity
              kp = (l // 2) % 2 (16x64b x16 TMEM loads); the row max is one lane-pair shuffle
    4 .. 7    correction: warp 4 + qd rescales O^T lanes 32 qd .. + 31 (all 4 latent tiles) for the 16-query chunks
              whose max moved (exact: skipped when no max moved); with the softmax warps: Q setup and the epilogue
    8 .. 11   producers: cp.async (16 B, 8 threads per 128-byte key line) of 32-key stages into a 3-deep ring;
              completion tracked asynchronously (cp.async.mbarrier.arrive.noinc on the stage's full barrier)
    12        MMA: S(j) (M = 64 queries, N = 32 keys) into 4 TMEM buffers, running ahead of the softmax; PV(j) (O^T +=
              V^T P^T, M = 128 latent, N = 64 queries) is issued by correction warp 4 (two issuing threads, own commits)
K stage: byte (key k, element x) at block x // 64 (4 KB; blocks 0 .. 7 the BF16 latent, block 8 the BF16 rope), row k
(128 B), chunk (x % 64) // 8 swizzled by k % 8 (SW128) -- the K-major B operand of S and, viewed MN-major (LBO = one
block: the two 64-element halves of a 128-row latent tile), the A operand V^T of PV. Q: 64 rows x 1152 B (9 blocks of
64 x 128 B), the K-major A operand of S. P^T: 64 query rows x 128 B (SW128), stage parity par in bytes [64 par, 64 par +
64): the K-major B operand of PV (32 BF16 keys per stage).

Output: ns == 1: out [M, 64, 512] BF16 = O directly. ns > 1: partial [M, ns, 64, 512] BF16 (unnormalized sum P V) and
stats [M, ns, 64, 2] = (max logit, sum P); the last-arriving CTA of the row (acq_rel counter, re-armed to 0) merges:
out = sum_c w_c part_c / sum_c w_c l_c, w_c = exp(m_c - M).
"""
from __future__ import annotations

import os

import cutlass
import cutlass.cute as cute
from cutlass import BFloat16, Float32, Int32, Int64
from cutlass.cute.nvgpu import tcgen05

KEYS = 32                                       # keys per stage
NST = 4
NSB = 4                                         # S buffers (TMEM 4 x 32 + O^T 256 = 384 columns)
NPS = 2
                                                # 4th ring stage's 36 KB come out of the second P buffer + c2s)
TAU = 3.0                                       # lazy rescale headroom (log2 units): P' = 2^((s - m_ref) c2) <= 2^TAU
TOPK = 2048
HEADS = 64
LAT = 512
QW = 576                                        # qy row per head: 512 q_abs + 64 rope (BF16)
SH_ROW = 1024                                   # shadow row bytes: 512 BF16
KV_ROW = 656                                    # pool row bytes; the rope at 528
ROPE_OFF = 528
BLOCKS = 9                                      # 8 latent blocks + 1 rope block of 64 BF16
BLK = KEYS * 128                                # 4 KB: one 128-byte column block of a stage
KBUF = BLOCKS * BLK                             # 36 KB: one stage
QBLOCK = HEADS * 128                            # 8 KB: one column block of the Q tile
SMW, CRW, PRW = 0, 4, 8                         # first softmax / correction / producer warp
NPROD = 4                                       # producer warps
MMAW = PRW + NPROD                              # the MMA warp
NEG_BIG = -3.0e38
LOG2E = 1.4426950408889634
FENCE_BEFORE = "tcgen05.fence::before_thread_sync;"
FENCE_AFTER = "tcgen05.fence::after_thread_sync;"
DESC_HI = 0x40004040                            # smem descriptor bits 32..63: SBO 1024 B, version 1, SWIZZLE_128B
LBO_K = 0x10000                                 # K-major descriptors: LBO field 1
LBO_V = (BLK // 16) << 16                       # the MN-major V^T descriptor: LBO = one column block (64 elements)
UMMA = ("{\n.reg .pred p;\n.reg .b64 da, db;\n"
        "mov.b64 da, {{$r1}, %s};\nmov.b64 db, {{$r2}, %s};\n"
        "setp.ne.b32 p, {$r3}, 0;\n"
        "tcgen05.mma.cta_group::1.kind::%s [{$r0}], da, db, %s, p;\n}")
EX2_FTZ = "ex2.approx.ftz.f32 {$w0}, {$r0};"
PACK_BF16X2 = "cvt.rn.bf16x2.f32 {$w0}, {$r1}, {$r0};"
UNPACK_BF16X2 = "{\n.reg .b32 l, h;\nshl.b32 l, {$r0}, 16;\nand.b32 h, {$r0}, 0xFFFF0000;\nmov.b32 {$w0}, l;\nmov.b32 {$w1}, h;\n}"
LDG_V4_B32 = "ld.global.v4.b32 {{$w0}, {$w1}, {$w2}, {$w3}}, [{$r0}];"
CP_ASYNC = "cp.async.cg.shared.global [{$r0}], [{$r1}], 16;"
CP_ASYNC_ARRIVE = "cp.async.mbarrier.arrive.noinc.shared::cta.b64 [{$r0}];"
STS_V4 = "st.shared.v4.b32 [{$r0}], {{$r1}, {$r2}, {$r3}, {$r4}};"


def idesc(M: int, N: int, a_mn: bool = False) -> int:
    """tcgen05 instruction descriptor, kind::f16: D F32, A / B BF16, B K-major, A K- or MN-major."""
    return (1 << 4) | (1 << 7) | (1 << 10) | (int(a_mn) << 15) | ((N >> 3) << 17) | ((M >> 4) << 24)


@cute.jit
def umma(tmem: Int32, a_lo: Int32, b_lo: Int32, acc: Int32, idsc: cutlass.Constexpr[int]):
    cute.arch.inline_ptx(UMMA % (hex(DESC_HI), hex(DESC_HI), "f16", hex(idsc)), read_only_args=[tmem, a_lo, b_lo, acc])


@cute.jit
def sw128(lin: Int32) -> Int32:
    return lin ^ ((lin & Int32(0x380)) >> 3)


@cute.jit
def bfind(x: Int32) -> Int32:
    """Position of the most significant set bit of x, -1 if x == 0."""
    return cute.arch.inline_ptx("bfind.u32 {$w0}, {$r0};", write_only_types=[Int32], read_only_args=[x])


class AttnRow16:
    def __init__(self, ns: int, scale: float, late_wait: bool = False, pmerge: bool = False, whole_rows: int = 0):
        # late_wait (a second launch after an attention launch over other rows): the Q setup does not wait for the
        # preceding grid (whose own wait covered kc); every CTA waits for it just before exiting instead, so this grid
        # completes after it (the next kernel's PDL wait covers both launches)
        self.late_wait = late_wait
        self.pmerge = pmerge
        self.whole_rows = whole_rows
        self.ns = ns
        self.T = TOPK // KEYS                              # 64 stages per row
        assert 1 <= ns <= self.T
        self.tmax = self.T if whole_rows else (self.T + ns - 1) // ns
        self.ent = self.tmax * KEYS                        # entries per CTA (max)
        self.nwords = self.ent // 32                       # one bitmap word per stage
        self.scale = float(scale)
        self.threads = (MMAW + 1) * 32
        self.NQ = HEADS
        self.s_cols = KEYS                                 # one S buffer: M 64 x N 32
        self.o_base = NSB * self.s_cols
        self.tmem_cols = 512
        self.id_qk = idesc(64, KEYS)
        self.id_pv = idesc(128, self.NQ, a_mn=True)
        # the allocation order below: rK | rQ | rP (1024-aligned, sizes multiples of 1024: one alignment pad at most)
        # | vbits | alpha_s | lsum, mst, fsc | flags | rq_stage | bars | tmem_base | misc
        self.smem_bytes = (NST * KBUF + BLOCKS * QBLOCK + NPS // 2 * self.NQ * 128 + 1008 + self.nwords * 4
                           + NPS * 64 * 4 + 64 * 4 * 3 + NPS * 4 * 4 + 16 + 32 * 8 + 16 + 16 + 128)
        assert self.smem_bytes <= 232448, self.smem_bytes

    @cute.jit
    def __call__(self, qy: cute.Tensor, shadow: cute.Tensor, kv: cute.Tensor, slots: Int32, sel: cute.Tensor,
                 part: cute.Tensor, stats: cute.Tensor, cnt: cute.Tensor, out: cute.Tensor, epoch: cute.Tensor,
                 rows: Int32, m0: Int32, stream):
        grid_shape = (self.ns, rows, 1)
        if cutlass.const_expr(self.whole_rows > 0):
            grid_shape = (1, self.whole_rows + (rows - self.whole_rows) * self.ns, 1)
        self.kernel(qy, shadow, kv, sel, part, stats, cnt, out, epoch, m0).launch(
            grid=grid_shape, block=[self.threads, 1, 1], smem=self.smem_bytes, stream=stream, use_pdl=True,
            min_blocks_per_mp=1)

    @cute.jit
    def issue_s(self, j, tmem_base, full, s_free, s_full):
        """S(j) = Q . K(j)^T into S buffer j % NSB once stage j's rows landed and S(j - NSB) was read out."""
        st = j % NST
        par = j % NSB
        cute.arch.mbarrier_wait(full + st, (j // NST) % 2)
        # consumer-side proxy fence: the producers' cp.async writes (generic proxy) -> the MMA (async proxy)
        cute.arch.fence_proxy("async.shared", space="cta")
        if j >= NSB:
            cute.arch.mbarrier_wait(s_free + par, ((j - NSB) // NSB) % 2)
        cute.arch.inline_ptx(FENCE_AFTER)
        tmem = tmem_base[0]
        kdesc = tmem_base[1] + st * (KBUF // 16)
        qdesc = tmem_base[2]
        with cute.arch.elect_one():
            for bb in cutlass.range_constexpr(BLOCKS):
                for ks in cutlass.range_constexpr(4):             # 4 x K = 16 BF16 (32 B) per 128-byte row
                    umma(tmem + par * self.s_cols, qdesc + (bb * QBLOCK + ks * 32) // 16,
                         kdesc + (bb * BLK + ks * 32) // 16, Int32(0 if (bb == 0 and ks == 0) else 1), self.id_qk)
            tcgen05.commit(s_full + par)

    @cute.jit
    def rescale(self, j, fl, tm_ptr, o_done, alpha_s, ld_tiled, ld_thr, st_tiled, st_thr, rOs, s_l):
        """This warp's TMEM lane quadrant of O^T: every 16-query chunk ch with fl[ch] == j scaled by alpha (slot
        j % NPS), after PV(j - 1) completed. The chunk's 4 latent tiles: every load first, one wait, then the stores."""
        jm = j - 1
        cute.arch.mbarrier_wait(o_done + (jm % NPS), (jm // NPS) % 2)
        cute.arch.inline_ptx(FENCE_AFTER)
        ps = j % NPS
        for ch in cutlass.range_constexpr(4):
            if fl[ch] == j:
                for tt in cutlass.range_constexpr(4):
                    tOc = cute.make_tensor(tm_ptr + (self.o_base + tt * self.NQ + ch * 16), s_l)
                    cute.copy(ld_tiled, ld_thr.partition_S(tOc), rOs[tt])
                av = cute.make_rmem_tensor((16,), Float32)
                cute.autovec_copy(cute.make_tensor((alpha_s.iterator + (ps * 64 + ch * 16)).align(16),
                                                   cute.make_layout((16,))), av)
                cute.arch.fence_view_async_tmem_load()
                for tt in cutlass.range_constexpr(4):
                    for i in cutlass.range_constexpr(16):
                        rOs[tt][i] = rOs[tt][i] * av[i]
                    tOc = cute.make_tensor(tm_ptr + (self.o_base + tt * self.NQ + ch * 16), s_l)
                    cute.copy(st_tiled, rOs[tt], st_thr.partition_D(tOc))
        cute.arch.fence_view_async_tmem_store()
        cute.arch.inline_ptx(FENCE_BEFORE)

    @cute.kernel
    def kernel(self, qy: cute.Tensor, shadow: cute.Tensor, kv: cute.Tensor, sel: cute.Tensor, part: cute.Tensor,
               stats: cute.Tensor, cnt: cute.Tensor, out: cute.Tensor, epoch: cute.Tensor, m0: Int32):
        t, _, _ = cute.arch.thread_idx()
        s, mr, _ = cute.arch.block_idx()
        m = m0 + mr                          # the row (qy / sel / out / cnt); mr: the launch's row (part / stats)
        split_count = Int32(self.ns)
        if cutlass.const_expr(self.whole_rows > 0):
            if mr < self.whole_rows:
                split_count = Int32(1)
            else:
                tail_index = mr - self.whole_rows
                s = tail_index % self.ns
                mr = tail_index // self.ns
                m = self.whole_rows + mr
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        lane = cute.arch.lane_idx()
        smem = cutlass.utils.SmemAllocator()
        rK = smem.allocate_tensor(cutlass.Uint8, cute.make_layout((NST * KBUF,)), byte_alignment=1024)
        rQ = smem.allocate_tensor(cutlass.Uint8, cute.make_layout((BLOCKS * QBLOCK,)), byte_alignment=1024)
        rP = smem.allocate_tensor(cutlass.Uint8, cute.make_layout((NPS // 2 * self.NQ * 128,)), byte_alignment=1024)
        vbits = smem.allocate_tensor(Int32, cute.make_layout((self.nwords,)), byte_alignment=16)
        alpha_s = smem.allocate_tensor(Float32, cute.make_layout((NPS * 64,)), byte_alignment=16)
        lsum = smem.allocate_tensor(Float32, cute.make_layout((64,)), byte_alignment=16)
        mst = smem.allocate_tensor(Float32, cute.make_layout((64,)), byte_alignment=16)
        fsc = smem.allocate_tensor(Float32, cute.make_layout((64,)), byte_alignment=16)   # 1 / l per query
        flags = smem.allocate_tensor(Int32, cute.make_layout((NPS * 4,)), byte_alignment=16)
        rq_stage = smem.allocate_tensor(Int32, cute.make_layout((4,)), byte_alignment=16)
        bars = smem.allocate_tensor(cutlass.Int64, cute.make_layout((32,)), byte_alignment=8)
        tmem_base = smem.allocate_tensor(Int32, cute.make_layout((4,)), byte_alignment=16)
        misc = smem.allocate_tensor(Int32, cute.make_layout((4,)), byte_alignment=16)
        full = bars.iterator                 # [NST]: the stage's cp.async landed (128 producer threads)
        empty = bars.iterator + NST          # [NST]: PV of the stage done
        s_full = bars.iterator + 2 * NST     # [NSB]
        s_free = s_full + NSB                # [NSB]: S buffer read out by the 4 softmax warps
        o_done = s_free + NSB                # [NPS]: PV(j) done (j % NPS)
        p_full = o_done + NPS                # [NPS]: P(j), alpha, flags of slot j % NPS stored (the 4 softmax warps)
        rq = p_full + NPS                    # rescale request (warp 4 -> correction warps 5 .. 7), one outstanding
        cr_done = rq + 1                     # the request's rescale done (correction warps 5 .. 7)

        t0 = (s * Int32(self.T)) // Int32(self.ns)
        t1 = ((s + 1) * Int32(self.T)) // Int32(self.ns)
        if cutlass.const_expr(self.whole_rows > 0):
            if split_count == 1:
                t0 = Int32(0)
                t1 = Int32(self.T)
        e0 = t0 * Int32(KEYS)
        nrange = (t1 - t0) * Int32(KEYS)
        if t == 0:
            for i in cutlass.range_constexpr(NST):
                cute.arch.mbarrier_init(full + i, NPROD * 32)
                cute.arch.mbarrier_init(empty + i, 1)
            for i in cutlass.range_constexpr(NSB):
                cute.arch.mbarrier_init(s_full + i, 1)
                cute.arch.mbarrier_init(s_free + i, 4)
            for i in cutlass.range_constexpr(NPS):
                cute.arch.mbarrier_init(o_done + i, 1)
                cute.arch.mbarrier_init(p_full + i, 4)
            cute.arch.mbarrier_init(rq, 1)
            cute.arch.mbarrier_init(cr_done, 3)
            tmem_base[1] = ((rK.iterator.toint() & Int32(0x3FFFF)) >> 4) | Int32(LBO_K)
            tmem_base[2] = ((rQ.iterator.toint() & Int32(0x3FFFF)) >> 4) | Int32(LBO_K)
            tmem_base[3] = ((rP.iterator.toint() & Int32(0x3FFFF)) >> 4) | Int32(LBO_K)
            misc[2] = Int32(0)                             # last-arriver flag
            if (s == 0) & (m == 0):
                epoch[0] = epoch[0] + Int32(1)             # the call's KVPrep (complete: graph edge) used EPOCH + 1
        if t < NPS * 4:
            flags[t] = Int32(-1)
        cute.arch.mbarrier_init_fence()
        if warp == MMAW:
            cute.arch.alloc_tmem(self.tmem_cols, tmem_base.iterator)
            cute.arch.relinquish_tmem_alloc_permit()

        # ---- the CTA's valid-entry bitmap (the selection is a graph input: no producer, read before the PDL wait)
        sbase = m * Int32(TOPK) + e0
        for i in cutlass.range_constexpr((self.ent + self.threads - 1) // self.threads):
            e = t + i * self.threads                       # whole warps per 32-entry word (threads % 32 == 0)
            if e < self.ent:
                v = Int32(-1)
                if e < nrange:
                    v = sel[sbase + e]
                ok = v >= Int32(0)
                bits = cute.arch.vote_ballot_sync(ok)
                if lane == 0:
                    vbits[e // 32] = bits
        cute.arch.barrier()
        # first / last valid entry from the bitmap, in every warp (ballots over its <= 64 words)
        w_lo = Int32(0)
        if lane < Int32(self.nwords):
            w_lo = vbits[lane]
        nz_lo = cute.arch.vote_ballot_sync(w_lo != Int32(0))
        w_hi = Int32(0)
        nz_hi = Int32(0)
        if cutlass.const_expr(self.nwords > 32):
            if lane + Int32(32) < Int32(self.nwords):
                w_hi = vbits[lane + 32]
            nz_hi = cute.arch.vote_ballot_sync(w_hi != Int32(0))
        hi_any = nz_hi != Int32(0)
        lw = (bfind(nz_hi) + Int32(32)) if hi_any else bfind(nz_lo)            # -1: no valid entry
        lsrc = cute.arch.shuffle_sync(w_hi if hi_any else w_lo, lw & Int32(31))
        lastv = lw * Int32(32) + bfind(lsrc) if lw >= Int32(0) else Int32(-1)
        lo_any = nz_lo != Int32(0)
        fw = bfind(nz_lo & (Int32(0) - nz_lo)) if lo_any else (bfind(nz_hi & (Int32(0) - nz_hi)) + Int32(32))
        fsrc = cute.arch.shuffle_sync(w_lo if lo_any else w_hi, fw & Int32(31))
        first = fw * Int32(32) + bfind(fsrc & (Int32(0) - fsrc))
        nsub = (lastv + Int32(KEYS)) // Int32(KEYS)        # stages up to the last valid entry (0 if none)

        if warp >= PRW and warp < MMAW:
            # ================================================================ producers: cp.async gather
            # thread tp: keys tp // 8 + 16 i (i < 2) of the stage, 16-byte chunk tp % 8 of each of the 9 blocks;
            # masked entries gather the first valid entry's row (finite, KVPrep converted it this call)
            tp = t - Int32(PRW * 32)
            kb = rK.iterator.toint()
            shb = shadow.iterator.toint()
            kvb = kv.iterator.toint()
            c16 = (tp % Int32(8)) * Int32(16)
            kr = tp // Int32(8)
            dummy = Int32(0)
            if nsub > Int32(0):
                dummy = sel[sbase + first]
            for j in cutlass.range(nsub, unroll=1):
                st = j % NST
                if j >= NST:
                    cute.arch.mbarrier_wait(empty + st, ((j - NST) // NST) % 2)
                dst0 = kb + st * Int32(KBUF)
                sl = []
                for i in cutlass.range_constexpr(2):
                    v = sel[sbase + j * KEYS + kr + Int32(16 * i)]
                    sl.append((v if v >= Int32(0) else dummy).to(Int64))
                for i in cutlass.range_constexpr(2):
                    key = kr + Int32(16 * i)
                    dsw = sw128(key * Int32(128) + c16)
                    for bb in cutlass.range_constexpr(BLOCKS - 1):
                        cute.arch.inline_ptx(CP_ASYNC, read_only_args=[
                            dst0 + Int32(bb * BLK) + dsw,
                            shb + sl[i] * Int64(SH_ROW) + (c16 + Int32(bb * 128)).to(Int64)])
                    cute.arch.inline_ptx(CP_ASYNC, read_only_args=[
                        dst0 + Int32((BLOCKS - 1) * BLK) + dsw,
                        kvb + sl[i] * Int64(KV_ROW) + (c16 + Int32(ROPE_OFF)).to(Int64)])
                cute.arch.inline_ptx(CP_ASYNC_ARRIVE, read_only_args=[(full + st).toint()])
        elif warp == MMAW:
            # ================================================================ S issuer, NSB stages ahead (PV: warp 4)
            cute.arch.barrier(barrier_id=2, number_of_threads=32 * 9)       # Q staged by warps 0 .. 7
            for j in cutlass.range(nsub, unroll=1):
                self.issue_s(j, tmem_base, full, s_free, s_full)
        else:
            # ================================================================ softmax (0 .. 3) / correction (4 .. 7)
            qd = warp % 4
            # ---- the query tile (producer data: after the PDL wait), BF16 as handed: thread t of warps 0 .. 7 copies
            # 16-byte chunks f = t + 256 u of the 64 x 72 chunks (head f // 72, chunk f % 72 = block c // 8, column
            # chunk c % 8), every load first (one round trip)
            if cutlass.const_expr(not self.late_wait):
                cute.arch.griddepcontrol_wait()
            cute.arch.griddepcontrol_launch_dependents()
            qb = qy.iterator.toint() + (m * Int32(HEADS * QW)).to(Int64) * Int64(2)
            NCHQ = HEADS * (QW // 8)                               # 4608 chunks
            vals = []
            for u in cutlass.range_constexpr(NCHQ // 256):
                f = t + Int32(256 * u)
                vals.append(cute.arch.inline_ptx(LDG_V4_B32, write_only_types=[Int32] * 4,
                                                 read_only_args=[qb + (f * Int32(16)).to(Int64)]))
            rqb = rQ.iterator.toint()
            for u in cutlass.range_constexpr(NCHQ // 256):
                f = t + Int32(256 * u)
                h = f // Int32(QW // 8)
                c = f - h * Int32(QW // 8)
                off = sw128((c // Int32(8)) * Int32(QBLOCK) + h * Int32(128) + (c % Int32(8)) * Int32(16))
                w0, w1, w2, w3 = vals[u]
                cute.arch.inline_ptx(STS_V4, read_only_args=[rqb + off, w0, w1, w2, w3])
            cute.arch.fence_proxy("async.shared", space="cta")
            cute.arch.barrier(barrier_id=2, number_of_threads=32 * 9)      # releases the MMA warp
            tm_ptr = cute.arch.retrieve_tmem_ptr(Float32, alignment=16, ptr_to_buffer_holding_addr=tmem_base.iterator)
            # O^T as 32x32b, 16 columns (one 16-query chunk of one latent tile)
            ld16 = cute.make_copy_atom(tcgen05.copy.Ld32x32bOp(tcgen05.copy.Repetition(16)), Float32)
            s_l = cute.make_layout((128, 16), stride=(65536, 1))
            tO0 = cute.make_tensor(tm_ptr + self.o_base, s_l)
            ld_tiled = tcgen05.make_tmem_copy(ld16, tO0)
            ld_thr = ld_tiled.get_slice(t % 128)
            rO = cute.make_fragment_like(ld_thr.partition_D(cute.make_identity_tensor((128, 16))), Float32)
            st16 = cute.make_copy_atom(tcgen05.copy.St32x32bOp(tcgen05.copy.Repetition(16)), Float32)
            st_tiled = tcgen05.make_tmem_copy(st16, tO0)
            st_thr = st_tiled.get_slice(t % 128)
            neg = Float32(NEG_BIG)
            qq = qd * 16 + lane // 4 + 8 * (lane % 2)
            kp = (lane // 2) % 2
            m_run = Float32(NEG_BIG)
            l_run = Float32(0.0)
            if warp < CRW:
                # ============================================================ softmax warp qd
                c2 = Float32(self.scale * LOG2E)                 # (BF16: no per-head FP8 scale: one constant)
                # S as 16x64b x16 (32 columns = the whole stage, 16 values per thread: keys 2 i + kp)
                ldS = cute.make_copy_atom(tcgen05.copy.Ld16x64bOp(tcgen05.copy.Repetition(16)), Float32)
                sS_l = cute.make_layout((128, KEYS), stride=(65536, 1))
                ldS_tiled = tcgen05.make_tmem_copy(ldS, cute.make_tensor(tm_ptr, sS_l))
                ldS_thr = ldS_tiled.get_slice(t % 128)
                rS = cute.make_fragment_like(ldS_thr.partition_D(cute.make_identity_tensor((128, KEYS))), Float32)
                s_all = cute.make_tensor(tm_ptr, cute.make_layout((128, (KEYS, NSB)), stride=(65536, (1, self.s_cols))))
                for j in cutlass.range(nsub, unroll=1):
                    par = j % 2
                    sb = j % NSB
                    cute.arch.mbarrier_wait(s_full + sb, (j // NSB) % 2)
                    cute.copy(ldS_tiled, ldS_thr.partition_S(s_all[(None, (None, sb))]), rS)
                    cute.arch.fence_view_async_tmem_load()
                    cute.arch.inline_ptx(FENCE_BEFORE)
                    cute.arch.sync_warp()
                    if lane == 0:
                        cute.arch.mbarrier_arrive(s_free + sb)    # this warp's S(j) loads are complete
                    # membership of keys 32 j + 2 i + kp (i < 16): bit 2 i + kp of word j
                    va = vbits[j]
                    if va != Int32(-1):                           # masked keys in the stage (rare)
                        wa = va >> kp
                        for i in cutlass.range_constexpr(16):
                            ok = ((wa >> (2 * i)) & 1) != 0
                            rS[i] = rS[i] if ok else neg
                    # tree max (a 16-long fmax chain is pure latency)
                    tr = cute.make_rmem_tensor((8,), Float32)
                    for i in cutlass.range_constexpr(8):
                        tr[i] = cute.arch.fmax(rS[i], rS[i + 8])
                    for lv in cutlass.range_constexpr(3):
                        for i in cutlass.range_constexpr(4 >> lv):
                            tr[i] = cute.arch.fmax(tr[i], tr[i + (4 >> lv)])
                    lmax = tr[0]
                    lmax = cute.arch.fmax(lmax, cute.arch.shuffle_sync_bfly(lmax, offset=2))
                    # lazy rescale (FA4): m_run is a stale reference, raised only when this stage's max exceeds it
                    # by more than TAU (log2 units); P' = 2^((s - m_run) c2) <= 2^TAU always
                    moved = (lmax - m_run) * c2 > Float32(TAU)
                    tmx = lmax if moved else m_run
                    # alpha = 2^((m_run - tmx) c2) (1 when not moved, 0 while m_run is NEG_BIG)
                    al = cute.arch.inline_ptx(EX2_FTZ, write_only_types=[Float32],
                                              read_only_args=[(m_run - tmx) * c2])
                    m_run = tmx
                    moff = cute.arch.fmax(tmx, Float32(-1.0e30)) * c2
                    for i in cutlass.range_constexpr(16):
                        rS[i] = cute.arch.inline_ptx(EX2_FTZ, write_only_types=[Float32],
                                                     read_only_args=[rS[i] * c2 - moff])
                    for i in cutlass.range_constexpr(8):              # tree sum
                        tr[i] = rS[i] + rS[i + 8]
                    for lv in cutlass.range_constexpr(3):
                        for i in cutlass.range_constexpr(4 >> lv):
                            tr[i] = tr[i] + tr[i + (4 >> lv)]
                    psum = tr[0]
                    l_run = l_run * al + psum
                    # BF16 words: word w = keys (2 w, 2 w + 1). kp 0 stores words 0 .. 7 (its keys 2 w, the partner's
                    # 2 w + 1: the partner's i = w), kp 1 words 8 .. 15 (the partner's i = 8 + k, its own i = 8 + k)
                    ow = cute.make_rmem_tensor((8,), Int32)
                    for k in cutlass.range_constexpr(8):
                        snd = rS[8 + k] if kp == 0 else rS[k]
                        rcv = cute.arch.shuffle_sync_bfly(snd, offset=2)
                        lo = rS[k] if kp == 0 else rcv
                        hi = rcv if kp == 0 else rS[8 + k]
                        ow[k] = cute.arch.inline_ptx(PACK_BF16X2, write_only_types=[Int32], read_only_args=[lo, hi])
                    ps = j % NPS
                    if j >= NPS:
                        cute.arch.mbarrier_wait(o_done + ps, ((j - NPS) // NPS) % 2)   # PV(j - NPS): P slot free
                    pb0 = rP.iterator.toint() + (ps // 2) * Int32(self.NQ * 128) + qq * Int32(128)
                    c0 = par * Int32(4) + kp * Int32(2)            # 16-byte chunk of the row (before the swizzle)
                    x7 = qq % Int32(8)
                    cute.arch.inline_ptx(STS_V4, read_only_args=[
                        pb0 + ((c0 ^ x7) * Int32(16)), ow[0], ow[1], ow[2], ow[3]])
                    cute.arch.inline_ptx(STS_V4, read_only_args=[
                        pb0 + (((c0 + Int32(1)) ^ x7) * Int32(16)), ow[4], ow[5], ow[6], ow[7]])
                    if kp == 0:
                        alpha_s[ps * 64 + qq] = al
                        if moved:
                            flags[ps * 4 + qd] = j                 # chunk qd rescales at stage j (benign race)
                    cute.arch.fence_proxy("async.shared", space="cta")
                    cute.arch.sync_warp()
                    if lane == 0:
                        cute.arch.mbarrier_arrive(p_full + ps)
                l_run = l_run + cute.arch.shuffle_sync_bfly(l_run, offset=2)
                if kp == 0:
                    lsum[qq] = l_run
                    mv = m_run * (c2 * Float32(1.0 / LOG2E))       # raw max -> natural-log logit units
                    mst[qq] = mv if m_run > Float32(-1.0e30) else Float32(NEG_BIG)
                    fsc[qq] = Float32(1.0) / l_run if l_run > Float32(0.0) else Float32(0.0)   # one division per query
            else:
                # ============================================================ correction warps 4 + qd
                # warp 4: per stage wait P(j) (p_full), and when a chunk's max moved request the rescale from warps 5 .. 7
                # and do its own lane quadrant; then issue PV(j). Warps 5 .. 7: serve the requests until the stop request.
                rOs = [cute.make_fragment_like(rO) for _ in range(4)]
                if warp == CRW:
                    nreq = Int32(0)
                    for j in cutlass.range(nsub, unroll=1):
                        st = j % NST
                        ps = j % NPS
                        cute.arch.mbarrier_wait(p_full + ps, (j // NPS) % 2)
                        if j >= 1:
                            fl = cute.make_rmem_tensor((4,), Int32)
                            cute.autovec_copy(cute.make_tensor((flags.iterator + ps * 4).align(16),
                                                               cute.make_layout((4,))), fl)
                            if (fl[0] == j) | (fl[1] == j) | (fl[2] == j) | (fl[3] == j):
                                if lane == 0:
                                    rq_stage[nreq % 2] = j
                                    cute.arch.mbarrier_arrive(rq)
                                self.rescale(j, fl, tm_ptr, o_done, alpha_s, ld_tiled, ld_thr, st_tiled, st_thr, rOs, s_l)
                                cute.arch.mbarrier_wait(cr_done, nreq % 2)
                                nreq = nreq + 1
                        cute.arch.inline_ptx(FENCE_AFTER)
                        vdesc = (tmem_base[1] - Int32(LBO_K) + Int32(LBO_V)) + st * (KBUF // 16)
                        pdesc = tmem_base[3] + (ps // 2) * Int32(self.NQ * 128 // 16) + (ps % 2) * Int32(64 // 16)
                        tmem = tmem_base[0]
                        acc0 = Int32(1) if j > 0 else Int32(0)
                        with cute.arch.elect_one():
                            for tt in cutlass.range_constexpr(4):
                                for ks in cutlass.range_constexpr(KEYS // 16):
                                    # V^T tile tt: blocks 2 tt, 2 tt + 1 (LBO), keys 16 ks .. + 15 (16 rows of 128 B)
                                    umma(tmem + (self.o_base + tt * self.NQ),
                                         vdesc + (2 * tt * BLK + ks * 16 * 128) // 16,
                                         pdesc + (ks * 32) // 16, acc0 if ks == 0 else Int32(1), self.id_pv)
                            tcgen05.commit(empty + st)
                            tcgen05.commit(o_done + ps)
                    if lane == 0:                              # warps 5 .. 7: stop
                        rq_stage[nreq % 2] = Int32(-1)
                        cute.arch.mbarrier_arrive(rq)
                else:
                    k = Int32(0)
                    jr = Int32(0)
                    while jr >= Int32(0):
                        cute.arch.mbarrier_wait(rq, k % 2)
                        jr = rq_stage[k % 2]
                        if jr >= Int32(0):
                            fl = cute.make_rmem_tensor((4,), Int32)
                            cute.autovec_copy(cute.make_tensor((flags.iterator + (jr % NPS) * 4).align(16),
                                                               cute.make_layout((4,))), fl)
                            self.rescale(jr, fl, tm_ptr, o_done, alpha_s, ld_tiled, ld_thr, st_tiled, st_thr, rOs, s_l)
                            cute.arch.sync_warp()
                            if lane == 0:
                                cute.arch.mbarrier_arrive(cr_done)
                        k = k + 1

            # ---- epilogue (warps 0 .. 7): O^T -> out (ns == 1) or the partial; warp w: latent tiles 2 (w // 4) + {0, 1}
            cute.arch.barrier(barrier_id=1, number_of_threads=256)        # lsum / mst visible
            if nsub > 0:
                cute.arch.mbarrier_wait(o_done + ((nsub - 1) % NPS), ((nsub - 1) // NPS) % 2)
                cute.arch.inline_ptx(FENCE_AFTER)
            destination = out
            destination_row = m
            if split_count > 1:
                destination = part
                destination_row = mr * Int32(self.ns) + s
            for tq in cutlass.range_constexpr(2):
                tt = (warp // 4) * 2 + tq
                d = tt * 128 + qd * 32 + lane
                for ch in cutlass.range_constexpr(4):
                    if nsub > 0:
                        tOc = cute.make_tensor(tm_ptr + (self.o_base + tt * self.NQ + ch * 16), s_l)
                        cute.copy(ld_tiled, ld_thr.partition_S(tOc), rO)
                    fv = cute.make_rmem_tensor((16,), Float32)
                    if cutlass.const_expr(self.whole_rows > 0):
                        fv.fill(1.0)
                    if split_count == 1:
                        cute.autovec_copy(cute.make_tensor((fsc.iterator + ch * 16).align(16), cute.make_layout((16,))),
                                          fv)
                    if nsub > 0:
                        cute.arch.fence_view_async_tmem_load()
                    else:
                        rO.fill(0.0)
                    for i in cutlass.range_constexpr(16):
                        q = ch * 16 + i
                        if cutlass.const_expr(self.whole_rows == 0 and self.ns > 1):
                            part[((mr * Int32(self.ns) + s) * Int32(HEADS) + q) * Int32(LAT) + d] = rO[i].to(BFloat16)
                        else:
                            destination[(destination_row * Int32(HEADS) + q) * Int32(LAT) + d] = (rO[i] * fv[i]).to(BFloat16)
            if split_count > 1:
                if t < 64:
                    pb = ((mr * Int32(self.ns) + s) * Int32(HEADS) + t) * 2
                    stats[pb] = mst[t]
                    stats[pb + 1] = lsum[t]
        cute.arch.barrier()                                    # every partial / stats store of this CTA issued
        if cutlass.const_expr(self.late_wait):
            if t == 0:
                cute.arch.griddepcontrol_wait()                    # the preceding attention launch has completed
        if warp == MMAW:
            tm_ptr2 = cute.arch.retrieve_tmem_ptr(Float32, alignment=16, ptr_to_buffer_holding_addr=tmem_base.iterator)
            cute.arch.dealloc_tmem(tm_ptr2, self.tmem_cols)
        if split_count > 1:
            # ================================================================ merge of the row
            k_lo = Int32(0)
            k_hi = Int32(HEADS * (LAT // 8))
            if cutlass.const_expr(self.pmerge):
                if t == 0:
                    old = cute.arch.atomic_add(cnt.iterator + m, Int32(1), sem="acq_rel", scope="gpu")
                    tgt = (old // Int32(self.ns) + Int32(1)) * Int32(self.ns)
                    v = cute.arch.inline_ptx("ld.acquire.gpu.global.s32 {$w0}, [{$r0}];", write_only_types=[Int32],
                                             read_only_args=[(cnt.iterator + m).toint()])
                    while (v - tgt) < Int32(0):
                        v = cute.arch.inline_ptx("ld.acquire.gpu.global.s32 {$w0}, [{$r0}];",
                                                 write_only_types=[Int32], read_only_args=[(cnt.iterator + m).toint()])
                    misc[2] = Int32(1)
                k_lo = (s * Int32(HEADS * (LAT // 8))) // Int32(self.ns)
                k_hi = ((s + Int32(1)) * Int32(HEADS * (LAT // 8))) // Int32(self.ns)
            else:
                # last-arriver merge of the row
                if t == 0:
                    old = cute.arch.atomic_add(cnt.iterator + m, Int32(1), sem="acq_rel", scope="gpu")
                    if old == Int32(self.ns - 1):
                        misc[2] = Int32(1)
                        cnt[m] = Int32(0)                          # re-armed: zero at rest
            cute.arch.barrier()
            if misc[2] != Int32(0):
                # per-query split weights w[c][q] = exp(m_c - M) / sum_c' exp(m_c' - M) l_c' (shared memory: the K ring
                # is free), then the partials in 16-byte chunks (8 BF16 of one query), UF chunks x ns splits of loads in
                # flight per thread
                wsm = cute.make_tensor(cute.recast_ptr(rK.iterator, dtype=Float32), cute.make_layout((self.ns * 64,)))
                if t < 64:
                    mx = Float32(NEG_BIG)
                    for c in cutlass.range_constexpr(self.ns):
                        mx = cute.arch.fmax(mx, stats[((mr * Int32(self.ns) + c) * Int32(HEADS) + t) * 2])
                    den = Float32(0.0)
                    for c in cutlass.range_constexpr(self.ns):
                        pb = ((mr * Int32(self.ns) + c) * Int32(HEADS) + t) * 2
                        mv = stats[pb]
                        w = cute.math.exp(mv - mx) if mv > Float32(-1.0e30) else Float32(0.0)
                        den = den + w * stats[pb + 1]
                        wsm[c * 64 + t] = w
                    f = Float32(1.0) / den if den > Float32(0.0) else Float32(0.0)
                    for c in cutlass.range_constexpr(self.ns):
                        wsm[c * 64 + t] = wsm[c * 64 + t] * f
                cute.arch.barrier()
                UF = max(1, 8 // self.ns)
                pbase = part.iterator.toint()
                obase = out.iterator.toint()
                for k0 in cutlass.range(k_lo + t, k_hi, self.threads * UF, unroll=1):
                    vals = []
                    for u in cutlass.range_constexpr(UF):
                        k = k0 + Int32(u * self.threads)
                        ok = k < k_hi
                        kk = k if ok else Int32(0)
                        q = kk // Int32(LAT // 8)
                        d8 = kk - q * Int32(LAT // 8)
                        per = []
                        for c in cutlass.range_constexpr(self.ns):
                            ga = pbase + ((((mr * Int32(self.ns) + c) * Int32(HEADS) + q) * Int32(LAT) + d8 * Int32(8))
                                          .to(Int64) * Int64(2))
                            per.append(cute.arch.inline_ptx(LDG_V4_B32, write_only_types=[Int32] * 4,
                                                            read_only_args=[ga]))
                        vals.append((ok, q, d8, per))
                    for u in cutlass.range_constexpr(UF):
                        ok, q, d8, per = vals[u]
                        if ok:
                            acc = cute.make_rmem_tensor((8,), Float32)
                            acc.fill(0.0)
                            for c in cutlass.range_constexpr(self.ns):
                                w = wsm[c * 64 + q]
                                for e in cutlass.range_constexpr(4):
                                    lo, hi = cute.arch.inline_ptx(UNPACK_BF16X2, write_only_types=[Float32, Float32],
                                                                  read_only_args=[per[c][e]])
                                    acc[2 * e] = acc[2 * e] + w * lo
                                    acc[2 * e + 1] = acc[2 * e + 1] + w * hi
                            ow = []
                            for e in cutlass.range_constexpr(4):
                                ow.append(cute.arch.inline_ptx(PACK_BF16X2, write_only_types=[Int32],
                                                               read_only_args=[acc[2 * e], acc[2 * e + 1]]))
                            oa = obase + (((m * Int32(HEADS) + q) * Int32(LAT) + d8 * Int32(8)).to(Int64) * Int64(2))
                            cute.arch.inline_ptx("st.global.v4.b32 [{$r0}], {{$r1}, {$r2}, {$r3}, {$r4}};",
                                                 read_only_args=[oa, ow[0], ow[1], ow[2], ow[3]])
