from __future__ import annotations

import operator

import cutlass
import cutlass.cute as cute
import cutlass.cute.nvgpu.cpasync as cpasync
from cutlass import BFloat16, Float32, Float8E4M3FN, Int32
from cutlass.cute.experimental import iket as _iket

IKET = False

from . import kernels as K
from .kernels import _sm100, _tc
from .kernels import (WARP, _lane_rows, _fp8_mma_op, _bf16_mma_op, LDSM_T_B8, FP8_MAX, MMA_ROWS_A, MMA_ROWS_B, MMA_K,
                      NEG_BIG, packed_act_index)

LDSM_X4_T_B16 = "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {{$w0}, {$w1}, {$w2}, {$w3}}, [{$r0}];"

RB_CNT_OFF = K.Bf16GemmU.flag_slots
PO_SEM_WORDS = RB_CNT_OFF + 64
WO_PF_CHUNK = 16384
TMA_K = 128
RB_PITCH = 520                                                 # BF16 row pitch of the 16-row cs tile (16 B shift per row: conflict-free A loads)

# Non-transposed ldmatrix of four 8x8 b16 matrices: lane l supplies the 16-byte row address of matrix l // 8,
# row l % 8, and receives word i = row (lane // 4) of matrix i, bytes (lane % 4) * 4 .. + 3. With the rows of
# matrices {0, 1, 2, 3} = (tokens 0-7, K bytes 0-15), (tokens 8-15, 0-15), (tokens 0-7, 16-31), (tokens 8-15,
# 16-31) of a 16-token x 32-byte tile, the four words are exactly the FP8 MMA A fragment (a0, a1, a2, a3), so
# lane l addresses token l % 16 at K byte offset 16 * (l // 16) -- the AttnLogitsPHBC (`lacp`) mapping.
LDSM_X4_B16 = "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{$w0}, {$w1}, {$w2}, {$w3}}, [{$r0}];"


class FusedAttnRange:
    """Logits + block-local softmax + P x V for one (row, `tok`-slot range); see the module docstring."""

    carveout = None
    min_blocks = 0

    def __init__(self, M: int, H: int, row_bytes: int, latent: int, topk: int, cap: int, scale: float,
                 tok: int = 128, digits: int = 3, stage_direct: bool = False,
                 pfo: int = 0, o_n: int = 0, o_k: int = 0, o_cta_m: int = 64, o_cta_k: int = 256, o_stages: int = 5,
                 qstage: bool = False, trig: int = 0, pitch_pad: int = 4, kcq: bool = False,
                 logits_swizzle: bool = False, flag: bool = False, kcf: bool = False, nope: int = 192,
                 v_width: int = 2048, gbar: bool = False, tail: bool = False, tail_mma: bool = False,
                 tail_slab: int = 1, wo_probe: int = 0):
        self.kcf = bool(kcf)
        self.nope, self.v_width = int(nope), int(v_width)
        self.src_rows = 0
        assert not (self.kcf and kcq), 'kcf (kc inside the attention launch) and kcq (kc inside gemm_q2) are exclusive'
        self.flag = bool(flag)
        self.tail = bool(tail)
        self.tail_mma = bool(tail_mma)                         # the projection on the tensor cores (MergeVcRange.mma's form)
        self.tail_slab = int(tail_slab)
        assert self.tail_slab in (0, 1)
        self.wo_probe = int(wo_probe)                          # 3 = issued after the P x V stores (lands under a tail's barrier / merge)
        assert self.wo_probe in (0, 1, 2, 3) and not (self.wo_probe and tail)
        self.gbar = int(gbar)                                  # 1 = one arrival word (144 serialized atomics); 2 = TREE:
        #                                                         per-row words (16 arrivals) + a root the rows' last blocks hit
        assert self.gbar in (0, 1, 2)
        assert not (self.gbar and (self.flag or kcf)), 'fa2_gbar uses the flag words H43 / kcf would use'
        self.kcq = bool(kcq)
        self.logits_swizzle = bool(logits_swizzle)
        if self.kcq:
            assert not stage_direct, 'kcq re-gathers the new rows on the register-staged path only'
            qstage = True                                      # the query operand lives in smem
        assert trig in (0, 1, 2), trig
        self.trig = int(trig)
        self.qstage = bool(qstage)
        self.pfo, self.o_n, self.o_k, self.o_cta_m, self.o_cta_k, self.o_stages = int(pfo), o_n, o_k, o_cta_m, o_cta_k, o_stages
        if self.pfo:
            assert o_n % o_cta_m == 0 and o_k % o_cta_k == 0 and 0 < o_stages <= o_k // o_cta_k
            self.pf_k0 = 0 if self.pfo >= 2 else o_stages * o_cta_k          # first prefetched K element
            self.pf_cols = o_k - self.pf_k0                                    # BF16 elements per row to prefetch
            assert self.pf_cols % 64 == 0
            self.pf_lines_per_row = self.pf_cols // 64                         # 128-byte lines per row
            self.pf_lines = o_cta_m * self.pf_lines_per_row                    # lines per o CTA tile
            self.pf_tiles = o_n // o_cta_m
        assert H == MMA_ROWS_B and row_bytes == 576 and latent == 512 and digits in (2, 3)
        assert tok in (64, 128, 256) and topk % tok == 0, tok
        assert cap > 0 and cap % 64 == 0, cap                  # metadata: rows in the cache (a multiple of PAGE)
        assert pitch_pad > 0 and pitch_pad % 4 == 0, pitch_pad
        self.M, self.H, self.row, self.latent, self.topk, self.cap = M, H, row_bytes, latent, topk, cap
        self.scale, self.tok, self.digits = scale, tok, digits
        self.stage_direct = stage_direct
        self.nb = topk // tok                                  # blocks per row
        self.R = tok // MMA_K                                  # 32-token chunks per block (P x V K chunks)
        self.TT = tok // MMA_ROWS_A                            # 16-token tiles per block (logits M tiles)
        self.KB = row_bytes // MMA_K                           # 18 K chunks of the logits dot product
        self.warps = tok // 8                                  # two warps per 16-token tile: 8 / 16 / 32 warps
        self.threads = self.warps * WARP
        self.KH = self.warps // self.TT                        # warps per token tile in the logits phase (2)
        assert self.KH == 2 and self.TT * self.KH == self.warps and self.KB % self.KH == 0
        assert self.warps >= H, 'the softmax phase runs one warp per head'
        self.kper = self.KB // self.KH                         # K chunks per logits warp (9)
        self.pitch_w = row_bytes // 4 + pitch_pad
        self.pieces_per_row = row_bytes // 16                  # 36 sixteen-byte pieces per row
        self.pieces = tok * self.pieces_per_row
        assert self.pieces % self.threads == 0
        self.iters = self.pieces // self.threads               # 16-byte gathers per thread (9 at tok = 128)
        self.dtiles = latent // MMA_ROWS_A                     # 32 latent tiles
        assert self.dtiles % self.warps == 0
        self.dper = self.dtiles // self.warps                  # latent tiles per warp in the P x V phase (4 / 2 / 1)
        self.per_lane = tok // WARP                            # slots per lane in the softmax phase (2 / 4 / 8)
        keys_b = tok * self.pitch_w * 4
        lg_b = H * tok * 4
        pr_b = digits * self.R * 256
        lp_b = self.TT * WARP * 4 * 4 if self.KH > 1 else 0
        self.q_bytes = self.KB * WARP * 8                       # 4608 B: row m's lane-packed FP8 query (qstage)
        self.rope_b = row_bytes - latent                        # 64 rope bytes of the query (kcq)
        assert not self.kcq or (self.threads >= H * (latent // 8) and self.threads >= H * (self.rope_b // 8))
        # The query staging diagnostic needs one 16-byte lane per query word;
        # the ordinary path streams those fragments directly and is valid even
        # when a smaller tok shape has fewer threads than q_bytes / 16.
        assert self.q_bytes % 16 == 0 and (not self.qstage or self.q_bytes // 16 <= self.threads), self.q_bytes
        qs_b = self.q_bytes if self.qstage else 0
        if self.kcf:
            assert self.nb >= 2 * H and self.threads == 2 * 256 and self.threads >= self.rope_b and self.threads >= self.nope // 8
            assert self.nope % 16 == 0 and (self.nope // 2) % 8 == 0 and self.latent == 2 * 256
            assert self.v_width == H * (self.nope + self.rope_b)
            assert not stage_direct, 'kcf re-gathers the new rows on the register-staged path only'
        self.kc_pitch = 200
        self.kc_cols = 256
        kq_b = (self.nope * 2 + self.kc_cols * self.kc_pitch * 2) if self.kcf else 0
        self.smem_bytes = keys_b + lg_b + pr_b + lp_b + qs_b + kq_b + 1024
        if self.wo_probe:
            self.smem_bytes += 128 * 1024 + 16
            assert self.smem_bytes <= 232448, self.smem_bytes
        if self.tail:
            assert self.nb == 2 * H and tok == 128 and self.threads == 512 and not flag and not kcf and not gbar, 'fa2_tail'
            self.v_dim = 256                                   # per-head output columns of w_vc (metadata: v_dim)
            self.t_cols = self.v_dim // 2                      # this block's 128 output columns = 2 tiles of 64
            self.t_tiles = self.t_cols // 64
            self.t_slab = latent * self.t_cols * 2             # 128 KB: w_vc[h][k][half * 128 .. + 127]
            self.t_G = 4                                       # merge: block groups (4 warps each), per_g = nb / 4 = 4
            self.t_per_g = self.nb // self.t_G
            self.t_dq = latent // 4                            # float4 dims per group (128 threads)
            # the merge / projection scratch aliases the dead `keys` region: red 8 KB + cs 2 KB + red2 8 KB (+ cs16 2 KB)
            assert keys_b >= (self.t_G * latent + latent + self.warps * 64 * self.t_tiles) * 4 + (2 * latent + 16) * 2
            self.smem_bytes += self.t_slab
            assert self.smem_bytes <= 232448, self.smem_bytes

    @cute.jit
    def __call__(self, Q: cute.Tensor, R8: cute.Tensor, KV32: cute.Tensor, sel: cute.Tensor, pos: cute.Tensor,
                 partial: cute.Tensor, stats: cute.Tensor, Wo: cute.Tensor, flags: cute.Tensor,
                 V: cute.Tensor, Wkc: cute.Tensor, CS: cute.Tensor, Wvc: cute.Tensor, Y: cute.Tensor, stream):
        tm = cute.make_tiled_mma(_fp8_mma_op())
        tmb = cute.make_tiled_mma(_bf16_mma_op())
        if cutlass.const_expr(self.min_blocks > 0):
            self.kernel(Q, R8, KV32, sel, pos, partial, stats, Wo, flags, V, Wkc, CS, Wvc, Y, tm, tmb).launch(
                grid=[self.M * self.nb, 1, 1], block=[self.threads, 1, 1], smem=self.smem_bytes, stream=stream,
                use_pdl=K.PDL, preferred_smem_carveout=100, min_blocks_per_mp=self.min_blocks)   # (100: no device query)
        else:
            self.kernel(Q, R8, KV32, sel, pos, partial, stats, Wo, flags, V, Wkc, CS, Wvc, Y, tm, tmb).launch(
                grid=[self.M * self.nb, 1, 1], block=[self.threads, 1, 1], smem=self.smem_bytes, stream=stream,
                use_pdl=K.PDL, preferred_smem_carveout=self.carveout)

    @cute.kernel
    def kernel(self, Q: cute.Tensor, R8: cute.Tensor, KV32: cute.Tensor, sel: cute.Tensor, pos: cute.Tensor,
               partial: cute.Tensor, stats: cute.Tensor, Wo: cute.Tensor, flags: cute.Tensor,
               V: cute.Tensor, Wkc: cute.Tensor, CS: cute.Tensor, Wvc: cute.Tensor, Y: cute.Tensor, tm: cute.TiledMma,
               tmb: cute.TiledMma):
        if cutlass.const_expr(IKET):
            _iket.range_push("fa_life")
            _iket.range_push("fa_gather")
        if cutlass.const_expr(K.PDL and self.trig == 0):
            cute.arch.griddepcontrol_launch_dependents()
        t, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        lane, warp = cute.arch.lane_idx(), cute.arch.warp_idx()
        m = bidx // self.nb
        blk = bidx - m * self.nb
        base = blk * self.tok                                  # first selection slot of this block
        if cutlass.const_expr(self.src_rows > 0):
            mi = m if m < self.src_rows else Int32(self.src_rows - 1)   # the input row this block reads (m1_nopad)
        else:
            mi = m
        # the row's active-slot count n[m] = min(len[m], topk) (spec.py step 3); `pos` is a graph input
        p = pos[mi].to(Int32)
        count = (p + 1) if (p + 1) < self.topk else Int32(self.topk)
        smem = cutlass.utils.SmemAllocator()
        keys = smem.allocate_tensor(Int32, cute.make_layout((self.tok * self.pitch_w,)), byte_alignment=16)
        lg = smem.allocate_tensor(Float32, cute.make_layout((self.H * self.tok,)), byte_alignment=16)
        probs = smem.allocate_tensor(Float8E4M3FN, cute.make_layout((self.digits * self.R * 256,)), byte_alignment=16)
        if cutlass.const_expr(self.KH > 1):
            lpart = smem.allocate_tensor(Float32, cute.make_layout((self.TT * WARP * 4,)), byte_alignment=16)
        if cutlass.const_expr(self.qstage):
            qsm = smem.allocate_tensor(Float8E4M3FN, cute.make_layout((self.q_bytes,)), byte_alignment=16)
        if cutlass.const_expr(self.kcf):
            qksm = smem.allocate_tensor(BFloat16, cute.make_layout((self.nope,)), byte_alignment=16)
            wksm = smem.allocate_tensor(BFloat16, cute.make_layout((self.kc_cols * self.kc_pitch,)), byte_alignment=128)
        if cutlass.const_expr(self.wo_probe):
            wosm = smem.allocate_tensor(BFloat16, cute.make_layout((128 * 512,)), byte_alignment=128)
            wobar = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=8).iterator
            if t == 0:
                cute.arch.mbarrier_init(wobar, 1)
            cute.arch.mbarrier_init_fence()
            cute.arch.barrier()
            if cutlass.const_expr(self.wo_probe == 2):
                self.wo_issue(t, bidx, Wo, wosm, wobar)
        if cutlass.const_expr(self.tail):
            vsm = smem.allocate_tensor(BFloat16, cute.make_layout((self.latent * self.t_cols,)), byte_alignment=128)
            t_h = blk // 2                                     # the head this block merges / projects
            t_half = blk - t_h * 2                             # its 128-column half of v_dim
            # the row counter's value at entry: a multiple of nb at every call start (see __init__); the target is the
            # next multiple -- read now (pre-wait, overlapped with the gather)
            t_c0 = cute.arch.inline_ptx(K.LD_RELAXED_GPU_S32, write_only_types=[Int32], read_only_args=[(flags.iterator + m).toint()])
            t_target = (t_c0 // Int32(self.nb)) * Int32(self.nb) + Int32(self.nb)
        if cutlass.const_expr(self.kcq):
            fref = probs.iterator                              # an FP8 pointer that types the B fragments (Q is FP32 here)
        else:
            fref = Q.iterator
        if cutlass.const_expr(self.kcq or self.kcf):
            pos0 = pos[0].to(Int32)                            # this call's first new cache row (graph input)

        # ---- pre-wait: gather the block's rows. Piece q = t + i * threads is 16 bytes (q % 36) of slot
        # base + q // 36; consecutive threads read consecutive pieces of one row (coalesced). A slot is an
        # address only if 0 < sel < capacity AND slot < n[m] (AttnLogitsPHB's bound + AttnValuesTPHA's count
        # predicate); anything else reads row 0, a written prefix row. All loads issue before any store.
        if cutlass.const_expr(self.stage_direct):
            for i in cutlass.range_constexpr(self.iters):
                piece = t + i * self.threads
                tl = piece // self.pieces_per_row
                pc = piece - tl * self.pieces_per_row
                slot = base + tl
                s = sel[mi * self.topk + slot]
                act = (s > 0) & (s < self.cap) & (slot < count)
                src = cute.make_tensor((KV32.iterator + ((s if act else 0) * (self.row // 4) + pc * 4)).align(16),
                                       cute.make_layout((4,)))
                wv = cute.make_rmem_tensor((4,), Int32)
                cute.autovec_copy(src, wv)
                dst = cute.make_tensor((keys.iterator + (tl * self.pitch_w + pc * 4)).align(16),
                                       cute.make_layout((4,)))
                cute.autovec_copy(wv, dst)
        else:
            wvs = []
            dofs = []
            if cutlass.const_expr(self.kcq or self.kcf):
                late = Int32(0)                                # bit i: piece i addresses a row >= positions[0] (re-gathered
            for i in cutlass.range_constexpr(self.iters):      # after the wait; one register, not 9 offsets + 9 flags)
                piece = t + i * self.threads
                tl = piece // self.pieces_per_row
                pc = piece - tl * self.pieces_per_row
                slot = base + tl
                s = sel[mi * self.topk + slot]
                act = (s > 0) & (s < self.cap) & (slot < count)
                src = cute.make_tensor((KV32.iterator + ((s if act else 0) * (self.row // 4) + pc * 4)).align(16),
                                       cute.make_layout((4,)))
                wv = cute.make_rmem_tensor((4,), Int32)
                cute.autovec_copy(src, wv)
                wvs.append(wv)
                dofs.append(tl * self.pitch_w + pc * 4)
                if cutlass.const_expr(self.kcq or self.kcf):
                    late = late | (Int32(1 << i) if (act & (s >= pos0)) else Int32(0))
        # this lane's two logits slots of its token tile (graph inputs): the active-slot mask of the epilog
        thr = tm.get_slice(lane)
        row0, row1, k0, k1 = _lane_rows(thr)
        tile = warp // self.KH
        khalf = warp - tile * self.KH
        j0 = tile * MMA_ROWS_A + row0
        j1 = tile * MMA_ROWS_A + row1
        s0 = sel[mi * self.topk + base + j0]
        s1 = sel[mi * self.topk + base + j1]
        ok0 = (s0 >= 0) & ((base + j0) < count)
        ok1 = (s1 >= 0) & ((base + j1) < count)
        if cutlass.const_expr(not self.stage_direct):
            for i in cutlass.range_constexpr(self.iters):
                dst = cute.make_tensor((keys.iterator + dofs[i]).align(16), cute.make_layout((4,)))
                cute.autovec_copy(wvs[i], dst)
        cute.arch.barrier()                                    # the staged rows are read by every warp
        if cutlass.const_expr(self.tail and self.tail_slab == 0):
            # tail_slab=0: the w_vc slab issued right after the gather (see __init__: measured to slow the gather)
            self.tail_stage_slab(t, t_h, t_half, Wvc, vsm)
        if cutlass.const_expr(self.wo_probe == 1):
            self.wo_issue(t, bidx, Wo, wosm, wobar)
        if cutlass.const_expr(self.kcf):
            # kcf v2: stage this block's half-head weight slab (constant; 96 KB contiguous in the transposed w_kc:
            # columns khalf2 * 256 .. + 255 of head kh, 192 k each) into smem with cp.async BEFORE the wait. Piece
            # q = t + i * threads is 16 bytes (chunk q % 24) of column q // 24 -- consecutive threads read consecutive
            # global bytes (coalesced) and write consecutive chunks of one smem column (pitch 400 B).
            if blk < 2 * self.H:
                kh_pf = blk // 2
                kcol0 = (blk - kh_pf * 2) * self.kc_cols
                atom_w = cute.make_copy_atom(cpasync.CopyG2SOp(cache_mode=cpasync.LoadCacheMode.GLOBAL), BFloat16,
                                             num_bits_per_copy=128)
                for i in cutlass.range_constexpr((self.kc_cols * (self.nope // 8)) // self.threads):
                    piece = t + i * self.threads
                    pcol = piece // (self.nope // 8)
                    pch = piece - pcol * (self.nope // 8)
                    wsrc = cute.make_tensor((Wkc.iterator + ((kh_pf * self.latent + kcol0 + pcol) * self.nope + pch * 8)).align(16),
                                            cute.make_layout((8,)))
                    wdst = cute.make_tensor((wksm.iterator + (pcol * self.kc_pitch + pch * 8)).align(16),
                                            cute.make_layout((8,)))
                    cute.copy(atom_w, wsrc, wdst)
                cute.arch.cp_async_commit_group()
        if cutlass.const_expr(self.pfo):
            if bidx < self.pf_tiles:
                for i in cutlass.range_constexpr((self.pf_lines + self.threads - 1) // self.threads):
                    line = t + i * self.threads
                    if line < self.pf_lines:
                        prow = line // self.pf_lines_per_row
                        pcol = (line - prow * self.pf_lines_per_row) * 64
                        pofs = (bidx * self.o_cta_m + prow) * self.o_k + self.pf_k0 + pcol
                        cute.arch.prefetch((Wo.iterator + pofs).llvm_ptr, cache_level="L2")
        if cutlass.const_expr(IKET):
            _iket.range_pop()
            _iket.range_push("fa_pdl_wait")
        if cutlass.const_expr(K.PDL):
            cute.arch.griddepcontrol_wait()                    # the FP8 query below is the producer's (kc_mla) data
            if cutlass.const_expr(self.trig == 1):
                cute.arch.griddepcontrol_launch_dependents()
        if cutlass.const_expr(self.kcf):
            if cutlass.const_expr(IKET):
                _iket.range_pop()
                _iket.range_push("fa_kcf")
            if late != 0:                                       # rare: at most M slots per row address a new cache row
                for i in cutlass.range_constexpr(self.iters):
                    if (late >> i) & 1:
                        piece = t + i * self.threads
                        tl = piece // self.pieces_per_row
                        pc = piece - tl * self.pieces_per_row
                        sl = sel[mi * self.topk + base + tl]
                        wl = cute.make_rmem_tensor((4,), Int32)
                        cute.autovec_copy(cute.make_tensor((KV32.iterator + (sl * (self.row // 4) + pc * 4)).align(16),
                                                           cute.make_layout((4,))), wl)
                        cute.autovec_copy(wl, cute.make_tensor((keys.iterator + dofs[i]).align(16), cute.make_layout((4,))))
            fcnt = self.M * self.nb + self.M                    # this chain's counters: arrivals at fcnt + m, passages at fcnt + M + m
            if blk < 2 * self.H:
                kh = blk // 2                                   # the head this block absorbs
                khalf2 = blk - kh * 2                           # its 256 latent columns
                hd = self.nope + self.rope_b                    # 256: the per-head query width inside `v`
                if t < self.nope // 8:                          # stage q_nope[m, kh, :] (BF16) once (producer data)
                    qv = cute.make_rmem_tensor((8,), BFloat16)
                    cute.autovec_copy(cute.make_tensor((V.iterator + (m * self.v_width + kh * hd + t * 8)).align(16),
                                                       cute.make_layout((8,))), qv)
                    cute.autovec_copy(qv, cute.make_tensor((qksm.iterator + t * 8).align(16), cute.make_layout((8,))))
                cute.arch.cp_async_wait_group(0)                # this thread's weight pieces have landed ...
                cute.arch.barrier()                             # ... and everyone's, plus the staged q
                col = t // 2                                    # output latent column 256 khalf2 + col
                ksub = t - col * 2                              # K half: [96 ksub, 96 ksub + 96)
                acc = Float32(0.0)
                wbase = col * self.kc_pitch + ksub * (self.nope // 2)
                for j in cutlass.range_constexpr((self.nope // 2) // 8):
                    wv8 = cute.make_rmem_tensor((8,), BFloat16)
                    cute.autovec_copy(cute.make_tensor((wksm.iterator + (wbase + j * 8)).align(16),
                                                       cute.make_layout((8,))), wv8)
                    qv8 = cute.make_rmem_tensor((8,), BFloat16)
                    cute.autovec_copy(cute.make_tensor((qksm.iterator + (ksub * (self.nope // 2) + j * 8)).align(16),
                                                       cute.make_layout((8,))), qv8)
                    for c in cutlass.range_constexpr(8):
                        acc = acc + qv8[c].to(Float32) * wv8[c].to(Float32)
                tot = acc + cute.arch.shuffle_sync_bfly(acc, offset=1, mask=-1, mask_and_clamp=31)
                if ksub == 0:                                   # Bf16Gemm(fp8_row)'s cast chain: FP32 -> BF16 -> FP8
                    Q[m * self.q_bytes + packed_act_index(kh, khalf2 * 256 + col)] = \
                        tot.to(BFloat16).to(Float32).to(Float8E4M3FN)
                if khalf2 == 0:                                 # the head's 64 rotary columns (MlaQuery.rope_body)
                    if t < self.rope_b:
                        iv = m * self.v_width + kh * hd + self.nope + t
                        xq = V[iv].to(Float32)
                        other = V[iv ^ 1].to(Float32)
                        jr = t >> 1
                        cosv = CS[p * self.rope_b + jr]
                        sinv = CS[p * self.rope_b + self.rope_b // 2 + jr]
                        rot = (xq * cosv - other * sinv) if (t & 1) == 0 else (other * sinv + xq * cosv)
                        Q[m * self.q_bytes + packed_act_index(kh, self.latent + t)] = rot.to(Float8E4M3FN)
                cute.arch.barrier()                             # every store of this block's query bytes is issued
                if t == 0:
                    cute.arch.fence_acq_rel_gpu()               # release them at gpu scope (cumulative over the barrier)
                    cute.arch.atomic_add(flags.iterator + (fcnt + m), Int32(1), sem="acq_rel", scope="gpu")
            if t == 0:                                          # wait for the row's 2 H kc blocks (all co-resident)
                faddr = (flags.iterator + (fcnt + m)).toint()
                seen = cute.arch.inline_ptx(K.LD_RELAXED_GPU_S32, write_only_types=[Int32], read_only_args=[faddr])
                while seen < Int32(2 * self.H):
                    cute.arch.inline_ptx(K.NANOSLEEP_200)
                    seen = cute.arch.inline_ptx(K.LD_RELAXED_GPU_S32, write_only_types=[Int32], read_only_args=[faddr])
                cute.arch.fence_acq_rel_gpu()                  # acquire (thread 0; the barrier below orders the rest --
            cute.arch.barrier()                                # the cooperative-groups grid-sync pattern, one fence per CTA)
            if t == 0:                                          # re-arm by the row's LAST block through the wait
                passed = cute.arch.atomic_add(flags.iterator + (fcnt + self.M + m), Int32(1), sem="acq_rel", scope="gpu")
                if passed == Int32(self.nb - 1):
                    flags[fcnt + m] = Int32(0)
                    flags[fcnt + self.M + m] = Int32(0)
            if cutlass.const_expr(IKET):
                _iket.range_pop()
                _iket.range_push("fa_pdl_wait")
        if cutlass.const_expr(IKET):
            _iket.range_pop()
            _iket.range_push("fa_logits")

        # ---- logits: warp = (token tile, K half). B = the query chunks, A = the staged key rows through
        # ldmatrix.x4 (lane l: token l % 16 of the tile, K bytes 16 * (l // 16) of the chunk)
        idc = thr.partition_C(cute.make_identity_tensor((MMA_ROWS_A, MMA_ROWS_B)))
        c00 = idc[((0, 0), 0, 0)]
        c11 = idc[((1, 1), 0, 0)]
        h0, h1 = c00[1], c11[1]
        if cutlass.const_expr(self.kcq):
            hq = t // (self.latent // 8)
            l0 = (t - hq * (self.latent // 8)) * 8
            ps = []
            for sidx in cutlass.range_constexpr(3):
                v8 = cute.make_rmem_tensor((8,), Float32)
                cute.autovec_copy(cute.make_tensor(
                    (Q.iterator + (((m * 3 + sidx) * self.H + hq) * self.latent + l0)).align(16),
                    cute.make_layout((8,))), v8)
                ps.append(v8)
            hr = t // (self.rope_b // 8)
            g8 = t - hr * (self.rope_b // 8)
            rv = cute.make_rmem_tensor((8,), Float8E4M3FN)
            has_r = t < self.H * (self.rope_b // 8)
            if has_r:
                cute.autovec_copy(cute.make_tensor(
                    (R8.iterator + ((m * self.H + hr) * self.rope_b + g8 * 8)).align(8), cute.make_layout((8,))), rv)
            if late != 0:                                       # rare: at most M slots per row address a new cache row
                for i in cutlass.range_constexpr(self.iters):   # re-gather those pieces (sel is a graph input)
                    if (late >> i) & 1:
                        piece = t + i * self.threads
                        tl = piece // self.pieces_per_row
                        pc = piece - tl * self.pieces_per_row
                        sl = sel[mi * self.topk + base + tl]
                        wl = cute.make_rmem_tensor((4,), Int32)
                        cute.autovec_copy(cute.make_tensor((KV32.iterator + (sl * (self.row // 4) + pc * 4)).align(16),
                                                           cute.make_layout((4,))), wl)
                        cute.autovec_copy(wl, cute.make_tensor((keys.iterator + dofs[i]).align(16), cute.make_layout((4,))))
            for j in cutlass.range_constexpr(2):                # two 4-byte groups of the 8 latent bytes
                a4 = cute.make_rmem_tensor((4,), Float8E4M3FN)
                for c in cutlass.range_constexpr(4):
                    a4[c] = ((ps[0][4 * j + c] + ps[1][4 * j + c]) + ps[2][4 * j + c]).to(BFloat16).to(Float32).to(Float8E4M3FN)
                off = packed_act_index(hq, l0 + 4 * j)
                cute.autovec_copy(a4, cute.make_tensor((qsm.iterator + off).align(4), cute.make_layout((4,))))
            if has_r:
                for j in cutlass.range_constexpr(2):
                    r4 = cute.make_rmem_tensor((4,), Float8E4M3FN)
                    for c in cutlass.range_constexpr(4):
                        r4[c] = rv[4 * j + c]
                    off = packed_act_index(hr, self.latent + g8 * 8 + 4 * j)
                    cute.autovec_copy(r4, cute.make_tensor((qsm.iterator + off).align(4), cute.make_layout((4,))))
            cute.arch.barrier()
        elif cutlass.const_expr(self.qstage):
            if t < self.q_bytes // 16:
                qv = cute.make_rmem_tensor((16,), Float8E4M3FN)
                cute.autovec_copy(cute.make_tensor((Q.iterator + (m * self.q_bytes + t * 16)).align(16),
                                                   cute.make_layout((16,))), qv)
                cute.autovec_copy(qv, cute.make_tensor((qsm.iterator + t * 16).align(16), cute.make_layout((16,))))
            cute.arch.barrier()
        else:
            rBs = []
            for jj in cutlass.range_constexpr(self.kper):
                kb = khalf * self.kper + jj
                rb = tm.make_fragment_B(thr.partition_B(cute.make_tensor(fref, cute.make_layout((MMA_ROWS_B, MMA_K)))))
                srcB = cute.make_tensor((Q.iterator + ((m * self.KB + kb) * WARP + lane) * 8).align(8),
                                        cute.make_layout(((4, 2), 1, 1)))
                cute.autovec_copy(srcB, rb)
                rBs.append(rb)
        rC = tm.make_fragment_C(thr.partition_C(cute.make_tensor(partial.iterator, cute.make_layout((MMA_ROWS_A, MMA_ROWS_B)))))
        rC.fill(0.0)
        arow = (tile * MMA_ROWS_A + (lane & 15)) * self.pitch_w + (lane >> 4) * 4
        for jj in cutlass.range_constexpr(self.kper):
            kb = khalf * self.kper + jj
            if cutlass.const_expr(self.qstage):
                rbq = tm.make_fragment_B(thr.partition_B(cute.make_tensor(fref, cute.make_layout((MMA_ROWS_B, MMA_K)))))
                cute.autovec_copy(cute.make_tensor((qsm.iterator + (kb * WARP + lane) * 8).align(8),
                                                   cute.make_layout(((4, 2), 1, 1))), rbq)
            addr = (keys.iterator + (arow + kb * 8)).toint()
            w0, w1, w2, w3 = cute.arch.inline_ptx(LDSM_X4_B16, write_only_types=[Int32, Int32, Int32, Int32],
                                                  read_only_args=[addr])
            ra32 = cute.make_rmem_tensor((4,), Int32)
            ra32[0] = w0
            ra32[1] = w1
            ra32[2] = w2
            ra32[3] = w3
            ra = cute.make_tensor(cute.recast_ptr(ra32.iterator, dtype=Float8E4M3FN), cute.make_layout(((4, 2, 2), 1, 1)))
            if cutlass.const_expr(self.qstage):
                cute.gemm(tm, rC, ra, rbq, rC)
            else:
                cute.gemm(tm, rC, ra, rBs[jj], rC)
        t00 = rC[((0, 0), 0, 0)]
        t10 = rC[((1, 0), 0, 0)]
        t01 = rC[((0, 1), 0, 0)]
        t11 = rC[((1, 1), 0, 0)]
        if cutlass.const_expr(self.KH > 1):
            # fixed-order combine of the two K halves: half 1 publishes, half 0 adds (half 0 + half 1)
            if khalf == 1:
                base4 = (tile * WARP + lane) * 4
                lpart[base4 + 0] = t00
                lpart[base4 + 1] = t10
                lpart[base4 + 2] = t01
                lpart[base4 + 3] = t11
            cute.arch.barrier()
        sc = Float32(self.scale)
        neg = Float32(NEG_BIG)
        if khalf == 0:
            if cutlass.const_expr(self.KH > 1):
                base4 = (tile * WARP + lane) * 4
                t00 = t00 + lpart[base4 + 0]
                t10 = t10 + lpart[base4 + 1]
                t01 = t01 + lpart[base4 + 2]
                t11 = t11 + lpart[base4 + 3]
            v00 = (t00 * sc) if ok0 else neg
            v10 = (t10 * sc) if ok0 else neg
            v01 = (t01 * sc) if ok1 else neg
            v11 = (t11 * sc) if ok1 else neg
            if cutlass.const_expr(self.logits_swizzle):
                lg[h0 * self.tok + (j0 ^ ((h0 // 2) * 8))] = v00
                lg[h1 * self.tok + (j0 ^ ((h1 // 2) * 8))] = v10
                lg[h0 * self.tok + (j1 ^ ((h0 // 2) * 8))] = v01
                lg[h1 * self.tok + (j1 ^ ((h1 // 2) * 8))] = v11
            else:
                lg[h0 * self.tok + j0] = v00
                lg[h1 * self.tok + j0] = v10
                lg[h0 * self.tok + j1] = v01
                lg[h1 * self.tok + j1] = v11
        cute.arch.barrier()
        if cutlass.const_expr(IKET):
            _iket.range_pop()
            _iket.range_push("fa_softmax")

        # ---- block-local softmax, one warp per head: m_block, e = exp(l - m_block) over the active slots,
        # s_block = 448 * sum e; the three FP8 digits of e * 448 in the lane-packed B layout (AttnSoftmaxDigits'
        # split, instruction for instruction: digit = FP8(rem), rem = (rem - digit) * 16)
        if warp < self.H:
            h = warp
            xs = []
            xmax = neg
            for c in cutlass.range_constexpr(self.per_lane):
                if cutlass.const_expr(self.logits_swizzle):
                    x = lg[h * self.tok + ((lane + c * WARP) ^ ((h // 2) * 8))]
                else:
                    x = lg[h * self.tok + lane + c * WARP]
                xs.append(x)
                xmax = x if x > xmax else xmax
            wmax = cute.arch.warp_redux_sync(xmax, "fmax")
            es = []
            esum = Float32(0.0)
            for c in cutlass.range_constexpr(self.per_lane):
                e = cute.math.exp(xs[c] - wmax)
                e = e if xs[c] > Float32(-1.0e38) else Float32(0.0)      # masked slots hold NEG_BIG exactly
                es.append(e)
                esum = esum + e
            tot = cute.arch.warp_reduction(esum, operator.add) * Float32(FP8_MAX)
            if lane == 0:
                stats[((m * self.nb + blk) * self.H + h) * 2] = wmax
                stats[((m * self.nb + blk) * self.H + h) * 2 + 1] = tot
            for c in cutlass.range_constexpr(self.per_lane):
                rem = es[c] * Float32(FP8_MAX)
                at = packed_act_index(h, lane + c * WARP)
                for dg in cutlass.range_constexpr(self.digits):
                    a8 = rem.to(Float8E4M3FN)
                    probs[dg * (self.R * 256) + at] = a8
                    rem = (rem - a8.to(Float32)) * Float32(16.0)
        cute.arch.barrier()
        if cutlass.const_expr(K.PDL and self.trig == 2):
            cute.arch.griddepcontrol_launch_dependents()
        if cutlass.const_expr(IKET):
            _iket.range_pop()
            _iket.range_push("fa_pv")

        # ---- P x V: warp w owns latent tiles w, w + 16; A = the staged rows transposed by LDSM_T_B8 (lane l
        # addresses the 16 latent bytes of token kb * 32 + l), B = the digit planes from shared memory
        pbase = (m * self.nb + blk) * self.H * self.latent
        for i in cutlass.range_constexpr(self.dper):
            dt = warp + i * self.warps
            rCs = []
            for dg in cutlass.range_constexpr(self.digits):
                rc = tm.make_fragment_C(thr.partition_C(cute.make_tensor(partial.iterator, cute.make_layout((MMA_ROWS_A, MMA_ROWS_B)))))
                rc.fill(0.0)
                rCs.append(rc)
            for kb in cutlass.range_constexpr(self.R):
                addr = (keys.iterator + ((kb * WARP + lane) * self.pitch_w + dt * 4)).toint()
                w0, w1, w2, w3 = cute.arch.inline_ptx(LDSM_T_B8, write_only_types=[Int32, Int32, Int32, Int32],
                                                      read_only_args=[addr])
                ra32 = cute.make_rmem_tensor((4,), Int32)
                ra32[0] = w0
                ra32[1] = w1
                ra32[2] = w2
                ra32[3] = w3
                ra = cute.make_tensor(cute.recast_ptr(ra32.iterator, dtype=Float8E4M3FN), cute.make_layout(((4, 2, 2), 1, 1)))
                for dg in cutlass.range_constexpr(self.digits):
                    rb = tm.make_fragment_B(thr.partition_B(cute.make_tensor(fref, cute.make_layout((MMA_ROWS_B, MMA_K)))))
                    srcB = cute.make_tensor((probs.iterator + (dg * (self.R * 256) + (kb * WARP + lane) * 8)).align(8),
                                            cute.make_layout(((4, 2), 1, 1)))
                    cute.autovec_copy(srcB, rb)
                    cute.gemm(tm, rCs[dg], ra, rb, rCs[dg])
            # digits -> one float32 per accumulator: (p * 448) . V = C1 + C2 / 16 + C3 / 256
            for a in cutlass.range_constexpr(2):
                for bb in cutlass.range_constexpr(2):
                    val = rCs[0][((a, bb), 0, 0)]
                    for dg in cutlass.range_constexpr(1, self.digits):
                        val = val + rCs[dg][((a, bb), 0, 0)] * Float32(1.0 / 16.0 ** dg)
                    hh = h0 if a == 0 else h1
                    dd = dt * MMA_ROWS_A + (row0 if bb == 0 else row1)
                    partial[pbase + hh * self.latent + dd] = val
        if cutlass.const_expr(self.wo_probe == 3):
            self.wo_issue(t, bidx, Wo, wosm, wobar)            # after the P x V stores: overlaps where a tail's barrier would be
            if cutlass.const_expr(IKET):
                _iket.range_pop()
                _iket.range_push("fa_wosleep")
            for i in cutlass.range(13, unroll=1):              # ~1.3 us of nanosleep standing in for the row barrier's wait
                cute.arch.inline_ptx("nanosleep.u32 100;")
            if cutlass.const_expr(IKET):
                _iket.range_pop()
                _iket.range_push("fa_pv")                      # (re-pushed so the pop below pairs)
        if cutlass.const_expr(self.wo_probe):
            if cutlass.const_expr(IKET):
                _iket.range_pop()
                _iket.range_push("fa_wowait")
            cute.arch.mbarrier_wait(wobar, 0)                  # the W_o slice has landed in smem (nothing reads it)
            if cutlass.const_expr(IKET):
                _iket.range_pop()
                _iket.range_push("fa_wodone")
        if cutlass.const_expr(self.tail):
            if cutlass.const_expr(IKET):
                _iket.range_pop()
                _iket.range_push("fa_rowbar")
            if cutlass.const_expr(self.tail_slab == 1):
                # tail_slab=1: the slab's 128 KB cross L2 -> SM while this block waits at the row barrier (constant weights)
                self.tail_stage_slab(t, t_h, t_half, Wvc, vsm)
            # ---- the row barrier (see __init__): release this block's partial / statistics stores, arrive, wait for the row
            cute.arch.barrier()                                # every thread's stores are issued (CTA-ordered before the release)
            if t == 0:
                cute.arch.inline_ptx("red.release.gpu.global.add.s32 [{$r0}], 1;", read_only_args=[(flags.iterator + m).toint()])
                taddr = (flags.iterator + m).toint()
                seen = cute.arch.inline_ptx(K.LD_RELAXED_GPU_S32, write_only_types=[Int32], read_only_args=[taddr])
                spins = Int32(0)
                while (seen < t_target) & (spins < Int32(1 << 22)):
                    cute.arch.inline_ptx(K.NANOSLEEP_100)
                    seen = cute.arch.inline_ptx(K.LD_RELAXED_GPU_S32, write_only_types=[Int32], read_only_args=[taddr])
                    spins = spins + Int32(1)
                if seen < t_target:
                    cute.arch.inline_ptx("trap;")               # development bound: a hang becomes a gate failure
                seen = cute.arch.inline_ptx("ld.acquire.gpu.global.s32 {$w0}, [{$r0}];", write_only_types=[Int32],
                                            read_only_args=[taddr])   # acquire: the row's stores (synchronizes with the reds)
            cute.arch.barrier()                                # thread 0's acquire orders the other warps' loads below
            if cutlass.const_expr(IKET):
                _iket.range_pop()
                _iket.range_push("fa_merge")
            # ---- merge head t_h of row m from the row's nb partials (MergeVcRange's combine), scratch aliased on `keys`
            red = cute.make_tensor(cute.recast_ptr(keys.iterator, dtype=Float32), cute.make_layout((self.t_G * self.latent,)))
            csf = cute.make_tensor(cute.recast_ptr(keys.iterator, dtype=Float32) + self.t_G * self.latent, cute.make_layout((self.latent,)))
            red2 = cute.make_tensor(cute.recast_ptr(keys.iterator, dtype=Float32) + (self.t_G + 1) * self.latent,
                                    cute.make_layout((self.warps * 64 * self.t_tiles,)))
            if cutlass.const_expr(self.tail_mma):
                cs16 = cute.make_tensor(cute.recast_ptr(keys.iterator, dtype=BFloat16) + 2 * ((self.t_G + 1) * self.latent + self.warps * 64 * self.t_tiles),
                                        cute.make_layout((2 * self.latent + 16,)))
            nba_t = (count + (self.tok - 1)) // self.tok       # active blocks of this row (>= 1)
            ok_t = lane < nba_t
            ib_t = lane if ok_t else (nba_t - 1)
            at_t = ((m * self.nb + ib_t) * self.H + t_h) * 2
            bg_t = warp // (self.warps // self.t_G)
            dqi_t = (warp - bg_t * (self.warps // self.t_G)) * WARP + lane
            vs_t = []
            for j in cutlass.range_constexpr(self.t_per_g):
                b_t = bg_t * self.t_per_g + j
                ibj_t = b_t if b_t < nba_t else (nba_t - 1)
                v4_t = cute.make_rmem_tensor((4,), Float32)
                cute.autovec_copy(cute.make_tensor((partial.iterator + (((m * self.nb + ibj_t) * self.H + t_h) * self.latent + dqi_t * 4)).align(16),
                                                   cute.make_layout((4,))), v4_t)
                vs_t.append(v4_t)
            mv_t = stats[at_t]
            sv_t = stats[at_t + 1]
            mv_t = mv_t if ok_t else neg
            mx_t = cute.arch.warp_redux_sync(mv_t, "fmax")
            w_t = cute.math.exp(mv_t - mx_t)
            w_t = w_t if ok_t else Float32(0.0)
            den_t = cute.arch.warp_reduction(w_t * sv_t, operator.add)
            inv_t = Float32(1.0) / den_t
            acc_t = cute.make_rmem_tensor((4,), Float32)
            acc_t.fill(0.0)
            for j in cutlass.range_constexpr(self.t_per_g):
                wj_t = cute.arch.shuffle_sync(w_t, offset=bg_t * self.t_per_g + j)
                for i in cutlass.range_constexpr(4):
                    acc_t[i] = acc_t[i] + wj_t * vs_t[j][i]
            cute.autovec_copy(acc_t, cute.make_tensor((red.iterator + (bg_t * self.latent + dqi_t * 4)).align(16), cute.make_layout((4,))))
            cute.arch.barrier()
            if t < self.t_dq:
                gs_t = []
                for g in cutlass.range_constexpr(self.t_G):
                    g4_t = cute.make_rmem_tensor((4,), Float32)
                    cute.autovec_copy(cute.make_tensor((red.iterator + (g * self.latent + t * 4)).align(16), cute.make_layout((4,))), g4_t)
                    gs_t.append(g4_t)
                c4_t = cute.make_rmem_tensor((4,), Float32)
                for i in cutlass.range_constexpr(4):
                    s_t = gs_t[0][i]
                    for g in cutlass.range_constexpr(1, self.t_G):
                        s_t = s_t + gs_t[g][i]
                    c4_t[i] = (s_t * inv_t).to(BFloat16).to(Float32)   # the BF16 `compp` value, exact in FP32
                cute.autovec_copy(c4_t, cute.make_tensor((csf.iterator + t * 4).align(16), cute.make_layout((4,))))
                if cutlass.const_expr(self.tail_mma):
                    c4h_t = cute.make_rmem_tensor((4,), BFloat16)
                    for i in cutlass.range_constexpr(4):
                        c4h_t[i] = c4_t[i].to(BFloat16)
                    cute.autovec_copy(c4h_t, cute.make_tensor((cs16.iterator + t * 4).align(8), cute.make_layout((4,))))
            if cutlass.const_expr(self.tail_mma):
                if t < (self.latent + 16) // 2:                # the zero region of cs16 (rows g > 0 of the A tile)
                    cs16[self.latent + 2 * t] = Float32(0.0).to(BFloat16)
                    cs16[self.latent + 2 * t + 1] = Float32(0.0).to(BFloat16)
            if cutlass.const_expr(IKET):
                _iket.range_pop()
                _iket.range_push("fa_vwait")
            cute.arch.cp_async_wait_group(0)                   # this thread's slab pieces have landed
            cute.arch.barrier()                                # ... and everyone's, plus `cs`
            if cutlass.const_expr(IKET):
                _iket.range_pop()
                _iket.range_push("fa_proj")
            # ---- the projection of this block's 128 columns: MergeVcRange's scalar form (thread: 8 k x 8 columns, two
            # 64-column tiles in sequence, K-slice combine by shuffles + a fixed-order 16-warp sum) or the tensor-core form
            ks_t = t // 8
            cg_t = t - ks_t * 8
            ybase_t = m * (self.H * self.v_dim) + t_h * self.v_dim + t_half * self.t_cols
            if cutlass.const_expr(self.tail_mma):
                # warp w -> tile w // 8, columns 8 (w % 8) .. + 7; mma.sync m16n8k16, A = cs16 (row 0 real), B via ldmatrix
                # off the (unswizzled, 256-byte pitch) slab -- NOTE: 8-way bank conflicts on the ldmatrix (priced, not fixed)
                mt_t = warp // 8
                mcg_t = warp - mt_t * 8
                g_t = lane >> 2
                c_t = lane & 3
                is_row0_t = g_t == Int32(0)
                abase_t = (2 * c_t) if is_row0_t else Int32(self.latent)
                accs_t = []
                rCs_t = []
                for ch in cutlass.range_constexpr(4):
                    a4_t = cute.make_rmem_tensor((4,), Float32)
                    a4_t.fill(0.0)
                    accs_t.append(a4_t)
                    rCs_t.append(cute.make_tensor(a4_t.iterator, cute.make_layout(((2, 2), 1, 1))))
                a8s_t = []
                rAs_t = []
                for ch in cutlass.range_constexpr(4):
                    a8_t = cute.make_rmem_tensor((8,), BFloat16)
                    a8_t.fill(0.0)
                    a8s_t.append(a8_t)
                    rAs_t.append(cute.make_tensor(a8_t.iterator, cute.make_layout(((2, 2, 2), 1, 1))))
                for k0 in cutlass.range_constexpr(0, self.latent, 4 * K.BF_K):
                    ws_t = []
                    for q in cutlass.range_constexpr(2):
                        kr_t = k0 + q * 2 * K.BF_K + lane
                        addr_t = (vsm.iterator + (kr_t * self.t_cols + mt_t * 64 + mcg_t * 8)).toint()
                        w0, w1, w2, w3 = cute.arch.inline_ptx(LDSM_X4_T_B16, write_only_types=[Int32, Int32, Int32, Int32],
                                                              read_only_args=[addr_t])
                        ws_t.append((w0, w1))
                        ws_t.append((w2, w3))
                    for sx in cutlass.range_constexpr(4):
                        kb_t = k0 + sx * K.BF_K
                        a8_t = a8s_t[sx]
                        cute.autovec_copy(cute.make_tensor((cs16.iterator + (abase_t + kb_t)).align(4), cute.make_layout((2,))),
                                          cute.make_tensor(a8_t.iterator.align(4), cute.make_layout((2,))))
                        cute.autovec_copy(cute.make_tensor((cs16.iterator + (abase_t + kb_t + 8)).align(4), cute.make_layout((2,))),
                                          cute.make_tensor((a8_t.iterator + 4).align(4), cute.make_layout((2,))))
                        b32_t = cute.make_rmem_tensor((2,), Int32)
                        b32_t[0] = ws_t[sx][0]
                        b32_t[1] = ws_t[sx][1]
                        rB_t = cute.make_tensor(cute.recast_ptr(b32_t.iterator, dtype=BFloat16), cute.make_layout(((2, 2), 1, 1)))
                        cute.gemm(tmb, rCs_t[sx], rAs_t[sx], rB_t, rCs_t[sx])
                if is_row0_t:
                    o0_t = accs_t[0][0]
                    o1_t = accs_t[0][1]
                    for ch in cutlass.range_constexpr(1, 4):
                        o0_t = o0_t + accs_t[ch][0]
                        o1_t = o1_t + accs_t[ch][1]
                    Y[ybase_t + mt_t * 64 + mcg_t * 8 + 2 * c_t] = o0_t.to(BFloat16)
                    Y[ybase_t + mt_t * 64 + mcg_t * 8 + 2 * c_t + 1] = o1_t.to(BFloat16)
            else:
                for tt in cutlass.range_constexpr(self.t_tiles):
                    acc8_t = cute.make_rmem_tensor((8,), Float32)
                    acc8_t.fill(0.0)
                    for i in cutlass.range(8, unroll=1):
                        k_t = ks_t * 8 + i
                        wv_t = cute.make_rmem_tensor((8,), BFloat16)
                        cute.autovec_copy(cute.make_tensor((vsm.iterator + (k_t * self.t_cols + tt * 64 + cg_t * 8)).align(16),
                                                           cute.make_layout((8,))), wv_t)
                        c_t = csf[k_t]
                        for j in cutlass.range_constexpr(8):
                            acc8_t[j] = acc8_t[j] + c_t * wv_t[j].to(Float32)
                    for j in cutlass.range_constexpr(8):
                        v_t = acc8_t[j]
                        v_t = v_t + cute.arch.shuffle_sync_bfly(v_t, offset=8, mask=-1, mask_and_clamp=31)
                        v_t = v_t + cute.arch.shuffle_sync_bfly(v_t, offset=16, mask=-1, mask_and_clamp=31)
                        if lane < 8:
                            red2[(tt * self.warps + warp) * 64 + lane * 8 + j] = v_t
                cute.arch.barrier()
                if t < 64 * self.t_tiles:
                    tto_t = t // 64
                    tc_t = t - tto_t * 64
                    out_t = Float32(0.0)
                    for sx in cutlass.range_constexpr(self.warps):   # fixed order over the 16 warps
                        out_t = out_t + red2[(tto_t * self.warps + sx) * 64 + tc_t]
                    Y[ybase_t + tto_t * 64 + tc_t] = out_t.to(BFloat16)
        if cutlass.const_expr(self.gbar):
            if cutlass.const_expr(IKET):
                _iket.range_pop()
                _iket.range_push("fa_gbar")
            gb_cnt = self.M * self.nb + 2 * self.M
            gb_target = Int32(self.M) if self.gbar == 2 else Int32(self.M * self.nb)
            if cutlass.const_expr(IKET):
                _iket.range_push("gb_fence")                   # CTA barrier + the gpu-scope release fence
            cute.arch.barrier()                                # every thread's partial / statistics stores are issued
            if t == 0:
                cute.arch.fence_acq_rel_gpu()                  # release them at gpu scope (cumulative over the barrier)
            if cutlass.const_expr(IKET):
                _iket.range_pop()
                _iket.range_push("gb_arrive")                  # the arrival atomic(s)
            if t == 0:
                if cutlass.const_expr(self.gbar == 2):
                    # tree: 16 arrivals per row word (16 same-address atomics instead of 144), the row's LAST block
                    # re-arms the row word and arrives at the root
                    prev = cute.arch.atomic_add(flags.iterator + m, Int32(1), sem="acq_rel", scope="gpu")
                    if prev == Int32(self.nb - 1):
                        flags[m] = Int32(0)
                        cute.arch.atomic_add(flags.iterator + gb_cnt, Int32(1), sem="acq_rel", scope="gpu")
                else:
                    cute.arch.atomic_add(flags.iterator + gb_cnt, Int32(1), sem="acq_rel", scope="gpu")
            if cutlass.const_expr(IKET):
                _iket.range_pop()
                _iket.range_push("gb_poll")                    # the wait for the last arrival (skew + poll latency)
            if t == 0:
                gaddr = (flags.iterator + gb_cnt).toint()
                seen = cute.arch.inline_ptx(K.LD_RELAXED_GPU_S32, write_only_types=[Int32], read_only_args=[gaddr])
                spins = Int32(0)
                while (seen < gb_target) & (spins < Int32(1 << 22)):
                    cute.arch.inline_ptx(K.NANOSLEEP_200)
                    seen = cute.arch.inline_ptx(K.LD_RELAXED_GPU_S32, write_only_types=[Int32], read_only_args=[gaddr])
                    spins = spins + Int32(1)
                if seen < gb_target:
                    cute.arch.inline_ptx("trap;")               # development bound: a hang becomes a gate failure
            if cutlass.const_expr(IKET):
                _iket.range_pop()
                _iket.range_push("gb_acquire")                 # the acquire fence + the CTA barrier
            if t == 0:
                cute.arch.fence_acq_rel_gpu()                  # acquire every block's stores (thread 0; the barrier orders the rest)
            cute.arch.barrier()
            if cutlass.const_expr(IKET):
                _iket.range_pop()
            if t == 0:                                         # re-arm by the LAST block through the wait
                passed = cute.arch.atomic_add(flags.iterator + (gb_cnt + 1), Int32(1), sem="acq_rel", scope="gpu")
                if passed == Int32(self.M * self.nb - 1):
                    flags[gb_cnt] = Int32(0)
                    flags[gb_cnt + 1] = Int32(0)
        if cutlass.const_expr(self.flag):
            if cutlass.const_expr(IKET):
                _iket.range_pop()
                _iket.range_push("fa_flag")
            cute.arch.barrier()
            if t == 0:
                cute.arch.fence_acq_rel_gpu()
                cute.arch.atomic_add(flags.iterator + m, Int32(1), sem="acq_rel", scope="gpu")
        if cutlass.const_expr(IKET):
            _iket.range_pop()
            _iket.range_pop()


    @cute.jit
    def wo_issue(self, t: Int32, bidx: Int32, Wo: cute.Tensor, wosm: cute.Tensor, wobar):
        """wo_probe: thread 0 arms the mbarrier for 128 KB and issues 128 bulk copies of 1 KB -- row r of this block's
        W_o slice (rows 128 (bidx % 48) + r of the raw [6144, 2048] matrix, elements 512 (bidx % 4) .. + 511) into
        `wosm[r * 512 ..]`. Asynchronous; completion on `wobar` phase 0."""
        if t == 0:
            atom_b = cute.make_copy_atom(cpasync.CopyBulkG2SOp(), BFloat16, num_bits_per_copy=512 * 16)
            cute.arch.mbarrier_arrive_and_expect_tx(wobar, 128 * 1024)
            rt = bidx % Int32(48)
            kq = bidx % Int32(4)
            for r in cutlass.range(128, unroll=4):
                gsrc = cute.make_tensor((Wo.iterator + ((rt * 128 + r) * 2048 + kq * 512)).align(16), cute.make_layout((512,)))
                sdst = cute.make_tensor((wosm.iterator + r * 512).align(16), cute.make_layout((512,)))
                cute.copy(atom_b, gsrc, sdst, mbar_ptr=wobar)

    @cute.jit
    def tail_stage_slab(self, t: Int32, t_h: Int32, t_half: Int32, Wvc: cute.Tensor, vsm: cute.Tensor):
        """tail: this block's w_vc slab -- w_vc[h][k][half * 128 .. + 127], k < 512 -- into `vsm` by cp.async: 16 pieces of
        16 B per thread, consecutive threads on consecutive 16-byte chunks of one 256-byte row segment (coalesced), smem row
        pitch 256 B (tile tt = columns tt * 64 .. + 63 = chunks 8 tt .. 8 tt + 7). One commit group; waited before the
        projection."""
        atom_v = cute.make_copy_atom(cpasync.CopyG2SOp(cache_mode=cpasync.LoadCacheMode.GLOBAL), BFloat16,
                                     num_bits_per_copy=128)
        for i in cutlass.range_constexpr((self.latent * self.t_cols // 8) // self.threads):   # 16
            piece = t + i * self.threads                       # 16-byte chunk index in [k][16 chunks]
            vk = piece // 16
            vc = piece - vk * 16
            vsrc = cute.make_tensor((Wvc.iterator + ((t_h * self.latent + vk) * self.v_dim + t_half * self.t_cols + vc * 8)).align(16),
                                    cute.make_layout((8,)))
            vdst = cute.make_tensor((vsm.iterator + (vk * self.t_cols + vc * 8)).align(16), cute.make_layout((8,)))
            cute.copy(atom_v, vsrc, vdst)
        cute.arch.cp_async_commit_group()


class FusedAttnOnlineRange:
    """Online tile variant used as an M=6 occupancy probe."""

    def __init__(self, M: int, H: int, row_bytes: int, latent: int, topk: int, cap: int, scale: float,
                 tok: int = 64, digits: int = 3):
        assert M in (6, 9) and H == MMA_ROWS_B and row_bytes == 576 and latent == 512
        assert tok in (64, 128) and topk % tok == 0 and digits == 3
        assert cap > 0 and cap % 64 == 0
        self.M, self.H, self.row, self.latent, self.topk, self.cap = M, H, row_bytes, latent, topk, cap
        self.scale, self.tok, self.digits = scale, tok, digits
        self.nb = topk // tok
        self.threads = 512
        self.warps = 16
        self.group_tok = 32
        self.groups = tok // self.group_tok
        self.pitch_w = row_bytes // 4 + 4
        self.pieces_per_row = row_bytes // 16
        self.group_pieces = self.group_tok * self.pieces_per_row
        self.gather_iters = (self.group_pieces + self.threads - 1) // self.threads
        assert self.gather_iters == 3
        self.KB = row_bytes // MMA_K
        assert self.KB == 18 and self.KB % 2 == 0
        self.kper = self.KB // 2
        self.TT = self.group_tok // MMA_ROWS_A
        assert self.TT == 2
        self.dtiles = latent // MMA_ROWS_A
        assert self.dtiles % self.warps == 0
        self.dper = self.dtiles // self.warps
        self.R = self.group_tok // MMA_K
        assert self.R == 1
        # One 32-slot key tile, logits, three FP8 digit planes, the two K-half
        # combine buffers, and one FP32 running partial for every head/dimension.
        keys_b = self.group_tok * self.pitch_w * 4
        logits_b = self.H * self.tok * 4
        probs_b = self.digits * self.R * 256
        lpart_b = self.TT * WARP * 4 * 4
        accum_b = self.H * self.latent * 4
        scalars_b = self.H * 5 * 4                    # run/previous/tile max + run/tile sum
        self.smem_bytes = keys_b + logits_b + probs_b + lpart_b + accum_b + scalars_b + 1024

    @cute.jit
    def __call__(self, Q: cute.Tensor, KV32: cute.Tensor, sel: cute.Tensor, pos: cute.Tensor,
                 partial: cute.Tensor, stats: cute.Tensor, Wo: cute.Tensor, stream):
        tm = cute.make_tiled_mma(_fp8_mma_op())
        self.kernel(Q, KV32, sel, pos, partial, stats, tm).launch(
            grid=[self.M * self.nb, 1, 1], block=[self.threads, 1, 1],
            smem=self.smem_bytes, stream=stream, use_pdl=K.PDL)

    @cute.kernel
    def kernel(self, Q: cute.Tensor, KV32: cute.Tensor, sel: cute.Tensor, pos: cute.Tensor,
               partial: cute.Tensor, stats: cute.Tensor, tm: cute.TiledMma):
        if cutlass.const_expr(K.PDL):
            cute.arch.griddepcontrol_launch_dependents()
        t, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        lane, warp = cute.arch.lane_idx(), cute.arch.warp_idx()
        m = bidx // self.nb
        blk = bidx - m * self.nb
        base = blk * self.tok
        p = pos[m].to(Int32)
        count = (p + 1) if (p + 1) < self.topk else Int32(self.topk)

        smem = cutlass.utils.SmemAllocator()
        keys = smem.allocate_tensor(Int32, cute.make_layout((self.group_tok * self.pitch_w,)), byte_alignment=16)
        all_lg = smem.allocate_tensor(Float32, cute.make_layout((self.H * self.tok,)), byte_alignment=16)
        probs = smem.allocate_tensor(Float8E4M3FN, cute.make_layout((self.digits * self.R * 256,)), byte_alignment=16)
        lpart = smem.allocate_tensor(Float32, cute.make_layout((self.TT * WARP * 4,)), byte_alignment=16)
        accum = smem.allocate_tensor(Float32, cute.make_layout((self.H * self.latent,)), byte_alignment=16)
        run_m = smem.allocate_tensor(Float32, cute.make_layout((self.H,)), byte_alignment=16)
        run_s = smem.allocate_tensor(Float32, cute.make_layout((self.H,)), byte_alignment=16)
        prev_m = smem.allocate_tensor(Float32, cute.make_layout((self.H,)), byte_alignment=16)
        tile_m = smem.allocate_tensor(Float32, cute.make_layout((self.H,)), byte_alignment=16)
        tile_s = smem.allocate_tensor(Float32, cute.make_layout((self.H,)), byte_alignment=16)

        neg = Float32(NEG_BIG)
        if t < self.H:
            run_m[t] = neg
            run_s[t] = Float32(0.0)
        # The output mapping is the same as FusedAttnRange's P x V mapping.  Each
        # lane owns a disjoint pair of heads and latent coordinates, so each
        # accumulator element is initialized exactly once.
        thr = tm.get_slice(lane)
        row0, row1, k0, k1 = _lane_rows(thr)
        idc = thr.partition_C(cute.make_identity_tensor((MMA_ROWS_A, MMA_ROWS_B)))
        c00 = idc[((0, 0), 0, 0)]
        c11 = idc[((1, 1), 0, 0)]
        h0, h1 = c00[1], c11[1]
        for i in cutlass.range_constexpr(self.dper):
            dt = warp + i * self.warps
            d0 = dt * MMA_ROWS_A + row0
            d1 = dt * MMA_ROWS_A + row1
            accum[h0 * self.latent + d0] = Float32(0.0)
            accum[h0 * self.latent + d1] = Float32(0.0)
            accum[h1 * self.latent + d0] = Float32(0.0)
            accum[h1 * self.latent + d1] = Float32(0.0)

        for g in cutlass.range_constexpr(self.groups):
            # Gather one 32-slot tile.  The final three threads have no piece in
            # the 1152-byte tile and skip the load/store entirely.
            for i in cutlass.range_constexpr(self.gather_iters):
                piece = t + i * self.threads
                valid_piece = piece < self.group_pieces
                safe_piece = piece if valid_piece else 0
                tl = safe_piece // self.pieces_per_row
                pc = safe_piece - tl * self.pieces_per_row
                if valid_piece:
                    slot = base + g * self.group_tok + tl
                    s = sel[m * self.topk + slot]
                    act = (s > 0) & (s < self.cap) & (slot < count)
                    src = cute.make_tensor((KV32.iterator + ((s if act else 0) * (self.row // 4) + pc * 4)).align(16),
                                           cute.make_layout((4,)))
                    wv = cute.make_rmem_tensor((4,), Int32)
                    cute.autovec_copy(src, wv)
                    dst = cute.make_tensor((keys.iterator + (tl * self.pitch_w + pc * 4)).align(16),
                                           cute.make_layout((4,)))
                    cute.autovec_copy(wv, dst)
            cute.arch.barrier()

            # Four warps cover the two 16-token tiles and two K halves.  The
            # remaining warps are deliberately idle for this short logits pass;
            # they take part in softmax/P x V below.
            if warp < 4:
                tile = warp // 2
                khalf = warp - tile * 2
                j0 = tile * MMA_ROWS_A + row0
                j1 = tile * MMA_ROWS_A + row1
                s0 = sel[m * self.topk + base + g * self.group_tok + j0]
                s1 = sel[m * self.topk + base + g * self.group_tok + j1]
                ok0 = (s0 >= 0) & ((base + g * self.group_tok + j0) < count)
                ok1 = (s1 >= 0) & ((base + g * self.group_tok + j1) < count)
                rC = tm.make_fragment_C(thr.partition_C(cute.make_tensor(partial.iterator,
                                                                          cute.make_layout((MMA_ROWS_A, MMA_ROWS_B)))))
                rC.fill(0.0)
                for jj in cutlass.range_constexpr(self.kper):
                    kb = khalf * self.kper + jj
                    rb = tm.make_fragment_B(thr.partition_B(cute.make_tensor(Q.iterator,
                                                                               cute.make_layout((MMA_ROWS_B, MMA_K)))))
                    srcB = cute.make_tensor((Q.iterator + ((m * self.KB + kb) * WARP + lane) * 8).align(8),
                                            cute.make_layout(((4, 2), 1, 1)))
                    cute.autovec_copy(srcB, rb)
                    arow = (tile * MMA_ROWS_A + (lane & 15)) * self.pitch_w + (lane >> 4) * 4
                    addr = (keys.iterator + (arow + kb * 8)).toint()
                    w0, w1, w2, w3 = cute.arch.inline_ptx(
                        LDSM_X4_B16, write_only_types=[Int32, Int32, Int32, Int32], read_only_args=[addr])
                    ra32 = cute.make_rmem_tensor((4,), Int32)
                    ra32[0], ra32[1], ra32[2], ra32[3] = w0, w1, w2, w3
                    ra = cute.make_tensor(cute.recast_ptr(ra32.iterator, dtype=Float8E4M3FN),
                                          cute.make_layout(((4, 2, 2), 1, 1)))
                    cute.gemm(tm, rC, ra, rb, rC)
                t00 = rC[((0, 0), 0, 0)]
                t10 = rC[((1, 0), 0, 0)]
                t01 = rC[((0, 1), 0, 0)]
                t11 = rC[((1, 1), 0, 0)]
                if khalf == 1:
                    at = (tile * WARP + lane) * 4
                    lpart[at + 0] = t00
                    lpart[at + 1] = t10
                    lpart[at + 2] = t01
                    lpart[at + 3] = t11
                cute.arch.barrier()
                if khalf == 0:
                    at = (tile * WARP + lane) * 4
                    t00 = t00 + lpart[at + 0]
                    t10 = t10 + lpart[at + 1]
                    t01 = t01 + lpart[at + 2]
                    t11 = t11 + lpart[at + 3]
                    sc = Float32(self.scale)
                    all_lg[h0 * self.tok + g * self.group_tok + j0] = (t00 * sc) if ok0 else neg
                    all_lg[h1 * self.tok + g * self.group_tok + j0] = (t10 * sc) if ok0 else neg
                    all_lg[h0 * self.tok + g * self.group_tok + j1] = (t01 * sc) if ok1 else neg
                    all_lg[h1 * self.tok + g * self.group_tok + j1] = (t11 * sc) if ok1 else neg
            else:
                cute.arch.barrier()
            cute.arch.barrier()

        # Compute the block-wide max and sum from all saved logits before making
        # any FP8 digits.  This preserves FusedAttnRange's block-local precision
        # class while still retaining only one key tile at a time.
        if warp < self.H:
            h = warp
            xmax = neg
            for g in cutlass.range_constexpr(self.groups):
                slot = base + g * self.group_tok + lane
                x = all_lg[h * self.tok + g * self.group_tok + lane]
                ok = (slot < count) & (sel[m * self.topk + slot] >= 0)
                x = x if ok else neg
                xmax = x if x > xmax else xmax
            wmax = cute.arch.warp_redux_sync(xmax, "fmax")
            esum = Float32(0.0)
            for g in cutlass.range_constexpr(self.groups):
                slot = base + g * self.group_tok + lane
                x = all_lg[h * self.tok + g * self.group_tok + lane]
                ok = (slot < count) & (sel[m * self.topk + slot] >= 0)
                e = cute.math.exp(x - wmax)
                e = e if ok else Float32(0.0)
                esum = esum + e
            total = cute.arch.warp_reduction(esum, operator.add)
            if lane == 0:
                run_m[h] = wmax
                run_s[h] = total * Float32(FP8_MAX)
        cute.arch.barrier()

        # Re-gather each tile for P x V in the original slot order.  Keeping the
        # order of the two 32-token chunks matches the fixed-order MMA reduction
        # used by the ordinary tok=64 path; the extra gather is the diagnostic
        # cost of reducing the shared-key footprint.
        for pi in cutlass.range_constexpr(self.groups):
            g = pi
            for i in cutlass.range_constexpr(self.gather_iters):
                piece = t + i * self.threads
                valid_piece = piece < self.group_pieces
                safe_piece = piece if valid_piece else 0
                tl = safe_piece // self.pieces_per_row
                pc = safe_piece - tl * self.pieces_per_row
                if valid_piece:
                    slot = base + g * self.group_tok + tl
                    s = sel[m * self.topk + slot]
                    act = (s > 0) & (s < self.cap) & (slot < count)
                    src = cute.make_tensor((KV32.iterator + ((s if act else 0) * (self.row // 4) + pc * 4)).align(16),
                                           cute.make_layout((4,)))
                    wv = cute.make_rmem_tensor((4,), Int32)
                    cute.autovec_copy(src, wv)
                    dst = cute.make_tensor((keys.iterator + (tl * self.pitch_w + pc * 4)).align(16),
                                           cute.make_layout((4,)))
                    cute.autovec_copy(wv, dst)
            cute.arch.barrier()
            if warp < self.H:
                h = warp
                x = all_lg[h * self.tok + g * self.group_tok + lane]
                slot = base + g * self.group_tok + lane
                ok = (slot < count) & (sel[m * self.topk + slot] >= 0)
                e = cute.math.exp(x - run_m[h])
                e = e if ok else Float32(0.0)
                rem = e * Float32(FP8_MAX)
                at = packed_act_index(h, lane)
                for dg in cutlass.range_constexpr(self.digits):
                    a8 = rem.to(Float8E4M3FN)
                    probs[dg * (self.R * 256) + at] = a8
                    rem = (rem - a8.to(Float32)) * Float32(16.0)
            cute.arch.barrier()

            # P x V for this tile.  Each tile's digits are already normalized to
            # the block max, so accumulation is a plain fixed-order sum.
            for i in cutlass.range_constexpr(self.dper):
                dt = warp + i * self.warps
                rCs = []
                for dg in cutlass.range_constexpr(self.digits):
                    rc = tm.make_fragment_C(thr.partition_C(cute.make_tensor(partial.iterator,
                                                                               cute.make_layout((MMA_ROWS_A, MMA_ROWS_B)))))
                    rc.fill(0.0)
                    rCs.append(rc)
                for kb in cutlass.range_constexpr(self.R):
                    addr = (keys.iterator + ((kb * WARP + lane) * self.pitch_w + dt * 4)).toint()
                    w0, w1, w2, w3 = cute.arch.inline_ptx(
                        LDSM_T_B8, write_only_types=[Int32, Int32, Int32, Int32], read_only_args=[addr])
                    ra32 = cute.make_rmem_tensor((4,), Int32)
                    ra32[0], ra32[1], ra32[2], ra32[3] = w0, w1, w2, w3
                    ra = cute.make_tensor(cute.recast_ptr(ra32.iterator, dtype=Float8E4M3FN),
                                          cute.make_layout(((4, 2, 2), 1, 1)))
                    for dg in cutlass.range_constexpr(self.digits):
                        rb = tm.make_fragment_B(thr.partition_B(cute.make_tensor(Q.iterator,
                                                                                  cute.make_layout((MMA_ROWS_B, MMA_K)))))
                        srcB = cute.make_tensor((probs.iterator + (dg * (self.R * 256) + (kb * WARP + lane) * 8)).align(8),
                                                 cute.make_layout(((4, 2), 1, 1)))
                        cute.autovec_copy(srcB, rb)
                        cute.gemm(tm, rCs[dg], ra, rb, rCs[dg])
                for a in cutlass.range_constexpr(2):
                    for bb in cutlass.range_constexpr(2):
                        val = rCs[0][((a, bb), 0, 0)]
                        for dg in cutlass.range_constexpr(1, self.digits):
                            val = val + rCs[dg][((a, bb), 0, 0)] * Float32(1.0 / 16.0 ** dg)
                        hh = h0 if a == 0 else h1
                        dd = dt * MMA_ROWS_A + (row0 if bb == 0 else row1)
                        off = hh * self.latent + dd
                        accum[off] = accum[off] + val
            # The next tile overwrites both `keys` and `probs`; wait until every
            # warp has finished reading this tile before reusing either buffer.
            cute.arch.barrier()

        pbase = (m * self.nb + blk) * self.H * self.latent
        for i in cutlass.range_constexpr(self.dper):
            dt = warp + i * self.warps
            for a in cutlass.range_constexpr(2):
                for bb in cutlass.range_constexpr(2):
                    hh = h0 if a == 0 else h1
                    dd = dt * MMA_ROWS_A + (row0 if bb == 0 else row1)
                    partial[pbase + hh * self.latent + dd] = accum[hh * self.latent + dd]
        if warp < self.H and lane == 0:
            at = ((m * self.nb + blk) * self.H + warp) * 2
            stats[at] = run_m[warp]
            stats[at + 1] = run_s[warp]


class MergeAttnRange:
    """The fixed-order combine of a row's block partials into `compp` [M, H, 512] BF16 (see the module docstring)."""

    def __init__(self, M: int, H: int, latent: int, topk: int, nb: int, tok: int):
        assert latent == 512 and nb * tok == topk
        self.M, self.H, self.latent, self.topk, self.nb, self.tok = M, H, latent, topk, nb, tok
        self.threads = latent // 4                             # 128 threads x 4 consecutive dims

    @cute.jit
    def __call__(self, partial: cute.Tensor, stats: cute.Tensor, pos: cute.Tensor, compp: cute.Tensor, stream):
        self.kernel(partial, stats, pos, compp).launch(grid=[self.M * self.H, 1, 1], block=[self.threads, 1, 1],
                                                       stream=stream, use_pdl=K.PDL)

    @cute.kernel
    def kernel(self, partial: cute.Tensor, stats: cute.Tensor, pos: cute.Tensor, compp: cute.Tensor):
        K.pdl_start_tf(True)                                   # trigger first (gemm_vc may launch), then wait for the partials
        t, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        m = bidx // self.H
        h = bidx - m * self.H
        p = pos[m].to(Int32)
        count = (p + 1) if (p + 1) < self.topk else Int32(self.topk)
        nba = (count + (self.tok - 1)) // self.tok             # active blocks of this row (>= 1); the rest were never written
        neg = Float32(NEG_BIG)
        # statistics of every block (index clamped to the active range, weight zero beyond it): m = max_b m_b
        sts = []
        sms = []
        mx = neg
        for b in cutlass.range_constexpr(self.nb):
            ib = b if b < nba else (nba - 1)
            at = ((m * self.nb + ib) * self.H + h) * 2
            v = stats[at]
            v = v if b < nba else neg
            sts.append(v)
            sms.append(stats[at + 1])
            mx = v if v > mx else mx
        ws = []
        den = Float32(0.0)
        for b in cutlass.range_constexpr(self.nb):
            w = cute.math.exp(sts[b] - mx)
            w = w if b < nba else Float32(0.0)
            ws.append(w)
            den = den + w * sms[b]
        vs = []
        for b in cutlass.range_constexpr(self.nb):
            ib = b if b < nba else (nba - 1)
            v4 = cute.make_rmem_tensor((4,), Float32)
            cute.autovec_copy(cute.make_tensor((partial.iterator + (((m * self.nb + ib) * self.H + h) * self.latent + t * 4)).align(16),
                                               cute.make_layout((4,))), v4)
            vs.append(v4)
        inv = Float32(1.0) / den
        for i in cutlass.range_constexpr(4):
            acc = Float32(0.0)
            for b in cutlass.range_constexpr(self.nb):
                acc = acc + ws[b] * vs[b][i]
            compp[(m * self.H + h) * self.latent + t * 4 + i] = (acc * inv).to(BFloat16)


class MergeVcRange:
    """    One 512-thread block per (row m, head h, 64-column tile of v_dim). Before `griddepcontrol.wait` the block
    stages its 512 x 64 BF16 weight tile of w_vc[h] (the plan's ORIGINAL [H, latent, v_dim] matrix, v_dim
    contiguous) into shared memory with cp.async -- coalesced 16-byte pieces, no registers held across the
    wait. After the wait it triggers its dependents (every block is resident before gemm_o may launch), then:
    (1) every warp loads the row's block statistics once (lane b < nb: (m_b, 448 sum_b) of block b, index clamped
    / weight masked beyond the active count from `pos`), M = warp max, w_b = exp(m_b - M), den = warp sum of
    w_b s_b; (2) warp w merges block group w // 4 (4 blocks) for its 128 float4 latent dims -- four 16-byte partial
    loads, acc = sum_j w_j partial_j in fixed order -- into shared memory; threads < 128 add the four groups in
    fixed order, scale by 1 / den and round to BF16: the `compp` value (deterministic; the group order and the
    warp-tree den differ from MergeAttnRange's sequential loop, so not bit-identical to it); (3) the projection:
    thread (K slice ks = t // 8 of 8 latent dims, column group cg = t % 8 of 8 columns) runs 64 FP32 FMAs (BF16
    products exact) off the staged weights, the warp's 4 K slices are combined by two xor shuffles and the 16
    warps' slices in fixed order from shared memory, then BF16 into o_in [M, H * v_dim] exactly where gemm_vc
    wrote it. v3b: the active-block count and every producer-data address are computed before the wait, so the
    post-wait path issues the partial and statistics loads together (one round trip).
    """

    carveout = None

    def __init__(self, M: int, H: int, latent: int, v_dim: int, topk: int, nb: int, tok: int, cols: int = 64,
                 flag: bool = False, trig_top: bool = False, src_rows: int = 0, smem_pad: int = 0, tpc: int = 1,
                 interleave: bool = False, slim: bool = False, publish: bool = False, seq_stage: bool = False,
                 mma: bool = False, rb: bool = False, tma: bool = False, bz: int = 0, wo_pf: int = 0, wo_bytes: int = 0):
        assert latent == 512 and nb * tok == topk and v_dim % cols == 0 and cols == 64
        self.tma = int(tma)
        self.bz = int(bz)
        assert self.bz % 8 == 0 and 0 <= self.bz <= 16
        self.wo_pf = int(wo_pf)
        self.wo_chunks = 0
        self.wo_per_cta = 0
        if self.wo_pf:
            assert wo_bytes > 0 and wo_bytes % WO_PF_CHUNK == 0
            self.wo_chunks = wo_bytes // WO_PF_CHUNK                      # 16 KB chunks of W_o (1536 at [6144, 2048] BF16)
            self.wo_per_cta = -(-self.wo_chunks // (M * H * (v_dim // cols) // int(tpc)))   # chunks per merge CTA
        self.rb = bool(rb)
        assert not self.rb or (mma and int(tpc) == 1 and M <= 16), 'mv_rb: the tensor-core projection at tpc 1, M <= 16'
        self.seq_stage = bool(seq_stage)
        assert not self.seq_stage or (tpc == 2 and not slim), 'seq_stage is the two-tile CTA with one slab'
        self.mma = int(mma)
        assert not self.tma or (int(mma) in (2, 3) and not slim and not seq_stage and not rb), 'mv_tma rides the mma-2 slab layout'
        assert self.mma in (0, 1, 2, 3, 4, 5)                # 3 = v7b: mma 2 with the fragment loads software-pipelined
        assert not self.mma or (not slim and cols == 64 and int(tpc) * 8 <= 16), 'mv_mma: one warp per 8 columns, <= 16 warps'
        self.publish = bool(publish)
        assert tpc in (1, 2) and (v_dim // cols) % tpc == 0
        self.tpc = int(tpc)
        self.slim = bool(slim)
        assert not self.slim or self.tpc == 2, 'slim is the two-tile CTA'
        self.interleave = bool(interleave) and not self.slim and not self.seq_stage and not self.mma   # tpc 2: both tiles' pieces per k iteration (mv_il)
        assert 4 <= nb <= WARP and nb % 4 == 0
        self.M, self.H, self.latent, self.v_dim, self.topk, self.nb, self.tok = M, H, latent, v_dim, topk, nb, tok
        self.flag = bool(flag)
        self.trig_top = bool(trig_top)
        assert not self.trig_top or self.flag, 'trig_top rides the flag wait'
        self.src_rows = int(src_rows)                          # m1_nopad: `pos` row min(m, src_rows - 1); 0 = row m
        self.cols = cols
        self.ct = v_dim // cols                                # column tiles per head (4)
        self.nct = self.ct // self.tpc                         # merge CTAs per (row, head): 4 (tpc 1) or 2 (tpc 2)
        self.threads = 512
        self.warps = self.threads // WARP                      # 16
        self.G = 4                                             # block groups of the merge phase (one per 4 warps)
        self.per_g = nb // self.G                              # blocks per group (4)
        self.dq = latent // 4                                  # float4 latent dims (128) = threads per group
        assert self.dq * self.G == self.threads and self.warps % self.G == 0
        self.ks = self.threads // 8                            # K slices of the projection (64 x 8 dims)
        assert self.ks * 8 == latent
        self.slabs = 1 if self.seq_stage else self.tpc         # weight slabs staged at once (64 KB each)
        if self.slim:
            self.smem_bytes = latent * cols * 2 * self.tpc + 2 * latent * 4 + latent * 2 + 256 + int(smem_pad)
        else:
            self.smem_bytes = latent * cols * 2 * self.slabs + (self.G * latent + latent + self.warps * cols * self.tpc) * 4 \
                + 256 + int(smem_pad)
        if self.rb:
            self.smem_bytes += 16 * RB_PITCH * 2 + 16
        elif self.mma:
            self.smem_bytes += (2 * latent + 16 + 16) * 2
        if self.tma:
            self.smem_bytes += 1024 + 16                       # the 1 KB-aligned slab base (SW128 atoms) + the mbarrier

    @cute.jit
    def __call__(self, partial: cute.Tensor, stats: cute.Tensor, pos: cute.Tensor, W: cute.Tensor, Y: cute.Tensor,
                 flags: cute.Tensor, osem: cute.Tensor, CSG: cute.Tensor, Wo: cute.Tensor, stream):
        tmb = cute.make_tiled_mma(_bf16_mma_op())
        if cutlass.const_expr(self.tma):
            # mv_tma: w_vc as [cols (v_dim), k (latent), head]; the TMA box = one SW128 MN-major stage of 64 cols x TMA_K k
            mW = cute.make_tensor(W.iterator, cute.make_layout((self.v_dim, self.latent, self.H),
                                                               stride=(1, self.v_dim, self.latent * self.v_dim)))
            s_atom = _sm100.make_smem_layout_atom(_tc.mma.SmemLayoutAtomKind.MN_SW128, BFloat16)
            s_stage = cute.tile_to_shape(s_atom, (self.cols, TMA_K), (0, 1))
            tma_atom, tma_tensor = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), mW, s_stage, (self.cols, TMA_K))
        else:
            tma_atom = cute.make_copy_atom(cpasync.CopyG2SOp(cache_mode=cpasync.LoadCacheMode.GLOBAL), BFloat16, num_bits_per_copy=128)
            tma_tensor = W
        self.kernel(partial, stats, pos, W, Y, flags, osem, CSG, tmb, tma_atom, tma_tensor, Wo).launch(grid=[self.M * self.H * self.nct, 1, 1],
                                                                             block=[self.threads, 1, 1], smem=self.smem_bytes,
                                                                             stream=stream, use_pdl=K.PDL,
                                                                             preferred_smem_carveout=self.carveout)

    @cute.kernel
    def kernel(self, partial: cute.Tensor, stats: cute.Tensor, pos: cute.Tensor, W: cute.Tensor, Y: cute.Tensor,
               flags: cute.Tensor, osem: cute.Tensor, CSG: cute.Tensor, tmb: cute.TiledMma,
               tma_atom: cute.CopyAtom, tma_tensor: cute.Tensor, Wo: cute.Tensor):
        # tma_atom / tma_tensor (mv_tma): the slab's TMA copy atom and its tensor-map view of w_vc; dummies otherwise
        # Wo (mv_wopf): gemm_o's weights, prefetched into L2 by this CTA's slice (see __init__), never read
        if cutlass.const_expr(IKET):
            _iket.range_push("mv_life")
            _iket.range_push("mv_w_issue")
        if cutlass.const_expr(K.PDL and self.trig_top):
            cute.arch.griddepcontrol_launch_dependents()
        t, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        lane, warp = cute.arch.lane_idx(), cute.arch.warp_idx()
        m = bidx // (self.H * self.nct)
        rem = bidx - m * (self.H * self.nct)
        h = rem // self.nct
        ctile = (rem - h * self.nct) * self.tpc                # the first of this CTA's tpc consecutive column tiles
        if cutlass.const_expr(self.src_rows > 0):
            mi = m if m < self.src_rows else Int32(self.src_rows - 1)   # m1_nopad: the unpadded `pos` row
        else:
            mi = m
        if cutlass.const_expr(self.wo_pf == 1):
            self.wo_prefetch(bidx, warp, lane, Wo)             # mv_wopf=1: at the very top (the DRAM is idle; see __init__)
        smem = cutlass.utils.SmemAllocator()
        wsm = smem.allocate_tensor(BFloat16, cute.make_layout((self.latent * self.cols * self.slabs,)),
                                   byte_alignment=1024 if self.tma else 128)   # mv_tma: SW128 atoms need a 1 KB-aligned base
        if cutlass.const_expr(self.tma):
            wbar = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=8).iterator
        if cutlass.const_expr(self.slim):
            red = smem.allocate_tensor(Float32, cute.make_layout((2 * self.latent,)), byte_alignment=16)      # 2 groups / round
            cs = smem.allocate_tensor(BFloat16, cute.make_layout((self.latent,)), byte_alignment=16)       # BF16 compp
            red2 = red                                                                                     # aliased (dead by then)
        else:
            red = smem.allocate_tensor(Float32, cute.make_layout((self.G * self.latent,)), byte_alignment=16)
            cs = smem.allocate_tensor(Float32, cute.make_layout((self.latent,)), byte_alignment=16)
            red2 = smem.allocate_tensor(Float32, cute.make_layout((self.warps * self.cols * self.tpc,)), byte_alignment=16)
        if cutlass.const_expr(self.rb):
            cs16 = smem.allocate_tensor(BFloat16, cute.make_layout((16 * RB_PITCH,)), byte_alignment=16)
            rbw = smem.allocate_tensor(Int32, cute.make_layout((4,)), byte_alignment=16)
            zero4 = cute.make_rmem_tensor((4,), BFloat16)
            zero4.fill(0.0)
            for r in cutlass.range_constexpr(self.M, 16):
                if t < RB_PITCH // 4:
                    cute.autovec_copy(zero4, cute.make_tensor((cs16.iterator + (r * RB_PITCH + t * 4)).align(8),
                                                              cute.make_layout((4,))))
        elif cutlass.const_expr(self.mma):
            cs16 = smem.allocate_tensor(BFloat16, cute.make_layout((2 * self.latent + 32,)), byte_alignment=16)
            if t < (self.latent + 32) // 2:
                cs16[self.latent + 2 * t] = Float32(0.0).to(BFloat16)
                cs16[self.latent + 2 * t + 1] = Float32(0.0).to(BFloat16)
        # ---- pre-wait: stage the weight tile w_vc[h][k][ctile * 64 .. + 63] (k < 512) with cp.async: thread
        # (ks, cg) copies the 16-byte pieces (rows ks * 8 + i, columns cg * 8 .. + 7); a warp instruction covers
        # four full 128-byte global rows and four full 128-byte shared rows (conflict-free either side)
        ks = t // 8
        cg = t - ks * 8
        atom = cute.make_copy_atom(cpasync.CopyG2SOp(cache_mode=cpasync.LoadCacheMode.GLOBAL), BFloat16,
                                   num_bits_per_copy=128)
        if cutlass.const_expr(self.tma):
            # mv_tma (see __init__): thread 0 arms `wbar` for the slab bytes and issues the box copies; stage s of the
            # (64, TMA_K, nst) smem view = slab s // nq, k quarter s % nq (nq = latent / TMA_K), 16 KB each at 1 KB-aligned
            # bases, so the SW128 pattern (chunk ^ (k & 7)) is the mma-2 slab layout byte for byte
            if warp == Int32(0):
                # the DSL's TMA copy is a WARP-level op (elect-one inside); the barrier ops by one elected lane. (v1 issued
                # everything from thread 0 alone and the mbarrier never completed: smoke-tma1.log rc=124.)
                nq = self.latent // TMA_K
                with cute.arch.elect_one():
                    cute.arch.mbarrier_init(wbar, 1)
                cute.arch.mbarrier_init_fence()
                cute.arch.sync_warp()
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive_and_expect_tx(wbar, self.latent * self.cols * 2 * self.slabs)
                s_atom_k = _sm100.make_smem_layout_atom(_tc.mma.SmemLayoutAtomKind.MN_SW128, BFloat16)
                s_full = cute.tile_to_shape(s_atom_k, (self.cols, TMA_K, nq * self.slabs), (0, 1, 2))
                sW = cute.make_tensor(wsm.iterator, s_full)
                for tt in cutlass.range_constexpr(self.slabs):
                    gW = cute.local_tile(tma_tensor, (self.cols, TMA_K), (ctile + tt, None, h))
                    tWsW, tWgW = cpasync.tma_partition(tma_atom, 0, cute.make_layout(1),
                                                       cute.group_modes(sW, 0, 2), cute.group_modes(gW, 0, 2))
                    for q in cutlass.range_constexpr(nq):
                        cute.copy(tma_atom, tWgW[None, q], tWsW[None, tt * nq + q], tma_bar_ptr=wbar)
        if cutlass.const_expr(self.tma == 2):
            cute.arch.barrier()                                # the mbarrier init (warp 0) is visible to every waiter (v1 waited
            if cutlass.const_expr(IKET):
                _iket.range_push("mv_w_land")
            cute.arch.mbarrier_wait(wbar, 0)                   # DIAGNOSTIC: the slab's landing time, before the PDL wait
            if cutlass.const_expr(IKET):
                _iket.range_pop()
        for tt in cutlass.range_constexpr(0 if self.tma else self.slabs):   # tpc: this CTA's consecutive tiles, one 64 KB slab each
            for i in cutlass.range_constexpr(8):               # (seq_stage: tile 0 only here; tile 1 after its projection)
                k = ks * 8 + i
                src = cute.make_tensor((W.iterator + ((h * self.latent + k) * self.v_dim + (ctile + tt) * self.cols + cg * 8)).align(16),
                                       cute.make_layout((8,)))
                if cutlass.const_expr(self.mma):
                    dcg = cg ^ Int32(i)
                else:
                    dcg = cg
                dst = cute.make_tensor((wsm.iterator + (tt * (self.latent * self.cols) + k * self.cols + dcg * 8)).align(16),
                                       cute.make_layout((8,)))
                cute.copy(atom, src, dst)
        cute.arch.cp_async_commit_group()
        # the row's active-block count and every producer-data address BEFORE the wait (`pos` is a graph input,
        # read pre-wait by FusedAttnRange too), so the post-wait path is ONE round trip: partials and statistics
        # issued together, then the arithmetic
        p = pos[mi].to(Int32)
        count = (p + 1) if (p + 1) < self.topk else Int32(self.topk)
        nba = (count + (self.tok - 1)) // self.tok             # active blocks of this row (>= 1)
        neg = Float32(NEG_BIG)
        ok = lane < nba
        ib = lane if ok else (nba - 1)
        at = ((m * self.nb + ib) * self.H + h) * 2
        bg = warp // (self.warps // self.G)                    # merge: warp -> block group bg (4 blocks)
        dqi = (warp - bg * (self.warps // self.G)) * WARP + lane   # thread -> float4 dim dqi of the group
        pofs = []
        for j in cutlass.range_constexpr(self.per_g):
            b = bg * self.per_g + j
            ibj = b if b < nba else (nba - 1)
            pofs.append(((m * self.nb + ibj) * self.H + h) * self.latent + dqi * 4)
        if cutlass.const_expr(IKET):
            _iket.range_pop()
            _iket.range_push("mv_pdl_wait")
        if cutlass.const_expr(self.flag):
            if t == 0:
                # v3: one lane polls the row's single arrival counter (`flags[m]`, nb arrivals) with a relaxed load
                # and a nanosleep backoff -- 32 pollers per word, one load per pass each
                faddr = (flags.iterator + m).toint()
                seen = cute.arch.inline_ptx(K.LD_RELAXED_GPU_S32, write_only_types=[Int32], read_only_args=[faddr])
                while seen < Int32(self.nb):
                    cute.arch.inline_ptx(K.NANOSLEEP_200)
                    seen = cute.arch.inline_ptx(K.LD_RELAXED_GPU_S32, write_only_types=[Int32], read_only_args=[faddr])
                cute.arch.fence_acq_rel_gpu()                  # acquire: the row's partial / statistics stores
            cute.arch.barrier()
            if cutlass.const_expr(K.PDL and not self.trig_top):
                cute.arch.griddepcontrol_launch_dependents()
            if t == 0:
                # re-arm by the LAST of the row's H * ct merge CTAs through the wait (every poller of the row is past)
                passed = cute.arch.atomic_add(flags.iterator + (self.M * self.nb + m), Int32(1), sem="acq_rel", scope="gpu")
                if passed == Int32(self.H * self.nct - 1):
                    flags[m] = Int32(0)
                    flags[self.M * self.nb + m] = Int32(0)
        elif cutlass.const_expr(K.PDL):
            cute.arch.griddepcontrol_wait()                    # the partials / statistics are the producer's data
            cute.arch.griddepcontrol_launch_dependents()       # after the wait: all blocks resident before gemm_o launches
        if cutlass.const_expr(self.wo_pf == 2):
            self.wo_prefetch(bidx, warp, lane, Wo)             # mv_wopf=2 (DIAGNOSTIC): after the wait
        if cutlass.const_expr(IKET):
            _iket.range_pop()
            _iket.range_push("mv_merge")
        vs = []
        for j in cutlass.range_constexpr(self.per_g):
            v4 = cute.make_rmem_tensor((4,), Float32)
            cute.autovec_copy(cute.make_tensor((partial.iterator + pofs[j]).align(16), cute.make_layout((4,))), v4)
            vs.append(v4)
        # ---- the row's block statistics, once per warp: lane b holds block b (clamped index, masked weight)
        mv = stats[at]
        sv = stats[at + 1]
        mv = mv if ok else neg
        mx = cute.arch.warp_redux_sync(mv, "fmax")
        w = cute.math.exp(mv - mx)
        w = w if ok else Float32(0.0)
        den = cute.arch.warp_reduction(w * sv, operator.add)
        inv = Float32(1.0) / den
        acc = cute.make_rmem_tensor((4,), Float32)
        acc.fill(0.0)
        for j in cutlass.range_constexpr(self.per_g):
            wj = cute.arch.shuffle_sync(w, offset=bg * self.per_g + j)
            for i in cutlass.range_constexpr(4):
                acc[i] = acc[i] + wj * vs[j][i]
        if cutlass.const_expr(self.slim):
            # slim: two rounds through a 2-group buffer -- groups 0 / 1 publish, the dq threads keep them in registers,
            # groups 2 / 3 publish into the same slots; the final sum is the same fixed order g0 + g1 + g2 + g3
            gA0 = cute.make_rmem_tensor((4,), Float32)
            gA1 = cute.make_rmem_tensor((4,), Float32)
            gB0 = cute.make_rmem_tensor((4,), Float32)
            gB1 = cute.make_rmem_tensor((4,), Float32)
            if bg < Int32(2):
                cute.autovec_copy(acc, cute.make_tensor((red.iterator + (bg * self.latent + dqi * 4)).align(16), cute.make_layout((4,))))
            cute.arch.barrier()
            if t < self.dq:
                cute.autovec_copy(cute.make_tensor((red.iterator + (t * 4)).align(16), cute.make_layout((4,))), gA0)
                cute.autovec_copy(cute.make_tensor((red.iterator + (self.latent + t * 4)).align(16), cute.make_layout((4,))), gA1)
            cute.arch.barrier()
            if bg >= Int32(2):
                cute.autovec_copy(acc, cute.make_tensor((red.iterator + ((bg - 2) * self.latent + dqi * 4)).align(16), cute.make_layout((4,))))
            cute.arch.barrier()
            if t < self.dq:
                cute.autovec_copy(cute.make_tensor((red.iterator + (t * 4)).align(16), cute.make_layout((4,))), gB0)
                cute.autovec_copy(cute.make_tensor((red.iterator + (self.latent + t * 4)).align(16), cute.make_layout((4,))), gB1)
                c4h = cute.make_rmem_tensor((4,), BFloat16)
                for i in cutlass.range_constexpr(4):
                    s = gA0[i]
                    s = s + gA1[i]
                    s = s + gB0[i]
                    s = s + gB1[i]
                    c4h[i] = (s * inv).to(BFloat16)            # the BF16 `compp` value, stored as BF16
                cute.autovec_copy(c4h, cute.make_tensor((cs.iterator + t * 4).align(8), cute.make_layout((4,))))
        else:
            cute.autovec_copy(acc, cute.make_tensor((red.iterator + (bg * self.latent + dqi * 4)).align(16), cute.make_layout((4,))))
            cute.arch.barrier()
            if t < self.dq:
                gs = []
                for g in cutlass.range_constexpr(self.G):
                    g4 = cute.make_rmem_tensor((4,), Float32)
                    cute.autovec_copy(cute.make_tensor((red.iterator + (g * self.latent + t * 4)).align(16), cute.make_layout((4,))), g4)
                    gs.append(g4)
                c4 = cute.make_rmem_tensor((4,), Float32)
                for i in cutlass.range_constexpr(4):
                    s = gs[0][i]
                    for g in cutlass.range_constexpr(1, self.G):
                        s = s + gs[g][i]
                    c4[i] = (s * inv).to(BFloat16).to(Float32)     # the BF16 `compp` value, exact in FP32
                cute.autovec_copy(c4, cute.make_tensor((cs.iterator + t * 4).align(16), cute.make_layout((4,))))
                if cutlass.const_expr(self.rb):
                    c4h = cute.make_rmem_tensor((4,), BFloat16)
                    for i in cutlass.range_constexpr(4):
                        c4h[i] = c4[i].to(BFloat16)
                    cute.autovec_copy(c4h, cute.make_tensor((CSG.iterator + ((m * self.H + h) * self.latent + t * 4)).align(8),
                                                            cute.make_layout((4,))))
                elif cutlass.const_expr(self.mma):
                    c4h = cute.make_rmem_tensor((4,), BFloat16)
                    for i in cutlass.range_constexpr(4):
                        c4h[i] = c4[i].to(BFloat16)
                    cute.autovec_copy(c4h, cute.make_tensor((cs16.iterator + t * 4).align(8), cute.make_layout((4,))))
        if cutlass.const_expr(IKET):
            _iket.range_pop()
            _iket.range_push("mv_w_wait")
        if cutlass.const_expr(self.tma == 1):
            cute.arch.mbarrier_wait(wbar, 0)                   # mv_tma: the slab(s) have landed
        elif cutlass.const_expr(self.tma == 2):
            pass                                               # (waited right after the issue)
        else:
            cute.arch.cp_async_wait_group(0)                   # this thread's weight pieces have landed
        cute.arch.barrier()                                    # ... and everyone's, plus `cs`
        if cutlass.const_expr(IKET):
            _iket.range_pop()
            _iket.range_push("mv_proj")
        # ---- projection: this thread's 8 latent dims x 8 columns off the staged tile(s), then the K-slice combine
        # (tpc tiles in sequence off the same `cs`; each tile's warp partials in its own red2 slab, one barrier)
        if cutlass.const_expr(self.slim):
            # slim: one tile at a time; the warp partials go through the 4 KB `red` buffer (dead since `cs` was built,
            # ordered by the cp.async barrier above) and are summed by 64 threads per tile; a barrier between tiles
            for tt in cutlass.range_constexpr(self.tpc):
                acc8 = cute.make_rmem_tensor((8,), Float32)
                acc8.fill(0.0)
                for i in cutlass.range(8, unroll=1):           # one 16-byte weight piece live at a time
                    k = ks * 8 + i
                    wv = cute.make_rmem_tensor((8,), BFloat16)
                    cute.autovec_copy(cute.make_tensor((wsm.iterator + (tt * (self.latent * self.cols) + k * self.cols + cg * 8)).align(16),
                                                       cute.make_layout((8,))), wv)
                    c = cs[k].to(Float32)
                    for j in cutlass.range_constexpr(8):
                        acc8[j] = acc8[j] + c * wv[j].to(Float32)
                for j in cutlass.range_constexpr(8):           # the warp's 4 K slices (lane // 8): xor 8, xor 16
                    v = acc8[j]
                    v = v + cute.arch.shuffle_sync_bfly(v, offset=8, mask=-1, mask_and_clamp=31)
                    v = v + cute.arch.shuffle_sync_bfly(v, offset=16, mask=-1, mask_and_clamp=31)
                    if lane < 8:
                        red[warp * self.cols + lane * 8 + j] = v
                cute.arch.barrier()
                if t < self.cols:
                    out = Float32(0.0)
                    for s in cutlass.range_constexpr(self.warps):  # fixed order over the 16 warps
                        out = out + red[s * self.cols + t]
                    Y[m * (self.H * self.v_dim) + h * self.v_dim + (ctile + tt) * self.cols + t] = out.to(BFloat16)
                if cutlass.const_expr(tt + 1 < self.tpc):
                    cute.arch.barrier()                        # the next tile's partials overwrite `red`
        elif cutlass.const_expr(self.tpc > 1 and self.interleave):
            # mv_il: ONE pass over the 8 k of this thread's slice with both tiles' weight pieces per iteration (two
            # independent 16-byte smem loads in flight, 16 FMAs), instead of one pass per tile
            accs = []
            for tt in cutlass.range_constexpr(self.tpc):
                a8 = cute.make_rmem_tensor((8,), Float32)
                a8.fill(0.0)
                accs.append(a8)
            for i in cutlass.range(8, unroll=1):
                k = ks * 8 + i
                c = cs[k]
                for tt in cutlass.range_constexpr(self.tpc):
                    wv = cute.make_rmem_tensor((8,), BFloat16)
                    cute.autovec_copy(cute.make_tensor((wsm.iterator + (tt * (self.latent * self.cols) + k * self.cols + cg * 8)).align(16),
                                                       cute.make_layout((8,))), wv)
                    for j in cutlass.range_constexpr(8):
                        accs[tt][j] = accs[tt][j] + c * wv[j].to(Float32)
            for tt in cutlass.range_constexpr(self.tpc):
                for j in cutlass.range_constexpr(8):
                    v = accs[tt][j]
                    v = v + cute.arch.shuffle_sync_bfly(v, offset=8, mask=-1, mask_and_clamp=31)
                    v = v + cute.arch.shuffle_sync_bfly(v, offset=16, mask=-1, mask_and_clamp=31)
                    if lane < 8:
                        red2[(tt * self.warps + warp) * self.cols + lane * 8 + j] = v
        elif cutlass.const_expr(self.rb):
            if cutlass.const_expr(IKET):
                _iket.range_pop()
                _iket.range_push("mv_arrive")
            if t == 0:
                cute.arch.fence_acq_rel_gpu()                  # release this CTA's CSG row (cumulative over the barrier)
                rbw[0] = cute.arch.atomic_add(osem.iterator + (RB_CNT_OFF + h * self.ct + ctile), Int32(1),
                                              sem="acq_rel", scope="gpu")
            cute.arch.barrier()
            is_last = rbw[0] == Int32(self.M - 1)              # block-uniform
            if cutlass.const_expr(IKET):
                _iket.range_pop()
                _iket.range_push("mv_proj")
            if is_last:
                if t == 0:
                    osem[RB_CNT_OFF + h * self.ct + ctile] = Int32(0)   # re-arm: every arrival of this call is in
                    cute.arch.fence_acq_rel_gpu()              # acquire the other rows' CSG stores (thread 0; barrier below)
                cute.arch.barrier()
                for r in cutlass.range_constexpr(self.M):      # the M rows of cs into the tile (this row's from global too)
                    if t < self.latent // 4:
                        rv4 = cute.make_rmem_tensor((4,), BFloat16)
                        cute.autovec_copy(cute.make_tensor((CSG.iterator + ((r * self.H + h) * self.latent + t * 4)).align(8),
                                                           cute.make_layout((4,))), rv4)
                        cute.autovec_copy(rv4, cute.make_tensor((cs16.iterator + (r * RB_PITCH + t * 4)).align(8),
                                                                cute.make_layout((4,))))
                cute.arch.barrier()
                if warp < Int32(8):                            # warp w -> columns 8 w .. + 7 of the (one) tile
                    mcg = warp
                    g = lane >> 2
                    c = lane & 3
                    NCH = 4
                    accs = []
                    rCs = []
                    for ch in cutlass.range_constexpr(NCH):
                        a4 = cute.make_rmem_tensor((4,), Float32)
                        a4.fill(0.0)
                        accs.append(a4)
                        rCs.append(cute.make_tensor(a4.iterator, cute.make_layout(((2, 2), 1, 1))))
                    arow0 = g * RB_PITCH + 2 * c               # A words: (row g, k .. + 1) and (row g + 8, k .. + 1)
                    arow1 = (g + 8) * RB_PITCH + 2 * c
                    for k0 in cutlass.range_constexpr(0, self.latent, 4 * K.BF_K):
                        ws = []
                        for q in cutlass.range_constexpr(2):
                            kr = k0 + q * 2 * K.BF_K + lane
                            addr = (wsm.iterator + (kr * self.cols + ((mcg ^ (kr & 7)) * 8))).toint()
                            w0, w1, w2, w3 = cute.arch.inline_ptx(LDSM_X4_T_B16, write_only_types=[Int32, Int32, Int32, Int32],
                                                                  read_only_args=[addr])
                            ws.append((w0, w1))
                            ws.append((w2, w3))
                        for s in cutlass.range_constexpr(4):
                            kb = k0 + s * K.BF_K
                            a8 = cute.make_rmem_tensor((8,), BFloat16)   # a0 (row g) | a1 (row g + 8) | a2 | a3
                            cute.autovec_copy(cute.make_tensor((cs16.iterator + (arow0 + kb)).align(4), cute.make_layout((2,))),
                                              cute.make_tensor(a8.iterator.align(4), cute.make_layout((2,))))
                            cute.autovec_copy(cute.make_tensor((cs16.iterator + (arow1 + kb)).align(4), cute.make_layout((2,))),
                                              cute.make_tensor((a8.iterator + 2).align(4), cute.make_layout((2,))))
                            cute.autovec_copy(cute.make_tensor((cs16.iterator + (arow0 + kb + 8)).align(4), cute.make_layout((2,))),
                                              cute.make_tensor((a8.iterator + 4).align(4), cute.make_layout((2,))))
                            cute.autovec_copy(cute.make_tensor((cs16.iterator + (arow1 + kb + 8)).align(4), cute.make_layout((2,))),
                                              cute.make_tensor((a8.iterator + 6).align(4), cute.make_layout((2,))))
                            rA = cute.make_tensor(a8.iterator, cute.make_layout(((2, 2, 2), 1, 1)))
                            b32 = cute.make_rmem_tensor((2,), Int32)
                            b32[0] = ws[s][0]
                            b32[1] = ws[s][1]
                            rB = cute.make_tensor(cute.recast_ptr(b32.iterator, dtype=BFloat16), cute.make_layout(((2, 2), 1, 1)))
                            cute.gemm(tmb, rCs[s], rA, rB, rCs[s])
                    # d0 / d1 = (row g, columns 2 c / 2 c + 1), d2 / d3 = (row g + 8, ...); chains summed in fixed order
                    o00 = accs[0][0]
                    o01 = accs[0][1]
                    o10 = accs[0][2]
                    o11 = accs[0][3]
                    for ch in cutlass.range_constexpr(1, NCH):
                        o00 = o00 + accs[ch][0]
                        o01 = o01 + accs[ch][1]
                        o10 = o10 + accs[ch][2]
                        o11 = o11 + accs[ch][3]
                    ycol = h * self.v_dim + ctile * self.cols + mcg * 8 + 2 * c
                    if g < Int32(self.M):
                        Y[g * (self.H * self.v_dim) + ycol] = o00.to(BFloat16)
                        Y[g * (self.H * self.v_dim) + ycol + 1] = o01.to(BFloat16)
                    if g + 8 < Int32(self.M):
                        Y[(g + 8) * (self.H * self.v_dim) + ycol] = o10.to(BFloat16)
                        Y[(g + 8) * (self.H * self.v_dim) + ycol + 1] = o11.to(BFloat16)
        elif cutlass.const_expr(self.mma >= 2):
            nsplit = 16 // (self.tpc * 4)                      # k parts per column group: 2 at tpc 2, 4 at tpc 1
            kspan = self.latent // nsplit                      # 256 / 128 k per warp
            cgrp = warp // nsplit                              # 16-column group 0 .. 4 tpc - 1
            kpart = warp - cgrp * nsplit
            mt = cgrp // 4                                     # the tile (slab) of this column group
            cm = cgrp - mt * 4                                 # 16-column group within the tile: chunks 2 cm, 2 cm + 1
            g = lane >> 2
            c = lane & 3
            is_n0 = g == Int32(0)
            bbase = (2 * c) if is_n0 else Int32(self.latent + self.bz)   # B words: cs16[bbase + k ..] (the zero region for n != 0; bz: bank offset)
            lrow = (lane & 7) + ((lane >> 4) << 3)
            lchunk = (2 * cm + ((lane >> 3) & 1)) ^ (lane & 7)   # swizzled 16-byte chunk this lane addresses
            slab0 = mt * (self.latent * self.cols)
            kbase = kpart * kspan
            NCH = 4
            accs = []
            rCs = []
            for ch in cutlass.range_constexpr(NCH):
                a4 = cute.make_rmem_tensor((4,), Float32)
                a4.fill(0.0)
                accs.append(a4)
                rCs.append(cute.make_tensor(a4.iterator, cute.make_layout(((2, 2), 1, 1))))
            ngroups = kspan // (4 * K.BF_K)                    # 64-k groups per warp: 4 at tpc 2, 2 at tpc 1
            if cutlass.const_expr(self.mma in (4, 5)):
                fold = Int32(0)                                # DIAGNOSTIC 4's sink
                aws_all = []
                bws_all = []
                for step in cutlass.range_constexpr(ngroups + 1):
                    if cutlass.const_expr(step < ngroups):
                        k0g = kbase + step * 4 * K.BF_K
                        aws = []
                        bws = []
                        for s in cutlass.range_constexpr(4):
                            if cutlass.const_expr(self.mma == 5 and step > 0):
                                aws.append(aws_all[0][s])      # DIAGNOSTIC 5: group 0's fragments reused (no smem reads)
                            else:
                                kr = k0g + s * K.BF_K + lrow
                                addr = (wsm.iterator + (slab0 + kr * self.cols + lchunk * 8)).toint()
                                w0, w1, w2, w3 = cute.arch.inline_ptx(LDSM_X4_T_B16, write_only_types=[Int32, Int32, Int32, Int32],
                                                                      read_only_args=[addr])
                                aws.append((w0, w1, w2, w3))
                        for s in cutlass.range_constexpr(4):
                            kb = k0g + s * K.BF_K
                            b4 = cute.make_rmem_tensor((4,), BFloat16)
                            cute.autovec_copy(cute.make_tensor((cs16.iterator + (bbase + kb)).align(4), cute.make_layout((2,))),
                                              cute.make_tensor(b4.iterator.align(4), cute.make_layout((2,))))
                            cute.autovec_copy(cute.make_tensor((cs16.iterator + (bbase + kb + 8)).align(4), cute.make_layout((2,))),
                                              cute.make_tensor((b4.iterator + 2).align(4), cute.make_layout((2,))))
                            bws.append(b4)
                        aws_all.append(aws)
                        bws_all.append(bws)
                    mi = step - 1
                    if cutlass.const_expr(self.mma == 4 and 0 <= mi < ngroups):
                        for s in cutlass.range_constexpr(4):   # DIAGNOSTIC 4: fold the words, no MMA
                            fold = fold ^ aws_all[mi][s][0] ^ aws_all[mi][s][1] ^ aws_all[mi][s][2] ^ aws_all[mi][s][3]
                            fold = fold ^ cute.make_tensor(cute.recast_ptr(bws_all[mi][s].iterator, dtype=Int32), cute.make_layout((2,)))[0]
                    elif cutlass.const_expr(0 <= mi < ngroups):
                        for s in cutlass.range_constexpr(4):
                            a32 = cute.make_rmem_tensor((4,), Int32)
                            a32[0] = aws_all[mi][s][0]
                            a32[1] = aws_all[mi][s][1]
                            a32[2] = aws_all[mi][s][2]
                            a32[3] = aws_all[mi][s][3]
                            rA = cute.make_tensor(cute.recast_ptr(a32.iterator, dtype=BFloat16), cute.make_layout(((2, 2, 2), 1, 1)))
                            rB = cute.make_tensor(bws_all[mi][s].iterator, cute.make_layout(((2, 2), 1, 1)))
                            cute.gemm(tmb, rCs[s], rA, rB, rCs[s])
                if cutlass.const_expr(self.mma == 4):
                    accs[0][0] = accs[0][0] + fold.to(Float32)  # DIAGNOSTIC 4: keep the loads alive
            else:
                PF = self.mma == 3
                aw_cur = []
                for gi in cutlass.range_constexpr(ngroups):
                    if cutlass.const_expr(gi == 0 or not PF):
                        aw_cur = []
                        for s in cutlass.range_constexpr(4):
                            kr = kbase + gi * 4 * K.BF_K + s * K.BF_K + lrow
                            addr = (wsm.iterator + (slab0 + kr * self.cols + lchunk * 8)).toint()
                            w0, w1, w2, w3 = cute.arch.inline_ptx(LDSM_X4_T_B16, write_only_types=[Int32, Int32, Int32, Int32],
                                                                  read_only_args=[addr])
                            aw_cur.append((w0, w1, w2, w3))
                    if cutlass.const_expr(PF and gi + 1 < ngroups):
                        aw_nxt = []
                        for s in cutlass.range_constexpr(4):   # the next group's fragments, in flight during this group's MMAs
                            kr = kbase + (gi + 1) * 4 * K.BF_K + s * K.BF_K + lrow
                            addr = (wsm.iterator + (slab0 + kr * self.cols + lchunk * 8)).toint()
                            w0, w1, w2, w3 = cute.arch.inline_ptx(LDSM_X4_T_B16, write_only_types=[Int32, Int32, Int32, Int32],
                                                                  read_only_args=[addr])
                            aw_nxt.append((w0, w1, w2, w3))
                    for s in cutlass.range_constexpr(4):
                        kb = kbase + gi * 4 * K.BF_K + s * K.BF_K
                        a32 = cute.make_rmem_tensor((4,), Int32)
                        a32[0] = aw_cur[s][0]
                        a32[1] = aw_cur[s][1]
                        a32[2] = aw_cur[s][2]
                        a32[3] = aw_cur[s][3]
                        rA = cute.make_tensor(cute.recast_ptr(a32.iterator, dtype=BFloat16), cute.make_layout(((2, 2, 2), 1, 1)))
                        b4 = cute.make_rmem_tensor((4,), BFloat16)     # b0 = (k kb + 2 c .. + 1, n 0), b1 = (kb + 8 + 2 c .., n 0)
                        cute.autovec_copy(cute.make_tensor((cs16.iterator + (bbase + kb)).align(4), cute.make_layout((2,))),
                                          cute.make_tensor(b4.iterator.align(4), cute.make_layout((2,))))
                        cute.autovec_copy(cute.make_tensor((cs16.iterator + (bbase + kb + 8)).align(4), cute.make_layout((2,))),
                                          cute.make_tensor((b4.iterator + 2).align(4), cute.make_layout((2,))))
                        rB = cute.make_tensor(b4.iterator, cute.make_layout(((2, 2), 1, 1)))
                        cute.gemm(tmb, rCs[s], rA, rB, rCs[s])
                    if cutlass.const_expr(PF and gi + 1 < ngroups):
                        aw_cur = aw_nxt
            o0 = accs[0][0]                                    # d0 = (row g, column 0); d2 = (row g + 8, column 0)
            o2 = accs[0][2]
            for ch in cutlass.range_constexpr(1, NCH):         # chains summed in fixed order
                o0 = o0 + accs[ch][0]
                o2 = o2 + accs[ch][2]
            if c == Int32(0):
                red2[warp * 16 + g] = o0
                red2[warp * 16 + g + 8] = o2
        elif cutlass.const_expr(self.mma == 1):
            if warp < Int32(self.tpc * 8):
                mt = warp // 8
                mcg = warp - mt * 8
                g = lane >> 2                                  # the fragment's row (A) / column (B, C) group
                c = lane & 3                                   # its k pair
                is_row0 = g == Int32(0)                        # lanes 0-3 carry row 0 = `cs`; every other A element is 0
                abase = (2 * c) if is_row0 else Int32(self.latent)   # v2: row-0 lanes read cs16[k ..], the others the zero region
                # v3: FOUR independent accumulator chains (k16 step s -> chain s % 4), summed in fixed order at the end --
                # v2's single chain of 32 dependent mma.sync measured the same 1.63 us as the scalar path (latency-bound,
                # not issue-bound); the ldmatrix of every step is issued before any MMA of the group
                NCH = 4
                accs = []
                rCs = []
                for ch in cutlass.range_constexpr(NCH):
                    a4 = cute.make_rmem_tensor((4,), Float32)
                    a4.fill(0.0)
                    accs.append(a4)
                    rCs.append(cute.make_tensor(a4.iterator, cute.make_layout(((2, 2), 1, 1))))
                a8s = []
                rAs = []
                for ch in cutlass.range_constexpr(NCH):
                    a8 = cute.make_rmem_tensor((8,), BFloat16)     # a0 | a1 | a2 | a3 (two BF16 each); a1 = a3 = 0 (rows g + 8)
                    a8.fill(0.0)
                    a8s.append(a8)
                    rAs.append(cute.make_tensor(a8.iterator, cute.make_layout(((2, 2, 2), 1, 1))))
                slab0 = mt * (self.latent * self.cols)
                for k0 in cutlass.range_constexpr(0, self.latent, 4 * K.BF_K):    # 64 k per group: two ldmatrix.x4, four MMAs
                    ws = []
                    for q in cutlass.range_constexpr(2):
                        kr = k0 + q * 2 * K.BF_K + lane            # lane l addresses stored row kr (swizzled chunk)
                        addr = (wsm.iterator + (slab0 + kr * self.cols + ((mcg ^ (kr & 7)) * 8))).toint()
                        w0, w1, w2, w3 = cute.arch.inline_ptx(LDSM_X4_T_B16, write_only_types=[Int32, Int32, Int32, Int32],
                                                              read_only_args=[addr])
                        ws.append((w0, w1))
                        ws.append((w2, w3))
                    for s in cutlass.range_constexpr(4):
                        kb = k0 + s * K.BF_K
                        a8 = a8s[s]
                        # a0 = (row g, k kb + 2 c .. + 1), a2 = (row g, k kb + 8 + 2 c .. + 1): two 32-bit smem loads
                        cute.autovec_copy(cute.make_tensor((cs16.iterator + (abase + kb)).align(4), cute.make_layout((2,))),
                                          cute.make_tensor(a8.iterator.align(4), cute.make_layout((2,))))
                        cute.autovec_copy(cute.make_tensor((cs16.iterator + (abase + kb + 8)).align(4), cute.make_layout((2,))),
                                          cute.make_tensor((a8.iterator + 4).align(4), cute.make_layout((2,))))
                        b32 = cute.make_rmem_tensor((2,), Int32)
                        b32[0] = ws[s][0]
                        b32[1] = ws[s][1]
                        rB = cute.make_tensor(cute.recast_ptr(b32.iterator, dtype=BFloat16), cute.make_layout(((2, 2), 1, 1)))
                        cute.gemm(tmb, rCs[s], rAs[s], rB, rCs[s])
                if is_row0:                                    # d0 / d1 = row 0, columns 2 c / 2 c + 1; chains summed in order
                    o0 = accs[0][0]
                    o1 = accs[0][1]
                    for ch in cutlass.range_constexpr(1, NCH):
                        o0 = o0 + accs[ch][0]
                        o1 = o1 + accs[ch][1]
                    ybase = m * (self.H * self.v_dim) + h * self.v_dim + (ctile + mt) * self.cols + mcg * 8 + 2 * c
                    Y[ybase] = o0.to(BFloat16)
                    Y[ybase + 1] = o1.to(BFloat16)
        elif cutlass.const_expr(self.seq_stage):
            for tt in cutlass.range_constexpr(self.tpc):
                if cutlass.const_expr(tt > 0):
                    cute.arch.barrier()                        # tile tt - 1's slab reads are complete in every warp
                    for i in cutlass.range_constexpr(8):
                        k = ks * 8 + i
                        src = cute.make_tensor((W.iterator + ((h * self.latent + k) * self.v_dim + (ctile + tt) * self.cols + cg * 8)).align(16),
                                               cute.make_layout((8,)))
                        dst = cute.make_tensor((wsm.iterator + (k * self.cols + cg * 8)).align(16), cute.make_layout((8,)))
                        cute.copy(atom, src, dst)
                    cute.arch.cp_async_commit_group()
                    cute.arch.cp_async_wait_group(0)
                    cute.arch.barrier()                        # everyone's pieces of tile tt have landed
                acc8 = cute.make_rmem_tensor((8,), Float32)
                acc8.fill(0.0)
                for i in cutlass.range(8, unroll=1):
                    k = ks * 8 + i
                    wv = cute.make_rmem_tensor((8,), BFloat16)
                    cute.autovec_copy(cute.make_tensor((wsm.iterator + (k * self.cols + cg * 8)).align(16),
                                                       cute.make_layout((8,))), wv)
                    c = cs[k]
                    for j in cutlass.range_constexpr(8):
                        acc8[j] = acc8[j] + c * wv[j].to(Float32)
                for j in cutlass.range_constexpr(8):
                    v = acc8[j]
                    v = v + cute.arch.shuffle_sync_bfly(v, offset=8, mask=-1, mask_and_clamp=31)
                    v = v + cute.arch.shuffle_sync_bfly(v, offset=16, mask=-1, mask_and_clamp=31)
                    if lane < 8:
                        red2[(tt * self.warps + warp) * self.cols + lane * 8 + j] = v
        else:
            for tt in cutlass.range_constexpr(self.tpc):
                acc8 = cute.make_rmem_tensor((8,), Float32)
                acc8.fill(0.0)
                for i in cutlass.range(8, unroll=1):           # one 16-byte weight piece live at a time
                    k = ks * 8 + i
                    wv = cute.make_rmem_tensor((8,), BFloat16)
                    cute.autovec_copy(cute.make_tensor((wsm.iterator + (tt * (self.latent * self.cols) + k * self.cols + cg * 8)).align(16),
                                                       cute.make_layout((8,))), wv)
                    c = cs[k]
                    for j in cutlass.range_constexpr(8):
                        acc8[j] = acc8[j] + c * wv[j].to(Float32)
                for j in cutlass.range_constexpr(8):           # the warp's 4 K slices (lane // 8): xor 8, xor 16
                    v = acc8[j]
                    v = v + cute.arch.shuffle_sync_bfly(v, offset=8, mask=-1, mask_and_clamp=31)
                    v = v + cute.arch.shuffle_sync_bfly(v, offset=16, mask=-1, mask_and_clamp=31)
                    if lane < 8:
                        red2[(tt * self.warps + warp) * self.cols + lane * 8 + j] = v
        if cutlass.const_expr(not self.slim and not self.mma):
            cute.arch.barrier()
            if t < self.cols * self.tpc:
                tto = t // self.cols                           # tile of this output column (0 at tpc = 1)
                tc = t - tto * self.cols
                out = Float32(0.0)
                for s in cutlass.range_constexpr(self.warps):  # fixed order over the 16 warps
                    out = out + red2[(tto * self.warps + s) * self.cols + tc]
                Y[m * (self.H * self.v_dim) + h * self.v_dim + (ctile + tto) * self.cols + tc] = out.to(BFloat16)
        elif cutlass.const_expr(self.mma >= 2):
            # mv_mma=2 / 3: the nsplit k parts of each 16-column group summed in fixed order (red2[warp * 16 + col16],
            # warp = cgrp * nsplit + kpart); thread t -> output column t of this CTA's tpc consecutive tiles
            cute.arch.barrier()
            if t < self.cols * self.tpc:
                nsplit2 = 16 // (self.tpc * 4)
                cg16 = t // 16
                c16 = t - cg16 * 16
                out = red2[(cg16 * nsplit2) * 16 + c16]
                for kp in cutlass.range_constexpr(1, nsplit2):
                    out = out + red2[(cg16 * nsplit2 + kp) * 16 + c16]
                Y[m * (self.H * self.v_dim) + h * self.v_dim + ctile * self.cols + t] = out.to(BFloat16)
        if cutlass.const_expr(self.publish):
            if cutlass.const_expr(IKET):
                _iket.range_pop()
                _iket.range_push("mv_pub")
            cute.arch.barrier()
            if t == 0:
                cute.arch.fence_acq_rel_gpu()
                arrived = cute.arch.atomic_add(osem.iterator, Int32(1), sem="acq_rel", scope="gpu")
                if arrived == Int32(self.M * self.H * self.nct - 1):
                    cute.arch.fence_acq_rel_gpu()
                    for i in cutlass.range_constexpr(K.Bf16GemmU.flag_copies):
                        osem[96 + i * 32] = Int32(1)
        if cutlass.const_expr(IKET):
            _iket.range_pop()
            _iket.range_pop()

    @cute.jit
    def wo_prefetch(self, bidx: Int32, warp: Int32, lane: Int32, Wo: cute.Tensor):
        """mv_wopf: warp 0 issues this CTA's `wo_per_cta` bulk L2 prefetches of WO_PF_CHUNK bytes each -- chunks
        bidx * per_cta + i (i < per_cta), clipped at the matrix end. The TMA engine fetches them into L2; no register
        or smem traffic, no completion wait (the lines are hits for gemm_o's TMA later, misses at worst)."""
        if warp == Int32(0):
            for i in cutlass.range_constexpr((self.wo_per_cta + WARP - 1) // WARP):
                ci = i * WARP + lane
                chunk = bidx * self.wo_per_cta + ci
                if (ci < Int32(self.wo_per_cta)) & (chunk < Int32(self.wo_chunks)):
                    addr = (Wo.iterator + chunk * (WO_PF_CHUNK // 2)).toint()
                    cute.arch.inline_ptx("cp.async.bulk.prefetch.L2.global [{$r0}], %d;" % WO_PF_CHUNK, read_only_args=[addr])


class MergeVcRows(MergeVcRange):

    def __init__(self, M: int, H: int, latent: int, v_dim: int, topk: int, nb: int, tok: int, R: int,
                 src_rows: int = 0, cols: int = 64):
        super().__init__(M, H, latent, v_dim, topk, nb, tok, cols=cols, src_rows=src_rows, tpc=1, mma=True)
        assert 1 <= R <= min(M, 4), R
        self.R = int(R)
        self.mg = -(-M // self.R)                              # row groups
        self.smem_bytes = max(latent * cols * 2 + self.R * self.G * latent * 4 + 16 * RB_PITCH * 2 + 256, 116 * 1024)
        self.grid = self.mg * H * (v_dim // cols)

    @cute.jit
    def __call__(self, partial: cute.Tensor, stats: cute.Tensor, pos: cute.Tensor, W: cute.Tensor, Y: cute.Tensor,
                 flags: cute.Tensor, osem: cute.Tensor, CSG: cute.Tensor, Wo: cute.Tensor, stream):
        tmb = cute.make_tiled_mma(_bf16_mma_op())
        self.kernel_rows(partial, stats, pos, W, Y, tmb).launch(grid=[self.grid, 1, 1], block=[self.threads, 1, 1],
                                                                smem=self.smem_bytes, stream=stream, use_pdl=K.PDL)

    @cute.kernel
    def kernel_rows(self, partial: cute.Tensor, stats: cute.Tensor, pos: cute.Tensor, W: cute.Tensor, Y: cute.Tensor,
                    tmb: cute.TiledMma):
        if cutlass.const_expr(IKET):
            _iket.range_push("mv_life")
            _iket.range_push("mv_w_issue")
        t, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        lane, warp = cute.arch.lane_idx(), cute.arch.warp_idx()
        mg = bidx // (self.H * self.ct)
        rem = bidx - mg * (self.H * self.ct)
        h = rem // self.ct
        ctile = rem - h * self.ct
        m0 = mg * self.R
        smem = cutlass.utils.SmemAllocator()
        wsm = smem.allocate_tensor(BFloat16, cute.make_layout((self.latent * self.cols,)), byte_alignment=128)
        red = smem.allocate_tensor(Float32, cute.make_layout((self.R * self.G * self.latent,)), byte_alignment=16)
        cs16 = smem.allocate_tensor(BFloat16, cute.make_layout((16 * RB_PITCH,)), byte_alignment=16)
        # ---- pre-wait: the slab (XOR-swizzled 16-byte chunks: chunk ^ (k & 7)), zero rows R .. 15 of the cs tile
        ks = t // 8
        cg = t - ks * 8
        atom = cute.make_copy_atom(cpasync.CopyG2SOp(cache_mode=cpasync.LoadCacheMode.GLOBAL), BFloat16,
                                   num_bits_per_copy=128)
        for i in cutlass.range_constexpr(8):
            k = ks * 8 + i
            src = cute.make_tensor((W.iterator + ((h * self.latent + k) * self.v_dim + ctile * self.cols + cg * 8)).align(16),
                                   cute.make_layout((8,)))
            dst = cute.make_tensor((wsm.iterator + (k * self.cols + (cg ^ Int32(i)) * 8)).align(16), cute.make_layout((8,)))
            cute.copy(atom, src, dst)
        cute.arch.cp_async_commit_group()
        zero4 = cute.make_rmem_tensor((4,), BFloat16)
        zero4.fill(0.0)
        for r in cutlass.range_constexpr(self.R, 16):
            if t < RB_PITCH // 4:
                cute.autovec_copy(zero4, cute.make_tensor((cs16.iterator + (r * RB_PITCH + t * 4)).align(8),
                                                          cute.make_layout((4,))))
        # per-row producer-data addresses (graph inputs only), before the wait
        neg = Float32(NEG_BIG)
        bg = warp // (self.warps // self.G)
        dqi = (warp - bg * (self.warps // self.G)) * WARP + lane
        ats = []
        oks = []
        pofs = []
        for r in cutlass.range_constexpr(self.R):
            m = m0 + r
            mc = m if m < self.M else Int32(self.M - 1)        # a partial last group: row slots past M repeat the last row
            if cutlass.const_expr(self.src_rows > 0):
                mi = mc if mc < self.src_rows else Int32(self.src_rows - 1)
            else:
                mi = mc
            p = pos[mi].to(Int32)
            count = (p + 1) if (p + 1) < self.topk else Int32(self.topk)
            nba = (count + (self.tok - 1)) // self.tok
            ok = lane < nba
            ib = lane if ok else (nba - 1)
            ats.append(((mc * self.nb + ib) * self.H + h) * 2)
            oks.append(ok)
            po = []
            for j in cutlass.range_constexpr(self.per_g):
                b = bg * self.per_g + j
                ibj = b if b < nba else (nba - 1)
                po.append(((mc * self.nb + ibj) * self.H + h) * self.latent + dqi * 4)
            pofs.append(po)
        if cutlass.const_expr(IKET):
            _iket.range_pop()
            _iket.range_push("mv_pdl_wait")
        if cutlass.const_expr(K.PDL):
            cute.arch.griddepcontrol_wait()
            cute.arch.griddepcontrol_launch_dependents()
        if cutlass.const_expr(IKET):
            _iket.range_pop()
            _iket.range_push("mv_merge")
        # ---- every row's partials and statistics in flight together (one round trip), then row by row through `red`
        vss = []
        mvs = []
        svs = []
        for r in cutlass.range_constexpr(self.R):
            vs = []
            for j in cutlass.range_constexpr(self.per_g):
                v4 = cute.make_rmem_tensor((4,), Float32)
                cute.autovec_copy(cute.make_tensor((partial.iterator + pofs[r][j]).align(16), cute.make_layout((4,))), v4)
                vs.append(v4)
            vss.append(vs)
            mvs.append(stats[ats[r]])
            svs.append(stats[ats[r] + 1])
        invs = []
        for r in cutlass.range_constexpr(self.R):
            mv = mvs[r] if oks[r] else neg
            mx = cute.arch.warp_redux_sync(mv, "fmax")
            w = cute.math.exp(mv - mx)
            w = w if oks[r] else Float32(0.0)
            den = cute.arch.warp_reduction(w * svs[r], operator.add)
            invs.append(Float32(1.0) / den)
            acc = cute.make_rmem_tensor((4,), Float32)
            acc.fill(0.0)
            for j in cutlass.range_constexpr(self.per_g):
                wj = cute.arch.shuffle_sync(w, offset=bg * self.per_g + j)
                for i in cutlass.range_constexpr(4):
                    acc[i] = acc[i] + wj * vss[r][j][i]
            cute.autovec_copy(acc, cute.make_tensor((red.iterator + ((r * self.G + bg) * self.latent + dqi * 4)).align(16),
                                                    cute.make_layout((4,))))
        cute.arch.barrier()                                    # every row's four group partials are in `red`
        if t < self.dq * self.R:                               # thread -> (row rr, float4 dim td): the R rows' sums in parallel
            rr = t // self.dq
            td = t - rr * self.dq
            inv_sel = invs[0]
            for r in cutlass.range_constexpr(1, self.R):
                inv_sel = invs[r] if rr == Int32(r) else inv_sel
            gs = []
            for g in cutlass.range_constexpr(self.G):
                g4 = cute.make_rmem_tensor((4,), Float32)
                cute.autovec_copy(cute.make_tensor((red.iterator + ((rr * self.G + g) * self.latent + td * 4)).align(16),
                                                   cute.make_layout((4,))), g4)
                gs.append(g4)
            c4h = cute.make_rmem_tensor((4,), BFloat16)
            for i in cutlass.range_constexpr(4):
                s = gs[0][i]
                for g in cutlass.range_constexpr(1, self.G):
                    s = s + gs[g][i]
                c4h[i] = (s * inv_sel).to(BFloat16)            # the BF16 `compp` value of row m0 + rr
            cute.autovec_copy(c4h, cute.make_tensor((cs16.iterator + (rr * RB_PITCH + td * 4)).align(8), cute.make_layout((4,))))
        if cutlass.const_expr(IKET):
            _iket.range_pop()
            _iket.range_push("mv_w_wait")
        cute.arch.cp_async_wait_group(0)
        cute.arch.barrier()                                    # the slab and the cs tile are complete
        if cutlass.const_expr(IKET):
            _iket.range_pop()
            _iket.range_push("mv_proj")
        # ---- the tensor-core projection of the R rows: warp w -> columns 8 w .. + 7 (warps >= 8 idle)
        if warp < Int32(8):
            mcg = warp
            g = lane >> 2
            c = lane & 3
            NCH = 4
            accs = []
            rCs = []
            for ch in cutlass.range_constexpr(NCH):
                a4 = cute.make_rmem_tensor((4,), Float32)
                a4.fill(0.0)
                accs.append(a4)
                rCs.append(cute.make_tensor(a4.iterator, cute.make_layout(((2, 2), 1, 1))))
            arow0 = g * RB_PITCH + 2 * c
            arow1 = (g + 8) * RB_PITCH + 2 * c
            for k0 in cutlass.range_constexpr(0, self.latent, 4 * K.BF_K):
                ws = []
                for q in cutlass.range_constexpr(2):
                    kr = k0 + q * 2 * K.BF_K + lane
                    addr = (wsm.iterator + (kr * self.cols + ((mcg ^ (kr & 7)) * 8))).toint()
                    w0, w1, w2, w3 = cute.arch.inline_ptx(LDSM_X4_T_B16, write_only_types=[Int32, Int32, Int32, Int32],
                                                          read_only_args=[addr])
                    ws.append((w0, w1))
                    ws.append((w2, w3))
                for s in cutlass.range_constexpr(4):
                    kb = k0 + s * K.BF_K
                    a8 = cute.make_rmem_tensor((8,), BFloat16)
                    cute.autovec_copy(cute.make_tensor((cs16.iterator + (arow0 + kb)).align(4), cute.make_layout((2,))),
                                      cute.make_tensor(a8.iterator.align(4), cute.make_layout((2,))))
                    cute.autovec_copy(cute.make_tensor((cs16.iterator + (arow1 + kb)).align(4), cute.make_layout((2,))),
                                      cute.make_tensor((a8.iterator + 2).align(4), cute.make_layout((2,))))
                    cute.autovec_copy(cute.make_tensor((cs16.iterator + (arow0 + kb + 8)).align(4), cute.make_layout((2,))),
                                      cute.make_tensor((a8.iterator + 4).align(4), cute.make_layout((2,))))
                    cute.autovec_copy(cute.make_tensor((cs16.iterator + (arow1 + kb + 8)).align(4), cute.make_layout((2,))),
                                      cute.make_tensor((a8.iterator + 6).align(4), cute.make_layout((2,))))
                    rA = cute.make_tensor(a8.iterator, cute.make_layout(((2, 2, 2), 1, 1)))
                    b32 = cute.make_rmem_tensor((2,), Int32)
                    b32[0] = ws[s][0]
                    b32[1] = ws[s][1]
                    rB = cute.make_tensor(cute.recast_ptr(b32.iterator, dtype=BFloat16), cute.make_layout(((2, 2), 1, 1)))
                    cute.gemm(tmb, rCs[s], rA, rB, rCs[s])
            o00 = accs[0][0]
            o01 = accs[0][1]
            for ch in cutlass.range_constexpr(1, NCH):
                o00 = o00 + accs[ch][0]
                o01 = o01 + accs[ch][1]
            ycol = h * self.v_dim + ctile * self.cols + mcg * 8 + 2 * c
            mrow = m0 + g                                      # rows g < R are real (R <= 8: rows g + 8 are always zero)
            if (g < Int32(self.R)) & (mrow < Int32(self.M)):
                Y[mrow * (self.H * self.v_dim) + ycol] = o00.to(BFloat16)
                Y[mrow * (self.H * self.v_dim) + ycol + 1] = o01.to(BFloat16)
        if cutlass.const_expr(IKET):
            _iket.range_pop()
            _iket.range_pop()


class MergeVcTC(MergeVcRange):

    def __init__(self, M: int, H: int, latent: int, v_dim: int, topk: int, nb: int, tok: int, src_rows: int = 0,
                 cols: int = 64, trig_top: bool = False):
        super().__init__(M, H, latent, v_dim, topk, nb, tok, cols=cols, src_rows=src_rows, tpc=1, mma=True)
        self.threads = 256
        self.warps = 8
        self.G = 2                                             # block groups (8 blocks each)
        self.per_g = nb // self.G
        assert self.per_g * self.G == nb and self.dq * self.G == self.threads
        self.ks = self.threads // 8                            # 32 K slices x 16 k for the slab staging
        self.trig_top_tc = bool(trig_top)                      # fire launch_dependents at the top (gemm_o may land early)
        self.smem_bytes = latent * cols * 2 + self.G * latent * 4 + (2 * latent + 16) * 2 + 256
        # min_blocks (TUNE mv_tc_minb): the launch's `min_blocks_per_mp` (nvvm.minctasm) -- the compiler then caps the
        # kernel's registers at 65536 / (min_blocks x 256): 3 -> 85 (allocated 80), the budget that fits beside the
        # attention block's 86 x 512. 0 = the compiler's choice.
        self.min_blocks = 0

    @cute.jit
    def __call__(self, partial: cute.Tensor, stats: cute.Tensor, pos: cute.Tensor, W: cute.Tensor, Y: cute.Tensor,
                 flags: cute.Tensor, osem: cute.Tensor, CSG: cute.Tensor, Wo: cute.Tensor, stream):
        tmb = cute.make_tiled_mma(_bf16_mma_op())
        if cutlass.const_expr(self.min_blocks > 0):
            self.kernel_tc(partial, stats, pos, W, Y, tmb).launch(grid=[self.M * self.H * self.ct, 1, 1],
                                                                  block=[self.threads, 1, 1], smem=self.smem_bytes,
                                                                  stream=stream, use_pdl=K.PDL,
                                                                  min_blocks_per_mp=self.min_blocks,
                                                                  preferred_smem_carveout=100)   # (no device query at CPU compile)
        else:
            self.kernel_tc(partial, stats, pos, W, Y, tmb).launch(grid=[self.M * self.H * self.ct, 1, 1],
                                                                  block=[self.threads, 1, 1], smem=self.smem_bytes,
                                                                  stream=stream, use_pdl=K.PDL)

    @cute.kernel
    def kernel_tc(self, partial: cute.Tensor, stats: cute.Tensor, pos: cute.Tensor, W: cute.Tensor, Y: cute.Tensor,
                  tmb: cute.TiledMma):
        if cutlass.const_expr(IKET):
            _iket.range_push("mv_life")
            _iket.range_push("mv_w_issue")
        if cutlass.const_expr(K.PDL and self.trig_top_tc):
            cute.arch.griddepcontrol_launch_dependents()
        t, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        lane, warp = cute.arch.lane_idx(), cute.arch.warp_idx()
        m = bidx // (self.H * self.ct)
        rem = bidx - m * (self.H * self.ct)
        h = rem // self.ct
        ctile = rem - h * self.ct
        if cutlass.const_expr(self.src_rows > 0):
            mi = m if m < self.src_rows else Int32(self.src_rows - 1)
        else:
            mi = m
        smem = cutlass.utils.SmemAllocator()
        wsm = smem.allocate_tensor(BFloat16, cute.make_layout((self.latent * self.cols,)), byte_alignment=128)
        red = smem.allocate_tensor(Float32, cute.make_layout((self.G * self.latent,)), byte_alignment=16)
        cs16 = smem.allocate_tensor(BFloat16, cute.make_layout((2 * self.latent + 16,)), byte_alignment=16)
        # ---- pre-wait: the slab (thread -> 16 k x 8 columns: ks = t // 8 owns k 16 ks .. + 15, cg = t % 8 the 16-byte
        # chunk), XOR-swizzled (chunk ^ (k & 7)); the zero region of cs16; the row's producer-data addresses
        ks = t // 8
        cg = t - ks * 8
        atom = cute.make_copy_atom(cpasync.CopyG2SOp(cache_mode=cpasync.LoadCacheMode.GLOBAL), BFloat16,
                                   num_bits_per_copy=128)
        for i in cutlass.range_constexpr(16):
            k = ks * 16 + i
            src = cute.make_tensor((W.iterator + ((h * self.latent + k) * self.v_dim + ctile * self.cols + cg * 8)).align(16),
                                   cute.make_layout((8,)))
            dst = cute.make_tensor((wsm.iterator + (k * self.cols + (cg ^ Int32(i & 7)) * 8)).align(16), cute.make_layout((8,)))
            cute.copy(atom, src, dst)
        cute.arch.cp_async_commit_group()
        zero16 = Float32(0.0).to(BFloat16)
        cs16[self.latent + 2 * t] = zero16
        cs16[self.latent + 2 * t + 1] = zero16
        if t < 8:
            cs16[self.latent + 512 + 2 * t] = zero16
            cs16[self.latent + 512 + 2 * t + 1] = zero16
        p = pos[mi].to(Int32)
        count = (p + 1) if (p + 1) < self.topk else Int32(self.topk)
        nba = (count + (self.tok - 1)) // self.tok
        neg = Float32(NEG_BIG)
        ok = lane < nba
        ib = lane if ok else (nba - 1)
        at = ((m * self.nb + ib) * self.H + h) * 2
        bg = t // self.dq                                      # block group (0 / 1: blocks 8 bg .. 8 bg + 7)
        dqi = t - bg * self.dq
        pofs = []
        for j in cutlass.range_constexpr(self.per_g):
            b = bg * self.per_g + j
            ibj = b if b < nba else (nba - 1)
            pofs.append(((m * self.nb + ibj) * self.H + h) * self.latent + dqi * 4)
        if cutlass.const_expr(IKET):
            _iket.range_pop()
            _iket.range_push("mv_pdl_wait")
        if cutlass.const_expr(K.PDL):
            cute.arch.griddepcontrol_wait()
            if cutlass.const_expr(not self.trig_top_tc):
                cute.arch.griddepcontrol_launch_dependents()
        if cutlass.const_expr(IKET):
            _iket.range_pop()
            _iket.range_push("mv_merge")
        vs = []
        for j in cutlass.range_constexpr(self.per_g):
            v4 = cute.make_rmem_tensor((4,), Float32)
            cute.autovec_copy(cute.make_tensor((partial.iterator + pofs[j]).align(16), cute.make_layout((4,))), v4)
            vs.append(v4)
        mv = stats[at]
        sv = stats[at + 1]
        mv = mv if ok else neg
        mx = cute.arch.warp_redux_sync(mv, "fmax")
        w = cute.math.exp(mv - mx)
        w = w if ok else Float32(0.0)
        den = cute.arch.warp_reduction(w * sv, operator.add)
        inv = Float32(1.0) / den
        acc = cute.make_rmem_tensor((4,), Float32)
        acc.fill(0.0)
        for j in cutlass.range_constexpr(self.per_g):
            wj = cute.arch.shuffle_sync(w, offset=bg * self.per_g + j)
            for i in cutlass.range_constexpr(4):
                acc[i] = acc[i] + wj * vs[j][i]
        cute.autovec_copy(acc, cute.make_tensor((red.iterator + (bg * self.latent + dqi * 4)).align(16), cute.make_layout((4,))))
        cute.arch.barrier()
        if t < self.dq:
            g0 = cute.make_rmem_tensor((4,), Float32)
            g1 = cute.make_rmem_tensor((4,), Float32)
            cute.autovec_copy(cute.make_tensor((red.iterator + (t * 4)).align(16), cute.make_layout((4,))), g0)
            cute.autovec_copy(cute.make_tensor((red.iterator + (self.latent + t * 4)).align(16), cute.make_layout((4,))), g1)
            c4h = cute.make_rmem_tensor((4,), BFloat16)
            for i in cutlass.range_constexpr(4):
                c4h[i] = ((g0[i] + g1[i]) * inv).to(BFloat16)   # the BF16 `compp` value
            cute.autovec_copy(c4h, cute.make_tensor((cs16.iterator + t * 4).align(8), cute.make_layout((4,))))
        if cutlass.const_expr(IKET):
            _iket.range_pop()
            _iket.range_push("mv_w_wait")
        cute.arch.cp_async_wait_group(0)
        cute.arch.barrier()                                    # the slab, the zero region and `cs` are complete
        if cutlass.const_expr(IKET):
            _iket.range_pop()
            _iket.range_push("mv_proj")
        # ---- the tensor-core projection: warp w -> columns 8 w .. + 7 (MergeVcRange.mma's v3 form)
        mcg = warp
        g = lane >> 2
        c = lane & 3
        is_row0 = g == Int32(0)
        abase = (2 * c) if is_row0 else Int32(self.latent)
        NCH = 4
        accs = []
        rCs = []
        for ch in cutlass.range_constexpr(NCH):
            a4 = cute.make_rmem_tensor((4,), Float32)
            a4.fill(0.0)
            accs.append(a4)
            rCs.append(cute.make_tensor(a4.iterator, cute.make_layout(((2, 2), 1, 1))))
        a8s = []
        rAs = []
        for ch in cutlass.range_constexpr(NCH):
            a8 = cute.make_rmem_tensor((8,), BFloat16)
            a8.fill(0.0)
            a8s.append(a8)
            rAs.append(cute.make_tensor(a8.iterator, cute.make_layout(((2, 2, 2), 1, 1))))
        for k0 in cutlass.range_constexpr(0, self.latent, 4 * K.BF_K):
            ws = []
            for q in cutlass.range_constexpr(2):
                kr = k0 + q * 2 * K.BF_K + lane
                addr = (wsm.iterator + (kr * self.cols + ((mcg ^ (kr & 7)) * 8))).toint()
                w0, w1, w2, w3 = cute.arch.inline_ptx(LDSM_X4_T_B16, write_only_types=[Int32, Int32, Int32, Int32],
                                                      read_only_args=[addr])
                ws.append((w0, w1))
                ws.append((w2, w3))
            for s in cutlass.range_constexpr(4):
                kb = k0 + s * K.BF_K
                a8 = a8s[s]
                cute.autovec_copy(cute.make_tensor((cs16.iterator + (abase + kb)).align(4), cute.make_layout((2,))),
                                  cute.make_tensor(a8.iterator.align(4), cute.make_layout((2,))))
                cute.autovec_copy(cute.make_tensor((cs16.iterator + (abase + kb + 8)).align(4), cute.make_layout((2,))),
                                  cute.make_tensor((a8.iterator + 4).align(4), cute.make_layout((2,))))
                b32 = cute.make_rmem_tensor((2,), Int32)
                b32[0] = ws[s][0]
                b32[1] = ws[s][1]
                rB = cute.make_tensor(cute.recast_ptr(b32.iterator, dtype=BFloat16), cute.make_layout(((2, 2), 1, 1)))
                cute.gemm(tmb, rCs[s], rAs[s], rB, rCs[s])
        if is_row0:
            o0 = accs[0][0]
            o1 = accs[0][1]
            for ch in cutlass.range_constexpr(1, NCH):
                o0 = o0 + accs[ch][0]
                o1 = o1 + accs[ch][1]
            ybase = m * (self.H * self.v_dim) + h * self.v_dim + ctile * self.cols + mcg * 8 + 2 * c
            Y[ybase] = o0.to(BFloat16)
            Y[ybase + 1] = o1.to(BFloat16)
        if cutlass.const_expr(IKET):
            _iket.range_pop()
            _iket.range_pop()
