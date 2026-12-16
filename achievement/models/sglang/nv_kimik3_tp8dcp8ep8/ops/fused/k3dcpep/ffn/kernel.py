"""Kimi-K3 layer 0 dense MLP (rank 0 of TP8) for DSPARK verify batches, in CuTe-DSL (tcgen05 / TMEM / TMA).

    x [N, 7168] -> gate_up GEMM [8448, 7168] -> SiTU-and-mul (4 / 25) -> down GEMM [7168, 4224] => partial [N, 7168]

Both GEMMs run "swap-AB" with 2-CTA tcgen05 MMAs: the weight rows are the MMA's M operand (`rows` per CTA, 64 by
default: an M=128 cta_group::2 MMA, full rate) and the N <= 384 token rows are its N operand (split by halves across
the CTA pair), so no token padding is wasted and no split-K is needed (132 / 112 CTAs). GEMM1's CTA tile stacks rows/2
gate rows over the rows/2 up rows of the same intermediate block, so SiTU runs in GEMM1's epilogue and the activation
goes to GEMM2 as BF16. The weights (HBM) and the token tiles (L2) stream through separate SMEM rings so the weight
ring can be deep enough to cover HBM latency. Both kernels use programmatic dependent launch: the weight stream starts
before the previous kernel finishes; the token loads (and every write) wait for it.

The fused paths write the down-projection accumulator directly from registers to the output. Warp lanes store
adjacent BF16 features, avoiding the final shared-memory staging, proxy fence, and TMA-store completion wait.
"""
from __future__ import annotations

import re
import torch

import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
import cutlass.utils as utils
import cutlass.utils.blackwell_helpers as sm100_utils
from cutlass.cute.experimental import iket
from cutlass.cute.nvgpu import cpasync, tcgen05
from cutlass.cute.runtime import make_fake_compact_tensor, make_fake_stream
from cutlass._mlir.dialects import llvm, nvvm
try:
    from cutlass.address_space import AddressSpace
except ImportError:             # cutlass-dsl 4.8 (SGLang 0.5.23's venv): the public cutlass namespace
    from cutlass import AddressSpace
from cutlass.cutlass_dsl import T, dsl_user_op, Int32, Float32

HIDDEN = 7168
INTER = 4224                    # rank 0's share of the 33792 intermediate
GU_ROWS = 2 * INTER             # gate rows 0 .. 4223 | up rows 4224 .. 8447
BK = 64                         # K elements per stage (128 B of BF16: one 128B-swizzle atom)
SITU_BETA, SITU_LINEAR_BETA = 4.0, 25.0
LOG2E = 1.4426950408889634
SMEM_LIMIT = 227 * 1024
SMEM_RES = [4096]
# TMA L2 cache-policy descriptors (CUTLASS CacheHintSm90). Weights may only ever get EVICT_FIRST (streamed through
# L2 at the lowest priority, never retained): the task forbids L2-retention policies on the weight loads.
L2_POLICY = {"normal": 0x1000000000000000, "first": 0x12F0000000000000, "last": 0x14F0000000000000}
BAR2_WORD = 2 + 2 * 148
EL_WORD, EL_SLOTS = BAR2_WORD + 4, 52
AB_WORD, AB_SLOTS = EL_WORD + 4 * EL_SLOTS, 16
LG_WORD = AB_WORD + 8 * AB_SLOTS
LG2_WORD = LG_WORD + 1
CTR_WORDS = LG_WORD + 2             # grid-barrier counter words (+ per-CTA epochs / flags of the flag variants)
TL_SLOTS, TL_EV, TL_BASE = 16, 24, 640
TL_WORDS = TL_BASE + 2 * TL_SLOTS * 148 * TL_EV
# debug "kbtl" (timing only): clock64 per k-block of CTAs 0..3 (weight-producer acquire, token-producer acquire,
# MMA A-wait done, MMA B-wait done; phase 1 then phase 2), after the tl words
KB_CTAS, KB_N = 4, 2 * (HIDDEN // BK + INTER // BK)
KB_BASE = TL_WORDS
KB_STREAMS = 6                      # + (FusedMLP2) the observed TMA arrival times of weight / token stages
KB_WORDS = KB_BASE + 2 * KB_CTAS * KB_STREAMS * KB_N
SYNC_FLAGS = 2 + 148                # StreamKNSplit sync words: barrier counter (2), epochs (148), flags
SYNC_WORDS = SYNC_FLAGS + 2 * 37 * 4 + 8 + 148 * 8    # + debug words + per-CTA debug timeline
WS_ELEMS = 2 * 37 * 4 * 128 * 192    # StreamKNSplit fp32 partial workspace (n_pad <= 384)
STAGES = {160: (11, 8), 192: (9, 8), 224: (11, 7), 256: (8, 6), 288: (8, 8), 320: (8, 7), 352: (7, 7), 384: (6, 6)}
WK2_SB = {160: 9}
NSPLIT_STAGES = {288: (9, 7), 320: (9, 7), 352: (9, 7), 384: (8, 7)}


class WeightStreamGemm:
    """One 2-CTA pair per 2*rows weight rows, full K. A = weights (K-major), B = activations (K-major).

    situ=True : CTA tile t = gate rows [h t, h t + h) then up rows [h t, h t + h) (h = rows / 2); the epilogue
                writes act[:, h t : h t + h] = bf16(situ(bf16(g), bf16(u))).
    situ=False: CTA tile t = rows [rows t, rows t + rows); the epilogue writes out[:, rows t : ...] = bf16(acc).
    CTAs 2p, 2p+1 form a cluster and run one cta_group::2 MMA of M = 2 rows; each holds half of the token rows.
    """

    def __init__(self, n_tok: int, situ: bool, rows: int = 64, sa: int = 0, sb: int = 0, pdl: bool = True,
                 mc: int = 1, bk: int = BK, krot: bool = True, bepi: bool = True, debug: str = ""):
        self.n_tok, self.situ, self.rows, self.pdl = n_tok, situ, rows, pdl
        self.bepi = bepi           # batched epilogue: stage the whole accumulator in the idle rings, one pass
        self.mc = mc                                       # MMA pairs per cluster sharing (multicasting) B
        self.iket, self.no_epi, self.no_mma = "iket" in debug, "no_epi" in debug, "no_mma" in debug
        self.no_b = "no_b" in debug
        self.bk = bk
        self.krot = krot          # pair p walks K starting at k-block p * k_blocks / pairs (spreads L2 / HBM requests)
        self.m_inst = 2 * rows
        assert self.m_inst in (128, 256)
        # MMA N per instruction <= 256, multiple of 16; split the token tile into equal atoms
        self.n_atoms = 1 if n_tok <= 256 else 2
        step = 16 * self.n_atoms
        self.n_pad = (n_tok + step - 1) // step * step
        self.n_atom = self.n_pad // self.n_atoms
        self.k_total = HIDDEN if situ else INTER
        self.n_ctas = (GU_ROWS if situ else HIDDEN) // rows
        assert self.n_ctas % (2 * mc) == 0
        self.k_blocks = self.k_total // bk
        self.mma_tiler = (self.m_inst, self.n_pad, bk)
        # a 2-CTA M=128 accumulator folds its 64 rows x N into 128 lanes x N/2 (token halves on lanes 0-63 / 64-127)
        self.folded = self.m_inst == 128
        self.halves = 2 if self.folded else 1
        acc_cols = self.n_pad // self.halves
        self.tmem_cols = max(32, 1 << (acc_cols - 1).bit_length())
        self.epi_cols = next(c for c in (32, 16, 8) if (acc_cols // self.n_atoms) % c == 0)
        self.out_cols = rows // 2 if situ else rows       # output columns per CTA (act j's or out features)
        T, H = self.epi_cols, self.halves
        if bepi:
            epi_bytes = 0
            # whole-tile staging inside the ring: bf16 rows (situ) and the [n_pad, out_cols] output tile
            self.stage_row = self.n_pad + 8
            self.stage_bytes = (rows * self.stage_row * 2) if situ else 0
            self.outall_bytes = self.n_pad * self.out_cols * 2
            self.ts = self.n_pad if self.n_pad <= 256 else self.n_pad // 2   # tokens per TMA store box
        else:
            epi_bytes = 2 * H * T * self.out_cols * 2 + (2 * H * rows * (T + 8) * 2 if situ else 0)
        a_stage = rows * bk * 2
        b_stage = (self.n_pad // 2) * bk * 2
        self.a_stage, self.b_stage = a_stage, b_stage
        budget = SMEM_LIMIT - epi_bytes - 4096
        if not sb:
            tsa, tsb = STAGES[min(STAGES, key=lambda n: abs(n - self.n_pad))]
            sb = tsb
            sa = sa or tsa
        self.sb = sb
        self.sa = min(32 if bepi else (sa or 32), (budget - self.sb * b_stage) // a_stage)
        if bepi and sa:
            self.sa = min(sa, self.sa)
        self.ring_bytes = self.sa * a_stage + self.sb * b_stage
        assert self.sa >= 2 and self.ring_bytes <= budget, (self.sa, self.sb)
        if bepi:
            assert self.stage_bytes + self.outall_bytes <= self.ring_bytes
        self.threads = 224       # warps 0-3 epilogue, 4 MMA, 5 weight (A) producer, 6 token (B) producer

    def _push(self, name):
        if self.iket:
            iket.range_push(name)

    def _pop(self):
        if self.iket:
            iket.range_pop()

    @cute.jit
    def __call__(self, w: cute.Tensor, b: cute.Tensor, out: cute.Tensor, stream):
        if cutlass.const_expr(self.situ):
            K = self.k_total
            h = self.rows // 2
            mA = cute.make_tensor(
                w.iterator, cute.make_layout(((h, 2, INTER // h), K), stride=((K, INTER * K, h * K), 1)))
        else:
            mA = w
        op = tcgen05.MmaF16BF16Op(
            cutlass.BFloat16, cutlass.Float32, (self.m_inst, self.n_atom, 16), tcgen05.CtaGroup.TWO,
            tcgen05.OperandSource.SMEM, tcgen05.OperandMajorMode.K, tcgen05.OperandMajorMode.K,
        )
        tiled_mma = cute.make_tiled_mma(op)
        cluster_layout_vmnk = cute.tiled_divide(cute.make_layout((2 * self.mc, 1, 1)), (tiled_mma.thr_id.shape,))
        a_smem_layout = sm100_utils.make_smem_layout_a(tiled_mma, self.mma_tiler, cutlass.BFloat16, self.sa)
        b_smem_layout = sm100_utils.make_smem_layout_b(tiled_mma, self.mma_tiler, cutlass.BFloat16, self.sb)
        a_one = cute.select(a_smem_layout, mode=[0, 1, 2])
        b_one = cute.select(b_smem_layout, mode=[0, 1, 2])
        tma_atom_a, tma_a = cute.nvgpu.make_tiled_tma_atom_A(
            cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.TWO), mA, a_one, self.mma_tiler, tiled_mma,
            cluster_layout_vmnk.shape)
        b_op = cpasync.CopyBulkTensorTileG2SMulticastOp(tcgen05.CtaGroup.TWO) if self.mc > 1 \
            else cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.TWO)
        tma_atom_b, tma_b = cute.nvgpu.make_tiled_tma_atom_B(b_op, b, b_one, self.mma_tiler, tiled_mma,
                                                             cluster_layout_vmnk.shape)
        # the leader's full barriers count both CTAs' bytes
        self.tx_a = cute.size_in_bytes(cutlass.BFloat16, a_one) * 2
        self.tx_b = cute.size_in_bytes(cutlass.BFloat16, b_one) * 2
        # epilogue output tile: (tokens, out_cols columns), columns contiguous
        ot = self.ts if self.bepi else self.epi_cols
        out_tile_layout = cute.make_layout((ot, self.out_cols), stride=(self.out_cols, 1))
        tma_atom_o, tma_o = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileS2GOp(), out, out_tile_layout,
                                                        (ot, self.out_cols))
        self.kernel(tiled_mma, tma_atom_a, tma_a, tma_atom_b, tma_b, tma_atom_o, tma_o, a_smem_layout, b_smem_layout,
                    cluster_layout_vmnk).launch(
            grid=(self.n_ctas, 1, 1), block=(self.threads, 1, 1), cluster=(2 * self.mc, 1, 1), stream=stream,
            use_pdl=self.pdl,
        )

    @cute.kernel
    def kernel(self, tiled_mma: cute.TiledMma, tma_atom_a: cute.CopyAtom, mA: cute.Tensor,
               tma_atom_b: cute.CopyAtom, mB: cute.Tensor, tma_atom_o: cute.CopyAtom, mOut: cute.Tensor,
               a_smem_layout: cute.ComposedLayout, b_smem_layout: cute.ComposedLayout,
               cluster_layout_vmnk: cute.Layout):
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        v = bidx % 2                                       # rank in the MMA pair
        pair_tile = bidx // 2
        is_leader = v == 0
        cta_rank = cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())
        cta_coord_vmnk = cluster_layout_vmnk.get_flat_coord(cta_rank)
        if cutlass.const_expr(self.pdl):
            # dependents may launch now: they only touch our outputs after their own griddepcontrol.wait
            cute.arch.griddepcontrol_launch_dependents()

        @cute.struct
        class SharedStorage:
            a_mbar: cute.struct.MemRange[cutlass.Int64, self.sa * 2]
            b_mbar: cute.struct.MemRange[cutlass.Int64, self.sb * 2]
            acc_mbar: cute.struct.MemRange[cutlass.Int64, 2]
            tmem_dealloc_mbar: cutlass.Int64
            tmem_holding: cutlass.Int32

        smem = utils.SmemAllocator()
        storage = smem.allocate(SharedStorage)
        T, H = self.epi_cols, self.halves
        h = self.rows // 2
        sGU = None
        if cutlass.const_expr(self.bepi):
            # one region: the A and B rings during the mainloop, the epilogue staging after it
            ring = smem.allocate(self.ring_bytes, 1024)
            sA = cute.make_tensor(cute.recast_ptr(ring, a_smem_layout.inner, dtype=cutlass.BFloat16),
                                  a_smem_layout.outer)
            sB = cute.make_tensor(cute.recast_ptr(ring + self.sa * self.a_stage, b_smem_layout.inner,
                                                  dtype=cutlass.BFloat16), b_smem_layout.outer)
            sStage = cute.make_tensor(cute.recast_ptr(ring, dtype=cutlass.BFloat16),
                                      cute.make_layout((self.rows, self.n_pad), stride=(self.stage_row, 1)))
            sOut = cute.make_tensor(cute.recast_ptr(ring + self.stage_bytes, dtype=cutlass.BFloat16),
                                    cute.make_layout((self.ts, self.out_cols, self.n_pad // self.ts),
                                                     stride=(self.out_cols, 1, self.ts * self.out_cols)))
        else:
            sA = smem.allocate_tensor(cutlass.BFloat16, a_smem_layout.outer, byte_alignment=128,
                                      swizzle=a_smem_layout.inner)
            sB = smem.allocate_tensor(cutlass.BFloat16, b_smem_layout.outer, byte_alignment=128,
                                      swizzle=b_smem_layout.inner)
            # epilogue staging (double-buffered): sGU = bf16 accumulator rows (row, token), padded 16 B per
            # row; sOut = the output tile (token, column) the TMA store reads
            if cutlass.const_expr(self.situ):
                sGU = smem.allocate_tensor(cutlass.BFloat16, cute.make_layout(
                    (2, H, self.rows, T), stride=(H * self.rows * (T + 8), self.rows * (T + 8), T + 8, 1)),
                    byte_alignment=128)
            sOut = smem.allocate_tensor(cutlass.BFloat16, cute.make_layout(
                (T, self.out_cols, 2 * H), stride=(self.out_cols, 1, T * self.out_cols)), byte_alignment=128)

        if warp_idx == 5:
            cpasync.prefetch_descriptor(tma_atom_a)
        if warp_idx == 6:
            cpasync.prefetch_descriptor(tma_atom_b)
            cpasync.prefetch_descriptor(tma_atom_o)

        # A (weights): each pair loads its own rows. B (tokens): the mc pairs of a cluster share the token tile;
        # each CTA loads 1/mc of its half and multicasts it, so every B empty barrier collects mc MMA releases
        a_producer, a_consumer = pipeline.PipelineTmaUmma.create(
            num_stages=self.sa,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            tx_count=self.tx_a, barrier_storage=storage.a_mbar.data_ptr(),
            cta_layout_vmnk=cluster_layout_vmnk, mcast_mode_mn=(1, 0), defer_sync=True,
        ).make_participants()
        b_producer, b_consumer = pipeline.PipelineTmaUmma.create(
            num_stages=self.sb,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, self.mc),
            tx_count=self.tx_b, barrier_storage=storage.b_mbar.data_ptr(),
            cta_layout_vmnk=cluster_layout_vmnk, mcast_mode_mn=(0, 1) if self.mc > 1 else (1, 0),
            defer_sync=True,
        ).make_participants()
        b_mcast_mask = None
        if cutlass.const_expr(self.mc > 1):
            b_mcast_mask = cpasync.create_tma_multicast_mask(cluster_layout_vmnk, cta_coord_vmnk, mcast_mode=1)
        acc_producer, acc_consumer = pipeline.PipelineUmmaAsync.create(
            num_stages=1,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 4 * 2),
            barrier_storage=storage.acc_mbar.data_ptr(),
            cta_layout_vmnk=cluster_layout_vmnk, defer_sync=True,
        ).make_participants()
        tmem_alloc_barrier = pipeline.NamedBarrier(barrier_id=1, num_threads=32 * 5)
        epi_barrier = pipeline.NamedBarrier(barrier_id=2, num_threads=128)
        tmem = utils.TmemAllocator(storage.tmem_holding.ptr, barrier_for_retrieve=tmem_alloc_barrier,
                                   allocator_warp_id=0, is_two_cta=True,
                                   two_cta_tmem_dealloc_mbar_ptr=storage.tmem_dealloc_mbar.ptr)
        pipeline.pipeline_init_arrive(cluster_shape_mn=cluster_layout_vmnk, is_relaxed=True)

        # (bM, bK, RestK) / (bN, bK, RestK) for this pair's M tile
        gA = cute.local_tile(mA, self.mma_tiler, (pair_tile, 0, None), proj=(1, None, 1))
        gB = cute.local_tile(mB, self.mma_tiler, (pair_tile, 0, None), proj=(None, 1, 1))
        thr_mma = tiled_mma.get_slice(v)
        tCgA = thr_mma.partition_A(gA)
        tCgB = thr_mma.partition_B(gB)
        tCrA = tiled_mma.make_fragment_A(sA)
        tCrB = tiled_mma.make_fragment_B(sB)
        acc_shape = tiled_mma.partition_shape_C(self.mma_tiler[:2])
        tCtAcc_fake = tiled_mma.make_fragment_C(acc_shape)
        tAsA, tAgA = cpasync.tma_partition(tma_atom_a, 0, cute.make_layout(1),
                                           cute.group_modes(sA, 0, 3), cute.group_modes(tCgA, 0, 3))
        tBsB, tBgB = cpasync.tma_partition(tma_atom_b, cta_coord_vmnk[1],
                                           cute.make_layout(cute.size(cluster_layout_vmnk, mode=[1])),
                                           cute.group_modes(sB, 0, 3), cute.group_modes(tCgB, 0, 3))

        pipeline.pipeline_init_wait(cluster_shape_mn=cluster_layout_vmnk)
        rot = (pair_tile * self.k_blocks) // (self.n_ctas // 2) if cutlass.const_expr(self.krot) else 0

        if warp_idx == 5:
            # weight producer: independent of the previous kernel, starts right away
            self._push("a_loop")
            for k in cutlass.range(self.k_blocks, unroll=1):
                ha = a_producer.acquire_and_advance()
                kk = k + rot
                if kk >= self.k_blocks:
                    kk = kk - self.k_blocks
                cute.copy(tma_atom_a, tAgA[(None, kk)], tAsA[(None, ha.index)], tma_bar_ptr=ha.barrier)
            self._pop()
            a_producer.tail()
        elif warp_idx == 6:
            # token producer: x / act are written by the previous kernel
            if cutlass.const_expr(self.pdl):
                cute.arch.griddepcontrol_wait()
            self._push("b_loop")
            for k in cutlass.range(self.k_blocks, unroll=1):
                if cutlass.const_expr(self.no_b):
                    b_producer.acquire_and_advance(expected_tx=cutlass.Int32(0))
                else:
                    hb = b_producer.acquire_and_advance()
                    kk = k + rot
                    if kk >= self.k_blocks:
                        kk = kk - self.k_blocks
                    cute.copy(tma_atom_b, tBgB[(None, kk)], tBsB[(None, hb.index)], tma_bar_ptr=hb.barrier,
                              mcast_mask=b_mcast_mask)
            self._pop()
            b_producer.tail()
        elif warp_idx == 4:
            # MMA issuer (leader CTA of the pair only)
            tmem.wait_for_alloc()
            tmem_ptr = tmem.retrieve_ptr(cutlass.Float32)
            tCtAcc = cute.make_tensor(tmem_ptr, tCtAcc_fake.layout)
            if is_leader:
                self._push("mma_loop")
                acc_empty = acc_producer.acquire_and_advance()
                tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
                for k in cutlass.range(self.k_blocks, unroll=1):
                    self._push("wait_a")
                    ha = a_consumer.wait_and_advance()
                    self._pop()
                    self._push("wait_b")
                    hb = b_consumer.wait_and_advance()
                    self._pop()
                    if cutlass.const_expr(not self.no_mma):
                        for kb in cutlass.range_constexpr(cute.size(tCrA, mode=[2])):
                            cute.gemm(tiled_mma, tCtAcc, tCrA[(None, None, kb, ha.index)],
                                      tCrB[(None, None, kb, hb.index)], tCtAcc)
                            tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                    ha.release()
                    hb.release()
                acc_empty.commit()
                self._pop()
        elif warp_idx < 4:
            # Epilogue warps 0-3
            tmem.allocate(self.tmem_cols)
            tmem.wait_for_alloc()
            tmem_ptr = tmem.retrieve_ptr(cutlass.Float32)
            tCtAcc = cute.make_tensor(tmem_ptr, tCtAcc_fake.layout)
            T, H = self.epi_cols, self.halves
            h = self.rows // 2
            # accumulator ((rows, n_atom), 1, n_atoms) -> (rows, (n_atom, n_atoms)): a (row, token) view of TMEM
            acc_l = tCtAcc.layout
            tAcc = cute.make_tensor(tCtAcc.iterator, cute.make_layout(
                (acc_l.shape[0][0], (acc_l.shape[0][1], acc_l.shape[2])),
                stride=(acc_l.stride[0][0], (acc_l.stride[0][1], acc_l.stride[2]))))
            # 128 epilogue threads x Ld32x32b: one TMEM lane each. Folded: token columns [0, n_atom/2) of each atom on
            # lanes 0..63 and [n_atom/2, n_atom) on lanes 64..127
            if cutlass.const_expr(self.folded):
                epi_tile = (self.rows, cute.make_layout((T, 2), stride=(1, self.n_atom // 2)))
            else:
                epi_tile = (self.rows, T)
            tAcc_epi = cute.flat_divide(tAcc, epi_tile)
            t2r_atom = cute.make_copy_atom(tcgen05.Ld32x32bOp(getattr(tcgen05.Repetition, f"x{T}")), cutlass.Float32)
            tiled_t2r = tcgen05.make_tmem_copy(t2r_atom, tAcc_epi[(None, None, 0, 0)])
            thr_t2r = tiled_t2r.get_slice(tidx)
            tTR_tAcc = thr_t2r.partition_S(tAcc_epi)
            cAcc_epi = cute.flat_divide(cute.make_identity_tensor((self.rows, self.n_pad)), epi_tile)
            tTR_cAcc = thr_t2r.partition_D(cAcc_epi)
            tTR_rAcc = cute.make_rmem_tensor(tTR_cAcc[(None, None, None, 0, 0)].shape, cutlass.Float32)
            n_chunks = cute.size(tTR_tAcc, mode=[4])
            chunks_per_atom = n_chunks // self.n_atoms
            # TMA store view of this CTA's output columns: (T, out_cols, token tiles)
            tOs = tOg = None
            if cutlass.const_expr(not self.bepi):
                gOut = cute.local_tile(mOut, (T, self.out_cols), (None, bidx))
                tOs, tOg = cpasync.tma_partition(tma_atom_o, 0, cute.make_layout(1),
                                                 cute.group_modes(sOut, 0, 2), cute.group_modes(gOut, 0, 2))
            lane_row = tidx % self.rows                       # the TMEM lane's accumulator row
            lane_half = tidx // self.rows                     # token half (folded layout only)
            rGU = cute.make_rmem_tensor(cute.make_layout(T), cutlass.BFloat16)

            self._push("acc_wait")
            acc_consumer.wait_and_advance()
            self._pop()
            self._push("epilogue")
            if cutlass.const_expr(self.bepi):
                gOutB = cute.local_tile(mOut, (self.ts, self.out_cols), (None, bidx))
                tOsB, tOgB = cpasync.tma_partition(tma_atom_o, 0, cute.make_layout(1),
                                                   cute.group_modes(sOut, 0, 2), cute.group_modes(gOutB, 0, 2))
                # 1. TMEM -> registers -> SMEM (bf16): every chunk of this thread's TMEM lane
                for c in cutlass.range(n_chunks, unroll=1):
                    cute.copy(tiled_t2r, tTR_tAcc[(None, None, None, 0, c)], tTR_rAcc)
                    atom = c // chunks_per_atom
                    cw = c % chunks_per_atom
                    t0 = atom * self.n_atom + lane_half * (self.n_atom // H) + cw * T
                    if cutlass.const_expr(self.situ):
                        rGU.store(tTR_rAcc.load().to(cutlass.BFloat16))
                        cute.autovec_copy(rGU, cute.local_tile(sStage[(lane_row, None)], (T,), (t0 // T,)))
                    else:
                        for i in cutlass.range_constexpr(T):
                            sOut[(t0 % self.ts + i, lane_row, t0 // self.ts)] = tTR_rAcc[i].to(cutlass.BFloat16)
                if cutlass.const_expr(self.situ):
                    epi_barrier.arrive_and_wait()
                    # 2. thread -> (act column j, every 4th group of 8 tokens):
                    #    act = 4 tanh(g/4) sigmoid(g) 25 tanh(u/25) = 100 (1-s)(1-q) / ((1+s)(1+s^2)(1+q)),
                    #    s = e^(-g/2), q = e^(-2u/25) (clamps g >= -30, u >= -250 keep it finite; effect < 1e-8)
                    ja = tidx % h
                    qa = tidx // h
                    rg8 = cute.make_rmem_tensor(cute.make_layout(8), cutlass.BFloat16)
                    ru8 = cute.make_rmem_tensor(cute.make_layout(8), cutlass.BFloat16)
                    for grp in cutlass.range(qa, self.n_pad // 8, 128 // h, unroll=1):
                        cute.autovec_copy(cute.local_tile(sStage[(ja, None)], (8,), (grp,)), rg8)
                        cute.autovec_copy(cute.local_tile(sStage[(h + ja, None)], (8,), (grp,)), ru8)
                        for i in cutlass.range_constexpr(8):
                            g = cute.arch.fmax(rg8[i].to(cutlass.Float32), cutlass.Float32(-30.0))
                            u = cute.arch.fmax(ru8[i].to(cutlass.Float32), cutlass.Float32(-250.0))
                            sg = cute.math.exp2(g * (-0.5 * LOG2E), fastmath=True)
                            qu = cute.math.exp2(u * (-2.0 / SITU_LINEAR_BETA * LOG2E), fastmath=True)
                            num = (SITU_BETA * SITU_LINEAR_BETA) * (1.0 - sg) * (1.0 - qu)
                            den = (1.0 + sg) * (1.0 + sg * sg) * (1.0 + qu)
                            t = grp * 8 + i
                            sOut[(t % self.ts, ja, t // self.ts)] = (num * cute.arch.rcp_approx(den)).to(
                                cutlass.BFloat16)
                # 3. one TMA store per box of ts tokens
                cute.arch.fence_proxy("async.shared", space="cta")
                epi_barrier.arrive_and_wait()
                if tidx == 0:
                    for bx in cutlass.range_constexpr(self.n_pad // self.ts):
                        if bx * self.ts < self.n_tok:
                            cute.copy(tma_atom_o, tOsB[(None, bx)], tOgB[(None, bx)])
                    cute.arch.cp_async_bulk_commit_group()
            if cutlass.const_expr(not self.bepi):
                for c in cutlass.range(0 if self.no_epi else n_chunks, unroll=1):
                    buf = c % 2
                    cute.copy(tiled_t2r, tTR_tAcc[(None, None, None, 0, c)], tTR_rAcc)
                    if cutlass.const_expr(self.situ):
                        # 1. stage bf16(acc) rows: gate rows [0, h), up rows [h, 2h)
                        rGU.store(tTR_rAcc.load().to(cutlass.BFloat16))
                        cute.autovec_copy(rGU, sGU[(buf, lane_half, lane_row, None)])
                        if tidx == 0:
                            cute.arch.cp_async_bulk_wait_group(1, read=True)
                        epi_barrier.arrive_and_wait()
                        # 2. thread -> (half, j, T/2 tokens): act = 4 tanh(g/4) sigmoid(g) 25 tanh(u/25)
                        #    = 100 (1-s)(1-q) / ((1+s)(1+s^2)(1+q)),  s = e^(-g/2), q = e^(-2u/25)
                        #    (clamps g >= -30, u >= -250 keep the denominator finite; their effect is < 1e-8)
                        j = tidx % h
                        grp = tidx // h
                        eh = grp // 2 if cutlass.const_expr(self.folded) else 0
                        sub = grp % 2
                        rg = cute.make_rmem_tensor(cute.make_layout(T // 2), cutlass.BFloat16)
                        ru = cute.make_rmem_tensor(cute.make_layout(T // 2), cutlass.BFloat16)
                        cute.autovec_copy(cute.local_tile(sGU[(buf, eh, j, None)], (T // 2,), (sub,)), rg)
                        cute.autovec_copy(cute.local_tile(sGU[(buf, eh, h + j, None)], (T // 2,), (sub,)), ru)
                        for i in cutlass.range_constexpr(T // 2):
                            g = cute.arch.fmax(rg[i].to(cutlass.Float32), cutlass.Float32(-30.0))
                            u = cute.arch.fmax(ru[i].to(cutlass.Float32), cutlass.Float32(-250.0))
                            sg = cute.math.exp2(g * (-0.5 * LOG2E), fastmath=True)
                            qu = cute.math.exp2(u * (-2.0 / SITU_LINEAR_BETA * LOG2E), fastmath=True)
                            num = (SITU_BETA * SITU_LINEAR_BETA) * (1.0 - sg) * (1.0 - qu)
                            den = (1.0 + sg) * (1.0 + sg * sg) * (1.0 + qu)
                            act = num * cute.arch.rcp_approx(den)
                            sOut[(sub * (T // 2) + i, j, buf * H + eh)] = act.to(cutlass.BFloat16)
                    else:
                        if tidx == 0:
                            cute.arch.cp_async_bulk_wait_group(1, read=True)
                        epi_barrier.arrive_and_wait()
                        for i in cutlass.range_constexpr(T):
                            sOut[(i, lane_row, buf * H + lane_half)] = tTR_rAcc[i].to(cutlass.BFloat16)
                    cute.arch.fence_proxy("async.shared", space="cta")
                    epi_barrier.arrive_and_wait()
                    if tidx == 0:
                        atom = c // chunks_per_atom
                        cw = c % chunks_per_atom
                        for eh2 in cutlass.range_constexpr(H):
                            t0 = atom * self.n_atom + eh2 * (self.n_atom // H) + cw * T
                            if t0 < self.n_tok:          # fully padded token tiles are not stored
                                cute.copy(tma_atom_o, tOs[(None, buf * H + eh2)], tOg[(None, t0 // T)])
                        cute.arch.cp_async_bulk_commit_group()
            if tidx == 0:
                cute.arch.cp_async_bulk_wait_group(0, read=False)
            self._pop()
            # all TMEM reads done before the free
            epi_barrier.arrive_and_wait()
            tmem.relinquish_alloc_permit()
            tmem.free(tmem_ptr)

@dsl_user_op
def _cluster_addr(ptr, rank, *, loc=None, ip=None):
    """shared::cluster address (32-bit) of `ptr`'s offset in CTA `rank` of the cluster."""
    ty = llvm.PointerType.get(AddressSpace.dsmem)
    rptr = nvvm.mapa(ty, ptr.to_llvm_ptr(loc=loc, ip=ip), Int32(rank).ir_value(loc=loc, ip=ip), loc=loc, ip=ip)
    return Int32(llvm.ptrtoint(T.i32(), rptr, loc=loc, ip=ip))


@dsl_user_op
def _st_async_v4(addr, a, b, c, d, mbar, *, loc=None, ip=None):
    """st.async of 4 floats into a peer CTA's SMEM, completing tx bytes on the peer's mbarrier."""
    llvm.inline_asm(
        None,
        [Int32(addr).ir_value(loc=loc, ip=ip), Float32(a).ir_value(loc=loc, ip=ip),
         Float32(b).ir_value(loc=loc, ip=ip), Float32(c).ir_value(loc=loc, ip=ip),
         Float32(d).ir_value(loc=loc, ip=ip), Int32(mbar).ir_value(loc=loc, ip=ip)],
        "st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [$0], {$1, $2, $3, $4}, [$5];",
        "r,f,f,f,f,r", has_side_effects=True, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc, ip=ip)


class SplitKGemm:
    """128 weight rows per CTA (2-CTA M=256 MMA), split-K = 2 inside a 4-CTA cluster.

    Cluster rank r: pair p = r // 2 runs K-half p, v = r % 2 its half of the 256-row tile (tile = cluster index).
    After the mainloop every CTA holds a partial [128 rows, N tokens] in TMEM; it sends the partial of the partner
    CTA's token half (rank r ^ 2) by st.async into the partner's (now idle) ring buffers, and finishes its own
    token half (own partial + received partial) through the epilogue: SiTU (situ=True) or plain bf16.

    situ=True : CTA rows = gate rows [64 b, 64 b + 64) then up rows [64 b, 64 b + 64), b = 2 tile + v;
                writes act[tokens of half p, 64 b : 64 b + 64].
    situ=False: CTA rows = [128 b, 128 b + 128); writes out[tokens of half p, 128 b : 128 b + 128].
    """

    def __init__(self, n_tok: int, situ: bool, sa: int = 0, sb: int = 0, pdl: bool = True, debug: str = ""):
        self.n_tok, self.situ, self.pdl = n_tok, situ, pdl
        self.iket = "iket" in debug
        self.rows = 128
        self.m_inst = 256
        self.n_atoms = 1 if n_tok <= 256 else 2
        step = 16 * self.n_atoms
        self.n_pad = (n_tok + step - 1) // step * step
        self.n_atom = self.n_pad // self.n_atoms
        self.n_half = self.n_pad // 2
        self.k_total = HIDDEN if situ else INTER
        self.n_tiles = (GU_ROWS if situ else HIDDEN) // self.m_inst
        self.n_ctas = 4 * self.n_tiles
        self.k_blocks = self.k_total // BK
        assert self.k_blocks % 2 == 0
        self.kh = self.k_blocks // 2
        self.mma_tiler = (self.m_inst, self.n_pad, BK)
        self.tmem_cols = max(32, 1 << (self.n_pad - 1).bit_length())
        self.epi_cols = T_ = next(c for c in (32, 16, 8) if self.n_half % c == 0)
        self.nh_chunks = self.n_half // T_
        self.out_cols = 64 if situ else 128
        self.rx_row = T_ + 4                               # fp32 per received row (16 B pad: conflict-free)
        self.rx_bytes = self.nh_chunks * 128 * self.rx_row * 4
        self.rx_tx = 128 * T_ * 4                          # bytes per received chunk
        epi_bytes = 2 * T_ * self.out_cols * 2 + (2 * 128 * (T_ + 8) * 2 if situ else 0)
        self.a_stage = 128 * BK * 2
        self.b_stage = self.n_half * BK * 2
        budget = SMEM_LIMIT - epi_bytes - 4096
        if not sb:
            sb = max(3, min(8, (110 * 1024) // self.b_stage))
        self.sb = sb
        self.sa = min(sa or 24, (budget - sb * self.b_stage) // self.a_stage)
        self.ring_bytes = max(self.sa * self.a_stage + self.sb * self.b_stage, self.rx_bytes)
        assert self.sa >= 2 and self.ring_bytes <= budget, (self.sa, self.sb, self.ring_bytes, budget)
        self.threads = 224       # warps 0-3 epilogue, 4 MMA, 5 weight producer, 6 token producer

    def _push(self, name):
        if self.iket:
            iket.range_push(name)

    def _pop(self):
        if self.iket:
            iket.range_pop()

    @cute.jit
    def __call__(self, w: cute.Tensor, b: cute.Tensor, out: cute.Tensor, stream):
        if cutlass.const_expr(self.situ):
            K = self.k_total
            mA = cute.make_tensor(
                w.iterator, cute.make_layout(((64, 2, INTER // 64), K), stride=((K, INTER * K, 64 * K), 1)))
        else:
            mA = w
        op = tcgen05.MmaF16BF16Op(
            cutlass.BFloat16, cutlass.Float32, (self.m_inst, self.n_atom, 16), tcgen05.CtaGroup.TWO,
            tcgen05.OperandSource.SMEM, tcgen05.OperandMajorMode.K, tcgen05.OperandMajorMode.K,
        )
        tiled_mma = cute.make_tiled_mma(op)
        pair_vmnk = cute.tiled_divide(cute.make_layout((2, 1, 1)), (tiled_mma.thr_id.shape,))
        cluster_layout_vmnk = cute.tiled_divide(cute.make_layout((4, 1, 1)), (tiled_mma.thr_id.shape,))
        a_smem_layout = sm100_utils.make_smem_layout_a(tiled_mma, self.mma_tiler, cutlass.BFloat16, self.sa)
        b_smem_layout = sm100_utils.make_smem_layout_b(tiled_mma, self.mma_tiler, cutlass.BFloat16, self.sb)
        a_one = cute.select(a_smem_layout, mode=[0, 1, 2])
        b_one = cute.select(b_smem_layout, mode=[0, 1, 2])
        tma_op = cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.TWO)
        tma_atom_a, tma_a = cute.nvgpu.make_tiled_tma_atom_A(tma_op, mA, a_one, self.mma_tiler, tiled_mma,
                                                             pair_vmnk.shape)
        tma_atom_b, tma_b = cute.nvgpu.make_tiled_tma_atom_B(tma_op, b, b_one, self.mma_tiler, tiled_mma,
                                                             pair_vmnk.shape)
        self.tx_a = cute.size_in_bytes(cutlass.BFloat16, a_one) * 2
        self.tx_b = cute.size_in_bytes(cutlass.BFloat16, b_one) * 2
        out_tile_layout = cute.make_layout((self.epi_cols, self.out_cols), stride=(self.out_cols, 1))
        tma_atom_o, tma_o = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileS2GOp(), out, out_tile_layout,
                                                        (self.epi_cols, self.out_cols))
        self.kernel(tiled_mma, tma_atom_a, tma_a, tma_atom_b, tma_b, tma_atom_o, tma_o, a_smem_layout, b_smem_layout,
                    cluster_layout_vmnk).launch(
            grid=(self.n_ctas, 1, 1), block=(self.threads, 1, 1), cluster=(4, 1, 1), stream=stream,
            use_pdl=self.pdl,
        )

    @cute.kernel
    def kernel(self, tiled_mma: cute.TiledMma, tma_atom_a: cute.CopyAtom, mA: cute.Tensor,
               tma_atom_b: cute.CopyAtom, mB: cute.Tensor, tma_atom_o: cute.CopyAtom, mOut: cute.Tensor,
               a_smem_layout: cute.ComposedLayout, b_smem_layout: cute.ComposedLayout,
               cluster_layout_vmnk: cute.Layout):
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        rank = bidx % 4
        v = rank % 2                                       # rank in the MMA pair
        p = rank // 2                                      # K half
        tile = bidx // 4
        partner = rank ^ 2                                 # same rows, other K half
        is_leader = v == 0
        if cutlass.const_expr(self.pdl):
            cute.arch.griddepcontrol_launch_dependents()

        @cute.struct
        class SharedStorage:
            a_mbar: cute.struct.MemRange[cutlass.Int64, self.sa * 2]
            b_mbar: cute.struct.MemRange[cutlass.Int64, self.sb * 2]
            acc_mbar: cute.struct.MemRange[cutlass.Int64, 2]
            rx_mbar: cute.struct.MemRange[cutlass.Int64, self.nh_chunks]
            peer_mbar: cutlass.Int64
            tmem_dealloc_mbar: cutlass.Int64
            tmem_holding: cutlass.Int32

        smem = utils.SmemAllocator()
        storage = smem.allocate(SharedStorage)
        ring = smem.allocate(self.ring_bytes, 1024)
        sA = cute.make_tensor(cute.recast_ptr(ring, a_smem_layout.inner, dtype=cutlass.BFloat16),
                              a_smem_layout.outer)
        sB = cute.make_tensor(cute.recast_ptr(ring + self.sa * self.a_stage, b_smem_layout.inner,
                                              dtype=cutlass.BFloat16), b_smem_layout.outer)
        T, R = self.epi_cols, self.rx_row
        # received partials (after the mainloop the rings are idle): (chunk, row, T + pad) fp32
        rx = cute.make_tensor(cute.recast_ptr(ring, dtype=cutlass.Float32),
                              cute.make_layout((self.nh_chunks, 128, R), stride=(128 * R, R, 1)))
        sGU = None
        if cutlass.const_expr(self.situ):
            sGU = smem.allocate_tensor(cutlass.BFloat16, cute.make_layout(
                (2, 128, T), stride=(128 * (T + 8), T + 8, 1)), byte_alignment=128)
        sOut = smem.allocate_tensor(cutlass.BFloat16, cute.make_layout(
            (T, self.out_cols, 2), stride=(self.out_cols, 1, T * self.out_cols)), byte_alignment=128)

        if warp_idx == 5:
            cpasync.prefetch_descriptor(tma_atom_a)
        if warp_idx == 6:
            cpasync.prefetch_descriptor(tma_atom_b)
            cpasync.prefetch_descriptor(tma_atom_o)
        if warp_idx == 0:
            with cute.arch.elect_one():
                for c in cutlass.range_constexpr(self.nh_chunks):
                    cute.arch.mbarrier_init(storage.rx_mbar.data_ptr() + c, 1)
                cute.arch.mbarrier_init(storage.peer_mbar.ptr, 1)
            cute.arch.mbarrier_init_fence()
            with cute.arch.elect_one():
                for c in cutlass.range_constexpr(self.nh_chunks):
                    cute.arch.mbarrier_arrive_and_expect_tx(storage.rx_mbar.data_ptr() + c, self.rx_tx)

        a_producer, a_consumer = pipeline.PipelineTmaUmma.create(
            num_stages=self.sa,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            tx_count=self.tx_a, barrier_storage=storage.a_mbar.data_ptr(),
            cta_layout_vmnk=cluster_layout_vmnk, mcast_mode_mn=(1, 0), defer_sync=True,
        ).make_participants()
        b_producer, b_consumer = pipeline.PipelineTmaUmma.create(
            num_stages=self.sb,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            tx_count=self.tx_b, barrier_storage=storage.b_mbar.data_ptr(),
            cta_layout_vmnk=cluster_layout_vmnk, mcast_mode_mn=(1, 0), defer_sync=True,
        ).make_participants()
        acc_producer, acc_consumer = pipeline.PipelineUmmaAsync.create(
            num_stages=1,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 4 * 2),
            barrier_storage=storage.acc_mbar.data_ptr(),
            cta_layout_vmnk=cluster_layout_vmnk, defer_sync=True,
        ).make_participants()
        tmem_alloc_barrier = pipeline.NamedBarrier(barrier_id=1, num_threads=32 * 5)
        epi_barrier = pipeline.NamedBarrier(barrier_id=2, num_threads=128)
        tmem = utils.TmemAllocator(storage.tmem_holding.ptr, barrier_for_retrieve=tmem_alloc_barrier,
                                   allocator_warp_id=0, is_two_cta=True,
                                   two_cta_tmem_dealloc_mbar_ptr=storage.tmem_dealloc_mbar.ptr)
        pipeline.pipeline_init_arrive(cluster_shape_mn=cluster_layout_vmnk, is_relaxed=True)

        gA = cute.local_tile(mA, self.mma_tiler, (tile, 0, None), proj=(1, None, 1))
        gB = cute.local_tile(mB, self.mma_tiler, (tile, 0, None), proj=(None, 1, 1))
        thr_mma = tiled_mma.get_slice(v)
        tCgA = thr_mma.partition_A(gA)
        tCgB = thr_mma.partition_B(gB)
        tCrA = tiled_mma.make_fragment_A(sA)
        tCrB = tiled_mma.make_fragment_B(sB)
        acc_shape = tiled_mma.partition_shape_C(self.mma_tiler[:2])
        tCtAcc_fake = tiled_mma.make_fragment_C(acc_shape)
        tAsA, tAgA = cpasync.tma_partition(tma_atom_a, 0, cute.make_layout(1),
                                           cute.group_modes(sA, 0, 3), cute.group_modes(tCgA, 0, 3))
        tBsB, tBgB = cpasync.tma_partition(tma_atom_b, 0, cute.make_layout(1),
                                           cute.group_modes(sB, 0, 3), cute.group_modes(tCgB, 0, 3))

        pipeline.pipeline_init_wait(cluster_shape_mn=cluster_layout_vmnk)
        k0 = p * self.kh

        if warp_idx == 5:
            self._push("a_loop")
            for k in cutlass.range(self.kh, unroll=1):
                ha = a_producer.acquire_and_advance()
                cute.copy(tma_atom_a, tAgA[(None, k0 + k)], tAsA[(None, ha.index)], tma_bar_ptr=ha.barrier)
            self._pop()
            a_producer.tail()
        elif warp_idx == 6:
            if cutlass.const_expr(self.pdl):
                cute.arch.griddepcontrol_wait()
            self._push("b_loop")
            for k in cutlass.range(self.kh, unroll=1):
                hb = b_producer.acquire_and_advance()
                cute.copy(tma_atom_b, tBgB[(None, k0 + k)], tBsB[(None, hb.index)], tma_bar_ptr=hb.barrier)
            self._pop()
            b_producer.tail()
        elif warp_idx == 4:
            tmem.wait_for_alloc()
            tmem_ptr = tmem.retrieve_ptr(cutlass.Float32)
            tCtAcc = cute.make_tensor(tmem_ptr, tCtAcc_fake.layout)
            if is_leader:
                self._push("mma_loop")
                acc_empty = acc_producer.acquire_and_advance()
                tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
                for k in cutlass.range(self.kh, unroll=1):
                    self._push("wait_a")
                    ha = a_consumer.wait_and_advance()
                    self._pop()
                    self._push("wait_b")
                    hb = b_consumer.wait_and_advance()
                    self._pop()
                    for kb in cutlass.range_constexpr(cute.size(tCrA, mode=[2])):
                        cute.gemm(tiled_mma, tCtAcc, tCrA[(None, None, kb, ha.index)],
                                  tCrB[(None, None, kb, hb.index)], tCtAcc)
                        tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                    ha.release()
                    hb.release()
                acc_empty.commit()
                self._pop()
        elif warp_idx < 4:
            tmem.allocate(self.tmem_cols)
            tmem.wait_for_alloc()
            tmem_ptr = tmem.retrieve_ptr(cutlass.Float32)
            tCtAcc = cute.make_tensor(tmem_ptr, tCtAcc_fake.layout)
            # accumulator ((128, n_atom), 1, n_atoms) -> (128, (n_atom, n_atoms)): a (row, token) view of TMEM
            acc_l = tCtAcc.layout
            tAcc = cute.make_tensor(tCtAcc.iterator, cute.make_layout(
                (acc_l.shape[0][0], (acc_l.shape[0][1], acc_l.shape[2])),
                stride=(acc_l.stride[0][0], (acc_l.stride[0][1], acc_l.stride[2]))))
            epi_tile = (128, T)
            tAcc_epi = cute.flat_divide(tAcc, epi_tile)
            t2r_atom = cute.make_copy_atom(tcgen05.Ld32x32bOp(getattr(tcgen05.Repetition, f"x{T}")),
                                           cutlass.Float32)
            tiled_t2r = tcgen05.make_tmem_copy(t2r_atom, tAcc_epi[(None, None, 0, 0)])
            thr_t2r = tiled_t2r.get_slice(tidx)
            tTR_tAcc = thr_t2r.partition_S(tAcc_epi)
            cAcc_epi = cute.flat_divide(cute.make_identity_tensor((128, self.n_pad)), epi_tile)
            tTR_cAcc = thr_t2r.partition_D(cAcc_epi)
            tTR_rAcc = cute.make_rmem_tensor(tTR_cAcc[(None, None, None, 0, 0)].shape, cutlass.Float32)
            rAcc = cute.make_tensor(tTR_rAcc.iterator, cute.make_layout(T))
            rRx = cute.make_rmem_tensor(cute.make_layout(T), cutlass.Float32)
            rGU = cute.make_rmem_tensor(cute.make_layout(T), cutlass.BFloat16)
            gOut = cute.local_tile(mOut, (T, self.out_cols), (None, 2 * tile + v))
            tOs, tOg = cpasync.tma_partition(tma_atom_o, 0, cute.make_layout(1),
                                             cute.group_modes(sOut, 0, 2), cute.group_modes(gOut, 0, 2))
            own0 = p * self.nh_chunks
            par0 = (1 - p) * self.nh_chunks

            self._push("acc_wait")
            acc_consumer.wait_and_advance()
            self._pop()
            # our rings are idle now: let the partner write its partial into them
            if tidx == 0:
                cute.arch.mbarrier_arrive(storage.peer_mbar.ptr, partner)
            self._push("peer_wait")
            cute.arch.mbarrier_wait(storage.peer_mbar.ptr, 0)
            self._pop()
            self._push("send")
            rx_peer = _cluster_addr(rx.iterator, partner)
            for cc in cutlass.range(self.nh_chunks, unroll=1):
                cute.copy(tiled_t2r, tTR_tAcc[(None, None, None, 0, par0 + cc)], tTR_rAcc)
                dst = rx_peer + (cc * 128 * R + tidx * R) * 4
                mbar = _cluster_addr(storage.rx_mbar.data_ptr() + cc, partner)
                for q in cutlass.range_constexpr(T // 4):
                    _st_async_v4(dst + 16 * q, rAcc[4 * q], rAcc[4 * q + 1], rAcc[4 * q + 2], rAcc[4 * q + 3],
                                 mbar)
            self._pop()
            self._push("epilogue")
            for cc in cutlass.range(self.nh_chunks, unroll=1):
                c = own0 + cc
                buf = cc % 2
                cute.copy(tiled_t2r, tTR_tAcc[(None, None, None, 0, c)], tTR_rAcc)
                self._push("rx_wait")
                cute.arch.mbarrier_wait(storage.rx_mbar.data_ptr() + cc, 0)
                self._pop()
                cute.autovec_copy(cute.local_tile(rx[(cc, tidx, None)], (T,), (0,)), rRx)
                for i in cutlass.range_constexpr(T):
                    rAcc[i] = rAcc[i] + rRx[i]
                if cutlass.const_expr(self.situ):
                    rGU.store(rAcc.load().to(cutlass.BFloat16))
                    cute.autovec_copy(rGU, sGU[(buf, tidx, None)])
                    if tidx == 0:
                        cute.arch.cp_async_bulk_wait_group(1, read=True)
                    epi_barrier.arrive_and_wait()
                    # thread -> (j, token half of the chunk): act = 100 (1-s)(1-q) / ((1+s)(1+s^2)(1+q))
                    j = tidx % 64
                    sub = tidx // 64
                    rg = cute.make_rmem_tensor(cute.make_layout(T // 2), cutlass.BFloat16)
                    ru = cute.make_rmem_tensor(cute.make_layout(T // 2), cutlass.BFloat16)
                    cute.autovec_copy(cute.local_tile(sGU[(buf, j, None)], (T // 2,), (sub,)), rg)
                    cute.autovec_copy(cute.local_tile(sGU[(buf, 64 + j, None)], (T // 2,), (sub,)), ru)
                    for i in cutlass.range_constexpr(T // 2):
                        g = cute.arch.fmax(rg[i].to(cutlass.Float32), cutlass.Float32(-30.0))
                        u = cute.arch.fmax(ru[i].to(cutlass.Float32), cutlass.Float32(-250.0))
                        sg = cute.math.exp2(g * (-0.5 * LOG2E), fastmath=True)
                        qu = cute.math.exp2(u * (-2.0 / SITU_LINEAR_BETA * LOG2E), fastmath=True)
                        num = (SITU_BETA * SITU_LINEAR_BETA) * (1.0 - sg) * (1.0 - qu)
                        den = (1.0 + sg) * (1.0 + sg * sg) * (1.0 + qu)
                        act = num * cute.arch.rcp_approx(den)
                        sOut[(sub * (T // 2) + i, j, buf)] = act.to(cutlass.BFloat16)
                else:
                    if tidx == 0:
                        cute.arch.cp_async_bulk_wait_group(1, read=True)
                    epi_barrier.arrive_and_wait()
                    for i in cutlass.range_constexpr(T):
                        sOut[(i, tidx, buf)] = rAcc[i].to(cutlass.BFloat16)
                cute.arch.fence_proxy("async.shared", space="cta")
                epi_barrier.arrive_and_wait()
                if tidx == 0:
                    if c * T < self.n_tok:
                        cute.copy(tma_atom_o, tOs[(None, buf)], tOg[(None, c)])
                    cute.arch.cp_async_bulk_commit_group()
            if tidx == 0:
                cute.arch.cp_async_bulk_wait_group(0, read=False)
            self._pop()
            epi_barrier.arrive_and_wait()
            tmem.relinquish_alloc_permit()
            tmem.free(tmem_ptr)
        # no CTA of the cluster may exit while a peer can still touch its SMEM
        cute.arch.cluster_arrive_relaxed()
        cute.arch.cluster_wait()


class NSplitGemm:
    """4-CTA cluster = two 2-CTA M=256 pairs on the same 256 weight rows; pair n takes tokens [n Nh, n Nh + Nh).

    Cluster rank r: v = r % 2 (rank in the MMA pair: weight rows [128 v, 128 v + 128) of the tile), n = r // 2
    (token half). The weight tile is TMA-multicast to both pairs (each CTA loads half of its 128 rows for itself and
    its n-neighbour), so HBM / L2 read each weight once; the tokens are per pair. Each CTA's TMEM accumulator is
    [128 rows, Nh tokens]: SMEM traffic per SM per K element is 2 (128 + Nh/2) B written + read, vs 2 (64 + N/2) +
    2 (64 atoms + N/2) for WeightStreamGemm (64 rows / SM), i.e. ~22% less at N = 384 and no reduction.

    situ=True : CTA rows = gate rows [64 b, 64 b + 64) then up rows [64 b, 64 b + 64), b = 2 tile + v;
                writes act[tokens of half n, 64 b : 64 b + 64].
    situ=False: CTA rows = [128 b, 128 b + 128); writes out[tokens of half n, 128 b : 128 b + 128].
    """

    def __init__(self, n_tok: int, situ: bool, sa: int = 0, sb: int = 0, pdl: bool = True, debug: str = ""):
        self.n_tok, self.situ, self.pdl = n_tok, situ, pdl
        self.iket = "iket" in debug
        self.m_inst = 256
        self.n_pad = (n_tok + 31) // 32 * 32
        self.nh = self.n_pad // 2                          # tokens per pair (MMA N, multiple of 16)
        assert self.nh <= 256
        self.k_total = HIDDEN if situ else INTER
        self.n_tiles = (GU_ROWS if situ else HIDDEN) // self.m_inst
        self.n_ctas = 4 * self.n_tiles
        self.k_blocks = self.k_total // BK
        self.mma_tiler = (self.m_inst, self.nh, BK)
        self.tmem_cols = max(32, 1 << (self.nh - 1).bit_length())
        self.epi_cols = T_ = next(c for c in (32, 16, 8) if self.nh % c == 0)
        self.n_chunks = self.nh // T_
        self.out_cols = 64 if situ else 128
        epi_bytes = 2 * T_ * self.out_cols * 2 + (2 * 128 * (T_ + 8) * 2 if situ else 0)
        self.a_stage = 128 * BK * 2
        self.b_stage = (self.nh // 2) * BK * 2
        budget = SMEM_LIMIT - epi_bytes - 4096
        if not sb:
            tsa, tsb = NSPLIT_STAGES[min(NSPLIT_STAGES, key=lambda n: abs(n - self.n_pad))]
            sb = tsb
            sa = sa or tsa
        self.sb = sb
        self.sa = min(sa or 32, (budget - sb * self.b_stage) // self.a_stage)
        assert self.sa >= 2 and self.sa * self.a_stage + self.sb * self.b_stage <= budget, (self.sa, self.sb)
        self.threads = 224       # warps 0-3 epilogue, 4 MMA, 5 weight producer, 6 token producer

    def _push(self, name):
        if self.iket:
            iket.range_push(name)

    def _pop(self):
        if self.iket:
            iket.range_pop()

    @cute.jit
    def __call__(self, w: cute.Tensor, b: cute.Tensor, out: cute.Tensor, stream):
        if cutlass.const_expr(self.situ):
            K = self.k_total
            mA = cute.make_tensor(
                w.iterator, cute.make_layout(((64, 2, INTER // 64), K), stride=((K, INTER * K, 64 * K), 1)))
        else:
            mA = w
        op = tcgen05.MmaF16BF16Op(
            cutlass.BFloat16, cutlass.Float32, (self.m_inst, self.nh, 16), tcgen05.CtaGroup.TWO,
            tcgen05.OperandSource.SMEM, tcgen05.OperandMajorMode.K, tcgen05.OperandMajorMode.K,
        )
        tiled_mma = cute.make_tiled_mma(op)
        # (V, M, N, L) = (2, 1, 2, 1): cluster rank = v + 2 n
        cluster_layout_vmnk = cute.make_layout(((2,), 1, 2, 1), stride=((1,), 0, 2, 0))
        a_smem_layout = sm100_utils.make_smem_layout_a(tiled_mma, self.mma_tiler, cutlass.BFloat16, self.sa)
        b_smem_layout = sm100_utils.make_smem_layout_b(tiled_mma, self.mma_tiler, cutlass.BFloat16, self.sb)
        a_one = cute.select(a_smem_layout, mode=[0, 1, 2])
        b_one = cute.select(b_smem_layout, mode=[0, 1, 2])
        tma_atom_a, tma_a = cute.nvgpu.make_tiled_tma_atom_A(
            cpasync.CopyBulkTensorTileG2SMulticastOp(tcgen05.CtaGroup.TWO), mA, a_one, self.mma_tiler, tiled_mma,
            cluster_layout_vmnk.shape)
        tma_atom_b, tma_b = cute.nvgpu.make_tiled_tma_atom_B(
            cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.TWO), b, b_one, self.mma_tiler, tiled_mma,
            cluster_layout_vmnk.shape)
        self.tx_a = cute.size_in_bytes(cutlass.BFloat16, a_one) * 2
        self.tx_b = cute.size_in_bytes(cutlass.BFloat16, b_one) * 2
        out_tile_layout = cute.make_layout((self.epi_cols, self.out_cols), stride=(self.out_cols, 1))
        tma_atom_o, tma_o = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileS2GOp(), out, out_tile_layout,
                                                        (self.epi_cols, self.out_cols))
        self.kernel(tiled_mma, tma_atom_a, tma_a, tma_atom_b, tma_b, tma_atom_o, tma_o, a_smem_layout, b_smem_layout,
                    cluster_layout_vmnk).launch(
            grid=(self.n_ctas, 1, 1), block=(self.threads, 1, 1), cluster=(4, 1, 1), stream=stream,
            use_pdl=self.pdl,
        )

    @cute.kernel
    def kernel(self, tiled_mma: cute.TiledMma, tma_atom_a: cute.CopyAtom, mA: cute.Tensor,
               tma_atom_b: cute.CopyAtom, mB: cute.Tensor, tma_atom_o: cute.CopyAtom, mOut: cute.Tensor,
               a_smem_layout: cute.ComposedLayout, b_smem_layout: cute.ComposedLayout,
               cluster_layout_vmnk: cute.Layout):
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        rank = cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())
        cta_coord_vmnk = cluster_layout_vmnk.get_flat_coord(rank)
        v = rank % 2
        nhalf = rank // 2
        tile = bidx // 4
        is_leader = v == 0
        if cutlass.const_expr(self.pdl):
            cute.arch.griddepcontrol_launch_dependents()

        @cute.struct
        class SharedStorage:
            a_mbar: cute.struct.MemRange[cutlass.Int64, self.sa * 2]
            b_mbar: cute.struct.MemRange[cutlass.Int64, self.sb * 2]
            acc_mbar: cute.struct.MemRange[cutlass.Int64, 2]
            tmem_dealloc_mbar: cutlass.Int64
            tmem_holding: cutlass.Int32

        smem = utils.SmemAllocator()
        storage = smem.allocate(SharedStorage)
        sA = smem.allocate_tensor(cutlass.BFloat16, a_smem_layout.outer, byte_alignment=128,
                                  swizzle=a_smem_layout.inner)
        sB = smem.allocate_tensor(cutlass.BFloat16, b_smem_layout.outer, byte_alignment=128,
                                  swizzle=b_smem_layout.inner)
        T = self.epi_cols
        sGU = None
        if cutlass.const_expr(self.situ):
            sGU = smem.allocate_tensor(cutlass.BFloat16, cute.make_layout(
                (2, 128, T), stride=(128 * (T + 8), T + 8, 1)), byte_alignment=128)
        sOut = smem.allocate_tensor(cutlass.BFloat16, cute.make_layout(
            (T, self.out_cols, 2), stride=(self.out_cols, 1, T * self.out_cols)), byte_alignment=128)

        if warp_idx == 5:
            cpasync.prefetch_descriptor(tma_atom_a)
        if warp_idx == 6:
            cpasync.prefetch_descriptor(tma_atom_b)
            cpasync.prefetch_descriptor(tma_atom_o)

        # A (weights) is multicast to both pairs: its empty barriers collect both pairs' MMA releases
        a_producer, a_consumer = pipeline.PipelineTmaUmma.create(
            num_stages=self.sa,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 2),
            tx_count=self.tx_a, barrier_storage=storage.a_mbar.data_ptr(),
            cta_layout_vmnk=cluster_layout_vmnk, mcast_mode_mn=(1, 0), defer_sync=True,
        ).make_participants()
        b_producer, b_consumer = pipeline.PipelineTmaUmma.create(
            num_stages=self.sb,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            tx_count=self.tx_b, barrier_storage=storage.b_mbar.data_ptr(),
            cta_layout_vmnk=cluster_layout_vmnk, mcast_mode_mn=(0, 1), defer_sync=True,
        ).make_participants()
        acc_producer, acc_consumer = pipeline.PipelineUmmaAsync.create(
            num_stages=1,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 4 * 2),
            barrier_storage=storage.acc_mbar.data_ptr(),
            cta_layout_vmnk=cluster_layout_vmnk, defer_sync=True,
        ).make_participants()
        tmem_alloc_barrier = pipeline.NamedBarrier(barrier_id=1, num_threads=32 * 5)
        epi_barrier = pipeline.NamedBarrier(barrier_id=2, num_threads=128)
        tmem = utils.TmemAllocator(storage.tmem_holding.ptr, barrier_for_retrieve=tmem_alloc_barrier,
                                   allocator_warp_id=0, is_two_cta=True,
                                   two_cta_tmem_dealloc_mbar_ptr=storage.tmem_dealloc_mbar.ptr)
        a_mcast_mask = cpasync.create_tma_multicast_mask(cluster_layout_vmnk, cta_coord_vmnk, mcast_mode=2)
        pipeline.pipeline_init_arrive(cluster_shape_mn=cluster_layout_vmnk, is_relaxed=True)

        gA = cute.local_tile(mA, self.mma_tiler, (tile, 0, None), proj=(1, None, 1))
        gB = cute.local_tile(mB, self.mma_tiler, (0, nhalf, None), proj=(None, 1, 1))
        thr_mma = tiled_mma.get_slice(v)
        tCgA = thr_mma.partition_A(gA)
        tCgB = thr_mma.partition_B(gB)
        tCrA = tiled_mma.make_fragment_A(sA)
        tCrB = tiled_mma.make_fragment_B(sB)
        acc_shape = tiled_mma.partition_shape_C(self.mma_tiler[:2])
        tCtAcc_fake = tiled_mma.make_fragment_C(acc_shape)
        tAsA, tAgA = cpasync.tma_partition(tma_atom_a, cta_coord_vmnk[2],
                                           cute.make_layout(cute.size(cluster_layout_vmnk, mode=[2])),
                                           cute.group_modes(sA, 0, 3), cute.group_modes(tCgA, 0, 3))
        tBsB, tBgB = cpasync.tma_partition(tma_atom_b, 0, cute.make_layout(1),
                                           cute.group_modes(sB, 0, 3), cute.group_modes(tCgB, 0, 3))

        pipeline.pipeline_init_wait(cluster_shape_mn=cluster_layout_vmnk)

        if warp_idx == 5:
            self._push("a_loop")
            for k in cutlass.range(self.k_blocks, unroll=1):
                ha = a_producer.acquire_and_advance()
                cute.copy(tma_atom_a, tAgA[(None, k)], tAsA[(None, ha.index)], tma_bar_ptr=ha.barrier,
                          mcast_mask=a_mcast_mask)
            self._pop()
            a_producer.tail()
        elif warp_idx == 6:
            if cutlass.const_expr(self.pdl):
                cute.arch.griddepcontrol_wait()
            self._push("b_loop")
            for k in cutlass.range(self.k_blocks, unroll=1):
                hb = b_producer.acquire_and_advance()
                cute.copy(tma_atom_b, tBgB[(None, k)], tBsB[(None, hb.index)], tma_bar_ptr=hb.barrier)
            self._pop()
            b_producer.tail()
        elif warp_idx == 4:
            tmem.wait_for_alloc()
            tmem_ptr = tmem.retrieve_ptr(cutlass.Float32)
            tCtAcc = cute.make_tensor(tmem_ptr, tCtAcc_fake.layout)
            if is_leader:
                self._push("mma_loop")
                acc_empty = acc_producer.acquire_and_advance()
                tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
                for k in cutlass.range(self.k_blocks, unroll=1):
                    ha = a_consumer.wait_and_advance()
                    hb = b_consumer.wait_and_advance()
                    for kb in cutlass.range_constexpr(cute.size(tCrA, mode=[2])):
                        cute.gemm(tiled_mma, tCtAcc, tCrA[(None, None, kb, ha.index)],
                                  tCrB[(None, None, kb, hb.index)], tCtAcc)
                        tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                    ha.release()
                    hb.release()
                acc_empty.commit()
                self._pop()
        elif warp_idx < 4:
            tmem.allocate(self.tmem_cols)
            tmem.wait_for_alloc()
            tmem_ptr = tmem.retrieve_ptr(cutlass.Float32)
            tCtAcc = cute.make_tensor(tmem_ptr, tCtAcc_fake.layout)
            # accumulator ((128, nh), 1, 1) -> (128, nh): a (row, token) view of TMEM
            acc_l = tCtAcc.layout
            tAcc = cute.make_tensor(tCtAcc.iterator, cute.make_layout(
                (acc_l.shape[0][0], acc_l.shape[0][1]), stride=(acc_l.stride[0][0], acc_l.stride[0][1])))
            epi_tile = (128, T)
            tAcc_epi = cute.flat_divide(tAcc, epi_tile)
            t2r_atom = cute.make_copy_atom(tcgen05.Ld32x32bOp(getattr(tcgen05.Repetition, f"x{T}")),
                                           cutlass.Float32)
            tiled_t2r = tcgen05.make_tmem_copy(t2r_atom, tAcc_epi[(None, None, 0, 0)])
            thr_t2r = tiled_t2r.get_slice(tidx)
            tTR_tAcc = thr_t2r.partition_S(tAcc_epi)
            cAcc_epi = cute.flat_divide(cute.make_identity_tensor((128, self.nh)), epi_tile)
            tTR_cAcc = thr_t2r.partition_D(cAcc_epi)
            tTR_rAcc = cute.make_rmem_tensor(tTR_cAcc[(None, None, None, 0, 0)].shape, cutlass.Float32)
            rAcc = cute.make_tensor(tTR_rAcc.iterator, cute.make_layout(T))
            rGU = cute.make_rmem_tensor(cute.make_layout(T), cutlass.BFloat16)
            gOut = cute.local_tile(mOut, (T, self.out_cols), (None, 2 * tile + v))
            tOs, tOg = cpasync.tma_partition(tma_atom_o, 0, cute.make_layout(1),
                                             cute.group_modes(sOut, 0, 2), cute.group_modes(gOut, 0, 2))
            c0 = nhalf * self.n_chunks

            self._push("acc_wait")
            acc_consumer.wait_and_advance()
            self._pop()
            self._push("epilogue")
            for c in cutlass.range(self.n_chunks, unroll=1):
                buf = c % 2
                cute.copy(tiled_t2r, tTR_tAcc[(None, None, None, 0, c)], tTR_rAcc)
                if cutlass.const_expr(self.situ):
                    rGU.store(rAcc.load().to(cutlass.BFloat16))
                    cute.autovec_copy(rGU, sGU[(buf, tidx, None)])
                    if tidx == 0:
                        cute.arch.cp_async_bulk_wait_group(1, read=True)
                    epi_barrier.arrive_and_wait()
                    # thread -> (j, token half of the chunk): act = 100 (1-s)(1-q) / ((1+s)(1+s^2)(1+q))
                    j = tidx % 64
                    sub = tidx // 64
                    rg = cute.make_rmem_tensor(cute.make_layout(T // 2), cutlass.BFloat16)
                    ru = cute.make_rmem_tensor(cute.make_layout(T // 2), cutlass.BFloat16)
                    cute.autovec_copy(cute.local_tile(sGU[(buf, j, None)], (T // 2,), (sub,)), rg)
                    cute.autovec_copy(cute.local_tile(sGU[(buf, 64 + j, None)], (T // 2,), (sub,)), ru)
                    for i in cutlass.range_constexpr(T // 2):
                        g = cute.arch.fmax(rg[i].to(cutlass.Float32), cutlass.Float32(-30.0))
                        u = cute.arch.fmax(ru[i].to(cutlass.Float32), cutlass.Float32(-250.0))
                        sg = cute.math.exp2(g * (-0.5 * LOG2E), fastmath=True)
                        qu = cute.math.exp2(u * (-2.0 / SITU_LINEAR_BETA * LOG2E), fastmath=True)
                        num = (SITU_BETA * SITU_LINEAR_BETA) * (1.0 - sg) * (1.0 - qu)
                        den = (1.0 + sg) * (1.0 + sg * sg) * (1.0 + qu)
                        act = num * cute.arch.rcp_approx(den)
                        sOut[(sub * (T // 2) + i, j, buf)] = act.to(cutlass.BFloat16)
                else:
                    if tidx == 0:
                        cute.arch.cp_async_bulk_wait_group(1, read=True)
                    epi_barrier.arrive_and_wait()
                    for i in cutlass.range_constexpr(T):
                        sOut[(i, tidx, buf)] = rAcc[i].to(cutlass.BFloat16)
                cute.arch.fence_proxy("async.shared", space="cta")
                epi_barrier.arrive_and_wait()
                if tidx == 0:
                    if (c0 + c) * T < self.n_tok:
                        cute.copy(tma_atom_o, tOs[(None, buf)], tOg[(None, c0 + c)])
                    cute.arch.cp_async_bulk_commit_group()
            if tidx == 0:
                cute.arch.cp_async_bulk_wait_group(0, read=False)
            self._pop()
            epi_barrier.arrive_and_wait()
            tmem.relinquish_alloc_permit()
            tmem.free(tmem_ptr)


@dsl_user_op
def _ex2_poly(x, *, loc=None, ip=None):
    """2^x on the FMA pipe (FA4-style): 2^floor(x) via the exponent bits, 2^frac by a degree-3 minimax polynomial
    (max rel err ~9e-5); x clamped to [-126, 126]."""
    res = llvm.inline_asm(
        T.f32(), [Float32(x).ir_value(loc=loc, ip=ip)],
        "{ .reg .f32 xc, n, f, p; .reg .s32 ni, pb;"
        " max.f32 xc, $1, 0fC2FC0000; min.f32 xc, xc, 0f42FC0000;"
        " cvt.rmi.f32.f32 n, xc; sub.f32 f, xc, n;"
        " fma.rn.f32 p, f, 0f3D9DF09D, 0f3E6906A4; fma.rn.f32 p, p, f, 0f3F31F519; fma.rn.f32 p, p, f, 0f3F7FFFE3;"
        " cvt.rzi.s32.f32 ni, n; shl.b32 ni, ni, 23; mov.b32 pb, p; add.s32 pb, pb, ni; mov.b32 $0, pb; }",
        "=f,f", has_side_effects=False, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip)
    return Float32(res)


@dsl_user_op
def _atom_inc_relaxed_u32(ptr, bound: int, *, loc=None, ip=None):
    """atom.relaxed.gpu.global.inc.u32 [ptr], bound -> old: a counter cycling 0 .. bound (old = arrival rank mod
    bound + 1). Unlike atom.add (which ptxas warp-aggregates, broadcasting the result with a SHFL right after the
    ATOMG, i.e. waiting for the round trip at once), only the caller's first use of the result waits for it."""
    addr = llvm.ptrtoint(T.i64(), ptr.to_llvm_ptr(loc=loc, ip=ip), loc=loc, ip=ip)
    res = llvm.inline_asm(
        T.i32(), [addr], f"atom.relaxed.gpu.global.inc.u32 $0, [$1], {bound};",
        "=r,l", has_side_effects=True, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip)
    return Int32(res)


@dsl_user_op
def _fence_acquire_gpu(*, loc=None, ip=None):
    """fence.acquire.gpu: orders later loads after earlier (relaxed) observations; SASS = CCTL.IVALL, no MEMBAR."""
    llvm.inline_asm(None, [], "fence.acquire.gpu;", "", has_side_effects=True, is_align_stack=False,
                    asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip)


SITU_POLY = [False]                 # set by the dispatcher (PLAN["poly"]): one exp2 on the FMA pipe
SITU_X2 = [False]                   # set by the dispatcher (PLAN["px2"]): packed f32x2 SiTU (_situ_x2)


def _situ_bf16x8(rg8, ru8, i):
    """act = 4 tanh(g/4) sigmoid(g) 25 tanh(u/25) = 100 (1-s)(1-q) / ((1+s)(1+s^2)(1+q)), s = e^(-g/2),
    q = e^(-2u/25), on bf16 g, u (clamps g >= -30, u >= -250 keep the denominator finite; effect < 1e-8)."""
    g = cute.arch.fmax(rg8[i].to(cutlass.Float32), cutlass.Float32(-30.0))
    u = cute.arch.fmax(ru8[i].to(cutlass.Float32), cutlass.Float32(-250.0))
    sg = cute.math.exp2(g * (-0.5 * LOG2E), fastmath=True)
    if SITU_POLY[0]:
        qu = _ex2_poly(u * (-2.0 / SITU_LINEAR_BETA * LOG2E))
    else:
        qu = cute.math.exp2(u * (-2.0 / SITU_LINEAR_BETA * LOG2E), fastmath=True)
    num = (SITU_BETA * SITU_LINEAR_BETA) * (1.0 - sg) * (1.0 - qu)
    den = (1.0 + sg) * (1.0 + sg * sg) * (1.0 + qu)
    return (num * cute.arch.rcp_approx(den)).to(cutlass.BFloat16)


# _situ_bf16x8 on two tokens at once: g, u = one bf16x2 word each (clamps in bf16x2, exact), packed f32x2
# FMUL2 / FADD2 / FFMA2 for everything but the MUFU ops (ex2.ftz x2 per element, rcp.ftz). 100 (1-s) is
# fma(s, -100, 100). Returns act as one bf16x2 word (low half = the first token).
_SITU_X2_PTX = (
    "{ .reg .b32 gc, uc, k, g0, g1, u0, u1, a0, a1, b0, b1, c0, c1, one, h, nh;"
    " .reg .b64 G, U, S, Q, T1, T2, T3, D, N, ONE, H, NH, C;"
    " mov.b32 k, 0xC1F0C1F0; max.bf16x2 gc, $1, k;"
    " mov.b32 k, 0xC37AC37A; max.bf16x2 uc, $2, k;"
    " shl.b32 g0, gc, 16; and.b32 g1, gc, 0xFFFF0000; shl.b32 u0, uc, 16; and.b32 u1, uc, 0xFFFF0000;"
    " mov.b64 G, {g0, g1}; mov.b64 U, {u0, u1};"
    " mov.b32 k, 0xBF38AA3B; mov.b64 C, {k, k}; mul.rn.f32x2 G, G, C;"
    " mov.b32 k, 0xBDEC5F04; mov.b64 C, {k, k}; mul.rn.f32x2 U, U, C;"
    " mov.b64 {a0, a1}, G; ex2.approx.ftz.f32 a0, a0; ex2.approx.ftz.f32 a1, a1; mov.b64 S, {a0, a1};"
    " mov.b64 {b0, b1}, U; ex2.approx.ftz.f32 b0, b0; ex2.approx.ftz.f32 b1, b1; mov.b64 Q, {b0, b1};"
    " mov.b32 one, 0x3F800000; mov.b64 ONE, {one, one};"
    " mov.b32 h, 0x42C80000; mov.b64 H, {h, h}; mov.b32 nh, 0xC2C80000; mov.b64 NH, {nh, nh};"
    " add.rn.f32x2 T1, S, ONE; fma.rn.f32x2 T2, S, S, ONE; add.rn.f32x2 T3, Q, ONE;"
    " mul.rn.f32x2 D, T1, T2; mul.rn.f32x2 D, D, T3;"
    " fma.rn.f32x2 T1, S, NH, H; sub.rn.f32x2 T2, ONE, Q; mul.rn.f32x2 N, T1, T2;"
    " mov.b64 {c0, c1}, D; rcp.approx.ftz.f32 c0, c0; rcp.approx.ftz.f32 c1, c1; mov.b64 D, {c0, c1};"
    " mul.rn.f32x2 N, N, D; mov.b64 {c0, c1}, N; cvt.rn.bf16x2.f32 $0, c1, c0; }"
)


_RCP_PTX = " mov.b64 {c0, c1}, D; rcp.approx.ftz.f32 c0, c0; rcp.approx.ftz.f32 c1, c1; mov.b64 D, {c0, c1};"


def _nr_ptx(steps):
    return (" .reg .b64 X, E, ND, M1; mov.b32 k, 0xBF800000; mov.b64 M1, {k, k}; mul.rn.f32x2 ND, D, M1;"
            " mov.b64 {c0, c1}, D; sub.s32 c0, 0x7EF311C7, c0; sub.s32 c1, 0x7EF311C7, c1; mov.b64 X, {c0, c1};"
            + " fma.rn.f32x2 E, ND, X, ONE; fma.rn.f32x2 X, X, E, X;" * steps + " mov.b64 D, X;")


SITU_NR = [0]                       # set by the dispatcher (PLAN["nr"]): Newton steps instead of rcp (0: rcp)
_RCP2_PTX = (" mov.b64 {c0, c1}, D; mul.rn.f32 a0, c0, c1; rcp.approx.ftz.f32 a0, a0;"
             " mov.b64 T1, {c1, c0}; mov.b64 T2, {a0, a0}; mul.rn.f32x2 D, T1, T2;")
SITU_RCP2 = [False]


@dsl_user_op
def _situ_x2(gw, uw, *, loc=None, ip=None):
    ptx = _SITU_X2_PTX if SITU_NR[0] == 0 else _SITU_X2_PTX.replace(_RCP_PTX, _nr_ptx(SITU_NR[0]))
    assert SITU_NR[0] == 0 or ptx != _SITU_X2_PTX
    if SITU_RCP2[0]:
        assert SITU_NR[0] == 0
        ptx = _SITU_X2_PTX.replace(_RCP_PTX, _RCP2_PTX)
        assert ptx != _SITU_X2_PTX
    return Int32(llvm.inline_asm(
        T.i32(), [Int32(gw).ir_value(loc=loc, ip=ip), Int32(uw).ir_value(loc=loc, ip=ip)], ptx,
        "=r,r,r", has_side_effects=False, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip))


@dsl_user_op
def _bf16_lo(w, *, loc=None, ip=None):
    """Low / high half of a bf16x2 word as a BFloat16 value."""
    return cutlass.BFloat16(llvm.bitcast(cutlass.BFloat16.mlir_type, llvm.trunc(
        T.i16(), Int32(w).ir_value(loc=loc, ip=ip), llvm.IntegerOverflowFlags.none, loc=loc, ip=ip),
        loc=loc, ip=ip))


@dsl_user_op
def _bf16_hi(w, *, loc=None, ip=None):
    return cutlass.BFloat16(llvm.bitcast(cutlass.BFloat16.mlir_type, llvm.trunc(
        T.i16(), llvm.lshr(Int32(w).ir_value(loc=loc, ip=ip), Int32(16).ir_value(loc=loc, ip=ip), loc=loc, ip=ip),
        llvm.IntegerOverflowFlags.none, loc=loc, ip=ip), loc=loc, ip=ip))


class FusedMLP:
    """The whole MLP in one persistent launch of 132 CTAs (66 2-CTA clusters, 64 weight rows per CTA):

      phase 1: GEMM1 + SiTU (WeightStreamGemm situ=True tiling) -> act (global scratch, TMA stores)
      grid barrier on act (every CTA arrives after its act stores completed)
      phase 2: GEMM2 on CTAs 0 .. 111 (WeightStreamGemm situ=False tiling) -> out

    The weight producer streams phase-2 weights right after phase-1 weights (they depend on nothing), so the HBM
    stream continues through phase 1's drain, epilogue and the barrier; the token producer loads x after
    griddepcontrol.wait and act after the barrier. Two TMEM accumulators (one per phase). Epilogue staging lives in
    the token ring (idle while the epilogue runs).

    Co-residency: the barrier needs all 132 CTAs resident at once (1 CTA per SM on 148 SMs). This holds because no
    other kernel runs concurrently with this one on another stream (engine assumption); the next PDL-launched call
    cannot reach its own barrier before this grid completes (its x loads wait on griddepcontrol.wait).
    The barrier is a generation barrier on two global words (count, gen): a CTA reads gen, arrives on count
    (acq_rel); the last arriver resets count and bumps gen (release); the token producers wait for gen to change
    (acquire). Valid for any gen value and wrap-safe; count is 0 between launches.
    """

    def __init__(self, n_tok: int, sa: int = 0, sb: int = 0, pdl: bool = True, pf2: int = 0, bar64: bool = False,
                 debug: str = ""):
        self.n_tok, self.pdl = n_tok, pdl
        self.pf2 = pf2            # phase-2 weight k-blocks L2-prefetched when the phase-1 weight stream ends
        self.bar64 = bar64        # grid barrier on a monotonic 64-bit counter (else the generation barrier)
        self.iket = "iket" in debug
        self.rows, self.m_inst = 64, 128
        self.n_atoms = 1 if n_tok <= 256 else 2
        step = 16 * self.n_atoms
        self.n_pad = (n_tok + step - 1) // step * step
        self.n_atom = self.n_pad // self.n_atoms
        self.n_ctas = GU_ROWS // self.rows                 # 132
        self.n_ctas2 = HIDDEN // self.rows                 # 112
        self.kb1, self.kb2 = HIDDEN // BK, INTER // BK
        self.mma_tiler = (self.m_inst, self.n_pad, BK)
        acc_cols = self.n_pad // 2                         # folded 2-CTA M=128 accumulator
        self.acc_alloc = max(32, 1 << (acc_cols - 1).bit_length())
        self.tmem_cols = 2 * self.acc_alloc
        assert self.tmem_cols <= 512
        self.epi_cols = next(c for c in (32, 16, 8) if (acc_cols // self.n_atoms) % c == 0)
        self.h = self.rows // 2
        self.stage_row = self.n_pad + 8
        self.stage_bytes = self.rows * self.stage_row * 2
        self.out1_bytes = self.n_pad * self.h * 2
        self.out2_bytes = self.n_pad * self.rows * 2
        self.ts = self.n_pad if self.n_pad <= 256 else self.n_pad // 2
        self.a_stage = self.rows * BK * 2
        self.b_stage = (self.n_pad // 2) * BK * 2
        budget = SMEM_LIMIT - 4096
        tsa, tsb = STAGES[min(STAGES, key=lambda n: abs(n - self.n_pad))]
        self.sb = sb or tsb
        need = max(self.stage_bytes + self.out1_bytes, self.out2_bytes)
        while self.sb * self.b_stage < need:
            self.sb += 1
        self.sa = min(sa or 32, (budget - self.sb * self.b_stage) // self.a_stage)
        self.ring_bytes = self.sa * self.a_stage + self.sb * self.b_stage
        assert self.sa >= 2 and self.ring_bytes <= budget, (self.sa, self.sb)
        self.threads = 224       # warps 0-3 epilogue, 4 MMA, 5 weight producer, 6 token producer

    def _push(self, name):
        if self.iket:
            iket.range_push(name)

    def _pop(self):
        if self.iket:
            iket.range_pop()

    @cute.jit
    def __call__(self, w1: cute.Tensor, x: cute.Tensor, w2: cute.Tensor, act: cute.Tensor, out: cute.Tensor,
                 counter: cute.Tensor, stream):
        K1 = HIDDEN
        h = self.h
        mA1 = cute.make_tensor(
            w1.iterator, cute.make_layout(((h, 2, INTER // h), K1), stride=((K1, INTER * K1, h * K1), 1)))
        op = tcgen05.MmaF16BF16Op(
            cutlass.BFloat16, cutlass.Float32, (self.m_inst, self.n_atom, 16), tcgen05.CtaGroup.TWO,
            tcgen05.OperandSource.SMEM, tcgen05.OperandMajorMode.K, tcgen05.OperandMajorMode.K,
        )
        tiled_mma = cute.make_tiled_mma(op)
        cluster_layout_vmnk = cute.tiled_divide(cute.make_layout((2, 1, 1)), (tiled_mma.thr_id.shape,))
        a_smem_layout = sm100_utils.make_smem_layout_a(tiled_mma, self.mma_tiler, cutlass.BFloat16, self.sa)
        b_smem_layout = sm100_utils.make_smem_layout_b(tiled_mma, self.mma_tiler, cutlass.BFloat16, self.sb)
        a_one = cute.select(a_smem_layout, mode=[0, 1, 2])
        b_one = cute.select(b_smem_layout, mode=[0, 1, 2])
        g2s = cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.TWO)
        tma_atom_a1, tma_a1 = cute.nvgpu.make_tiled_tma_atom_A(g2s, mA1, a_one, self.mma_tiler, tiled_mma,
                                                               cluster_layout_vmnk.shape)
        tma_atom_a2, tma_a2 = cute.nvgpu.make_tiled_tma_atom_A(g2s, w2, a_one, self.mma_tiler, tiled_mma,
                                                               cluster_layout_vmnk.shape)
        tma_atom_b1, tma_b1 = cute.nvgpu.make_tiled_tma_atom_B(g2s, x, b_one, self.mma_tiler, tiled_mma,
                                                               cluster_layout_vmnk.shape)
        tma_atom_b2, tma_b2 = cute.nvgpu.make_tiled_tma_atom_B(g2s, act, b_one, self.mma_tiler, tiled_mma,
                                                               cluster_layout_vmnk.shape)
        self.tx_a = cute.size_in_bytes(cutlass.BFloat16, a_one) * 2
        self.tx_b = cute.size_in_bytes(cutlass.BFloat16, b_one) * 2
        s2g = cpasync.CopyBulkTensorTileS2GOp()
        tma_atom_o1, tma_o1 = cpasync.make_tiled_tma_atom(
            s2g, act, cute.make_layout((self.ts, h), stride=(h, 1)), (self.ts, h))
        tma_atom_o2, tma_o2 = cpasync.make_tiled_tma_atom(
            s2g, out, cute.make_layout((self.ts, self.rows), stride=(self.rows, 1)), (self.ts, self.rows))
        self.kernel(tiled_mma, tma_atom_a1, tma_a1, tma_atom_a2, tma_a2, tma_atom_b1, tma_b1, tma_atom_b2, tma_b2,
                    tma_atom_o1, tma_o1, tma_atom_o2, tma_o2, counter, a_smem_layout, b_smem_layout,
                    cluster_layout_vmnk).launch(
            grid=(self.n_ctas, 1, 1), block=(self.threads, 1, 1), cluster=(2, 1, 1), stream=stream,
            use_pdl=self.pdl,
        )

    @cute.kernel
    def kernel(self, tiled_mma: cute.TiledMma, tma_atom_a1: cute.CopyAtom, mA1: cute.Tensor,
               tma_atom_a2: cute.CopyAtom, mA2: cute.Tensor, tma_atom_b1: cute.CopyAtom, mB1: cute.Tensor,
               tma_atom_b2: cute.CopyAtom, mB2: cute.Tensor, tma_atom_o1: cute.CopyAtom, mO1: cute.Tensor,
               tma_atom_o2: cute.CopyAtom, mO2: cute.Tensor, counter: cute.Tensor,
               a_smem_layout: cute.ComposedLayout, b_smem_layout: cute.ComposedLayout,
               cluster_layout_vmnk: cute.Layout):
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        v = bidx % 2
        pair_tile = bidx // 2
        is_leader = v == 0
        has2 = bidx < self.n_ctas2                          # this CTA (and its pair) runs phase 2
        if cutlass.const_expr(self.pdl):
            cute.arch.griddepcontrol_launch_dependents()

        @cute.struct
        class SharedStorage:
            a_mbar: cute.struct.MemRange[cutlass.Int64, self.sa * 2]
            b_mbar: cute.struct.MemRange[cutlass.Int64, self.sb * 2]
            acc_mbar: cute.struct.MemRange[cutlass.Int64, 4]
            bar_mbar: cutlass.Int64
            tmem_dealloc_mbar: cutlass.Int64
            tmem_holding: cutlass.Int32
            bar_target: cutlass.Int64
            bar_gen: cutlass.Int32

        smem = utils.SmemAllocator()
        storage = smem.allocate(SharedStorage)
        h = self.h
        ring = smem.allocate(self.ring_bytes, 1024)
        sA = cute.make_tensor(cute.recast_ptr(ring, a_smem_layout.inner, dtype=cutlass.BFloat16),
                              a_smem_layout.outer)
        bring = ring + self.sa * self.a_stage
        sB = cute.make_tensor(cute.recast_ptr(bring, b_smem_layout.inner, dtype=cutlass.BFloat16),
                              b_smem_layout.outer)
        # epilogue staging inside the token ring (idle while an epilogue runs)
        sStage = cute.make_tensor(cute.recast_ptr(bring, dtype=cutlass.BFloat16),
                                  cute.make_layout((self.rows, self.n_pad), stride=(self.stage_row, 1)))
        sOut1 = cute.make_tensor(cute.recast_ptr(bring + self.stage_bytes, dtype=cutlass.BFloat16),
                                 cute.make_layout((self.ts, h, self.n_pad // self.ts),
                                                  stride=(h, 1, self.ts * h)))
        sOut2 = cute.make_tensor(cute.recast_ptr(bring, dtype=cutlass.BFloat16),
                                 cute.make_layout((self.ts, self.rows, self.n_pad // self.ts),
                                                  stride=(self.rows, 1, self.ts * self.rows)))

        if warp_idx == 5:
            cpasync.prefetch_descriptor(tma_atom_a1)
            cpasync.prefetch_descriptor(tma_atom_a2)
        if warp_idx == 6:
            cpasync.prefetch_descriptor(tma_atom_b1)
            cpasync.prefetch_descriptor(tma_atom_b2)
        if warp_idx == 0:
            cpasync.prefetch_descriptor(tma_atom_o1)
            cpasync.prefetch_descriptor(tma_atom_o2)
            with cute.arch.elect_one():
                cute.arch.mbarrier_init(storage.bar_mbar.ptr, 1)
            cute.arch.mbarrier_init_fence()

        a_producer, a_consumer = pipeline.PipelineTmaUmma.create(
            num_stages=self.sa,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            tx_count=self.tx_a, barrier_storage=storage.a_mbar.data_ptr(),
            cta_layout_vmnk=cluster_layout_vmnk, mcast_mode_mn=(1, 0), defer_sync=True,
        ).make_participants()
        b_producer, b_consumer = pipeline.PipelineTmaUmma.create(
            num_stages=self.sb,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            tx_count=self.tx_b, barrier_storage=storage.b_mbar.data_ptr(),
            cta_layout_vmnk=cluster_layout_vmnk, mcast_mode_mn=(1, 0), defer_sync=True,
        ).make_participants()
        acc_producer, acc_consumer = pipeline.PipelineUmmaAsync.create(
            num_stages=2,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 4 * 2),
            barrier_storage=storage.acc_mbar.data_ptr(),
            cta_layout_vmnk=cluster_layout_vmnk, defer_sync=True,
        ).make_participants()
        tmem_alloc_barrier = pipeline.NamedBarrier(barrier_id=1, num_threads=32 * 5)
        epi_barrier = pipeline.NamedBarrier(barrier_id=2, num_threads=128)
        tmem = utils.TmemAllocator(storage.tmem_holding.ptr, barrier_for_retrieve=tmem_alloc_barrier,
                                   allocator_warp_id=0, is_two_cta=True,
                                   two_cta_tmem_dealloc_mbar_ptr=storage.tmem_dealloc_mbar.ptr)
        pipeline.pipeline_init_arrive(cluster_shape_mn=cluster_layout_vmnk, is_relaxed=True)

        thr_mma = tiled_mma.get_slice(v)
        gA1 = cute.local_tile(mA1, self.mma_tiler, (pair_tile, 0, None), proj=(1, None, 1))
        gA2 = cute.local_tile(mA2, self.mma_tiler, (pair_tile, 0, None), proj=(1, None, 1))
        gB1 = cute.local_tile(mB1, self.mma_tiler, (0, 0, None), proj=(None, 1, 1))
        gB2 = cute.local_tile(mB2, self.mma_tiler, (0, 0, None), proj=(None, 1, 1))
        tCrA = tiled_mma.make_fragment_A(sA)
        tCrB = tiled_mma.make_fragment_B(sB)
        acc_shape = tiled_mma.partition_shape_C(self.mma_tiler[:2])
        tCtAcc_fake = tiled_mma.make_fragment_C(cute.append(acc_shape, 2))
        sA_g = cute.group_modes(sA, 0, 3)
        sB_g = cute.group_modes(sB, 0, 3)
        tAsA, tAgA1 = cpasync.tma_partition(tma_atom_a1, 0, cute.make_layout(1), sA_g,
                                            cute.group_modes(thr_mma.partition_A(gA1), 0, 3))
        _, tAgA2 = cpasync.tma_partition(tma_atom_a2, 0, cute.make_layout(1), sA_g,
                                         cute.group_modes(thr_mma.partition_A(gA2), 0, 3))
        tBsB, tBgB1 = cpasync.tma_partition(tma_atom_b1, 0, cute.make_layout(1), sB_g,
                                            cute.group_modes(thr_mma.partition_B(gB1), 0, 3))
        _, tBgB2 = cpasync.tma_partition(tma_atom_b2, 0, cute.make_layout(1), sB_g,
                                         cute.group_modes(thr_mma.partition_B(gB2), 0, 3))

        pipeline.pipeline_init_wait(cluster_shape_mn=cluster_layout_vmnk)

        if warp_idx == 5:
            # weight producer: phase-1 then phase-2 weights, back to back
            self._push("a_loop1")
            for k in cutlass.range(self.kb1, unroll=1):
                ha = a_producer.acquire_and_advance()
                cute.copy(tma_atom_a1, tAgA1[(None, k)], tAsA[(None, ha.index)], tma_bar_ptr=ha.barrier)
            self._pop()
            self._push("a_loop2")
            if has2:
                if cutlass.const_expr(self.pf2 > 0):
                    # keep HBM busy through phase 1's drain / epilogue / grid barrier: the ring holds sa k-blocks,
                    # the next pf2 go to L2
                    for k in cutlass.range(self.sa, min(self.kb2, self.sa + self.pf2), unroll=1):
                        cute.prefetch(tma_atom_a2, tAgA2[(None, k)])
                for k in cutlass.range(self.kb2, unroll=1):
                    ha = a_producer.acquire_and_advance()
                    cute.copy(tma_atom_a2, tAgA2[(None, k)], tAsA[(None, ha.index)], tma_bar_ptr=ha.barrier)
            self._pop()
            a_producer.tail()
        elif warp_idx == 6:
            # token producer: x after the previous grid, act after the grid barrier
            if cutlass.const_expr(self.pdl):
                cute.arch.griddepcontrol_wait()
            self._push("b_loop1")
            for k in cutlass.range(self.kb1, unroll=1):
                hb = b_producer.acquire_and_advance()
                cute.copy(tma_atom_b1, tBgB1[(None, k)], tBsB[(None, hb.index)], tma_bar_ptr=hb.barrier)
            self._pop()
            if has2:
                self._push("grid_wait")
                cute.arch.mbarrier_wait(storage.bar_mbar.ptr, 0)
                if cutlass.const_expr(self.bar64):
                    tgt = cute.arch.load(storage.bar_target.ptr, cutlass.Int64)
                    c64 = cute.make_tensor(cute.recast_ptr(counter.iterator, dtype=cutlass.Int64),
                                           cute.make_layout(1))
                    seen = cute.arch.load(c64.iterator, cutlass.Int64, sem="acquire", scope="gpu")
                    while seen < tgt:
                        seen = cute.arch.load(c64.iterator, cutlass.Int64, sem="acquire", scope="gpu")
                else:
                    gen0 = cute.arch.load(storage.bar_gen.ptr, cutlass.Int32)
                    gen = cute.arch.load(counter.iterator + 1, cutlass.Int32, sem="acquire", scope="gpu")
                    while gen == gen0:
                        gen = cute.arch.load(counter.iterator + 1, cutlass.Int32, sem="acquire", scope="gpu")
                cute.arch.fence_proxy("async.global")
                self._pop()
                self._push("b_loop2")
                for k in cutlass.range(self.kb2, unroll=1):
                    hb = b_producer.acquire_and_advance()
                    cute.copy(tma_atom_b2, tBgB2[(None, k)], tBsB[(None, hb.index)], tma_bar_ptr=hb.barrier)
                self._pop()
            b_producer.tail()
        elif warp_idx == 4:
            tmem.wait_for_alloc()
            tmem_ptr = tmem.retrieve_ptr(cutlass.Float32)
            tCtAcc = cute.make_tensor(tmem_ptr, tCtAcc_fake.layout)
            if is_leader:
                self._push("mma1")
                acc_empty = acc_producer.acquire_and_advance()
                acc1 = tCtAcc[(None, None, None, 0)]
                tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
                for k in cutlass.range(self.kb1, unroll=1):
                    ha = a_consumer.wait_and_advance()
                    hb = b_consumer.wait_and_advance()
                    for kb in cutlass.range_constexpr(cute.size(tCrA, mode=[2])):
                        cute.gemm(tiled_mma, acc1, tCrA[(None, None, kb, ha.index)],
                                  tCrB[(None, None, kb, hb.index)], acc1)
                        tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                    ha.release()
                    hb.release()
                acc_empty.commit()
                self._pop()
                if has2:
                    self._push("mma2")
                    acc_empty2 = acc_producer.acquire_and_advance()
                    acc2 = tCtAcc[(None, None, None, 1)]
                    tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
                    for k in cutlass.range(self.kb2, unroll=1):
                        ha = a_consumer.wait_and_advance()
                        hb = b_consumer.wait_and_advance()
                        for kb in cutlass.range_constexpr(cute.size(tCrA, mode=[2])):
                            cute.gemm(tiled_mma, acc2, tCrA[(None, None, kb, ha.index)],
                                      tCrB[(None, None, kb, hb.index)], acc2)
                            tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                        ha.release()
                        hb.release()
                    acc_empty2.commit()
                    self._pop()
        elif warp_idx < 4:
            tmem.allocate(self.tmem_cols)
            tmem.wait_for_alloc()
            tmem_ptr = tmem.retrieve_ptr(cutlass.Float32)
            tCtAcc = cute.make_tensor(tmem_ptr, tCtAcc_fake.layout)
            T = self.epi_cols
            lane_row = tidx % self.rows
            lane_half = tidx // self.rows
            chunks_per_atom = (self.n_atom // 2) // T
            n_chunks = chunks_per_atom * self.n_atoms
            epi_tile = (self.rows, cute.make_layout((T, 2), stride=(1, self.n_atom // 2)))
            t2r_atom = cute.make_copy_atom(tcgen05.Ld32x32bOp(getattr(tcgen05.Repetition, f"x{T}")),
                                           cutlass.Float32)
            cAcc_epi = cute.flat_divide(cute.make_identity_tensor((self.rows, self.n_pad)), epi_tile)
            rGU = cute.make_rmem_tensor(cute.make_layout(T), cutlass.BFloat16)
            rg8 = cute.make_rmem_tensor(cute.make_layout(8), cutlass.BFloat16)
            ru8 = cute.make_rmem_tensor(cute.make_layout(8), cutlass.BFloat16)
            gO1 = cute.local_tile(mO1, (self.ts, h), (None, bidx))
            tO1s, tO1g = cpasync.tma_partition(tma_atom_o1, 0, cute.make_layout(1),
                                               cute.group_modes(sOut1, 0, 2), cute.group_modes(gO1, 0, 2))
            gO2 = cute.local_tile(mO2, (self.ts, self.rows), (None, bidx))
            tO2s, tO2g = cpasync.tma_partition(tma_atom_o2, 0, cute.make_layout(1),
                                               cute.group_modes(sOut2, 0, 2), cute.group_modes(gO2, 0, 2))
            for ph in cutlass.range_constexpr(2):
                acc = tCtAcc[(None, None, None, ph)]
                acc_l = acc.layout
                tAcc = cute.make_tensor(acc.iterator, cute.make_layout(
                    (acc_l.shape[0][0], (acc_l.shape[0][1], acc_l.shape[2])),
                    stride=(acc_l.stride[0][0], (acc_l.stride[0][1], acc_l.stride[2]))))
                tAcc_epi = cute.flat_divide(tAcc, epi_tile)
                tiled_t2r = tcgen05.make_tmem_copy(t2r_atom, tAcc_epi[(None, None, 0, 0)])
                thr_t2r = tiled_t2r.get_slice(tidx)
                tTR_tAcc = thr_t2r.partition_S(tAcc_epi)
                tTR_cAcc = thr_t2r.partition_D(cAcc_epi)
                tTR_rAcc = cute.make_rmem_tensor(tTR_cAcc[(None, None, None, 0, 0)].shape, cutlass.Float32)
                if ph == 0 or has2:
                    self._push("acc_wait")
                    acc_consumer.wait_and_advance()
                    self._pop()
                    self._push("epilogue")
                    # 1. TMEM -> registers -> SMEM (bf16)
                    self._push("t2s")
                    for c in cutlass.range(n_chunks, unroll=1):
                        cute.copy(tiled_t2r, tTR_tAcc[(None, None, None, 0, c)], tTR_rAcc)
                        atom = c // chunks_per_atom
                        cw = c % chunks_per_atom
                        t0 = atom * self.n_atom + lane_half * (self.n_atom // 2) + cw * T
                        if cutlass.const_expr(ph == 0):
                            rGU.store(tTR_rAcc.load().to(cutlass.BFloat16))
                            cute.autovec_copy(rGU, cute.local_tile(sStage[(lane_row, None)], (T,), (t0 // T,)))
                        else:
                            for i in cutlass.range_constexpr(T):
                                sOut2[(t0 % self.ts + i, lane_row, t0 // self.ts)] = \
                                    tTR_rAcc[i].to(cutlass.BFloat16)
                    self._pop()
                    if cutlass.const_expr(ph == 0):
                        self._push("bar_a")
                        epi_barrier.arrive_and_wait()
                        self._pop()
                        self._push("situ")
                        # 2. SiTU: thread -> (act column ja, every 4th group of 8 tokens)
                        ja = tidx % h
                        qa = tidx // h
                        for grp in cutlass.range(qa, self.n_pad // 8, 128 // h, unroll=1):
                            cute.autovec_copy(cute.local_tile(sStage[(ja, None)], (8,), (grp,)), rg8)
                            cute.autovec_copy(cute.local_tile(sStage[(h + ja, None)], (8,), (grp,)), ru8)
                            for i in cutlass.range_constexpr(8):
                                t = grp * 8 + i
                                sOut1[(t % self.ts, ja, t // self.ts)] = _situ_bf16x8(rg8, ru8, i)
                        self._pop()
                    # 3. TMA stores
                    self._push("bar_b")
                    cute.arch.fence_proxy("async.shared", space="cta")
                    epi_barrier.arrive_and_wait()
                    self._pop()
                    self._push("store")
                    if tidx == 0:
                        for bx in cutlass.range_constexpr(self.n_pad // self.ts):
                            if bx * self.ts < self.n_tok:
                                if cutlass.const_expr(ph == 0):
                                    cute.copy(tma_atom_o1, tO1s[(None, bx)], tO1g[(None, bx)])
                                else:
                                    cute.copy(tma_atom_o2, tO2s[(None, bx)], tO2g[(None, bx)])
                        cute.arch.cp_async_bulk_commit_group()
                        cute.arch.cp_async_bulk_wait_group(0, read=False)
                        if cutlass.const_expr(ph == 0):
                            # publish act: stores complete -> proxy fence -> release arrive on the grid counter
                            cute.arch.fence_proxy("async.global")
                            if cutlass.const_expr(self.bar64):
                                c64 = cute.make_tensor(cute.recast_ptr(counter.iterator, dtype=cutlass.Int64),
                                                       cute.make_layout(1))
                                old64 = cute.arch.atomic_add(c64.iterator, cutlass.Int64(1), sem="release",
                                                             scope="gpu")
                                cute.arch.store(storage.bar_target.ptr,
                                                (old64 // self.n_ctas + 1) * self.n_ctas)
                            else:
                                gen0 = cute.arch.load(counter.iterator + 1, cutlass.Int32, sem="relaxed",
                                                      scope="gpu")
                                cute.arch.store(storage.bar_gen.ptr, gen0)
                                old = cute.arch.atomic_add(counter.iterator, cutlass.Int32(1), sem="acq_rel",
                                                           scope="gpu")
                                if old == self.n_ctas - 1:
                                    cute.arch.store(counter.iterator, cutlass.Int32(0), sem="relaxed",
                                                    scope="gpu")
                                    cute.arch.atomic_add(counter.iterator + 1, cutlass.Int32(1), sem="release",
                                                         scope="gpu")
                            cute.arch.mbarrier_arrive(storage.bar_mbar.ptr)
                    self._pop()
                    # staging reuse: everyone waits for the stores (SMEM reads) before the next phase writes
                    epi_barrier.arrive_and_wait()
                    self._pop()
            tmem.relinquish_alloc_permit()
            tmem.free(tmem_ptr)


class FusedMLP2:
    """    The whole MLP in one persistent launch of 132 CTAs (66 2-CTA clusters, 64 weight rows per CTA):

      phase 1: GEMM1 + SiTU (WeightStreamGemm situ=True tiling) -> act (global scratch, TMA stores)
      grid barrier on act (every CTA arrives after its act stores completed)
      phase 2: GEMM2 on CTAs 0 .. 111 (WeightStreamGemm situ=False tiling) -> out

    The weight producer streams phase-2 weights right after phase-1 weights (they depend on nothing), so the HBM
    stream continues through phase 1's drain, epilogue and the barrier; the token producer loads x after
    griddepcontrol.wait and act after the barrier. Two TMEM accumulators (one per phase). Epilogue staging lives in
    the token ring (idle while the epilogue runs).

    Co-residency: the barrier needs all 132 CTAs resident at once (1 CTA per SM on 148 SMs). This holds because no
    other kernel runs concurrently with this one on another stream (engine assumption); the next PDL-launched call
    cannot reach its own barrier before this grid completes (its x loads wait on griddepcontrol.wait).
    The barrier is a generation barrier on two global words (count, gen): a CTA reads gen, arrives on count
    (acq_rel); the last arriver resets count and bumps gen (release); the token producers wait for gen to change
    (acquire). Valid for any gen value and wrap-safe; count is 0 between launches.

    """

    def __init__(self, n_tok: int, sa: int = 0, sb: int = 0, pdl: bool = True, ew: int = 8, direct: bool = True,
                 bk: int = BK, rd2: bool = True, wpol: str = "", tpol: str = "", hpf: int = 0, flags: bool = False,
                 debug: str = "", wk2: bool = False, tmc: bool = False, redbar: bool = False, w2hold: int = 0,
                 pfk: int = 0, xpf: int = 0, xpfe: int = 36, xpfs: int = 16):
        self.n_tok, self.pdl = n_tok, pdl
        self.flags = flags
        self.facq = "facq" in debug
        self.fv4 = "fv4" in debug
        assert not (self.fv4 and not flags)
        self.frot = "norot" not in debug
        self.rot2 = "rot2" in debug     # phase-2 K order rotated per pair with the grid barrier
        # hpf: the 20 CTAs without phase-2 work L2-prefetch the next `hpf` W2 k-blocks (beyond the consumers' rings)
        # of every phase-2 pair once phase 1 is done (keeps HBM busy through the phase switch)
        self.hpf = hpf
        self.rd2 = rd2
        assert wpol in ("", "first")                # weights: never a retention policy
        self.wpol, self.tpol = wpol, tpol
        self.bk = bk                                # K elements per stage (both rings)
        self.ew, self.direct = ew, direct           # epilogue warps (4 / 8); act via st.global (else TMA store)
        self.directout = "directout" in debug.split()
        self.pf2, self.bar64 = 0, True
        self.iket = "iket" in debug
        self.actlast = "actlast" in debug
        self.no_mma = "no_mma" in debug       # timing only: skip the MMAs (rings, waits, epilogues unchanged)
        # timing only (wrong results / racy): skip the SiTU loop; publish act with a relaxed atomic (no MEMBAR)
        self.nositu, self.relpub = "nositu" in debug, "relpub" in debug
        self.tl = "tline" in debug            # timing only: %globaltimer event timeline (TL_* words of the counter)
        self.kbtl = "kbtl" in debug           # timing only: per-k-block clock64 of CTAs 0..3 (KB_* words)
        self.px2 = SITU_X2[0]
        self.rows, self.m_inst = 64, 128
        self.n_atoms = 1 if n_tok <= 256 else 2
        step = 16 * self.n_atoms
        self.n_pad = (n_tok + step - 1) // step * step
        self.n_atom = self.n_pad // self.n_atoms
        self.n_ctas = GU_ROWS // self.rows                 # 132
        self.n_ctas2 = HIDDEN // self.rows                 # 112
        self.kb1, self.kb2 = HIDDEN // bk, INTER // bk
        self.mma_tiler = (self.m_inst, self.n_pad, bk)
        self.wk2 = wk2
        assert not (wk2 and (hpf or "rot2" in debug))
        self.bka = 2 * bk if wk2 else bk
        self.kb1a, self.kb2a = HIDDEN // self.bka, INTER // self.bka
        if "k2cut" in debug:
            self.kb2a = 54 // (self.bka // bk)
        self.mma_tiler_a = (self.m_inst, self.n_pad, self.bka)
        self.tmc = tmc
        assert not (tmc and (flags or hpf))
        self.redbar = redbar
        assert not (redbar and flags)
        self.w2hold = w2hold
        assert not (w2hold and flags)
        self.pfk = pfk
        self.pfw = "pfw" in debug
        self.xpf, self.xpfe, self.xpfs = xpf, xpfe, xpfs
        # ldlate: signal launch_dependents after this CTA's last weight load is issued (phase-1-only CTAs: by
        # exiting) instead of at kernel start, so the next launch's first CTAs arrive in this launch's HBM-idle tail
        # (with the trigger at kernel start they sat on the free SMs for the whole call and filled their rings while
        # this call streamed its weights). Every CTA of this launch is resident before it triggers, so the
        # co-residency of the grid barrier is unaffected.
        self.ldlate = "ldlate" in debug
        self.bar2 = "bar2" in debug.split()
        self.el = 0
        for tok in debug.split():
            if re.fullmatch(r"el\d+", tok):
                self.el = int(tok[2:])
        self.elw = EL_WORD + 4 * ((self.el // 2) % EL_SLOTS)
        self.epf = 0
        for tok in debug.split():
            if re.fullmatch(r"epf\d+", tok):
                self.epf = int(tok[3:])
        self.ldoff = 0                # ... the trigger after the W2 stage kb2a - 1 - ldoff (debug "ldoff<n>")
        for tok in debug.split():
            if tok.startswith("ldoff"):
                self.ldoff = int(tok[5:])
        self.k2cut = "k2cut" in debug     # timing only (wrong results): phase 2 runs 54 of its 66 k-blocks
        self.lgc, self.lgr, self.lgd = 0, 0, 0
        for tok in debug.split():
            if re.fullmatch(r"lgc\d+", tok):
                self.lgc = int(tok[3:])
            if re.fullmatch(r"lgr\d+", tok):
                self.lgr = int(tok[3:])
            if re.fullmatch(r"lgd\d+", tok):
                self.lgd = int(tok[3:])
        self.lgs = self.lgc > 0 and self.lgr > 0 and self.lgd > 0
        self.lg2c, self.lg2r, self.lg2d = 0, 0, 0
        for tok in debug.split():
            if re.fullmatch(r"lg2c\d+", tok):
                self.lg2c = int(tok[4:])
            if re.fullmatch(r"lg2r\d+", tok):
                self.lg2r = int(tok[4:])
            if re.fullmatch(r"lg2d\d+", tok):
                self.lg2d = int(tok[4:])
        self.lg2s = self.lg2c > 0 and self.lg2r > 0 and self.lg2d > 0
        if self.el:
            assert not (flags or redbar or self.bar2 or direct or tmc or self.rot2 or self.k2cut)
            assert self.el % 2 == 0 and 0 < self.el < self.n_ctas2
        # w2f<S> (timing only, wrong results): the first S phase-2 weight stages are "free" -- never loaded, the MMA
        # issues them on a stale ring stage without waiting -- i.e. as if they were on chip before phase 2 starts
        # (upper bound of staging extra W2 stages in idle TMEM during the phase switch)
        self.w2f = 0
        for tok in debug.split():
            if re.fullmatch(r"w2f\d+", tok):
                self.w2f = int(tok[3:])
        # pp<g> / ppb<g>: with the weight load of every stage s = 0 mod g, L2-prefetch the same rows' next g - 1 stages
        # (phase 1 / phase 2): g x 256 B per row in one HBM burst (as FusedNSplit's pp<g>)
        self.ppg, self.ppg2 = 1, 1
        for tok in debug.split():
            if re.fullmatch(r"pp\d+", tok):
                self.ppg = int(tok[2:])
            if re.fullmatch(r"ppb\d+", tok):
                self.ppg2 = int(tok[3:])
        acc_cols = self.n_pad // 2                         # folded 2-CTA M=128 accumulator
        self.acc_alloc = max(32, 1 << (acc_cols - 1).bit_length())
        self.tmem_cols = 2 * self.acc_alloc
        assert self.tmem_cols <= 512
        self.epi_cols = next(c for c in (32, 16, 8) if (acc_cols // self.n_atoms) % c == 0)
        self.h = self.rows // 2
        self.stage_row = self.n_pad + 8
        self.stage_bytes = self.rows * self.stage_row * 2
        self.out1_bytes = self.n_pad * self.h * 2
        self.out2_bytes = self.n_pad * self.rows * 2
        self.ts = self.n_pad if self.n_pad <= 256 else self.n_pad // 2
        self.a_stage = self.rows * self.bka * 2
        self.b_stage = (self.n_pad // 2) * bk * 2
        budget = SMEM_LIMIT - SMEM_RES[0]
        key = min(STAGES, key=lambda n: abs(n - self.n_pad))
        tsa, tsb = STAGES[key]
        if wk2:
            tsb = WK2_SB.get(key, tsb)
        self.sb = sb or (tsb * BK + bk - 1) // bk      # table depths are in 64-K stages: keep the bytes
        need = max(self.stage_bytes + (0 if direct else self.out1_bytes), self.out2_bytes)
        while self.sb * self.b_stage < need:
            self.sb += 1
        self.sa = min(sa or 32, (budget - self.sb * self.b_stage) // self.a_stage)
        self.ring_bytes = self.sa * self.a_stage + self.sb * self.b_stage
        assert self.sa >= 2 and self.ring_bytes <= budget, (self.sa, self.sb)
        if self.lgs:
            # stage lgc can only be issued after the MMA consumed stage lgc - sa, i.e. after griddepcontrol.wait
            assert self.el > 0 and self.sa < self.lgc < self.kb1a - 4 and self.lgr < self.n_ctas - self.el
        if self.lg2s:
            assert self.el > 0 and self.sa <= self.lg2c < self.kb2a - 4 and self.lg2r < self.n_ctas2
            assert not (flags or self.rot2 or self.w2f or "ab" in debug.split())
        self.stg2 = "stg2" in debug.split()
        self.out1_sep, self.stage_off, self.stg_f = False, 0, 0
        if self.stg2:
            assert not direct and self.el > 0
            self.out1_sep = self.out1_bytes <= budget - self.ring_bytes
            m = -(-(self.stage_bytes + (0 if self.out1_sep else self.out1_bytes)) // self.b_stage)
            s0 = self.kb1 % self.sb                      # the token-ring stage of phase 2's first act block
            start = s0 - m if s0 >= m else (self.sb - m if s0 == 0 else -1)
            if start >= 0:
                self.stage_off, self.stg_f = start * self.b_stage, self.sb - m
        # warps 0 .. ew-1 epilogue, ew MMA, ew+1 weight producer, ew+2 token producer
        self.w_mma, self.w_a, self.w_b = ew, ew + 1, ew + 2
        self.threads = 32 * (ew + 3)
        self.ab = "ab" in debug.split()
        self.dbg_tokens = tuple(debug.split())
        self.abw = AB_WORD + 8 * ((self.el // 2) % AB_SLOTS)
        self.kea = self.el * (self.h // 2) // bk if self.el else 0
        self.ab_sa = 32 * self.stage_row * 2 + self.n_pad * (self.h // 2) * 2
        self.ab_oa, self.ab_ob, self.ab_fa, self.ab_fb = 0, 0, 0, 0
        if self.ab:
            assert self.el > 0 and not (direct or flags or tmc or self.stg2 or hpf or pfk or w2hold or self.ppg2 > 1)
            assert self.n_pad <= 256 and bk == BK and self.el * (self.h // 2) % bk == 0
            nst = -(-self.ab_sa // self.b_stage)
            s0 = self.kb1 % self.sb
            ob, oa = (s0 - nst) % self.sb, (s0 - 2 * nst) % self.sb
            assert ob + nst <= self.sb and oa + nst <= self.sb and 2 * nst <= self.sb, (s0, nst, self.sb)
            self.ab_oa, self.ab_ob = oa, ob
            pos = [(s0 + j) % self.sb for j in range(self.sb)]
            self.ab_fa = next(j for j, s in enumerate(pos) if oa <= s < oa + nst)
            self.ab_fb = next(j for j, s in enumerate(pos) if ob <= s < ob + nst)

    @cute.jit
    def _perm2(self, k):
        """ab: phase-2 k-block position -> act / W2 k-block (as FusedNSplit._perm2)."""
        q, h2 = self.kea, self.kb2 // 2
        kk = k
        if k >= q:
            kk = k - q
            if k < 2 * q:
                kk = k - q + h2
            elif k >= h2 + q:
                kk = k
        return kk

    def _wkw(self):
        return {"cache_policy": cutlass.Int64(L2_POLICY[self.wpol])} if self.wpol else {}

    def _akw(self):
        # act stores: L2 policy (dbg "actlast": EVICT_LAST so the phase-2 re-reads hit)
        return {"cache_policy": cutlass.Int64(L2_POLICY["last"])} if self.actlast else {}

    def _tkw(self):
        return {"cache_policy": cutlass.Int64(L2_POLICY[self.tpol])} if self.tpol else {}

    def _okw(self):
        for tok in self.dbg_tokens:
            if tok.startswith("opol"):
                return {"cache_policy": cutlass.Int64(L2_POLICY[tok[4:]])}
        return {}

    def _tkw2(self):
        for tok in self.dbg_tokens:
            if tok.startswith("apol"):
                return {"cache_policy": cutlass.Int64(L2_POLICY[tok[4:]])}
        return self._tkw()

    def _bmkw(self, mask):
        return {"mcast_mask": mask} if self.tmc else {}

    def _tl(self, storage, e):
        if self.tl:
            cute.arch.store(storage.tl_ev.data_ptr() + e, cute.arch.globaltimer())

    def _kb(self, counter, bidx, stream: int, k):
        """debug kbtl: clock64 of (CTA bidx < KB_CTAS, stream, k-block index k); callers guard with kbsel."""
        if self.kbtl:
            base = cute.recast_ptr(counter.iterator + KB_BASE, dtype=cutlass.Int64)
            cute.arch.store(base + (bidx * KB_STREAMS + stream) * KB_N + k, cute.arch.clock64())

    def _push(self, name):
        if self.iket:
            iket.range_push(name)

    def _pop(self):
        if self.iket:
            iket.range_pop()

    @cute.jit
    def __call__(self, w1: cute.Tensor, x: cute.Tensor, w2: cute.Tensor, act: cute.Tensor, out: cute.Tensor,
                 counter: cute.Tensor, stream):
        K1 = HIDDEN
        h = self.h
        if cutlass.const_expr("abv2" in self.dbg_tokens):
            # probe (timing only): rows (h / 2 r, (A | B, gate | up) coalesced: 4 x INTER / 2), the same rows as abv
            # in a 4-D view
            mA1 = cute.make_tensor(w1.iterator, cute.make_layout(
                ((h // 2, 4, INTER // h), K1), stride=((K1, (INTER // 2) * K1, (h // 2) * K1), 1)))
        elif cutlass.const_expr(self.ab or "abv" in self.dbg_tokens):
            # rows of block b: (h / 2 r, gate | up, A | B) -> W1 row gu * INTER + ab * INTER / 2 + (h / 2) b + r
            # (debug "abv": this view with the default epilogue: timing only, wrong results)
            mA1 = cute.make_tensor(w1.iterator, cute.make_layout(
                ((h // 2, 2, 2, INTER // h), K1), stride=((K1, INTER * K1, (INTER // 2) * K1, (h // 2) * K1), 1)))
        else:
            mA1 = cute.make_tensor(
                w1.iterator, cute.make_layout(((h, 2, INTER // h), K1), stride=((K1, INTER * K1, h * K1), 1)))
        op = tcgen05.MmaF16BF16Op(
            cutlass.BFloat16, cutlass.Float32, (self.m_inst, self.n_atom, 16), tcgen05.CtaGroup.TWO,
            tcgen05.OperandSource.SMEM, tcgen05.OperandMajorMode.K, tcgen05.OperandMajorMode.K,
        )
        tiled_mma = cute.make_tiled_mma(op)
        pair_vmnk = cute.tiled_divide(cute.make_layout((2, 1, 1)), (tiled_mma.thr_id.shape,))
        if cutlass.const_expr(self.tmc):
            # (V, M, N, L) = (2, 2, 1, 1): cluster rank = v + 2 m
            cluster_layout_vmnk = cute.make_layout(((2,), 2, 1, 1), stride=((1,), 2, 0, 0))
        else:
            cluster_layout_vmnk = pair_vmnk
        a_smem_layout = sm100_utils.make_smem_layout_a(tiled_mma, self.mma_tiler_a, cutlass.BFloat16, self.sa)
        b_smem_layout = sm100_utils.make_smem_layout_b(tiled_mma, self.mma_tiler, cutlass.BFloat16, self.sb)
        a_one = cute.select(a_smem_layout, mode=[0, 1, 2])
        b_one = cute.select(b_smem_layout, mode=[0, 1, 2])
        g2s = cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.TWO)
        b_op = cpasync.CopyBulkTensorTileG2SMulticastOp(tcgen05.CtaGroup.TWO) if self.tmc else g2s
        tma_atom_a1, tma_a1 = cute.nvgpu.make_tiled_tma_atom_A(g2s, mA1, a_one, self.mma_tiler_a, tiled_mma,
                                                               pair_vmnk.shape)
        # ab: W2 by 64-K boxes into half-stages (a_smem_layout_h: the same ring as 2 sa stages of one k-block)
        a_smem_layout_h = sm100_utils.make_smem_layout_a(tiled_mma, self.mma_tiler, cutlass.BFloat16,
                                                         self.sa * (self.bka // self.bk))
        if cutlass.const_expr(self.ab):
            tma_atom_a2, tma_a2 = cute.nvgpu.make_tiled_tma_atom_A(
                g2s, w2, cute.select(a_smem_layout_h, mode=[0, 1, 2]), self.mma_tiler, tiled_mma, pair_vmnk.shape)
        else:
            tma_atom_a2, tma_a2 = cute.nvgpu.make_tiled_tma_atom_A(g2s, w2, a_one, self.mma_tiler_a, tiled_mma,
                                                                   pair_vmnk.shape)
        tma_atom_b1, tma_b1 = cute.nvgpu.make_tiled_tma_atom_B(b_op, x, b_one, self.mma_tiler, tiled_mma,
                                                               cluster_layout_vmnk.shape)
        tma_atom_b2, tma_b2 = cute.nvgpu.make_tiled_tma_atom_B(b_op, act, b_one, self.mma_tiler, tiled_mma,
                                                               cluster_layout_vmnk.shape)
        self.tx_a = cute.size_in_bytes(cutlass.BFloat16, a_one) * 2
        self.tx_b = cute.size_in_bytes(cutlass.BFloat16, b_one) * 2
        s2g = cpasync.CopyBulkTensorTileS2GOp()
        oc = h // 2 if self.ab else h               # act store box: ab stores the A and B halves separately
        tma_atom_o1, tma_o1 = cpasync.make_tiled_tma_atom(
            s2g, act, cute.make_layout((self.ts, oc), stride=(oc, 1)), (self.ts, oc))
        tma_atom_o2, tma_o2 = cpasync.make_tiled_tma_atom(
            s2g, out, cute.make_layout((self.ts, self.rows), stride=(self.rows, 1)), (self.ts, self.rows))
        self.kernel(tiled_mma, tma_atom_a1, tma_a1, tma_atom_a2, tma_a2, tma_atom_b1, tma_b1, tma_atom_b2, tma_b2,
                    tma_atom_o1, tma_o1, tma_atom_o2, tma_o2, act, out, counter, a_smem_layout, b_smem_layout,
                    cluster_layout_vmnk, a_smem_layout_h).launch(
            grid=(self.n_ctas, 1, 1), block=(self.threads, 1, 1), cluster=(4 if self.tmc else 2, 1, 1), stream=stream,
            use_pdl=self.pdl,
        )

    @cute.kernel
    def kernel(self, tiled_mma: cute.TiledMma, tma_atom_a1: cute.CopyAtom, mA1: cute.Tensor,
               tma_atom_a2: cute.CopyAtom, mA2: cute.Tensor, tma_atom_b1: cute.CopyAtom, mB1: cute.Tensor,
               tma_atom_b2: cute.CopyAtom, mB2: cute.Tensor, tma_atom_o1: cute.CopyAtom, mO1: cute.Tensor,
               tma_atom_o2: cute.CopyAtom, mO2: cute.Tensor, mAct: cute.Tensor, mOut: cute.Tensor, counter: cute.Tensor,
               a_smem_layout: cute.ComposedLayout, b_smem_layout: cute.ComposedLayout,
               cluster_layout_vmnk: cute.Layout, a_smem_layout_h: cute.ComposedLayout):
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        v = bidx % 2
        pair_tile = bidx // 2
        rank = cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())
        cta_coord_vmnk = cluster_layout_vmnk.get_flat_coord(rank)
        is_leader = v == 0
        has2 = bidx < self.n_ctas2                          # this CTA (and its pair) runs phase 2
        if cutlass.const_expr(self.pdl and not self.ldlate):
            cute.arch.griddepcontrol_launch_dependents()
        self._push("pro_setup")

        @cute.struct
        class SharedStorage:
            a_mbar: cute.struct.MemRange[cutlass.Int64, self.sa * 2]
            b_mbar: cute.struct.MemRange[cutlass.Int64, self.sb * 2]
            acc_mbar: cute.struct.MemRange[cutlass.Int64, 4]
            bar_mbar: cutlass.Int64
            tmem_dealloc_mbar: cutlass.Int64
            tmem_holding: cutlass.Int32
            bar_target: cutlass.Int64
            bar_target2: cutlass.Int64
            bar_gen: cutlass.Int32
            bar_epoch: cutlass.Int32
            ep_mbar: cutlass.Int64
            stg_mbar: cutlass.Int64
            tl_ev: cute.struct.MemRange[cutlass.Int64, TL_EV]
            tl_epoch: cutlass.Int64
            stgb_mbar: cutlass.Int64

        smem = utils.SmemAllocator()
        storage = smem.allocate(SharedStorage)
        if cutlass.const_expr(self.tl):
            if tidx == 0:
                for e in cutlass.range_constexpr(TL_EV):
                    cute.arch.store(storage.tl_ev.data_ptr() + e, cutlass.Int64(0))
                self._tl(storage, 0)
                cute.arch.store(storage.tl_ev.data_ptr() + 16, cutlass.Int64(cute.arch.smid()))
                cute.arch.store(storage.tl_ev.data_ptr() + 22, cute.arch.clock64())
            cute.arch.barrier()
        h = self.h
        ring = smem.allocate(self.ring_bytes, 1024)
        sA = cute.make_tensor(cute.recast_ptr(ring, a_smem_layout.inner, dtype=cutlass.BFloat16),
                              a_smem_layout.outer)
        bring = ring + self.sa * self.a_stage
        sB = cute.make_tensor(cute.recast_ptr(bring, b_smem_layout.inner, dtype=cutlass.BFloat16),
                              b_smem_layout.outer)
        # epilogue staging inside the token ring (idle while an epilogue runs; stg2: at stage_off, sOut1 outside)
        sbase = bring + self.stage_off
        out1_ptr = smem.allocate(self.out1_bytes, 1024) if cutlass.const_expr(self.out1_sep) \
            else sbase + self.stage_bytes
        if cutlass.const_expr(self.ab):
            # rows 0..31 (A) in the A region (token-ring stages ab_oa..), rows 32..63 (B) in the B region (ab_ob..)
            abase = bring + self.ab_oa * self.b_stage
            dab = (self.ab_ob - self.ab_oa) * self.b_stage
            sStage = cute.make_tensor(cute.recast_ptr(abase, dtype=cutlass.BFloat16), cute.make_layout(
                ((32, 2), self.n_pad), stride=((self.stage_row, dab // 2), 1)))
            sStageW = cute.make_tensor(cute.recast_ptr(abase, dtype=cutlass.Int32), cute.make_layout(
                ((32, 2), self.n_pad // 2), stride=((self.stage_row // 2, dab // 4), 1)))
        else:
            sStage = cute.make_tensor(cute.recast_ptr(sbase, dtype=cutlass.BFloat16),
                                      cute.make_layout((self.rows, self.n_pad), stride=(self.stage_row, 1)))
            sStageW = cute.make_tensor(cute.recast_ptr(sbase, dtype=cutlass.Int32),
                                       cute.make_layout((self.rows, self.n_pad // 2),
                                                        stride=(self.stage_row // 2, 1)))
        sOut1 = cute.make_tensor(cute.recast_ptr(out1_ptr, dtype=cutlass.BFloat16),
                                 cute.make_layout((self.ts, h, self.n_pad // self.ts),
                                                  stride=(h, 1, self.ts * h)))
        # ab: the A and B act halves (tokens x 16 columns each) after their regions' staging rows
        hh2 = h // 2
        sOut1A = cute.make_tensor(cute.recast_ptr(bring + self.ab_oa * self.b_stage + 32 * self.stage_row * 2,
                                                  dtype=cutlass.BFloat16),
                                  cute.make_layout((self.ts, hh2, self.n_pad // self.ts),
                                                   stride=(hh2, 1, self.ts * hh2)))
        sOut1B = cute.make_tensor(cute.recast_ptr(bring + self.ab_ob * self.b_stage + 32 * self.stage_row * 2,
                                                  dtype=cutlass.BFloat16),
                                  cute.make_layout((self.ts, hh2, self.n_pad // self.ts),
                                                   stride=(hh2, 1, self.ts * hh2)))
        # ab: the weight ring as half-stages of one k-block (W2 loads)
        sAh = cute.make_tensor(cute.recast_ptr(ring, a_smem_layout_h.inner, dtype=cutlass.BFloat16),
                               a_smem_layout_h.outer)
        sOut2 = cute.make_tensor(cute.recast_ptr(bring, dtype=cutlass.BFloat16),
                                 cute.make_layout((self.ts, self.rows, self.n_pad // self.ts),
                                                  stride=(self.rows, 1, self.ts * self.rows)))

        if warp_idx == self.w_a:
            cpasync.prefetch_descriptor(tma_atom_a1)
            cpasync.prefetch_descriptor(tma_atom_a2)
        if warp_idx == self.w_b:
            cpasync.prefetch_descriptor(tma_atom_b1)
            cpasync.prefetch_descriptor(tma_atom_b2)
        if warp_idx == 0:
            cpasync.prefetch_descriptor(tma_atom_o1)
            cpasync.prefetch_descriptor(tma_atom_o2)
            with cute.arch.elect_one():
                cute.arch.mbarrier_init(storage.bar_mbar.ptr, 1)
                cute.arch.mbarrier_init(storage.ep_mbar.ptr, 1)
                cute.arch.mbarrier_init(storage.stg_mbar.ptr, 1)
                if cutlass.const_expr(self.ab):
                    cute.arch.mbarrier_init(storage.stgb_mbar.ptr, 1)
            cute.arch.mbarrier_init_fence()

        a_pipe = pipeline.PipelineTmaUmma.create(
            num_stages=self.sa,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            tx_count=self.tx_a, barrier_storage=storage.a_mbar.data_ptr(),
            cta_layout_vmnk=cluster_layout_vmnk, mcast_mode_mn=(1, 0), defer_sync=True,
        )
        a_producer, a_consumer = a_pipe.make_participants()
        # tokens multicast to both pairs (tmc): their empty barriers collect both pairs' MMA releases
        b_pipe = pipeline.PipelineTmaUmma.create(
            num_stages=self.sb,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 2 if self.tmc else 1),
            tx_count=self.tx_b, barrier_storage=storage.b_mbar.data_ptr(),
            cta_layout_vmnk=cluster_layout_vmnk, mcast_mode_mn=(0, 1) if self.tmc else (1, 0), defer_sync=True,
        )
        b_producer, b_consumer = b_pipe.make_participants()
        acc_producer, acc_consumer = pipeline.PipelineUmmaAsync.create(
            num_stages=2,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 4 * 2),
            barrier_storage=storage.acc_mbar.data_ptr(),
            cta_layout_vmnk=cluster_layout_vmnk, defer_sync=True,
        ).make_participants()
        tmem_alloc_barrier = pipeline.NamedBarrier(barrier_id=1, num_threads=32 * (self.ew + 1))
        epi_barrier = pipeline.NamedBarrier(barrier_id=2, num_threads=32 * self.ew)
        epi_barrier_b = pipeline.NamedBarrier(barrier_id=3, num_threads=32 * (self.ew - 1))   # ab: the B warps
        tmem = utils.TmemAllocator(storage.tmem_holding.ptr, barrier_for_retrieve=tmem_alloc_barrier,
                                   allocator_warp_id=0, is_two_cta=True,
                                   two_cta_tmem_dealloc_mbar_ptr=storage.tmem_dealloc_mbar.ptr)
        self._pop()
        self._push("pro_arrive")
        pipeline.pipeline_init_arrive(cluster_shape_mn=cluster_layout_vmnk, is_relaxed=True)
        self._pop()

        thr_mma = tiled_mma.get_slice(v)
        gA1 = cute.local_tile(mA1, self.mma_tiler_a, (pair_tile, 0, None), proj=(1, None, 1))
        gA2 = cute.local_tile(mA2, self.mma_tiler if self.ab else self.mma_tiler_a, (pair_tile, 0, None),
                              proj=(1, None, 1))
        gB1 = cute.local_tile(mB1, self.mma_tiler, (0, 0, None), proj=(None, 1, 1))
        gB2 = cute.local_tile(mB2, self.mma_tiler, (0, 0, None), proj=(None, 1, 1))
        tCrA = tiled_mma.make_fragment_A(sA)
        tCrB = tiled_mma.make_fragment_B(sB)
        acc_shape = tiled_mma.partition_shape_C(self.mma_tiler[:2])
        tCtAcc_fake = tiled_mma.make_fragment_C(cute.append(acc_shape, 2))
        sA_g = cute.group_modes(sA, 0, 3)
        sB_g = cute.group_modes(sB, 0, 3)
        tAsA, tAgA1 = cpasync.tma_partition(tma_atom_a1, 0, cute.make_layout(1), sA_g,
                                            cute.group_modes(thr_mma.partition_A(gA1), 0, 3))
        if cutlass.const_expr(self.ab):
            # ab: W2 k-blocks into half-stages 2 s, 2 s + 1 of weight stage s
            tAsAh, tAgA2 = cpasync.tma_partition(tma_atom_a2, 0, cute.make_layout(1), cute.group_modes(sAh, 0, 3),
                                                 cute.group_modes(thr_mma.partition_A(gA2), 0, 3))
        else:
            _, tAgA2 = cpasync.tma_partition(tma_atom_a2, 0, cute.make_layout(1), sA_g,
                                             cute.group_modes(thr_mma.partition_A(gA2), 0, 3))
        b_cta_layout = cute.make_layout(cute.size(cluster_layout_vmnk, mode=[1]) if self.tmc else 1)
        b_cta_coord = cta_coord_vmnk[1] if cutlass.const_expr(self.tmc) else 0
        b_mcast_mask = cpasync.create_tma_multicast_mask(cluster_layout_vmnk, cta_coord_vmnk, mcast_mode=1) \
            if cutlass.const_expr(self.tmc) else None
        tBsB, tBgB1 = cpasync.tma_partition(tma_atom_b1, b_cta_coord, b_cta_layout, sB_g,
                                            cute.group_modes(thr_mma.partition_B(gB1), 0, 3))
        _, tBgB2 = cpasync.tma_partition(tma_atom_b2, b_cta_coord, b_cta_layout, sB_g,
                                         cute.group_modes(thr_mma.partition_B(gB2), 0, 3))

        self._push("pro_wait")
        pipeline.pipeline_init_wait(cluster_shape_mn=cluster_layout_vmnk)
        self._pop()
        lane0 = cute.arch.lane_idx() == 0
        kbsel = (cute.arch.lane_idx() == 0) & (bidx < KB_CTAS)

        if warp_idx == self.w_a:
            # weight producer: phase-1 then phase-2 weights, back to back
            self._push("a_loop1")
            lg_old = cutlass.Int32(0)        # lgs: this CTA's arrival rank at stage lgc (lane 0's atomic)
            lg_on = cutlass.Int32(0)         # lgs: 1 = among the last lgr arrivals
            for k in cutlass.range(self.kb1a, unroll=1):
                ha = a_producer.acquire_and_advance()
                if kbsel:
                    self._kb(counter, bidx, 0, k)
                cute.copy(tma_atom_a1, tAgA1[(None, k)], tAsA[(None, ha.index)], tma_bar_ptr=ha.barrier, **self._wkw())
                if cutlass.const_expr(self.epf > 0):
                    if bidx < self.el and k + self.epf < self.kb1a:
                        cute.prefetch(tma_atom_a1, tAgA1[(None, k + self.epf)])
                if cutlass.const_expr(self.lgs):
                    if bidx >= self.el:
                        if k == self.lgc:
                            if lane0:
                                lg_old = _atom_inc_relaxed_u32(counter.iterator + LG_WORD, self.n_ctas - self.el - 1)
                        # the atomic's result is consumed 3 stages later (its round trip hides behind the issue)
                        if k == self.lgc + 3:
                            if cute.arch.shuffle_sync(lg_old, 0) >= self.n_ctas - self.el - self.lgr:
                                lg_on = cutlass.Int32(1)
                                for j in cutlass.range_constexpr(1, self.lgd + 1):
                                    if k + j < self.kb1a:
                                        cute.prefetch(tma_atom_a1, tAgA1[(None, k + j)])
                        elif lg_on == 1:
                            if k + self.lgd < self.kb1a:
                                cute.prefetch(tma_atom_a1, tAgA1[(None, k + self.lgd)])
                if cutlass.const_expr(self.ppg > 1):
                    if k % self.ppg == 0:
                        for kp in cutlass.range_constexpr(1, self.ppg):
                            if k + kp < self.kb1a:
                                cute.prefetch(tma_atom_a1, tAgA1[(None, k + kp)])
                if cutlass.const_expr(self.tl):
                    if k == 0 and lane0:
                        self._tl(storage, 1)
                if cutlass.const_expr(self.xpf > 0):
                    if k == min(self.sa, self.kb1a) - 1:
                        if bidx >= self.xpfs and bidx < self.xpfe:
                            for qp in cutlass.range(self.xpfe // 2 + bidx - self.xpfs, self.n_ctas // 2,
                                                    self.xpfe - self.xpfs, unroll=1):
                                gq = cute.local_tile(mA1, self.mma_tiler_a, (qp, 0, None), proj=(1, None, 1))
                                for vv in cutlass.range_constexpr(2):
                                    _, tq = cpasync.tma_partition(
                                        tma_atom_a1, 0, cute.make_layout(1), sA_g,
                                        cute.group_modes(tiled_mma.get_slice(vv).partition_A(gq), 0, 3))
                                    for kp in cutlass.range_constexpr(self.xpf * self.bk // self.bka):
                                        cute.prefetch(tma_atom_a1, tq[(None, kp)])
            if lane0:
                self._tl(storage, 14)
            self._pop()
            self._push("a_loop2")
            if has2:
                if cutlass.const_expr(self.pf2 > 0):
                    # keep HBM busy through phase 1's drain / epilogue / grid barrier: the ring holds sa k-blocks,
                    # the next pf2 go to L2
                    for k in cutlass.range(self.sa, min(self.kb2, self.sa + self.pf2), unroll=1):
                        cute.prefetch(tma_atom_a2, tAgA2[(None, k)])
                rot = (pair_tile * self.kb2a) // (self.n_ctas2 // 2) \
                    if cutlass.const_expr((self.flags and self.frot) or self.rot2) else 0
                lg2_old = cutlass.Int32(0)   # lg2: arrival rank at W2 stage lg2c (lane 0's atomic)
                lg2_on = cutlass.Int32(0)
                # w2f probe: stages [0, w2f) count as already on chip (never loaded)
                for k in cutlass.range(self.w2f, self.kb2a, unroll=1):
                    kk = k + rot
                    if kk >= self.kb2a:
                        kk = kk - self.kb2a
                    if cutlass.const_expr(self.w2hold > 0):
                        if k == self.sa - self.w2hold:
                            cute.arch.mbarrier_wait(storage.bar_mbar.ptr, 0)
                    if cutlass.const_expr(self.pfk > 0):
                        if k == self.sa:
                            if cutlass.const_expr(self.pfw):
                                cute.arch.mbarrier_wait(storage.bar_mbar.ptr, 0)
                            for kp in cutlass.range(self.sa, min(self.kb2a, self.sa + self.pfk), unroll=1):
                                cute.prefetch(tma_atom_a2, tAgA2[(None, kp)])
                    ha = a_producer.acquire_and_advance()
                    if kbsel:
                        self._kb(counter, bidx, 0, self.kb1a + k)
                    if cutlass.const_expr(self.ab):
                        for hh in cutlass.range_constexpr(self.bka // self.bk):
                            nh2 = self.bka // self.bk
                            cute.copy(tma_atom_a2, tAgA2[(None, self._perm2(k * nh2 + hh))],
                                      tAsAh[(None, ha.index * nh2 + hh)], tma_bar_ptr=ha.barrier, **self._wkw())
                    else:
                        cute.copy(tma_atom_a2, tAgA2[(None, kk)], tAsA[(None, ha.index)], tma_bar_ptr=ha.barrier,
                                  **self._wkw())
                    if cutlass.const_expr(self.lg2s):
                        if k == self.lg2c:
                            if lane0:
                                lg2_old = _atom_inc_relaxed_u32(counter.iterator + LG2_WORD, self.n_ctas2 - 1)
                        if k == self.lg2c + 3:
                            if cute.arch.shuffle_sync(lg2_old, 0) >= self.n_ctas2 - self.lg2r:
                                lg2_on = cutlass.Int32(1)
                                for j in cutlass.range_constexpr(1, self.lg2d + 1):
                                    if k + j < self.kb2a:
                                        cute.prefetch(tma_atom_a2, tAgA2[(None, k + j)])
                        elif lg2_on == 1:
                            if k + self.lg2d < self.kb2a:
                                cute.prefetch(tma_atom_a2, tAgA2[(None, k + self.lg2d)])
                    if cutlass.const_expr(self.ppg2 > 1):
                        if k % self.ppg2 == 0:
                            for kp in cutlass.range_constexpr(1, self.ppg2):
                                if kk + kp < self.kb2a:
                                    cute.prefetch(tma_atom_a2, tAgA2[(None, kk + kp)])
                    if cutlass.const_expr(self.pdl and self.ldlate):
                        if k == self.kb2a - 1 - self.ldoff:
                            cute.arch.griddepcontrol_launch_dependents()
                if cutlass.const_expr(not self.ab):
                    if lane0:
                        self._tl(storage, 15)
            self._pop()
            a_producer.tail()
        elif warp_idx == self.w_b:
            # token producer: x after the previous grid, act after the grid barrier
            if cutlass.const_expr(self.pdl):
                cute.arch.griddepcontrol_wait()
            if lane0:
                self._tl(storage, 2)
            c64r = cute.make_tensor(cute.recast_ptr(counter.iterator, dtype=cutlass.Int64), cute.make_layout(1))
            if cutlass.const_expr(self.fv4):
                with cute.arch.elect_one():
                    c0 = cute.arch.load(c64r.iterator, cutlass.Int64, sem="relaxed", scope="gpu")
                    cute.arch.store(storage.bar_epoch.ptr, cutlass.Int32(c0 // self.n_ctas + 1))
                    cute.arch.mbarrier_arrive(storage.ep_mbar.ptr)
                cute.arch.sync_warp()
            tgt0 = cutlass.Int64(0)
            if cutlass.const_expr(self.redbar):
                # every earlier launch's arrivals are visible (previous grid complete); this CTA has not arrived
                tgt0 = (cute.arch.load(c64r.iterator, cutlass.Int64, sem="relaxed", scope="gpu") // self.n_ctas + 1) \
                    * self.n_ctas
            cE = cutlass.Int64(0)
            cL = cutlass.Int64(0)
            if cutlass.const_expr(self.el > 0):
                cw = self.abw if self.ab else self.elw
                cE = cute.arch.load(cute.recast_ptr(counter.iterator + cw, dtype=cutlass.Int64), cutlass.Int64,
                                    sem="relaxed", scope="gpu")
                cL = cute.arch.load(cute.recast_ptr(counter.iterator + cw + 2, dtype=cutlass.Int64),
                                    cutlass.Int64, sem="relaxed", scope="gpu")
            self._push("b_loop1")
            for k in cutlass.range(self.kb1, unroll=1):
                hb = b_producer.acquire_and_advance()
                if kbsel:
                    self._kb(counter, bidx, 1, k)
                cute.copy(tma_atom_b1, tBgB1[(None, k)], tBsB[(None, hb.index)], tma_bar_ptr=hb.barrier,
                          **self._bmkw(b_mcast_mask), **self._tkw())
                if cutlass.const_expr(self.tl):
                    if k == 0 and lane0:
                        self._tl(storage, 3)
            self._pop()
            if has2 and self.flags:
                # wait for our own phase-1 publish (orders the epoch store), then per act block its two flags
                cute.arch.mbarrier_wait(storage.bar_mbar.ptr, 0)
                ep = cute.arch.load(storage.bar_epoch.ptr, cutlass.Int32)
                rot = (pair_tile * self.kb2a) // (self.n_ctas2 // 2) * (self.bka // self.bk) \
                    if cutlass.const_expr(self.frot) else 0
                lane = cute.arch.lane_idx()
                # ready masks of act blocks [0, 32), [32, 64), [64, 96): one warp-wide poll = one L2 round trip
                m0 = cutlass.Int32(0)
                m1 = cutlass.Int32(0)
                m2 = cutlass.Int32(0)
                self._push("b_loop2")
                for k in cutlass.range(self.kb2, unroll=1):
                    kk = k + rot
                    if kk >= self.kb2:
                        kk = kk - self.kb2
                    g = kk // 32
                    bit = kk - 32 * g
                    have = cutlass.Int32(0)
                    if g == 0:
                        have = (m0 >> bit) & 1
                    elif g == 1:
                        have = (m1 >> bit) & 1
                    else:
                        have = (m2 >> bit) & 1
                    while have == 0:
                        rs = []
                        for gg in cutlass.range_constexpr(3):
                            blk = lane + 32 * gg
                            ok = cutlass.Int32(0)
                            if blk < self.kb2:
                                f0 = cute.arch.load(counter.iterator + 2 + self.n_ctas + 2 * blk, cutlass.Int32,
                                                    sem="acquire" if self.facq and not self.fv4 else "relaxed",
                                                    scope="gpu")
                                f1 = cute.arch.load(counter.iterator + 2 + self.n_ctas + 2 * blk + 1, cutlass.Int32,
                                                    sem="acquire" if self.facq and not self.fv4 else "relaxed",
                                                    scope="gpu")
                                if f0 == ep and f1 == ep:
                                    ok = cutlass.Int32(1)
                            rs.append(cute.arch.vote_ballot_sync(ok == 1))
                        m0 = cutlass.Int32(rs[0])
                        m1 = cutlass.Int32(rs[1])
                        m2 = cutlass.Int32(rs[2])
                        # one acquire + proxy fence per poll round covers every block it found ready (facq: the
                        # acquire loads themselves order the act loads after the publishers' releases)
                        if cutlass.const_expr(self.fv4):
                            _fence_acquire_gpu()
                        elif cutlass.const_expr(not self.facq):
                            cute.arch.fence_acq_rel_gpu()
                        cute.arch.fence_proxy("async.global")
                        if g == 0:
                            have = (m0 >> bit) & 1
                        elif g == 1:
                            have = (m1 >> bit) & 1
                        else:
                            have = (m2 >> bit) & 1
                    hb = b_producer.acquire_and_advance()
                    cute.copy(tma_atom_b2, tBgB2[(None, kk)], tBsB[(None, hb.index)], tma_bar_ptr=hb.barrier,
                              **self._bmkw(b_mcast_mask), **self._tkw())
                self._pop()
            elif has2 and self.ab:
                self._push("grid_wait")
                el_launch = (cE + cL) // self.n_ctas
                if cutlass.const_expr(self.tl):
                    if lane0:
                        cute.arch.store(storage.tl_epoch.ptr, el_launch)
                q, h2 = self.kea, self.kb2 // 2
                tE = (el_launch + 1) * self.el
                tL = (el_launch + 1) * (self.n_ctas - self.el)
                cEA = cute.recast_ptr(counter.iterator + self.abw, dtype=cutlass.Int64)
                cLA = cute.recast_ptr(counter.iterator + self.abw + 2, dtype=cutlass.Int64)
                cEB = cute.recast_ptr(counter.iterator + self.abw + 4, dtype=cutlass.Int64)
                cLB = cute.recast_ptr(counter.iterator + self.abw + 6, dtype=cutlass.Int64)
                seen = cute.arch.load(cEA, cutlass.Int64, sem="acquire", scope="gpu")
                while seen < tE:
                    seen = cute.arch.load(cEA, cutlass.Int64, sem="acquire", scope="gpu")
                cute.arch.fence_proxy("async.global")
                if lane0:
                    self._tl(storage, 8)
                self._pop()
                self._push("b_loop2")
                for k in cutlass.range(self.kb2, unroll=1):
                    if k == self.ab_fa:
                        cute.arch.mbarrier_wait(storage.stg_mbar.ptr, 0)
                    if k == self.ab_fb:
                        cute.arch.mbarrier_wait(storage.stgb_mbar.ptr, 0)
                    if k == q:
                        s2 = cute.arch.load(cEB, cutlass.Int64, sem="acquire", scope="gpu")
                        while s2 < tE:
                            s2 = cute.arch.load(cEB, cutlass.Int64, sem="acquire", scope="gpu")
                        cute.arch.fence_proxy("async.global")
                    if k == 2 * q:
                        s3 = cute.arch.load(cLA, cutlass.Int64, sem="acquire", scope="gpu")
                        while s3 < tL:
                            s3 = cute.arch.load(cLA, cutlass.Int64, sem="acquire", scope="gpu")
                        cute.arch.fence_proxy("async.global")
                    if k == h2 + q:
                        s4 = cute.arch.load(cLB, cutlass.Int64, sem="acquire", scope="gpu")
                        while s4 < tL:
                            s4 = cute.arch.load(cLB, cutlass.Int64, sem="acquire", scope="gpu")
                        cute.arch.fence_proxy("async.global")
                    hb = b_producer.acquire_and_advance()
                    if kbsel:
                        self._kb(counter, bidx, 1, self.kb1 + k)
                    cute.copy(tma_atom_b2, tBgB2[(None, self._perm2(k))], tBsB[(None, hb.index)],
                              tma_bar_ptr=hb.barrier, **self._tkw2())
                self._pop()
            elif has2 and self.el > 0:
                self._push("grid_wait")
                if cutlass.const_expr(not self.stg2):
                    cute.arch.mbarrier_wait(storage.stg_mbar.ptr, 0)
                el_launch = (cE + cL) // self.n_ctas
                if cutlass.const_expr(self.tl):
                    if lane0:
                        cute.arch.store(storage.tl_epoch.ptr, el_launch)
                kE = self.el * self.h // self.bk
                cEp = cute.recast_ptr(counter.iterator + self.elw, dtype=cutlass.Int64)
                cLp = cute.recast_ptr(counter.iterator + self.elw + 2, dtype=cutlass.Int64)
                tE = (el_launch + 1) * self.el
                tL = (el_launch + 1) * (self.n_ctas - self.el)
                # noE probe (timing only, racy: wrong results): no wait for group E before the first act loads
                if cutlass.const_expr("noE" not in self.dbg_tokens):
                    seen = cute.arch.load(cEp, cutlass.Int64, sem="acquire", scope="gpu")
                    while seen < tE:
                        seen = cute.arch.load(cEp, cutlass.Int64, sem="acquire", scope="gpu")
                cute.arch.fence_proxy("async.global")
                if lane0:
                    self._tl(storage, 8)
                self._pop()
                self._push("b_loop2")
                for k in cutlass.range(self.kb2a * (self.bka // self.bk), unroll=1):
                    if cutlass.const_expr(self.stg2):
                        if k == self.stg_f:
                            cute.arch.mbarrier_wait(storage.stg_mbar.ptr, 0)
                    if k == kE:
                        # noL probe (timing only, racy): no wait for group L at act k-block kE
                        if cutlass.const_expr("noL" not in self.dbg_tokens):
                            seen2 = cute.arch.load(cLp, cutlass.Int64, sem="acquire", scope="gpu")
                            while seen2 < tL:
                                seen2 = cute.arch.load(cLp, cutlass.Int64, sem="acquire", scope="gpu")
                        cute.arch.fence_proxy("async.global")
                    hb = b_producer.acquire_and_advance()
                    if kbsel:
                        self._kb(counter, bidx, 1, self.kb1 + k)
                    cute.copy(tma_atom_b2, tBgB2[(None, k)], tBsB[(None, hb.index)], tma_bar_ptr=hb.barrier,
                              **self._tkw2())
                self._pop()
            elif has2:
                self._push("grid_wait")
                cute.arch.mbarrier_wait(storage.bar_mbar.ptr, 0)
                if cutlass.const_expr(self.bar64):
                    tgt = tgt0 if cutlass.const_expr(self.redbar) else cute.arch.load(storage.bar_target.ptr,
                                                                                         cutlass.Int64)
                    c64 = cute.make_tensor(cute.recast_ptr(counter.iterator + (BAR2_WORD if self.bar2 else 0),
                                                           dtype=cutlass.Int64), cute.make_layout(1))
                    seen = cute.arch.load(c64.iterator, cutlass.Int64, sem="acquire", scope="gpu")
                    while seen < tgt:
                        seen = cute.arch.load(c64.iterator, cutlass.Int64, sem="acquire", scope="gpu")
                else:
                    gen0 = cute.arch.load(storage.bar_gen.ptr, cutlass.Int32)
                    gen = cute.arch.load(counter.iterator + 1, cutlass.Int32, sem="acquire", scope="gpu")
                    while gen == gen0:
                        gen = cute.arch.load(counter.iterator + 1, cutlass.Int32, sem="acquire", scope="gpu")
                cute.arch.fence_proxy("async.global")
                if lane0:
                    self._tl(storage, 8)
                self._pop()
                self._push("b_loop2")
                rot = (pair_tile * self.kb2a) // (self.n_ctas2 // 2) * (self.bka // self.bk) \
                    if cutlass.const_expr(self.rot2) else 0
                for k in cutlass.range(self.kb2a * (self.bka // self.bk), unroll=1):
                    kk = k + rot
                    if kk >= self.kb2:
                        kk = kk - self.kb2
                    if cutlass.const_expr(self.bar2):
                        if k == self.n_ctas2 * self.h // self.bk:
                            # the act blocks of the phase-1-only CTAs: counter B
                            tgt2 = cute.arch.load(storage.bar_target2.ptr, cutlass.Int64)
                            cB = cute.recast_ptr(counter.iterator + BAR2_WORD + 2, dtype=cutlass.Int64)
                            seen2 = cute.arch.load(cB, cutlass.Int64, sem="acquire", scope="gpu")
                            while seen2 < tgt2:
                                seen2 = cute.arch.load(cB, cutlass.Int64, sem="acquire", scope="gpu")
                            cute.arch.fence_proxy("async.global")
                    hb = b_producer.acquire_and_advance()
                    if kbsel:
                        self._kb(counter, bidx, 1, self.kb1 + k)
                    cute.copy(tma_atom_b2, tBgB2[(None, kk)], tBsB[(None, hb.index)], tma_bar_ptr=hb.barrier,
                              **self._bmkw(b_mcast_mask), **self._tkw())
                self._pop()
            else:
                if cutlass.const_expr(self.hpf > 0):
                    # helper: wait for our own phase-1 epilogue (the phase switch), then prefetch W2 for the pairs
                    cute.arch.mbarrier_wait(storage.bar_mbar.ptr, 0)
                    self._push("helper_pf")
                    h_id = bidx - self.n_ctas2
                    n_help = self.n_ctas - self.n_ctas2
                    for k in cutlass.range(self.sa, min(self.kb2, self.sa + self.hpf), unroll=1):
                        for q in cutlass.range(h_id, self.n_ctas2 // 2, n_help, unroll=1):
                            gq = cute.local_tile(mA2, self.mma_tiler, (q, 0, None), proj=(1, None, 1))
                            for vv in cutlass.range_constexpr(2):
                                _, tq = cpasync.tma_partition(
                                    tma_atom_a2, 0, cute.make_layout(1), sA_g,
                                    cute.group_modes(tiled_mma.get_slice(vv).partition_A(gq), 0, 3))
                                cute.prefetch(tma_atom_a2, tq[(None, k)])
                    self._pop()
            b_producer.tail()
        elif warp_idx == self.w_mma:
            tmem.wait_for_alloc()
            tmem_ptr = tmem.retrieve_ptr(cutlass.Float32)
            tCtAcc = cute.make_tensor(tmem_ptr, tCtAcc_fake.layout)
            if is_leader:
                self._push("mma1")
                acc_empty = acc_producer.acquire_and_advance()
                acc1 = tCtAcc[(None, None, None, 0)]
                tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
                nkb = cute.size(tCrB, mode=[2])
                for k in cutlass.range(self.kb1a, unroll=1):
                    self._push("wait_a1")
                    ha = a_consumer.wait_and_advance()
                    if kbsel:
                        self._kb(counter, bidx, 2, k)
                    self._pop()
                    for hh in cutlass.range_constexpr(self.bka // self.bk):
                        self._push("wait_b1")
                        hb = b_consumer.wait_and_advance()
                        if kbsel:
                            self._kb(counter, bidx, 3, k * (self.bka // self.bk) + hh)
                        self._pop()
                        if cutlass.const_expr(self.tl and hh == 0):
                            if k == 0 and lane0:
                                self._tl(storage, 4)
                            for qq in cutlass.range_constexpr(1, 4):
                                if k == qq * self.kb1a // 4 and lane0:
                                    self._tl(storage, 16 + qq)
                        for kb in cutlass.range_constexpr(0 if self.no_mma else nkb):
                            cute.gemm(tiled_mma, acc1, tCrA[(None, None, hh * nkb + kb, ha.index)],
                                      tCrB[(None, None, kb, hb.index)], acc1)
                            tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                        hb.release()
                    ha.release()
                acc_empty.commit()
                if lane0:
                    self._tl(storage, 5)
                self._pop()
                if has2:
                    self._push("mma2")
                    acc_empty2 = acc_producer.acquire_and_advance()
                    acc2 = tCtAcc[(None, None, None, 1)]
                    tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
                    if cutlass.const_expr(self.w2f > 0):
                        # w2f probe (timing only): the first w2f weight stages "on chip": MMAs on ring stage 0
                        # without a weight wait / release; the act stream is unchanged
                        for k in cutlass.range(self.w2f, unroll=1):
                            for hh in cutlass.range_constexpr(self.bka // self.bk):
                                hb = b_consumer.wait_and_advance()
                                if cutlass.const_expr(self.tl and hh == 0):
                                    if k == 0 and lane0:
                                        self._tl(storage, 9)
                                for kb in cutlass.range_constexpr(0 if self.no_mma else nkb):
                                    cute.gemm(tiled_mma, acc2, tCrA[(None, None, hh * nkb + kb, 0)],
                                              tCrB[(None, None, kb, hb.index)], acc2)
                                    tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                                hb.release()
                    for k in cutlass.range(self.w2f, self.kb2a, unroll=1):
                        self._push("wait_a2")
                        ha = a_consumer.wait_and_advance()
                        if kbsel:
                            self._kb(counter, bidx, 2, self.kb1a + k)
                        self._pop()
                        for hh in cutlass.range_constexpr(self.bka // self.bk):
                            self._push("wait_b2")
                            hb = b_consumer.wait_and_advance()
                            if kbsel:
                                self._kb(counter, bidx, 3, self.kb1 + k * (self.bka // self.bk) + hh)
                            self._pop()
                            if cutlass.const_expr(self.tl and hh == 0):
                                if k == 0 and lane0:
                                    self._tl(storage, 9)
                                for qq in cutlass.range_constexpr(1, 3):
                                    if k == qq * self.kb2a // 3 and lane0:
                                        self._tl(storage, 19 + qq)
                            for kb in cutlass.range_constexpr(0 if self.no_mma else nkb):
                                cute.gemm(tiled_mma, acc2, tCrA[(None, None, hh * nkb + kb, ha.index)],
                                          tCrB[(None, None, kb, hb.index)], acc2)
                                tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                            hb.release()
                        ha.release()
                    acc_empty2.commit()
                    if lane0:
                        self._tl(storage, 10)
                    self._pop()
        elif warp_idx < self.ew:
            epoch = cutlass.Int32(0)
            if cutlass.const_expr(self.flags and not self.fv4):
                if tidx == 0:
                    # this launch's epoch (after the previous grid: launches never interleave on the counters)
                    if cutlass.const_expr(self.pdl):
                        cute.arch.griddepcontrol_wait()
                    epoch = cute.arch.atomic_add(counter.iterator + 2 + bidx, cutlass.Int32(1), sem="relaxed",
                                                 scope="gpu") + 1
                    cute.arch.store(storage.bar_epoch.ptr, epoch)
            tmem.allocate(self.tmem_cols)
            tmem.wait_for_alloc()
            if cutlass.const_expr(self.kbtl):
                # observers (debug kbtl, leader CTAs < KB_CTAS): epilogue warp ew-2 follows the phase-1 weight
                # stages, warp ew-1 the token stages, each with blocking waits on its ring's full barriers in ring
                # order, and stamps each stage's TMA arrival (streams 4: weights, 5: tokens) before the epilogue.
                # (Only the leader's full barriers complete in 2-CTA TMA mode.)
                if kbsel & is_leader:
                    if warp_idx == self.ew - 2:
                        for ia in cutlass.range(self.kb1a, unroll=1):
                            cute.arch.mbarrier_wait(a_pipe.sync_object_full.get_barrier(ia % self.sa),
                                                    (ia // self.sa) % 2)
                            self._kb(counter, bidx, 4, ia)
                    if warp_idx == self.ew - 1:
                        for ib in cutlass.range(self.kb1, unroll=1):
                            cute.arch.mbarrier_wait(b_pipe.sync_object_full.get_barrier(ib % self.sb),
                                                    (ib // self.sb) % 2)
                            self._kb(counter, bidx, 5, ib)
                cute.arch.sync_warp()
            tmem_ptr = tmem.retrieve_ptr(cutlass.Float32)
            tCtAcc = cute.make_tensor(tmem_ptr, tCtAcc_fake.layout)
            T = self.epi_cols
            lane = tidx % 128                                 # TMEM lane of this thread (warp % 4 sub-partition)
            part = tidx // 128                                # which of the ew // 4 warps sharing the lane
            nparts = self.ew // 4
            lane_row = lane % self.rows
            lane_half = lane // self.rows
            chunks_per_atom = (self.n_atom // 2) // T
            n_chunks = chunks_per_atom * self.n_atoms
            epi_tile = (self.rows, cute.make_layout((T, 2), stride=(1, self.n_atom // 2)))
            t2r_atom = cute.make_copy_atom(tcgen05.Ld32x32bOp(getattr(tcgen05.Repetition, f"x{T}")),
                                           cutlass.Float32)
            cAcc_epi = cute.flat_divide(cute.make_identity_tensor((self.rows, self.n_pad)), epi_tile)
            rGU = cute.make_rmem_tensor(cute.make_layout(T), cutlass.BFloat16)
            rg8 = cute.make_rmem_tensor(cute.make_layout(8), cutlass.BFloat16)
            ru8 = cute.make_rmem_tensor(cute.make_layout(8), cutlass.BFloat16)
            rgw = cute.make_rmem_tensor(cute.make_layout(4), cutlass.Int32)
            ruw = cute.make_rmem_tensor(cute.make_layout(4), cutlass.Int32)
            if cutlass.const_expr(self.ab):
                # A columns [(h / 2) b, +h / 2), B columns [INTER / 2 + (h / 2) b, +h / 2)
                gO1A = cute.local_tile(mO1, (self.ts, h // 2), (None, bidx))
                tO1As, tO1Ag = cpasync.tma_partition(tma_atom_o1, 0, cute.make_layout(1),
                                                     cute.group_modes(sOut1A, 0, 2), cute.group_modes(gO1A, 0, 2))
                gO1B = cute.local_tile(mO1, (self.ts, h // 2), (None, INTER // h + bidx))
                tO1Bs, tO1Bg = cpasync.tma_partition(tma_atom_o1, 0, cute.make_layout(1),
                                                     cute.group_modes(sOut1B, 0, 2), cute.group_modes(gO1B, 0, 2))
            else:
                gO1 = cute.local_tile(mO1, (self.ts, h), (None, bidx))
                tO1s, tO1g = cpasync.tma_partition(tma_atom_o1, 0, cute.make_layout(1),
                                                   cute.group_modes(sOut1, 0, 2), cute.group_modes(gO1, 0, 2))
            gO2 = cute.local_tile(mO2, (self.ts, self.rows), (None, bidx))
            tO2s, tO2g = cpasync.tma_partition(tma_atom_o2, 0, cute.make_layout(1),
                                               cute.group_modes(sOut2, 0, 2), cute.group_modes(gO2, 0, 2))
            for ph in cutlass.range_constexpr(2):
                acc = tCtAcc[(None, None, None, ph)]
                acc_l = acc.layout
                tAcc = cute.make_tensor(acc.iterator, cute.make_layout(
                    (acc_l.shape[0][0], (acc_l.shape[0][1], acc_l.shape[2])),
                    stride=(acc_l.stride[0][0], (acc_l.stride[0][1], acc_l.stride[2]))))
                tAcc_epi = cute.flat_divide(tAcc, epi_tile)
                tiled_t2r = tcgen05.make_tmem_copy(t2r_atom, tAcc_epi[(None, None, 0, 0)])
                thr_t2r = tiled_t2r.get_slice(lane)
                tTR_tAcc = thr_t2r.partition_S(tAcc_epi)
                tTR_cAcc = thr_t2r.partition_D(cAcc_epi)
                tTR_rAcc = cute.make_rmem_tensor(tTR_cAcc[(None, None, None, 0, 0)].shape, cutlass.Float32)
                if ph == 0 or has2:
                    self._push("acc_wait")
                    acc_consumer.wait_and_advance()
                    if tidx == 0:
                        self._tl(storage, 6 if ph == 0 else 11)
                    self._pop()
                    self._push("epilogue")
                    # 1. TMEM -> registers -> SMEM (bf16)
                    self._push("t2s")
                    for c in cutlass.range(part, n_chunks, nparts, unroll=1):
                        cute.copy(tiled_t2r, tTR_tAcc[(None, None, None, 0, c)], tTR_rAcc)
                        atom = c // chunks_per_atom
                        cw = c % chunks_per_atom
                        t0 = atom * self.n_atom + lane_half * (self.n_atom // 2) + cw * T
                        if cutlass.const_expr(ph == 0):
                            rGU.store(tTR_rAcc.load().to(cutlass.BFloat16))
                            cute.autovec_copy(rGU, cute.local_tile(sStage[(lane_row, None)], (T,), (t0 // T,)))
                        elif cutlass.const_expr(self.directout):
                            for element in cutlass.range_constexpr(T):
                                token = t0 + element
                                if token < self.n_tok:
                                    mOut[(token, bidx * self.rows + lane_row)] = tTR_rAcc[element].to(cutlass.BFloat16)
                        else:
                            for i in cutlass.range_constexpr(T):
                                sOut2[(t0 % self.ts + i, lane_row, t0 // self.ts)] = \
                                    tTR_rAcc[i].to(cutlass.BFloat16)
                    self._pop()
                    if cutlass.const_expr(ph == 1 and self.directout):
                        epi_barrier.arrive_and_wait()
                    elif cutlass.const_expr(ph == 0 and self.ab):
                        self._push("bar_a")
                        epi_barrier.arrive_and_wait()
                        self._pop()
                        # 2a. SiTU of the A columns (rows: gate 0..15, up 16..31) on all ew warps
                        self._push("situ")
                        ja = tidx % (h // 2)
                        for grp in cutlass.range(tidx // (h // 2), self.n_pad // 8, self.ew * 32 // (h // 2), unroll=1):
                            cute.autovec_copy(cute.local_tile(sStageW[(ja, None)], (4,), (grp,)), rgw)
                            cute.autovec_copy(cute.local_tile(sStageW[(h // 2 + ja, None)], (4,), (grp,)), ruw)
                            for i in cutlass.range_constexpr(4):
                                w = _situ_x2(rgw[i], ruw[i])
                                t = grp * 8 + 2 * i
                                sOut1A[(t % self.ts, ja, t // self.ts)] = _bf16_lo(w)
                                sOut1A[((t + 1) % self.ts, ja, (t + 1) // self.ts)] = _bf16_hi(w)
                        self._pop()
                        cute.arch.fence_proxy("async.shared", space="cta")
                        epi_barrier.arrive_and_wait()
                        if warp_idx == self.ew - 1:
                            # 3a. A: store + publish (E_A / L_A) while warps 0 .. ew-2 compute B
                            self._push("store_a")
                            if tidx % 32 == 0:
                                for bx in cutlass.range_constexpr(self.n_pad // self.ts):
                                    if bx * self.ts < self.n_tok:
                                        cute.copy(tma_atom_o1, tO1As[(None, bx)], tO1Ag[(None, bx)])
                                cute.arch.cp_async_bulk_commit_group()
                                cute.arch.cp_async_bulk_wait_group(0, read=True)
                                cute.arch.mbarrier_arrive(storage.stg_mbar.ptr)
                                cute.arch.cp_async_bulk_wait_group(0, read=False)
                                cute.arch.fence_proxy("async.global")
                                cGA = cute.recast_ptr(counter.iterator + self.abw + (0 if bidx < self.el else 2),
                                                      dtype=cutlass.Int64)
                                oldg = cute.arch.atomic_add(cGA, cutlass.Int64(1), sem="release", scope="gpu")
                                if cutlass.const_expr(self.tl):
                                    gsz = cutlass.Int64(self.el) if bidx < self.el else cutlass.Int64(self.n_ctas - self.el)
                                    cute.arch.store(storage.tl_epoch.ptr, oldg // gsz)
                                    self._tl(storage, 7)
                            self._pop()
                        else:
                            # 2b. SiTU of the B columns (rows: gate 32..47, up 48..63) on warps 0 .. ew-2
                            self._push("situ_b")
                            jb = tidx % (h // 2)
                            for grp in cutlass.range(tidx // (h // 2), self.n_pad // 8, (self.ew - 1) * 32 // (h // 2), unroll=1):
                                cute.autovec_copy(cute.local_tile(sStageW[(h + jb, None)], (4,), (grp,)), rgw)
                                cute.autovec_copy(cute.local_tile(sStageW[(h + h // 2 + jb, None)], (4,), (grp,)), ruw)
                                for i in cutlass.range_constexpr(4):
                                    w = _situ_x2(rgw[i], ruw[i])
                                    t = grp * 8 + 2 * i
                                    sOut1B[(t % self.ts, jb, t // self.ts)] = _bf16_lo(w)
                                    sOut1B[((t + 1) % self.ts, jb, (t + 1) // self.ts)] = _bf16_hi(w)
                            cute.arch.fence_proxy("async.shared", space="cta")
                            epi_barrier_b.arrive_and_wait()
                            self._pop()
                            self._push("store_b")
                            if tidx == 0:
                                for bx in cutlass.range_constexpr(self.n_pad // self.ts):
                                    if bx * self.ts < self.n_tok:
                                        cute.copy(tma_atom_o1, tO1Bs[(None, bx)], tO1Bg[(None, bx)])
                                cute.arch.cp_async_bulk_commit_group()
                                cute.arch.cp_async_bulk_wait_group(0, read=True)
                                cute.arch.mbarrier_arrive(storage.stgb_mbar.ptr)
                                cute.arch.cp_async_bulk_wait_group(0, read=False)
                                cute.arch.fence_proxy("async.global")
                                cGB = cute.recast_ptr(counter.iterator + self.abw + (4 if bidx < self.el else 6),
                                                      dtype=cutlass.Int64)
                                cute.arch.atomic_add(cGB, cutlass.Int64(1), sem="release", scope="gpu")
                                cute.arch.mbarrier_arrive(storage.bar_mbar.ptr)
                                self._tl(storage, 15)      # ab: B published (replaces w2_last_issue)
                            self._pop()
                        epi_barrier.arrive_and_wait()
                    else:
                        if cutlass.const_expr(ph == 0):
                            self._push("bar_a")
                            epi_barrier.arrive_and_wait()
                            self._pop()
                            self._push("situ")
                            # 2. SiTU: thread -> (act column ja, every (ew*32/h)-th group of 8 tokens)
                            ja = tidx % h
                            qa = tidx // h
                            col = bidx * h + ja
                            for grp in cutlass.range(qa, 0 if self.nositu else self.n_pad // 8, self.ew * 32 // h,
                                                     unroll=1):
                                if cutlass.const_expr(self.px2 and not self.direct):
                                    cute.autovec_copy(cute.local_tile(sStageW[(ja, None)], (4,), (grp,)), rgw)
                                    cute.autovec_copy(cute.local_tile(sStageW[(h + ja, None)], (4,), (grp,)), ruw)
                                    for i in cutlass.range_constexpr(4):
                                        w = _situ_x2(rgw[i], ruw[i])
                                        t = grp * 8 + 2 * i
                                        sOut1[(t % self.ts, ja, t // self.ts)] = _bf16_lo(w)
                                        sOut1[((t + 1) % self.ts, ja, (t + 1) // self.ts)] = _bf16_hi(w)
                                else:
                                    cute.autovec_copy(cute.local_tile(sStage[(ja, None)], (8,), (grp,)), rg8)
                                    cute.autovec_copy(cute.local_tile(sStage[(h + ja, None)], (8,), (grp,)), ru8)
                                    for i in cutlass.range_constexpr(8):
                                        t = grp * 8 + i
                                        if cutlass.const_expr(self.direct):
                                            if t < self.n_tok:
                                                mAct[(t, col)] = _situ_bf16x8(rg8, ru8, i)
                                        else:
                                            sOut1[(t % self.ts, ja, t // self.ts)] = _situ_bf16x8(rg8, ru8, i)
                            self._pop()
                        # 3. act: publish the direct stores; out (and act without `direct`): TMA stores
                        self._push("bar_b")
                        if cutlass.const_expr(not (self.direct and ph == 0)):
                            cute.arch.fence_proxy("async.shared", space="cta")
                        epi_barrier.arrive_and_wait()
                        self._pop()
                        self._push("store")
                        if tidx == 0:
                            if cutlass.const_expr(ph == 0 and self.out1_sep):
                                # stg2: SiTU has read sStage (barrier above), sOut1 is outside the token ring
                                cute.arch.mbarrier_arrive(storage.stg_mbar.ptr)
                            if cutlass.const_expr(not (self.direct and ph == 0)):
                                for bx in cutlass.range_constexpr(self.n_pad // self.ts):
                                    if bx * self.ts < self.n_tok:
                                        if cutlass.const_expr(ph == 0):
                                            cute.copy(tma_atom_o1, tO1s[(None, bx)], tO1g[(None, bx)], **self._akw())
                                        else:
                                            cute.copy(tma_atom_o2, tO2s[(None, bx)], tO2g[(None, bx)],
                                                      **self._okw())
                                cute.arch.cp_async_bulk_commit_group()
                                # act must be globally complete before the barrier; out only has to leave SMEM (the
                                # grid's completion flushes it)
                                self._push("st_wait")
                                if cutlass.const_expr(ph == 0 and self.el > 0 and not self.out1_sep):
                                    # el: the staging (token ring) is free once the act store has read it
                                    cute.arch.cp_async_bulk_wait_group(0, read=True)
                                    cute.arch.mbarrier_arrive(storage.stg_mbar.ptr)
                                cute.arch.cp_async_bulk_wait_group(0, read=ph == 1 and self.rd2)
                                self._pop()
                                if cutlass.const_expr(ph == 1):
                                    self._tl(storage, 12)
                            if cutlass.const_expr(ph == 0):
                                # publish act: (generic stores: CTA barrier above + gpu fence | TMA stores complete +
                                # proxy fence) -> release arrive on the grid counter
                                self._push("st_fence")
                                if cutlass.const_expr(self.direct):
                                    cute.arch.fence_acq_rel_gpu()
                                else:
                                    cute.arch.fence_proxy("async.global")
                                self._pop()
                                self._push("st_atom")
                                if cutlass.const_expr(self.fv4):
                                    cute.arch.mbarrier_wait(storage.ep_mbar.ptr, 0)
                                    ep4 = cute.arch.load(storage.bar_epoch.ptr, cutlass.Int32)
                                    cute.arch.store(counter.iterator + 2 + self.n_ctas + bidx, ep4, sem="release",
                                                    scope="gpu")
                                    c64p = cute.make_tensor(cute.recast_ptr(counter.iterator, dtype=cutlass.Int64),
                                                            cute.make_layout(1))
                                    cute.arch.red(c64p.iterator, cutlass.Int64(1), op="add", dtype="u64", sem="relaxed",
                                                  scope="gpu")
                                elif cutlass.const_expr(self.flags):
                                    cute.arch.store(counter.iterator + 2 + self.n_ctas + bidx, epoch, sem="release",
                                                    scope="gpu")
                                elif cutlass.const_expr(self.bar64 and self.redbar):
                                    c64 = cute.make_tensor(cute.recast_ptr(counter.iterator, dtype=cutlass.Int64),
                                                           cute.make_layout(1))
                                    cute.arch.red(c64.iterator, cutlass.Int64(1), op="add", dtype="u64", sem="release",
                                                  scope="gpu")
                                elif cutlass.const_expr(self.el > 0):
                                    cG = cute.recast_ptr(counter.iterator + self.elw + (0 if bidx < self.el else 2),
                                                         dtype=cutlass.Int64)
                                    oldg = cute.arch.atomic_add(cG, cutlass.Int64(1), sem="release", scope="gpu")
                                    if cutlass.const_expr(self.tl):
                                        gsz = cutlass.Int64(self.el) if bidx < self.el else cutlass.Int64(
                                            self.n_ctas - self.el)
                                        cute.arch.store(storage.tl_epoch.ptr, oldg // gsz)
                                        self._tl(storage, 7)
                                elif cutlass.const_expr(self.bar64 and self.bar2):
                                    if has2:
                                        cA = cute.recast_ptr(counter.iterator + BAR2_WORD, dtype=cutlass.Int64)
                                        old64 = cute.arch.atomic_add(cA, cutlass.Int64(1), sem="release", scope="gpu")
                                        nl = old64 // self.n_ctas2 + 1
                                        cute.arch.store(storage.bar_target.ptr, nl * self.n_ctas2)
                                        cute.arch.store(storage.bar_target2.ptr, nl * (self.n_ctas - self.n_ctas2))
                                        if cutlass.const_expr(self.tl):
                                            cute.arch.store(storage.tl_epoch.ptr, nl - 1)
                                            self._tl(storage, 7)
                                    else:
                                        cB = cute.recast_ptr(counter.iterator + BAR2_WORD + 2, dtype=cutlass.Int64)
                                        oldb = cute.arch.atomic_add(cB, cutlass.Int64(1), sem="release", scope="gpu")
                                        if cutlass.const_expr(self.tl):
                                            cute.arch.store(storage.tl_epoch.ptr,
                                                            oldb // (self.n_ctas - self.n_ctas2))
                                            self._tl(storage, 7)
                                elif cutlass.const_expr(self.bar64):
                                    c64 = cute.make_tensor(cute.recast_ptr(counter.iterator, dtype=cutlass.Int64),
                                                           cute.make_layout(1))
                                    old64 = cute.arch.atomic_add(c64.iterator, cutlass.Int64(1),
                                                                 sem="relaxed" if self.relpub else "release",
                                                                 scope="gpu")
                                    cute.arch.store(storage.bar_target.ptr,
                                                    (old64 // self.n_ctas + 1) * self.n_ctas)
                                    if cutlass.const_expr(self.tl):
                                        cute.arch.store(storage.tl_epoch.ptr, old64 // self.n_ctas)
                                        self._tl(storage, 7)
                                else:
                                    gen0 = cute.arch.load(counter.iterator + 1, cutlass.Int32, sem="relaxed",
                                                          scope="gpu")
                                    cute.arch.store(storage.bar_gen.ptr, gen0)
                                    old = cute.arch.atomic_add(counter.iterator, cutlass.Int32(1), sem="acq_rel",
                                                               scope="gpu")
                                    if old == self.n_ctas - 1:
                                        cute.arch.store(counter.iterator, cutlass.Int32(0), sem="relaxed",
                                                        scope="gpu")
                                        cute.arch.atomic_add(counter.iterator + 1, cutlass.Int32(1), sem="release",
                                                             scope="gpu")
                                self._pop()
                                cute.arch.mbarrier_arrive(storage.bar_mbar.ptr)
                        self._pop()
                        # staging reuse: everyone waits for the stores (SMEM reads) before the next phase writes
                        epi_barrier.arrive_and_wait()
                    self._pop()
            tmem.relinquish_alloc_permit()
            tmem.free(tmem_ptr)
        if cutlass.const_expr(self.tl):
            # after every warp's last event: stamp the CTA end, copy the events to this launch's slot
            cute.arch.barrier()
            if tidx == 0:
                self._tl(storage, 13)
                cute.arch.store(storage.tl_ev.data_ptr() + 23, cute.arch.clock64())
                ep = cute.arch.load(storage.tl_epoch.ptr, cutlass.Int64)
                tl_base = cute.recast_ptr(counter.iterator + TL_BASE, dtype=cutlass.Int64) \
                    + ((ep % TL_SLOTS) * 148 + bidx) * TL_EV
                for e in cutlass.range_constexpr(TL_EV):
                    cute.arch.store(tl_base + e, cute.arch.load(storage.tl_ev.data_ptr() + e, cutlass.Int64))


class FusedNSplit:
    """      phase 1: 33 clusters x 256 rows of [gate | up] (CTA rows = gate rows [64 b, +64) then up rows [64 b, +64),
               b = 2 c + v) -> SiTU -> act[tokens of pair n, 64 b : 64 b + 64]
      grid barrier (64-bit counter, as FusedMLP2)
      phase 2: 28 clusters (CTAs 0 .. 111) x 256 rows of w_down -> out[tokens of pair n, 128 b : 128 b + 128]

    Co-residency and barrier semantics as FusedMLP (132 CTAs, 1 per SM; no concurrent kernel on another stream).

    """

    def __init__(self, n_tok: int, sa: int = 0, sb: int = 0, pdl: bool = True, ew: int = 8, rd2: bool = True,
                 wpol: str = "", tpol: str = "", pfa: int = 0, pf2: int = 0, amc: bool = True, dact: bool = False,
                 debug: str = "", wk2: bool = False, redbar: bool = False, w2hold: int = 0, xpf: int = 0,
                 xpfe: int = 20):
        self.n_tok, self.pdl, self.ew = n_tok, pdl, ew
        # ldlate / ldoff / xpf / xpfe / tline: as FusedMLP2 (the early clusters are the 5 that start on the SMs of
        # the previous launch's phase-1-only clusters, CTAs [0, 20))
        self.ldlate = "ldlate" in debug
        self.bar2 = "bar2" in debug.split()
        self.el = 0
        for tok in debug.split():
            if re.fullmatch(r"el\d+", tok):
                self.el = int(tok[2:])
        self.elw = EL_WORD + 4 * ((self.el // 2) % EL_SLOTS)
        self.epf = 0
        for tok in debug.split():
            if re.fullmatch(r"epf\d+", tok):
                self.epf = int(tok[3:])
        self.ldoff = 0
        for tok in debug.split():
            if tok.startswith("ldoff"):
                self.ldoff = int(tok[5:])
        self.xpf, self.xpfe = xpf, xpfe
        self.ppg, self.ppg2 = 1, 1
        for tok in debug.split():
            if re.fullmatch(r"pp\d+", tok):
                self.ppg = int(tok[2:])
            if re.fullmatch(r"ppb\d+", tok):
                self.ppg2 = int(tok[3:])
        self.tl = "tline" in debug
        self.directout = "directout" in debug.split()
        self.kbtl = "kbtl" in debug
        # dact: phase-1 accumulator staged token-major, SiTU thread = (token, 8 act columns), act written with
        # 16-byte st.global and published by bar.sync -> fence.acq_rel.gpu -> release atomic (no TMA store wait)
        self.dact = dact
        self.rot2 = "rot2" in debug     # phase-2 K order rotated per tile (spreads act / W2 requests)
        self.amc = amc            # weights multicast to the n-neighbour (else each CTA loads its 128 rows; L2 dedups)
        self.rd2 = rd2
        # L2 prefetch of weight k-blocks: phase 1 keeps `pfa` blocks requested beyond the ring; at the phase switch
        # the next `pf2` W2 blocks beyond the ring are requested (multicast halves the HBM bytes in flight per SM)
        self.pfa, self.pf2 = pfa, pf2
        assert wpol in ("", "first")                # weights: never a retention policy
        self.wpol, self.tpol = wpol, tpol
        self.iket = "iket" in debug
        self.actlast = "actlast" in debug
        self.no_mma = "no_mma" in debug       # timing only: skip the MMAs (rings, waits, epilogues unchanged)
        # timing only (wrong results / racy): skip the SiTU loop; publish act with a relaxed atomic (no MEMBAR)
        self.nositu, self.relpub = "nositu" in debug, "relpub" in debug
        self.px2 = SITU_X2[0]
        self.m_inst = 256
        self.n_pad = (n_tok + 31) // 32 * 32
        self.nh = self.n_pad // 2                          # tokens per pair (MMA N, one atom)
        assert self.nh <= 256
        self.n_ctas = 4 * (GU_ROWS // 256)                 # 132
        self.n_ctas2 = 4 * (HIDDEN // 256)                 # 112
        self.kb1, self.kb2 = HIDDEN // BK, INTER // BK
        self.mma_tiler = (self.m_inst, self.nh, BK)
        self.wk2 = wk2
        assert not (wk2 and (pfa or pf2 or "rot2" in debug))
        self.redbar = redbar
        self.w2hold = w2hold
        self.bka = 2 * BK if wk2 else BK
        self.kb1a, self.kb2a = HIDDEN // self.bka, INTER // self.bka
        self.mma_tiler_a = (self.m_inst, self.nh, self.bka)
        self.acc_alloc = max(32, 1 << (self.nh - 1).bit_length())
        self.tmem_cols = 2 * self.acc_alloc
        assert self.tmem_cols <= 512
        self.epi_cols = 32 if self.nh % 32 == 0 else 16
        self.stage_row = self.nh + 8
        self.stage_bytes = 128 * self.stage_row * 2
        self.tstage_row = 128 + 8                          # token-major staging (dact): 128 rows + 16 B pad
        self.out1_bytes = self.nh * 64 * 2
        self.out2_bytes = self.nh * 128 * 2
        self.a_stage = 128 * self.bka * 2
        self.b_stage = (self.nh // 2) * BK * 2
        budget = SMEM_LIMIT - SMEM_RES[0]
        tsa, tsb = NSPLIT_STAGES[min(NSPLIT_STAGES, key=lambda n: abs(n - self.n_pad))]
        self.sb = sb or tsb
        # the epilogue staging lives in the token ring: it bounds the ring from below
        need = max(self.nh * self.tstage_row * 2 if dact else self.stage_bytes + self.out1_bytes, self.out2_bytes)
        while self.sb * self.b_stage < need:
            self.sb += 1
        self.sa = min(sa or 32, (budget - self.sb * self.b_stage) // self.a_stage)
        self.ring_bytes = self.sa * self.a_stage + self.sb * self.b_stage
        assert self.sa >= 2 and self.ring_bytes <= budget, (self.sa, self.sb)
        self.w_mma, self.w_a, self.w_b = ew, ew + 1, ew + 2
        self.threads = 32 * (ew + 3)
        if self.el:
            assert not (redbar or self.bar2 or dact or self.rot2)
            assert self.el % 4 == 0 and 0 < self.el < self.n_ctas2
        self.ab = "ab" in debug.split()
        self.abv = "abv" in debug.split()
        self.dbg_tokens = tuple(debug.split())
        self.abw = AB_WORD + 8 * ((self.el // 2) % AB_SLOTS)
        self.kea = self.el // 4                    # phase-2 k-blocks of E's A (and B) columns
        # ab staging: A (gate / up A rows + sOut1A) at the token ring's start, B at its end (1024-aligned), so the
        # first phase-2 act loads (ring stages clear of B) need only the A half's staging to be free (stg_mbar);
        # loads from phase-2 k-block ab_fb on (the first ring stage overlapping B) wait for B's (stgb_mbar)
        self.ab_sa = 64 * self.stage_row * 2 + self.nh * 64
        self.ab_rb = (self.sb * self.b_stage - self.ab_sa) // 1024 * 1024
        self.ab_fb = 0
        s0 = self.kb1 % self.sb
        for j in range(self.sb):
            if ((s0 + j) % self.sb + 1) * self.b_stage > self.ab_rb:
                self.ab_fb = j
                break
        if self.ab:
            assert self.el > 0 and not (wk2 or pf2 or pfa or w2hold)
            assert self.ab_rb >= self.ab_sa, (self.ab_rb, self.ab_sa)

    @cute.jit
    def _perm2(self, k):
        q, h2 = self.kea, self.kb2 // 2
        kk = k
        if k >= q:
            kk = k - q
            if k < 2 * q:
                kk = k - q + h2
            elif k >= h2 + q:
                kk = k
        return kk

    def _wkw(self):
        return {"cache_policy": cutlass.Int64(L2_POLICY[self.wpol])} if self.wpol else {}

    def _amkw(self, mask):
        return {"mcast_mask": mask} if self.amc else {}

    def _akw(self):
        # act stores: L2 policy (dbg "actlast": EVICT_LAST so the phase-2 re-reads hit)
        return {"cache_policy": cutlass.Int64(L2_POLICY["last"])} if self.actlast else {}

    def _tkw(self):
        return {"cache_policy": cutlass.Int64(L2_POLICY[self.tpol])} if self.tpol else {}

    def _okw(self):
        for tok in self.dbg_tokens:
            if tok.startswith("opol"):
                return {"cache_policy": cutlass.Int64(L2_POLICY[tok[4:]])}
        return {}

    def _tkw2(self):
        for tok in self.dbg_tokens:
            if tok.startswith("apol"):
                return {"cache_policy": cutlass.Int64(L2_POLICY[tok[4:]])}
        return self._tkw()

    def _tl(self, storage, e):
        if self.tl:
            cute.arch.store(storage.tl_ev.data_ptr() + e, cute.arch.globaltimer())

    def _kb(self, counter, bidx, stream: int, k):
        """debug kbtl: clock64 of (CTA bidx < KB_CTAS, stream, k-block index k) to the counter buffer (callers
        guard with kbsel = lane 0 of a CTA of cluster 0)."""
        if self.kbtl:
            base = cute.recast_ptr(counter.iterator + KB_BASE, dtype=cutlass.Int64)
            cute.arch.store(base + (bidx * KB_STREAMS + stream) * KB_N + k, cute.arch.clock64())

    def _push(self, name):
        if self.iket:
            iket.range_push(name)

    def _pop(self):
        if self.iket:
            iket.range_pop()

    @cute.jit
    def __call__(self, w1: cute.Tensor, x: cute.Tensor, w2: cute.Tensor, act: cute.Tensor, out: cute.Tensor,
                 counter: cute.Tensor, stream):
        K1 = HIDDEN
        if cutlass.const_expr(self.ab or self.abv):
            # rows of block b: (32 r, gate | up, A | B) -> W1 row gu * INTER + ab * INTER / 2 + 32 b + r
            # (debug "abv": this view with the default epilogue: timing only, wrong results)
            mA1 = cute.make_tensor(w1.iterator, cute.make_layout(
                ((32, 2, 2, INTER // 64), K1), stride=((K1, INTER * K1, (INTER // 2) * K1, 32 * K1), 1)))
        else:
            mA1 = cute.make_tensor(
                w1.iterator, cute.make_layout(((64, 2, INTER // 64), K1), stride=((K1, INTER * K1, 64 * K1), 1)))
        op = tcgen05.MmaF16BF16Op(
            cutlass.BFloat16, cutlass.Float32, (self.m_inst, self.nh, 16), tcgen05.CtaGroup.TWO,
            tcgen05.OperandSource.SMEM, tcgen05.OperandMajorMode.K, tcgen05.OperandMajorMode.K,
        )
        tiled_mma = cute.make_tiled_mma(op)
        # (V, M, N, L) = (2, 1, 2, 1): cluster rank = v + 2 n
        cluster_layout_vmnk = cute.make_layout(((2,), 1, 2, 1), stride=((1,), 0, 2, 0))
        a_smem_layout = sm100_utils.make_smem_layout_a(tiled_mma, self.mma_tiler_a, cutlass.BFloat16, self.sa)
        b_smem_layout = sm100_utils.make_smem_layout_b(tiled_mma, self.mma_tiler, cutlass.BFloat16, self.sb)
        a_one = cute.select(a_smem_layout, mode=[0, 1, 2])
        b_one = cute.select(b_smem_layout, mode=[0, 1, 2])
        mc = cpasync.CopyBulkTensorTileG2SMulticastOp(tcgen05.CtaGroup.TWO)
        g2s = cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.TWO)
        pair_vmnk = cute.tiled_divide(cute.make_layout((2, 1, 1)), (tiled_mma.thr_id.shape,))
        a_op, a_shape = (mc, cluster_layout_vmnk.shape) if self.amc else (g2s, pair_vmnk.shape)
        tma_atom_a1, tma_a1 = cute.nvgpu.make_tiled_tma_atom_A(a_op, mA1, a_one, self.mma_tiler_a, tiled_mma, a_shape)
        tma_atom_a2, tma_a2 = cute.nvgpu.make_tiled_tma_atom_A(a_op, w2, a_one, self.mma_tiler_a, tiled_mma, a_shape)
        tma_atom_b1, tma_b1 = cute.nvgpu.make_tiled_tma_atom_B(g2s, x, b_one, self.mma_tiler, tiled_mma,
                                                               cluster_layout_vmnk.shape)
        tma_atom_b2, tma_b2 = cute.nvgpu.make_tiled_tma_atom_B(g2s, act, b_one, self.mma_tiler, tiled_mma,
                                                               cluster_layout_vmnk.shape)
        self.tx_a = cute.size_in_bytes(cutlass.BFloat16, a_one) * 2
        self.tx_b = cute.size_in_bytes(cutlass.BFloat16, b_one) * 2
        s2g = cpasync.CopyBulkTensorTileS2GOp()
        oc = 32 if self.ab else 64                 # act store box: ab stores the A and B halves separately
        tma_atom_o1, tma_o1 = cpasync.make_tiled_tma_atom(
            s2g, act, cute.make_layout((self.nh, oc), stride=(oc, 1)), (self.nh, oc))
        tma_atom_o2, tma_o2 = cpasync.make_tiled_tma_atom(
            s2g, out, cute.make_layout((self.nh, 128), stride=(128, 1)), (self.nh, 128))
        self.kernel(tiled_mma, tma_atom_a1, tma_a1, tma_atom_a2, tma_a2, tma_atom_b1, tma_b1, tma_atom_b2, tma_b2,
                    tma_atom_o1, tma_o1, tma_atom_o2, tma_o2, act, out, counter, a_smem_layout, b_smem_layout,
                    cluster_layout_vmnk).launch(
            grid=(self.n_ctas, 1, 1), block=(self.threads, 1, 1), cluster=(4, 1, 1), stream=stream,
            use_pdl=self.pdl,
        )

    @cute.kernel
    def kernel(self, tiled_mma: cute.TiledMma, tma_atom_a1: cute.CopyAtom, mA1: cute.Tensor,
               tma_atom_a2: cute.CopyAtom, mA2: cute.Tensor, tma_atom_b1: cute.CopyAtom, mB1: cute.Tensor,
               tma_atom_b2: cute.CopyAtom, mB2: cute.Tensor, tma_atom_o1: cute.CopyAtom, mO1: cute.Tensor,
               tma_atom_o2: cute.CopyAtom, mO2: cute.Tensor, mAct: cute.Tensor, mOut: cute.Tensor, counter: cute.Tensor,
               a_smem_layout: cute.ComposedLayout, b_smem_layout: cute.ComposedLayout,
               cluster_layout_vmnk: cute.Layout):
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        rank = cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())
        cta_coord_vmnk = cluster_layout_vmnk.get_flat_coord(rank)
        v = rank % 2
        nhalf = rank // 2
        tile = bidx // 4
        is_leader = v == 0
        has2 = bidx < self.n_ctas2
        if cutlass.const_expr(self.pdl and not self.ldlate):
            cute.arch.griddepcontrol_launch_dependents()

        @cute.struct
        class SharedStorage:
            a_mbar: cute.struct.MemRange[cutlass.Int64, self.sa * 2]
            b_mbar: cute.struct.MemRange[cutlass.Int64, self.sb * 2]
            acc_mbar: cute.struct.MemRange[cutlass.Int64, 4]
            bar_mbar: cutlass.Int64
            stg_mbar: cutlass.Int64
            tmem_dealloc_mbar: cutlass.Int64
            bar_target: cutlass.Int64
            bar_target2: cutlass.Int64
            tmem_holding: cutlass.Int32
            tl_ev: cute.struct.MemRange[cutlass.Int64, TL_EV]
            tl_epoch: cutlass.Int64
            stgb_mbar: cutlass.Int64

        smem = utils.SmemAllocator()
        storage = smem.allocate(SharedStorage)
        if cutlass.const_expr(self.tl):
            if tidx == 0:
                for e in cutlass.range_constexpr(TL_EV):
                    cute.arch.store(storage.tl_ev.data_ptr() + e, cutlass.Int64(0))
                self._tl(storage, 0)
                cute.arch.store(storage.tl_ev.data_ptr() + 16, cutlass.Int64(cute.arch.smid()))
                cute.arch.store(storage.tl_ev.data_ptr() + 22, cute.arch.clock64())
            cute.arch.barrier()
        ring = smem.allocate(self.ring_bytes, 1024)
        sA = cute.make_tensor(cute.recast_ptr(ring, a_smem_layout.inner, dtype=cutlass.BFloat16),
                              a_smem_layout.outer)
        bring = ring + self.sa * self.a_stage
        sB = cute.make_tensor(cute.recast_ptr(bring, b_smem_layout.inner, dtype=cutlass.BFloat16),
                              b_smem_layout.outer)
        # epilogue staging inside the token ring (idle while an epilogue runs)
        if cutlass.const_expr(self.ab):
            # rows 0..63 (A) at the ring's start, rows 64..127 (B) at ab_rb
            sStage = cute.make_tensor(cute.recast_ptr(bring, dtype=cutlass.BFloat16), cute.make_layout(
                ((64, 2), self.nh), stride=((self.stage_row, self.ab_rb // 2), 1)))
            sStageW = cute.make_tensor(cute.recast_ptr(bring, dtype=cutlass.Int32), cute.make_layout(
                ((64, 2), self.nh // 2), stride=((self.stage_row // 2, self.ab_rb // 4), 1)))
        else:
            sStage = cute.make_tensor(cute.recast_ptr(bring, dtype=cutlass.BFloat16),
                                      cute.make_layout((128, self.nh), stride=(self.stage_row, 1)))
            sStageW = cute.make_tensor(cute.recast_ptr(bring, dtype=cutlass.Int32),
                                       cute.make_layout((128, self.nh // 2), stride=(self.stage_row // 2, 1)))
        sStageT = cute.make_tensor(cute.recast_ptr(bring, dtype=cutlass.BFloat16),
                                   cute.make_layout((self.nh, 128), stride=(self.tstage_row, 1)))
        sOut1 = cute.make_tensor(cute.recast_ptr(bring + self.stage_bytes, dtype=cutlass.BFloat16),
                                 cute.make_layout((self.nh, 64, 1), stride=(64, 1, self.nh * 64)))
        # ab: the A and B act halves (nh tokens x 32 columns each) after their staging rows
        sOut1A = cute.make_tensor(cute.recast_ptr(bring + 64 * self.stage_row * 2, dtype=cutlass.BFloat16),
                                  cute.make_layout((self.nh, 32, 1), stride=(32, 1, self.nh * 32)))
        sOut1B = cute.make_tensor(cute.recast_ptr(bring + self.ab_rb + 64 * self.stage_row * 2,
                                                  dtype=cutlass.BFloat16),
                                  cute.make_layout((self.nh, 32, 1), stride=(32, 1, self.nh * 32)))
        sOut2 = cute.make_tensor(cute.recast_ptr(bring, dtype=cutlass.BFloat16),
                                 cute.make_layout((self.nh, 128, 1), stride=(128, 1, self.nh * 128)))

        if warp_idx == self.w_a:
            cpasync.prefetch_descriptor(tma_atom_a1)
            cpasync.prefetch_descriptor(tma_atom_a2)
        if warp_idx == self.w_b:
            cpasync.prefetch_descriptor(tma_atom_b1)
            cpasync.prefetch_descriptor(tma_atom_b2)
        if warp_idx == 0:
            cpasync.prefetch_descriptor(tma_atom_o1)
            cpasync.prefetch_descriptor(tma_atom_o2)
            with cute.arch.elect_one():
                cute.arch.mbarrier_init(storage.bar_mbar.ptr, 1)
                cute.arch.mbarrier_init(storage.stg_mbar.ptr, 1)
                if cutlass.const_expr(self.ab):
                    # ab: stg = the A half's staging read (A store), stgb = B's
                    cute.arch.mbarrier_init(storage.stgb_mbar.ptr, 1)
            cute.arch.mbarrier_init_fence()

        # A (weights) is multicast to both pairs: its empty barriers collect both pairs' MMA releases
        a_producer, a_consumer = pipeline.PipelineTmaUmma.create(
            num_stages=self.sa,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 2 if self.amc else 1),
            tx_count=self.tx_a, barrier_storage=storage.a_mbar.data_ptr(),
            cta_layout_vmnk=cluster_layout_vmnk, mcast_mode_mn=(1, 0) if self.amc else (0, 1), defer_sync=True,
        ).make_participants()
        b_producer, b_consumer = pipeline.PipelineTmaUmma.create(
            num_stages=self.sb,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            tx_count=self.tx_b, barrier_storage=storage.b_mbar.data_ptr(),
            cta_layout_vmnk=cluster_layout_vmnk, mcast_mode_mn=(0, 1), defer_sync=True,
        ).make_participants()
        acc_producer, acc_consumer = pipeline.PipelineUmmaAsync.create(
            num_stages=2,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 4 * 2),
            barrier_storage=storage.acc_mbar.data_ptr(),
            cta_layout_vmnk=cluster_layout_vmnk, defer_sync=True,
        ).make_participants()
        tmem_alloc_barrier = pipeline.NamedBarrier(barrier_id=1, num_threads=32 * (self.ew + 1))
        epi_barrier = pipeline.NamedBarrier(barrier_id=2, num_threads=32 * self.ew)
        epi_barrier_b = pipeline.NamedBarrier(barrier_id=3, num_threads=32 * (self.ew - 1))   # ab: the B warps
        tmem = utils.TmemAllocator(storage.tmem_holding.ptr, barrier_for_retrieve=tmem_alloc_barrier,
                                   allocator_warp_id=0, is_two_cta=True,
                                   two_cta_tmem_dealloc_mbar_ptr=storage.tmem_dealloc_mbar.ptr)
        a_mcast_mask = cpasync.create_tma_multicast_mask(cluster_layout_vmnk, cta_coord_vmnk, mcast_mode=2)
        pipeline.pipeline_init_arrive(cluster_shape_mn=cluster_layout_vmnk, is_relaxed=True)

        thr_mma = tiled_mma.get_slice(v)
        gA1 = cute.local_tile(mA1, self.mma_tiler_a, (tile, 0, None), proj=(1, None, 1))
        gA2 = cute.local_tile(mA2, self.mma_tiler_a, (tile, 0, None), proj=(1, None, 1))
        gB1 = cute.local_tile(mB1, self.mma_tiler, (0, nhalf, None), proj=(None, 1, 1))
        gB2 = cute.local_tile(mB2, self.mma_tiler, (0, nhalf, None), proj=(None, 1, 1))
        tCrA = tiled_mma.make_fragment_A(sA)
        tCrB = tiled_mma.make_fragment_B(sB)
        acc_shape = tiled_mma.partition_shape_C(self.mma_tiler[:2])
        tCtAcc_fake = tiled_mma.make_fragment_C(cute.append(acc_shape, 2))
        sA_g = cute.group_modes(sA, 0, 3)
        sB_g = cute.group_modes(sB, 0, 3)
        a_cta_layout = cute.make_layout(cute.size(cluster_layout_vmnk, mode=[2]) if self.amc else 1)
        a_cta_coord = cta_coord_vmnk[2] if cutlass.const_expr(self.amc) else 0
        tAsA, tAgA1 = cpasync.tma_partition(tma_atom_a1, a_cta_coord, a_cta_layout, sA_g,
                                            cute.group_modes(thr_mma.partition_A(gA1), 0, 3))
        _, tAgA2 = cpasync.tma_partition(tma_atom_a2, a_cta_coord, a_cta_layout, sA_g,
                                         cute.group_modes(thr_mma.partition_A(gA2), 0, 3))
        tBsB, tBgB1 = cpasync.tma_partition(tma_atom_b1, 0, cute.make_layout(1), sB_g,
                                            cute.group_modes(thr_mma.partition_B(gB1), 0, 3))
        _, tBgB2 = cpasync.tma_partition(tma_atom_b2, 0, cute.make_layout(1), sB_g,
                                         cute.group_modes(thr_mma.partition_B(gB2), 0, 3))

        pipeline.pipeline_init_wait(cluster_shape_mn=cluster_layout_vmnk)
        lane0 = cute.arch.lane_idx() == 0
        kbsel = (cute.arch.lane_idx() == 0) & (bidx < KB_CTAS)

        if warp_idx == self.w_a:
            # weight producer: phase-1 then phase-2 weights (multicast to the n-neighbour), back to back
            self._push("a_loop1")
            if cutlass.const_expr(self.pfa > 0):
                for k in cutlass.range(self.sa, self.sa + self.pfa, unroll=1):
                    cute.prefetch(tma_atom_a1, tAgA1[(None, k)])
            for k in cutlass.range(self.kb1a, unroll=1):
                ha = a_producer.acquire_and_advance()
                if kbsel:
                    self._kb(counter, bidx, 0, k)
                cute.copy(tma_atom_a1, tAgA1[(None, k)], tAsA[(None, ha.index)], tma_bar_ptr=ha.barrier,
                          **self._amkw(a_mcast_mask), **self._wkw())
                if cutlass.const_expr(self.epf > 0):
                    if bidx < self.el and k + self.epf < self.kb1a:
                        cute.prefetch(tma_atom_a1, tAgA1[(None, k + self.epf)])
                if cutlass.const_expr(self.ppg > 1):
                    if k % self.ppg == 0:
                        for kp in cutlass.range_constexpr(1, self.ppg):
                            if k + kp < self.kb1a:
                                cute.prefetch(tma_atom_a1, tAgA1[(None, k + kp)])
                if cutlass.const_expr(self.tl):
                    if k == 0 and lane0:
                        self._tl(storage, 1)
                if cutlass.const_expr(self.pfa > 0):
                    if k + self.sa + self.pfa < self.kb1:
                        cute.prefetch(tma_atom_a1, tAgA1[(None, k + self.sa + self.pfa)])
                if cutlass.const_expr(self.xpf > 0):
                    if k == min(self.sa, self.kb1a) - 1:
                        if bidx < self.xpfe:
                            # the later clusters' first xpf W1 k-blocks (all 256 rows of each tile: 2 v x 2 n)
                            for tq in cutlass.range(self.xpfe // 4 + bidx, self.n_ctas // 4, self.xpfe, unroll=1):
                                gq = cute.local_tile(mA1, self.mma_tiler_a, (tq, 0, None), proj=(1, None, 1))
                                for vv in cutlass.range_constexpr(2):
                                    for nn in cutlass.range_constexpr(2 if self.amc else 1):
                                        _, tqa = cpasync.tma_partition(
                                            tma_atom_a1, nn, a_cta_layout, sA_g,
                                            cute.group_modes(tiled_mma.get_slice(vv).partition_A(gq), 0, 3))
                                        for kp in cutlass.range_constexpr(self.xpf * BK // self.bka):
                                            cute.prefetch(tma_atom_a1, tqa[(None, kp)])
            if lane0:
                self._tl(storage, 14)
            self._pop()
            self._push("a_loop2")
            if has2:
                if cutlass.const_expr(self.pf2 > 0):
                    for k in cutlass.range(self.sa, min(self.kb2, self.sa + self.pf2), unroll=1):
                        cute.prefetch(tma_atom_a2, tAgA2[(None, k)])
                rot = (tile * self.kb2) // (self.n_ctas2 // 4) if cutlass.const_expr(self.rot2) else 0
                for k in cutlass.range(self.kb2a, unroll=1):
                    kk = k + rot
                    if kk >= self.kb2:
                        kk = kk - self.kb2
                    if cutlass.const_expr(self.ab):
                        kk = self._perm2(k)
                    if cutlass.const_expr(self.w2hold > 0):
                        if k == self.sa - self.w2hold:
                            cute.arch.mbarrier_wait(storage.bar_mbar.ptr, 0)
                    ha = a_producer.acquire_and_advance()
                    if kbsel:
                        self._kb(counter, bidx, 0, self.kb1a + k)
                    cute.copy(tma_atom_a2, tAgA2[(None, kk)], tAsA[(None, ha.index)], tma_bar_ptr=ha.barrier,
                              **self._amkw(a_mcast_mask), **self._wkw())
                    if cutlass.const_expr(self.ppg2 > 1):
                        if k % self.ppg2 == 0:
                            for kp in cutlass.range_constexpr(1, self.ppg2):
                                if kk + kp < self.kb2a:
                                    cute.prefetch(tma_atom_a2, tAgA2[(None, kk + kp)])
                    if cutlass.const_expr(self.pdl and self.ldlate):
                        if k == self.kb2a - 1 - self.ldoff:
                            cute.arch.griddepcontrol_launch_dependents()
                if cutlass.const_expr(not self.ab):
                    if lane0:
                        self._tl(storage, 15)
            self._pop()
            a_producer.tail()
        elif warp_idx == self.w_b:
            # token producer: x after the previous grid, act after the grid barrier
            if cutlass.const_expr(self.pdl):
                cute.arch.griddepcontrol_wait()
            if lane0:
                self._tl(storage, 2)
            c64r = cute.make_tensor(cute.recast_ptr(counter.iterator, dtype=cutlass.Int64), cute.make_layout(1))
            tgt0 = cutlass.Int64(0)
            if cutlass.const_expr(self.redbar):
                tgt0 = (cute.arch.load(c64r.iterator, cutlass.Int64, sem="relaxed", scope="gpu") // self.n_ctas + 1) \
                    * self.n_ctas
            cE = cutlass.Int64(0)
            cL = cutlass.Int64(0)
            if cutlass.const_expr(self.el > 0):
                # launch index (as FusedMLP2 el; consumed only at phase 2); ab: from the E_A / L_A counters
                cw = self.abw if self.ab else self.elw
                cE = cute.arch.load(cute.recast_ptr(counter.iterator + cw, dtype=cutlass.Int64), cutlass.Int64,
                                    sem="relaxed", scope="gpu")
                cL = cute.arch.load(cute.recast_ptr(counter.iterator + cw + 2, dtype=cutlass.Int64),
                                    cutlass.Int64, sem="relaxed", scope="gpu")
            self._push("b_loop1")
            for k in cutlass.range(self.kb1, unroll=1):
                hb = b_producer.acquire_and_advance()
                if kbsel:
                    self._kb(counter, bidx, 1, k)
                cute.copy(tma_atom_b1, tBgB1[(None, k)], tBsB[(None, hb.index)], tma_bar_ptr=hb.barrier, **self._tkw())
                if cutlass.const_expr(self.tl):
                    if k == 0 and lane0:
                        self._tl(storage, 3)
            self._pop()
            if has2 and self.ab:
                self._push("grid_wait")
                cute.arch.mbarrier_wait(storage.stg_mbar.ptr, 0)
                el_launch = (cE + cL) // self.n_ctas
                if cutlass.const_expr(self.tl):
                    if lane0:
                        cute.arch.store(storage.tl_epoch.ptr, el_launch)
                q, h2 = self.kea, self.kb2 // 2
                tE = (el_launch + 1) * self.el
                tL = (el_launch + 1) * (self.n_ctas - self.el)
                cEA = cute.recast_ptr(counter.iterator + self.abw, dtype=cutlass.Int64)
                cLA = cute.recast_ptr(counter.iterator + self.abw + 2, dtype=cutlass.Int64)
                cEB = cute.recast_ptr(counter.iterator + self.abw + 4, dtype=cutlass.Int64)
                cLB = cute.recast_ptr(counter.iterator + self.abw + 6, dtype=cutlass.Int64)
                seen = cute.arch.load(cEA, cutlass.Int64, sem="acquire", scope="gpu")
                while seen < tE:
                    seen = cute.arch.load(cEA, cutlass.Int64, sem="acquire", scope="gpu")
                cute.arch.fence_proxy("async.global")
                if lane0:
                    self._tl(storage, 8)
                self._pop()
                self._push("b_loop2")
                for k in cutlass.range(self.kb2, unroll=1):
                    if k == self.ab_fb:
                        cute.arch.mbarrier_wait(storage.stgb_mbar.ptr, 0)
                    if k == q:
                        s2 = cute.arch.load(cEB, cutlass.Int64, sem="acquire", scope="gpu")
                        while s2 < tE:
                            s2 = cute.arch.load(cEB, cutlass.Int64, sem="acquire", scope="gpu")
                        cute.arch.fence_proxy("async.global")
                    if k == 2 * q:
                        s3 = cute.arch.load(cLA, cutlass.Int64, sem="acquire", scope="gpu")
                        while s3 < tL:
                            s3 = cute.arch.load(cLA, cutlass.Int64, sem="acquire", scope="gpu")
                        cute.arch.fence_proxy("async.global")
                    if k == h2 + q:
                        s4 = cute.arch.load(cLB, cutlass.Int64, sem="acquire", scope="gpu")
                        while s4 < tL:
                            s4 = cute.arch.load(cLB, cutlass.Int64, sem="acquire", scope="gpu")
                        cute.arch.fence_proxy("async.global")
                    kk = self._perm2(k)
                    hb = b_producer.acquire_and_advance()
                    if kbsel:
                        self._kb(counter, bidx, 1, self.kb1 + k)
                    cute.copy(tma_atom_b2, tBgB2[(None, kk)], tBsB[(None, hb.index)], tma_bar_ptr=hb.barrier,
                              **self._tkw2())
                self._pop()
            elif has2 and self.el > 0:
                self._push("grid_wait")
                cute.arch.mbarrier_wait(storage.stg_mbar.ptr, 0)
                el_launch = (cE + cL) // self.n_ctas
                if cutlass.const_expr(self.tl):
                    if lane0:
                        cute.arch.store(storage.tl_epoch.ptr, el_launch)
                kE = self.el // 2
                cEp = cute.recast_ptr(counter.iterator + self.elw, dtype=cutlass.Int64)
                cLp = cute.recast_ptr(counter.iterator + self.elw + 2, dtype=cutlass.Int64)
                tE = (el_launch + 1) * self.el
                tL = (el_launch + 1) * (self.n_ctas - self.el)
                seen = cute.arch.load(cEp, cutlass.Int64, sem="acquire", scope="gpu")
                while seen < tE:
                    seen = cute.arch.load(cEp, cutlass.Int64, sem="acquire", scope="gpu")
                cute.arch.fence_proxy("async.global")
                if lane0:
                    self._tl(storage, 8)
                self._pop()
                self._push("b_loop2")
                for k in cutlass.range(self.kb2, unroll=1):
                    if k == kE:
                        seen2 = cute.arch.load(cLp, cutlass.Int64, sem="acquire", scope="gpu")
                        while seen2 < tL:
                            seen2 = cute.arch.load(cLp, cutlass.Int64, sem="acquire", scope="gpu")
                        cute.arch.fence_proxy("async.global")
                    hb = b_producer.acquire_and_advance()
                    if kbsel:
                        self._kb(counter, bidx, 1, self.kb1 + k)
                    cute.copy(tma_atom_b2, tBgB2[(None, k)], tBsB[(None, hb.index)], tma_bar_ptr=hb.barrier,
                              **self._tkw2())
                self._pop()
            elif has2:
                self._push("grid_wait")
                cute.arch.mbarrier_wait(storage.bar_mbar.ptr, 0)
                tgt = tgt0 if cutlass.const_expr(self.redbar) else cute.arch.load(storage.bar_target.ptr, cutlass.Int64)
                c64 = cute.make_tensor(cute.recast_ptr(counter.iterator + (BAR2_WORD if self.bar2 else 0),
                                                       dtype=cutlass.Int64), cute.make_layout(1))
                seen = cute.arch.load(c64.iterator, cutlass.Int64, sem="acquire", scope="gpu")
                while seen < tgt:
                    seen = cute.arch.load(c64.iterator, cutlass.Int64, sem="acquire", scope="gpu")
                cute.arch.fence_proxy("async.global")
                if lane0:
                    self._tl(storage, 8)
                self._pop()
                self._push("b_loop2")
                rot = (tile * self.kb2) // (self.n_ctas2 // 4) if cutlass.const_expr(self.rot2) else 0
                for k in cutlass.range(self.kb2, unroll=1):
                    kk = k + rot
                    if kk >= self.kb2:
                        kk = kk - self.kb2
                    if cutlass.const_expr(self.bar2):
                        if k == self.n_ctas2 // 2:
                            tgt2 = cute.arch.load(storage.bar_target2.ptr, cutlass.Int64)
                            cB = cute.recast_ptr(counter.iterator + BAR2_WORD + 2, dtype=cutlass.Int64)
                            seen2 = cute.arch.load(cB, cutlass.Int64, sem="acquire", scope="gpu")
                            while seen2 < tgt2:
                                seen2 = cute.arch.load(cB, cutlass.Int64, sem="acquire", scope="gpu")
                            cute.arch.fence_proxy("async.global")
                    hb = b_producer.acquire_and_advance()
                    if kbsel:
                        self._kb(counter, bidx, 1, self.kb1 + k)
                    cute.copy(tma_atom_b2, tBgB2[(None, kk)], tBsB[(None, hb.index)], tma_bar_ptr=hb.barrier,
                              **self._tkw())
                self._pop()
            b_producer.tail()
        elif warp_idx == self.w_mma:
            tmem.wait_for_alloc()
            tmem_ptr = tmem.retrieve_ptr(cutlass.Float32)
            tCtAcc = cute.make_tensor(tmem_ptr, tCtAcc_fake.layout)
            if is_leader:
                self._push("mma1")
                acc_empty = acc_producer.acquire_and_advance()
                acc1 = tCtAcc[(None, None, None, 0)]
                tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
                nkb = cute.size(tCrB, mode=[2])
                for k in cutlass.range(self.kb1a, unroll=1):
                    self._push("wait_a1")
                    ha = a_consumer.wait_and_advance()
                    if kbsel:
                        self._kb(counter, bidx, 2, k)
                    self._pop()
                    for hh in cutlass.range_constexpr(self.bka // BK):
                        self._push("wait_b1")
                        hb = b_consumer.wait_and_advance()
                        if kbsel:
                            self._kb(counter, bidx, 3, k * (self.bka // BK) + hh)
                        self._pop()
                        if cutlass.const_expr(self.tl and hh == 0):
                            if k == 0 and lane0:
                                self._tl(storage, 4)
                            for qq in cutlass.range_constexpr(1, 4):
                                if k == qq * self.kb1a // 4 and lane0:
                                    self._tl(storage, 16 + qq)
                        for kb in cutlass.range_constexpr(0 if self.no_mma else nkb):
                            cute.gemm(tiled_mma, acc1, tCrA[(None, None, hh * nkb + kb, ha.index)],
                                      tCrB[(None, None, kb, hb.index)], acc1)
                            tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                        hb.release()
                    ha.release()
                acc_empty.commit()
                if lane0:
                    self._tl(storage, 5)
                self._pop()
                if has2:
                    self._push("mma2")
                    acc_empty2 = acc_producer.acquire_and_advance()
                    acc2 = tCtAcc[(None, None, None, 1)]
                    tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
                    for k in cutlass.range(self.kb2a, unroll=1):
                        self._push("wait_a2")
                        ha = a_consumer.wait_and_advance()
                        if kbsel:
                            self._kb(counter, bidx, 2, self.kb1a + k)
                        self._pop()
                        for hh in cutlass.range_constexpr(self.bka // BK):
                            self._push("wait_b2")
                            hb = b_consumer.wait_and_advance()
                            if kbsel:
                                self._kb(counter, bidx, 3, self.kb1 + k * (self.bka // BK) + hh)
                            self._pop()
                            if cutlass.const_expr(self.tl and hh == 0):
                                if k == 0 and lane0:
                                    self._tl(storage, 9)
                                for qq in cutlass.range_constexpr(1, 3):
                                    if k == qq * self.kb2a // 3 and lane0:
                                        self._tl(storage, 19 + qq)
                            for kb in cutlass.range_constexpr(0 if self.no_mma else nkb):
                                cute.gemm(tiled_mma, acc2, tCrA[(None, None, hh * nkb + kb, ha.index)],
                                          tCrB[(None, None, kb, hb.index)], acc2)
                                tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                            hb.release()
                        ha.release()
                    acc_empty2.commit()
                    if lane0:
                        self._tl(storage, 10)
                    self._pop()
        elif warp_idx < self.ew:
            tmem.allocate(self.tmem_cols)
            tmem.wait_for_alloc()
            tmem_ptr = tmem.retrieve_ptr(cutlass.Float32)
            tCtAcc = cute.make_tensor(tmem_ptr, tCtAcc_fake.layout)
            T = self.epi_cols
            lane = tidx % 128                                 # TMEM lane = accumulator row of this thread
            part = tidx // 128
            nparts = self.ew // 4
            n_chunks = self.nh // T
            epi_tile = (128, T)
            t2r_atom = cute.make_copy_atom(tcgen05.Ld32x32bOp(getattr(tcgen05.Repetition, f"x{T}")),
                                           cutlass.Float32)
            cAcc_epi = cute.flat_divide(cute.make_identity_tensor((128, self.nh)), epi_tile)
            rGU = cute.make_rmem_tensor(cute.make_layout(T), cutlass.BFloat16)
            rg8 = cute.make_rmem_tensor(cute.make_layout(8), cutlass.BFloat16)
            ru8 = cute.make_rmem_tensor(cute.make_layout(8), cutlass.BFloat16)
            rgw = cute.make_rmem_tensor(cute.make_layout(4), cutlass.Int32)
            ruw = cute.make_rmem_tensor(cute.make_layout(4), cutlass.Int32)
            b = 2 * tile + v
            if cutlass.const_expr(self.ab):
                # A columns [32 b, +32), B columns [INTER / 2 + 32 b, +32)
                gO1A = cute.local_tile(mO1, (self.nh, 32), (nhalf, b))
                tO1As, tO1Ag = cpasync.tma_partition(tma_atom_o1, 0, cute.make_layout(1),
                                                     cute.group_modes(sOut1A, 0, 2), cute.group_modes(gO1A, 0, 2))
                gO1B = cute.local_tile(mO1, (self.nh, 32), (nhalf, INTER // 64 + b))
                tO1Bs, tO1Bg = cpasync.tma_partition(tma_atom_o1, 0, cute.make_layout(1),
                                                     cute.group_modes(sOut1B, 0, 2), cute.group_modes(gO1B, 0, 2))
            else:
                gO1 = cute.local_tile(mO1, (self.nh, 64), (nhalf, b))
                tO1s, tO1g = cpasync.tma_partition(tma_atom_o1, 0, cute.make_layout(1),
                                                   cute.group_modes(sOut1, 0, 2), cute.group_modes(gO1, 0, 2))
            gO2 = cute.local_tile(mO2, (self.nh, 128), (nhalf, b))
            tO2s, tO2g = cpasync.tma_partition(tma_atom_o2, 0, cute.make_layout(1),
                                               cute.group_modes(sOut2, 0, 2), cute.group_modes(gO2, 0, 2))
            for ph in cutlass.range_constexpr(2):
                acc = tCtAcc[(None, None, None, ph)]
                acc_l = acc.layout
                tAcc = cute.make_tensor(acc.iterator, cute.make_layout(
                    (acc_l.shape[0][0], acc_l.shape[0][1]), stride=(acc_l.stride[0][0], acc_l.stride[0][1])))
                tAcc_epi = cute.flat_divide(tAcc, epi_tile)
                tiled_t2r = tcgen05.make_tmem_copy(t2r_atom, tAcc_epi[(None, None, 0, 0)])
                thr_t2r = tiled_t2r.get_slice(lane)
                tTR_tAcc = thr_t2r.partition_S(tAcc_epi)
                tTR_cAcc = thr_t2r.partition_D(cAcc_epi)
                tTR_rAcc = cute.make_rmem_tensor(tTR_cAcc[(None, None, None, 0, 0)].shape, cutlass.Float32)
                if ph == 0 or has2:
                    self._push("acc_wait")
                    acc_consumer.wait_and_advance()
                    if tidx == 0:
                        self._tl(storage, 6 if ph == 0 else 11)
                    self._pop()
                    self._push("epilogue")
                    # 1. TMEM -> registers -> SMEM (bf16)
                    self._push("t2s")
                    for c in cutlass.range(part, n_chunks, nparts, unroll=1):
                        cute.copy(tiled_t2r, tTR_tAcc[(None, None, None, 0, c)], tTR_rAcc)
                        if cutlass.const_expr(ph == 0 and self.dact):
                            for i in cutlass.range_constexpr(T):
                                sStageT[(c * T + i, lane)] = tTR_rAcc[i].to(cutlass.BFloat16)
                        elif cutlass.const_expr(ph == 0):
                            rGU.store(tTR_rAcc.load().to(cutlass.BFloat16))
                            cute.autovec_copy(rGU, cute.local_tile(sStage[(lane, None)], (T,), (c,)))
                        elif cutlass.const_expr(self.directout):
                            for element in cutlass.range_constexpr(T):
                                token = nhalf * self.nh + c * T + element
                                if token < self.n_tok:
                                    mOut[(token, b * 128 + lane)] = tTR_rAcc[element].to(cutlass.BFloat16)
                        else:
                            for i in cutlass.range_constexpr(T):
                                sOut2[(c * T + i, lane, 0)] = tTR_rAcc[i].to(cutlass.BFloat16)
                    self._pop()
                    if cutlass.const_expr(ph == 1 and self.directout):
                        epi_barrier.arrive_and_wait()
                    elif cutlass.const_expr(ph == 0 and self.ab):
                        self._push("bar_a")
                        epi_barrier.arrive_and_wait()
                        self._pop()
                        # 2a. SiTU of the A columns (TMEM lanes: gate 0..31, up 32..63) on all ew warps
                        self._push("situ")
                        ja = tidx % 32
                        for grp in cutlass.range(tidx // 32, self.nh // 8, self.ew, unroll=1):
                            cute.autovec_copy(cute.local_tile(sStageW[(ja, None)], (4,), (grp,)), rgw)
                            cute.autovec_copy(cute.local_tile(sStageW[(32 + ja, None)], (4,), (grp,)), ruw)
                            for i in cutlass.range_constexpr(4):
                                w = _situ_x2(rgw[i], ruw[i])
                                sOut1A[(grp * 8 + 2 * i, ja, 0)] = _bf16_lo(w)
                                sOut1A[(grp * 8 + 2 * i + 1, ja, 0)] = _bf16_hi(w)
                        self._pop()
                        cute.arch.fence_proxy("async.shared", space="cta")
                        epi_barrier.arrive_and_wait()
                        if warp_idx == self.ew - 1:
                            # 3a. A: store + publish (E_A / L_A) while warps 0 .. ew-2 compute B
                            self._push("store_a")
                            if tidx % 32 == 0:
                                if nhalf * self.nh < self.n_tok:
                                    cute.copy(tma_atom_o1, tO1As[(None, 0)], tO1Ag)
                                cute.arch.cp_async_bulk_commit_group()
                                cute.arch.cp_async_bulk_wait_group(0, read=True)
                                cute.arch.mbarrier_arrive(storage.stg_mbar.ptr)
                                cute.arch.cp_async_bulk_wait_group(0, read=False)
                                cute.arch.fence_proxy("async.global")
                                cGA = cute.recast_ptr(counter.iterator + self.abw + (0 if bidx < self.el else 2),
                                                      dtype=cutlass.Int64)
                                oldg = cute.arch.atomic_add(cGA, cutlass.Int64(1), sem="release", scope="gpu")
                                if cutlass.const_expr(self.tl):
                                    gsz = cutlass.Int64(self.el) if bidx < self.el else cutlass.Int64(self.n_ctas - self.el)
                                    cute.arch.store(storage.tl_epoch.ptr, oldg // gsz)
                                    self._tl(storage, 7)
                            self._pop()
                        else:
                            # 2b. SiTU of the B columns (lanes: gate 64..95, up 96..127) on warps 0 .. ew-2
                            self._push("situ_b")
                            jb = tidx % 32
                            for grp in cutlass.range(tidx // 32, self.nh // 8, self.ew - 1, unroll=1):
                                cute.autovec_copy(cute.local_tile(sStageW[(64 + jb, None)], (4,), (grp,)), rgw)
                                cute.autovec_copy(cute.local_tile(sStageW[(96 + jb, None)], (4,), (grp,)), ruw)
                                for i in cutlass.range_constexpr(4):
                                    w = _situ_x2(rgw[i], ruw[i])
                                    sOut1B[(grp * 8 + 2 * i, jb, 0)] = _bf16_lo(w)
                                    sOut1B[(grp * 8 + 2 * i + 1, jb, 0)] = _bf16_hi(w)
                            cute.arch.fence_proxy("async.shared", space="cta")
                            epi_barrier_b.arrive_and_wait()
                            self._pop()
                            self._push("store_b")
                            if tidx == 0:
                                if nhalf * self.nh < self.n_tok:
                                    cute.copy(tma_atom_o1, tO1Bs[(None, 0)], tO1Bg)
                                cute.arch.cp_async_bulk_commit_group()
                                cute.arch.cp_async_bulk_wait_group(0, read=True)
                                cute.arch.mbarrier_arrive(storage.stgb_mbar.ptr)
                                cute.arch.cp_async_bulk_wait_group(0, read=False)
                                cute.arch.fence_proxy("async.global")
                                cGB = cute.recast_ptr(counter.iterator + self.abw + (4 if bidx < self.el else 6),
                                                      dtype=cutlass.Int64)
                                cute.arch.atomic_add(cGB, cutlass.Int64(1), sem="release", scope="gpu")
                                cute.arch.mbarrier_arrive(storage.bar_mbar.ptr)
                                self._tl(storage, 15)      # ab: B published (replaces w2_last_issue)
                            self._pop()
                        epi_barrier.arrive_and_wait()
                    else:
                        if cutlass.const_expr(ph == 0):
                            self._push("bar_a")
                            epi_barrier.arrive_and_wait()
                            self._pop()
                            self._push("situ")
                            if cutlass.const_expr(self.dact):
                                # 2. SiTU: thread -> (token, 8 act columns); 16-byte loads, 16-byte global stores
                                gq = tidx % 8
                                tq = tidx // 8
                                rA8 = cute.make_rmem_tensor(cute.make_layout(8), cutlass.BFloat16)
                                col0 = (2 * tile + v) * 64 + gq * 8
                                for tt in cutlass.range(tq, self.nh, self.ew * 32 // 8, unroll=1):
                                    cute.autovec_copy(cute.local_tile(sStageT[(tt, None)], (8,), (gq,)), rg8)
                                    cute.autovec_copy(cute.local_tile(sStageT[(tt, None)], (8,), (8 + gq,)), ru8)
                                    for i in cutlass.range_constexpr(8):
                                        rA8[i] = _situ_bf16x8(rg8, ru8, i)
                                    tg = nhalf * self.nh + tt
                                    if tg < self.n_tok:
                                        cute.autovec_copy(rA8, cute.local_tile(mAct[(tg, None)], (8,), (col0 // 8,)))
                            else:
                                # 2. SiTU: thread -> (act column ja of the 64, every (ew*32/64)-th group of 8 tokens)
                                ja = tidx % 64
                                qa = tidx // 64
                                for grp in cutlass.range(qa, 0 if self.nositu else self.nh // 8, self.ew * 32 // 64,
                                                         unroll=1):
                                    if cutlass.const_expr(self.px2):
                                        cute.autovec_copy(cute.local_tile(sStageW[(ja, None)], (4,), (grp,)), rgw)
                                        cute.autovec_copy(cute.local_tile(sStageW[(64 + ja, None)], (4,), (grp,)), ruw)
                                        for i in cutlass.range_constexpr(4):
                                            w = _situ_x2(rgw[i], ruw[i])
                                            sOut1[(grp * 8 + 2 * i, ja, 0)] = _bf16_lo(w)
                                            sOut1[(grp * 8 + 2 * i + 1, ja, 0)] = _bf16_hi(w)
                                    else:
                                        cute.autovec_copy(cute.local_tile(sStage[(ja, None)], (8,), (grp,)), rg8)
                                        cute.autovec_copy(cute.local_tile(sStage[(64 + ja, None)], (8,), (grp,)), ru8)
                                        for i in cutlass.range_constexpr(8):
                                            sOut1[(grp * 8 + i, ja, 0)] = _situ_bf16x8(rg8, ru8, i)
                            self._pop()
                        # 3. TMA store (one box per CTA)
                        self._push("bar_b")
                        if cutlass.const_expr(not (self.dact and ph == 0)):
                            cute.arch.fence_proxy("async.shared", space="cta")
                        epi_barrier.arrive_and_wait()
                        self._pop()
                        self._push("store")
                        if tidx == 0:
                            if cutlass.const_expr(not (self.dact and ph == 0)):
                                if nhalf * self.nh < self.n_tok:
                                    if cutlass.const_expr(ph == 0):
                                        cute.copy(tma_atom_o1, tO1s[(None, 0)], tO1g, **self._akw())
                                    else:
                                        cute.copy(tma_atom_o2, tO2s[(None, 0)], tO2g, **self._okw())
                                cute.arch.cp_async_bulk_commit_group()
                                # act must be globally complete before the barrier; out only has to leave SMEM
                                if cutlass.const_expr(ph == 0 and self.el > 0):
                                    # el: the staging (token ring) is free once the act store has read it
                                    cute.arch.cp_async_bulk_wait_group(0, read=True)
                                    cute.arch.mbarrier_arrive(storage.stg_mbar.ptr)
                                cute.arch.cp_async_bulk_wait_group(0, read=ph == 1 and self.rd2)
                                if cutlass.const_expr(ph == 1):
                                    self._tl(storage, 12)
                            if cutlass.const_expr(ph == 0):
                                # publish act: (generic stores of all epilogue threads, ordered by the bar.sync above,
                                # + gpu fence | TMA stores complete + proxy fence) -> release arrive (64-bit counter)
                                if cutlass.const_expr(self.dact):
                                    cute.arch.fence_acq_rel_gpu()
                                else:
                                    cute.arch.fence_proxy("async.global")
                                c64 = cute.make_tensor(cute.recast_ptr(counter.iterator, dtype=cutlass.Int64),
                                                       cute.make_layout(1))
                                if cutlass.const_expr(self.redbar):
                                    cute.arch.red(c64.iterator, cutlass.Int64(1), op="add", dtype="u64", sem="release",
                                                  scope="gpu")
                                elif cutlass.const_expr(self.el > 0):
                                    cG = cute.recast_ptr(counter.iterator + self.elw + (0 if bidx < self.el else 2),
                                                         dtype=cutlass.Int64)
                                    oldg = cute.arch.atomic_add(cG, cutlass.Int64(1), sem="release", scope="gpu")
                                    if cutlass.const_expr(self.tl):
                                        gsz = cutlass.Int64(self.el) if bidx < self.el else cutlass.Int64(
                                            self.n_ctas - self.el)
                                        cute.arch.store(storage.tl_epoch.ptr, oldg // gsz)
                                        self._tl(storage, 7)
                                elif cutlass.const_expr(self.bar2):
                                    if has2:
                                        cA = cute.recast_ptr(counter.iterator + BAR2_WORD, dtype=cutlass.Int64)
                                        old64 = cute.arch.atomic_add(cA, cutlass.Int64(1), sem="release", scope="gpu")
                                        nl = old64 // self.n_ctas2 + 1
                                        cute.arch.store(storage.bar_target.ptr, nl * self.n_ctas2)
                                        cute.arch.store(storage.bar_target2.ptr, nl * (self.n_ctas - self.n_ctas2))
                                        if cutlass.const_expr(self.tl):
                                            cute.arch.store(storage.tl_epoch.ptr, nl - 1)
                                            self._tl(storage, 7)
                                    else:
                                        cB = cute.recast_ptr(counter.iterator + BAR2_WORD + 2, dtype=cutlass.Int64)
                                        oldb = cute.arch.atomic_add(cB, cutlass.Int64(1), sem="release", scope="gpu")
                                        if cutlass.const_expr(self.tl):
                                            cute.arch.store(storage.tl_epoch.ptr,
                                                            oldb // (self.n_ctas - self.n_ctas2))
                                            self._tl(storage, 7)
                                else:
                                    old64 = cute.arch.atomic_add(c64.iterator, cutlass.Int64(1),
                                                                 sem="relaxed" if self.relpub else "release",
                                                                 scope="gpu")
                                    cute.arch.store(storage.bar_target.ptr, (old64 // self.n_ctas + 1) * self.n_ctas)
                                    if cutlass.const_expr(self.tl):
                                        cute.arch.store(storage.tl_epoch.ptr, old64 // self.n_ctas)
                                        self._tl(storage, 7)
                                cute.arch.mbarrier_arrive(storage.bar_mbar.ptr)
                        self._pop()
                        epi_barrier.arrive_and_wait()
                    self._pop()
            tmem.relinquish_alloc_permit()
            tmem.free(tmem_ptr)
        if cutlass.const_expr(self.tl):
            cute.arch.barrier()
            if tidx == 0:
                self._tl(storage, 13)
                cute.arch.store(storage.tl_ev.data_ptr() + 23, cute.arch.clock64())
                ep = cute.arch.load(storage.tl_epoch.ptr, cutlass.Int64)
                tl_base = cute.recast_ptr(counter.iterator + TL_BASE, dtype=cutlass.Int64) \
                    + ((ep % TL_SLOTS) * 148 + bidx) * TL_EV
                for e in cutlass.range_constexpr(TL_EV):
                    cute.arch.store(tl_base + e, cute.arch.load(storage.tl_ev.data_ptr() + e, cutlass.Int64))


class StreamKNSplit:
    """    Phase p has T_p tiles (256 weight rows; per CTA: rows [128 v, 128 v + 128), token half n, as FusedNSplit) of
    KB_p k-blocks. Cluster c gets the linear (tile, k) units [c u_p, c u_p + u_p), u_p = ceil(T_p KB_p / 37) < KB_p:
    at most two segments, processed head-of-tile-(t+1) first (a partial), then tail-of-tile-t (the owner: the
    segment that ends tile t), or one segment (owner if it ends its tile, else a partial). A partial is written
    in fp32 to the workspace slot (phase, cluster, rank) and published by a flag (= this launch's epoch); the owner
    adds the partials of the tile's other contributors (at most two earlier clusters, read once their flags show
    the epoch) to its accumulator, then runs the epilogue (SiTU -> act for phase 1, bf16 -> out for phase 2).
    The grid barrier between the phases counts the phase-1 owner CTAs (4 per tile).
    """

    N_CL = 37

    def __init__(self, n_tok: int, sb: int = 0, pdl: bool = True, ew: int = 8, wpol: str = "first",
                 tpol: str = "last", debug: str = ""):
        self.n_tok, self.pdl, self.ew = n_tok, pdl, ew
        assert wpol in ("", "first")                # weights: never a retention policy
        self.wpol, self.tpol = wpol, tpol
        self.iket = "iket" in debug
        self.dbg = "spin" in debug          # bounded spins; record where they gave up in sync[SYNC_WORDS - 4 ..]
        self.m_inst = 256
        self.n_pad = (n_tok + 31) // 32 * 32
        self.nh = self.n_pad // 2
        assert self.nh <= 256
        self.n_cl = self.N_CL
        self.n_ctas = 4 * self.n_cl
        self.t1, self.t2 = GU_ROWS // 256, HIDDEN // 256
        self.kb1, self.kb2 = HIDDEN // BK, INTER // BK
        self.u1 = -(-self.t1 * self.kb1 // self.n_cl)
        self.u2 = -(-self.t2 * self.kb2 // self.n_cl)
        assert self.u1 < self.kb1 and self.u2 < self.kb2
        self.arrivals = 4 * self.t1
        self.mma_tiler = (self.m_inst, self.nh, BK)
        self.acc_alloc = max(32, 1 << (self.nh - 1).bit_length())
        self.tmem_cols = 2 * self.acc_alloc
        assert self.tmem_cols <= 512
        self.epi_cols = 32 if self.nh % 32 == 0 else 16
        self.stage_row = self.nh + 8
        self.stage_bytes = 128 * self.stage_row * 2
        self.out1_bytes = self.nh * 64 * 2
        self.out2_bytes = self.nh * 128 * 2
        self.a_stage = 128 * BK * 2
        self.b_stage = (self.nh // 2) * BK * 2
        budget = SMEM_LIMIT - 4096
        tsa, tsb = NSPLIT_STAGES[min(NSPLIT_STAGES, key=lambda n: abs(n - self.n_pad))]
        self.sb = sb or tsb
        need = max(self.stage_bytes + self.out1_bytes, self.out2_bytes)
        while self.sb * self.b_stage < need:
            self.sb += 1
        self.sa = min(32, (budget - self.sb * self.b_stage) // self.a_stage)
        self.ring_bytes = self.sa * self.a_stage + self.sb * self.b_stage
        assert self.sa >= 2 and self.ring_bytes <= budget, (self.sa, self.sb)
        self.slot_elems = 128 * self.nh
        self.w_mma, self.w_a, self.w_b = ew, ew + 1, ew + 2
        self.threads = 32 * (ew + 3)

    def _wkw(self):
        return {"cache_policy": cutlass.Int64(L2_POLICY[self.wpol])} if self.wpol else {}

    def _tkw(self):
        return {"cache_policy": cutlass.Int64(L2_POLICY[self.tpol])} if self.tpol else {}

    def _okw(self):
        for tok in self.dbg_tokens:
            if tok.startswith("opol"):
                return {"cache_policy": cutlass.Int64(L2_POLICY[tok[4:]])}
        return {}

    def _tkw2(self):
        for tok in self.dbg_tokens:
            if tok.startswith("apol"):
                return {"cache_policy": cutlass.Int64(L2_POLICY[tok[4:]])}
        return self._tkw()

    def _push(self, name):
        if self.iket:
            iket.range_push(name)

    def _pop(self):
        if self.iket:
            iket.range_pop()

    @cute.jit
    def _seg(self, c, ph: cutlass.Constexpr, si: cutlass.Constexpr):
        """Segment si (0: processed first) of cluster c in phase ph: (valid, tile, k0, k1, owner) as Int32."""
        T = self.t1 if ph == 0 else self.t2
        KB = self.kb1 if ph == 0 else self.kb2
        u = self.u1 if ph == 0 else self.u2
        a = c * u
        b = a + u
        if b > T * KB:
            b = cutlass.Int32(T * KB)
        tA = a // KB
        bnd = (tA + 1) * KB
        two = cutlass.Int32(0)
        if b > bnd:
            two = cutlass.Int32(1)
        valid = cutlass.Int32(1)
        tile = tA
        k0 = a - tA * KB
        k1 = b - tA * KB
        owner = cutlass.Int32(0)
        if cutlass.const_expr(si == 0):
            if two == 1:
                tile = tA + 1
                k0 = cutlass.Int32(0)
                k1 = b - bnd
            else:
                if b == bnd:
                    owner = cutlass.Int32(1)
        else:
            valid = two
            k1 = cutlass.Int32(KB)
            owner = cutlass.Int32(1)
        return valid, tile, k0, k1, owner

    @cute.jit
    def __call__(self, w1: cute.Tensor, x: cute.Tensor, w2: cute.Tensor, act: cute.Tensor, out: cute.Tensor,
                 ws: cute.Tensor, sync: cute.Tensor, stream):
        K1 = HIDDEN
        mA1 = cute.make_tensor(
            w1.iterator, cute.make_layout(((64, 2, INTER // 64), K1), stride=((K1, INTER * K1, 64 * K1), 1)))
        op = tcgen05.MmaF16BF16Op(
            cutlass.BFloat16, cutlass.Float32, (self.m_inst, self.nh, 16), tcgen05.CtaGroup.TWO,
            tcgen05.OperandSource.SMEM, tcgen05.OperandMajorMode.K, tcgen05.OperandMajorMode.K,
        )
        tiled_mma = cute.make_tiled_mma(op)
        cluster_layout_vmnk = cute.tiled_divide(cute.make_layout((2, 1, 1)), (tiled_mma.thr_id.shape,))
        a_smem_layout = sm100_utils.make_smem_layout_a(tiled_mma, self.mma_tiler, cutlass.BFloat16, self.sa)
        b_smem_layout = sm100_utils.make_smem_layout_b(tiled_mma, self.mma_tiler, cutlass.BFloat16, self.sb)
        a_one = cute.select(a_smem_layout, mode=[0, 1, 2])
        b_one = cute.select(b_smem_layout, mode=[0, 1, 2])
        g2s = cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.TWO)
        tma_atom_a1, tma_a1 = cute.nvgpu.make_tiled_tma_atom_A(g2s, mA1, a_one, self.mma_tiler, tiled_mma,
                                                               cluster_layout_vmnk.shape)
        tma_atom_a2, tma_a2 = cute.nvgpu.make_tiled_tma_atom_A(g2s, w2, a_one, self.mma_tiler, tiled_mma,
                                                               cluster_layout_vmnk.shape)
        tma_atom_b1, tma_b1 = cute.nvgpu.make_tiled_tma_atom_B(g2s, x, b_one, self.mma_tiler, tiled_mma,
                                                               cluster_layout_vmnk.shape)
        tma_atom_b2, tma_b2 = cute.nvgpu.make_tiled_tma_atom_B(g2s, act, b_one, self.mma_tiler, tiled_mma,
                                                               cluster_layout_vmnk.shape)
        self.tx_a = cute.size_in_bytes(cutlass.BFloat16, a_one) * 2
        self.tx_b = cute.size_in_bytes(cutlass.BFloat16, b_one) * 2
        s2g = cpasync.CopyBulkTensorTileS2GOp()
        tma_atom_o1, tma_o1 = cpasync.make_tiled_tma_atom(
            s2g, act, cute.make_layout((self.nh, 64), stride=(64, 1)), (self.nh, 64))
        tma_atom_o2, tma_o2 = cpasync.make_tiled_tma_atom(
            s2g, out, cute.make_layout((self.nh, 128), stride=(128, 1)), (self.nh, 128))
        mWs = cute.make_tensor(ws.iterator, cute.make_layout((2 * self.n_cl * 4, 128, self.nh),
                                                              stride=(self.slot_elems, self.nh, 1)))
        self.kernel(tiled_mma, tma_atom_a1, tma_a1, tma_atom_a2, tma_a2, tma_atom_b1, tma_b1, tma_atom_b2, tma_b2,
                    tma_atom_o1, tma_o1, tma_atom_o2, tma_o2, mWs, sync, a_smem_layout, b_smem_layout,
                    cluster_layout_vmnk).launch(
            grid=(self.n_ctas, 1, 1), block=(self.threads, 1, 1), cluster=(2, 1, 1), stream=stream,
            use_pdl=self.pdl,
        )

    @cute.kernel
    def kernel(self, tiled_mma: cute.TiledMma, tma_atom_a1: cute.CopyAtom, mA1: cute.Tensor,
               tma_atom_a2: cute.CopyAtom, mA2: cute.Tensor, tma_atom_b1: cute.CopyAtom, mB1: cute.Tensor,
               tma_atom_b2: cute.CopyAtom, mB2: cute.Tensor, tma_atom_o1: cute.CopyAtom, mO1: cute.Tensor,
               tma_atom_o2: cute.CopyAtom, mO2: cute.Tensor, mWs: cute.Tensor, sync: cute.Tensor,
               a_smem_layout: cute.ComposedLayout, b_smem_layout: cute.ComposedLayout,
               cluster_layout_vmnk: cute.Layout):
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        rank = bidx % 4                                    # rank in the virtual cluster of two pairs
        v = rank % 2
        nhalf = rank // 2
        cl = bidx // 4
        is_leader = v == 0
        if cutlass.const_expr(self.pdl):
            cute.arch.griddepcontrol_launch_dependents()

        @cute.struct
        class SharedStorage:
            a_mbar: cute.struct.MemRange[cutlass.Int64, self.sa * 2]
            b_mbar: cute.struct.MemRange[cutlass.Int64, self.sb * 2]
            acc_mbar: cute.struct.MemRange[cutlass.Int64, 4]
            bar_mbar: cutlass.Int64
            tmem_dealloc_mbar: cutlass.Int64
            bar_target: cutlass.Int64
            tmem_holding: cutlass.Int32

        smem = utils.SmemAllocator()
        storage = smem.allocate(SharedStorage)
        ring = smem.allocate(self.ring_bytes, 1024)
        sA = cute.make_tensor(cute.recast_ptr(ring, a_smem_layout.inner, dtype=cutlass.BFloat16),
                              a_smem_layout.outer)
        bring = ring + self.sa * self.a_stage
        sB = cute.make_tensor(cute.recast_ptr(bring, b_smem_layout.inner, dtype=cutlass.BFloat16),
                              b_smem_layout.outer)
        # epilogue staging inside the token ring (only owner epilogues use it, after their phase's mainloop)
        sStage = cute.make_tensor(cute.recast_ptr(bring, dtype=cutlass.BFloat16),
                                  cute.make_layout((128, self.nh), stride=(self.stage_row, 1)))
        sOut1 = cute.make_tensor(cute.recast_ptr(bring + self.stage_bytes, dtype=cutlass.BFloat16),
                                 cute.make_layout((self.nh, 64, 1), stride=(64, 1, self.nh * 64)))
        sOut2 = cute.make_tensor(cute.recast_ptr(bring, dtype=cutlass.BFloat16),
                                 cute.make_layout((self.nh, 128, 1), stride=(128, 1, self.nh * 128)))

        if warp_idx == self.w_a:
            cpasync.prefetch_descriptor(tma_atom_a1)
            cpasync.prefetch_descriptor(tma_atom_a2)
        if warp_idx == self.w_b:
            cpasync.prefetch_descriptor(tma_atom_b1)
            cpasync.prefetch_descriptor(tma_atom_b2)
        if warp_idx == 0:
            cpasync.prefetch_descriptor(tma_atom_o1)
            cpasync.prefetch_descriptor(tma_atom_o2)
            with cute.arch.elect_one():
                cute.arch.mbarrier_init(storage.bar_mbar.ptr, 1)
            cute.arch.mbarrier_init_fence()

        a_producer, a_consumer = pipeline.PipelineTmaUmma.create(
            num_stages=self.sa,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            tx_count=self.tx_a, barrier_storage=storage.a_mbar.data_ptr(),
            cta_layout_vmnk=cluster_layout_vmnk, mcast_mode_mn=(1, 0), defer_sync=True,
        ).make_participants()
        b_producer, b_consumer = pipeline.PipelineTmaUmma.create(
            num_stages=self.sb,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            tx_count=self.tx_b, barrier_storage=storage.b_mbar.data_ptr(),
            cta_layout_vmnk=cluster_layout_vmnk, mcast_mode_mn=(1, 0), defer_sync=True,
        ).make_participants()
        acc_producer, acc_consumer = pipeline.PipelineUmmaAsync.create(
            num_stages=2,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 2 * self.ew),   # one per warp, both CTAs
            barrier_storage=storage.acc_mbar.data_ptr(),
            cta_layout_vmnk=cluster_layout_vmnk, defer_sync=True,
        ).make_participants()
        tmem_alloc_barrier = pipeline.NamedBarrier(barrier_id=1, num_threads=32 * (self.ew + 1))
        epi_barrier = pipeline.NamedBarrier(barrier_id=2, num_threads=32 * self.ew)
        tmem = utils.TmemAllocator(storage.tmem_holding.ptr, barrier_for_retrieve=tmem_alloc_barrier,
                                   allocator_warp_id=0, is_two_cta=True,
                                   two_cta_tmem_dealloc_mbar_ptr=storage.tmem_dealloc_mbar.ptr)
        pipeline.pipeline_init_arrive(cluster_shape_mn=cluster_layout_vmnk, is_relaxed=True)

        thr_mma = tiled_mma.get_slice(v)
        tCrA = tiled_mma.make_fragment_A(sA)
        tCrB = tiled_mma.make_fragment_B(sB)
        acc_shape = tiled_mma.partition_shape_C(self.mma_tiler[:2])
        tCtAcc_fake = tiled_mma.make_fragment_C(cute.append(acc_shape, 2))
        sA_g = cute.group_modes(sA, 0, 3)
        sB_g = cute.group_modes(sB, 0, 3)
        gB1 = cute.local_tile(mB1, self.mma_tiler, (0, nhalf, None), proj=(None, 1, 1))
        gB2 = cute.local_tile(mB2, self.mma_tiler, (0, nhalf, None), proj=(None, 1, 1))
        tBsB, tBgB1 = cpasync.tma_partition(tma_atom_b1, 0, cute.make_layout(1), sB_g,
                                            cute.group_modes(thr_mma.partition_B(gB1), 0, 3))
        _, tBgB2 = cpasync.tma_partition(tma_atom_b2, 0, cute.make_layout(1), sB_g,
                                         cute.group_modes(thr_mma.partition_B(gB2), 0, 3))
        c64 = cute.make_tensor(cute.recast_ptr(sync.iterator, dtype=cutlass.Int64), cute.make_layout(1))

        pipeline.pipeline_init_wait(cluster_shape_mn=cluster_layout_vmnk)

        if warp_idx == self.w_a:
            # weight producer: the segments of both phases back to back
            self._push("a_loop")
            for ph in cutlass.range_constexpr(2):
                for si in cutlass.range_constexpr(2):
                    valid, tile, k0, k1, owner = self._seg(cl, ph, si)
                    if valid == 1:
                        mA = mA1 if ph == 0 else mA2
                        atom = tma_atom_a1 if ph == 0 else tma_atom_a2
                        gA = cute.local_tile(mA, self.mma_tiler, (tile, 0, None), proj=(1, None, 1))
                        tAsA, tAgA = cpasync.tma_partition(atom, 0, cute.make_layout(1), sA_g,
                                                           cute.group_modes(thr_mma.partition_A(gA), 0, 3))
                        for k in cutlass.range(k0, k1, unroll=1):
                            ha = a_producer.acquire_and_advance()
                            cute.copy(atom, tAgA[(None, k)], tAsA[(None, ha.index)],
                                      tma_bar_ptr=ha.barrier, **self._wkw())
            self._pop()
            a_producer.tail()
        elif warp_idx == self.w_b:
            # token producer: x after the previous grid, act after the grid barrier
            if cutlass.const_expr(self.pdl):
                cute.arch.griddepcontrol_wait()
            self._push("b_loop1")
            for si in cutlass.range_constexpr(2):
                valid, tile, k0, k1, owner = self._seg(cl, 0, si)
                if valid == 1:
                    for k in cutlass.range(k0, k1, unroll=1):
                        hb = b_producer.acquire_and_advance()
                        cute.copy(tma_atom_b1, tBgB1[(None, k)], tBsB[(None, hb.index)], tma_bar_ptr=hb.barrier,
                                  **self._tkw())
            self._pop()
            self._push("grid_wait")
            cute.arch.mbarrier_wait(storage.bar_mbar.ptr, 0)
            tgt = cute.arch.load(storage.bar_target.ptr, cutlass.Int64)
            seen = cute.arch.load(c64.iterator, cutlass.Int64, sem="acquire", scope="gpu")
            spins = cutlass.Int32(0)
            while seen < tgt and spins < (1 << 22 if self.dbg else 1 << 30):
                seen = cute.arch.load(c64.iterator, cutlass.Int64, sem="acquire", scope="gpu")
                spins = spins + 1
            if cutlass.const_expr(self.dbg):
                dbase = SYNC_FLAGS + 2 * 37 * 4
                if seen < tgt:
                    cute.arch.store(sync.iterator + dbase + 0, 1000 + bidx)
                    cute.arch.store(sync.iterator + dbase + 1, cutlass.Int32(seen))
                    cute.arch.store(sync.iterator + dbase + 2, cutlass.Int32(tgt))
            cute.arch.fence_proxy("async.global")
            self._pop()
            self._push("b_loop2")
            for si in cutlass.range_constexpr(2):
                valid, tile, k0, k1, owner = self._seg(cl, 1, si)
                if valid == 1:
                    for k in cutlass.range(k0, k1, unroll=1):
                        hb = b_producer.acquire_and_advance()
                        cute.copy(tma_atom_b2, tBgB2[(None, k)], tBsB[(None, hb.index)], tma_bar_ptr=hb.barrier,
                                  **self._tkw())
            self._pop()
            b_producer.tail()
        elif warp_idx == self.w_mma:
            tmem.wait_for_alloc()
            tmem_ptr = tmem.retrieve_ptr(cutlass.Float32)
            tCtAcc = cute.make_tensor(tmem_ptr, tCtAcc_fake.layout)
            if is_leader:
                self._push("mma")
                for ph in cutlass.range_constexpr(2):
                    for si in cutlass.range_constexpr(2):
                        valid, tile, k0, k1, owner = self._seg(cl, ph, si)
                        if valid == 1:
                            acc_empty = acc_producer.acquire_and_advance()
                            acc = tCtAcc[(None, None, None, acc_empty.index)]
                            tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
                            for k in cutlass.range(k0, k1, unroll=1):
                                ha = a_consumer.wait_and_advance()
                                hb = b_consumer.wait_and_advance()
                                for kb in cutlass.range_constexpr(cute.size(tCrA, mode=[2])):
                                    cute.gemm(tiled_mma, acc, tCrA[(None, None, kb, ha.index)],
                                              tCrB[(None, None, kb, hb.index)], acc)
                                    tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                                ha.release()
                                hb.release()
                            acc_empty.commit()
                self._pop()
        elif warp_idx < self.ew:
            if warp_idx == 0:
                # this launch's epoch: after the previous grid, so launches never interleave on the counters
                if cutlass.const_expr(self.pdl):
                    cute.arch.griddepcontrol_wait()
            tmem.allocate(self.tmem_cols)
            tmem.wait_for_alloc()
            tmem_ptr = tmem.retrieve_ptr(cutlass.Float32)
            tCtAcc = cute.make_tensor(tmem_ptr, tCtAcc_fake.layout)
            epoch = cutlass.Int32(0)
            if tidx == 0:
                epoch = cute.arch.atomic_add(sync.iterator + 2 + bidx, cutlass.Int32(1), sem="relaxed",
                                             scope="gpu") + 1
            T = self.epi_cols
            lane = tidx % 128                                 # TMEM lane = accumulator row of this thread
            part = tidx // 128
            nparts = self.ew // 4
            n_chunks = self.nh // T
            epi_tile = (128, T)
            t2r_atom = cute.make_copy_atom(tcgen05.Ld32x32bOp(getattr(tcgen05.Repetition, f"x{T}")),
                                           cutlass.Float32)
            cAcc_epi = cute.flat_divide(cute.make_identity_tensor((128, self.nh)), epi_tile)
            rGU = cute.make_rmem_tensor(cute.make_layout(T), cutlass.BFloat16)
            rP = cute.make_rmem_tensor(cute.make_layout(T), cutlass.Float32)
            rg8 = cute.make_rmem_tensor(cute.make_layout(8), cutlass.BFloat16)
            ru8 = cute.make_rmem_tensor(cute.make_layout(8), cutlass.BFloat16)
            for ph in cutlass.range_constexpr(2):
                KB = self.kb1 if ph == 0 else self.kb2
                u = self.u1 if ph == 0 else self.u2
                for si in cutlass.range_constexpr(2):
                    valid, tile, k0, k1, owner = self._seg(cl, ph, si)
                    if valid == 1:
                        acc_full = acc_consumer.wait_and_advance()
                        if cutlass.const_expr(self.dbg):
                            if tidx == 0:
                                tl = SYNC_FLAGS + 2 * 37 * 4 + 8 + bidx * 8 + ph * 4 + si * 2
                                cute.arch.store(sync.iterator + tl, cutlass.Int32(cute.arch.globaltimer_lo() >> 10))
                        acc = tCtAcc[(None, None, None, acc_full.index)]
                        acc_l = acc.layout
                        tAcc = cute.make_tensor(acc.iterator, cute.make_layout(
                            (acc_l.shape[0][0], acc_l.shape[0][1]), stride=(acc_l.stride[0][0], acc_l.stride[0][1])))
                        tAcc_epi = cute.flat_divide(tAcc, epi_tile)
                        tiled_t2r = tcgen05.make_tmem_copy(t2r_atom, tAcc_epi[(None, None, 0, 0)])
                        thr_t2r = tiled_t2r.get_slice(lane)
                        tTR_tAcc = thr_t2r.partition_S(tAcc_epi)
                        tTR_cAcc = thr_t2r.partition_D(cAcc_epi)
                        tTR_rAcc = cute.make_rmem_tensor(tTR_cAcc[(None, None, None, 0, 0)].shape, cutlass.Float32)
                        rAcc = cute.make_tensor(tTR_rAcc.iterator, cute.make_layout(T))
                        if owner == 0:
                            # partial: fp32 TMEM -> workspace slot (ph, cl, rank), then the flag
                            self._push("partial")
                            slot = (ph * self.n_cl + cl) * 4 + rank
                            for c in cutlass.range(part, n_chunks, nparts, unroll=1):
                                cute.copy(tiled_t2r, tTR_tAcc[(None, None, None, 0, c)], tTR_rAcc)
                                cute.autovec_copy(rAcc, cute.local_tile(mWs[(slot, lane, None)], (T,), (c,)))
                            cute.arch.fence_view_async_tmem_load()
                            epi_barrier.arrive_and_wait()
                            if tidx == 0:
                                cute.arch.fence_acq_rel_gpu()
                                cute.arch.store(sync.iterator + SYNC_FLAGS + slot, epoch, sem="release",
                                                scope="gpu")
                            self._pop()
                        else:
                            # owner: wait for the other contributors' partials of this tile
                            self._push("fixup_wait")
                            c_first = (tile * KB) // u
                            if tidx == 0:
                                for cc in cutlass.range(c_first, cl, unroll=1):
                                    fl = sync.iterator + SYNC_FLAGS + (ph * self.n_cl + cc) * 4 + rank
                                    seen_f = cute.arch.load(fl, cutlass.Int32, sem="acquire", scope="gpu")
                                    spins = cutlass.Int32(0)
                                    while seen_f != epoch and spins < (1 << 22 if self.dbg else 1 << 30):
                                        seen_f = cute.arch.load(fl, cutlass.Int32, sem="acquire", scope="gpu")
                                        spins = spins + 1
                                    if cutlass.const_expr(self.dbg):
                                        if seen_f != epoch:
                                            dbase = SYNC_FLAGS + 2 * 37 * 4
                                            cute.arch.store(sync.iterator + dbase + 4, 2000 + bidx)
                                            cute.arch.store(sync.iterator + dbase + 5, seen_f)
                                            cute.arch.store(sync.iterator + dbase + 6, epoch)
                                            cute.arch.store(sync.iterator + dbase + 7, cc * 100 + ph)
                            epi_barrier.arrive_and_wait()
                            self._pop()
                            self._push("epilogue")
                            for c in cutlass.range(part, n_chunks, nparts, unroll=1):
                                cute.copy(tiled_t2r, tTR_tAcc[(None, None, None, 0, c)], tTR_rAcc)
                                for cc in cutlass.range(c_first, cl, unroll=1):
                                    sl = (ph * self.n_cl + cc) * 4 + rank
                                    cute.autovec_copy(cute.local_tile(mWs[(sl, lane, None)], (T,), (c,)), rP)
                                    for i in cutlass.range_constexpr(T):
                                        rAcc[i] = rAcc[i] + rP[i]
                                if cutlass.const_expr(ph == 0):
                                    rGU.store(rAcc.load().to(cutlass.BFloat16))
                                    cute.autovec_copy(rGU, cute.local_tile(sStage[(lane, None)], (T,), (c,)))
                                else:
                                    for i in cutlass.range_constexpr(T):
                                        sOut2[(c * T + i, lane, 0)] = rAcc[i].to(cutlass.BFloat16)
                            b_col = 2 * tile + v
                            if cutlass.const_expr(ph == 0):
                                epi_barrier.arrive_and_wait()
                                # SiTU: thread -> (act column ja of the 64, every (ew*32/64)-th group of 8 tokens)
                                ja = tidx % 64
                                qa = tidx // 64
                                for grp in cutlass.range(qa, self.nh // 8, self.ew * 32 // 64, unroll=1):
                                    cute.autovec_copy(cute.local_tile(sStage[(ja, None)], (8,), (grp,)), rg8)
                                    cute.autovec_copy(cute.local_tile(sStage[(64 + ja, None)], (8,), (grp,)), ru8)
                                    for i in cutlass.range_constexpr(8):
                                        sOut1[(grp * 8 + i, ja, 0)] = _situ_bf16x8(rg8, ru8, i)
                            cute.arch.fence_proxy("async.shared", space="cta")
                            epi_barrier.arrive_and_wait()
                            if tidx == 0:
                                if nhalf * self.nh < self.n_tok:
                                    if cutlass.const_expr(ph == 0):
                                        gO1 = cute.local_tile(mO1, (self.nh, 64), (nhalf, b_col))
                                        tO1s, tO1g = cpasync.tma_partition(
                                            tma_atom_o1, 0, cute.make_layout(1), cute.group_modes(sOut1, 0, 2),
                                            cute.group_modes(gO1, 0, 2))
                                        cute.copy(tma_atom_o1, tO1s[(None, 0)], tO1g)
                                    else:
                                        gO2 = cute.local_tile(mO2, (self.nh, 128), (nhalf, b_col))
                                        tO2s, tO2g = cpasync.tma_partition(
                                            tma_atom_o2, 0, cute.make_layout(1), cute.group_modes(sOut2, 0, 2),
                                            cute.group_modes(gO2, 0, 2))
                                        cute.copy(tma_atom_o2, tO2s[(None, 0)], tO2g)
                                cute.arch.cp_async_bulk_commit_group()
                                cute.arch.cp_async_bulk_wait_group(0, read=False)
                                if cutlass.const_expr(ph == 0):
                                    # publish act: TMA stores complete -> proxy fence -> release arrive
                                    cute.arch.fence_proxy("async.global")
                                    cute.arch.atomic_add(c64.iterator, cutlass.Int64(1), sem="release", scope="gpu")
                            epi_barrier.arrive_and_wait()
                            self._pop()
                        cute.arch.fence_view_async_tmem_load()
                        with cute.arch.elect_one():
                            acc_full.release()
                        if cutlass.const_expr(self.dbg):
                            if tidx == 0:
                                tl = SYNC_FLAGS + 2 * 37 * 4 + 8 + bidx * 8 + ph * 4 + si * 2 + 1
                                cute.arch.store(sync.iterator + tl, cutlass.Int32(cute.arch.globaltimer_lo() >> 10))
                if cutlass.const_expr(ph == 0):
                    # phase 1 done here: staging free; the token producer may wait for the grid barrier
                    if tidx == 0:
                        cute.arch.store(storage.bar_target.ptr, cutlass.Int64(epoch) * self.arrivals)
                        cute.arch.mbarrier_arrive(storage.bar_mbar.ptr)
            tmem.relinquish_alloc_permit()
            tmem.free(tmem_ptr)


HELP_SLOTS = 2 * (GU_ROWS // 128 + HIDDEN // 128)          # FusedHelp partial slots: (phase, pair-tile, v) = 244
HELP_WS = HELP_SLOTS * 128 * 256                          # fp32 elements (nh <= 256)


class FusedHelp:

    def __init__(self, n_tok: int, sa: int = 0, sb: int = 0, pdl: bool = True, ew: int = 8, wpol: str = "first",
                 tpol: str = "last", k1o: int = 101, k2o: int = 53, debug: str = ""):
        self.n_tok, self.pdl, self.ew = n_tok, pdl, ew
        assert wpol in ("", "first")                # weights: never a retention policy
        self.wpol, self.tpol = wpol, tpol
        self.iket = "iket" in debug
        self.nofence = "nofence" in debug
        self.nopart = "nopart" in debug
        self.notld = "notld" in debug
        self.px2 = SITU_X2[0]
        self.m_inst = 256
        self.n_pad = (n_tok + 31) // 32 * 32
        self.nh = self.n_pad // 2
        assert self.nh <= 256
        self.n_ctas = 148
        self.t1, self.t2 = GU_ROWS // 256, HIDDEN // 256       # 33, 28 row-tiles
        self.kb1, self.kb2 = HIDDEN // BK, INTER // BK         # 112, 66
        self.k1o, self.k2o = k1o, k2o
        # helper loads (k-blocks): phase 1 <= 9 (112 - k1o), phase 2 <= 4 (66 - k2o); keep them below the owners'
        assert 9 * (self.kb1 - k1o) <= k1o and 4 * (self.kb2 - k2o) <= k2o
        self.arrivals = 4 * self.t1                            # 132
        self.mma_tiler = (self.m_inst, self.nh, BK)
        self.acc_alloc = max(32, 1 << (self.nh - 1).bit_length())
        self.tmem_cols = 2 * self.acc_alloc
        assert self.tmem_cols <= 512
        self.epi_cols = 32 if self.nh % 32 == 0 else 16
        self.n_chunks = self.nh // self.epi_cols
        self.my_chunks = -(-self.n_chunks // (ew // 4))     # chunks per epilogue thread (registers for partials)
        self.stage_row = self.nh + 8
        self.stage_bytes = 128 * self.stage_row * 2
        self.out1_bytes = self.nh * 64 * 2
        self.out2_bytes = self.nh * 128 * 2
        self.a_stage = 128 * BK * 2
        self.b_stage = (self.nh // 2) * BK * 2
        budget = SMEM_LIMIT - 4096
        tsa, tsb = NSPLIT_STAGES[min(NSPLIT_STAGES, key=lambda n: abs(n - self.n_pad))]
        self.sb = sb or tsb
        need = max(self.stage_bytes + self.out1_bytes, self.out2_bytes)
        while self.sb * self.b_stage < need:
            self.sb += 1
        self.sa = min(sa or 32, (budget - self.sb * self.b_stage) // self.a_stage)
        self.ring_bytes = self.sa * self.a_stage + self.sb * self.b_stage
        assert self.sa >= 2 and self.ring_bytes <= budget, (self.sa, self.sb)
        self.slot_elems = 128 * self.nh
        self.w_mma, self.w_a, self.w_b, self.w_p = ew, ew + 1, ew + 2, ew + 3
        self.threads = 32 * (ew + 4)

    def _wkw(self):
        return {"cache_policy": cutlass.Int64(L2_POLICY[self.wpol])} if self.wpol else {}

    def _tkw(self):
        return {"cache_policy": cutlass.Int64(L2_POLICY[self.tpol])} if self.tpol else {}

    def _okw(self):
        for tok in self.dbg_tokens:
            if tok.startswith("opol"):
                return {"cache_policy": cutlass.Int64(L2_POLICY[tok[4:]])}
        return {}

    def _tkw2(self):
        for tok in self.dbg_tokens:
            if tok.startswith("apol"):
                return {"cache_policy": cutlass.Int64(L2_POLICY[tok[4:]])}
        return self._tkw()

    def _push(self, name):
        if self.iket:
            iket.range_push(name)

    def _pop(self):
        if self.iket:
            iket.range_pop()

    @cute.jit
    def _nseg(self, q, ph: cutlass.Constexpr):
        n = cutlass.Int32(1)
        if cutlass.const_expr(ph == 0):
            if q >= 66:
                n = cutlass.Int32(0 if self.k1o == self.kb1 else 8)
                if cutlass.const_expr(self.k1o < self.kb1):
                    if (q - 66) // 2 == 0:
                        n = cutlass.Int32(9)                  # team 0: row-tiles 0, 4, ..., 32
        else:
            if q >= 56:
                n = cutlass.Int32(3)
                if (q - 56) // 2 == 0:
                    n = cutlass.Int32(4)                      # team 0: row-tiles 0, 9, 18, 27
        return n

    @cute.jit
    def _seg(self, q, ph: cutlass.Constexpr, j):
        """Segment j of pair q in phase ph: (pair-tile p, k0, k1, owner) as Int32."""
        p = q
        k0 = cutlass.Int32(0)
        k1 = cutlass.Int32(self.k1o if ph == 0 else self.k2o)
        owner = cutlass.Int32(1)
        if cutlass.const_expr(ph == 0):
            if q >= 66:
                h = q - 66
                p = 2 * (h // 2 + 4 * j) + h % 2
                k0 = cutlass.Int32(self.k1o)
                k1 = cutlass.Int32(self.kb1)
                owner = cutlass.Int32(0)
        else:
            if q >= 56:
                h = q - 56
                p = 2 * (h // 2 + 9 * j) + h % 2
                k0 = cutlass.Int32(self.k2o)
                k1 = cutlass.Int32(self.kb2)
                owner = cutlass.Int32(0)
        return p, k0, k1, owner

    @cute.jit
    def __call__(self, w1: cute.Tensor, x: cute.Tensor, w2: cute.Tensor, act: cute.Tensor, out: cute.Tensor,
                 counter: cute.Tensor, ws: cute.Tensor, flags: cute.Tensor, stream):
        K1 = HIDDEN
        mA1 = cute.make_tensor(
            w1.iterator, cute.make_layout(((64, 2, INTER // 64), K1), stride=((K1, INTER * K1, 64 * K1), 1)))
        op = tcgen05.MmaF16BF16Op(
            cutlass.BFloat16, cutlass.Float32, (self.m_inst, self.nh, 16), tcgen05.CtaGroup.TWO,
            tcgen05.OperandSource.SMEM, tcgen05.OperandMajorMode.K, tcgen05.OperandMajorMode.K,
        )
        tiled_mma = cute.make_tiled_mma(op)
        cluster_layout_vmnk = cute.tiled_divide(cute.make_layout((2, 1, 1)), (tiled_mma.thr_id.shape,))
        a_smem_layout = sm100_utils.make_smem_layout_a(tiled_mma, self.mma_tiler, cutlass.BFloat16, self.sa)
        b_smem_layout = sm100_utils.make_smem_layout_b(tiled_mma, self.mma_tiler, cutlass.BFloat16, self.sb)
        a_one = cute.select(a_smem_layout, mode=[0, 1, 2])
        b_one = cute.select(b_smem_layout, mode=[0, 1, 2])
        g2s = cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.TWO)
        tma_atom_a1, tma_a1 = cute.nvgpu.make_tiled_tma_atom_A(g2s, mA1, a_one, self.mma_tiler, tiled_mma,
                                                               cluster_layout_vmnk.shape)
        tma_atom_a2, tma_a2 = cute.nvgpu.make_tiled_tma_atom_A(g2s, w2, a_one, self.mma_tiler, tiled_mma,
                                                               cluster_layout_vmnk.shape)
        tma_atom_b1, tma_b1 = cute.nvgpu.make_tiled_tma_atom_B(g2s, x, b_one, self.mma_tiler, tiled_mma,
                                                               cluster_layout_vmnk.shape)
        tma_atom_b2, tma_b2 = cute.nvgpu.make_tiled_tma_atom_B(g2s, act, b_one, self.mma_tiler, tiled_mma,
                                                               cluster_layout_vmnk.shape)
        self.tx_a = cute.size_in_bytes(cutlass.BFloat16, a_one) * 2
        self.tx_b = cute.size_in_bytes(cutlass.BFloat16, b_one) * 2
        s2g = cpasync.CopyBulkTensorTileS2GOp()
        tma_atom_o1, tma_o1 = cpasync.make_tiled_tma_atom(
            s2g, act, cute.make_layout((self.nh, 64), stride=(64, 1)), (self.nh, 64))
        tma_atom_o2, tma_o2 = cpasync.make_tiled_tma_atom(
            s2g, out, cute.make_layout((self.nh, 128), stride=(128, 1)), (self.nh, 128))
        # partial slot layout (chunk, group of 4 tokens, row, token in group): a thread writes / reads 16 B of its
        # row, a warp's 32 lanes (rows) 512 contiguous bytes
        T = self.epi_cols
        mWs = cute.make_tensor(ws.iterator, cute.make_layout((HELP_SLOTS, self.n_chunks, T // 4, 128, 4),
                                                              stride=(self.slot_elems, T * 128, 512, 4, 1)))
        self.kernel(tiled_mma, tma_atom_a1, tma_a1, tma_atom_a2, tma_a2, tma_atom_b1, tma_b1, tma_atom_b2, tma_b2,
                    tma_atom_o1, tma_o1, tma_atom_o2, tma_o2, counter, mWs, flags, a_smem_layout, b_smem_layout,
                    cluster_layout_vmnk).launch(
            grid=(self.n_ctas, 1, 1), block=(self.threads, 1, 1), cluster=(2, 1, 1), stream=stream,
            use_pdl=self.pdl,
        )

    @cute.kernel
    def kernel(self, tiled_mma: cute.TiledMma, tma_atom_a1: cute.CopyAtom, mA1: cute.Tensor,
               tma_atom_a2: cute.CopyAtom, mA2: cute.Tensor, tma_atom_b1: cute.CopyAtom, mB1: cute.Tensor,
               tma_atom_b2: cute.CopyAtom, mB2: cute.Tensor, tma_atom_o1: cute.CopyAtom, mO1: cute.Tensor,
               tma_atom_o2: cute.CopyAtom, mO2: cute.Tensor, counter: cute.Tensor, mWs: cute.Tensor,
               flags: cute.Tensor, a_smem_layout: cute.ComposedLayout, b_smem_layout: cute.ComposedLayout,
               cluster_layout_vmnk: cute.Layout):
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        v = bidx % 2
        q = bidx // 2
        is_leader = v == 0
        if cutlass.const_expr(self.pdl):
            cute.arch.griddepcontrol_launch_dependents()

        @cute.struct
        class SharedStorage:
            a_mbar: cute.struct.MemRange[cutlass.Int64, self.sa * 2]
            b_mbar: cute.struct.MemRange[cutlass.Int64, self.sb * 2]
            acc_mbar: cute.struct.MemRange[cutlass.Int64, 4]
            pub_mbar: cute.struct.MemRange[cutlass.Int64, 2 * 4]
            bar_mbar: cutlass.Int64
            ep_mbar: cutlass.Int64
            tmem_dealloc_mbar: cutlass.Int64
            tmem_holding: cutlass.Int32
            epoch: cutlass.Int32

        smem = utils.SmemAllocator()
        storage = smem.allocate(SharedStorage)
        ring = smem.allocate(self.ring_bytes, 1024)
        sA = cute.make_tensor(cute.recast_ptr(ring, a_smem_layout.inner, dtype=cutlass.BFloat16),
                              a_smem_layout.outer)
        bring = ring + self.sa * self.a_stage
        sB = cute.make_tensor(cute.recast_ptr(bring, b_smem_layout.inner, dtype=cutlass.BFloat16),
                              b_smem_layout.outer)
        # owner epilogue staging inside the token ring (idle while an owner epilogue runs)
        sStage = cute.make_tensor(cute.recast_ptr(bring, dtype=cutlass.BFloat16),
                                  cute.make_layout((128, self.nh), stride=(self.stage_row, 1)))
        sStageW = cute.make_tensor(cute.recast_ptr(bring, dtype=cutlass.Int32),
                                   cute.make_layout((128, self.nh // 2), stride=(self.stage_row // 2, 1)))
        sOut1 = cute.make_tensor(cute.recast_ptr(bring + self.stage_bytes, dtype=cutlass.BFloat16),
                                 cute.make_layout((self.nh, 64, 1), stride=(64, 1, self.nh * 64)))
        sOut2 = cute.make_tensor(cute.recast_ptr(bring, dtype=cutlass.BFloat16),
                                 cute.make_layout((self.nh, 128, 1), stride=(128, 1, self.nh * 128)))

        if warp_idx == self.w_a:
            cpasync.prefetch_descriptor(tma_atom_a1)
            cpasync.prefetch_descriptor(tma_atom_a2)
        if warp_idx == self.w_b:
            cpasync.prefetch_descriptor(tma_atom_b1)
            cpasync.prefetch_descriptor(tma_atom_b2)
        if warp_idx == 0:
            cpasync.prefetch_descriptor(tma_atom_o1)
            cpasync.prefetch_descriptor(tma_atom_o2)
            with cute.arch.elect_one():
                cute.arch.mbarrier_init(storage.bar_mbar.ptr, 1)
                cute.arch.mbarrier_init(storage.ep_mbar.ptr, 1)
            cute.arch.mbarrier_init_fence()

        a_producer, a_consumer = pipeline.PipelineTmaUmma.create(
            num_stages=self.sa,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            tx_count=self.tx_a, barrier_storage=storage.a_mbar.data_ptr(),
            cta_layout_vmnk=cluster_layout_vmnk, mcast_mode_mn=(1, 0), defer_sync=True,
        ).make_participants()
        b_producer, b_consumer = pipeline.PipelineTmaUmma.create(
            num_stages=self.sb,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            tx_count=self.tx_b, barrier_storage=storage.b_mbar.data_ptr(),
            cta_layout_vmnk=cluster_layout_vmnk, mcast_mode_mn=(1, 0), defer_sync=True,
        ).make_participants()
        acc_producer, acc_consumer = pipeline.PipelineUmmaAsync.create(
            num_stages=2,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 2 * self.ew),   # one per warp, both CTAs
            barrier_storage=storage.acc_mbar.data_ptr(),
            cta_layout_vmnk=cluster_layout_vmnk, defer_sync=True,
        ).make_participants()
        # epilogue threads (partial stored) -> publisher warp (fence + flag)
        pub_producer, pub_consumer = pipeline.PipelineAsync.create(
            num_stages=4,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 32 * self.ew),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1),
            barrier_storage=storage.pub_mbar.data_ptr(), defer_sync=True,
        ).make_participants()
        tmem_alloc_barrier = pipeline.NamedBarrier(barrier_id=1, num_threads=32 * (self.ew + 1))
        epi_barrier = pipeline.NamedBarrier(barrier_id=2, num_threads=32 * self.ew)
        tmem = utils.TmemAllocator(storage.tmem_holding.ptr, barrier_for_retrieve=tmem_alloc_barrier,
                                   allocator_warp_id=0, is_two_cta=True,
                                   two_cta_tmem_dealloc_mbar_ptr=storage.tmem_dealloc_mbar.ptr)
        pipeline.pipeline_init_arrive(cluster_shape_mn=cluster_layout_vmnk, is_relaxed=True)

        thr_mma = tiled_mma.get_slice(v)
        tCrA = tiled_mma.make_fragment_A(sA)
        tCrB = tiled_mma.make_fragment_B(sB)
        acc_shape = tiled_mma.partition_shape_C(self.mma_tiler[:2])
        tCtAcc_fake = tiled_mma.make_fragment_C(cute.append(acc_shape, 2))
        sA_g = cute.group_modes(sA, 0, 3)
        sB_g = cute.group_modes(sB, 0, 3)
        c64 = cute.make_tensor(cute.recast_ptr(counter.iterator, dtype=cutlass.Int64), cute.make_layout(1))

        pipeline.pipeline_init_wait(cluster_shape_mn=cluster_layout_vmnk)
        ep_epi = cutlass.Int32(0)
        ep_pub = cutlass.Int32(0)

        if warp_idx == self.w_a:
            # weight producer: this pair's segments of both phases back to back
            self._push("a_loop")
            for ph in cutlass.range_constexpr(2):
                mA = mA1 if ph == 0 else mA2
                atom = tma_atom_a1 if ph == 0 else tma_atom_a2
                for j in cutlass.range(self._nseg(q, ph), unroll=1):
                    p, k0, k1, owner = self._seg(q, ph, j)
                    gA = cute.local_tile(mA, self.mma_tiler, (p // 2, 0, None), proj=(1, None, 1))
                    tAsA, tAgA = cpasync.tma_partition(atom, 0, cute.make_layout(1), sA_g,
                                                       cute.group_modes(thr_mma.partition_A(gA), 0, 3))
                    for k in cutlass.range(k0, k1, unroll=1):
                        ha = a_producer.acquire_and_advance()
                        cute.copy(atom, tAgA[(None, k)], tAsA[(None, ha.index)], tma_bar_ptr=ha.barrier,
                                  **self._wkw())
            self._pop()
            a_producer.tail()
        elif warp_idx == self.w_b:
            # token producer: x after the previous grid, act after the grid barrier
            if cutlass.const_expr(self.pdl):
                cute.arch.griddepcontrol_wait()
            # every earlier launch's arrivals are visible (previous grid complete), none of this launch's yet
            ep_tp = cutlass.Int32(cute.arch.load(c64.iterator, cutlass.Int64, sem="relaxed", scope="gpu")
                                  // self.arrivals + 1)
            with cute.arch.elect_one():
                cute.arch.store(storage.epoch.ptr, ep_tp)
                cute.arch.mbarrier_arrive(storage.ep_mbar.ptr)
            self._push("b_loop1")
            for j in cutlass.range(self._nseg(q, 0), unroll=1):
                p, k0, k1, owner = self._seg(q, 0, j)
                gB = cute.local_tile(mB1, self.mma_tiler, (0, p % 2, None), proj=(None, 1, 1))
                tBsB, tBgB = cpasync.tma_partition(tma_atom_b1, 0, cute.make_layout(1), sB_g,
                                                   cute.group_modes(thr_mma.partition_B(gB), 0, 3))
                for k in cutlass.range(k0, k1, unroll=1):
                    hb = b_producer.acquire_and_advance()
                    cute.copy(tma_atom_b1, tBgB[(None, k)], tBsB[(None, hb.index)], tma_bar_ptr=hb.barrier,
                              **self._tkw())
            self._pop()
            self._push("grid_wait")
            if q < 66:
                # phase-1 owners: the act loads reuse the token ring, the epilogue staging must be done with it
                cute.arch.mbarrier_wait(storage.bar_mbar.ptr, 0)
            tgt = cutlass.Int64(ep_tp) * self.arrivals
            seen = cute.arch.load(c64.iterator, cutlass.Int64, sem="acquire", scope="gpu")
            while seen < tgt:
                seen = cute.arch.load(c64.iterator, cutlass.Int64, sem="acquire", scope="gpu")
            cute.arch.fence_proxy("async.global")
            self._pop()
            self._push("b_loop2")
            for j in cutlass.range(self._nseg(q, 1), unroll=1):
                p, k0, k1, owner = self._seg(q, 1, j)
                gB = cute.local_tile(mB2, self.mma_tiler, (0, p % 2, None), proj=(None, 1, 1))
                tBsB, tBgB = cpasync.tma_partition(tma_atom_b2, 0, cute.make_layout(1), sB_g,
                                                   cute.group_modes(thr_mma.partition_B(gB), 0, 3))
                for k in cutlass.range(k0, k1, unroll=1):
                    hb = b_producer.acquire_and_advance()
                    cute.copy(tma_atom_b2, tBgB[(None, k)], tBsB[(None, hb.index)], tma_bar_ptr=hb.barrier,
                              **self._tkw())
            self._pop()
            b_producer.tail()
        elif warp_idx == self.w_mma:
            tmem.wait_for_alloc()
            tmem_ptr = tmem.retrieve_ptr(cutlass.Float32)
            tCtAcc = cute.make_tensor(tmem_ptr, tCtAcc_fake.layout)
            if is_leader:
                for ph in cutlass.range_constexpr(2):
                    self._push("mma1" if ph == 0 else "mma2")
                    for j in cutlass.range(self._nseg(q, ph), unroll=1):
                        p, k0, k1, owner = self._seg(q, ph, j)
                        self._push("acc_free")
                        acc_empty = acc_producer.acquire_and_advance()
                        self._pop()
                        acc = tCtAcc[(None, None, None, acc_empty.index)]
                        tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
                        for k in cutlass.range(k0, k1, unroll=1):
                            self._push("wait_a")
                            ha = a_consumer.wait_and_advance()
                            self._pop()
                            self._push("wait_b")
                            hb = b_consumer.wait_and_advance()
                            self._pop()
                            for kb in cutlass.range_constexpr(cute.size(tCrA, mode=[2])):
                                cute.gemm(tiled_mma, acc, tCrA[(None, None, kb, ha.index)],
                                          tCrB[(None, None, kb, hb.index)], acc)
                                tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                            ha.release()
                            hb.release()
                        acc_empty.commit()
                    self._pop()
        elif warp_idx < self.ew:
            tmem.allocate(self.tmem_cols)
            tmem.wait_for_alloc()
            tmem_ptr = tmem.retrieve_ptr(cutlass.Float32)
            tCtAcc = cute.make_tensor(tmem_ptr, tCtAcc_fake.layout)
            T = self.epi_cols
            lane = tidx % 128                                 # TMEM lane = accumulator row of this thread
            part = tidx // 128
            nparts = self.ew // 4
            n_chunks = self.n_chunks
            epi_tile = (128, T)
            t2r_atom = cute.make_copy_atom(tcgen05.Ld32x32bOp(getattr(tcgen05.Repetition, f"x{T}")),
                                           cutlass.Float32)
            cAcc_epi = cute.flat_divide(cute.make_identity_tensor((128, self.nh)), epi_tile)
            rGU = cute.make_rmem_tensor(cute.make_layout(T), cutlass.BFloat16)
            rP = cute.make_rmem_tensor(cute.make_layout((4, T // 4, self.my_chunks)), cutlass.Float32)
            rg8 = cute.make_rmem_tensor(cute.make_layout(8), cutlass.BFloat16)
            ru8 = cute.make_rmem_tensor(cute.make_layout(8), cutlass.BFloat16)
            rgw = cute.make_rmem_tensor(cute.make_layout(4), cutlass.Int32)
            ruw = cute.make_rmem_tensor(cute.make_layout(4), cutlass.Int32)
            cute.arch.mbarrier_wait(storage.ep_mbar.ptr, 0)
            ep_epi = cute.arch.load(storage.epoch.ptr, cutlass.Int32)
            for ph in cutlass.range_constexpr(2):
                for j in cutlass.range(self._nseg(q, ph), unroll=1):
                    p, k0, k1, owner = self._seg(q, ph, j)
                    slot = (0 if ph == 0 else 2 * 2 * self.t1) + 2 * p + v
                    if cutlass.const_expr(not self.nopart and (ph == 1 or self.k1o < self.kb1)):
                        if owner == 1:
                            # the helper's partial of this pair-tile: flag, then registers (before the accumulator)
                            self._push("part_wait")
                            if tidx == 0:
                                seen_f = cute.arch.load(flags.iterator + slot, cutlass.Int32, sem="acquire",
                                                        scope="gpu")
                                while seen_f != ep_epi:
                                    seen_f = cute.arch.load(flags.iterator + slot, cutlass.Int32, sem="acquire",
                                                            scope="gpu")
                            epi_barrier.arrive_and_wait()
                            for ci in cutlass.range_constexpr(self.my_chunks):
                                c = part + ci * nparts
                                if c < n_chunks:
                                    for g in cutlass.range_constexpr(T // 4):
                                        cute.autovec_copy(mWs[(slot, c, g, lane, None)], rP[(None, g, ci)])
                            self._pop()
                    self._push("acc_wait")
                    acc_full = acc_consumer.wait_and_advance()
                    self._pop()
                    acc = tCtAcc[(None, None, None, acc_full.index)]
                    acc_l = acc.layout
                    tAcc = cute.make_tensor(acc.iterator, cute.make_layout(
                        (acc_l.shape[0][0], acc_l.shape[0][1]), stride=(acc_l.stride[0][0], acc_l.stride[0][1])))
                    tAcc_epi = cute.flat_divide(tAcc, epi_tile)
                    tiled_t2r = tcgen05.make_tmem_copy(t2r_atom, tAcc_epi[(None, None, 0, 0)])
                    thr_t2r = tiled_t2r.get_slice(lane)
                    tTR_tAcc = thr_t2r.partition_S(tAcc_epi)
                    tTR_cAcc = thr_t2r.partition_D(cAcc_epi)
                    tTR_rAcc = cute.make_rmem_tensor(tTR_cAcc[(None, None, None, 0, 0)].shape, cutlass.Float32)
                    rAcc = cute.make_tensor(tTR_rAcc.iterator, cute.make_layout(T))
                    if owner == 1:
                        self._push("epilogue")
                        # 1. TMEM + partial -> bf16 -> SMEM
                        for ci in cutlass.range_constexpr(self.my_chunks):
                            c = part + ci * nparts
                            if c < n_chunks:
                                cute.copy(tiled_t2r, tTR_tAcc[(None, None, None, 0, c)], tTR_rAcc)
                                if cutlass.const_expr(ph == 1 or self.k1o < self.kb1):
                                    for i in cutlass.range_constexpr(T):
                                        rAcc[i] = rAcc[i] + rP[(i % 4, i // 4, ci)]
                                if cutlass.const_expr(ph == 0):
                                    rGU.store(rAcc.load().to(cutlass.BFloat16))
                                    cute.autovec_copy(rGU, cute.local_tile(sStage[(lane, None)], (T,), (c,)))
                                else:
                                    for i in cutlass.range_constexpr(T):
                                        sOut2[(c * T + i, lane, 0)] = rAcc[i].to(cutlass.BFloat16)
                        cute.arch.fence_view_async_tmem_load()
                        with cute.arch.elect_one():
                            acc_full.release()
                        nhalf = p % 2
                        b_col = 2 * (p // 2) + v
                        if cutlass.const_expr(ph == 0):
                            epi_barrier.arrive_and_wait()
                            self._push("situ")
                            # 2. SiTU: thread -> (act column ja of the 64, every (ew*32/64)-th group of 8 tokens)
                            ja = tidx % 64
                            qa = tidx // 64
                            for grp in cutlass.range(qa, self.nh // 8, self.ew * 32 // 64, unroll=1):
                                if cutlass.const_expr(self.px2):
                                    cute.autovec_copy(cute.local_tile(sStageW[(ja, None)], (4,), (grp,)), rgw)
                                    cute.autovec_copy(cute.local_tile(sStageW[(64 + ja, None)], (4,), (grp,)), ruw)
                                    for i in cutlass.range_constexpr(4):
                                        w = _situ_x2(rgw[i], ruw[i])
                                        sOut1[(grp * 8 + 2 * i, ja, 0)] = _bf16_lo(w)
                                        sOut1[(grp * 8 + 2 * i + 1, ja, 0)] = _bf16_hi(w)
                                else:
                                    cute.autovec_copy(cute.local_tile(sStage[(ja, None)], (8,), (grp,)), rg8)
                                    cute.autovec_copy(cute.local_tile(sStage[(64 + ja, None)], (8,), (grp,)), ru8)
                                    for i in cutlass.range_constexpr(8):
                                        sOut1[(grp * 8 + i, ja, 0)] = _situ_bf16x8(rg8, ru8, i)
                            self._pop()
                        cute.arch.fence_proxy("async.shared", space="cta")
                        epi_barrier.arrive_and_wait()
                        self._push("store")
                        if tidx == 0:
                            if nhalf * self.nh < self.n_tok:
                                if cutlass.const_expr(ph == 0):
                                    gO1 = cute.local_tile(mO1, (self.nh, 64), (nhalf, b_col))
                                    tO1s, tO1g = cpasync.tma_partition(
                                        tma_atom_o1, 0, cute.make_layout(1), cute.group_modes(sOut1, 0, 2),
                                        cute.group_modes(gO1, 0, 2))
                                    cute.copy(tma_atom_o1, tO1s[(None, 0)], tO1g)
                                else:
                                    gO2 = cute.local_tile(mO2, (self.nh, 128), (nhalf, b_col))
                                    tO2s, tO2g = cpasync.tma_partition(
                                        tma_atom_o2, 0, cute.make_layout(1), cute.group_modes(sOut2, 0, 2),
                                        cute.group_modes(gO2, 0, 2))
                                    cute.copy(tma_atom_o2, tO2s[(None, 0)], tO2g)
                            cute.arch.cp_async_bulk_commit_group()
                            # act must be globally complete before the barrier; out only has to leave SMEM
                            cute.arch.cp_async_bulk_wait_group(0, read=ph == 1)
                            if cutlass.const_expr(ph == 0):
                                # publish act: TMA stores complete -> proxy fence -> release arrive
                                cute.arch.fence_proxy("async.global")
                                cute.arch.atomic_add(c64.iterator, cutlass.Int64(1), sem="release", scope="gpu")
                                cute.arch.mbarrier_arrive(storage.bar_mbar.ptr)
                        self._pop()
                        epi_barrier.arrive_and_wait()
                        self._pop()
                    else:
                        # helper: fp32 TMEM -> workspace slot, then the flag (release)
                        self._push("partial")
                        # TMEM -> registers (all chunks), free the accumulator stage, then the stores
                        for ci in cutlass.range_constexpr(self.my_chunks):
                            c = part + ci * nparts
                            if c < n_chunks:
                                if cutlass.const_expr(not self.notld):
                                    cute.copy(tiled_t2r, tTR_tAcc[(None, None, None, 0, c)], tTR_rAcc)
                                for i in cutlass.range_constexpr(T):
                                    rP[(i % 4, i // 4, ci)] = rAcc[i]
                        cute.arch.fence_view_async_tmem_load()
                        with cute.arch.elect_one():
                            acc_full.release()
                        for ci in cutlass.range_constexpr(self.my_chunks):
                            c = part + ci * nparts
                            if c < n_chunks and not self.nopart:
                                for g in cutlass.range_constexpr(T // 4):
                                    cute.autovec_copy(rP[(None, g, ci)], mWs[(slot, c, g, lane, None)])
                        # every thread's arrive releases its own stores (CTA scope) to the publisher
                        hp = pub_producer.acquire_and_advance()
                        hp.commit()
                        self._pop()
            tmem.relinquish_alloc_permit()
            tmem.free(tmem_ptr)
        elif warp_idx == self.w_p:
            # publisher: per helper segment, wait for the epilogue threads' stores, then fence + flag
            cute.arch.mbarrier_wait(storage.ep_mbar.ptr, 0)
            ep_pub = cute.arch.load(storage.epoch.ptr, cutlass.Int32)
            for ph in cutlass.range_constexpr(2):
                for j in cutlass.range(self._nseg(q, ph), unroll=1):
                    p, k0, k1, owner = self._seg(q, ph, j)
                    if owner == 0:
                        slot = (0 if ph == 0 else 2 * 2 * self.t1) + 2 * p + v
                        hc = pub_consumer.wait_and_advance()
                        with cute.arch.elect_one():
                            if cutlass.const_expr(not self.nofence):
                                cute.arch.fence_acq_rel_gpu()
                            cute.arch.store(flags.iterator + slot, ep_pub, sem="relaxed", scope="gpu")
                            hc.release()


H2_SLOTS = 2 * (HIDDEN // 128)                              # FusedMLP2H partial slots: (phase-2 pair-tile, v) = 112


class FusedMLP2H:

    def __init__(self, n_tok: int, sa: int = 0, sb: int = 0, pdl: bool = True, ew: int = 8, wpol: str = "first",
                 tpol: str = "last", k2o: int = 54, debug: str = ""):
        self.n_tok, self.pdl, self.ew = n_tok, pdl, ew
        assert wpol in ("", "first")                # weights: never a retention policy
        self.wpol, self.tpol = wpol, tpol
        self.iket = "iket" in debug
        self.px2 = SITU_X2[0]
        self.rows, self.m_inst = 64, 128
        self.n_pad = (n_tok + 15) // 16 * 16
        assert self.n_pad <= 256
        self.n_atom = self.n_pad
        self.n_ctas = 148
        self.n_p1 = GU_ROWS // self.rows                   # 132 phase-1 CTAs
        self.n_own = HIDDEN // self.rows                   # 112 phase-2 owner CTAs
        self.arrivals = self.n_ctas
        self.bk = BK
        self.bka = 2 * BK
        self.kb1, self.kb2 = HIDDEN // BK, INTER // BK
        self.kb1a, self.kb2a = HIDDEN // self.bka, INTER // self.bka
        assert k2o % 2 == 0 and 0 < k2o < self.kb2
        self.k2o, self.k2oa = k2o, k2o // 2
        # helper loads <= 4 segments of (66 - k2o) k-blocks
        assert 4 * (self.kb2 - k2o) <= k2o + 16
        self.mma_tiler = (self.m_inst, self.n_pad, BK)
        self.mma_tiler_a = (self.m_inst, self.n_pad, self.bka)
        acc_cols = self.n_pad // 2                         # folded 2-CTA M=128 accumulator
        self.acc_alloc = max(32, 1 << (acc_cols - 1).bit_length())
        self.tmem_cols = 2 * self.acc_alloc
        assert self.tmem_cols <= 512
        self.epi_cols = next(c for c in (32, 16, 8) if acc_cols % c == 0)
        self.n_chunks = acc_cols // self.epi_cols
        self.my_chunks = -(-self.n_chunks // (ew // 4))
        self.slot_elems = 128 * acc_cols
        self.h = self.rows // 2
        self.stage_row = self.n_pad + 8
        self.stage_bytes = self.rows * self.stage_row * 2
        self.out1_bytes = self.n_pad * self.h * 2
        self.out2_bytes = self.n_pad * self.rows * 2
        self.ts = self.n_pad
        self.a_stage = self.rows * self.bka * 2
        self.b_stage = (self.n_pad // 2) * BK * 2
        budget = SMEM_LIMIT - 4096
        key = min(STAGES, key=lambda n: abs(n - self.n_pad))
        tsa, tsb = STAGES[key]
        tsb = WK2_SB.get(key, tsb)
        self.sb = sb or tsb
        need = max(self.stage_bytes + self.out1_bytes, self.out2_bytes)
        while self.sb * self.b_stage < need:
            self.sb += 1
        self.sa = min(sa or 32, (budget - self.sb * self.b_stage) // self.a_stage)
        self.ring_bytes = self.sa * self.a_stage + self.sb * self.b_stage
        assert self.sa >= 2 and self.ring_bytes <= budget, (self.sa, self.sb)
        # warps 0 .. ew-1 epilogue, ew MMA, ew+1 weights, ew+2 tokens, ew+3 partial publisher
        self.w_mma, self.w_a, self.w_b, self.w_p = ew, ew + 1, ew + 2, ew + 3
        self.threads = 32 * (ew + 4)

    def _wkw(self):
        return {"cache_policy": cutlass.Int64(L2_POLICY[self.wpol])} if self.wpol else {}

    def _tkw(self):
        return {"cache_policy": cutlass.Int64(L2_POLICY[self.tpol])} if self.tpol else {}

    def _okw(self):
        for tok in self.dbg_tokens:
            if tok.startswith("opol"):
                return {"cache_policy": cutlass.Int64(L2_POLICY[tok[4:]])}
        return {}

    def _tkw2(self):
        for tok in self.dbg_tokens:
            if tok.startswith("apol"):
                return {"cache_policy": cutlass.Int64(L2_POLICY[tok[4:]])}
        return self._tkw()

    def _push(self, name):
        if self.iket:
            iket.range_push(name)

    def _pop(self):
        if self.iket:
            iket.range_pop()

    @cute.jit
    def _nseg2(self, q):
        n = cutlass.Int32(1)
        if q >= 56:
            n = cutlass.Int32(3)
            if q - 56 < 2:
                n = cutlass.Int32(4)                       # helpers 0, 1: row-tiles h, h + 18, h + 36, h + 54
        return n

    @cute.jit
    def _seg2(self, q, j):
        """Phase-2 segment j of pair q: (row-tile p, first weight stage, end weight stage, owner)."""
        p = q
        a0 = cutlass.Int32(0)
        a1 = cutlass.Int32(self.k2oa)
        owner = cutlass.Int32(1)
        if q >= 56:
            p = q - 56 + 18 * j
            a0 = cutlass.Int32(self.k2oa)
            a1 = cutlass.Int32(self.kb2a)
            owner = cutlass.Int32(0)
        return p, a0, a1, owner

    @cute.jit
    def __call__(self, w1: cute.Tensor, x: cute.Tensor, w2: cute.Tensor, act: cute.Tensor, out: cute.Tensor,
                 counter: cute.Tensor, ws: cute.Tensor, flags: cute.Tensor, stream):
        K1 = HIDDEN
        h = self.h
        mA1 = cute.make_tensor(
            w1.iterator, cute.make_layout(((h, 2, INTER // h), K1), stride=((K1, INTER * K1, h * K1), 1)))
        op = tcgen05.MmaF16BF16Op(
            cutlass.BFloat16, cutlass.Float32, (self.m_inst, self.n_atom, 16), tcgen05.CtaGroup.TWO,
            tcgen05.OperandSource.SMEM, tcgen05.OperandMajorMode.K, tcgen05.OperandMajorMode.K,
        )
        tiled_mma = cute.make_tiled_mma(op)
        cluster_layout_vmnk = cute.tiled_divide(cute.make_layout((2, 1, 1)), (tiled_mma.thr_id.shape,))
        a_smem_layout = sm100_utils.make_smem_layout_a(tiled_mma, self.mma_tiler_a, cutlass.BFloat16, self.sa)
        b_smem_layout = sm100_utils.make_smem_layout_b(tiled_mma, self.mma_tiler, cutlass.BFloat16, self.sb)
        a_one = cute.select(a_smem_layout, mode=[0, 1, 2])
        b_one = cute.select(b_smem_layout, mode=[0, 1, 2])
        g2s = cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.TWO)
        tma_atom_a1, tma_a1 = cute.nvgpu.make_tiled_tma_atom_A(g2s, mA1, a_one, self.mma_tiler_a, tiled_mma,
                                                               cluster_layout_vmnk.shape)
        tma_atom_a2, tma_a2 = cute.nvgpu.make_tiled_tma_atom_A(g2s, w2, a_one, self.mma_tiler_a, tiled_mma,
                                                               cluster_layout_vmnk.shape)
        tma_atom_b1, tma_b1 = cute.nvgpu.make_tiled_tma_atom_B(g2s, x, b_one, self.mma_tiler, tiled_mma,
                                                               cluster_layout_vmnk.shape)
        tma_atom_b2, tma_b2 = cute.nvgpu.make_tiled_tma_atom_B(g2s, act, b_one, self.mma_tiler, tiled_mma,
                                                               cluster_layout_vmnk.shape)
        self.tx_a = cute.size_in_bytes(cutlass.BFloat16, a_one) * 2
        self.tx_b = cute.size_in_bytes(cutlass.BFloat16, b_one) * 2
        s2g = cpasync.CopyBulkTensorTileS2GOp()
        tma_atom_o1, tma_o1 = cpasync.make_tiled_tma_atom(
            s2g, act, cute.make_layout((self.ts, h), stride=(h, 1)), (self.ts, h))
        tma_atom_o2, tma_o2 = cpasync.make_tiled_tma_atom(
            s2g, out, cute.make_layout((self.ts, self.rows), stride=(self.rows, 1)), (self.ts, self.rows))
        T = self.epi_cols
        # partial slot layout (chunk, group of 4 tokens, TMEM lane, token in group): 16-B accesses per thread
        mWs = cute.make_tensor(ws.iterator, cute.make_layout((H2_SLOTS, self.n_chunks, T // 4, 128, 4),
                                                              stride=(self.slot_elems, T * 128, 512, 4, 1)))
        self.kernel(tiled_mma, tma_atom_a1, tma_a1, tma_atom_a2, tma_a2, tma_atom_b1, tma_b1, tma_atom_b2, tma_b2,
                    tma_atom_o1, tma_o1, tma_atom_o2, tma_o2, counter, mWs, flags, a_smem_layout, b_smem_layout,
                    cluster_layout_vmnk).launch(
            grid=(self.n_ctas, 1, 1), block=(self.threads, 1, 1), cluster=(2, 1, 1), stream=stream,
            use_pdl=self.pdl,
        )

    @cute.kernel
    def kernel(self, tiled_mma: cute.TiledMma, tma_atom_a1: cute.CopyAtom, mA1: cute.Tensor,
               tma_atom_a2: cute.CopyAtom, mA2: cute.Tensor, tma_atom_b1: cute.CopyAtom, mB1: cute.Tensor,
               tma_atom_b2: cute.CopyAtom, mB2: cute.Tensor, tma_atom_o1: cute.CopyAtom, mO1: cute.Tensor,
               tma_atom_o2: cute.CopyAtom, mO2: cute.Tensor, counter: cute.Tensor, mWs: cute.Tensor,
               flags: cute.Tensor, a_smem_layout: cute.ComposedLayout, b_smem_layout: cute.ComposedLayout,
               cluster_layout_vmnk: cute.Layout):
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        v = bidx % 2
        q = bidx // 2
        is_leader = v == 0
        has1 = bidx < self.n_p1                            # this CTA (and its pair) runs phase 1
        if cutlass.const_expr(self.pdl):
            cute.arch.griddepcontrol_launch_dependents()

        @cute.struct
        class SharedStorage:
            a_mbar: cute.struct.MemRange[cutlass.Int64, self.sa * 2]
            b_mbar: cute.struct.MemRange[cutlass.Int64, self.sb * 2]
            acc_mbar: cute.struct.MemRange[cutlass.Int64, 4]
            pub_mbar: cute.struct.MemRange[cutlass.Int64, 2 * 4]
            bar_mbar: cutlass.Int64
            tmem_dealloc_mbar: cutlass.Int64
            bar_target: cutlass.Int64
            tmem_holding: cutlass.Int32

        smem = utils.SmemAllocator()
        storage = smem.allocate(SharedStorage)
        h = self.h
        ring = smem.allocate(self.ring_bytes, 1024)
        sA = cute.make_tensor(cute.recast_ptr(ring, a_smem_layout.inner, dtype=cutlass.BFloat16),
                              a_smem_layout.outer)
        bring = ring + self.sa * self.a_stage
        sB = cute.make_tensor(cute.recast_ptr(bring, b_smem_layout.inner, dtype=cutlass.BFloat16),
                              b_smem_layout.outer)
        # epilogue staging inside the token ring (idle while an epilogue runs)
        sStage = cute.make_tensor(cute.recast_ptr(bring, dtype=cutlass.BFloat16),
                                  cute.make_layout((self.rows, self.n_pad), stride=(self.stage_row, 1)))
        sStageW = cute.make_tensor(cute.recast_ptr(bring, dtype=cutlass.Int32),
                                   cute.make_layout((self.rows, self.n_pad // 2), stride=(self.stage_row // 2, 1)))
        sOut1 = cute.make_tensor(cute.recast_ptr(bring + self.stage_bytes, dtype=cutlass.BFloat16),
                                 cute.make_layout((self.ts, h, 1), stride=(h, 1, self.ts * h)))
        sOut2 = cute.make_tensor(cute.recast_ptr(bring, dtype=cutlass.BFloat16),
                                 cute.make_layout((self.ts, self.rows, 1), stride=(self.rows, 1, self.ts * self.rows)))

        if warp_idx == self.w_a:
            cpasync.prefetch_descriptor(tma_atom_a1)
            cpasync.prefetch_descriptor(tma_atom_a2)
        if warp_idx == self.w_b:
            cpasync.prefetch_descriptor(tma_atom_b1)
            cpasync.prefetch_descriptor(tma_atom_b2)
        if warp_idx == 0:
            cpasync.prefetch_descriptor(tma_atom_o1)
            cpasync.prefetch_descriptor(tma_atom_o2)
            with cute.arch.elect_one():
                cute.arch.mbarrier_init(storage.bar_mbar.ptr, 1)
            cute.arch.mbarrier_init_fence()

        a_producer, a_consumer = pipeline.PipelineTmaUmma.create(
            num_stages=self.sa,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            tx_count=self.tx_a, barrier_storage=storage.a_mbar.data_ptr(),
            cta_layout_vmnk=cluster_layout_vmnk, mcast_mode_mn=(1, 0), defer_sync=True,
        ).make_participants()
        b_producer, b_consumer = pipeline.PipelineTmaUmma.create(
            num_stages=self.sb,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            tx_count=self.tx_b, barrier_storage=storage.b_mbar.data_ptr(),
            cta_layout_vmnk=cluster_layout_vmnk, mcast_mode_mn=(1, 0), defer_sync=True,
        ).make_participants()
        # accumulator stages are reused by the helpers' segments: one release per epilogue warp of both CTAs
        acc_producer, acc_consumer = pipeline.PipelineUmmaAsync.create(
            num_stages=2,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 2 * self.ew),
            barrier_storage=storage.acc_mbar.data_ptr(),
            cta_layout_vmnk=cluster_layout_vmnk, defer_sync=True,
        ).make_participants()
        # epilogue threads (partial stored) -> publisher warp (fence + flag)
        pub_producer, pub_consumer = pipeline.PipelineAsync.create(
            num_stages=4,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 32 * self.ew),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1),
            barrier_storage=storage.pub_mbar.data_ptr(), defer_sync=True,
        ).make_participants()
        tmem_alloc_barrier = pipeline.NamedBarrier(barrier_id=1, num_threads=32 * (self.ew + 1))
        epi_barrier = pipeline.NamedBarrier(barrier_id=2, num_threads=32 * self.ew)
        tmem = utils.TmemAllocator(storage.tmem_holding.ptr, barrier_for_retrieve=tmem_alloc_barrier,
                                   allocator_warp_id=0, is_two_cta=True,
                                   two_cta_tmem_dealloc_mbar_ptr=storage.tmem_dealloc_mbar.ptr)
        pipeline.pipeline_init_arrive(cluster_shape_mn=cluster_layout_vmnk, is_relaxed=True)

        thr_mma = tiled_mma.get_slice(v)
        gA1 = cute.local_tile(mA1, self.mma_tiler_a, (q, 0, None), proj=(1, None, 1))
        gB1 = cute.local_tile(mB1, self.mma_tiler, (0, 0, None), proj=(None, 1, 1))
        gB2 = cute.local_tile(mB2, self.mma_tiler, (0, 0, None), proj=(None, 1, 1))
        tCrA = tiled_mma.make_fragment_A(sA)
        tCrB = tiled_mma.make_fragment_B(sB)
        acc_shape = tiled_mma.partition_shape_C(self.mma_tiler[:2])
        tCtAcc_fake = tiled_mma.make_fragment_C(cute.append(acc_shape, 2))
        sA_g = cute.group_modes(sA, 0, 3)
        sB_g = cute.group_modes(sB, 0, 3)
        tAsA, tAgA1 = cpasync.tma_partition(tma_atom_a1, 0, cute.make_layout(1), sA_g,
                                            cute.group_modes(thr_mma.partition_A(gA1), 0, 3))
        tBsB, tBgB1 = cpasync.tma_partition(tma_atom_b1, 0, cute.make_layout(1), sB_g,
                                            cute.group_modes(thr_mma.partition_B(gB1), 0, 3))
        _, tBgB2 = cpasync.tma_partition(tma_atom_b2, 0, cute.make_layout(1), sB_g,
                                         cute.group_modes(thr_mma.partition_B(gB2), 0, 3))
        c64 = cute.make_tensor(cute.recast_ptr(counter.iterator, dtype=cutlass.Int64), cute.make_layout(1))
        nbk = self.bka // self.bk

        pipeline.pipeline_init_wait(cluster_shape_mn=cluster_layout_vmnk)

        if warp_idx == self.w_a:
            # weight producer: phase-1 weights (phase-1 CTAs), then this pair's phase-2 segments, back to back
            self._push("a_loop1")
            if has1:
                for k in cutlass.range(self.kb1a, unroll=1):
                    ha = a_producer.acquire_and_advance()
                    cute.copy(tma_atom_a1, tAgA1[(None, k)], tAsA[(None, ha.index)], tma_bar_ptr=ha.barrier,
                              **self._wkw())
            self._pop()
            self._push("a_loop2")
            for j in cutlass.range(self._nseg2(q), unroll=1):
                p, a0, a1, owner = self._seg2(q, j)
                gA2 = cute.local_tile(mA2, self.mma_tiler_a, (p, 0, None), proj=(1, None, 1))
                _, tAgA2 = cpasync.tma_partition(tma_atom_a2, 0, cute.make_layout(1), sA_g,
                                                 cute.group_modes(thr_mma.partition_A(gA2), 0, 3))
                for k in cutlass.range(a0, a1, unroll=1):
                    ha = a_producer.acquire_and_advance()
                    cute.copy(tma_atom_a2, tAgA2[(None, k)], tAsA[(None, ha.index)], tma_bar_ptr=ha.barrier,
                              **self._wkw())
            self._pop()
            a_producer.tail()
        elif warp_idx == self.w_b:
            # token producer: x after the previous grid, act after the grid barrier
            if cutlass.const_expr(self.pdl):
                cute.arch.griddepcontrol_wait()
            if has1:
                self._push("b_loop1")
                for k in cutlass.range(self.kb1, unroll=1):
                    hb = b_producer.acquire_and_advance()
                    cute.copy(tma_atom_b1, tBgB1[(None, k)], tBsB[(None, hb.index)], tma_bar_ptr=hb.barrier,
                              **self._tkw())
                self._pop()
            self._push("grid_wait")
            tgt = cutlass.Int64(0)
            if has1:
                # this CTA's own phase-1 publish (also: the epilogue staging is done with the token ring)
                cute.arch.mbarrier_wait(storage.bar_mbar.ptr, 0)
                tgt = cute.arch.load(storage.bar_target.ptr, cutlass.Int64)
            else:
                with cute.arch.elect_one():
                    old0 = cute.arch.atomic_add(c64.iterator, cutlass.Int64(1), sem="relaxed", scope="gpu")
                    cute.arch.store(storage.bar_target.ptr, (old0 // self.arrivals + 1) * self.arrivals)
                cute.arch.sync_warp()
                tgt = cute.arch.load(storage.bar_target.ptr, cutlass.Int64)
            seen = cute.arch.load(c64.iterator, cutlass.Int64, sem="acquire", scope="gpu")
            while seen < tgt:
                seen = cute.arch.load(c64.iterator, cutlass.Int64, sem="acquire", scope="gpu")
            cute.arch.fence_proxy("async.global")
            self._pop()
            self._push("b_loop2")
            for j in cutlass.range(self._nseg2(q), unroll=1):
                p, a0, a1, owner = self._seg2(q, j)
                for k in cutlass.range(a0 * nbk, a1 * nbk, unroll=1):
                    hb = b_producer.acquire_and_advance()
                    cute.copy(tma_atom_b2, tBgB2[(None, k)], tBsB[(None, hb.index)], tma_bar_ptr=hb.barrier,
                              **self._tkw())
            self._pop()
            b_producer.tail()
        elif warp_idx == self.w_mma:
            tmem.wait_for_alloc()
            tmem_ptr = tmem.retrieve_ptr(cutlass.Float32)
            tCtAcc = cute.make_tensor(tmem_ptr, tCtAcc_fake.layout)
            if is_leader:
                nkb = cute.size(tCrB, mode=[2])
                if has1:
                    self._push("mma1")
                    acc_empty = acc_producer.acquire_and_advance()
                    acc1 = tCtAcc[(None, None, None, acc_empty.index)]
                    tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
                    for k in cutlass.range(self.kb1a, unroll=1):
                        ha = a_consumer.wait_and_advance()
                        for hh in cutlass.range_constexpr(nbk):
                            hb = b_consumer.wait_and_advance()
                            for kb in cutlass.range_constexpr(nkb):
                                cute.gemm(tiled_mma, acc1, tCrA[(None, None, hh * nkb + kb, ha.index)],
                                          tCrB[(None, None, kb, hb.index)], acc1)
                                tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                            hb.release()
                        ha.release()
                    acc_empty.commit()
                    self._pop()
                self._push("mma2")
                for j in cutlass.range(self._nseg2(q), unroll=1):
                    p, a0, a1, owner = self._seg2(q, j)
                    acc_empty = acc_producer.acquire_and_advance()
                    acc2 = tCtAcc[(None, None, None, acc_empty.index)]
                    tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
                    for k in cutlass.range(a0, a1, unroll=1):
                        ha = a_consumer.wait_and_advance()
                        for hh in cutlass.range_constexpr(nbk):
                            hb = b_consumer.wait_and_advance()
                            for kb in cutlass.range_constexpr(nkb):
                                cute.gemm(tiled_mma, acc2, tCrA[(None, None, hh * nkb + kb, ha.index)],
                                          tCrB[(None, None, kb, hb.index)], acc2)
                                tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                            hb.release()
                        ha.release()
                    acc_empty.commit()
                self._pop()
        elif warp_idx < self.ew:
            tmem.allocate(self.tmem_cols)
            tmem.wait_for_alloc()
            tmem_ptr = tmem.retrieve_ptr(cutlass.Float32)
            tCtAcc = cute.make_tensor(tmem_ptr, tCtAcc_fake.layout)
            T = self.epi_cols
            lane = tidx % 128                                 # TMEM lane of this thread (warp % 4 sub-partition)
            part = tidx // 128                                # which of the ew // 4 warps sharing the lane
            nparts = self.ew // 4
            lane_row = lane % self.rows
            lane_half = lane // self.rows
            n_chunks = self.n_chunks
            epi_tile = (self.rows, cute.make_layout((T, 2), stride=(1, self.n_atom // 2)))
            t2r_atom = cute.make_copy_atom(tcgen05.Ld32x32bOp(getattr(tcgen05.Repetition, f"x{T}")),
                                           cutlass.Float32)
            cAcc_epi = cute.flat_divide(cute.make_identity_tensor((self.rows, self.n_pad)), epi_tile)
            rGU = cute.make_rmem_tensor(cute.make_layout(T), cutlass.BFloat16)
            rP = cute.make_rmem_tensor(cute.make_layout((4, T // 4, self.my_chunks)), cutlass.Float32)
            rg8 = cute.make_rmem_tensor(cute.make_layout(8), cutlass.BFloat16)
            ru8 = cute.make_rmem_tensor(cute.make_layout(8), cutlass.BFloat16)
            rgw = cute.make_rmem_tensor(cute.make_layout(4), cutlass.Int32)
            ruw = cute.make_rmem_tensor(cute.make_layout(4), cutlass.Int32)
            gO1 = cute.local_tile(mO1, (self.ts, h), (None, bidx))
            tO1s, tO1g = cpasync.tma_partition(tma_atom_o1, 0, cute.make_layout(1),
                                               cute.group_modes(sOut1, 0, 2), cute.group_modes(gO1, 0, 2))
            acc0 = tCtAcc[(None, None, None, 0)]
            acc_l = acc0.layout
            for ph in cutlass.range_constexpr(2):
                nseg = cutlass.Int32(1)
                if cutlass.const_expr(ph == 0):
                    if not has1:
                        nseg = cutlass.Int32(0)
                else:
                    nseg = self._nseg2(q)
                for j in cutlass.range(nseg, unroll=1):
                    p, a0, a1, owner = self._seg2(q, j)
                    slot = 2 * p + v
                    if cutlass.const_expr(ph == 1):
                        if owner == 1:
                            # the helper's partial of this tile: flag, then registers (before the accumulator)
                            self._push("part_wait")
                            if tidx == 0:
                                seen_f = cute.arch.load(flags.iterator + slot, cutlass.Int32, sem="acquire",
                                                        scope="gpu")
                                while seen_f == 0:
                                    seen_f = cute.arch.load(flags.iterator + slot, cutlass.Int32, sem="acquire",
                                                            scope="gpu")
                            epi_barrier.arrive_and_wait()
                            for ci in cutlass.range_constexpr(self.my_chunks):
                                c = part + ci * nparts
                                if c < n_chunks:
                                    for g in cutlass.range_constexpr(T // 4):
                                        cute.autovec_copy(mWs[(slot, c, g, lane, None)], rP[(None, g, ci)])
                            epi_barrier.arrive_and_wait()
                            if tidx == 0:
                                # consumed: the next launch's helper sets it again after this grid completed
                                cute.arch.store(flags.iterator + slot, cutlass.Int32(0), sem="relaxed", scope="gpu")
                            self._pop()
                    self._push("acc_wait")
                    acc_full = acc_consumer.wait_and_advance()
                    self._pop()
                    acc = tCtAcc[(None, None, None, acc_full.index)]
                    tAcc = cute.make_tensor(acc.iterator, cute.make_layout(
                        (acc_l.shape[0][0], (acc_l.shape[0][1], acc_l.shape[2])),
                        stride=(acc_l.stride[0][0], (acc_l.stride[0][1], acc_l.stride[2]))))
                    tAcc_epi = cute.flat_divide(tAcc, epi_tile)
                    tiled_t2r = tcgen05.make_tmem_copy(t2r_atom, tAcc_epi[(None, None, 0, 0)])
                    thr_t2r = tiled_t2r.get_slice(lane)
                    tTR_tAcc = thr_t2r.partition_S(tAcc_epi)
                    tTR_cAcc = thr_t2r.partition_D(cAcc_epi)
                    tTR_rAcc = cute.make_rmem_tensor(tTR_cAcc[(None, None, None, 0, 0)].shape, cutlass.Float32)
                    rAcc = cute.make_tensor(tTR_rAcc.iterator, cute.make_layout(T))
                    if cutlass.const_expr(ph == 1):
                        if owner == 0:
                            # helper: fp32 TMEM -> registers, free the stage, stores, then the publisher's flag
                            self._push("partial")
                            for ci in cutlass.range_constexpr(self.my_chunks):
                                c = part + ci * nparts
                                if c < n_chunks:
                                    cute.copy(tiled_t2r, tTR_tAcc[(None, None, None, 0, c)], tTR_rAcc)
                                    for i in cutlass.range_constexpr(T):
                                        rP[(i % 4, i // 4, ci)] = rAcc[i]
                            cute.arch.fence_view_async_tmem_load()
                            with cute.arch.elect_one():
                                acc_full.release()
                            for ci in cutlass.range_constexpr(self.my_chunks):
                                c = part + ci * nparts
                                if c < n_chunks:
                                    for g in cutlass.range_constexpr(T // 4):
                                        cute.autovec_copy(rP[(None, g, ci)], mWs[(slot, c, g, lane, None)])
                            hp = pub_producer.acquire_and_advance()
                            hp.commit()
                            self._pop()
                    if ph == 0 or owner == 1:
                        self._push("epilogue")
                        # 1. TMEM (+ partial) -> registers -> SMEM (bf16)
                        for ci in cutlass.range_constexpr(self.my_chunks):
                            c = part + ci * nparts
                            if c < n_chunks:
                                cute.copy(tiled_t2r, tTR_tAcc[(None, None, None, 0, c)], tTR_rAcc)
                                t0 = lane_half * (self.n_atom // 2) + c * T
                                if cutlass.const_expr(ph == 0):
                                    rGU.store(tTR_rAcc.load().to(cutlass.BFloat16))
                                    cute.autovec_copy(rGU, cute.local_tile(sStage[(lane_row, None)], (T,),
                                                                           (t0 // T,)))
                                else:
                                    for i in cutlass.range_constexpr(T):
                                        sOut2[(t0 + i, lane_row, 0)] = \
                                            (rAcc[i] + rP[(i % 4, i // 4, ci)]).to(cutlass.BFloat16)
                        cute.arch.fence_view_async_tmem_load()
                        with cute.arch.elect_one():
                            acc_full.release()
                        if cutlass.const_expr(ph == 0):
                            epi_barrier.arrive_and_wait()
                            self._push("situ")
                            # 2. SiTU: thread -> (act column ja, every (ew*32/h)-th group of 8 tokens)
                            ja = tidx % h
                            qa = tidx // h
                            for grp in cutlass.range(qa, self.n_pad // 8, self.ew * 32 // h, unroll=1):
                                if cutlass.const_expr(self.px2):
                                    cute.autovec_copy(cute.local_tile(sStageW[(ja, None)], (4,), (grp,)), rgw)
                                    cute.autovec_copy(cute.local_tile(sStageW[(h + ja, None)], (4,), (grp,)), ruw)
                                    for i in cutlass.range_constexpr(4):
                                        w = _situ_x2(rgw[i], ruw[i])
                                        t = grp * 8 + 2 * i
                                        sOut1[(t, ja, 0)] = _bf16_lo(w)
                                        sOut1[(t + 1, ja, 0)] = _bf16_hi(w)
                                else:
                                    cute.autovec_copy(cute.local_tile(sStage[(ja, None)], (8,), (grp,)), rg8)
                                    cute.autovec_copy(cute.local_tile(sStage[(h + ja, None)], (8,), (grp,)), ru8)
                                    for i in cutlass.range_constexpr(8):
                                        sOut1[(grp * 8 + i, ja, 0)] = _situ_bf16x8(rg8, ru8, i)
                            self._pop()
                        # 3. TMA store (act: then publish)
                        cute.arch.fence_proxy("async.shared", space="cta")
                        epi_barrier.arrive_and_wait()
                        self._push("store")
                        if tidx == 0:
                            if cutlass.const_expr(ph == 0):
                                cute.copy(tma_atom_o1, tO1s[(None, 0)], tO1g[(None, 0)])
                            else:
                                gO2 = cute.local_tile(mO2, (self.ts, self.rows), (None, 2 * p + v))
                                tO2s, tO2g = cpasync.tma_partition(tma_atom_o2, 0, cute.make_layout(1),
                                                                   cute.group_modes(sOut2, 0, 2),
                                                                   cute.group_modes(gO2, 0, 2))
                                cute.copy(tma_atom_o2, tO2s[(None, 0)], tO2g[(None, 0)])
                            cute.arch.cp_async_bulk_commit_group()
                            # act must be globally complete before the barrier; out only has to leave SMEM
                            cute.arch.cp_async_bulk_wait_group(0, read=ph == 1)
                            if cutlass.const_expr(ph == 0):
                                # publish act: TMA stores complete -> proxy fence -> release arrive
                                cute.arch.fence_proxy("async.global")
                                old64 = cute.arch.atomic_add(c64.iterator, cutlass.Int64(1), sem="release",
                                                             scope="gpu")
                                cute.arch.store(storage.bar_target.ptr,
                                                (old64 // self.arrivals + 1) * self.arrivals)
                                cute.arch.mbarrier_arrive(storage.bar_mbar.ptr)
                        self._pop()
                        # staging reuse: everyone waits for the stores (SMEM reads) before the next writes
                        epi_barrier.arrive_and_wait()
                        self._pop()
            tmem.relinquish_alloc_permit()
            tmem.free(tmem_ptr)
        elif warp_idx == self.w_p:
            # publisher: per helper segment, wait for the epilogue threads' partial stores, then fence + flag
            for j in cutlass.range(self._nseg2(q), unroll=1):
                p, a0, a1, owner = self._seg2(q, j)
                if owner == 0:
                    hc = pub_consumer.wait_and_advance()
                    with cute.arch.elect_one():
                        cute.arch.fence_acq_rel_gpu()
                        cute.arch.store(flags.iterator + 2 * p + v, cutlass.Int32(1), sem="relaxed", scope="gpu")
                        hc.release()


class _HelpCall:
    """Binds the FusedHelp workspace and flags (persistent per device, flags zero-initialized) to a compiled
    FusedHelp."""

    _bufs: dict = {}

    def __init__(self, fn):
        self.fn = fn

    def __call__(self, w1, x, w2, act, out, ctr):
        b = self._bufs.get(x.device)
        if b is None:
            b = self._bufs[x.device] = (torch.empty(HELP_WS, dtype=torch.float32, device=x.device),
                                        torch.zeros(256, dtype=torch.int32, device=x.device))
        self.fn(w1, x, w2, act, out, ctr, b[0], b[1])


class _H2Call:
    """Binds FusedMLP2H's barrier counter, partial workspace and flags (persistent per device, zero-initialized)."""

    _bufs: dict = {}

    def __init__(self, fn):
        self.fn = fn

    def __call__(self, w1, x, w2, act, out, ctr):
        b = self._bufs.get(x.device)
        if b is None:
            b = self._bufs[x.device] = (torch.zeros(4, dtype=torch.int32, device=x.device),
                                        torch.empty(H2_SLOTS * 128 * 128, dtype=torch.float32, device=x.device),
                                        torch.zeros(H2_SLOTS, dtype=torch.int32, device=x.device))
        self.fn(w1, x, w2, act, out, b[0], b[1], b[2])


_CACHE: dict = {}
PLAN = {"rows": 64, "sa": 0, "sb": 0, "pdl": True, "mc": 1, "bk": BK, "krot": False, "splitk": False, "nsplit": False,
        "bepi": True, "fused": True, "pf2": 0, "bar64": True, "f2": True, "ew": 8, "direct": False, "bk2": BK, "rd2": False, "wpol": "first", "tpol": "last", "pfa": 0, "pf2n": 0, "amc": True, "dact": False, "hpf": 0, "sk": False, "flags": False, "poly": False,
        "fns": 288,
        "px2": True,
        "wk2": True,
        "wk2ns": False,
        "tmc": False,
        "redbar": False,
        "w2hold": 0,
        "help": 0, "hk1": 101, "hk2": 53,
        "pfk": 0,
        "ldlate": True,
        "xpf": 8, "xpfe": 36, "xpfs": 0,    # FusedMLP2: CTAs [xpfs, xpfe) L2-prefetch the later CTAs' first W1
        "xpfn": 4, "xpfen": 20,        # the same for FusedNSplit (CTAs [0, xpfen))
        "h2": False, "h2k": 54,
        "nr": 0,
        "rcp2": False,
        "bar2": False,                 # two grid counters: phase 2 waits for the phase-1-only CTAs at k-block 56
        "smres": 1024,
        "el": 36, "eln": 20,
        "epf": 8, "epfn": 4, "epfmax": 256,
        "ab": False, "abn": True,
        "apol": "normal", "directout": True,
        "lgc": 36, "lgr": 16, "lgd": 8, "lgmax": 192,
        "lg2c": 0, "lg2r": 0, "lg2d": 0, "lg2max": 224}
_COUNTERS: dict = {}


def _fused(n_tok: int, debug: str = "", **kw):
    cfg = dict(PLAN, **kw)
    key = ("fused", n_tok, debug, tuple(sorted(cfg.items())))
    fn = _CACHE.get(key)
    if fn is None:
        SITU_POLY[0] = cfg["poly"]
        SITU_X2[0] = cfg["px2"]
        SITU_NR[0] = cfg["nr"]
        SITU_RCP2[0] = cfg["rcp2"]
        SMEM_RES[0] = cfg["smres"]
        if cfg["sk"] and cfg["fns"] and (n_tok + 31) // 32 * 32 >= cfg["fns"]:
            g = StreamKNSplit(n_tok, cfg["sb"], cfg["pdl"], cfg["ew"], cfg["wpol"], cfg["tpol"], debug)
            mk = lambda r, c: make_fake_compact_tensor(cutlass.BFloat16, (r, c), stride_order=(1, 0), assumed_align=16)
            wsf = make_fake_compact_tensor(cutlass.Float32, (WS_ELEMS,), assumed_align=16)
            syf = make_fake_compact_tensor(cutlass.Int32, (SYNC_WORDS,), assumed_align=16)
            fn = cute.compile(g, mk(GU_ROWS, HIDDEN), mk(n_tok, HIDDEN), mk(HIDDEN, INTER), mk(n_tok, INTER),
                              mk(n_tok, HIDDEN), wsf, syf, make_fake_stream(use_tvm_ffi_env_stream=True),
                              options="--enable-tvm-ffi")
            fn = _SkCall(fn)
            _CACHE[key] = fn
            return fn
        if cfg["h2"] and (n_tok + 15) // 16 * 16 <= 256 and not (cfg["fns"] and (n_tok + 31) // 32 * 32 >= cfg["fns"]):
            g = FusedMLP2H(n_tok, cfg["sa"], cfg["sb"], cfg["pdl"], cfg["ew"], cfg["wpol"], cfg["tpol"], cfg["h2k"],
                           debug)
            mk = lambda r, c: make_fake_compact_tensor(cutlass.BFloat16, (r, c), stride_order=(1, 0), assumed_align=16)
            ctr = make_fake_compact_tensor(cutlass.Int32, (4,), assumed_align=8)
            wsf = make_fake_compact_tensor(cutlass.Float32, (H2_SLOTS * 128 * 128,), assumed_align=16)
            flf = make_fake_compact_tensor(cutlass.Int32, (H2_SLOTS,), assumed_align=16)
            fn = cute.compile(g, mk(GU_ROWS, HIDDEN), mk(n_tok, HIDDEN), mk(HIDDEN, INTER), mk(n_tok, INTER),
                              mk(n_tok, HIDDEN), ctr, wsf, flf, make_fake_stream(use_tvm_ffi_env_stream=True),
                              options="--enable-tvm-ffi")
            fn = _H2Call(fn)
            _CACHE[key] = fn
            return fn
        if cfg["help"] and (n_tok + 31) // 32 * 32 >= cfg["help"]:
            g = FusedHelp(n_tok, cfg["sa"], cfg["sb"], cfg["pdl"], cfg["ew"], cfg["wpol"], cfg["tpol"], cfg["hk1"],
                          cfg["hk2"], debug)
            mk = lambda r, c: make_fake_compact_tensor(cutlass.BFloat16, (r, c), stride_order=(1, 0), assumed_align=16)
            ctr = make_fake_compact_tensor(cutlass.Int32, (_ctr_words(debug),), assumed_align=8)
            wsf = make_fake_compact_tensor(cutlass.Float32, (HELP_WS,), assumed_align=16)
            flf = make_fake_compact_tensor(cutlass.Int32, (256,), assumed_align=16)
            fn = cute.compile(g, mk(GU_ROWS, HIDDEN), mk(n_tok, HIDDEN), mk(HIDDEN, INTER), mk(n_tok, INTER),
                              mk(n_tok, HIDDEN), ctr, wsf, flf, make_fake_stream(use_tvm_ffi_env_stream=True),
                              options="--enable-tvm-ffi")
            fn = _HelpCall(fn)
            _CACHE[key] = fn
            return fn
        dbg2 = debug + (" ldlate" if cfg["ldlate"] else "") + (" bar2" if cfg["bar2"] else "")
        dbg2 += " directout" if cfg["directout"] else ""
        dbg2 += f" apol{cfg['apol']}" if cfg["apol"] else ""
        if cfg["fns"] and (n_tok + 31) // 32 * 32 >= cfg["fns"]:
            dbg2 += (f" el{cfg['eln']}" if cfg["eln"] else "") + (f" epf{cfg['epfn']}" if cfg["epfn"] else "")
            dbg2 += " ab" if cfg["abn"] else ""
            g = FusedNSplit(n_tok, cfg["sa"], cfg["sb"], cfg["pdl"], cfg["ew"], cfg["rd2"], cfg["wpol"], cfg["tpol"],
                            cfg["pfa"], cfg["pf2n"], cfg["amc"], cfg["dact"], dbg2, cfg["wk2ns"], cfg["redbar"],
                            cfg["w2hold"], cfg["xpfn"], cfg["xpfen"])
        elif cfg["f2"]:
            epf = cfg["epf"] if (n_tok + 15) // 16 * 16 <= cfg["epfmax"] else 0
            dbg2 += (f" el{cfg['el']}" if cfg["el"] else "") + (f" epf{epf}" if epf else "")
            dbg2 += " ab" if cfg["ab"] else ""
            if cfg["lgc"] and cfg["lgr"] and cfg["lgd"] and (n_tok + 15) // 16 * 16 <= cfg["lgmax"]:
                dbg2 += f" lgc{cfg['lgc']} lgr{cfg['lgr']} lgd{cfg['lgd']}"
            if cfg["lg2c"] and cfg["lg2r"] and cfg["lg2d"] and (n_tok + 15) // 16 * 16 <= cfg["lg2max"]:
                dbg2 += f" lg2c{cfg['lg2c']} lg2r{cfg['lg2r']} lg2d{cfg['lg2d']}"
            g = FusedMLP2(n_tok, cfg["sa"], cfg["sb"], cfg["pdl"], cfg["ew"], cfg["direct"], cfg["bk2"], cfg["rd2"],
                          cfg["wpol"], cfg["tpol"], cfg["hpf"], cfg["flags"], dbg2, cfg["wk2"], cfg["tmc"],
                          cfg["redbar"], cfg["w2hold"], cfg["pfk"], cfg["xpf"], cfg["xpfe"], cfg["xpfs"])
        else:
            g = FusedMLP(n_tok, cfg["sa"], cfg["sb"], cfg["pdl"], cfg["pf2"], cfg["bar64"], debug)
        mk = lambda r, c: make_fake_compact_tensor(cutlass.BFloat16, (r, c), stride_order=(1, 0), assumed_align=16)
        ctr = make_fake_compact_tensor(cutlass.Int32, (_ctr_words(debug),), assumed_align=8)
        fn = cute.compile(g, mk(GU_ROWS, HIDDEN), mk(n_tok, HIDDEN), mk(HIDDEN, INTER), mk(n_tok, INTER),
                          mk(n_tok, HIDDEN), ctr, make_fake_stream(use_tvm_ffi_env_stream=True),
                          options="--enable-tvm-ffi")
        _CACHE[key] = fn
    return fn


def _ctr_words(debug):
    return KB_WORDS if "kbtl" in debug else (TL_WORDS if "tline" in debug else CTR_WORDS)


class _SkCall:
    """Binds the stream-K workspace and sync words (persistent per device) to a compiled StreamKNSplit."""

    _bufs: dict = {}

    def __init__(self, fn):
        self.fn = fn

    def __call__(self, w1, x, w2, act, out, ctr):
        b = self._bufs.get(x.device)
        if b is None:
            b = self._bufs[x.device] = (torch.empty(WS_ELEMS, dtype=torch.float32, device=x.device),
                                        torch.zeros(SYNC_WORDS, dtype=torch.int32, device=x.device))
        self.fn(w1, x, w2, act, out, b[0], b[1])


def _counter(device):
    # one zero-initialized 8-byte word pair per (device, barrier type): (count, generation) or one 64-bit counter
    key = (device, PLAN["bar64"] or PLAN["f2"], PLAN["flags"])
    c = _COUNTERS.get(key)
    if c is None:
        c = _COUNTERS[key] = torch.zeros(KB_WORDS, dtype=torch.int32, device=device)
    return c


def _compiled(n_tok: int, situ: bool, debug: str = "", **kw):
    cfg = dict(PLAN, **kw)
    key = (n_tok, situ, debug, tuple(sorted(cfg.items())))
    fn = _CACHE.get(key)
    if fn is None:
        if cfg["nsplit"]:
            g = NSplitGemm(n_tok, situ, cfg["sa"], cfg["sb"], cfg["pdl"], debug)
        elif cfg["splitk"]:
            g = SplitKGemm(n_tok, situ, cfg["sa"], cfg["sb"], cfg["pdl"], debug)
        else:
            g = WeightStreamGemm(n_tok, situ, cfg["rows"], cfg["sa"], cfg["sb"], cfg["pdl"], cfg["mc"], cfg["bk"],
                                 cfg["krot"], cfg["bepi"], debug)
        k = HIDDEN if situ else INTER
        m_rows = GU_ROWS if situ else HIDDEN
        m_out = INTER if situ else HIDDEN
        w = make_fake_compact_tensor(cutlass.BFloat16, (m_rows, k), stride_order=(1, 0), assumed_align=16)
        b = make_fake_compact_tensor(cutlass.BFloat16, (n_tok, k), stride_order=(1, 0), assumed_align=16)
        o = make_fake_compact_tensor(cutlass.BFloat16, (n_tok, m_out), stride_order=(1, 0), assumed_align=16)
        fn = cute.compile(g, w, b, o, make_fake_stream(use_tvm_ffi_env_stream=True), options="--enable-tvm-ffi")
        _CACHE[key] = fn
    return fn


def run(x, w_gate_up, w_down):
    n = x.shape[0]
    act = torch.empty((n, INTER), dtype=torch.bfloat16, device=x.device)
    out = torch.empty((n, HIDDEN), dtype=torch.bfloat16, device=x.device)
    if PLAN["fused"]:
        dbg = PLAN.get("dbg", "")
        _fused(n, dbg)(w_gate_up, x, w_down, act, out, _counter(x.device)[:_ctr_words(dbg)])
        return out
    _compiled(n, True)(w_gate_up, x, act)
    _compiled(n, False)(w_down, act, out)
    return out
