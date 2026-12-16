from __future__ import annotations

import operator

import cutlass
import cutlass.cute as cute
import cutlass.utils as _utils
import cutlass.utils.blackwell_helpers as _sm100
from cutlass import BFloat16, Float32, Int32
from cutlass.cute import experimental as _cx
from cutlass.cute.nvgpu import tcgen05 as _tc
from cutlass.cute.experimental import iket as _iket

from . import kernels as K
from .kernels import WARP, NEG_BIG

IKET = False

TMEM_LD_COL0 = "tcgen05.ld.sync.aligned.32x32b.x1.b32 {{$w0}}, [{$r0}];"
TMEM_WAIT_LD = "tcgen05.wait::ld.sync.aligned;"
TMEM_FENCE_AFTER = "tcgen05.fence::after_thread_sync;"


class MergeVcUmma:

    carveout = None

    def __init__(self, M: int, H: int, latent: int, v_dim: int, topk: int, nb: int, tok: int, cols: int = 64,
                 src_rows: int = 0):
        assert latent == 512 and nb * tok == topk and v_dim == 256 and cols == 64
        assert 4 <= nb <= WARP and nb % 4 == 0
        self.M, self.H, self.latent, self.v_dim, self.topk, self.nb, self.tok = M, H, latent, v_dim, topk, nb, tok
        self.src_rows = int(src_rows)
        self.cols = cols
        self.tpc = 2
        self.ct = v_dim // cols                                # 4 column tiles per head
        self.nct = self.ct // self.tpc                         # 2 CTAs per (row, head)
        self.threads = 512
        self.warps = self.threads // WARP
        self.G = 4
        self.per_g = nb // self.G
        self.dq = latent // 4
        assert self.dq * self.G == self.threads
        self.cta_m = 128                                       # UMMA M = the CTA's 128 output columns
        self.cta_n = 16                                        # UMMA N: 16 (row 0 real)
        self.cta_k = 256                                       # K tile per stage
        self.stages = latent // self.cta_k                     # 2
        self.tmem_cols = 32                                    # the 16 accumulator columns, minimum allocation
        self.smem_bytes = int(_utils.get_smem_capacity_in_bytes('sm_100'))

    @cute.experimental.jit
    def __call__(self, partial: cute.Tensor, stats: cute.Tensor, pos: cute.Tensor, W: cute.Tensor, Y: cute.Tensor,
                 flags: cute.Tensor, osem: cute.Tensor, CSG: cute.Tensor, Wo: cute.Tensor, stream):
        # A = w_vc as [cols (M), latent (K), heads (L)]: element (c, k, h) at h * latent * v_dim + k * v_dim + c
        mA = cute.make_tensor(W.iterator, cute.make_layout((self.v_dim, self.latent, self.H),
                                                           stride=(1, self.v_dim, self.latent * self.v_dim)))
        self.kernel(partial, stats, pos, mA, Y).launch(grid=(self.M * self.H * self.nct, 1, 1),
                                                       block=(self.threads, 1, 1), smem=cute.Int64(self.smem_bytes),
                                                       stream=stream, use_pdl=K.PDL)

    @cute.experimental.kernel
    def kernel(self, partial: cute.Tensor, stats: cute.Tensor, pos: cute.Tensor, mA: cute.Tensor, Y: cute.Tensor):
        if cutlass.const_expr(IKET):
            _iket.range_push("mv_life")
            _iket.range_push("mv_w_issue")
        acc_dtype = Float32
        a_major = _utils.LayoutEnum.from_tensor(mA).mma_major_mode()
        b_major = cute.nvgpu.OperandMajorMode.K
        tiled_mma = _sm100.make_trivial_tiled_mma(BFloat16, BFloat16, a_major, b_major, acc_dtype, _tc.CtaGroup.ONE,
                                                  (self.cta_m, self.cta_n))
        mma_k = cute.size(tiled_mma.shape_mnk, mode=[2])
        n_mma_k = self.cta_k // mma_k                          # 16 per stage
        mnk = (self.cta_m, self.cta_n, self.cta_k)
        a_sl = _sm100.make_smem_layout_a(tiled_mma, mnk, BFloat16, self.stages)
        b_sl = _sm100.make_smem_layout_b(tiled_mma, mnk, BFloat16, self.stages)
        sA = _cx.allocate(BFloat16, cute.AddressSpace.smem, a_sl, alignment=1024)
        sB = _cx.allocate(BFloat16, cute.AddressSpace.smem, b_sl, alignment=1024)
        red = _cx.allocate(Float32, cute.AddressSpace.smem, cute.make_layout(self.G * self.latent), alignment=16)
        acc_layout = _cx.make_tmem_layout_acc(tiled_mma, (self.cta_m, self.cta_n), acc_stage=1)
        bar_full = _cx.allocate(cutlass.Int64, cute.AddressSpace.smem, cute.make_layout(1), alignment=8).iterator
        bar_mma = _cx.allocate(cutlass.Int64, cute.AddressSpace.smem, cute.make_layout(1), alignment=8).iterator
        tmem_base = _cx.allocate(Int32, cute.AddressSpace.smem, cute.make_layout(1), alignment=4).iterator

        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        t, _, _ = cute.arch.thread_idx()
        lane = t - warp_idx * WARP
        bidx, _, _ = cute.arch.block_idx()
        m = bidx // (self.H * self.nct)
        rem = bidx - m * (self.H * self.nct)
        h = rem // self.nct
        ct2 = rem - h * self.nct                               # which 128-column half of the head's v_dim
        ctile = ct2 * self.tpc
        if cutlass.const_expr(self.src_rows > 0):
            mi = m if m < self.src_rows else Int32(self.src_rows - 1)
        else:
            mi = m

        if warp_idx == 0:
            with cute.arch.elect_one():
                cute.arch.mbarrier_init(bar_full, 1)
                cute.arch.mbarrier_init(bar_mma, 1)
        cute.arch.mbarrier_init_fence()
        cute.arch.barrier()

        a_map = _cx.get_cta_v_map_ab(mA, mnk, tiled_mma, 'A')
        gA = cute.local_tile(mA, (self.cta_m, self.cta_k), (ct2, None, h))   # (128, 256, 2 k tiles) of head h

        # ---- warp 0: TMEM, then the A tiles by TMA (inputs: before the PDL wait), one mbarrier for both stages
        if warp_idx == 0:
            cute.arch.alloc_tmem(self.tmem_cols, tmem_base, is_two_cta=False)
            cute.arch.relinquish_tmem_alloc_permit(is_two_cta=False)
            with cute.arch.elect_one():
                cute.arch.mbarrier_arrive_and_expect_tx(
                    bar_full, self.stages * cute.size_in_bytes(sA.element_type, cute.slice_(sA.layout, (None, None, None, 0))))
            for st in range(self.stages):
                _cx.tma_load(gA[None, None, st], sA[None, None, None, st], bar_full.value, cta_v_map=a_map,
                             tma_operation_type=_cx.OperationTypeEnum.SM90_TMA_LOAD, update_expect_tx=False)
        # ---- B rows 1 .. 15 are zero (the one real row is written after the merge). sB is MMA-partitioned:
        # element (n, k) of stage st at ((n % bn, k % bk), n // bn, k // bk, st) (Bf16GemmU.b_direct's idiom); thread t
        # zeroes k chunk 4 (t % 64) .. + 3 of row 1 + t // 64 .. (15 rows x 64 chunks = 960 of the 512 x 2 thread slots)
        bn = cute.size(sB, mode=[0, 0])
        bk = cute.size(sB, mode=[0, 1])
        zv = cute.make_rmem_tensor((4,), BFloat16)
        zv.fill(0.0)
        for zi in cutlass.range_constexpr(2):
            zslot = t + zi * self.threads                      # 0 .. 1023
            zr = 1 + zslot // 64                               # row 1 .. 16 (16 = none)
            zk = (zslot - (zslot // 64) * 64) * 4              # k 0 .. 252 step 4
            if zr < Int32(self.cta_n):
                for st in cutlass.range_constexpr(self.stages):
                    zoff = cute.crd2idx(((zr % bn, zk % bk), zr // bn, zk // bk, st), sB.layout)
                    cute.autovec_copy(zv, cute.make_tensor((sB.iterator + zoff).align(8), cute.make_layout((4,))))
        # ---- pre-wait: the row's active-block count and producer-data addresses (MergeVcRange v3b)
        p = pos[mi].to(Int32)
        count = (p + 1) if (p + 1) < self.topk else Int32(self.topk)
        nba = (count + (self.tok - 1)) // self.tok
        neg = Float32(NEG_BIG)
        ok = lane < nba
        ib = lane if ok else (nba - 1)
        at = ((m * self.nb + ib) * self.H + h) * 2
        bg = warp_idx // (self.warps // self.G)
        dqi = (warp_idx - bg * (self.warps // self.G)) * WARP + lane
        pofs = []
        for j in cutlass.range_constexpr(self.per_g):
            b = bg * self.per_g + j
            ibj = b if b < nba else (nba - 1)
            pofs.append(((m * self.nb + ibj) * self.H + h) * self.latent + dqi * 4)
        cute.arch.barrier()                                    # tmem_base written; zero rows stored
        if cutlass.const_expr(IKET):
            _iket.range_pop()
            _iket.range_push("mv_pdl_wait")
        if cutlass.const_expr(K.PDL):
            cute.arch.griddepcontrol_wait()
            cute.arch.griddepcontrol_launch_dependents()
        if cutlass.const_expr(IKET):
            _iket.range_pop()
            _iket.range_push("mv_merge")
        # ---- the merge (MergeVcRange's combine, unchanged arithmetic and order)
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
            gs = []
            for g in cutlass.range_constexpr(self.G):
                g4 = cute.make_rmem_tensor((4,), Float32)
                cute.autovec_copy(cute.make_tensor((red.iterator + (g * self.latent + t * 4)).align(16), cute.make_layout((4,))), g4)
                gs.append(g4)
            c4h = cute.make_rmem_tensor((4,), BFloat16)
            for i in cutlass.range_constexpr(4):
                s = gs[0][i]
                for g in cutlass.range_constexpr(1, self.G):
                    s = s + gs[g][i]
                c4h[i] = (s * inv).to(BFloat16)               # the BF16 compp value
            kk0 = t * 4                                        # latent 4 t .. + 3 -> B row 0 of stage kk0 // 256, k kk0 % 256
            kst = kk0 // self.cta_k
            kks = kk0 - kst * self.cta_k
            roff = cute.crd2idx(((Int32(0) % bn, kks % bk), Int32(0) // bn, kks // bk, kst), sB.layout)
            cute.autovec_copy(c4h, cute.make_tensor((sB.iterator + roff).align(8), cute.make_layout((4,))))
        cute.arch.fence_proxy("async.shared", space="cta")   # generic smem stores (B) -> the MMA's async-proxy reads
        if cutlass.const_expr(IKET):
            _iket.range_pop()
            _iket.range_push("mv_w_wait")
        cute.arch.mbarrier_wait(bar_full, 0)                   # the A tiles landed
        cute.arch.barrier()                                    # ... and every B store is fenced
        if cutlass.const_expr(IKET):
            _iket.range_pop()
            _iket.range_push("mv_proj")
        tptr = cute.arch.retrieve_tmem_ptr(acc_dtype, 16, tmem_base)
        acc_view = cute.make_tensor(tptr, acc_layout)[None, None, None, 0]
        mma_atom = cute.make_mma_atom(tiled_mma.op)
        if warp_idx == 0:
            for st in range(self.stages):
                for kb in range(n_mma_k):
                    mma_atom.set(_tc.Field.ACCUMULATE, (st + kb) != 0)
                    a_f = cute.append_ones(sA[None, None, kb, st], up_to_rank=3)
                    b_f = cute.append_ones(sB[None, None, kb, st], up_to_rank=3)
                    _cx.dot(mma_atom, a_f, b_f, acc_view)
            with cute.arch.elect_one():
                _tc.commit(bar_mma, None, _tc.CtaGroup.ONE)
        cute.arch.mbarrier_wait(bar_mma, 0)                    # accumulator ready
        if warp_idx < Int32(4):
            # warps 0-3: column 0 of TMEM lanes 32 w .. + 31 = o_in columns 32 w + lane of this CTA's 128
            cute.arch.inline_ptx(TMEM_FENCE_AFTER)
            tb = cute.make_tensor(tmem_base, cute.make_layout((1,)))[0]
            taddr = tb + (warp_idx << 21)                     # lane field (bits 31..16) += 32 w
            v = cute.arch.inline_ptx(TMEM_LD_COL0, write_only_types=[Float32], read_only_args=[taddr])
            cute.arch.inline_ptx(TMEM_WAIT_LD)
            Y[m * (self.H * self.v_dim) + h * self.v_dim + ctile * self.cols + warp_idx * WARP + lane] = v.to(BFloat16)
        cute.arch.barrier()                                    # every tcgen05.ld done before the dealloc
        if warp_idx == 0:
            cute.arch.dealloc_tmem(tptr, self.tmem_cols, is_two_cta=False)
        if cutlass.const_expr(IKET):
            _iket.range_pop()
            _iket.range_pop()
