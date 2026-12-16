"""Every rank holds every expert's weights (prepare), so the experts can be split for balance instead of by index:

  AssignKernel  one CTA of 1024 threads, after the route kernel (global mode): the global per-expert row counts
                cnt_g[896] (rows routed to each expert in this call, identical on every rank) are ranked -- position
                p(e) = #{e': cnt[e'] > cnt[e]} + #{e' < e: cnt[e'] == cnt[e]} (rows descending, ties by expert id:
                a total order, so every rank computes the same table) -- and dealt in a snake over the ranks:
                owner(e) = p % 8 on even rounds of 8, 7 - p % 8 on odd ones; local index lidx(e) = p // 8 (< 112).
                Active experts (rows > 0) sort first, so every rank gets the same number of active experts (+-1) and
                a balanced share of the rows (the expert kernel's cost is ~3.3 us of weight streaming per active
                expert plus a row-proportional part). Outputs: owner[896], lidx[896], and for this rank
                emap[l] = e (the expert kernel's weight index of local expert l) and bcnt[l] = cnt[e].
  BucketKernel  one 128-thread CTA per row: for each of the row's 16 experts owned by this rank, copy the row's
                MXFP8 data (xq[row], 3584 B) into bucket slot lidx(e) * CAP + slot (slot from pinfo: the row's index
                within the expert's global bucket, unique per expert), its 112 scales into the expert kernel's scale
                block layout (bsf), and btok[slot] = (weight bits << 16) | row -- exactly what the route kernel's copy
                phase does for the static local experts.
"""
from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils as utils
from cutlass.cutlass_dsl import Int32, Int64

from .k3m_ptx import (ptx_atom_add_acq_rel, ptx_griddep_launch, ptx_griddep_wait, ptx_ld_acquire_u32, ptx_ld_global_b32,
                     ptx_ld_global_v4_b32, ptx_nanosleep, ptx_st_global_b32, ptx_st_global_v4_u32)
from .k3m_route import CAP, CH, LAT, NE, NKB1, NUM_LOCAL, TOPK
from .k3m_route_gs import DONE_SLOT

WORLD = 8
ASSIGN_THREADS = 1024
BUCKET_THREADS = 128


class AssignKernel:
    def __init__(self, rank: int, wait_rows: bool = False):
        self.rank = rank
        # wait_rows: instead of griddepcontrol.wait (the stream predecessor's completion), acquire-poll the route
        # kernel's done counter (actc[DONE_SLOT], one release arrival per row) up to n_rows and reset it: the kernel
        # launched between the route kernel and this one (the shared down GEMM) is not waited for
        self.wait_rows = wait_rows

    @cute.jit
    def __call__(self, cnt_ptr: cute.Pointer, owner_ptr: cute.Pointer, lidx_ptr: cute.Pointer, emap_ptr: cute.Pointer,
                 bcnt_ptr: cute.Pointer, done_ptr: cute.Pointer, n_rows: Int32, stream: cuda.CUstream):
        @cute.struct
        class Storage:
            cnt: cute.struct.MemRange[cutlass.Int32, NE]

        self.storage = Storage
        self.kernel(cnt_ptr, owner_ptr, lidx_ptr, emap_ptr, bcnt_ptr, done_ptr, n_rows).launch(
            grid=[1, 1, 1], block=[ASSIGN_THREADS, 1, 1], stream=stream, use_pdl=True)

    @cute.kernel
    def kernel(self, cnt_ptr: cute.Pointer, owner_ptr: cute.Pointer, lidx_ptr: cute.Pointer, emap_ptr: cute.Pointer,
               bcnt_ptr: cute.Pointer, done_ptr: cute.Pointer, n_rows: Int32):
        tid, _, _ = cute.arch.thread_idx()
        st = utils.SmemAllocator().allocate(self.storage)
        cnt = st.cnt.get_tensor(cute.make_layout(NE))
        ptx_griddep_launch()
        if cutlass.const_expr(self.wait_rows):
            if tid == 0:
                dptr = Int64(done_ptr.toint()) + DONE_SLOT * 4
                v = ptx_ld_acquire_u32(dptr)
                while v < n_rows:
                    ptx_nanosleep(Int32(64))
                    v = ptx_ld_acquire_u32(dptr)
                ptx_st_global_b32(dptr, Int32(0))
            cute.arch.sync_threads()
        else:
            ptx_griddep_wait()                 # the route kernel's counters are complete
        if tid < NE:
            cnt[tid] = ptx_ld_global_b32(Int64(cnt_ptr.toint()) + tid * 4)
        cute.arch.sync_threads()
        if tid < NE:
            c = cnt[tid]
            pos = Int32(0)
            for e2 in cutlass.range(NE, unroll=8):
                c2 = cnt[e2]
                if c2 > c:
                    pos = pos + 1
                else:
                    if c2 == c:
                        if e2 < tid:
                            pos = pos + 1
            rnd = pos // WORLD
            k = pos - rnd * WORLD
            owner = k
            if (rnd & 1) == 1:
                owner = WORLD - 1 - k
            ptx_st_global_b32(Int64(owner_ptr.toint()) + tid * 4, owner)
            ptx_st_global_b32(Int64(lidx_ptr.toint()) + tid * 4, rnd)
            if owner == self.rank:
                ptx_st_global_b32(Int64(emap_ptr.toint()) + rnd * 4, tid)
                ptx_st_global_b32(Int64(bcnt_ptr.toint()) + rnd * 4, c)


class ParallelAssignKernel:
    """Rank eight experts per CTA, one warp per expert, with a parallel count scan."""

    THREADS = 256
    EXPERTS_PER_CTA = THREADS // 32
    GRID = NE // EXPERTS_PER_CTA

    def __init__(self, rank: int, wait_rows: bool = False):
        self.rank = rank
        self.wait_rows = wait_rows

    @cute.jit
    def __call__(self, counts_ptr: cute.Pointer, owner_ptr: cute.Pointer, index_ptr: cute.Pointer,
                 mapping_ptr: cute.Pointer, bucket_counts_ptr: cute.Pointer, done_ptr: cute.Pointer,
                 rows: Int32, stream: cuda.CUstream):
        @cute.struct
        class Storage:
            counts: cute.struct.MemRange[cutlass.Int32, NE]

        self.storage = Storage
        self.kernel(counts_ptr, owner_ptr, index_ptr, mapping_ptr, bucket_counts_ptr, done_ptr, rows).launch(
            grid=[self.GRID, 1, 1], block=[self.THREADS, 1, 1], stream=stream, use_pdl=True)

    @cute.kernel
    def kernel(self, counts_ptr: cute.Pointer, owner_ptr: cute.Pointer, index_ptr: cute.Pointer,
               mapping_ptr: cute.Pointer, bucket_counts_ptr: cute.Pointer, done_ptr: cute.Pointer, rows: Int32):
        thread, _, _ = cute.arch.thread_idx()
        block, _, _ = cute.arch.block_idx()
        lane = cute.arch.lane_idx()
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        storage = utils.SmemAllocator().allocate(self.storage)
        counts = storage.counts.get_tensor(cute.make_layout(NE))
        ptx_griddep_launch()
        if cutlass.const_expr(self.wait_rows):
            if thread == 0:
                done_address = Int64(done_ptr.toint()) + DONE_SLOT * 4
                completed = ptx_ld_acquire_u32(done_address)
                while completed < rows:
                    ptx_nanosleep(Int32(64))
                    completed = ptx_ld_acquire_u32(done_address)
            cute.arch.sync_threads()
        else:
            ptx_griddep_wait()
        for chunk in cutlass.range_constexpr((NE + self.THREADS - 1) // self.THREADS):
            expert_index = chunk * self.THREADS + thread
            if expert_index < NE:
                counts[expert_index] = ptx_ld_global_b32(Int64(counts_ptr.toint()) + expert_index * 4)
        cute.arch.sync_threads()
        if cutlass.const_expr(self.wait_rows):
            if thread == 0:
                passes_address = Int64(done_ptr.toint()) + (DONE_SLOT + 1) * 4
                passed = ptx_atom_add_acq_rel(passes_address, Int32(1))
                if passed == self.GRID - 1:
                    ptx_st_global_b32(Int64(done_ptr.toint()) + DONE_SLOT * 4, Int32(0))
                    ptx_st_global_b32(passes_address, Int32(0))
        expert = block * self.EXPERTS_PER_CTA + warp
        count = counts[expert]
        position = Int32(0)
        for chunk in cutlass.range(NE // 32, unroll=4):
            other_expert = chunk * 32 + lane
            other_count = counts[other_expert]
            if (other_count > count) | ((other_count == count) & (other_expert < expert)):
                position = position + 1
        position = cute.arch.warp_reduction_sum(position)
        if lane == 0:
            local_index = position // WORLD
            owner = position % WORLD
            if (local_index & 1) == 1:
                owner = WORLD - 1 - owner
            ptx_st_global_b32(Int64(owner_ptr.toint()) + expert * 4, owner)
            ptx_st_global_b32(Int64(index_ptr.toint()) + expert * 4, local_index)
            if owner == self.rank:
                ptx_st_global_b32(Int64(mapping_ptr.toint()) + local_index * 4, expert)
                ptx_st_global_b32(Int64(bucket_counts_ptr.toint()) + local_index * 4, count)


class BucketKernel:
    def __init__(self, rank: int):
        self.rank = rank

    @cute.jit
    def __call__(self, pinfo_ptr: cute.Pointer, pwt_ptr: cute.Pointer, owner_ptr: cute.Pointer, lidx_ptr: cute.Pointer,
                 xq_ptr: cute.Pointer, xs_ptr: cute.Pointer, bx_ptr: cute.Pointer, bsf_ptr: cute.Pointer,
                 btok_ptr: cute.Pointer, n_rows: Int32, stream: cuda.CUstream):
        @cute.struct
        class Storage:
            lrow: cute.struct.MemRange[cutlass.Int32, TOPK]
            nl: cute.struct.MemRange[cutlass.Int32, 4]

        self.storage = Storage
        self.kernel(pinfo_ptr, pwt_ptr, owner_ptr, lidx_ptr, xq_ptr, xs_ptr, bx_ptr, bsf_ptr, btok_ptr).launch(
            grid=[n_rows, 1, 1], block=[BUCKET_THREADS, 1, 1], stream=stream, use_pdl=True)

    @cute.kernel
    def kernel(self, pinfo_ptr: cute.Pointer, pwt_ptr: cute.Pointer, owner_ptr: cute.Pointer, lidx_ptr: cute.Pointer,
               xq_ptr: cute.Pointer, xs_ptr: cute.Pointer, bx_ptr: cute.Pointer, bsf_ptr: cute.Pointer,
               btok_ptr: cute.Pointer):
        tid, _, _ = cute.arch.thread_idx()
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        lane = cute.arch.lane_idx()
        row, _, _ = cute.arch.block_idx()
        st = utils.SmemAllocator().allocate(self.storage)
        lrow = st.lrow.get_tensor(cute.make_layout(TOPK))
        nl_s = st.nl.get_tensor(cute.make_layout(4))
        ptx_griddep_launch()
        ptx_griddep_wait()                     # the assign kernel (and, through it, the route kernel) is complete
        if warp == 0:
            mine = Int32(0)
            br = Int32(0)
            if lane < TOPK:
                info = ptx_ld_global_b32(Int64(pinfo_ptr.toint()) + (row * TOPK + lane) * 4)
                e = info >> 16
                slot = info & 0xFFFF
                if ptx_ld_global_b32(Int64(owner_ptr.toint()) + e * 4) == self.rank:
                    mine = Int32(1)
                    l = ptx_ld_global_b32(Int64(lidx_ptr.toint()) + e * 4)
                    br = l * CAP + slot
                    wb = ptx_ld_global_b32(Int64(pwt_ptr.toint()) + (row * TOPK + lane) * 4)
                    ptx_st_global_b32(Int64(btok_ptr.toint()) + br * 4, (wb << 16) | row)
            m = Int32(cute.arch.vote_ballot_sync(mine == 1))
            if mine == 1:
                lrow[Int32(cute.arch.popc(m & ((Int32(1) << lane) - 1)))] = br
            if lane == 0:
                nl_s[0] = Int32(cute.arch.popc(m))
        cute.arch.sync_threads()
        n_loc = nl_s[0]
        xq_row = Int64(xq_ptr.toint()) + Int64(row) * LAT
        xs_row = Int64(xs_ptr.toint()) + Int64(row) * (LAT // 32)
        sfw = Int32(0)
        if tid < NKB1:
            sfw = ptx_ld_global_b32(xs_row + tid * 4)
        for i in cutlass.range(n_loc, unroll=1):
            br = lrow[i]
            for c in cutlass.range_constexpr((LAT // 16 + BUCKET_THREADS - 1) // BUCKET_THREADS):
                ch = c * BUCKET_THREADS + tid
                if ch < LAT // 16:
                    q4 = ptx_ld_global_v4_b32(xq_row + ch * 16)
                    ptx_st_global_v4_u32(Int64(bx_ptr.toint()) + Int64(br) * LAT + ch * 16, q4[0], q4[1], q4[2],
                                         q4[3])
            if tid < NKB1:
                ee = br // CAP
                sl = br - ee * CAP
                j = sl & (CH - 1)
                blk = (ee * (CAP // CH) + sl // CH) * NKB1 + tid
                ptx_st_global_b32(Int64(bsf_ptr.toint()) + Int64(blk) * 512 + (j & 31) * 16 + (j >> 5) * 4, sfw)
