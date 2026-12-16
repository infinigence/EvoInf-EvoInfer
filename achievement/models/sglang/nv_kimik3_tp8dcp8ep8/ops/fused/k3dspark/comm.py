"""Inter-rank communication of the draft round: symmetric (NVLS multicast) memory, epoch flags, the all-reduces.

Memory (``Symm``): one symmetric region per rank holding the flag words, the token-exchange slots, the fc
all-gather buffer, the per-site all-reduce input buffers, the residual stream x0 and the normed hidden h (both
multicast targets of the fused all-reduce) and the corrected-logits output; a second region holds this rank's
embedding shard (so every rank can gather any token's embedding row over NVLink).

Protocol: every flag word is a monotonically increasing counter that each rank bumps ONCE per call with a
``multimem.red.release.sys`` on the multicast address (so all eight copies advance together); a waiter polls its
local copy with ``ld.acquire.sys`` until it reaches ``8 * (epoch + 1)`` where ``epoch`` is the number of completed
calls (a device word the round's last kernel increments). A kernel whose CTAs all contribute data signals through
its LAST CTA (an acq_rel atomic counter picks it), so the per-call count stays 8 whatever the grid.
"""
from __future__ import annotations

import torch
import torch.distributed as dist

import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32, Int64

from . import ptx

WORLD = 8
HIDDEN = 7168
VOCAB = 163840
MAX_BS = 44
GAMMA = 7
MAX_ROWS = MAX_BS * GAMMA          # 308 draft rows
MAX_INJ = MAX_BS * 8               # 352 injection rows
AR_SITES = 10                      # o_proj and down of 5 layers
FLAG_LINE = 128                    # one flag per 128-byte line
NUM_FLAGS = 64
FLAG_FC = 0                        # fc all-gather data ready
FLAG_AR_A = 2                      # + 2 * site: data ready; + 2 * site + 1: sums landed
FLAG_LOGITS = 2 + 2 * AR_SITES     # corrected-logits multicast stores landed (one bump per step kernel)
EPS = 1e-5


def _align(n, a=4096):
    return (n + a - 1) // a * a


class Symm:
    """This rank's symmetric regions and the layout of the main one."""

    def __init__(self, target):
        from torch._C._distributed_c10d import _SymmetricMemory

        self.rank, self.world, self.device = target.rank, target.world, target.device
        assert self.world == WORLD
        off = 0
        self.lay = {}

        def region(name, nbytes):
            nonlocal off
            self.lay[name] = (off, nbytes)
            off = _align(off + nbytes)

        region("flags", NUM_FLAGS * FLAG_LINE)
        region("tok", GAMMA * WORLD * MAX_BS * 8)                    # token exchange: (value f32, idx | tag) per entry
        region("fc", MAX_INJ * HIDDEN * 2)                            # fc all-gather [rows, 7168] bf16
        for s in range(AR_SITES):
            region(f"ar_in{s}", MAX_ROWS * HIDDEN * 2)
            region(f"ar_out{s}", MAX_ROWS * HIDDEN * 2)
        region("x0", MAX_ROWS * HIDDEN * 2)                           # the residual stream
        region("h", MAX_ROWS * HIDDEN * 2)                            # the normed hidden (every GEMM's A operand)
        region("logits", MAX_BS * GAMMA * VOCAB * 2)                  # corrected logits [44, 7, 163840] bf16
        self.main_bytes = off
        with torch.inference_mode(False):
            self.main = _SymmetricMemory.empty_strided_p2p((self.main_bytes,), [1], torch.uint8, self.device,
                                                           target.group_name)
            self.main.zero_()
            torch.cuda.synchronize(self.device)
            self.main_h = _SymmetricMemory.rendezvous(self.main)
            assert self.main_h is not None and self.main_h.multicast_ptr != 0, "NVLS multicast is required"
            emb = target.w["embed"]
            self.embed = _SymmetricMemory.empty_strided_p2p((emb.numel(),), [1], torch.bfloat16, self.device,
                                                            target.group_name)
            self.embed.view(emb.shape).copy_(emb)
            torch.cuda.synchronize(self.device)
            self.embed_h = _SymmetricMemory.rendezvous(self.embed)
        self.main_local = int(self.main.data_ptr())
        self.main_mc = int(self.main_h.multicast_ptr)
        self.main_peers = [int(p) for p in self.main_h.buffer_ptrs]
        self.embed_peers = [int(p) for p in self.embed_h.buffer_ptrs]
        assert self.main_peers[self.rank] == self.main_local
        self.embed_ptrs = torch.tensor(self.embed_peers, dtype=torch.int64, device=self.device)
        self.fc_ptrs = torch.tensor([p + self.lay["fc"][0] for p in self.main_peers], dtype=torch.int64,
                                    device=self.device)
        dist.barrier(group=target.cpu_group)

    def local(self, name, extra=0):
        return self.main_local + self.lay[name][0] + extra

    def mc(self, name, extra=0):
        return self.main_mc + self.lay[name][0] + extra

    def flag_local(self, i):
        return self.local("flags", i * FLAG_LINE)

    def flag_mc(self, i):
        return self.mc("flags", i * FLAG_LINE)

    def tensor(self, name, dtype, shape):
        off, nbytes = self.lay[name]
        n = 1
        for d in shape:
            n *= d
        assert n * torch.empty((), dtype=dtype).element_size() <= nbytes
        return self.main[off:off + n * torch.empty((), dtype=dtype).element_size()].view(dtype).view(shape)


# --------------------------------------------------------------------------------------------- device helpers
@cute.jit
def wait_flag(flag_addr: Int64, target: Int32):
    """Thread-level spin until the local flag word reaches ``target`` (acquire, system scope). Gives up after
    ~4 s so a protocol bug shows as wrong results instead of a hang."""
    v = ptx.ld_b32_acquire_sys(flag_addr)
    if v < target:
        t0 = ptx.globaltimer()
        while v < target:
            ptx.nanosleep(64)
            v = ptx.ld_b32_acquire_sys(flag_addr)
            if ptx.globaltimer() - t0 > Int64(4_000_000_000):
                v = target


@cute.jit
def last_cta_signal(counter_addr: Int64, n_ctas: Int32, flag_mc: Int64):
    """Called by thread 0 of every CTA after a CTA barrier: the last CTA to arrive resets the counter and bumps
    the multicast flag (release, system scope), covering every CTA's prior writes (acq_rel chain)."""
    old = ptx.atom_add_acq_rel_gpu_u32(counter_addr, Int32(1))
    if old == n_ctas - 1:
        ptx.st_b32_relaxed_gpu(counter_addr, Int32(0))
        ptx.fence_acq_rel_sys()
        ptx.multimem_red_add_release_sys_u32(flag_mc, Int32(1))


# --------------------------------------------------------------------------------------------- the all-reduce
class AllReduce:
    threads = 256

    def __init__(self, G: int = 148):
        self.G = G

    @cute.jit
    def __call__(self, dummy: cute.Tensor, mc_in: Int64, mc_out: Int64, flag_a_mc: Int64, flag_a_local: Int64,
                 flag_b_mc: Int64, counter: Int64, epoch_ptr: Int64, rank: Int32, nbytes: Int32, stream):
        self.kernel(mc_in, mc_out, flag_a_mc, flag_a_local, flag_b_mc, counter, epoch_ptr, rank, nbytes).launch(
            grid=[self.G, 1, 1], block=[self.threads, 1, 1], stream=stream, use_pdl=True)

    @cute.kernel
    def kernel(self, mc_in: Int64, mc_out: Int64, flag_a_mc: Int64, flag_a_local: Int64, flag_b_mc: Int64,
               counter: Int64, epoch_ptr: Int64, rank: Int32, nbytes: Int32):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        cute.arch.griddepcontrol_wait()
        cute.arch.griddepcontrol_launch_dependents()
        epoch = ptx.ld_b32(epoch_ptr)
        target = (epoch + 1) * WORLD
        if tidx == 0:
            if bidx == 0:
                ptx.fence_acq_rel_sys()
                ptx.multimem_red_add_release_sys_u32(flag_a_mc, Int32(1))
            wait_flag(flag_a_local, target)
        cute.arch.barrier()
        units = nbytes // 16
        u0 = (units * rank) // WORLD
        u1 = (units * (rank + 1)) // WORLD
        i = u0 + bidx * self.threads + tidx
        step = self.G * self.threads
        # up to 4 units per thread in flight at once (loads clamped to the last unit, stores predicated)
        while i < u1:
            vals = []
            for k in cutlass.range_constexpr(4):
                ik = i + k * step
                ikc = ik if ik < u1 else u1 - 1
                vals.append(ptx.multimem_ld_reduce_bf16x8(mc_in + Int64(ikc) * 16))
            for k in cutlass.range_constexpr(4):
                ik = i + k * step
                if ik < u1:
                    a, b, c, d = vals[k]
                    ptx.multimem_st_v4(mc_out + Int64(ik) * 16, a, b, c, d)
            i = i + 4 * step
        cute.arch.barrier()
        if tidx == 0:
            last_cta_signal(counter, Int32(self.G), flag_b_mc)


class ARNorm:
    """The fused all-reduce + residual add + RMSNorm of one site (see the module docstring): one CTA per row of this
    rank's share [r N / 8, (r + 1) N / 8); 128 threads x 7 chunks of 16 bytes. CTA 0 arrives on flag A; every CTA
    waits for the eight arrivals; the row's 7 ld_reduce and 7 residual loads are issued together; the last CTA
    bumps flag B (the multicast stores of x0 / h rows precede it in the acq_rel chain).

    FlashInfer's fused_add_rmsnorm rounding: x = f32(bf16 sum) + f32(residual), residual = bf16(x),
    h = bf16(x * rsqrt(mean(x^2) + eps) * w)."""
    threads = 128

    def __init__(self, trace: bool = False):
        # trace: CTA 0's thread 0 stamps %globaltimer into trace[0..4] (after the PDL wait, after the 8 arrivals,
        # after the reduce, after the h stores) and the last CTA stamps trace[5] before the flag-B bump (K3D_TRACE)
        self.trace = trace

    @cute.jit
    def __call__(self, dummy: cute.Tensor, mc_in: Int64, x0_local: Int64, x0_mc: Int64, h_mc: Int64, w: Int64,
                 flag_a_mc: Int64, flag_a_local: Int64, flag_b_mc: Int64, counter: Int64, epoch_ptr: Int64,
                 row0: Int32, nrows: Int32, arrive: Int32, trace: Int64, stream):
        """arrive == 0: the producing GEMM already bumped flag A from its tail (gemm.py arr_counter)."""
        self.kernel(mc_in, x0_local, x0_mc, h_mc, w, flag_a_mc, flag_a_local, flag_b_mc, counter, epoch_ptr, row0,
                    nrows, arrive, trace).launch(grid=[nrows, 1, 1], block=[self.threads, 1, 1], stream=stream,
                                                 use_pdl=True)

    @cute.jit
    def _stamp(self, trace: Int64, k: cutlass.Constexpr[int]):
        if cutlass.const_expr(self.trace):
            t = ptx.globaltimer()
            ptx.st_b64(trace + k * 8, Int32(t & 0xFFFFFFFF), Int32(t >> 32))

    @cute.kernel
    def kernel(self, mc_in: Int64, x0_local: Int64, x0_mc: Int64, h_mc: Int64, w: Int64, flag_a_mc: Int64,
               flag_a_local: Int64, flag_b_mc: Int64, counter: Int64, epoch_ptr: Int64, row0: Int32, nrows: Int32,
               arrive: Int32, trace: Int64):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        smem = cutlass.utils.SmemAllocator()
        red = smem.allocate_array(Float32, 4, byte_alignment=16).toint()
        row = Int64(row0 + bidx)
        ws = []
        for k in cutlass.range_constexpr(7):
            ws.append(ptx.ld_v4_b32(w + Int64(tidx + k * self.threads) * 16))
        cute.arch.griddepcontrol_wait()
        cute.arch.griddepcontrol_launch_dependents()
        epoch = ptx.ld_b32(epoch_ptr)
        if tidx == 0:
            if bidx == 0:
                self._stamp(trace, 0)
            if arrive != 0:
                if bidx == 0:
                    ptx.fence_acq_rel_sys()
                    ptx.multimem_red_add_release_sys_u32(flag_a_mc, Int32(1))
            wait_flag(flag_a_local, (epoch + 1) * WORLD)
            if bidx == 0:
                self._stamp(trace, 1)
        cute.arch.barrier()
        rbytes = row * (HIDDEN * 2)
        sums = []
        for k in cutlass.range_constexpr(7):
            sums.append(ptx.multimem_ld_reduce_bf16x8(mc_in + rbytes + Int64(tidx + k * self.threads) * 16))
        res = []
        for k in cutlass.range_constexpr(7):
            res.append(ptx.ld_v4_b32(x0_local + rbytes + Int64(tidx + k * self.threads) * 16))
        xs = []
        ss = Float32(0.0)
        for k in cutlass.range_constexpr(7):
            pairs = []
            outs = []
            for e in cutlass.range_constexpr(4):
                s0 = ptx.bf16_lo(sums[k][e])
                s1 = ptx.bf16_hi(sums[k][e])
                r0 = ptx.bf16_lo(res[k][e])
                r1 = ptx.bf16_hi(res[k][e])
                x0 = s0 + r0
                x1 = s1 + r1
                ss = ss + x0 * x0
                ss = ss + x1 * x1
                pairs.append((x0, x1))
                outs.append(ptx.pack_bf16x2(x0, x1))
            ptx.st_v4_b32(x0_local + rbytes + Int64(tidx + k * self.threads) * 16, outs[0], outs[1], outs[2],
                          outs[3])
            xs.append(pairs)
        ss = ptx.warp_sum(ss)
        if tidx % 32 == 0:
            ptx.sts_f32(red + (tidx // 32) * 4, ss)
        cute.arch.barrier()
        if tidx == 0:
            if bidx == 0:
                self._stamp(trace, 2)
        ss = ptx.lds_f32(red) + ptx.lds_f32(red + 4) + ptx.lds_f32(red + 8) + ptx.lds_f32(red + 12)
        rstd = ptx.rsqrt(ss / Float32(HIDDEN) + Float32(EPS))
        for k in cutlass.range_constexpr(7):
            outs = []
            for e in cutlass.range_constexpr(4):
                a, b = xs[k][e]
                w0 = ptx.bf16_lo(ws[k][e])
                w1 = ptx.bf16_hi(ws[k][e])
                outs.append(ptx.pack_bf16x2(a * rstd * w0, b * rstd * w1))
            ptx.multimem_st_v4(h_mc + rbytes + Int64(tidx + k * self.threads) * 16, outs[0], outs[1], outs[2],
                               outs[3])
        cute.arch.barrier()
        if tidx == 0:
            if bidx == 0:
                self._stamp(trace, 3)
            if cutlass.const_expr(self.trace):
                old = ptx.atom_add_acq_rel_gpu_u32(counter, Int32(1))
                if old == nrows - 1:
                    ptx.st_b32_relaxed_gpu(counter, Int32(0))
                    ptx.fence_acq_rel_sys()
                    self._stamp(trace, 4)
                    ptx.multimem_red_add_release_sys_u32(flag_b_mc, Int32(1))
                    self._stamp(trace, 5)
            else:
                last_cta_signal(counter, nrows, flag_b_mc)
