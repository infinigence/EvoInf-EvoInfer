"""NVLS collectives of the K3 layer (CuTe DSL, inline PTX multimem), on torch symmetric memory.

``SymBuf``: one symmetric BF16 buffer (every rank's copy, its multicast alias) and a symmetric INT32 flag array
(4 x MAX_GRID) for the per-block barriers. Barrier protocol (per block b, per call): every rank's block b adds 1 to
flag[b] of every rank with one ``multimem.red.release.sys`` and waits until its own flag[b] reaches 8 x the barrier's
generation (monotonic counters: the generation is the block's own count of passes, entry in flags[2 G + b], exit in
flags[3 G + b]); the exit barrier uses flags[G + b].

``AllReduceFlat``: two-shot all-reduce of rows x width BF16 in place: this rank's contiguous 1/8 of the 16-byte vectors
is ``multimem.ld_reduce``d (FP32 accumulation) and ``multimem.st``d back to every rank; ``unroll`` loads in flight per
thread, a grid-stride loop over the shard.
"""
from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import Int32, Int64
from cutlass._mlir import ir
from cutlass._mlir.dialects import llvm
from cutlass.cute.runtime import make_ptr
from cutlass.cutlass_dsl import T, dsl_user_op

WORLD = 8
MAX_GRID = 160
_COMPILED = {}


def _asm(res, ops, s, cons, *, loc=None, ip=None):
    return llvm.inline_asm(res, ops, s, cons, has_side_effects=True, asm_dialect=0, loc=loc, ip=ip)


def _v(x, ty, loc, ip):
    return ty(x).ir_value(loc=loc, ip=ip)


@dsl_user_op
def griddep_wait(*, loc=None, ip=None):
    _asm(None, [], "griddepcontrol.wait;", "", loc=loc, ip=ip)


@dsl_user_op
def griddep_launch(*, loc=None, ip=None):
    _asm(None, [], "griddepcontrol.launch_dependents;", "", loc=loc, ip=ip)


def _ld_reduce_op(sem):
    @dsl_user_op
    def ld_reduce(addr, *, loc=None, ip=None):
        st = ir.Type.parse("!llvm.struct<(i32, i32, i32, i32)>")
        q = "" if sem == "weak" else f".{sem}"
        r = _asm(st, [_v(addr, Int64, loc, ip)],
                 f"multimem.ld_reduce{q}.global.add.acc::f32.v4.bf16x2 {{$0, $1, $2, $3}}, [$4];",
                 "=r,=r,=r,=r,l", loc=loc, ip=ip)
        return tuple(Int32(llvm.extractvalue(T.i32(), r, [i], loc=loc, ip=ip)) for i in range(4))
    return ld_reduce


def _st_op(sem):
    @dsl_user_op
    def st(addr, a, b, c, d, *, loc=None, ip=None):
        q = "" if sem == "weak" else f".{sem}"
        _asm(None, [_v(addr, Int64, loc, ip)] + [_v(x, Int32, loc, ip) for x in (a, b, c, d)],
             f"multimem.st{q}.global.v4.f32 [$0], {{$1, $2, $3, $4}};", "l,r,r,r,r", loc=loc, ip=ip)
    return st


@dsl_user_op
def mc_arrive(addr, *, loc=None, ip=None):
    _asm(None, [_v(addr, Int64, loc, ip)], "multimem.red.release.sys.global.add.u32 [$0], 1;", "l", loc=loc, ip=ip)


@dsl_user_op
def mc_arrive_relaxed(addr, *, loc=None, ip=None):
    _asm(None, [_v(addr, Int64, loc, ip)], "multimem.red.relaxed.sys.global.add.u32 [$0], 1;", "l", loc=loc, ip=ip)


@dsl_user_op
def ld_relaxed_sys(addr, *, loc=None, ip=None) -> Int32:
    return Int32(_asm(T.i32(), [_v(addr, Int64, loc, ip)], "ld.relaxed.sys.global.u32 $0, [$1];", "=r,l",
                      loc=loc, ip=ip))


@dsl_user_op
def fence_acq_rel_sys(*, loc=None, ip=None):
    _asm(None, [], "fence.acq_rel.sys;", "", loc=loc, ip=ip)


@dsl_user_op
def ld_acquire_sys(addr, *, loc=None, ip=None) -> Int32:
    return Int32(_asm(T.i32(), [_v(addr, Int64, loc, ip)], "ld.acquire.sys.global.u32 $0, [$1];", "=r,l",
                      loc=loc, ip=ip))


@dsl_user_op
def ld_u32(addr, *, loc=None, ip=None) -> Int32:
    return Int32(_asm(T.i32(), [_v(addr, Int64, loc, ip)], "ld.global.u32 $0, [$1];", "=r,l", loc=loc, ip=ip))


@dsl_user_op
def st_u32(addr, val, *, loc=None, ip=None):
    _asm(None, [_v(addr, Int64, loc, ip), _v(val, Int32, loc, ip)], "st.global.u32 [$0], $1;", "l,r", loc=loc, ip=ip)


@cute.jit
def block_barrier(flags: Int64, flags_mc: Int64, slot: Int32, target: Int32, release: cutlass.Constexpr = True,
                  poll: cutlass.Constexpr = "acq"):
    """Thread 0: arrive on flag[slot] of every rank, wait for the 8 arrivals of this generation on our copy.
    release: the arrival orders this CTA's earlier writes (sys scope); False: a relaxed arrival (the data was
    ordered by other means, e.g. the PDL wait). poll "acq": ld.acquire.sys spins; "rlx": relaxed spins, one
    fence.acq_rel.sys after."""
    if cutlass.const_expr(release):
        mc_arrive(flags_mc + Int64(slot) * 4)
    else:
        mc_arrive_relaxed(flags_mc + Int64(slot) * 4)
    if cutlass.const_expr(poll == "acq"):
        seen = ld_acquire_sys(flags + Int64(slot) * 4)
        while seen < target:
            seen = ld_acquire_sys(flags + Int64(slot) * 4)
    else:
        seen = ld_relaxed_sys(flags + Int64(slot) * 4)
        while seen < target:
            seen = ld_relaxed_sys(flags + Int64(slot) * 4)
        fence_acq_rel_sys()


class AllReduceFlat:
    def __init__(self, rank: int, threads: int = 256, unroll: int = 8, sem: str = "weak", barrier="RR",
                 grid_max: int = MAX_GRID, poll: str = "acq"):
        # barrier: two letters, entry then exit: "R" release arrival, "r" relaxed arrival, "n" none
        if barrier is True:
            barrier = "RR"
        elif barrier is False:
            barrier = "nn"
        self.rank, self.threads, self.unroll, self.sem, self.barrier = rank, threads, unroll, sem, barrier
        self.poll = poll
        self.grid_max = grid_max
        self.ld_reduce = _ld_reduce_op(sem)
        self.st = _st_op(sem)

    @cute.jit
    def __call__(self, mc: cute.Pointer, flags: cute.Pointer, flags_mc: cute.Pointer, n_vecs: Int32, grid: Int32,
                 stream: cuda.CUstream):
        self.kernel(mc, flags, flags_mc, n_vecs).launch(grid=[grid, 1, 1], block=[self.threads, 1, 1], stream=stream,
                                                        use_pdl=True)

    @cute.kernel
    def kernel(self, mc: cute.Pointer, flags: cute.Pointer, flags_mc: cute.Pointer, n_vecs: Int32):
        tid, _, _ = cute.arch.thread_idx()
        bid, _, _ = cute.arch.block_idx()
        grid, _, _ = cute.arch.grid_dim()
        G = self.grid_max
        fl = Int64(flags.toint())
        flm = Int64(flags_mc.toint())
        # per barrier its own local generation (entry: flags[2G + b], exit: flags[3G + b]), advanced only when the
        # barrier runs, so any mix of barrier modes keeps every counter consistent across the ranks
        gen = Int32(0)
        gen_x = Int32(0)
        if tid == 0:
            gen = ld_u32(fl + Int64(2 * G + bid) * 4) + 1
            gen_x = ld_u32(fl + Int64(3 * G + bid) * 4) + 1
        griddep_wait()
        if cutlass.const_expr(self.barrier[0] != "n"):
            if tid == 0:
                st_u32(fl + Int64(2 * G + bid) * 4, gen)
                block_barrier(fl, flm, bid, gen * WORLD, self.barrier[0] == "R", self.poll)
            cute.arch.sync_threads()
        # this rank's contiguous shard of the 16-byte vectors
        per = n_vecs // WORLD
        base = Int64(mc.toint()) + Int64(self.rank) * Int64(per) * 16
        step = grid * self.threads
        U = self.unroll
        v = bid * self.threads + tid
        while v + (U - 1) * step < per:
            words = []
            for u in cutlass.range_constexpr(U):
                words.append(self.ld_reduce(base + Int64(v + u * step) * 16))
            for u in cutlass.range_constexpr(U):
                w = words[u]
                self.st(base + Int64(v + u * step) * 16, w[0], w[1], w[2], w[3])
            v = v + U * step
        while v < per:
            w = self.ld_reduce(base + Int64(v) * 16)
            self.st(base + Int64(v) * 16, w[0], w[1], w[2], w[3])
            v = v + step
        griddep_launch()
        if cutlass.const_expr(self.barrier[1] != "n"):
            cute.arch.sync_threads()
            if tid == 0:
                st_u32(fl + Int64(3 * G + bid) * 4, gen_x)
                block_barrier(fl, flm, G + bid, gen_x * WORLD, self.barrier[1] == "R", self.poll)
            cute.arch.sync_threads()


class SymBuf:
    """A symmetric BF16 buffer of ``numel`` elements and its barrier flags (3 x MAX_GRID INT32), rendezvoused on
    ``group_name`` (collective: every rank, same order)."""

    def __init__(self, device, group_name, numel):
        from torch._C._distributed_c10d import _SymmetricMemory

        with torch.inference_mode(False):
            self.buf = _SymmetricMemory.empty_strided_p2p((numel,), [1], torch.bfloat16, device, group_name)
            self.flags = _SymmetricMemory.empty_strided_p2p((4 * MAX_GRID,), [1], torch.int32, device, group_name)
        self.flags.zero_()
        self.h = _SymmetricMemory.rendezvous(self.buf)
        self.fh = _SymmetricMemory.rendezvous(self.flags)
        assert self.h.multicast_ptr and self.fh.multicast_ptr
        self.mc = int(self.h.multicast_ptr)
        self.flags_mc = int(self.fh.multicast_ptr)


def _ptr(address, dtype=cutlass.BFloat16):
    return make_ptr(dtype, address if isinstance(address, int) else address.data_ptr(), cute.AddressSpace.gmem,
                    assumed_align=16)


def all_reduce_flat(sb: SymBuf, numel: int, rank: int, grid: int, threads=256, unroll=8, sem="weak", barrier="RR",
                    poll="acq"):
    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    key = ("flat", rank, threads, unroll, sem, barrier, poll)
    args = (_ptr(sb.mc), _ptr(sb.flags, cutlass.Int32), _ptr(sb.flags_mc, cutlass.Int32), Int32(numel // 8),
            Int32(grid), stream)
    if key not in _COMPILED:
        _COMPILED[key] = cute.compile(AllReduceFlat(rank, threads, unroll, sem, barrier, poll=poll), *args)
    _COMPILED[key](*args)
