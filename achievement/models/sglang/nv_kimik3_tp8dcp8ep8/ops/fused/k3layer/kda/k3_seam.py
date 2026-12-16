"""The attention / MoE seam of the K3 layer in one CuTe-DSL kernel: the o_proj all-reduce with the residual prefix and
the MLP-side attention-residual aggregation, as reduce-scatter -> per-row work -> all-gather over NVLS multicast.

Rank r owns the rows t = r * bs .. r * bs + bs - 1 (bs = N / 8); one CTA of 896 threads (one 16-byte vector of the
7168-wide row per thread) per owned row:

    bank rows of t (and cw / ow)        bulk-copied to smem before griddepcontrol.wait (call inputs no kernel
                                         writes; cw / ow to registers)
    entry barrier                        relaxed multimem arrival on slot b of every rank after the PDL wait (the local
                                         o_proj is complete), spin until the 8 ranks arrived
    x[t] = bf16(ld_reduce(P[t]) + h[t])  multimem.ld_reduce.acc::f32 of the 8 partials (SGLang's pull kernel's math)
    y[t] = aggregate(bank[t, :nvb], x[t]; cw, ow)    (k3_agg's math)
    x[t], y[t] -> every rank             multimem.st (x in place over P[t]: only rank r reads P[t]; with x_local
                                         x[t] goes to this rank's copy only)
    exit barrier                         release arrival on slot G + b, spin: every rank's stores of row b are visible

P / x live in one symmetric buffer, y in another; the flags are a third (k3_comm.SymBuf: entry, exit, the local
generation counters, the two-level exit barrier's slots, the per-CTA exit generations).
"""
from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils as utils
import torch
from cutlass import Float32, Int32, Int64
from cutlass._mlir import ir
from cutlass._mlir.dialects import llvm
from cutlass.cute.runtime import make_ptr
from cutlass.cutlass_dsl import T, dsl_user_op

HIDDEN = 7168
ROW_BYTES = HIDDEN * 2
THREADS = 896
WARPS = THREADS // 32
VECS = HIDDEN // (THREADS * 8)        # 1 vector of 8 BF16 per thread
WORLD = 8
MAX_GRID = 64                         # owned rows per rank (bs <= 48)
EPS = 1e-5
LOG2E = 1.4426950408889634
_COMPILED = {}
# preferred shared-memory carve-out (percent, -1 = driver default) of the seam kernel (see k3_tail.CARVEOUT)
import os as _os
CARVEOUT = int(_os.environ.get("K3_SEAM_CARVEOUT", "-1"))
PROBE = False
PROBE_BUF = 0
# two-level exit barrier slots of the 4 x MAX_GRID flag array: the local CTA-done counter, CTA 0's local generation
# count, the 8-rank arrival flag (written by every rank's multimem red)
F_DONE, F_XGEN, F_XFLAG = 3 * MAX_GRID, 3 * MAX_GRID + 1, 3 * MAX_GRID + 2
F_CGEN = 4 * MAX_GRID          # per-CTA exit barrier ("cta" mode): its own generation per CTA (every mode keeps
                               # its own counters, so modes can alternate within one process)
# LAMPORT: the all-gathered buffers (y here, h_next in k3_tail) carry their own completion flag -- the one-shot
# Lamport protocol: the local copy is re-armed with the BF16 sentinel -0.0 (0x8000) before the call's stores can
# land (y: by the previous call's UpFused producers / the prologue; h_next: by this kernel, after its entry barrier),
# every stored word is canonicalized (-0.0 -> +0.0, exact), and instead of the exit barrier every CTA polls its slice
# of the local copy until no 16-byte chunk is still the sentinel (each multicast store lands whole). No sys-scope
# release / acquire round trip after the stores: the exit costs the landing of the data alone.
LAMPORT = _os.environ.get("K3_LAMPORT", "0") == "1"
SENT = -2147450880             # 0x80008000: two BF16 -0.0
SENT_I16 = -32768              # 0x8000 as int16 (torch fill value)
POLL_SLEEP_NS = 400            # back-off between poll rounds
STAGGER_MIN_BS = int(_os.environ.get("K3_SEAM_STAGGER", "0"))
F_STAG, F_STAG_PASS = 330, 331  # local flag slots: the first group's done count, the second group's pass count
# PRE: the bank rows' RMSNorm statistics (sum of squares, dot with the score weights -- call inputs) are computed
# before the PDL wait and the entry barrier, so after the reduce-scatter only the prefix row's statistics, the
# softmax, the mix and the output norm remain before the y stores (which start the ingress-bound all-gather)
PRE = _os.environ.get("K3_SEAM_PRE", "1") == "1"


def _asm(res, ops, s, cons, *, loc=None, ip=None):
    return llvm.inline_asm(res, ops, s, cons, has_side_effects=True, asm_dialect=0, loc=loc, ip=ip)


def _pure(res, ops, s, cons, *, loc=None, ip=None):
    return llvm.inline_asm(res, ops, s, cons, has_side_effects=False, asm_dialect=0, loc=loc, ip=ip)


def _v(x, ty, loc, ip):
    return ty(x).ir_value(loc=loc, ip=ip)


def _v4(r, loc, ip):
    return tuple(Int32(llvm.extractvalue(T.i32(), r, [i], loc=loc, ip=ip)) for i in range(4))


_V4 = "!llvm.struct<(i32, i32, i32, i32)>"


@dsl_user_op
def griddep_wait(*, loc=None, ip=None):
    _asm(None, [], "griddepcontrol.wait;", "", loc=loc, ip=ip)


@dsl_user_op
def griddep_launch(*, loc=None, ip=None):
    _asm(None, [], "griddepcontrol.launch_dependents;", "", loc=loc, ip=ip)


@dsl_user_op
def globaltimer(*, loc=None, ip=None) -> Int64:
    return Int64(_asm(T.i64(), [], "mov.u64 $0, %globaltimer;", "=l", loc=loc, ip=ip))


@dsl_user_op
def smid(*, loc=None, ip=None) -> Int32:
    return Int32(_asm(T.i32(), [], "mov.u32 $0, %smid;", "=r", loc=loc, ip=ip))


@dsl_user_op
def st_u64(addr, val, *, loc=None, ip=None):
    _asm(None, [_v(addr, Int64, loc, ip), _v(val, Int64, loc, ip)], "st.global.u64 [$0], $1;", "l,l", loc=loc, ip=ip)


@dsl_user_op
def ld_nc_v4(addr, *, loc=None, ip=None):
    return _v4(_pure(ir.Type.parse(_V4), [_v(addr, Int64, loc, ip)], "ld.global.nc.v4.b32 {$0, $1, $2, $3}, [$4];",
                     "=r,=r,=r,=r,l", loc=loc, ip=ip), loc, ip)


@dsl_user_op
def ld_v4(addr, *, loc=None, ip=None):
    """16-byte load of data an earlier kernel wrote (L2 only: L1 is not coherent, and an earlier call's CTA on this SM
    may hold the line)."""
    return _v4(_asm(ir.Type.parse(_V4), [_v(addr, Int64, loc, ip)], "ld.global.cg.v4.b32 {$0, $1, $2, $3}, [$4];",
                    "=r,=r,=r,=r,l", loc=loc, ip=ip), loc, ip)


@dsl_user_op
def mc_ld_reduce(addr, *, loc=None, ip=None):
    return _v4(_asm(ir.Type.parse(_V4), [_v(addr, Int64, loc, ip)],
                    "multimem.ld_reduce.global.add.acc::f32.v4.bf16x2 {$0, $1, $2, $3}, [$4];", "=r,=r,=r,=r,l",
                    loc=loc, ip=ip), loc, ip)


@dsl_user_op
def mc_st(addr, a, b, c, d, *, loc=None, ip=None):
    _asm(None, [_v(addr, Int64, loc, ip)] + [_v(x, Int32, loc, ip) for x in (a, b, c, d)],
         "multimem.st.global.v4.f32 [$0], {$1, $2, $3, $4};", "l,r,r,r,r", loc=loc, ip=ip)


@dsl_user_op
def mc_arrive(addr, release, *, loc=None, ip=None):
    sem = "release" if release else "relaxed"
    _asm(None, [_v(addr, Int64, loc, ip)], f"multimem.red.{sem}.sys.global.add.u32 [$0], 1;", "l", loc=loc, ip=ip)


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


@dsl_user_op
def st_shared_f32(addr, val, *, loc=None, ip=None):
    _asm(None, [_v(addr, Int32, loc, ip), _v(val, Float32, loc, ip)], "st.shared.f32 [$0], $1;", "r,f",
         loc=loc, ip=ip)


@dsl_user_op
def ld_shared_f32(addr, *, loc=None, ip=None) -> Float32:
    return Float32(_asm(T.f32(), [_v(addr, Int32, loc, ip)], "ld.shared.f32 $0, [$1];", "=f,r", loc=loc, ip=ip))


@dsl_user_op
def st_shared_b16(addr, val, *, loc=None, ip=None):
    """2-byte shared store of the low 16 bits of val."""
    _asm(None, [_v(addr, Int32, loc, ip), _v(val, Int32, loc, ip)],
         "{\n\t.reg .b16 h;\n\tcvt.u16.u32 h, $1;\n\tst.shared.b16 [$0], h;\n\t}", "r,r", loc=loc, ip=ip)


@dsl_user_op
def st_shared_u32(addr, val, *, loc=None, ip=None):
    _asm(None, [_v(addr, Int32, loc, ip), _v(val, Int32, loc, ip)], "st.shared.u32 [$0], $1;", "r,r", loc=loc, ip=ip)


@dsl_user_op
def ld_shared_u32(addr, *, loc=None, ip=None) -> Int32:
    return Int32(_asm(T.i32(), [_v(addr, Int32, loc, ip)], "ld.shared.u32 $0, [$1];", "=r,r", loc=loc, ip=ip))


@dsl_user_op
def lo(w, *, loc=None, ip=None) -> Float32:
    return Float32(_pure(T.f32(), [_v(w, Int32, loc, ip)], "shl.b32 $0, $1, 16;", "=f,r", loc=loc, ip=ip))


@dsl_user_op
def hi(w, *, loc=None, ip=None) -> Float32:
    return Float32(_pure(T.f32(), [_v(w, Int32, loc, ip)], "and.b32 $0, $1, 0xffff0000;", "=f,r", loc=loc, ip=ip))


@dsl_user_op
def pack(a, b, *, loc=None, ip=None) -> Int32:
    return Int32(_pure(T.i32(), [_v(b, Float32, loc, ip), _v(a, Float32, loc, ip)], "cvt.rn.bf16x2.f32 $0, $1, $2;",
                       "=r,f,f", loc=loc, ip=ip))


@dsl_user_op
def rsqrt(x, *, loc=None, ip=None) -> Float32:
    return Float32(_pure(T.f32(), [_v(x, Float32, loc, ip)], "rsqrt.approx.f32 $0, $1;", "=f,f", loc=loc, ip=ip))


@dsl_user_op
def ex2(x, *, loc=None, ip=None) -> Float32:
    return Float32(_pure(T.f32(), [_v(x, Float32, loc, ip)], "ex2.approx.f32 $0, $1;", "=f,f", loc=loc, ip=ip))


@dsl_user_op
def rcp(x, *, loc=None, ip=None) -> Float32:
    return Float32(_pure(T.f32(), [_v(x, Float32, loc, ip)], "rcp.approx.f32 $0, $1;", "=f,f", loc=loc, ip=ip))


@dsl_user_op
def mbar_init(addr, count, *, loc=None, ip=None):
    _asm(None, [_v(addr, Int32, loc, ip), _v(count, Int32, loc, ip)], "mbarrier.init.shared::cta.b64 [$0], $1;",
         "r,r", loc=loc, ip=ip)


@dsl_user_op
def mbar_init_fence(*, loc=None, ip=None):
    _asm(None, [], "fence.mbarrier_init.release.cluster;", "", loc=loc, ip=ip)


@dsl_user_op
def mbar_expect_tx(addr, nbytes, *, loc=None, ip=None):
    _asm(None, [_v(addr, Int32, loc, ip), _v(nbytes, Int32, loc, ip)],
         "mbarrier.arrive.expect_tx.shared::cta.b64 _, [$0], $1;", "r,r", loc=loc, ip=ip)


@dsl_user_op
def mbar_wait(addr, parity, *, loc=None, ip=None):
    _asm(None, [_v(addr, Int32, loc, ip), _v(parity, Int32, loc, ip)],
         "{\n\t.reg .pred p;\n\tLAB_WAIT:\n\tmbarrier.try_wait.parity.shared::cta.b64 p, [$0], $1;\n\t"
         "@!p bra LAB_WAIT;\n\t}", "r,r", loc=loc, ip=ip)


@dsl_user_op
def bulk_g2s(dst, src, nbytes, mbar, *, loc=None, ip=None):
    _asm(None, [_v(dst, Int32, loc, ip), _v(src, Int64, loc, ip), _v(nbytes, Int32, loc, ip),
                _v(mbar, Int32, loc, ip)],
         "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [$0], [$1], $2, [$3];", "r,l,r,r",
         loc=loc, ip=ip)


@dsl_user_op
def ld_shared_v4(addr, *, loc=None, ip=None):
    return _v4(_asm(ir.Type.parse(_V4), [_v(addr, Int32, loc, ip)], "ld.shared.v4.b32 {$0, $1, $2, $3}, [$4];",
                    "=r,=r,=r,=r,r", loc=loc, ip=ip), loc, ip)


@dsl_user_op
def prefetch_l2(addr, nbytes, *, loc=None, ip=None):
    _asm(None, [_v(addr, Int64, loc, ip), _v(nbytes, Int32, loc, ip)], "cp.async.bulk.prefetch.L2.global [$0], $1;",
         "l,r", loc=loc, ip=ip)


@dsl_user_op
def st_v4(addr, a, b, c, d, *, loc=None, ip=None):
    _asm(None, [_v(addr, Int64, loc, ip)] + [_v(x, Int32, loc, ip) for x in (a, b, c, d)],
         "st.global.v4.b32 [$0], {$1, $2, $3, $4};", "l,r,r,r,r", loc=loc, ip=ip)


@dsl_user_op
def ld_cg_v4(addr, *, loc=None, ip=None):
    return _v4(_asm(ir.Type.parse(_V4), [_v(addr, Int64, loc, ip)], "ld.global.cg.v4.b32 {$0, $1, $2, $3}, [$4];",
                    "=r,=r,=r,=r,l", loc=loc, ip=ip), loc, ip)


@dsl_user_op
def f32_bits(x, *, loc=None, ip=None) -> Int32:
    return Int32(_pure(T.i32(), [_v(x, Float32, loc, ip)], "mov.b32 $0, $1;", "=r,f", loc=loc, ip=ip))


@dsl_user_op
def f32_from_bits(x, *, loc=None, ip=None) -> Float32:
    return Float32(_pure(T.f32(), [_v(x, Int32, loc, ip)], "mov.b32 $0, $1;", "=f,r", loc=loc, ip=ip))


@dsl_user_op
def bf16x2_add(a, b, *, loc=None, ip=None) -> Int32:
    return Int32(_pure(T.i32(), [_v(a, Int32, loc, ip), _v(b, Int32, loc, ip)], "add.rn.bf16x2 $0, $1, $2;",
                       "=r,r,r", loc=loc, ip=ip))


@dsl_user_op
def red_release_gpu(addr, val, *, loc=None, ip=None):
    _asm(None, [_v(addr, Int64, loc, ip), _v(val, Int32, loc, ip)], "red.release.gpu.global.add.u32 [$0], $1;",
         "l,r", loc=loc, ip=ip)


@dsl_user_op
def ld_acquire_gpu(addr, *, loc=None, ip=None) -> Int32:
    return Int32(_asm(T.i32(), [_v(addr, Int64, loc, ip)], "ld.acquire.gpu.global.u32 $0, [$1];", "=r,l",
                      loc=loc, ip=ip))


@dsl_user_op
def ld_volatile_v4(addr, *, loc=None, ip=None):
    """16-byte poll load of a buffer remote ranks store into (L2 only, never satisfied from L1)."""
    return _v4(_asm(ir.Type.parse(_V4), [_v(addr, Int64, loc, ip)],
                    "ld.volatile.global.v4.b32 {$0, $1, $2, $3}, [$4];", "=r,=r,=r,=r,l", loc=loc, ip=ip), loc, ip)


@dsl_user_op
def any_sentinel(a, b, c, d, *, loc=None, ip=None) -> Int32:
    """1 if any of the four words is the BF16x2 sentinel 0x80008000 (a chunk not yet landed), else 0."""
    return Int32(_pure(T.i32(), [_v(x, Int32, loc, ip) for x in (a, b, c, d)],
                       "{\n\t.reg .pred p0, p1, p2, p3;\n\t"
                       "setp.eq.b32 p0, $1, 0x80008000;\n\tsetp.eq.b32 p1, $2, 0x80008000;\n\t"
                       "setp.eq.b32 p2, $3, 0x80008000;\n\tsetp.eq.b32 p3, $4, 0x80008000;\n\t"
                       "or.pred p0, p0, p1;\n\tor.pred p2, p2, p3;\n\tor.pred p0, p0, p2;\n\t"
                       "selp.u32 $0, 1, 0, p0;\n\t}", "=r,r,r,r,r", loc=loc, ip=ip))


@dsl_user_op
def canon_bf16x2(w, *, loc=None, ip=None) -> Int32:
    """Both BF16 halves of w with -0.0 replaced by +0.0: w + (+0.0) in round-to-nearest is exact for every other
    value (subnormals kept), so no landed word can equal the sentinel."""
    return Int32(_pure(T.i32(), [_v(w, Int32, loc, ip)],
                       "{\n\t.reg .b32 z;\n\tmov.b32 z, 0;\n\tadd.rn.bf16x2 $0, $1, z;\n\t}", "=r,r", loc=loc, ip=ip))


@dsl_user_op
def st_cluster_v4(caddr, a, b, c, d, *, loc=None, ip=None):
    """16-byte store to a shared::cluster address (another CTA's smem, from mapa)."""
    _asm(None, [_v(caddr, Int32, loc, ip)] + [_v(x, Int32, loc, ip) for x in (a, b, c, d)],
         "st.shared::cluster.v4.b32 [$0], {$1, $2, $3, $4};", "r,r,r,r,r", loc=loc, ip=ip)


@dsl_user_op
def nanosleep(ns, *, loc=None, ip=None):
    _asm(None, [_v(ns, Int32, loc, ip)], "nanosleep.u32 $0;", "r", loc=loc, ip=ip)


@dsl_user_op
def fence_acq_rel_gpu(*, loc=None, ip=None):
    _asm(None, [], "fence.acq_rel.gpu;", "", loc=loc, ip=ip)


@dsl_user_op
def atom_add_acq_rel_gpu(addr, val, *, loc=None, ip=None) -> Int32:
    return Int32(_asm(T.i32(), [_v(addr, Int64, loc, ip), _v(val, Int32, loc, ip)],
                      "atom.acq_rel.gpu.global.add.u32 $0, [$1], $2;", "=r,l,r", loc=loc, ip=ip))


@cute.jit
def poll_landed(buf: Int64, idx0: Int32, stride: Int32, total: Int32, n_max: cutlass.Constexpr):
    """Spin until the n_max chunks idx0 + k * stride (k < n_max; indices clamped below total: a clamped chunk re-checks
    the last one) of the local buffer are no longer the sentinel; all n_max loads of a round are in flight together."""
    pending = Int32(1)
    while pending != 0:
        words = []
        for k in cutlass.range_constexpr(n_max):
            idx = idx0 + k * stride
            if idx > total - 1:
                idx = total - 1
            words.append(ld_volatile_v4(buf + Int64(idx) * 16))
        miss = Int32(0)
        for k in cutlass.range_constexpr(n_max):
            w = words[k]
            miss = miss | any_sentinel(w[0], w[1], w[2], w[3])
        pending = miss
        if pending != 0:
            nanosleep(Int32(POLL_SLEEP_NS))
    fence_acq_rel_gpu()


@cute.jit
def spin_until_gpu(addr: Int64, target: Int32):
    seen = ld_acquire_gpu(addr)
    while seen < target:
        seen = ld_acquire_gpu(addr)


@cute.jit
def spin_until(addr: Int64, target: Int32):
    seen = ld_acquire_sys(addr)
    while seen < target:
        seen = ld_acquire_sys(addr)


@cute.jit
def gpu_exit_barrier(fl: Int64, flm: Int64, b: Int32, n_ctas: Int32, f_done: cutlass.Constexpr,
                     f_gen: cutlass.Constexpr, f_flag: cutlass.Constexpr):
    """Thread 0 of each of the n_ctas CTAs, after the CTA's stores: CTA b releases (gpu scope) on the local done
    counter; CTA 0 acquires all n_ctas releases, resets the counter (no CTA of the next call can arrive before this
    grid completes), does this GPU's one sys-scope release arrival on every rank and waits for the 8 ranks'."""
    red_release_gpu(fl + Int64(f_done) * 4, 1)
    if b == 0:
        spin_until_gpu(fl + Int64(f_done) * 4, n_ctas)
        st_u32(fl + Int64(f_done) * 4, 0)
        g = ld_u32(fl + Int64(f_gen) * 4) + 1
        st_u32(fl + Int64(f_gen) * 4, g)
        mc_arrive(flm + Int64(f_flag) * 4, True)
        spin_until(fl + Int64(f_flag) * 4, g * WORLD)


class Seam1:
    """One compiled kernel per (rank, nvb)."""

    def __init__(self, rank: int, nvb: int, x_local: bool = False, exit_mode: str = "gpu", lamport: bool = False,
                 stagger: bool = False, pre: bool = False):
        assert 1 <= nvb <= 8 and exit_mode in ("cta", "gpu")
        self.rank, self.nvb = rank, nvb
        self.stagger = stagger       # STAGGER: two row groups (see above)
        self.pre = pre               # PRE: bank-row statistics before the entry barrier (see above)
        # x_local: x[t] is stored only to this rank's copy (its only reader is this rank's token-split tail)
        self.x_local = x_local
        self.exit_mode = exit_mode
        # lamport (LAMPORT): no exit barrier -- the y stores are canonicalized and every CTA polls rows 8 b .. 8 b + 7
        # of this rank's y copy (one chunk per thread and row) until no chunk is the sentinel; this kernel also
        # re-arms this rank's h_next copy (hn_loc) with the sentinel for the call's UpFused (whose remote stores come
        # after the LatentNorm barrier, i.e. after this grid has completed)
        self.lamport = lamport

    @cute.jit
    def __call__(self, p_mc: cute.Pointer, p_loc: cute.Pointer, y_mc: cute.Pointer, h: cute.Pointer,
                 bank: cute.Pointer, cw: cute.Pointer, ow: cute.Pointer, flags: cute.Pointer, flags_mc: cute.Pointer,
                 bs: Int32, y_loc: cute.Pointer, hn_loc: cute.Pointer, stream: cuda.CUstream):
        R = self.nvb + 1

        @cute.struct
        class Storage:
            mbar: cutlass.Int64
            red1: cute.struct.MemRange[cutlass.Float32, WARPS * 2 * R]
            red2: cute.struct.MemRange[cutlass.Float32, WARPS]
            buf: cute.struct.Align[cute.struct.MemRange[cutlass.Uint8, self.nvb * ROW_BYTES], 128]

        self.storage = Storage
        kw = {"preferred_smem_carveout": CARVEOUT} if CARVEOUT >= 0 else {}
        self.kernel(p_mc, p_loc, y_mc, h, bank, cw, ow, flags, flags_mc, bs, y_loc, hn_loc).launch(
            grid=[bs, 1, 1], block=[THREADS, 1, 1], stream=stream, use_pdl=True, **kw)

    @cute.kernel
    def kernel(self, p_mc: cute.Pointer, p_loc: cute.Pointer, y_mc: cute.Pointer, h: cute.Pointer,
               bank: cute.Pointer, cw: cute.Pointer, ow: cute.Pointer, flags: cute.Pointer, flags_mc: cute.Pointer,
               bs: Int32, y_loc: cute.Pointer, hn_loc: cute.Pointer):
        nvb = self.nvb
        R = nvb + 1
        tid, _, _ = cute.arch.thread_idx()
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        lane = cute.arch.lane_idx()
        b, _, _ = cute.arch.block_idx()
        st = utils.SmemAllocator().allocate(self.storage)
        red1 = Int32(st.red1.data_ptr().toint())
        red2 = Int32(st.red2.data_ptr().toint())
        mbar = Int32(st.mbar.ptr.toint())
        buf = Int32(st.buf.data_ptr().toint())
        G = MAX_GRID
        fl = Int64(flags.toint())
        flm = Int64(flags_mc.toint())
        t = self.rank * bs + b                                  # the owned row
        row_off = Int64(t) * ROW_BYTES
        probe = Int64(PROBE_BUF) + Int64(b) * 64
        if cutlass.const_expr(PROBE):
            if tid == 0:
                st_u64(probe, Int64(smid()))
                st_u64(probe + 8, globaltimer())
        # ---- call inputs (no kernel of the layer writes them): the bank rows to smem, cw / ow to registers
        if tid == 0:
            mbar_init(mbar, 1)
            mbar_init_fence()
            mbar_expect_tx(mbar, nvb * ROW_BYTES)
            for j in cutlass.range_constexpr(nvb):
                bulk_g2s(buf + j * ROW_BYTES, Int64(bank.toint()) + (Int64(t) * 8 + j) * ROW_BYTES, ROW_BYTES, mbar)
        cwv = []
        owv = []
        for c in cutlass.range_constexpr(VECS):
            cwv.extend(ld_nc_v4(Int64(cw.toint()) + (c * THREADS + tid) * 16))
            owv.extend(ld_nc_v4(Int64(ow.toint()) + (c * THREADS + tid) * 16))
        gen = Int32(0)
        if tid == 0:
            gen = ld_u32(fl + Int64(2 * G + b) * 4) + 1
        griddep_launch()
        if cutlass.const_expr(self.pre):
            # the bank rows' statistics (call inputs) before the wait: their warp sums into red1 slots 2 j, 2 j + 1
            cute.arch.sync_threads()                  # (thread 0's mbarrier init is visible to every thread)
            mbar_wait(mbar, 0)
            for j in cutlass.range_constexpr(nvb):
                ss = Float32(0.0)
                dt = Float32(0.0)
                ws_ = []
                for c in cutlass.range_constexpr(VECS):
                    ws_.extend(ld_shared_v4(buf + j * ROW_BYTES + (c * THREADS + tid) * 16))
                for i in cutlass.range_constexpr(VECS * 4):
                    w = ws_[i]
                    a, bb = lo(w), hi(w)
                    ss = ss + a * a + bb * bb
                    dt = dt + a * lo(cwv[i]) + bb * hi(cwv[i])
                ss = cute.arch.warp_reduction_sum(ss)
                dt = cute.arch.warp_reduction_sum(dt)
                if lane == 0:
                    st_shared_f32(red1 + (warp * 2 * R + 2 * j) * 4, ss)
                    st_shared_f32(red1 + (warp * 2 * R + 2 * j + 1) * 4, dt)
        griddep_wait()
        if cutlass.const_expr(PROBE):
            if tid == 0:
                st_u64(probe + 16, globaltimer())
        # ---- entry barrier: every rank's o_proj partial is complete (relaxed: the PDL wait ordered our writes)
        if tid == 0:
            st_u32(fl + Int64(2 * G + b) * 4, gen)
            mc_arrive(flm + Int64(b) * 4, False)
            spin_until(fl + Int64(b) * 4, gen * WORLD)
        cute.arch.sync_threads()
        if cutlass.const_expr(PROBE):
            if tid == 0:
                st_u64(probe + 24, globaltimer())
        if cutlass.const_expr(self.lamport):
            # re-arm this rank's h_next copy for the call's UpFused: rows 8 b .. 8 b + 7, chunk tid of each (every
            # remote store into it comes after the LatentNorm barrier, which this rank enters after this grid)
            for j in cutlass.range_constexpr(8):
                st_v4(Int64(hn_loc.toint()) + (Int64(8 * b + j) * ROW_BYTES + tid * 16), Int32(SENT), Int32(SENT),
                      Int32(SENT), Int32(SENT))
        half = bs // 2
        if cutlass.const_expr(self.stagger):
            # the second group waits until every first-group row has its partials (their ld_reduces returned)
            if b >= half:
                if tid == 0:
                    spin_until_gpu(fl + Int64(F_STAG) * 4, half)
                cute.arch.sync_threads()
        # ---- x = bf16(sum of the partials + h)
        xs = []
        for c in cutlass.range_constexpr(VECS):
            off = row_off + (c * THREADS + tid) * 16
            red = mc_ld_reduce(Int64(p_mc.toint()) + off)
            hv = ld_v4(Int64(h.toint()) + off)
            for q in cutlass.range_constexpr(4):
                xs.append(pack(lo(red[q]) + lo(hv[q]), hi(red[q]) + hi(hv[q])))
        for c in cutlass.range_constexpr(VECS):
            off = row_off + (c * THREADS + tid) * 16
            if cutlass.const_expr(self.x_local):
                st_v4(Int64(p_loc.toint()) + off, xs[4 * c], xs[4 * c + 1], xs[4 * c + 2], xs[4 * c + 3])
            else:
                mc_st(Int64(p_mc.toint()) + off, xs[4 * c], xs[4 * c + 1], xs[4 * c + 2], xs[4 * c + 3])
        if cutlass.const_expr(self.stagger):
            # a first-group row's reduce-scatter is complete (every thread holds its sum): release the second group
            if b < half:
                cute.arch.sync_threads()
                if tid == 0:
                    red_release_gpu(fl + Int64(F_STAG) * 4, 1)
        if cutlass.const_expr(PROBE):
            cute.arch.sync_threads()
            if tid == 0:
                st_u64(probe + 32, globaltimer())
        # ---- aggregation of the R rows (bank rows from smem, then the prefix x)
        if cutlass.const_expr(self.pre):
            # only the prefix row's statistics remain (the bank rows' are in red1 since before the wait)
            ss = Float32(0.0)
            dt = Float32(0.0)
            for i in cutlass.range_constexpr(VECS * 4):
                w = xs[i]
                a, bb = lo(w), hi(w)
                ss = ss + a * a + bb * bb
                dt = dt + a * lo(cwv[i]) + bb * hi(cwv[i])
            ss = cute.arch.warp_reduction_sum(ss)
            dt = cute.arch.warp_reduction_sum(dt)
            if lane == 0:
                st_shared_f32(red1 + (warp * 2 * R + 2 * nvb) * 4, ss)
                st_shared_f32(red1 + (warp * 2 * R + 2 * nvb + 1) * 4, dt)
        else:
            mbar_wait(mbar, 0)                    # (initialised by thread 0 before the entry barrier's sync)
            part = []
            for j in cutlass.range_constexpr(R):
                ss = Float32(0.0)
                dt = Float32(0.0)
                ws_ = xs
                if cutlass.const_expr(j < nvb):
                    ws_ = []
                    for c in cutlass.range_constexpr(VECS):
                        ws_.extend(ld_shared_v4(buf + j * ROW_BYTES + (c * THREADS + tid) * 16))
                for i in cutlass.range_constexpr(VECS * 4):
                    w = ws_[i]
                    a, bb = lo(w), hi(w)
                    ss = ss + a * a + bb * bb
                    dt = dt + a * lo(cwv[i]) + bb * hi(cwv[i])
                part.append(ss)
                part.append(dt)
            for i in cutlass.range_constexpr(2 * R):
                part[i] = cute.arch.warp_reduction_sum(part[i])
            if lane == 0:
                for i in cutlass.range_constexpr(2 * R):
                    st_shared_f32(red1 + (warp * 2 * R + i) * 4, part[i])
        cute.arch.sync_threads()
        tot = Float32(0.0)
        if lane < 2 * R:
            for w14 in cutlass.range_constexpr(WARPS):
                tot = tot + ld_shared_f32(red1 + (w14 * 2 * R + lane) * 4)
        score = []
        for j in cutlass.range_constexpr(R):
            ssj = cute.arch.shuffle_sync(tot, 2 * j)
            dtj = cute.arch.shuffle_sync(tot, 2 * j + 1)
            score.append(dtj * rsqrt(ssj * Float32(1.0 / HIDDEN) + Float32(EPS)))
        m = score[0]
        for j in cutlass.range_constexpr(1, R):
            m = cute.arch.fmax(m, score[j])
        wt = []
        zsum = Float32(0.0)
        for j in cutlass.range_constexpr(R):
            e = ex2((score[j] - m) * Float32(LOG2E))
            wt.append(e)
            zsum = zsum + e
        acc = [Float32(0.0)] * (VECS * 8)
        for j in cutlass.range_constexpr(R):
            ws_ = xs
            if cutlass.const_expr(j < nvb):
                ws_ = []
                for c in cutlass.range_constexpr(VECS):
                    ws_.extend(ld_shared_v4(buf + j * ROW_BYTES + (c * THREADS + tid) * 16))
            for i in cutlass.range_constexpr(VECS * 4):
                w = ws_[i]
                acc[2 * i] = acc[2 * i] + wt[j] * lo(w)
                acc[2 * i + 1] = acc[2 * i + 1] + wt[j] * hi(w)
        sq = Float32(0.0)
        for i in cutlass.range_constexpr(VECS * 8):
            sq = sq + acc[i] * acc[i]
        sq = cute.arch.warp_reduction_sum(sq)
        if lane == 0:
            st_shared_f32(red2 + warp * 4, sq)
        cute.arch.sync_threads()
        total_sq = Float32(0.0)
        for w14 in cutlass.range_constexpr(WARPS):
            total_sq = total_sq + ld_shared_f32(red2 + w14 * 4)
        inv = rcp(zsum)
        scale = inv * rsqrt(total_sq * inv * inv * Float32(1.0 / HIDDEN) + Float32(EPS))
        for c in cutlass.range_constexpr(VECS):
            o = []
            for q in cutlass.range_constexpr(4):
                i = 4 * c + q
                w = pack(acc[2 * i] * scale * lo(owv[i]), acc[2 * i + 1] * scale * hi(owv[i]))
                if cutlass.const_expr(self.lamport):
                    w = canon_bf16x2(w)
                o.append(w)
            mc_st(Int64(y_mc.toint()) + row_off + (c * THREADS + tid) * 16, o[0], o[1], o[2], o[3])
        # ---- exit barrier: every rank's stores of every row are visible here
        cute.arch.sync_threads()
        if cutlass.const_expr(PROBE):
            if tid == 0:
                st_u64(probe + 40, globaltimer())
        if cutlass.const_expr(self.lamport):
            # the data is the flag: rows 8 b .. 8 b + 7 of this rank's y copy, chunk tid of each row
            poll_landed(Int64(y_loc.toint()), Int32(8 * b) * (ROW_BYTES // 16) + tid, Int32(ROW_BYTES // 16),
                        bs * 8 * (ROW_BYTES // 16), 8)
        elif cutlass.const_expr(self.exit_mode == "cta"):
            if tid == 0:
                cg = ld_u32(fl + Int64(F_CGEN + b) * 4) + 1
                st_u32(fl + Int64(F_CGEN + b) * 4, cg)
                mc_arrive(flm + Int64(G + b) * 4, True)
                spin_until(fl + Int64(G + b) * 4, cg * WORLD)
        else:
            if tid == 0:
                gpu_exit_barrier(fl, flm, b, bs, F_DONE, F_XGEN, F_XFLAG)
        cute.arch.sync_threads()
        if cutlass.const_expr(self.stagger):
            # the last second-group CTA to leave resets the two local counters (the next call's seam starts after
            # this grid completes)
            if b >= half:
                if tid == 0:
                    old = atom_add_acq_rel_gpu(fl + Int64(F_STAG_PASS) * 4, 1)
                    if old == bs - half - 1:
                        st_u32(fl + Int64(F_STAG) * 4, 0)
                        st_u32(fl + Int64(F_STAG_PASS) * 4, 0)
        if cutlass.const_expr(PROBE):
            if tid == 0:
                st_u64(probe + 48, globaltimer())


def _ptr(address, dtype=cutlass.BFloat16):
    return make_ptr(dtype, address if isinstance(address, int) else address.data_ptr(), cute.AddressSpace.gmem,
                    assumed_align=16)


def seam1(rank, nvb, p_mc, p_loc, y_mc, h, bank, cw, ow, flags, flags_mc, bs, x_local=False, exit_mode="gpu",
          y_loc=0, hn_loc=0):
    """x (in place over the partial: on every rank, or with x_local only this rank's rows on this rank) and y of all
    N = 8 bs rows on every rank. y_loc / hn_loc: this rank's copies of y and of the call's h_next (LAMPORT: the exit
    poll reads y_loc, hn_loc is re-armed with the sentinel)."""
    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    lamport = LAMPORT
    if lamport:
        assert not isinstance(y_loc, int) and not isinstance(hn_loc, int), \
            "LAMPORT needs this rank's y and h_next copies"
    stagger = STAGGER_MIN_BS > 0 and bs >= STAGGER_MIN_BS
    args = (_ptr(p_mc), _ptr(p_loc), _ptr(y_mc), _ptr(h), _ptr(bank), _ptr(cw), _ptr(ow), _ptr(flags, cutlass.Int32),
            _ptr(flags_mc, cutlass.Int32), Int32(bs), _ptr(y_loc), _ptr(hn_loc), stream)
    key = ("seam1", rank, nvb, x_local, exit_mode, CARVEOUT, lamport, stagger, PRE)
    if key not in _COMPILED:
        _COMPILED[key] = cute.compile(Seam1(rank, nvb, x_local, exit_mode, lamport, stagger, PRE), *args)
    _COMPILED[key](*args)
