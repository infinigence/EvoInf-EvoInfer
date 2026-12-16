"""Attention-residual aggregation and NVLS collectives for the K3 layer.

Each collective reduces disjoint whole rows on eight ranks and broadcasts
the result through multicast stores. Per-block monotonic arrival counters
order the producing grid and the final broadcasts across every rank.
"""

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils as utils
import torch
from cutlass import Float32, Int32, Int64
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op
from cutlass.cute.runtime import make_ptr

from .op_moe.k3m_ptx import (
    ptx_bf16x2_hi, ptx_bf16x2_lo, ptx_ld_global_v4_b32,
    ptx_pack_bf16x2, ptx_st_global_v4_u32,
)

HIDDEN = 7168
THREADS = 224
BLOCKS = 48
_COMPILED = {}
AR_ENTRY = "relaxed"
AR_EXIT = "gpu"
# flag slots past the 3 x BLOCKS per-block ones: the two-level exit's local done counter, block 0's generation, the
# 8-rank arrival flag; then the per-block exit generations of "block" mode (own counters: modes may alternate)
F_DONE, F_XGEN, F_XFLAG, F_BGEN = 3 * BLOCKS, 3 * BLOCKS + 1, 3 * BLOCKS + 2, 3 * BLOCKS + 8
N_FLAGS = 4 * BLOCKS + 8


def pointer(tensor, dtype=cutlass.BFloat16):
    address = tensor if isinstance(tensor, int) else tensor.data_ptr()
    return make_ptr(dtype, address, cute.AddressSpace.gmem, assumed_align=16)


def stream():
    return cuda.CUstream(torch.cuda.current_stream().cuda_stream)


@dsl_user_op
def multicast_sum(address: Int64, *, loc=None, ip=None):
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32()] * 4), [address.ir_value(loc=loc, ip=ip)],
        "multimem.ld_reduce.relaxed.sys.global.add.acc::f32.v4.bf16x2 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,l", has_side_effects=True, is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip)
    return tuple(Int32(llvm.extractvalue(T.i32(), result, [index], loc=loc, ip=ip)) for index in range(4))


@dsl_user_op
def multicast_store(address: Int64, word0: Int32, word1: Int32, word2: Int32, word3: Int32,
                    *, loc=None, ip=None):
    llvm.inline_asm(
        None, [value.ir_value(loc=loc, ip=ip) for value in (address, word0, word1, word2, word3)],
        "multimem.st.relaxed.sys.global.v4.f32 [$0], {$1, $2, $3, $4};", "l,r,r,r,r",
        has_side_effects=True, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip)


@dsl_user_op
def multicast_arrive(address: Int64, *, loc=None, ip=None):
    llvm.inline_asm(
        None, [address.ir_value(loc=loc, ip=ip)],
        "multimem.red.release.sys.global.add.u32 [$0], 1;", "l", has_side_effects=True,
        is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip)


@dsl_user_op
def multicast_arrive_relaxed(address: Int64, *, loc=None, ip=None):
    llvm.inline_asm(
        None, [address.ir_value(loc=loc, ip=ip)],
        "multimem.red.relaxed.sys.global.add.u32 [$0], 1;", "l", has_side_effects=True,
        is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip)


@dsl_user_op
def red_release_gpu(address: Int64, *, loc=None, ip=None):
    llvm.inline_asm(
        None, [address.ir_value(loc=loc, ip=ip)],
        "red.release.gpu.global.add.u32 [$0], 1;", "l", has_side_effects=True,
        is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip)


@dsl_user_op
def load_acquire_gpu(address: Int64, *, loc=None, ip=None):
    return Int32(llvm.inline_asm(
        T.i32(), [address.ir_value(loc=loc, ip=ip)], "ld.acquire.gpu.global.u32 $0, [$1];", "=r,l",
        has_side_effects=True, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip))


@dsl_user_op
def load_acquire(address: Int64, *, loc=None, ip=None):
    return Int32(llvm.inline_asm(
        T.i32(), [address.ir_value(loc=loc, ip=ip)], "ld.acquire.sys.global.u32 $0, [$1];", "=r,l",
        has_side_effects=True, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip))


@cute.jit
def block_sum(value: Float32, scratch: cute.Tensor, phase: cutlass.Constexpr):
    lane = cute.arch.lane_idx()
    warp = cute.arch.warp_idx()
    reduced = cute.arch.warp_reduction_sum(value)
    if lane == 0:
        scratch[phase * 8 + warp] = reduced
    cute.arch.sync_threads()
    total = Float32(0.0)
    for warp_index in cutlass.range_constexpr(THREADS // 32):
        total += scratch[phase * 8 + warp_index]
    return total


class Aggregate:
    def __init__(self, bank_rows):
        self.bank_rows = bank_rows

    @cute.jit
    def __call__(self, prefix: cute.Pointer, bank: cute.Pointer, score_weight: cute.Pointer,
                 norm_weight: cute.Pointer, output: cute.Pointer, rows: Int32, launch_stream: cuda.CUstream):
        self.kernel(prefix, bank, score_weight, norm_weight, output).launch(
            grid=(rows, 1, 1), block=(THREADS, 1, 1), stream=launch_stream, use_pdl=True)

    @cute.kernel
    def kernel(self, prefix: cute.Pointer, bank: cute.Pointer, score_weight: cute.Pointer,
               norm_weight: cute.Pointer, output: cute.Pointer):
        thread, _, _ = cute.arch.thread_idx()
        row, _, _ = cute.arch.block_idx()
        scratch = utils.SmemAllocator().allocate_tensor(Float32, cute.make_layout(24))
        score_words = []
        norm_words = []
        for chunk in cutlass.range_constexpr(4):
            column = (chunk * THREADS + thread) * 16
            score_words.extend(ptx_ld_global_v4_b32(Int64(score_weight.toint()) + column))
            norm_words.extend(ptx_ld_global_v4_b32(Int64(norm_weight.toint()) + column))
        cute.arch.griddepcontrol_launch_dependents()
        cute.arch.griddepcontrol_wait()
        mixed = cute.make_rmem_tensor(32, Float32)
        mixed.fill(0.0)
        maximum = Float32(-3.402823466e38)
        denominator = Float32(0.0)
        for bank_row in cutlass.range_constexpr(self.bank_rows + 1):
            base = Int64(prefix.toint()) + Int64(row) * HIDDEN * 2
            if cutlass.const_expr(bank_row < self.bank_rows):
                base = Int64(bank.toint()) + (Int64(row) * 8 + bank_row) * HIDDEN * 2
            words = []
            for chunk in cutlass.range_constexpr(4):
                words.extend(ptx_ld_global_v4_b32(base + (chunk * THREADS + thread) * 16))
            values = cute.make_rmem_tensor(32, Float32)
            squares = Float32(0.0)
            dot = Float32(0.0)
            for pair in cutlass.range_constexpr(16):
                low = ptx_bf16x2_lo(words[pair])
                high = ptx_bf16x2_hi(words[pair])
                values[2 * pair] = low
                values[2 * pair + 1] = high
                squares += low * low + high * high
                dot += low * ptx_bf16x2_lo(score_words[pair]) + high * ptx_bf16x2_hi(score_words[pair])
            total_squares = block_sum(squares, scratch, 0)
            total_dot = block_sum(dot, scratch, 1)
            score = total_dot * cute.math.rsqrt(total_squares / HIDDEN + Float32(1e-5), fastmath=True)
            next_maximum = cute.arch.fmax(maximum, score)
            correction = cute.math.exp(maximum - next_maximum, fastmath=True)
            weight = cute.math.exp(score - next_maximum, fastmath=True)
            denominator = denominator * correction + weight
            maximum = next_maximum
            for element in cutlass.range_constexpr(32):
                mixed[element] = mixed[element] * correction + values[element] * weight
        squares = Float32(0.0)
        for element in cutlass.range_constexpr(32):
            squares += mixed[element] * mixed[element]
        total_squares = block_sum(squares, scratch, 2)
        inverse = Float32(1.0) / denominator
        scale = inverse * cute.math.rsqrt(total_squares * inverse * inverse / HIDDEN + Float32(1e-5), fastmath=True)
        result = []
        for pair in cutlass.range_constexpr(16):
            result.append(ptx_pack_bf16x2(
                mixed[2 * pair] * scale * ptx_bf16x2_lo(norm_words[pair]),
                mixed[2 * pair + 1] * scale * ptx_bf16x2_hi(norm_words[pair])))
        for chunk in cutlass.range_constexpr(4):
            address = Int64(output.toint()) + Int64(row) * HIDDEN * 2 + (chunk * THREADS + thread) * 16
            ptx_st_global_v4_u32(address, *result[4 * chunk:4 * chunk + 4])


class AllReduce:
    def __init__(self, rank, width, epilogue):
        self.rank = rank
        self.width = width
        self.epilogue = epilogue

    @cute.jit
    def __call__(self, multicast: cute.Pointer, flags: cute.Pointer, flags_mc: cute.Pointer,
                 residual: cute.Pointer, norm_weight: cute.Pointer, rows: Int32, launch_stream: cuda.CUstream):
        self.kernel(multicast, flags, flags_mc, residual, norm_weight, rows).launch(
            grid=(BLOCKS, 1, 1), block=(THREADS, 1, 1), stream=launch_stream, use_pdl=True)

    @cute.kernel
    def kernel(self, multicast: cute.Pointer, flags: cute.Pointer, flags_mc: cute.Pointer,
               residual: cute.Pointer, norm_weight: cute.Pointer, rows: Int32):
        thread, _, _ = cute.arch.thread_idx()
        block, _, _ = cute.arch.block_idx()
        scratch = utils.SmemAllocator().allocate_tensor(Float32, cute.make_layout(8))
        generation = flags[2 * BLOCKS + block] + Int32(8)
        cute.arch.griddepcontrol_wait()
        if thread == 0:
            flags[2 * BLOCKS + block] = generation
            if cutlass.const_expr(AR_ENTRY == "relaxed"):
                multicast_arrive_relaxed(Int64(flags_mc.toint()) + block * 4)
            else:
                multicast_arrive(Int64(flags_mc.toint()) + block * 4)
            observed = load_acquire(Int64(flags.toint()) + block * 4)
            while observed < generation:
                observed = load_acquire(Int64(flags.toint()) + block * 4)
        cute.arch.sync_threads()
        for local_row in cutlass.range(block, rows // 8, BLOCKS):
            row = local_row * 8 + self.rank
            values = []
            for chunk in cutlass.range_constexpr(self.width // (THREADS * 8)):
                offset = Int64(row) * self.width * 2 + (chunk * THREADS + thread) * 16
                values.extend(multicast_sum(Int64(multicast.toint()) + offset))
            if cutlass.const_expr(self.epilogue == "residual"):
                for chunk in cutlass.range_constexpr(self.width // (THREADS * 8)):
                    offset = Int64(row) * self.width * 2 + (chunk * THREADS + thread) * 16
                    addend = ptx_ld_global_v4_b32(Int64(residual.toint()) + offset)
                    for pair in cutlass.range_constexpr(4):
                        position = chunk * 4 + pair
                        values[position] = ptx_pack_bf16x2(
                            ptx_bf16x2_lo(values[position]) + ptx_bf16x2_lo(addend[pair]),
                            ptx_bf16x2_hi(values[position]) + ptx_bf16x2_hi(addend[pair]))
            if cutlass.const_expr(self.epilogue == "norm"):
                squares = Float32(0.0)
                for pair in cutlass.range_constexpr(self.width // (THREADS * 2)):
                    low = ptx_bf16x2_lo(values[pair])
                    high = ptx_bf16x2_hi(values[pair])
                    squares += low * low + high * high
                total = block_sum(squares, scratch, 0)
                scale = cute.math.rsqrt(total / self.width + Float32(1e-5), fastmath=True)
                for chunk in cutlass.range_constexpr(self.width // (THREADS * 8)):
                    weights = ptx_ld_global_v4_b32(Int64(norm_weight.toint()) + (chunk * THREADS + thread) * 16)
                    for pair in cutlass.range_constexpr(4):
                        position = chunk * 4 + pair
                        values[position] = ptx_pack_bf16x2(
                            ptx_bf16x2_lo(values[position]) * scale * ptx_bf16x2_lo(weights[pair]),
                            ptx_bf16x2_hi(values[position]) * scale * ptx_bf16x2_hi(weights[pair]))
            for chunk in cutlass.range_constexpr(self.width // (THREADS * 8)):
                offset = Int64(row) * self.width * 2 + (chunk * THREADS + thread) * 16
                multicast_store(Int64(multicast.toint()) + offset, *values[4 * chunk:4 * chunk + 4])
        cute.arch.sync_threads()
        if thread == 0:
            fl = Int64(flags.toint())
            if cutlass.const_expr(AR_EXIT == "block"):
                bg = flags[F_BGEN + block] + Int32(8)
                flags[F_BGEN + block] = bg
                multicast_arrive(Int64(flags_mc.toint()) + (BLOCKS + block) * 4)
                observed = load_acquire(fl + (BLOCKS + block) * 4)
                while observed < bg:
                    observed = load_acquire(fl + (BLOCKS + block) * 4)
            else:
                red_release_gpu(fl + F_DONE * 4)
                if block == 0:
                    done = load_acquire_gpu(fl + F_DONE * 4)
                    while done < BLOCKS:
                        done = load_acquire_gpu(fl + F_DONE * 4)
                    flags[F_DONE] = Int32(0)
                    xg = flags[F_XGEN] + Int32(8)
                    flags[F_XGEN] = xg
                    multicast_arrive(Int64(flags_mc.toint()) + F_XFLAG * 4)
                    observed = load_acquire(fl + F_XFLAG * 4)
                    while observed < xg:
                        observed = load_acquire(fl + F_XFLAG * 4)
        cute.arch.sync_threads()


class SymmetricBuffer:
    def __init__(self, target, width):
        from torch._C._distributed_c10d import _SymmetricMemory

        with torch.inference_mode(False):
            self.storage = _SymmetricMemory.empty_strided_p2p(
                (target.max_rows * width,), [1], torch.bfloat16, target.device, target.group_name)
            self.flags = _SymmetricMemory.empty_strided_p2p(
                (N_FLAGS,), [1], torch.int32, target.device, target.group_name)
        self.flags.zero_()
        self.handle = _SymmetricMemory.rendezvous(self.storage)
        self.flags_handle = _SymmetricMemory.rendezvous(self.flags)
        self.width = width
        self.rank = target.rank
        assert self.handle.multicast_ptr and self.flags_handle.multicast_ptr

    def view(self, rows):
        return self.storage[:rows * self.width].view(rows, self.width)

    def reduce(self, rows, epilogue="plain", operand=None):
        key = ("reduce", self.rank, self.width, epilogue, AR_ENTRY, AR_EXIT)
        extra = pointer(operand) if operand is not None else pointer(0)
        arguments = (pointer(self.handle.multicast_ptr), pointer(self.flags, Int32),
                     pointer(self.flags_handle.multicast_ptr, Int32), extra, extra, Int32(rows), stream())
        if key not in _COMPILED:
            _COMPILED[key] = cute.compile(AllReduce(self.rank, self.width, epilogue), *arguments)
        _COMPILED[key](*arguments)


def aggregate(prefix, bank, bank_rows, score_weight, norm_weight, output):
    key = ("aggregate", bank_rows)
    arguments = tuple(pointer(value) for value in (prefix, bank, score_weight, norm_weight, output))
    arguments += (Int32(prefix.shape[0]), stream())
    if key not in _COMPILED:
        _COMPILED[key] = cute.compile(Aggregate(bank_rows), *arguments)
    _COMPILED[key](*arguments)
