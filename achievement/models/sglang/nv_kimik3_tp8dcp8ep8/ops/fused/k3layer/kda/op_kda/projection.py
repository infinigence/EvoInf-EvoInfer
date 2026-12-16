"""Small-batch BF16 projection with the reference's FP32 split-K order."""

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import Float32, Int32
from cutlass.cute.runtime import make_ptr

from ..op_moe import k3m_gemm

PARTIALS = {}
COMPILED = {}


def pointer(tensor):
    dtype = cutlass.Float32 if tensor.dtype == torch.float32 else cutlass.BFloat16
    return make_ptr(dtype, tensor.data_ptr(), cute.AddressSpace.gmem, assumed_align=16)


class ReduceProjection:
    def __init__(self, splits):
        self.splits = splits

    @cute.jit
    def __call__(self, partials: cute.Pointer, output: cute.Pointer, elements: Int32, stream: cuda.CUstream):
        source = cute.make_tensor(partials, cute.make_layout((elements, self.splits), stride=(1, elements)))
        destination = cute.make_tensor(output, cute.make_layout((elements,), stride=(1,)))
        self.kernel(source, destination, elements).launch(
            grid=((elements + 255) // 256, 1, 1), block=(256, 1, 1), stream=stream, use_pdl=True)

    @cute.kernel
    def kernel(self, source: cute.Tensor, destination: cute.Tensor, elements: Int32):
        thread, _, _ = cute.arch.thread_idx()
        block, _, _ = cute.arch.block_idx()
        index = block * 256 + thread
        cute.arch.griddepcontrol_wait()
        cute.arch.griddepcontrol_launch_dependents()
        if index < elements:
            total = Float32(0.0)
            for split in cutlass.range_constexpr(self.splits):
                total = total + source[(index, split)]
            destination[index] = total.to(cutlass.BFloat16)


def run(hidden, weights, output):
    rows = hidden.shape[0]
    splits, partition = (2, 0) if rows == 56 else (3, 1)
    token_tile = ((rows + 31) // 32) * 32
    scratch_key = (rows, hidden.device)
    if scratch_key not in PARTIALS:
        PARTIALS[scratch_key] = torch.empty((splits, rows, 6144), dtype=torch.float32, device=hidden.device)
    partials = PARTIALS[scratch_key]
    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    arguments = (pointer(weights), pointer(hidden), pointer(partials), pointer(output), pointer(output),
                 Int32(rows), stream)
    key = ("projection", token_tile, splits, partition)
    if key not in COMPILED:
        kernel = k3m_gemm.Gemm2Sm(6144, 7168, token_tile, splits, k3m_gemm.EPI_F32, kpart=partition)
        COMPILED[key] = cute.compile(kernel, *arguments)
    COMPILED[key](*arguments)
    arguments = (pointer(partials), pointer(output), Int32(rows * 6144), stream)
    key = ("reduce", splits)
    if key not in COMPILED:
        COMPILED[key] = cute.compile(ReduceProjection(splits), *arguments)
    COMPILED[key](*arguments)
