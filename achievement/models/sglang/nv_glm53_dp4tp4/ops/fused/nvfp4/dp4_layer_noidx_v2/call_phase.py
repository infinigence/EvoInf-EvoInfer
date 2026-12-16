"""Replay-time selection of the two communication slots.

LatentNorms toggles the local word once per executed layer, on every rank.
The attention dependency chain completes before any consumer below reads it.
The word survives pool resizing and graph capture/replay, including odd graphs.
Only activation/synchronization addresses move; weights never do.
"""
import cutlass.cute as cute
from cutlass import Int32, Int64
from .comm import ld_relaxed_gpu

ROWS = 192
HIDDEN = 6144
GL_ELEMS = 4 * ROWS * HIDDEN
XL_ELEMS = ROWS * HIDDEN
DEC_BYTES = 4 * ROWS * 8 * 4


@cute.jit
def phase_offsets(phase_ptr: Int64):
    p = (ld_relaxed_gpu(phase_ptr) & Int32(1)).to(Int64)
    return p * Int64(2 * GL_ELEMS), p * Int64(2 * XL_ELEMS), p * Int64(128), p * Int64(DEC_BYTES)
