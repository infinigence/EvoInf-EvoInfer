from __future__ import annotations

import os

import cutlass
import cutlass.cute as cute
from cutlass.cute.typing import AddressSpace

SLOTS, CTAS, EVENTS = 40, 2048, 4
_BUF = {}

# slot ids
QKV_A, NORMKV, Q_B, W_UK, QUANTPE, ATTN, REDUCE, COMBINE, W_UV, G_PROJ, GATE, O_PROJ = range(12)
NAMES = ("qkv_a", "normkv", "q_b", "w_uk", "quantpe", "attn", "reduce", "combine", "w_uv", "g_proj", "gate", "o_proj",
         "red_dbg", "qbn_norm")
QBN_NORM = 13   # qbnorm_cute's norm phase: 0 epilogue wait done, 1 rows normalized, 2 arrived, 3 barrier passed


def enabled() -> bool:
    return os.environ.get("K3_TRACE", "") == "1"


def buffer(device=None):
    import torch
    if "t" not in _BUF:
        _BUF["t"] = torch.zeros((SLOTS, CTAS, EVENTS), dtype=torch.int64, device=device or "cuda")
    return _BUF["t"]


def addr(device=None) -> int:
    return buffer(device).data_ptr() if enabled() else 0


@cute.jit
def value(base: cutlass.Constexpr, slot: cutlass.Constexpr, ev: cutlass.Constexpr, linear_cta, v):
    """Record an arbitrary value (e.g. %smid) instead of a time."""
    if cutlass.const_expr(base != 0):
        p = cute.make_ptr(cutlass.Int64, base + (slot * CTAS * EVENTS + ev) * 8, AddressSpace.gmem, assumed_align=8)
        t = cute.make_tensor(p, cute.make_layout(CTAS, stride=EVENTS))
        t[linear_cta] = cutlass.Int64(v)


@cute.jit
def event(base: cutlass.Constexpr, slot: cutlass.Constexpr, ev: cutlass.Constexpr, linear_cta):
    """Thread 0 of the calling warp group records ``%globaltimer`` (call from one thread)."""
    if cutlass.const_expr(base != 0):
        p = cute.make_ptr(cutlass.Int64, base + (slot * CTAS * EVENTS + ev) * 8, AddressSpace.gmem, assumed_align=8)
        t = cute.make_tensor(p, cute.make_layout(CTAS, stride=EVENTS))
        t[linear_cta] = cute.arch.globaltimer()


@cute.jit
def event_dyn(base: cutlass.Constexpr, slot, ev: cutlass.Constexpr, linear_cta):
    """``event`` with a run-time slot."""
    if cutlass.const_expr(base != 0):
        p = cute.make_ptr(cutlass.Int64, base + ev * 8, AddressSpace.gmem, assumed_align=8)
        t = cute.make_tensor(p, cute.make_layout((SLOTS, CTAS), stride=(CTAS * EVENTS, EVENTS)))
        t[slot, linear_cta] = cute.arch.globaltimer()
