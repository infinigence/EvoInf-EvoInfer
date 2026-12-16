"""Which route a forward takes: the fused batch-1 loop, or SGLang's own forward.

The fused operators serve one shape of forward: one request, rows at consecutive positions, each row's KV slot at
BASE + position, M rows within the operators' widths. ``batch1(forward_batch, rows)`` says whether this forward is
that shape; everything else (prefill / extend, bs > 1, odd widths, switches off) runs ``super().forward()``.

The slot check is the identity allocator's invariant restated on the forward's own tensors; it costs a device
compare, so it runs only in debug (GLM53_ROUTE_CHECK=1) and never under the CUDA-graph runners (their warm-up and
capture batches carry dummy positions / slots: SGLang's capture-mode flag covers both) -- there the allocator's
asserts are the guarantee. Replays do not run this code at all, so the check is meaningful on an eager server
(--disable-cuda-graph).

A forward longer than the operators' cache capacity (layout.op_capacity, ``LIMIT``) is SGLang's too: the graphs were
captured with the operators inside, so hooks.py also makes the CUDA-graph runners refuse such a batch, and SGLang runs
it eagerly through ``super().forward()``.

With attn_full_1m bound (``SHORT`` set) a forward is either short -- every position below ``SHORT``, attn_full's
contiguous 128k plan -- or long, the rank-sliced plan (``long_prefix``). The plan is fixed at capture, so every CUDA graph
with the operators inside exists twice, one per mode, and the host picks one per replay from the same high-water mark
(hooks.py: the target verify runner's bs = 1 graphs; spec_round.py: the round graphs). ``forced(mode)`` pins the mode
while a mode's graphs are captured. Every rank sees the same allocator, so every rank picks the same mode (the long
plan's candidate merge is a collective).

The bs = 10 / 32 route (paged KV, dynamic batching, page-table-taking operators) has its own predicate, in its own
package (nv_glm53_tp8/model/forward/paged).
"""
from __future__ import annotations

import contextlib

import torch

from sglang.srt.model_executor.runner_utils.capture_mode import get_is_capture_mode

from ...ops import ROUTE_CHECK
from ...mem.layout import BASE

LIMIT = None        # the bound operators' cache capacity (rows); set at bind. None: no operator bound yet
MARGIN = 16         # rows past seq_len a forward may touch (the k + 1 verify rows, the spec over-allocation)
SHORT = None        # attn_full_1m's contiguous-plan reach (rows); set at bind. None: one plan (attn_full)
FORCED = None       # 'short' | 'long' while that mode's graphs are captured (forced); None: from the allocator
MODES = ('short', 'long')


def set_limit(capacity):
    global LIMIT
    LIMIT = capacity if LIMIT is None else min(LIMIT, capacity)


def reach(fb):
    """One past the highest position this forward may touch, from host-side numbers only (no device sync): the
    identity allocator's high-water mark, an upper bound of every position the running request touches (under spec v2
    overlap the forward batch carries neither seq_lens_cpu nor seq_lens_sum), else the batch's own lengths + MARGIN.
    None: no host-side length at all."""
    from ...mem import identity_allocator
    alloc = identity_allocator.CURRENT
    if alloc is not None:
        return alloc.top_position()
    if fb is None:
        return None
    if fb.seq_lens_cpu is not None and fb.seq_lens_cpu.numel():
        return int(fb.seq_lens_cpu.max()) + MARGIN
    if fb.seq_lens_sum:
        return int(fb.seq_lens_sum) + MARGIN
    return None


def too_long(fb):
    """Whether this forward reaches past the operators' cache capacity (no host-side length: do not risk them)."""
    if LIMIT is None:
        return False
    top = reach(fb)
    return top is None or top > LIMIT


def long_prefix(fb=None):
    """Whether attn_full_1m runs its rank-sliced plan for this forward (the mode being captured, if one is forced).
    No host-side length: long, which is right at any length."""
    if FORCED is not None:
        return FORCED == 'long'
    if SHORT is None:
        return False
    top = reach(fb)
    return top is None or top > SHORT


def mode(fb=None):
    return 'long' if long_prefix(fb) else 'short'


def modes():
    """The modes a graph with the operators inside is captured in."""
    return MODES if SHORT is not None else MODES[:1]


@contextlib.contextmanager
def forced(m):
    global FORCED
    assert m in MODES, m
    prev, FORCED = FORCED, m
    try:
        yield
    finally:
        FORCED = prev


def batch1(fb, rows, M):
    """``fb``: SGLang's ForwardBatch. ``rows``: the widths the operators bound serve. ``M``: this forward's rows."""
    if fb.batch_size != 1 or M not in rows:
        return False
    if not (fb.forward_mode.is_target_verify() or fb.forward_mode.is_decode() or fb.forward_mode.is_draft_extend_v2()):
        return False
    if too_long(fb):
        return False        # past the operators' capacity: SGLang's forward (and no CUDA graph, hooks.py)
    if ROUTE_CHECK and not get_is_capture_mode() and not torch.cuda.is_current_stream_capturing():
        expect = BASE + fb.positions.to(torch.int64)
        got = fb.out_cache_loc.to(torch.int64)
        if int(got.max()) == 0:
            return True        # a runner dummy batch (FlashInfer autotune, warm-ups): every row writes padding slot 0
        assert torch.equal(got, expect), (
            f'out_cache_loc != BASE + positions: not identity. mode={fb.forward_mode.name} M={M} '
            f'seq_lens={fb.seq_lens.tolist()} positions={fb.positions.tolist()[:8]} out_cache_loc={got.tolist()[:8]} '
            f'spec_info={type(fb.spec_info).__name__}')
    return True
