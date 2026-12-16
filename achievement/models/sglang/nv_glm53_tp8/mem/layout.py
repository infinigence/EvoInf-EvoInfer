"""The batch-1 route's KV layout and its operators' cache reach.

The identity allocator (mem/identity_allocator.py) pins the one active request's token p at slot BASE + p, so the
operators address the KV and index caches by position through views that start at BASE; ``active_capacity`` is that
segment's size and ``op_capacity`` caps it at what the operators' plans reach (128k for attn_full, 1M with
attn_full_1m's rank-sliced plan).
"""
from __future__ import annotations

import os

from ..config import PAGE_SIZE, TP

# SGLang's paged allocator reserves page 0; the batch-1 route pins the active request's token p at slot BASE + p
BASE = PAGE_SIZE


# the largest cache the fused operators plan for. attn_full's indexer is a persistent grid-barrier kernel that needs
# every block resident (148 SMs): M x ceil(capacity / 8192) <= 148, which holds at 128k for every M <= 9 and fails at
# 1M ("no kernel plan ... capacity = 1048640"). attn_full_1m runs that same contiguous plan up to SHORT_CAPACITY and,
# past it, the rank-sliced plan: rank r scores the index-cache pages g % 8 == r, a 128k virtual slice, and the eight
# candidate lists are merged over NVLS -- eight slices, LONG_CAPACITY rows, each a whole number of the selector's
# 8192-token tiles (LONG_GRAIN). A request longer than the capacity is served by SGLang's own forward (route.LIMIT,
# hooks.py's graph gate). GLM53_OP_MAX_CAPACITY overrides the cap (rows; 0 = no cap: the operators plan for the whole
# served context), to probe which operator fails past its plan (scripts/long_ops.sh).
SHORT_CAPACITY = 128 * 1024
OLD_MAX_CAPACITY = SHORT_CAPACITY + PAGE_SIZE      # attn_full alone: 128k plus the speculative page
LONG_CAPACITY = TP * SHORT_CAPACITY
LONG_GRAIN = TP * 8192
_ENV_CAP = os.environ.get('GLM53_OP_MAX_CAPACITY')
OP_MAX_CAPACITY = (int(_ENV_CAP) or 1 << 62) if _ENV_CAP is not None else None


def op_capacity(active: int, sliced: bool):
    """(capacity, short) for an active segment of ``active`` rows: the rows every operator addresses, and the reach of
    attn_full_1m's contiguous plan (None: attn_full_1m is not used -- ``sliced`` off, or a served context its sliced
    plan does not extend past 128k -- and attn_full serves the indexed layers as before)."""
    cap = min(active, OP_MAX_CAPACITY or (LONG_CAPACITY if sliced else OLD_MAX_CAPACITY))
    if sliced:
        long_cap = min(cap, LONG_CAPACITY) // LONG_GRAIN * LONG_GRAIN
        if long_cap > SHORT_CAPACITY:
            return long_cap, SHORT_CAPACITY
    return cap, None


def active_capacity(context_len: int, rows: int) -> int:
    """Rows of the active segment [BASE, BASE + capacity): the served context rounded up to a page, plus one page for
    the speculative rows past it, within a pool of ``rows`` slots (page 0 included). The operators' cache views, the
    identity allocator and the segment cache's ring boundary all use this one number."""
    P = PAGE_SIZE
    return min(((context_len + P - 1) // P + 1) * P, (rows - BASE) // P * P)
