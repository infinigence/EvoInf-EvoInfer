"""The device KV pools of this process, as the model hooks see them, for the segment cache's D2D copies.

The tree cache is built by the scheduler from the target worker; the draft pool (EAGLE's NextN runner: same slots,
its own buffers) is not reachable from there unless HiCache is on. Both model classes register their runner's pool
from ``prepare_before_cuda_graph_capture``, which every runner calls before serving.
"""
from __future__ import annotations

_POOLS: dict = {}


def register(role, pool):
    _POOLS[role] = pool


def get(role):
    return _POOLS.get(role)


def kv_buffers(pool):
    """Per-layer [rows, 1, 576] uint8 KV buffers of a DSA pool."""
    return list(pool.kv_buffer)


def index_buffers(pool):
    """Per-layer [pages, 64 * 132] uint8 index-key pages of a DSA pool; skip-topk layers have none (0 rows)."""
    cache = getattr(pool, 'index_key_cache', None)
    bufs = cache.buffer if cache is not None else getattr(pool, 'index_k_with_scale_buffer', [])
    return [b for b in bufs if b.shape[0] > 0]
