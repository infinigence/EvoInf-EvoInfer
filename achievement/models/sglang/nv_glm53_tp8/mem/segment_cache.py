"""Prefix caching for the batch-1 KV route: SGLang's radix tree whose device values live in a ring, copied back to
the active segment on a hit.

SGLang's radix cache reuses a hit prefix in place (the new request's row points at the cached slots). Under the
identity allocator a request's token p must sit at slot BASE + p, and every cached sequence starts at position 0,
so two cached sequences would want the same slots. The device side is therefore split:

  active segment   slots [BASE, BASE + cap), cap = layout.active_capacity: the running request only. The operators
                   and CUDA graphs address it by position, so it never moves.
  ring             the rest of the same pool (every target layer's KV rows, the full layers' index-key pages, the
                   draft pool's KV and index pages: one page id for all of them). Page-granular storage for the radix
                   tree's values, handed out by IdentityAllocator.alloc_ring; the tree's own LRU eviction frees ring
                   pages through allocator.free like any value.

``evictable_size`` is the tree's (ring values); IdentityAllocator.available_size counts free active plus free ring
rows, so available + evictable = size when idle, as SGLang's pool-invariant check wants.
"""
from __future__ import annotations

import logging

import torch

from sglang.srt.mem_cache.base_prefix_cache import EvictParams
from sglang.srt.mem_cache.unified_cache.component_type import ComponentType
from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache

from . import pools as _pools
from ..config import PAGE_SIZE
from .layout import BASE

logger = logging.getLogger(__name__)

FULL = ComponentType.FULL
# SGLang 0.5.23 replaced MatchResult.device_indices by device_prefix_len: the scheduler carries the matched prefix as
# a length and reads its slots off the tree at allocation (prefix_device_indices), and cache_(un)finished_req became
# checkpoint / on_release. True on 0.5.23, False on 0.5.19.
PREFIX_LEN_API = hasattr(UnifiedRadixCache, 'prefix_device_indices')


class SegmentCache(UnifiedRadixCache):

    def __init__(self, params, capacity):
        super().__init__(params)
        assert self.page_size == PAGE_SIZE, self.page_size
        alloc = self.token_to_kv_pool_allocator
        assert hasattr(alloc, 'alloc_ring'), 'aa-segment needs the identity allocator (GLM53_KV_ROUTE=identity)'
        alloc.set_active_capacity(capacity)
        self.capacity = capacity
        self.limit = BASE + capacity                 # slots below are the active segment
        self.copies = None                           # (lo, hi): positions materialize filled, not yet freed
        self.active_prefix = None                    # (rid, slots): the admission whose prefix sits in the active copy
        self.dirty = False
        self.stats = {'materialized': 0, 'materialized_rows': 0, 'swept_rows': 0, 'ring_evictions': 0}
        logger.info('nv_glm53_tp8 SegmentCache: active segment %d rows, ring %d pages (%d rows)', capacity,
                    alloc.ring_pages, alloc.ring_pages * PAGE_SIZE)

    # ------------------------------------------------------------------------------------------- the buffers
    def _buffers(self):
        """Row buffers viewed as [pages, 64, ...] and page buffers [pages, 64 * 132], over the target and draft pools."""
        rows, pages = [], []
        for role in ('target', 'draft'):
            pool = _pools.get(role)
            if pool is None:
                assert role == 'draft', 'the target pool was never registered (prepare_before_cuda_graph_capture)'
                continue
            for b in _pools.kv_buffers(pool):
                assert b.shape[0] % PAGE_SIZE == 0, b.shape
                rows.append(b.view(b.shape[0] // PAGE_SIZE, PAGE_SIZE, *b.shape[1:]))
            pages += _pools.index_buffers(pool)
        return rows, pages

    def _copy_pages(self, src, dst):
        """Pages ``src`` -> ``dst`` (int64 device tensors of page ids) in every buffer of both pools."""
        if src.numel() == 0:
            return
        rows, pages = self._buffers()
        for b in rows + pages:
            b.index_copy_(0, dst, b.index_select(0, src))

    @staticmethod
    def _page_ids(slots):
        """The page ids of page-aligned slot runs (a tree value, a ring allocation)."""
        assert slots.numel() % PAGE_SIZE == 0, slots.numel()
        return slots[::PAGE_SIZE] // PAGE_SIZE

    # ------------------------------------------------------------------------------------------- active -> ring
    def _ensure_ring(self, rows):
        """At least ``rows`` rows of free ring pages, evicting least-recently-used tree values if needed."""
        alloc = self.token_to_kv_pool_allocator
        need = -(-rows // PAGE_SIZE)
        while len(alloc.ring_free) < need:
            short = (need - len(alloc.ring_free)) * PAGE_SIZE
            if self.evict(EvictParams(num_tokens=short)).num_tokens_evicted <= 0:
                return False
            self.stats['ring_evictions'] += 1
        return True

    def _active_values(self):
        """(node, value) for every tree value in the active segment: one gather of the values' first slots."""
        nodes, firsts = [], []
        stack = [self.tree_core.root_node]
        while stack:
            node = stack.pop()
            stack.extend(node.children.values())
            value = node.component_data[FULL].value
            if isinstance(value, torch.Tensor) and value.numel() > 0:
                nodes.append((node, value))
                firsts.append(value[:1])
        if not nodes:
            return []
        first = torch.cat(firsts).tolist()
        return [nv for nv, f in zip(nodes, first) if f < self.limit]

    def _sweep(self):
        """Move every tree value in the active segment into ring pages; returns {old page id: new page id}."""
        alloc = self.token_to_kv_pool_allocator
        moves = self._active_values()
        if not moves:
            return {}
        total = sum(v.numel() for _, v in moves)
        if not self._ensure_ring(total):
            raise RuntimeError(f'aa-segment: the ring cannot take {total} rows; {alloc.debug_print()}, '
                               f'evictable {self.evictable_size()}')
        moves = [(n, v) for n, v in moves if n.component_data[FULL].value is v]   # the eviction may have taken some
        if not moves:
            return {}
        total = sum(v.numel() for _, v in moves)
        ring = alloc.alloc_ring(total // PAGE_SIZE)
        src, at = [], 0
        for node, value in moves:
            assert int(value[-1]) < self.limit, 'a tree value spans the active segment and the ring'
            node.component_data[FULL].value = ring[at:at + value.numel()]   # a new tensor: in-flight readers keep theirs
            at += value.numel()
            src.append(self._page_ids(value))
        src, dst = torch.cat(src), self._page_ids(ring)
        self._copy_pages(src, dst)
        alloc.free(src * PAGE_SIZE)                                          # one slot per page frees the page
        self.dirty = True
        self.stats['swept_rows'] += total
        return dict(zip(src.tolist(), dst.tolist()))

    # ------------------------------------------------------------------------------------------- ring -> active
    def _matched_prefix(self, req):
        """(P, slots) of the request's matched prefix as the scheduler holds it: 0.5.19 keeps the slots on the
        request (``prefix_indices``); 0.5.23 keeps only the length and reads the slots off the tree path at
        allocation time (``prefix_device_indices``)."""
        if not PREFIX_LEN_API:
            idx = req.prefix_indices
            return idx.numel(), idx
        P = int(getattr(req, 'prefix_len', 0) or 0)
        if P == 0:
            return 0, torch.empty(0, dtype=torch.int64)
        kv = getattr(req, 'kv', None)
        if kv is not None and getattr(kv, 'holds_kv', False):
            row = self.req_to_token_pool.req_to_token[kv.req_pool_idx]
            return P, row[:P].to(torch.int64)
        return P, super().prefix_device_indices(req)

    def prefix_device_indices(self, req):
        """(0.5.23) The slots alloc_for_extend reads the request's prefix from: the active copy this admission
        materialized, so the allocator extends at BASE + P as under 0.5.19."""
        self.materialize(req)
        if self.active_prefix is not None and self.active_prefix[0] == req.rid:
            return self.active_prefix[1]
        return super().prefix_device_indices(req)

    def materialize(self, req):
        """Put req's matched prefix at BASE + arange(P) and point the request's prefix there."""
        if self.active_prefix is not None and self.active_prefix[0] == req.rid:
            return                                           # this admission already copied it
        P, idx = self._matched_prefix(req)
        if self.dirty and torch.cuda.is_available():
            torch.cuda.synchronize()
            self.dirty = False
        if P == 0:
            return
        idx = idx.to(torch.int64)
        want = torch.arange(BASE, BASE + P, dtype=torch.int64, device=idx.device)
        if torch.equal(idx, want):
            self.active_prefix = (req.rid, want)             # already in place (a later chunk, a load-back)
            return
        assert P % PAGE_SIZE == 0, f'unaligned tree prefix {P}'
        alloc = self.token_to_kv_pool_allocator
        if self.copies is not None:                          # an earlier admission whose request never ran
            lo, hi = self.copies
            alloc.free(torch.arange(BASE + lo, BASE + hi, PAGE_SIZE, device=idx.device))
            self.copies = None
        remap = self._sweep()                                # values such an admission loaded into the active
        assert not alloc.held, f'materialize with the active segment in use: {alloc.debug_print()}'
        src = self._page_ids(idx)
        if remap:
            src = torch.tensor([remap.get(p, p) for p in src.tolist()], dtype=torch.int64, device=idx.device)
        assert int(src.min()) * PAGE_SIZE >= self.limit, 'prefix not in the ring after the sweep'
        self._copy_pages(src, torch.arange(1, 1 + P // PAGE_SIZE, dtype=torch.int64, device=idx.device))
        if idx.is_cuda:              # the prefill runs on the forward stream, which need not wait for this one
            torch.cuda.current_stream().synchronize()
        alloc.mark_held(0, P)
        self.copies = (0, P)
        self.active_prefix = (req.rid, want)
        if not PREFIX_LEN_API:
            req.prefix_indices = want
        self.stats['materialized'] += 1
        self.stats['materialized_rows'] += P

    # ------------------------------------------------------------------------------------------- SGLang's interface
    def init_load_back(self, params):
        if params.req is not None:
            self.materialize(params.req)
        return super().init_load_back(params)

    def _insert_room(self, rows):
        """Ring room for a request's rows while it still locks its prefix (the eviction cannot take that)."""
        if self._ensure_ring(rows):
            return True
        logger.warning('aa-segment: no ring room for %d rows, request not cached', rows)
        return False

    def _release_active(self, req, up_to):
        """The request's own rows in the active segment: what the tree took a copy of, and the materialized prefix."""
        row = self.req_to_token_pool.req_to_token[req.kv.req_pool_idx, :up_to]
        own = row[(row >= BASE) & (row < self.limit)]
        if own.numel():
            self.token_to_kv_pool_allocator.free(own.to(torch.int64))
        self.copies = None
        self.active_prefix = None

    if PREFIX_LEN_API:
        # SGLang 0.5.23: cache_(un)finished_req became checkpoint(req, up_to) -- for a running request from
        # checkpoint_kv_cache (a chunk's end), for a finished one from release_kv_cache, which then frees the row
        # and calls on_release. The chunk's checkpoint is skipped (ChunkCache's behaviour: an insert could dedup the
        # chunk against ring nodes and rewrite the row with ring slots mid-request; 0.5.23 then simply leaves the
        # row's rows as the next chunk's prefix, which is already BASE + arange).
        def checkpoint(self, req, *, up_to, **kwargs):
            if not req.finished():
                req.kv.cache_inserted_len = max(getattr(req.kv, 'cache_inserted_len', 0), 0)
                return
            if not self._insert_room(up_to):
                return
            super().checkpoint(req, up_to=up_to, **kwargs)
            self._sweep()                   # the inserted values leave the active segment before the row is freed

        def on_release(self, req, *, checkpointed):
            super().on_release(req, checkpointed=checkpointed)
            self._release_active(req, req.owned_kv_len())
    else:
        # SGLang 0.5.19
        def cache_unfinished_req(self, req, chunked=False, **kwargs):
            """ChunkCache's behaviour: the row so far is the next chunk's prefix; no insert until the finish."""
            row = self.req_to_token_pool.req_to_token[req.kv.req_pool_idx, :len(req.get_fill_ids())]
            req.prefix_indices = row.to(dtype=torch.int64, copy=True)

        def cache_finished_req(self, req, is_insert=True, *, kv_len_to_handle, **kwargs):
            if is_insert and not self._insert_room(kv_len_to_handle):
                is_insert = False
            super().cache_finished_req(req, is_insert, kv_len_to_handle=kv_len_to_handle, **kwargs)
            self._sweep()
            self._release_active(req, kv_len_to_handle)

    def reset(self):
        super().reset()
        self.copies = None
        self.active_prefix = None
