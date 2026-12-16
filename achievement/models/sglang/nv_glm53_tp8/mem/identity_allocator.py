"""The batch-1 KV route's allocator: the one active request's token at position p lives at slot BASE + p.

SGLang's PagedTokenToKVPoolAllocator hands out 64-row pages from a free list, so a token's slot is
``req_to_token[req, pos]`` and bears no relation to ``pos``. The fused operators (nv_glm53_tp8/ops/fused/nvfp4) index the
KV and index caches by position, so this allocator pins the mapping instead: slot = BASE + pos, page = 1 + pos // 64
(page 0 stays SGLang's padding page). Everything the scheduler asks of an allocator is answered from that rule and
a set of pages currently handed out; nothing is searched.

Only one request may own slots at a time (``--max-running-requests 1``): a second request's pages would collide
with the first's, and ``alloc_extend`` asserts that. With prefix caching (mem/segment_cache.py) the pool
beyond the active segment is the ring, page-granular storage for the radix tree's values: the segment cache moves a
finished request's KV there and copies a hit prefix back to BASE + arange before the next request extends it, so
the active segment only ever holds the running request.

The paged / dynamic-batching route for bs = 10 is a different allocator (SGLang's own) behind the same interface;
nothing here is shared with it.
"""
from __future__ import annotations

import torch

from sglang.srt.mem_cache.allocator.paged import PagedTokenToKVPoolAllocator

from ..config import PAGE_SIZE
from .layout import BASE

CURRENT = None      # this process's identity allocator (the target and the draft share it)


class IdentityAllocator(PagedTokenToKVPoolAllocator):
    """``size`` rows: positions [0, capacity) of the one active request at slots BASE + position (pages
    1 .. capacity / 64), and, once the segment cache calls ``set_active_capacity``, the ring: the pages beyond, handed
    out by ``alloc_ring`` as whole pages in no particular order and returned by ``free`` like any other slot (the
    radix tree's eviction frees ring values through the same path). Without a segment cache the active segment is
    the whole pool and there is no ring."""

    def __init__(self, size, page_size, dtype, device, kvcache, need_sort=False):
        assert page_size == PAGE_SIZE, f'the fused operators assume {PAGE_SIZE}-row pages, got {page_size}'
        self.capacity = size                  # rows the active request may use: positions [0, capacity)
        self.held = set()                     # active page ids (1-based) currently handed out
        self.ring_free = set()                # free ring page ids (> capacity / 64)
        self._top = 0                         # the highest held active page id (0: none), see top_position
        super().__init__(size, page_size, dtype, device, kvcache, need_sort)
        global CURRENT
        CURRENT = self                        # route.too_long reads the high-water mark (one allocator per process)

    def top_position(self):
        """One past the highest position handed out in the active segment (spec over-allocation included): a
        host-side upper bound of every position a forward of the running request touches, kept without a device
        sync -- under spec v2 overlap the forward batch carries no host-side lengths."""
        if self._top and self._top not in self.held:
            self._top = max(self.held, default=0)
        return self._top * self.page_size

    def set_active_capacity(self, capacity):
        """Split the pool: pages 1 .. capacity / 64 are the active segment, the rest the ring (all free). Only before
        any page is handed out."""
        assert capacity % self.page_size == 0 and 0 < capacity <= self.size, (capacity, self.size)
        assert not self.held, 'set_active_capacity with pages handed out'
        self.capacity = capacity
        self.ring_free = set(range(capacity // self.page_size + 1, self.num_pages + 1))

    @property
    def active_pages(self):
        return self.capacity // self.page_size

    @property
    def ring_pages(self):
        return self.num_pages - self.active_pages

    # ----------------------------------------------------------------------------- the rule
    def _pages(self, lo, hi):
        """Page ids of positions [lo, hi)."""
        return range(1 + lo // self.page_size, 1 + (hi - 1) // self.page_size + 1) if hi > lo else range(0)

    def _slots(self, lo, hi):
        return torch.arange(BASE + lo, BASE + hi, dtype=torch.int64, device=self.device)

    def _take(self, lo, hi):
        """Hand out positions [lo, hi): the first page may already be held (a page shared with the prefix)."""
        if hi > self.capacity:
            return None
        pages = list(self._pages(lo, hi))
        for pg in pages[1:] if lo % self.page_size else pages:
            assert pg not in self.held, f'page {pg} (positions {(pg-1)*self.page_size}..) is held: a second request?'
        self.held.update(pages)
        self._top = max(self._top, pages[-1]) if pages else self._top
        return self._slots(lo, hi)

    # ----------------------------------------------------------------------------- the allocator interface
    def clear(self):
        self.held = set()
        self._top = 0
        self.ring_free = set(range(self.active_pages + 1, self.num_pages + 1))
        self.release_pages = torch.empty((0,), dtype=torch.int64, device=self.device)
        self.free_pages = None
        self.free_group = None
        self.free_page_reps_group = []          # 0.5.19's free-group state, unused here
        self.free_page_ids_group = []           # 0.5.23's
        self.staged_pages, self.num_staged_pages = [], 0

    def available_size(self):
        """Free active rows plus free ring rows: with the tree's evictable size this adds up to ``size`` when idle
        (SGLang's pool-invariant check). The active segment alone always fits a request (capacity >= the context)."""
        return (self.active_pages - len(self.held) + len(self.ring_free)) * self.page_size

    def active_available_size(self):
        return (self.active_pages - len(self.held)) * self.page_size

    def alloc(self, need_size: int):
        """Page-aligned active rows with no position attached (HiCache load-back, generic callers): the lowest free
        pages, contiguous from the lowest, so a load-back right after a prefix of P rows lands on BASE + P + arange."""
        assert need_size % self.page_size == 0, need_size
        n = need_size // self.page_size
        lo = 1
        while lo in self.held:
            lo += 1
        if lo + n - 1 > self.active_pages or any(pg in self.held for pg in range(lo, lo + n)):
            return None
        self.held.update(range(lo, lo + n))
        self._top = max(self._top, lo + n - 1)
        return self._slots((lo - 1) * self.page_size, (lo - 1 + n) * self.page_size)

    def mark_held(self, lo, hi):
        """Positions [lo, hi) of the active segment are in use (the segment cache copied a prefix there)."""
        pages = list(self._pages(lo, hi))
        assert not any(pg in self.held for pg in pages), 'mark_held over held pages'
        self.held.update(pages)
        self._top = max([self._top] + pages)

    def alloc_ring(self, n_pages: int):
        """``n_pages`` ring pages as their slots [n_pages * 64] (int64), or None when the ring has fewer free."""
        if n_pages > len(self.ring_free):
            return None
        pages = sorted(self.ring_free)[:n_pages]
        self.ring_free.difference_update(pages)
        p = torch.tensor(pages, dtype=torch.int64, device=self.device)
        return (p[:, None] * self.page_size + torch.arange(self.page_size, device=self.device)).reshape(-1)

    def alloc_extend(self, prefix_lens, prefix_lens_cpu, seq_lens, seq_lens_cpu, last_loc, extend_num_tokens,
                     num_new_pages=None):
        assert prefix_lens_cpu.numel() == 1, f'batch-1 route, got {prefix_lens_cpu.numel()} requests'
        lo, hi = int(prefix_lens_cpu[0]), int(seq_lens_cpu[0])
        assert hi - lo == extend_num_tokens
        if lo > 0:
            assert int(last_loc[0]) == BASE + lo - 1, f'prefix slot {int(last_loc[0])} != BASE + {lo} - 1: not identity'
        return self._take(lo, hi)

    def alloc_decode(self, seq_lens, seq_lens_cpu, last_loc):
        assert seq_lens_cpu.numel() == 1
        hi = int(seq_lens_cpu[0])
        assert int(last_loc[0]) == BASE + hi - 2, 'not identity'
        return self._take(hi - 1, hi)

    def free(self, free_index: torch.Tensor):
        """Every free path ends here: the paged class's free_segment / free_group machinery (free_pages tensors,
        release_pages, free_page_reps_group) is replaced by the page set, so frees are immediate and idempotent."""
        if free_index.numel() == 0:
            return
        pages = torch.unique(free_index // self.page_size).tolist()   # slot // 64 == page id, since BASE is one page
        for pg in pages:
            self._release(pg)

    def _release(self, pg):
        if pg <= self.active_pages:
            self.held.discard(pg)
        elif pg <= self.num_pages:
            self.ring_free.add(pg)

    def free_segment(self, free_index: torch.Tensor, *, start_pos: int):
        self.free(free_index)

    def free_segments(self, segments):
        """Frees here are idempotent page releases, so segments sharing a page need no care (0.5.23's base asserts
        page-disjoint, page-aligned segments; 0.5.19's did not)."""
        for free_index, _ in segments:
            self.free(free_index)

    free_full_segments = free_segments

    def free_full_segment(self, free_index: torch.Tensor, *, start_pos: int):
        self.free(free_index)

    def _release_page_ids(self, *page_ids: torch.Tensor):
        for pg in torch.cat(page_ids).tolist():
            self._release(pg)

    def free_page_ids(self, page_ids: torch.Tensor):
        """0.5.23: free exactly these pages (free_segment's page form)."""
        if page_ids.numel():
            self._release_page_ids(page_ids)

    def get_all_free_pages(self):
        """The free page ids, active then ring (the scheduler's invariant census, 0.5.23)."""
        free = [pg for pg in range(1, self.active_pages + 1) if pg not in self.held] + sorted(self.ring_free)
        return torch.tensor(free, dtype=torch.int64, device=self.device)

    def _debug_check_no_duplicate_pages(self):
        pass

    def free_group_begin(self):
        pass

    def free_group_end(self):
        pass

    def merge_and_sort_free(self):
        pass

    def get_cpu_copy(self, indices, mamba_indices=None, req_pool_index=None):
        return self._kvcache.get_cpu_copy(indices)

    def load_cpu_copy(self, kv_cache_cpu, indices, mamba_indices=None, req_pool_index=None):
        return self._kvcache.load_cpu_copy(kv_cache_cpu, indices)

    def debug_print(self):
        return (f'IdentityAllocator(capacity={self.capacity}, held_pages={len(self.held)}, '
                f'ring_free_pages={len(self.ring_free)}/{self.ring_pages}, BASE={BASE})')
