"""CPU checks of the segment cache over SGLang's real UnifiedRadixCache: a finished request's KV moves to the ring,
a hit prefix is copied back to BASE + arange, the active segment ends empty, and the ring evicts through the tree.

These drive the cache the way SGLang 0.5.19's scheduler does (match_prefix -> prefix_indices -> cache_unfinished_req
/ cache_finished_req). SGLang 0.5.23 replaced that protocol (a matched prefix is a length the allocator resolves
through prefix_device_indices, and caching is checkpoint / free_kv_row / on_release over a Req with its own kv
record), so on 0.5.23 they skip: the aa-segment route is checked there on the GPU instead (two identical prompts
through a server with PREFIX_CACHE=aa-segment, docs/RESULTS.md)."""
from types import SimpleNamespace

import pytest
import torch

from sglang.srt.mem_cache.base_prefix_cache import MatchPrefixParams
from sglang.srt.mem_cache.cache_init_params import CacheInitParams
from sglang.srt.mem_cache.memory_pool import ReqToTokenPool
from sglang.srt.mem_cache.radix_cache import RadixKey
from sglang.srt.mem_cache.unified_cache.component_type import ComponentType

from nv_glm53_tp8.mem.layout import BASE
from nv_glm53_tp8.config import PAGE_SIZE as P
from nv_glm53_tp8.mem import pools
from nv_glm53_tp8.mem.identity_allocator import IdentityAllocator
from nv_glm53_tp8.mem.segment_cache import SegmentCache

PAGES, ACTIVE = 24, 6                     # pool pages (page 0 extra), active-segment pages

pytestmark = pytest.mark.skipif(SegmentCache.__module__ and __import__('nv_glm53_tp8.mem.segment_cache',
                                                                      fromlist=['PREFIX_LEN_API']).PREFIX_LEN_API,
                                reason='SGLang 0.5.23 cache protocol: aa-segment is checked on the GPU there')


class _Pool:
    """Two row-layer buffers [rows, 1, 4] and one index-page buffer [pages, 8], like a DSA pool's."""

    def __init__(self, layers=2):
        rows = (PAGES + 1) * P
        self.kv_buffer = [torch.zeros(rows, 1, 4, dtype=torch.uint8) for _ in range(layers)]
        self.index_key_cache = SimpleNamespace(buffer=[torch.zeros(PAGES + 1, 8, dtype=torch.uint8),
                                                       torch.zeros(0, 8, dtype=torch.uint8)])


def _mark(pool, slots, tokens, salt):
    """What a forward would write at ``slots`` for ``tokens``: a function of (token, position, layer)."""
    for li, b in enumerate(pool.kv_buffer):
        b[slots, 0, :] = ((torch.tensor(tokens) * 7 + torch.arange(len(tokens)) + li + salt) % 251).to(torch.uint8)[:, None]
    ix = pool.index_key_cache.buffer[0]
    for j in range(0, len(tokens) - len(tokens) % P, P):
        ix[int(slots[j]) // P] = (sum(tokens[j:j + P]) + salt) % 251


def _expect(pool, tokens, salt, li=0):
    return ((torch.tensor(tokens) * 7 + torch.arange(len(tokens)) + li + salt) % 251).to(torch.uint8)


@pytest.fixture(params=[False, True], ids=['plain', 'eagle'])
def env(request):
    alloc = IdentityAllocator(PAGES * P, P, torch.uint8, torch.device('cpu'), SimpleNamespace())
    r2t = ReqToTokenPool(size=4, max_context_len=PAGES * P, device='cpu', enable_memory_saver=False)
    extra = {}
    if 'tree_core_backend' in CacheInitParams.__dataclass_fields__:
        extra['tree_core_backend'] = 'python'     # as mem/hooks.py build_segment_cache asks for (SGLang 0.5.23)
    params = CacheInitParams(disable=False, req_to_token_pool=r2t, token_to_kv_pool_allocator=alloc, page_size=P,
                             is_eagle=request.param, tree_components=(ComponentType.FULL,), **extra)
    target, draft = _Pool(2), _Pool(1)
    pools.register('target', target)
    pools.register('draft', draft)
    cache = SegmentCache(params, ACTIVE * P)
    return SimpleNamespace(alloc=alloc, r2t=r2t, cache=cache, target=target, draft=draft, eagle=request.param)


def _req(env, tokens, out=()):
    idx = env.r2t.free_slots.pop(0)
    kv = SimpleNamespace(req_pool_idx=idx, cache_protected_len=0, swa_evicted_seqlen=0, kv_allocated_len=0,
                         kv_committed_len=0)
    return SimpleNamespace(origin_input_ids=list(tokens), output_ids=list(out), kv=kv, extra_key=None, cache_salt=None,
                           priority=0, session=None, last_node=env.cache.root_node_handle(), swa_uuid_for_lock=None,
                           skip_lock_node_ids={}, swa_prefix_lock_released=False, finished_reason=None,
                           prefix_indices=torch.empty(0, dtype=torch.int64), rid=str(idx))


def _admit(env, req):
    """match_prefix -> lock -> materialize -> extend the rest at BASE + position, as the scheduler would."""
    m = env.cache.match_prefix(MatchPrefixParams(key=RadixKey(req.origin_input_ids, None, is_bigram=env.eagle),
                                                 req=req))
    req.prefix_indices, req.last_node = m.device_indices, m.last_device_node
    env.cache.inc_lock_ref(req.last_node)
    req.kv.cache_protected_len = len(req.prefix_indices)
    env.cache.materialize(req)
    L, p = len(req.origin_input_ids), len(req.prefix_indices)
    t = lambda v: torch.tensor([v])
    new = env.alloc.alloc_extend(t(p), t(p), t(L), t(L), t(BASE + p - 1 if p else -1), L - p)
    row = torch.cat([req.prefix_indices, new])
    env.r2t.req_to_token[req.kv.req_pool_idx, :L] = row.to(torch.int32)
    return p, new


def _finish(env, req):
    env.cache.cache_finished_req(req, kv_len_to_handle=len(req.origin_input_ids))


def test_finish_moves_to_ring_and_hit_copies_back(env):
    a = list(range(1000, 1000 + 200))                      # 3 full pages + 8 rows
    req = _req(env, a)
    p, new = _admit(env, req)
    assert p == 0 and torch.equal(new, BASE + torch.arange(200))
    for pool in (env.target, env.draft):
        _mark(pool, new, a, salt=1)
    _finish(env, req)
    assert env.alloc.held == set(), env.alloc.debug_print()          # the active segment is empty again
    assert env.cache.evictable_size() == 192 and env.cache.stats['swept_rows'] == 192
    # the ring holds the three pages, and the active copy may be overwritten freely
    for pool in (env.target, env.draft):
        for b in pool.kv_buffer:
            b[BASE:BASE + 200] = 0
    b = a[:128] + list(range(5000, 5100))                  # shares two pages with a
    req2 = _req(env, b)
    p, new = _admit(env, req2)
    assert p == (64 if env.eagle else 128)                 # bigram key 127 = (a[127], b[128]) already differs
    assert torch.equal(req2.prefix_indices, BASE + torch.arange(p)) and torch.equal(new, BASE + torch.arange(p, 228))
    for pool in (env.target, env.draft):
        for li, buf in enumerate(pool.kv_buffer):
            assert torch.equal(buf[BASE:BASE + p, 0, 0], _expect(pool, a[:p], 1, li))
        ix = pool.index_key_cache.buffer[0]
        assert all(int(ix[1 + j, 0]) == (sum(a[64 * j:64 * j + 64]) + 1) % 251 for j in range(p // 64))
    for pool in (env.target, env.draft):
        _mark(pool, new, b[p:], salt=0)
    _finish(env, req2)
    assert env.alloc.held == set()
    # a's three pages + b's own full pages past the shared prefix (bigram: b's key spans 227 -> pages 1..3)
    assert env.cache.evictable_size() == 192 + (128 if env.eagle else 64)
    assert env.alloc.available_size() + env.cache.evictable_size() == PAGES * P   # SGLang's pool invariant


def test_ring_evicts_through_the_tree(env):
    ring_rows = (PAGES - ACTIVE) * P
    for k in range(6):                                     # 6 x 4 pages > 18 ring pages
        toks = list(range(10000 * (k + 1), 10000 * (k + 1) + 4 * P))
        req = _req(env, toks)
        _, new = _admit(env, req)
        _mark(env.target, new, toks, salt=k)
        _finish(env, req)
        env.r2t.free_slots.append(req.kv.req_pool_idx)
        assert env.alloc.held == set()
        assert env.cache.evictable_size() <= ring_rows
        assert env.alloc.available_size() + env.cache.evictable_size() == PAGES * P
    assert env.cache.stats['ring_evictions'] > 0
    # the newest request is still cached and correct
    req = _req(env, toks)
    p, _ = _admit(env, req)
    assert p == (3 if env.eagle else 4) * P          # a bigram key spans one token less: three full pages
    assert torch.equal(env.target.kv_buffer[0][BASE:BASE + p, 0, 0], _expect(env.target, toks[:p], 5))


def test_chunked_request_inserts_only_at_finish(env):
    toks = list(range(300))
    req = _req(env, toks)
    _admit(env, req)
    req.get_fill_ids = lambda: toks[:128]
    env.cache.cache_unfinished_req(req, chunked=True)
    assert env.cache.evictable_size() == 0 and torch.equal(req.prefix_indices, BASE + torch.arange(128))
    _finish(env, req)
    assert env.cache.evictable_size() == (256 if env.eagle else 256) and env.alloc.held == set()
