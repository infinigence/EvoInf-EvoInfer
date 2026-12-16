"""The batch-1 route's KV hooks into SGLang, installed by model/forward/hooks.py before the model runner builds its
allocator and tree cache:

  * ``PagedTokenToKVPoolAllocator`` -> ``IdentityAllocator`` (HookRegistry class REPLACE; there is no allocator
    registry in 0.5.19). It is a subclass, so isinstance checks hold.
  * ``--radix-cache-backend aa-segment`` -> ``SegmentCache`` (register_radix_cache_backend; prefix caching, with
    HiCache when --enable-hierarchical-cache), plus a BEFORE hook on ScheduleBatch.prepare_for_extend that copies a
    request's ring prefix into the active segment. Without the flag (``--disable-radix-cache``) SGLang's ChunkCache.
"""
from __future__ import annotations


def install():
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType
    from .identity_allocator import IdentityAllocator
    HookRegistry.register('sglang.srt.mem_cache.allocator.paged.PagedTokenToKVPoolAllocator', IdentityAllocator,
                          HookType.REPLACE)
    from sglang.srt.mem_cache.registry import register_radix_cache_backend
    register_radix_cache_backend('aa-segment', build_segment_cache)
    # the segment cache copies a request's ring prefix into the active segment before the allocator extends it
    HookRegistry.register('sglang.srt.managers.schedule_batch.ScheduleBatch.prepare_for_extend', _materialize_prefixes,
                          HookType.BEFORE)


def build_segment_cache(ctx):
    """--radix-cache-backend aa-segment: SegmentCache over the identity allocator, with HiCache attached as SGLang's
    default factory attaches it (registry._create_unified_radix_cache)."""
    from sglang.srt.mem_cache.unified_cache.component_type import ComponentType
    from . import layout
    from .segment_cache import SegmentCache

    assert not ctx.disable_radix_cache, '--radix-cache-backend aa-segment with --disable-radix-cache'
    assert not ctx.is_hybrid_swa and not ctx.is_hybrid_ssm, 'aa-segment serves GLM-5.3 (full attention) only'
    params = ctx.params
    params.tree_components = (ComponentType.FULL,)
    if 'tree_core_backend' in getattr(params, '__dataclass_fields__', {}):
        params.tree_core_backend = 'python'
    alloc = params.token_to_kv_pool_allocator
    capacity = layout.active_capacity(ctx.model_config.context_len, alloc.size + alloc.page_size)
    cache = SegmentCache(params, capacity)
    if ctx.enable_hierarchical_cache:
        cache.init_hicache(ctx.server_args, params)
        ctx.tp_worker.register_hicache_layer_transfer_counter(cache.cache_controller.layer_done_counter)
    return cache


def _materialize_prefixes(batch, *args, **kwargs):
    """BEFORE ScheduleBatch.prepare_for_extend: each request's matched prefix to BASE + arange (segment cache only)."""
    materialize = getattr(batch.tree_cache, 'materialize', None)
    if materialize is not None:
        for req in batch.reqs:
            materialize(req)
    return None
