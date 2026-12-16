"""The batch-1 route's hooks into SGLang (``install``, from the plugin entry point under GLM53_KV_ROUTE=identity),
before the model runner builds its allocator and tree cache:

  * the KV hooks: the identity allocator and the aa-segment prefix cache (mem/hooks.py, installed first)
  * EAGLEWorkerV2's batch-1 decode round -> one CUDA graph (spec_round.py, AROUND hooks on init_cuda_graphs and
    forward_batch_generation; GLM53_FUSED_ROUND=0 keeps SGLang's three-graph round).
  * the CUDA-graph runners refuse a batch past the operators' capacity (``_graph_gate``, route.too_long): such a
    request runs SGLang's eager forward.
  * attn_full_1m's two indexer plans (route.modes): the target verify runner captures its bs = 1 graphs a second time
    in the long mode, keyed apart by a variant tag on SGLang's ShapeKey (AROUND _capture_one_stream / _make_graph_key);
    a replay takes the long graph when the allocator's high-water mark is past route.SHORT -- SGLang's own DSA
    dual-graph pattern (dense / sparse per bs, picked on the host), here for our plan instead of SGLang's indexer.
"""
from __future__ import annotations

import dataclasses
import logging

logger = logging.getLogger(__name__)


DECODE_RUNNER = 'sglang.srt.model_executor.runner.decode_cuda_graph_runner.DecodeCudaGraphRunner'
LONG_TAG = 'aa-long'    # ShapeKey.variant_label (+ SGLang's own label) of a graph captured with the long indexer plan


def install():
    """Every hook above; once per process, from the plugin entry point."""
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType
    from ...mem import hooks as mem_hooks
    mem_hooks.install()          # the identity allocator, the aa-segment prefix cache (mem/hooks.py)

    # a batch longer than the operators' capacity must not replay a graph captured with the operators inside
    for runner in (DECODE_RUNNER,
                   'sglang.srt.speculative.eagle_draft_extend_cuda_graph_runner.EAGLEDraftExtendCudaGraphRunner',
                   'sglang.srt.speculative.eagle_draft_cuda_graph_runner.EAGLEDraftCudaGraphRunner'):
        HookRegistry.register(f'{runner}.can_run_graph', _graph_gate, HookType.AROUND)
    # attn_full_1m: one graph per indexer plan for the batch the fused route serves
    HookRegistry.register(f'{DECODE_RUNNER}._capture_one_stream', _capture_modes, HookType.AROUND)
    HookRegistry.register(f'{DECODE_RUNNER}._make_graph_key', _graph_key, HookType.AROUND)

    # a batch-1 EAGLE v2 round as one CUDA graph (spec_round.py): needs slot == BASE + position, so identity only
    from . import spec_round
    spec_round.install()
    logger.info('nv_glm53_tp8: identity allocator installed, aa-segment registered')


def _graph_gate(original, self, forward_batch, *args, **kwargs):
    """AROUND the CUDA-graph runners' can_run_graph: past the operators' capacity, run eagerly (route.too_long)."""
    from . import route
    if route.too_long(forward_batch):
        return False
    return original(self, forward_batch, *args, **kwargs)


def _capture_modes(original, self, *args, **kwargs):
    """AROUND DecodeCudaGraphRunner._capture_one_stream: with attn_full_1m bound (two modes), the target's graphs in
    the short mode as usual, then its bs = 1 graphs -- the only batch the fused route serves -- once more in the long
    mode. The draft runners inherit this method and have no indexer plan: untouched."""
    from . import route
    if self.model_runner.is_draft_worker or len(route.modes()) == 1:
        return original(self, *args, **kwargs)
    with route.forced('short'):
        out = original(self, *args, **kwargs)
    if 1 not in self.capture_bs:
        return out
    every, self.capture_bs = self.capture_bs, [1]
    self.aa_long_sizes, self.aa_capturing_long = set(), True
    try:
        with route.forced('long'):
            original(self, *args, **kwargs)
    finally:
        self.capture_bs, self.aa_capturing_long = every, False
    logger.info('nv_glm53_tp8: target verify graphs captured for the long indexer plan too (sizes %s)',
                sorted(self.aa_long_sizes))
    return out


def _graph_key(original, self, *args, **kwargs):
    """AROUND DecodeCudaGraphRunner._make_graph_key: a size captured in the long mode, in the long mode (being
    captured, or route.long_prefix at replay), keys the long graph."""
    key = original(self, *args, **kwargs)
    sizes = getattr(self, 'aa_long_sizes', None)
    if sizes is None:
        return key
    from . import route
    if self.aa_capturing_long:
        sizes.add(key.size)
    if key.size not in sizes or not route.long_prefix():
        return key
    label = f'{key.variant_label}+{LONG_TAG}' if key.variant_label else LONG_TAG
    return dataclasses.replace(key, variant_label=label)
