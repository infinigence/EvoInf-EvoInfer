"""GLM-5.3-NVFP4's two model classes, with a KV route's fused forward in front of SGLang's.

Registered over SGLang's own by name (SGLANG_EXTERNAL_MODEL_PACKAGE=nv_glm53_tp8.model): the names must match
exactly, SGLang's argument hooks key on the architecture string. Everything else -- weight loading, ModelOpt
post-processing, KV pools, the EAGLE v2 worker, the CUDA-graph runners -- is inherited untouched.

What is the route's and what is the model's: the model checks the checkpoint against config.py, registers its KV
pool (mem/pools.py), and in ``prepare_before_cuda_graph_capture`` -- after the loader's process_weights_after_loading,
before any forward or capture, on every rank -- builds the route of this process's KV route (plugin.kv_route):

A forward the route returns None for (prefill / extend, shapes it does not serve), and every forward with
``GLM53_FUSED=0``, is ``super().forward()``.
"""
from __future__ import annotations

import logging

import torch

from sglang.srt.models import glm4_moe as _sgl

from .. import config
from ..mem import pools
from ..ops.registry import FusedPolicy
from ..plugin import kv_route

logger = logging.getLogger(__name__)


class GlmMoeDsaForCausalLM(_sgl.GlmMoeDsaForCausalLM):

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        config.check_hf_config(self.config.to_dict())
        self.aa_policy = FusedPolicy()
        self.aa_route = None           # set by aa_bind: the route in front of SGLang's forward (model.forward.loop.TargetRoute)
        self.aa_capture = None         # model/forward/paged/capture.py under GLM53_CAPTURE_DIR (paged route, eager)
        self.aa_bind_done = False
        logger.info('nv_glm53_tp8 target: %r', self.aa_policy)

    def prepare_before_cuda_graph_capture(self, model_runner):
        """SGLang's model hook from every runner's warmup (decode / prefill / eager, base_runner.py): after the
        loader's process_weights_after_loading (so the quantized layers carry their final layout -- post_load_weights
        is too early, it runs inside load_weights), before any forward or capture, on every rank. Idempotent: the
        runners call it more than once."""
        pools.register('target', model_runner.token_to_kv_pool)
        self.aa_req_to_token = model_runner.req_to_token_pool.req_to_token
        if kv_route() == 'paged':
            from .forward.paged.route import graph_shapes
            self.aa_graph = graph_shapes(model_runner)
        self.aa_bind(model_runner.token_to_kv_pool, model_runner.model_config.context_len)

    def aa_bind(self, pool=None, context_len=None):
        """Decide whether a route may run, then build it over this rank's loaded modules (collective: every rank in
        the same order). ``pool`` is the target's KV pool and ``context_len`` the served context (from the runner;
        the first-forward fallback takes the forward context's pool and the model's maximum)."""
        if self.aa_bind_done:
            return
        self.aa_bind_done = True
        if pool is None:
            from sglang.srt.model_executor.forward_context import get_token_to_kv_pool
            pool = get_token_to_kv_pool()
        context_len = context_len or self.config.max_position_embeddings
        if kv_route() == 'paged':
            from .forward.paged import capture
            self.aa_capture = capture.install(self, pool, getattr(self, 'aa_req_to_token', None))
        if not self.aa_policy.enabled:
            logger.info('nv_glm53_tp8 target: GLM53_FUSED=0, SGLang\'s forward everywhere')
            return
        m = self.model
        shape_ok = (self.pp_group.is_first_rank and self.pp_group.is_last_rank
                    and m.start_layer == 0 and m.end_layer == config.LAYERS
                    and not m.layers_to_capture and not self.capture_aux_hidden_states
                    and m.llama_4_scaling_config is None)
        if not shape_ok:
            logger.warning('nv_glm53_tp8 target: PP / aux-capture / llama4 scaling in use, the fused route stays off')
            return
        if kv_route() == 'paged':
            if self.aa_capture is None:
                from .forward.paged.route import PagedRoute
                self.aa_route = PagedRoute(self, self.aa_policy, pool, context_len,
                                           getattr(self, 'aa_req_to_token', None), getattr(self, 'aa_graph', None))
            return
        from .forward.loop import TargetRoute
        self.aa_route = TargetRoute(self, self.aa_policy, pool, context_len)
        from ..mem import memfix
        if memfix.MEMFIX:
            k = config.server_args().speculative_num_draft_tokens
            memfix.share_target(self, self.aa_route, (k or 1) if k is not None else 9)
            memfix.release('target operators bound')

    @torch.no_grad()
    def forward(self, input_ids, positions, forward_batch, *args, **kwargs):
        if not self.aa_bind_done:       # a runner without the warmup hook: bind on the first forward (all ranks)
            self.aa_bind()
        if self.aa_route is not None and not args and not kwargs:
            out = self.aa_route.forward(input_ids, positions, forward_batch)
            if out is not None:
                return out
        if self.aa_capture is not None:
            self.aa_capture.begin(forward_batch)
            out = super().forward(input_ids, positions, forward_batch, *args, **kwargs)
            self.aa_capture.end(forward_batch)
            return out
        return super().forward(input_ids, positions, forward_batch, *args, **kwargs)


class GlmMoeDsaForCausalLMNextN(_sgl.GlmMoeDsaForCausalLMNextN):
    """The draft: SGLang's NextN forward, with the route's draft operators in front (model.forward.loop.DraftRoute)."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.aa_policy = FusedPolicy()
        self.aa_route = None
        self.aa_bind_done = False
        logger.info('nv_glm53_tp8 draft: %r', self.aa_policy)

    def prepare_before_cuda_graph_capture(self, model_runner):
        pools.register('draft', model_runner.token_to_kv_pool)
        if kv_route() == 'paged':
            from .forward.paged.route import graph_shapes
            self.aa_graph = graph_shapes(model_runner)
            self.aa_req_to_token = model_runner.req_to_token_pool.req_to_token
        self.aa_bind(model_runner.token_to_kv_pool, model_runner.model_config.context_len)

    def aa_bind(self, pool=None, context_len=None):
        if self.aa_bind_done:
            return
        self.aa_bind_done = True
        p = self.aa_policy
        if not p.enabled or not (p.draft_step or (kv_route() == 'paged' and p.draft_chain)):
            logger.info('nv_glm53_tp8 draft: operators off, SGLang\'s forward everywhere')
            return
        if pool is None:
            from sglang.srt.model_executor.forward_context import get_token_to_kv_pool
            pool = get_token_to_kv_pool()
        context_len = context_len or self.config.max_position_embeddings
        if kv_route() == 'paged':
            from .forward.paged.draft import PagedDraftRoute
            graph = getattr(self, 'aa_graph', None)
            r = PagedDraftRoute(self, p, pool, context_len, graph.width if graph else None,
                                getattr(self, 'aa_req_to_token', None))
            if r.bound and graph is not None:
                r.warm([B for B in graph.bs if B <= config.PAGED_MAX_REQUESTS], graph.n)
            self.aa_route = r if r.bound else None
            logger.info('nv_glm53_tp8 draft: paged route %s, operators bound: %s', self.aa_route is not None,
                        r.bound or 'none')
            return
        from .forward.loop import DraftRoute
        r = DraftRoute(self, self.aa_policy, pool, context_len)
        self.aa_route = r if r.bound else None
        logger.info('nv_glm53_tp8 draft: route %s, operators bound: %s', self.aa_route is not None, r.bound or 'none')

    @torch.no_grad()
    def forward(self, input_ids, positions, forward_batch, *args, **kwargs):
        if not self.aa_bind_done:
            self.aa_bind()
        if self.aa_route is not None and not args and not kwargs:
            out = self.aa_route.forward(input_ids, positions, forward_batch)
            if out is not None:
                return out
        return super().forward(input_ids, positions, forward_batch, *args, **kwargs)


EntryClass = [GlmMoeDsaForCausalLM, GlmMoeDsaForCausalLMNextN]
