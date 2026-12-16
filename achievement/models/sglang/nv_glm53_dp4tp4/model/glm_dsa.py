"""GLM-5.3-NVFP4's two model classes, with the route's forward in front of SGLang's.

Registered over SGLang's own by name (SGLANG_EXTERNAL_MODEL_PACKAGE=nv_glm53_dp4tp4.model): the names must match
exactly, SGLang's argument hooks and the EAGLE worker key on the architecture string. Everything else -- weight
loading and ModelOpt post-processing, the KV / index-key pools, DP attention's buffers and metadata, the EAGLE
worker, the CUDA-graph runners -- is inherited untouched.

The target checks the checkpoint against config.py and, in ``prepare_before_cuda_graph_capture`` -- after the
loader's process_weights_after_loading, before any forward or capture, on every rank -- builds the route
(route.TargetRoute) over its loaded modules; the route then runs every forward it serves (prefill / extend, decode,
verify, idle). With ``GLM53_FUSED=0``, a layout other than config.py's (route.check_shape), or a call with extra
arguments (input_embeds, PP proxies) every forward is ``super().forward()``. ``GLM53_CAPTURE_DIR`` installs the
capture recorder (capture.py) around the same forward.

The draft binds the mtp_* roles on its NextN layer (route.DraftRoute) and arms them around SGLang's own forward.
"""
from __future__ import annotations

import logging

import torch

from sglang.srt.models import glm4_moe as _sgl

from ..ops.debug import comm
from .. import config
from ..ops.registry import FusedPolicy

logger = logging.getLogger(__name__)


class GlmMoeDsaForCausalLM(_sgl.GlmMoeDsaForCausalLM):

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        config.check_hf_config(self.config.to_dict())
        comm.install()
        from ..mem import fixmem
        layout, why = fixmem.resolve_layout()      # before FusedPolicy: native changes its defaults
        logger.info('nv_glm53_dp4tp4 target: weight layout %s (%s)', layout, why)
        self.aa_policy = FusedPolicy()
        self.aa_route = None           # set by aa_bind: the route in front of SGLang's forward (route.TargetRoute)
        self.aa_capture = None         # capture.py under GLM53_CAPTURE_DIR
        self.aa_bind_done = False
        logger.info('nv_glm53_dp4tp4 target: %r', self.aa_policy)

    def load_weights(self, weights, *args, **kwargs):
        """SGLang's load (post_load_weights included: w_kc / w_vc), then fixmem (ops/fixmem.py): the operators'
        copies of the attention weights, SGLang's released -- here, before the scheduler sizes the KV pool."""
        out = super().load_weights(weights, *args, **kwargs)
        from ..mem import fixmem
        fixmem.release(self)
        return out

    def prepare_before_cuda_graph_capture(self, model_runner):
        """SGLang's model hook from every runner's warmup (base_runner.py): after the loader's
        process_weights_after_loading (so the quantized layers carry their final layout), before any forward or
        capture, on every rank. Idempotent: the runners call it more than once."""
        prepare = getattr(super(), 'prepare_before_cuda_graph_capture', None)
        if prepare is not None:
            prepare(model_runner)
        if not getattr(self, 'aa_filled', False):
            self.aa_filled = True
            from ..ops.debug import fakefill
            fakefill.fill(model_runner, config.INDEXED_LAYERS, 'target')
        self.aa_bind(model_runner)

    def aa_bind(self, model_runner=None):
        """Decide whether the route may run, then build it over this rank's loaded modules (collective: every rank
        in the same order)."""
        if self.aa_bind_done:
            return
        self.aa_bind_done = True
        from ..ops.debug import capture, vtimer
        self.aa_capture = capture.install(self, model_runner)
        vtimer.install(model_runner)
        if not self.aa_policy.enabled:
            logger.info('nv_glm53_dp4tp4 target: GLM53_FUSED=0, SGLang\'s forward everywhere')
            return
        from .forward.route import TargetRoute, check_shape
        why = check_shape(self)
        if why is not None:
            logger.warning('nv_glm53_dp4tp4 target: %s, the route stays off', why)
            return
        self.aa_route = TargetRoute(self, self.aa_policy, model_runner)

    @torch.no_grad()
    def forward(self, input_ids, positions, forward_batch, *args, **kwargs):
        if not self.aa_bind_done:       # a runner without the warmup hook: bind on the first forward (all ranks)
            self.aa_bind()
        cap = self.aa_capture
        if cap is not None:
            cap.begin(forward_batch)
        try:
            if self.aa_route is not None and not args and not kwargs and self.aa_route.runs(forward_batch):
                return self.aa_route.forward(input_ids, positions, forward_batch)
            comm.set_phase(f'target(sglang) {forward_batch.forward_mode.name}')
            try:
                return super().forward(input_ids, positions, forward_batch, *args, **kwargs)
            finally:
                comm.set_phase(None)
        finally:
            if cap is not None:
                cap.end(forward_batch)


class GlmMoeDsaForCausalLMNextN(_sgl.GlmMoeDsaForCausalLMNextN):
    """The draft: SGLang's NextN forward, with the mtp_* operator slots armed around it (route.DraftRoute)."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        comm.install()
        self.aa_policy = FusedPolicy()
        self.aa_route = None
        self.aa_capture = None         # capture.py's draft recorder under GLM53_CAPTURE_DRAFT=1
        self.aa_bind_done = False
        logger.info('nv_glm53_dp4tp4 draft: %r', self.aa_policy)

    def prepare_before_cuda_graph_capture(self, model_runner):
        prepare = getattr(super(), 'prepare_before_cuda_graph_capture', None)
        if prepare is not None:
            prepare(model_runner)
        if self.aa_capture is None:
            from ..ops.debug import capture
            self.aa_capture = capture.install_draft(self, model_runner)
        if not getattr(self, 'aa_filled', False) and model_runner is not None:
            self.aa_filled = True
            from ..ops.debug import fakefill
            fakefill.fill(model_runner, [model_runner.token_to_kv_pool.start_layer], 'draft')
        self.aa_bind(model_runner)

    def aa_bind(self, model_runner=None):
        if self.aa_bind_done:
            return
        self.aa_bind_done = True
        if not self.aa_policy.enabled:
            logger.info('nv_glm53_dp4tp4 draft: GLM53_FUSED=0, SGLang\'s forward everywhere')
            return
        from .forward.route import DraftRoute
        self.aa_route = DraftRoute(self, self.aa_policy, model_runner)

    @torch.no_grad()
    def forward(self, input_ids, positions, forward_batch, *args, **kwargs):
        if not self.aa_bind_done:
            self.aa_bind()
        r = self.aa_route
        if r is None:
            comm.set_phase(f'draft(sglang) {forward_batch.forward_mode.name}')
            try:
                out = super().forward(input_ids, positions, forward_batch, *args, **kwargs)
            finally:
                comm.set_phase(None)
        else:
            r.arm(forward_batch, True)
            try:
                out = super().forward(input_ids, positions, forward_batch, *args, **kwargs)
            finally:
                r.arm(forward_batch, False)
        if self.aa_capture is not None:
            self.aa_capture.after_forward(forward_batch, out)
        return out


EntryClass = [GlmMoeDsaForCausalLM, GlmMoeDsaForCausalLMNextN]
