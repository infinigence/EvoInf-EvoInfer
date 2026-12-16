"""Kimi-K3's model classes, with the route's forward in front of SGLang's.

Registered over SGLang's own by name (SGLANG_EXTERNAL_MODEL_PACKAGE=nv_kimik3_tp8dcp8ep8.model): the names must match
exactly, SGLang's argument hooks (arg_groups/overrides.py) and the DSPARK worker key on the architecture string.
Everything else -- weight loading and MXFP4 post-processing, the KV / KDA-state pools, DCP metadata, the DSPARK
worker, the CUDA-graph runners -- is inherited untouched.

The target checks the checkpoint against config.py and, in ``prepare_before_cuda_graph_capture`` -- after the
loader's process_weights_after_loading, before any forward or capture, on every rank -- builds the route
(route.TargetRoute) over its language model; the route then runs every forward (prefill / extend, decode,
verify, idle). With ``K3_FUSED=0``, PP, ``get_embedding`` or an encoder-only checkpoint every forward is
``super().forward()``.

The draft (SGLang's DSparkDraftModel) binds the KDA k3dspark round operator (ops/dspark.py) on the draft forwards
of bs 20 .. 44 (K3_DSPARK_OP, K3_DSPARK_MIN_BS); its injection and every other draft forward stay SGLang's.
"""
from __future__ import annotations

import logging

import torch

from sglang.srt.models import dspark as _sgl_dspark
from sglang.srt.models import kimi_k3 as _sgl

from .. import config
from ..ops.registry import FusedPolicy

logger = logging.getLogger(__name__)


class KimiK3ForConditionalGeneration(_sgl.KimiK3ForConditionalGeneration):

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        config.check_hf_config(self.config.text_config.to_dict())
        self.aa_policy = FusedPolicy()
        self.aa_route = None           # set by aa_bind: the route in front of SGLang's forward (route.TargetRoute)
        self.aa_bind_done = False
        logger.info('nv_kimik3_tp8dcp8ep8 target: %r', self.aa_policy)

    def prepare_before_cuda_graph_capture(self, model_runner):
        """SGLang's model hook from every runner's warmup (base_runner.py): after the loader's
        process_weights_after_loading (so the quantized layers carry their final layout), before any forward or
        capture, on every rank. Idempotent: the runners call it more than once."""
        prepare = getattr(super(), 'prepare_before_cuda_graph_capture', None)
        if prepare is not None:
            prepare(model_runner)
        self.aa_bind()

    def aa_bind(self):
        """Decide whether the route may run, then build it over this rank's loaded modules (collective: every rank
        in the same order)."""
        if self.aa_bind_done:
            return
        self.aa_bind_done = True
        if not self.aa_policy.enabled:
            logger.info('nv_kimik3_tp8dcp8ep8 target: K3_FUSED=0, SGLang\'s forward everywhere')
            return
        if self.language_model is None:
            logger.info('nv_kimik3_tp8dcp8ep8 target: encoder only, SGLang\'s forward everywhere')
            return
        from .forward.route import TargetRoute, check_shape
        why = check_shape(self.language_model)
        if why is not None:
            logger.warning('nv_kimik3_tp8dcp8ep8 target: %s, the route stays off', why)
            return
        self.aa_route = TargetRoute(self, self.language_model, self.aa_policy)

    def prepare_context_parallel_metadata_for_dcp(self, seq_lens, extend_prefix_lens, *args, **kwargs):
        """SGLang 0.5.19's eager runner calls this (the extend's DCP prefix-gather plan) for a TARGET_VERIFY too,
        where the batch has no extend prefix lens (None: the planner's cumsum raises -- out/capture/bs48 try 2,
        --disable-cuda-graph). A verify is the DCP decode phase, which never reads the plan (forward_mla.py reads
        attn_dcp_metadata for extends only) and a graph replay never builds one, so a verify gets none here too."""
        if extend_prefix_lens is None:
            return None
        return super().prepare_context_parallel_metadata_for_dcp(seq_lens, extend_prefix_lens, *args, **kwargs)

    @torch.no_grad()
    def forward(self, input_ids, positions, forward_batch, get_embedding=False, pp_proxy_tensors=None):
        if not self.aa_bind_done:       # a runner without the warmup hook: bind on the first forward (all ranks)
            self.aa_bind()
        if self.aa_route is not None and not get_embedding and pp_proxy_tensors is None:
            return self.aa_route.forward(input_ids, positions, forward_batch)
        return super().forward(input_ids, positions, forward_batch, get_embedding=get_embedding,
                               pp_proxy_tensors=pp_proxy_tensors)


class DSparkDraftModel(_sgl_dspark.DSparkDraftModel):
    """The DSPARK draft: the k3dspark round operator (ops/dspark.py) on the TARGET_VERIFY draft forwards it serves
    (forward + the folded proposal), SGLang's forward and injection everywhere else."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.aa_policy = FusedPolicy()
        self.aa_route = None
        self.aa_dspark = None           # ops/dspark.Round once bound (prepare_before_cuda_graph_capture)
        self.aa_dspark_served = False   # set by a served forward, read by the sampler's tail hook right after it
        self.aa_sampler = None
        from ..ops import dspark
        self.aa_dspark_on = self.aa_policy.enabled and dspark.ENABLED
        if self.aa_dspark_on:
            dspark.install_sampler_hooks()
        logger.info('nv_kimik3_tp8dcp8ep8 draft: %s', 'the k3dspark round operator (bound before the draft graphs)'
                    if self.aa_dspark_on else 'SGLang\'s forward (K3_DSPARK_OP=0 or K3_FUSED=0)')

    def prepare_before_cuda_graph_capture(self, model_runner):
        """The draft runner's warmup (base_runner.py): after load and attach_shared_modules, before any draft graph;
        every rank, same order. Binds the round operator (collective prepare)."""
        prepare = getattr(super(), 'prepare_before_cuda_graph_capture', None)
        if prepare is not None:
            prepare(model_runner)
        if self.aa_dspark_on and self.aa_dspark is None:
            from ..ops.dspark import Round
            self.aa_dspark = Round(self, model_runner)
            if self.aa_sampler is not None:
                self.aa_dspark.attach_sampler(self.aa_sampler)

    def forward(self, input_ids, positions, forward_batch, *args, **kwargs):
        r = self.aa_dspark
        if r is not None and not args and kwargs.get('input_embeds') is None:
            out = r.forward(input_ids, positions, forward_batch)
            if out is not None:
                self.aa_dspark_served = True
                return out
        self.aa_dspark_served = False
        return super().forward(input_ids, positions, forward_batch, *args, **kwargs)


EntryClass = [KimiK3ForConditionalGeneration, DSparkDraftModel]
