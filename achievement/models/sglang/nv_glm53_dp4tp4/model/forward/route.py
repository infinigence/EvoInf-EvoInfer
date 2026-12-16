"""The routes: our own forward for every forward of the target, and the draft's SGLang forward with its slots armed.

``TargetRoute.forward`` serves every forward mode the target runs -- EXTEND (prefill, chunked prefill), DECODE,
TARGET_VERIFY (the EAGLE verify's 6 rows per request), IDLE (a DP rank with no request of its own still joins every
collective) -- on one PP stage holding all 78 layers, no prefill CP, no two-batch overlap (check_shape at bind,
``_runs`` per forward). What it runs is SGLang 0.5.19's forward, written out (sglang/srt/models/deepseek_v2.py):

  DeepseekV2ForCausalLM.forward
      the attention-TP input-scatter context (a no-op at attn_tp 1), the model, the logits processor (its DP-attention
      gather of the last rows; --enable-dp-lm-head: the vocabulary is whole on every rank)
  DeepseekV2Model.forward
      the token embedding, the 78 decoder layers with the DSA top-k carried from each full-indexer layer to the
      shared layers after it (IndexTopKShareState), the expert-distribution recorder's layer context, the final norm

Layer i is SGLang's DeepseekV2DecoderLayer called exactly as SGLang's loop calls it: its LayerCommunicator does the
DP-attention gather before the MoE and the reduce-scatter / scatter after it (docs/ARCHITECTURE.md 3.5). An operator bound to
the layer or to one of its modules (ops.bind, ops/registry.py roles) runs in its place only inside this loop (its
adapter sees the forward_batch and declines what it does not serve). With no operator bound the route is SGLang's
forward, the same kernels in the same order (scripts/dp4/check.sh, docs/RESULTS.md 4.1).

A layer operator (roles layer_idx / layer_noidx: ops/adapters.py Layer) takes a MoE layer from its input seam's output
to the next layer's: in the forwards it serves (adapters.layer_batch: the CUDA-graph verifies of 1 .. 32 requests per
DP rank) the loop runs SGLang's input seam (LayerCommunicator.prepare_attn) before the first such layer only, hands
each one the previous one's (pre_next, residual_next), and after layer 77 -- whose next norm is the model's final
norm -- skips the final norm. The layer operators hold every MoE layer (3 .. 77), so the layers after the first are
all theirs.

``DraftRoute`` binds the mtp_* roles on the NextN layer and arms them around SGLang's own NextN forward
(DeepseekV3ForCausalLMNextN.forward): the draft's loop is one layer, nothing of it needs writing out to bind there.
"""
from __future__ import annotations

import logging
from types import SimpleNamespace

import torch

from sglang.srt.layers.layer_boundary.residual import batch as _rb
from sglang.srt.models import deepseek_v2 as _sgl

from ...ops.debug import comm, hangtrace
from ... import config, ops
from ...ops.registry import DRAFT_ROLES, LAYER_ROLES, TARGET_ROLES, load, plan

logger = logging.getLogger(__name__)


class TargetRoute:
    """The operators bound to the target's loaded modules (collective: every rank in the same order), and the forward
    that runs them. ``lm`` is the GlmMoeDsaForCausalLM (SGLang's DeepseekV2ForCausalLM), ``runner`` its ModelRunner
    (the KV pools the attention operators bind to; None without the warmup hook)."""

    def __init__(self, lm, policy, runner=None):
        self.lm = lm
        m = lm.model
        ctx = SimpleNamespace(runner=runner, model=m)
        bound, self.prologue, held = {}, [], set()
        for role in TARGET_ROLES:   # each bind() wraps SGLang modules in place and returns its prologues
            names, prologue = ops.bind(m, policy, role, ctx, skip=frozenset(held))
            bound.update(names)
            self.prologue += prologue
            if role in LAYER_ROLES:     # the layers a layer operator holds: no rank-local operator binds there
                held.update(i for ids in names.values() for i in ids)
        self.bound = bound
        # layer id -> the layer operator's call (Layer._run), when one holds the layer
        self.layer_run = {i: m.layers[i].aa_layer_run for i in held}
        assert not held or held == set(range(min(held), config.LAYERS)), \
            f'the layer operators must hold a suffix of the layers, not {sorted(held)}'
        self.fused = ops.bound_modules(m)
        hangtrace.install()
        self.seen = set()           # (mode, rows, capturing) already logged under GLM53_ROUTE_CHECK
        logger.info('nv_glm53_dp4tp4 target: route on for every forward mode (operators bound: %s)',
                    {k: len(v) for k, v in bound.items()} or 'none, SGLang layers')
        from ...mem import fixmem
        fixmem.log_native_copies()

    @staticmethod
    def runs(forward_batch):
        """Whether this forward is one the route writes out (the rest: SGLang's own forward)."""
        return not forward_batch.can_run_tbo

    def forward(self, input_ids, positions, forward_batch):
        """The model's forward (SGLang's return value: the logits processor's output)."""
        capturing = torch.cuda.is_current_stream_capturing()
        if ops.ROUTE_CHECK:
            key = (forward_batch.forward_mode.name, input_ids.shape[0], capturing)
            if key not in self.seen:
                self.seen.add(key)
                logger.info('nv_glm53_dp4tp4 route fired: %s rows=%d bs=%d capturing=%s', key[0], key[1],
                            forward_batch.batch_size, key[2])
        comm.set_phase(f'target {forward_batch.forward_mode.name}')
        for mod in self.fused:      # the wrappers run their operator only inside this loop
            mod.aa_active = True
        try:
            return self._forward(input_ids, positions, forward_batch)
        finally:
            for mod in self.fused:
                mod.aa_active = False
            comm.set_phase(None)

    def _forward(self, input_ids, positions, forward_batch):
        lm = self.lm
        # per-forward planning and CUDA-graph re-arms, once per (captured) forward, before layer 0
        fwd = SimpleNamespace(positions=positions, forward_batch=forward_batch, device=positions.device)
        hangtrace.bump(hangtrace.FWD_BEGIN)
        for prologue in self.prologue:
            prologue(fwd)
        from ...ops.adapters import layer_batch
        layers = layer_batch(fwd) if self.layer_run else None
        if layers is not None and ops.ROUTE_CHECK and ('layers', layers.B) not in self.seen:
            self.seen.add(('layers', layers.B))
            logger.info('nv_glm53_dp4tp4 layer operators run layers %d..%d: bs=%d rows=%d', min(self.layer_run),
                        max(self.layer_run), layers.B, layers.M)
        # DeepseekV2ForCausalLM.forward (0.5.23: prefill CP lives in the eager runner), no aux hidden states
        m = lm.model
        with _sgl.get_attn_tp_context().maybe_input_scattered(forward_batch):
            if 'forward' in vars(m):
                # a runner has taken DeepseekV2Model.forward for this call: the breakable prefill CUDA graph's replay
                # (prefill_cuda_graph_runner._execute_body_capture), whose captured body is SGLang's own loop
                hidden_states = m(input_ids, positions, forward_batch)
            else:
                hidden_states = self._model(input_ids, positions, forward_batch, layers)
        out = lm.logits_processor(input_ids, hidden_states, lm.lm_head, forward_batch, None)
        hangtrace.bump(hangtrace.FWD_END)
        return out

    def _model(self, input_ids, positions, forward_batch, layers=None):
        """DeepseekV2Model.forward (SGLang 0.5.23) on the first and last PP rank, without TBO, llama-4 scaling or aux
        capture; ``layers`` (the PagedBatch) when the layer operators run this forward.

        0.5.23 keeps the residual in ``forward_batch.residual_stream`` (sglang/srt/layers/layer_boundary): a layer
        takes and returns only the hidden states (a pending contribution the next stage's prepare completes), the
        stack ends with residual_batch.complete_output + final_norm. The first layer operator's input seam is SGLang's
        own: layer i's attn_boundary.prepare (it completes the previous layer's output, adds it into the residual and
        runs layer i's input_layernorm) and the residual it wrote; from there the operators hand (pre, residual) to
        each other, the last one runs the model's final norm, and the stream is released."""
        m = self.lm.model
        hidden_states = m.embed_tokens(input_ids)
        _rb.start(forward_batch)
        index_topk_share = _sgl.IndexTopKShareState(forward_batch, None)
        zero_allocator = _sgl.BumpAllocator(buffer_size=(m.end_layer - m.start_layer) * 2, dtype=torch.float32,
                                            device=positions.device)
        recorder = _sgl.get_global_expert_distribution_recorder()
        piecewise = _sgl.check_cuda_graph_backend(_sgl.Phase.PREFILL, _sgl.Backend.TC_PIECEWISE)
        seam = None                 # (pre, residual) handed from a layer operator to the next
        try:
            for i in range(m.start_layer, m.end_layer):
                run = self.layer_run.get(i) if layers is not None else None
                if run is not None:
                    if seam is None:    # the first layer operator: SGLang's input seam of layer i
                        layer = m.layers[i]
                        pre = layer.attn_boundary.prepare(hidden_states, forward_batch,
                                                          quant_format=layer._resolve_gfx95_quant_format())
                        seam = (pre, _rb.written_residual(forward_batch))
                    hangtrace.bump(2 * i)
                    with recorder.with_current_layer(i):
                        pre, residual, topk_indices = run(*seam, layers, index_topk_share.topk_indices)
                    hangtrace.bump(2 * i + 1)
                    seam = (pre, residual)
                    index_topk_share.update(topk_indices)
                    continue
                assert seam is None, f'layer {i}: no layer operator after one ran'
                # NOTE (SGLang's): torch dynamo does not support a graph break in a context manager
                ctx = _sgl.nullcontext() if piecewise else recorder.with_current_layer(i)
                hangtrace.bump(2 * i)
                with ctx:
                    hidden_states, topk_indices = m.layers[i](
                        positions, hidden_states, forward_batch, zero_allocator, None, None,
                        prev_topk_indices=index_topk_share.topk_indices, captured_last_layer_outputs=None,
                        next_full_attention_layer_id=m.next_full_attention_layer_id.get(i))
                    index_topk_share.update(topk_indices)
                hangtrace.bump(2 * i + 1)
        except BaseException:
            _rb.clear(forward_batch)
            raise
        if seam is not None:        # layer 77's operator ran the final norm as its next layer's seam
            _rb.clear(forward_batch)
            return seam[0]
        hidden_states = _rb.complete_output(hidden_states, forward_batch)
        if not forward_batch.forward_mode.is_idle():
            hidden_states = _rb.final_norm(hidden_states, forward_batch, m.norm)
        return hidden_states


def check_shape(lm):
    """Whether the route may run on this rank's model: what _model assumes of SGLang's (one PP stage holding all 78
    layers, no prefill CP, no aux-hidden capture, no llama-4 scaling, no gfx95 GEMM-output allocator) and the
    DP4 TP4 layout of config.py. Returns the reason it may not, or None."""
    m = lm.model
    if not (lm.pp_group.is_first_rank and lm.pp_group.is_last_rank):
        return 'pipeline parallel'
    if m.start_layer != 0 or m.end_layer != config.LAYERS:
        return f'layers {m.start_layer}..{m.end_layer}'
    if getattr(m, 'dsa_enable_prefill_cp', False) or getattr(m, 'mla_enable_prefill_cp', False):
        return 'prefill context parallel'
    if m.layers_to_capture or lm.capture_aux_hidden_states:
        return 'aux hidden-state capture (EAGLE3 / DFlash)'
    if m.llama_4_scaling_config is not None:
        return 'llama-4 scaling'
    if getattr(m, 'gemm_output_zero_allocator_size', 0):
        return 'gfx95 GEMM-output allocator'
    return config.check_parallel(config.parallel_layout())


class DraftRoute:
    """The draft's operators on the NextN layer. ``lm`` is the GlmMoeDsaForCausalLMNextN (SGLang's
    DeepseekV3ForCausalLMNextN), ``runner`` the draft ModelRunner (its pools; None without the warmup hook).

    mtp_attn / mtp_moe are armed around SGLang's NextN forward; mtp_extend / mtp_chain (ops/draft.py DraftOps) take
    the whole DeepseekModelNextN.forward in the CUDA-graph draft forwards they serve, SGLang's for every other."""

    WHOLE = ('mtp_extend', 'mtp_chain')

    def __init__(self, lm, policy, runner=None):
        self.lm = lm
        bound, self.prologue = {}, []
        for role in DRAFT_ROLES:
            if role in self.WHOLE:
                continue
            names, prologue = ops.bind(lm.model, policy, role, SimpleNamespace(runner=runner))
            bound.update(names)
            self.prologue += prologue
        self.whole = None
        whole = {role: plan(role, policy)[0] for role in self.WHOLE if plan(role, policy)}
        if whole and runner is not None:
            from ...ops.draft import DraftOps
            self.whole = DraftOps(lm.model, runner, {role: load(name) for role, name in whole.items()})
            bound.update({name: [config.MTP_LAYER] for name in whole.values()})
            m, orig = lm.model, lm.model.forward
            route = self

            def forward(input_ids, positions, forward_batch, input_embeds=None):
                if input_embeds is None and route.active:
                    out = route.whole.forward(input_ids, positions, forward_batch)
                    if out is not None:
                        return out
                return route.whole.sglang_forward(orig, input_ids, positions, forward_batch, input_embeds)

            m.forward = forward
        elif whole:
            logger.warning('nv_glm53_dp4tp4 draft: no draft model runner at bind, %s stay SGLang\'s', sorted(whole))
        self.active = False
        self.bound = bound
        self.fused = ops.bound_modules(lm.model)
        logger.info('nv_glm53_dp4tp4 draft: SGLang\'s NextN forward (operators bound: %s)',
                    {k: len(v) for k, v in bound.items()} or 'none')

    def arm(self, forward_batch, on):
        comm.set_phase(f'draft {forward_batch.forward_mode.name}' if on else None)
        self.active = on
        if on:
            fwd = SimpleNamespace(positions=forward_batch.positions, forward_batch=forward_batch,
                                  device=forward_batch.input_ids.device)
            for prologue in self.prologue:
                prologue(fwd)
        for mod in self.fused:
            mod.aa_active = on
