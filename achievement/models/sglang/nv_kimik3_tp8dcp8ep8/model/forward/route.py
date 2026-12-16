"""The target's route: our own forward for every forward of the target, in front of SGLang's.

``TargetRoute.forward`` serves every forward mode the target runs -- EXTEND (prefill and chunked prefill, multimodal
included), DECODE, TARGET_VERIFY (the DSPARK verify's 8 rows per request), IDLE -- on one PP stage holding all 93
layers (route.check_shape, decided at bind). What it runs is SGLang's forward written out
(sglang/srt/models/kimi_k3.py), in the version this process runs (compat.V0523):

SGLang 0.5.23 (``_forward_0523``)
  KimiK3ForConditionalGeneration.forward
      general_mm_embed_routine, SGLang's own: its call into the language model is taken by ``_Embeds``
  KimiK3LinearForCausalLM.forward -> KimiK3LinearModel.forward (first and last PP rank)
      the residual stream started on the batch (layer_boundary ``residual_batch.start``), the attention-residual
      bank opened on ``model.attn_bank`` (block 12), the DSPARK aux capture as a packed buffer
      (AuxHiddenStatePacker, PP size 1) taken after each captured layer (``_dspark_capture_stream``: the bank path),
      the 93 ``KimiK3DecoderLayer(positions, hidden_states, forward_batch, zero_allocator)`` calls (each layer's
      stage boundaries read / write the stream and the bank), ``residual_batch.final_norm`` through the model's
      ``_final_read`` (the output-side bank aggregation + norm), the bank closed
  the logits processor (input_ids None, as the multimodal wrapper calls it)
  Deltas from 0.5.19: no residual / attn_res / SP-shard arguments between layers (the stream and the bank live on
  forward_batch.residual_stream and model.attn_bank), no extend padded-row trim of out_cache_loc in the model, the
  aux hidden states packed into one buffer, the SP-MoE carry is the layers' own (not used at TP8 without an a2a
  backend).

SGLang 0.5.19 (``_forward_0519``)
  general_mm_embed_routine; the extend padded-row trim of out_cache_loc (mlp-sync padding), the attention-residual
  stream (AttnResidual), 93 ``KimiK3DecoderLayer`` calls carrying (hidden_states, residual, sp_sharded), the DSPARK
  aux-hidden capture (a list), the output aggregation + norm; the logits processor.

Layer i is SGLang's KimiK3DecoderLayer called exactly as SGLang's loop calls it; an operator bound to the layer or to
one of its modules (ops.bind, ops/registry.py roles) runs in its place only inside this loop (its adapter sees the
forward_batch and declines the modes it does not serve). With no operator bound the route is SGLang's forward, the
same kernels in the same order (token-identical to stock: scripts/k3/check.sh, docs/RESULTS.md 5.1).
"""
from __future__ import annotations

import logging

import torch

from sglang.srt.environ import envs
from sglang.srt.eplb.expert_distribution import get_global_expert_distribution_recorder
from sglang.srt.managers.mm_utils import general_mm_embed_routine
from sglang.srt.managers.schedule_batch import Modality
from sglang.srt.models import kimi_k3 as _sgl
from sglang.srt.utils import BumpAllocator

from ... import config, ops
from ...compat import V0523
from ...ops import adapters
from ...ops.adapters import FORWARD

if V0523:
    from sglang.srt.layers.layer_boundary.residual import batch as _rb
else:
    from sglang.srt.layers.attn_residual import AttnResidual
from ...ops.registry import ROLES

logger = logging.getLogger(__name__)


class _Embeds:
    """Stands in for the language model in SGLang's general_mm_embed_routine: the routine does its embedding (and
    its multimodal bookkeeping on the forward batch) as it would, and its final ``language_model(...)`` call only
    records what it would have passed."""

    def __init__(self, lm):
        self.lm, self.pp_group = lm, lm.pp_group
        self.input_embeds = self.kwargs = None

    def get_input_embeddings(self):
        return self.lm.get_input_embeddings()

    def __call__(self, input_ids=None, forward_batch=None, input_embeds=None, **kwargs):
        self.input_embeds, self.kwargs = input_embeds, kwargs


class TargetRoute:
    """The operators bound to the target's loaded modules (collective: every rank in the same order), and the forward
    that runs them. ``top``: the KimiK3ForConditionalGeneration, ``lm``: its language_model (SGLang's
    KimiK3LinearForCausalLM)."""

    def __init__(self, top, lm, policy):
        self.top, self.lm = top, lm
        m = lm.model
        bound, self.prologue = {}, []
        for role in ROLES:          # each bind() wraps SGLang modules in place and returns its prologues
            names, prologue = ops.bind(m, policy, role)
            bound.update(names)
            self.prologue += prologue
        self.bound = bound
        self.fused = ops.bound_modules(m)
        from ...ops.debug import capture
        self.capture = capture.install(m)     # K3_CAPTURE_DIR: record one verify forward (k3dcpep* tasks)
        adapters.CURRENT.bank = getattr(m, 'attn_bank', None)    # 0.5.23: the bank the whole-layer operators read
        self._forward = self._forward_0523 if V0523 else self._forward_0519
        self.seen = set()           # (mode, rows, capturing) already logged under K3_ROUTE_CHECK
        logger.info('nv_kimik3_tp8dcp8ep8 target: route on for every forward mode (operators bound: %s)',
                    {k: len(v) for k, v in bound.items()} or 'none, SGLang layers')

    def forward(self, input_ids, positions, forward_batch):
        """The model's forward (SGLang's return value: the logits processor's output)."""
        if ops.ROUTE_CHECK:
            rows = -1 if input_ids is None else input_ids.shape[0]
            key = (forward_batch.forward_mode.name, rows, torch.cuda.is_current_stream_capturing())
            if key not in self.seen:
                self.seen.add(key)
                logger.info('nv_kimik3_tp8dcp8ep8 route fired: %s rows=%d bs=%d capturing=%s mm=%s', key[0], key[1],
                            forward_batch.batch_size, key[2], forward_batch.contains_mm_inputs())
        FORWARD[0] += 1             # the adapters' per-forward caches (MLA: the batch's metadata) key on it
        adapters.CURRENT.fb = forward_batch     # 0.5.23 calls the MoE / dense MLP without the forward batch
        for mod in self.fused:      # the wrappers run their operator only inside this loop
            mod.aa_active = True
        cap = self.capture
        if cap is not None:
            cap.begin(forward_batch)
        try:
            out = self._forward(input_ids, positions, forward_batch)
        finally:
            for mod in self.fused:
                mod.aa_active = False
            adapters.CURRENT.fb = None
        if cap is not None:
            cap.end(forward_batch)
        return out

    def _embed(self, input_ids, positions, forward_batch):
        """CUDA-graph re-arms, then KimiK3ForConditionalGeneration.forward: SGLang's embedding routine, its
        language-model call taken. Returns the input embeddings."""
        for prologue in self.prologue:  # CUDA-graph re-arms, once per captured forward, before layer 0
            prologue(positions.device)
        embeds = _Embeds(self.lm)
        general_mm_embed_routine(input_ids=input_ids, forward_batch=forward_batch, language_model=embeds,
                                 data_embedding_funcs={Modality.IMAGE: self.top.get_image_feature},
                                 positions=positions, pp_proxy_tensors=None)
        assert set(embeds.kwargs) <= {'positions', 'pp_proxy_tensors'}, sorted(embeds.kwargs)
        return embeds.input_embeds

    def _forward_0523(self, input_ids, positions, forward_batch):
        """SGLang 0.5.23: KimiK3LinearForCausalLM.forward -> KimiK3LinearModel.forward, one PP stage, with the
        attention-residual bank (check_shape)."""
        lm = self.lm
        m = lm.model
        hidden_states = self._embed(input_ids, positions, forward_batch)

        # KimiK3LinearModel.forward, first and last PP rank (inputs_embeds given: the multimodal wrapper's call)
        _rb.start(forward_batch)
        zero_allocator = BumpAllocator(buffer_size=(m.end_layer - m.start_layer) * 2, dtype=torch.float32,
                                       device=hidden_states.device)
        m.attn_bank.open(hidden_states, _sgl._cdiv(m.end_layer, m.config.attn_res_block_size), None)
        packs_aux = m.packs_aux_hidden_states
        aux_hidden_states = (_sgl.AuxHiddenStatePacker.for_batch(forward_batch, len(m.dspark_layers_to_capture))
                             if packs_aux else _sgl.AuxHiddenStateList())
        captures = m.dspark_layers_to_capture or ()
        # the bank path captures after the layer (captures_at_input is False: the bank is not None)
        recorder = get_global_expert_distribution_recorder()
        cap = self.capture
        for i in range(m.start_layer, m.end_layer):
            layer = m.layers[i]
            if cap is not None:
                cap.layer = i
                cap.layer_in(hidden_states, m.attn_bank.current)
            with recorder.with_current_layer(i):
                hidden_states = layer(positions=positions, hidden_states=hidden_states, forward_batch=forward_batch,
                                      zero_allocator=zero_allocator, capture_gathered=None)
            if cap is not None:
                cap.layer_out(hidden_states)
            if i in captures:       # i + 1 < end_layer or the last PP rank: always, one stage
                aux_hidden_states.append(m._dspark_capture_stream(i, hidden_states, forward_batch))

        hidden_states = _rb.final_norm(hidden_states, forward_batch, m._final_read, capture=None, skip_empty=True)
        m.attn_bank.close()
        if packs_aux:
            aux_hidden_states = aux_hidden_states.finalize()
        elif m.dspark_layers_to_capture is None:
            aux_hidden_states = None

        # KimiK3LinearForCausalLM.forward
        aux = aux_hidden_states if lm.capture_aux_hidden_states else None
        return lm.logits_processor(None, hidden_states, lm.lm_head, forward_batch, aux)

    def _forward_0519(self, input_ids, positions, forward_batch):
        """SGLang 0.5.19."""
        lm = self.lm
        m = lm.model
        hidden_states = self._embed(input_ids, positions, forward_batch)
        residual = None

        # KimiK3LinearModel.forward, first and last PP rank
        # mlp-sync pads extend batches to a multiple of attn_tp_size; attention runs on the real rows only, so the
        # KV write locations must match the trimmed length (positions and hidden_states keep the padded length)
        if (m._trim_padded_attn and forward_batch.forward_mode.is_extend()
                and forward_batch.out_cache_loc is not None and forward_batch.extend_seq_lens_cpu is not None):
            num_real = int(sum(forward_batch.extend_seq_lens_cpu))
            if forward_batch.out_cache_loc.shape[0] > num_real:
                forward_batch.out_cache_loc = forward_batch.out_cache_loc[:num_real]

        zero_allocator = BumpAllocator(buffer_size=(m.end_layer - m.start_layer) * 2, dtype=torch.float32,
                                       device=hidden_states.device)
        attn_res = AttnResidual(hidden_states, _sgl._cdiv(m.end_layer, m.config.attn_res_block_size),
                                block_residual=residual)
        residual = None
        sp_attn_res = (envs.SGLANG_K3_SP_ATTN_RES.get() and m.dspark_layers_to_capture is None
                       and _sgl.k3_sp_collective.enabled())
        sp_sharded = False
        aux_hidden_states = []
        recorder = get_global_expert_distribution_recorder()
        cap = self.capture
        for i in range(m.start_layer, m.end_layer):
            layer = m.layers[i]
            if cap is not None:
                cap.layer = i
                cap.layer_in(hidden_states, attn_res)
            if sp_sharded and not layer._sp_moe:
                hidden_states = _sgl._sp_all_gather_rows(hidden_states)
                sp_sharded = False
            with recorder.with_current_layer(i):
                hidden_states, residual, sp_sharded = layer(
                    positions=positions, hidden_states=hidden_states, forward_batch=forward_batch,
                    residual=residual, attn_res=attn_res, zero_allocator=zero_allocator,
                    input_sharded=sp_sharded, keep_sharded=sp_attn_res)
            if cap is not None:
                cap.layer_out(hidden_states)
            if m.dspark_layers_to_capture is not None and i in m.dspark_layers_to_capture:
                aux_hidden_states.append(m._dspark_capture_stream(i, hidden_states, residual, attn_res))

        # the output-side aggregation, folding the delayed add, with the final norm (none for an empty batch)
        if hidden_states.shape[0] != 0:
            if sp_sharded:
                rows = _sgl._sp_local_rows(hidden_states)
                fused = attn_res.forward_sp_all_gather(hidden_states, residual, m.output_attn_res_proj,
                                                       m.output_attn_res_norm, m.norm, rows=rows)
                if fused is not None:
                    hidden_states, _ = fused
                else:
                    hidden_states, _ = attn_res.forward(hidden_states, residual, m.output_attn_res_proj,
                                                        m.output_attn_res_norm, m.norm, rows=rows)
                    hidden_states = _sgl._sp_all_gather_rows(hidden_states)
            else:
                hidden_states, _ = attn_res.forward(hidden_states, residual, m.output_attn_res_proj,
                                                    m.output_attn_res_norm, m.norm)

        # KimiK3LinearForCausalLM.forward
        aux = aux_hidden_states if lm.capture_aux_hidden_states else None
        return lm.logits_processor(None, hidden_states, lm.lm_head, forward_batch, aux)


def check_shape(lm):
    """Whether the route may run on this rank's model: what _forward assumes of SGLang's (one PP stage holding all
    93 layers, the attention-residual stream, an output-side aggregation). Returns the reason it may not, or None."""
    m = lm.model
    if not (lm.pp_group.is_first_rank and lm.pp_group.is_last_rank):
        return 'pipeline parallel'
    if m.start_layer != 0 or m.end_layer != config.LAYERS:
        return f'layers {m.start_layer}..{m.end_layer}'
    if m.config.attn_res_block_size != config.ATTN_RES_BLOCK or not hasattr(m, 'output_attn_res_proj'):
        return 'no attention-residual stream'
    if V0523:
        if getattr(m, 'attn_bank', None) is None or getattr(m, '_final_read', None) is None:
            return 'no attention-residual bank'
        if m.carries_bank_slices:
            return 'SGLANG_K3_SP_ATTN_RES bank slices'
    return None
