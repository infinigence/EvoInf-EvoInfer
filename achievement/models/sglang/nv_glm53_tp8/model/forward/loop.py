"""The batch-1 route of the two model classes (model/glm_dsa.py binds one of each, collectively, before graph capture).

Target (``TargetRoute``): a TARGET_VERIFY (or plain DECODE) forward at batch 1 with M in 1..9 runs ``verify_forward``,
our own layer loop: embedding, the 78 layers, the final norm, SGLang's logits processor. Every layer is SGLang's
``DeepseekV2DecoderLayer`` called exactly as ``DeepseekV2Model.forward`` calls it until an operator is bound to it
(ops/: attn_full / attn_full_1m, attn_noidx, the whole-layer noidx_layer / idx_layer; common/: moe_nvfp4, ffn_fp8).
Prefill / extend, bs > 1 and anything route.batch1 does not admit: None, the model runs SGLang's forward.

Draft (``DraftRoute``): DRAFT_EXTEND_V2 with M = k + 1 <= 6 runs mtp_draft, a DECODE draft step handed the shared
top-k runs mtp_chain (ops/draft.py); they reuse the operator's selection through SGLang's own index share
(index_share_for_mtp_iteration), published in SGLang's format.

Both address the caches by position (slot = layout.BASE + position): the identity allocator must be installed
(hooks.py, GLM53_KV_ROUTE=identity).
"""
from __future__ import annotations

import logging

import torch

from sglang.srt.layers.attention.index_topk_share import IndexTopKShareState
from sglang.srt.utils import BumpAllocator

from ... import config
from ...mem import layout
from . import route
from ...compat import RESIDUAL_STREAM, get_attn_tp_context, rb as _rb

logger = logging.getLogger(__name__)


class TargetRoute:
    """The operators bound to the target's loaded modules (collective: every rank in the same order), and the layer
    loop that runs them. ``lm``: the GlmMoeDsaForCausalLM, ``pool``: its KV pool, ``context_len``: the served context."""

    def __init__(self, lm, policy, pool, context_len):
        self.lm, self.rows = lm, config.NVFP4_ROWS
        self.layer_ops = None          # ops/layer.py: noidx_layer over the shared layers, when bound
        self.idx_ops = None            # ops/idx_layer.py: idx_layer over the full-indexer MoE layers, when bound
        m = lm.model
        # operators, lowest risk first; each bind() wraps SGLang modules in place and returns its prologues
        from ...ops import ffn as _ffn, moe as _moe
        from ...ops import attn as _attn
        bound, self.prologue, self.fused = {}, [], []
        for binder in (_ffn.bind, _moe.bind):
            names, prologue = binder(m, policy)
            bound.update(names)
            self.prologue += prologue
        # the attention operators address the caches by position over [BASE, BASE + capacity): the served context
        # rounded up to a page, plus one page for the speculative rows past it, within the pool, up to the operators'
        # plans (layout.op_capacity; ``short``: attn_full_1m on the indexed layers, two graph sets, route.SHORT)
        capacity, short = layout.op_capacity(layout.active_capacity(context_len, pool.kv_buffer[0].shape[0]),
                                              policy.attn_full_1m)
        route.set_limit(capacity)
        names, prologue = _attn.bind(m, policy, pool, capacity, short)
        bound.update(names)
        self.prologue += prologue
        self.capacity = capacity
        # the shared layers' whole iterations (collective prepare); our loop calls them in place of SGLang's layers
        from ...ops import layer as _layer
        names, self.layer_ops = _layer.bind(m, policy, pool, capacity, short)
        bound.update(names)
        # the full-indexer MoE layers' whole iterations (collective prepare), handing their pair to noidx_layer; with
        # ``short`` the same two indexer plans as attn_full_1m (its rank-sliced one past 128k), else its contiguous one
        from ...ops import idx_layer as _idx
        names, self.idx_ops = _idx.bind(m, policy, pool, self.layer_ops, capacity, short)
        bound.update(names)
        self.bound = bound
        self.fused = [mod for mod in m.modules() if hasattr(mod, 'active') and hasattr(mod, 'module')]
        logger.info('nv_glm53_tp8 target: batch-1 route on for M in %s (operators bound: %s)', self.rows,
                    {k: len(v) for k, v in bound.items()} or 'none, SGLang layers')

    def forward(self, input_ids, positions, forward_batch):
        """The model's forward when this route serves it, else None."""
        if not route.batch1(forward_batch, self.rows, input_ids.shape[0]):
            return None
        return self.verify_forward(input_ids, positions, forward_batch)

    def verify_forward(self, input_ids, positions, forward_batch, logits=True):
        """DeepseekV2Model.forward for the shape the route admits (first and last PP rank, no TBO, no CP, no aux
        capture), followed by DeepseekV2ForCausalLM's logits processing. Layer i is SGLang's layer until an operator
        is bound to it. ``logits=False``: the final-normed hidden states instead (what the logits processor would
        store under FULL capture), for spec_round.py's greedy round, which takes its argmax without the logits."""
        m = self.lm.model
        for mod in self.fused:          # the wrappers run their operator only inside this loop
            mod.active = True
        try:
            return self._verify_forward(m, input_ids, positions, forward_batch, logits)
        finally:
            for mod in self.fused:
                mod.active = False

    def _verify_forward(self, m, input_ids, positions, forward_batch, logits=True):
        with get_attn_tp_context().maybe_input_scattered(forward_batch):
            for prologue in self.prologue:   # CUDA-graph re-arms, once per captured forward, before layer 0
                prologue(input_ids.device)
            hidden = m.embed_tokens(input_ids)
            if RESIDUAL_STREAM:
                # SGLang 0.5.23: the residual lives in forward_batch.residual_stream (layers/layer_boundary); a layer
                # takes and returns the hidden states only (a pending contribution the next stage's prepare
                # completes). Our (hidden, residual) pair below is only ever a fused layer's (pre, residual); for
                # SGLang's layers ``residual`` is a placeholder and the stream holds the truth.
                _rb.start(forward_batch)
            try:
                hidden = self._layers(m, hidden, positions, forward_batch)
            except BaseException:
                if RESIDUAL_STREAM:
                    _rb.clear(forward_batch)
                raise
        if not logits:
            return hidden
        return self.lm.logits_processor(input_ids, hidden, self.lm.lm_head, forward_batch, None)

    def _layers(self, m, hidden, positions, forward_batch):
        """The 78 layers and the final norm: DeepseekV2Model.forward's loop with the fused layers in place."""
        residual = None
        share = IndexTopKShareState(forward_batch, None)
        zero = BumpAllocator(buffer_size=config.LAYERS * 2, dtype=torch.float32, device=hidden.device)
        gz = getattr(m, 'gemm_output_zero_allocator_size', 0)
        gemm_zero = (BumpAllocator(buffer_size=gz, dtype=torch.float32, device=hidden.device) if gz > 0 else None)
        ops, idx = self.layer_ops, self.idx_ops
        M = positions.shape[0]
        whole = ops is not None and M in ops.rows
        idx_whole = whole and idx is not None and M in idx.rows
        seamed = False      # (hidden, residual) are already layer i's (pre, residual): a fused layer ran its seam
        for i, layer in enumerate(m.layers):
            if idx_whole and idx.fused[i]:
                # [layer, fused] the full-indexer MoE layer's whole iteration, ending with layer i + 1's input seam
                if not seamed:
                    hidden, residual = ops.seam_input(i, hidden, residual, forward_batch)
                check = (lambda p, r, i=i, layer=layer: self._old_idx_layer(
                    m, i, layer, p, r, positions, forward_batch, share, zero, gemm_zero))
                hidden, residual, topk = idx.run(i, hidden, residual, positions, forward_batch, check)
                share.update(topk)
                seamed = True
                continue
            if whole and ops.fused[i] and share.topk_indices is not None:
                # [layer, fused] the shared layer's whole iteration, ending with layer i + 1's input seam
                if not seamed:
                    hidden, residual = ops.seam_input(i, hidden, residual, forward_batch)
                check = (lambda p, r, i=i, layer=layer: self._old_idx_layer(
                    m, i, layer, p, r, positions, forward_batch, share, zero, gemm_zero))
                hidden, residual = ops.run(i, hidden, residual, positions, share.topk_indices, forward_batch,
                                           check)
                seamed = True
                continue
            if seamed:      # SGLang's layer after a fused one: its input seam passes the pair through
                ops.hand_over(i, residual)
                seamed = False
            hidden, residual, topk = ops_call_layer(layer, m, i, positions, hidden, forward_batch, residual, zero,
                                                    gemm_zero, share.topk_indices)
            share.update(topk)
        assert not seamed, 'the last layer is SGLang\'s: no fused layer may end the stack'
        if RESIDUAL_STREAM:
            hidden = _rb.complete_output(hidden, forward_batch)
            return _rb.final_norm(hidden, forward_batch, m.norm)
        hidden, _ = m.norm(hidden, residual)
        return hidden

    def _old_idx_layer(self, m, i, layer, pre, residual, positions, forward_batch, share, zero, gemm_zero):
        """Layer i as the loop runs it without idx_layer / noidx_layer (SGLang's decoder layer, attn_full / attn_full_1m
        or attn_noidx, and moe_nvfp4 bound), from its input seam's (pre, residual) to layer i + 1's -- the reference of
        GLM53_IDX_LAYER_CHECK and GLM53_NOIDX_LAYER_CHECK."""
        ops = self.layer_ops
        ops.hand_over(i, residual)
        hidden, residual, topk = ops_call_layer(layer, m, i, positions, pre, forward_batch, residual, zero, gemm_zero,
                                                share.topk_indices)
        pre_next, residual_next = ops.seam_input(i + 1, hidden, residual, forward_batch)
        return pre_next, residual_next, topk


def ops_call_layer(layer, m, i, positions, hidden, forward_batch, residual, zero, gemm_zero, prev_topk):
    """SGLang's decoder layer i as DeepseekV2Model.forward calls it -> (hidden, residual, topk). 0.5.19 passes and
    returns the residual; 0.5.23 keeps it in forward_batch.residual_stream (``residual`` passes through as None)."""
    nxt = m.next_full_attention_layer_id.get(i)
    if RESIDUAL_STREAM:
        hidden, topk = layer(positions, hidden, forward_batch, zero, gemm_zero, None, prev_topk_indices=prev_topk,
                             captured_last_layer_outputs=None, next_full_attention_layer_id=nxt)
        return hidden, None, topk
    return layer(positions, hidden, forward_batch, residual, zero, gemm_zero, None, prev_topk_indices=prev_topk,
                 captured_last_layer_outputs=None, next_full_attention_layer_id=nxt)


class DraftRoute:
    """mtp_draft / mtp_chain bound to the NextN model's loaded modules (collective). ``lm``: the
    GlmMoeDsaForCausalLMNextN."""

    def __init__(self, lm, policy, pool, context_len):
        self.lm = lm
        capacity, short = layout.op_capacity(layout.active_capacity(context_len, pool.kv_buffer[0].shape[0]),
                                             policy.attn_full_1m)
        route.set_limit(capacity)
        from ...ops.draft import DraftStep
        share = bool(getattr(lm.config, 'index_share_for_mtp_iteration', False))
        # short: the target binds attn_full_1m (two indexer plans); mtp_draft's indexer follows the same mode
        self.step = DraftStep(lm.model, pool, capacity, policy, share,
                              short if policy.draft_sliced else None)
        self.bound = self.step.bound
        self.rows = tuple(sorted(self.step.step_rows | self.step.chain_rows))

    def forward(self, input_ids, positions, forward_batch):
        """The model's forward when this route serves it, else None."""
        M, mode, step = input_ids.shape[0], forward_batch.forward_mode, self.step
        if mode.is_draft_extend_v2() and M in step.step_rows and route.batch1(forward_batch, step.step_rows, M):
            return self.draft_forward(input_ids, positions, forward_batch)
        carried = forward_batch.reuse_dsa_topk_indices and forward_batch.spec_info.dsa_topk_indices is not None
        if mode.is_decode() and carried and M in step.chain_rows and route.batch1(forward_batch, step.chain_rows, M):
            return self.chain_forward(input_ids, positions, forward_batch)
        return None

    def draft_forward(self, input_ids, positions, forward_batch):
        """SGLang's draft extend as one operator call, then SGLang's logits. The operator's selection (positions,
        -1 padded) is published where SGLang's NextN forward would publish its own top-k (IndexTopKShareState.
        publish): as physical slots, BASE + position, so the following draft decodes reuse it unchanged."""
        hidden, selection = self.step.run(input_ids, positions, forward_batch.spec_info.hidden_states, forward_batch)
        share = IndexTopKShareState.from_mtp_carry(forward_batch)
        if share.should_publish:
            share.update(torch.where(selection >= 0, selection + layout.BASE, selection))
            share.publish()
        return self.lm.logits_processor(input_ids, hidden, self.lm.lm_head, forward_batch)

    def chain_forward(self, input_ids, positions, forward_batch):
        """A draft decode under the index share as one mtp_chain call: the carried selection (SGLang's physical
        slots) handed back as positions. The carry itself is left as SGLang keeps it (mtp_iteration drops it at the
        end of the round), so nothing is published here."""
        hidden = self.step.run_chain(input_ids, positions, forward_batch.spec_info.hidden_states,
                                     forward_batch.spec_info.dsa_topk_indices, forward_batch)
        return self.lm.logits_processor(input_ids, hidden, self.lm.lm_head, forward_batch)
