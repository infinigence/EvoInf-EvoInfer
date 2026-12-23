"""A whole EAGLE v2 round as one CUDA graph at batch 1 (``GLM53_FUSED_ROUND``, on unless ``0``).

SGLang's round (EAGLEWorkerV2.forward_batch_generation, decode branch) is three graph replays -- the k - 1 draft decodes,
the target verify, the draft extend -- with ~53 eager launches between them (out/prof/r1): greedy accept
(VerifyTreeGreedy), bonus fill, positions, cache locations, the draft extend's row selection and argmax, the next
verify's tree and DSA metadata, the runners' input copies. With every operator bound none of that glue feeds the
operators: they address the caches by position (slot = BASE + position, the identity allocator) and take their
selection as positions, so the whole round is a function of five values carried from the previous round

    L       committed length (the bonus token sits at position L, not yet in the target cache)
    bonus   the bonus token
    d1      the first draft token (the draft extend's argmax at the last accepted row)
    h       the draft hidden at that row
    sel     that row's top-2048 selection (positions, -1 padded) -- the MTP index share's seed

and this module captures it, in SGLang's order, into one graph over static buffers:

    k - 1 draft decodes   mtp_chain(d_i at L + i - 1, carried sel) -> SGLang's draft logits -> argmax -> d_{i+1}
    target verify         the target's forward on [bonus, d1..dk] at L + arange(k + 1) (our layer loop, the runner's
                          own capture ForwardBatch), argmax, sgl_kernel verify_tree_greedy over the topk = 1 chain
                          (SGLang's retrieve arrays, built once), accept_len, bonus', L' = L + accept_len
    draft extend          mtp_draft over the verified rows, logits at row accept_len - 1 only (SGLang's
                          draft_extend_select_index), argmax -> d1', h', sel'

Sampling (temperature > 0) replaces the greedy accept with SGLang's eagle_sample sampling branch, step for step:
softmax(logits / T), top_k_renorm_prob / top_p_renorm_prob when the request sets them, uniform coins (torch.rand,
fresh at every replay: torch's graph-safe generator), tree_speculative_sampling_target_only with zero draft probs
(target-only, SGLang's default) and SGLang's accept thresholds -- then rank 0's (predict, accept_index, accepted)
everywhere, as SGLang broadcasts them from rank 0: here an all-reduce of the rank-0-masked values as fp32 (exact:
token ids < 2^24), because torch.distributed's broadcast is not capturable. The draft side is argmax for both, as
SGLang's topk = 1 draft. One graph per (greedy | sampling x top-k on / off x top-p on / off): five, all sharing one
memory pool, captured at start-up; a round replays exactly one. With attn_full_1m bound each exists twice, once per
indexer plan (route.modes: short below 128k, long past it), and the round picks the mode from the allocator's
high-water mark (route.mode), as the target verify runner does (hooks.py).

and writes L', bonus', d1', h', sel' back over the inputs, so the next round of the same request replays with no
copy at all. What leaves the graph is SGLang's GenerationBatchResult, field for field as run_eagle_verify +
_draft_extend_for_decode build it: next_token_ids (predict, k + 1), accept_lens, new_seq_lens, next_draft_input
(bonus, topk_p = 1, topk_index = d1', hidden h', the DSA seed as physical slots). The scheduler's own work around a
round is unchanged: its KV allocation, the FutureMap resolve before and publish / stash after, the D2H of the result.
The tokens the scheduler reads asynchronously (predict, accept_lens) come from one eager clone of a packed buffer, so
the next replay cannot overwrite them under the D2H.

SGLANG_SIMULATE_ACC_LEN (SGLang's acceptance simulation, method match-expected, token mode fixed -- what InferenceX's
reference point simulates) is a sixth graph: the round runs as greedy (drafts, verify, the real accept), then, as
SGLang's generate_simulated_accept_index, the accepted count is forced -- floor(L) or floor(L) + 1 tokens with
probability L - floor(L) (a coin in the graph instead of SGLang's host multinomial; rank 0's everywhere) -- and every
emitted token is 100. Any other simulation method / token mode falls back to SGLang's round.

Served: decode at batch 1, greedy or sampled (no per-request seed), no grammar / logprob / hidden-state return /
penalties / logit bias, not past the operators' capacity. Anything else -- and any
request whose carried state is not this graph's -- goes through SGLang's round unchanged; the first round after a
prefill (or after any SGLang round) loads the five values from SGLang's draft input (5 small copies). Only the
overlap scheduler's spec v2 path calls this.

The FutureMap relay around a round of ours is skipped (``GLM53_ROUND_FUTURE_SKIP``, on unless ``0``): the overlap
scheduler stashes the next draft input into its pool-indexed buffers after the forward (5 index_put) and gathers it
back before the next one (2 gathers), but after one of our rounds that input IS this graph's state buffers, which
nothing but the next replay rewrites. So our stash is held back (``pending``), and the next resolve for the same
request points the draft input at the state buffers -- the values the gather would have produced -- whether this
graph or SGLang's round then serves it (a fallback round reads them before any replay could rewrite them, then
stashes its own, newer input: the held one is dropped). Anything else touching the relay first writes the held stash
for real: a stash or resolve for another request, a mixed batch's tail resolve, a bare bonus-token stash. The
committed length (publish / resolve_seq_lens_cpu) is never skipped: the scheduler sizes the next round's KV on it.
``GLM53_ROUND_FALLBACK_EVERY=n`` (debug) leaves every n-th decode round to SGLang, to exercise that hand-over.

``GLM53_ROUND_EAGER=1`` runs the same body eagerly every round instead of replaying (correctness first, rule of
CLAUDE.md: confirm on an eager run). The bs = 10 paged route needs SGLang's batched forms of the same steps (cache
locations from req_to_token, per-request accept lengths); this one is batch 1 only.
"""
from __future__ import annotations

import contextlib
import logging
import os

import torch

from ... import config
from ...mem import layout
from . import route

logger = logging.getLogger(__name__)

ENABLED = os.environ.get('GLM53_FUSED_ROUND', '1') != '0'
FUTURE_SKIP = os.environ.get('GLM53_ROUND_FUTURE_SKIP', '1') != '0'
LOCAL_ARGMAX = os.environ.get('GLM53_ROUND_LOCAL_ARGMAX', '0') != '0'
FALLBACK_EVERY = int(os.environ.get('GLM53_ROUND_FALLBACK_EVERY', '0'))
EAGER = os.environ.get('GLM53_ROUND_EAGER', '0') != '0'
MARKS = os.environ.get('GLM53_PROFILE_MARKS', '0') != '0'

WORKER = 'sglang.srt.speculative.eagle_worker_v2.EAGLEWorkerV2'
FUTURE = 'sglang.srt.managers.overlap_utils.FutureMap'
SCHEDULER = 'sglang.srt.managers.scheduler.Scheduler'
ROUND = None        # this process's RoundGraph (one per scheduler process), for the FutureMap hooks


def install():
    """Hook EAGLEWorkerV2: build the round graph after its own graphs, run it in front of its decode round."""
    if not ENABLED:
        logger.info('nv_glm53_tp8 round: GLM53_FUSED_ROUND=0, SGLang\'s round')
        return
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType
    HookRegistry.register(f'{WORKER}.init_cuda_graphs', _init_cuda_graphs, HookType.AROUND)
    HookRegistry.register(f'{WORKER}.forward_batch_generation', _forward_batch_generation, HookType.AROUND)
    if FUTURE_SKIP:
        HookRegistry.register(f'{SCHEDULER}._relay_forward_payload', _relay_forward_payload, HookType.AROUND)
        HookRegistry.register(f'{FUTURE}._resolve_spec_extras', _resolve_spec_extras, HookType.AROUND)
        for name in ('stash', 'resolve_mixed_spec_tails', 'stash_bonus_tokens'):
            HookRegistry.register(f'{FUTURE}.{name}', _flush_first, HookType.AROUND)


def _init_cuda_graphs(original, self, *args, **kwargs):
    global ROUND
    out = original(self, *args, **kwargs)
    self.aa_round = ROUND = RoundGraph.build(self)  # collective: every rank, after every SGLang graph
    return out


def _forward_batch_generation(original, self, batch, *args, **kwargs):
    rg = getattr(self, 'aa_round', None)
    if rg is not None:
        why = rg.why_not(self, batch)
        if why is None:
            return rg.run(batch, kwargs.get('on_publish', args[0] if args else None))
        rg.valid = False            # an SGLang round (or a prefill): the carried state is SGLang's again
        rg.count(why)
    return original(self, batch, *args, **kwargs)


# ----------------------------------------------------------------------------- the FutureMap relay, skipped for ours
def _relay_forward_payload(original, self, batch, future_indices, batch_result):
    """Scheduler._relay_forward_payload (the stash after a forward): hold ours instead of writing it."""
    rg = ROUND
    nxt = batch_result.next_draft_input
    if rg is None or nxt is None or nxt.bonus_tokens is not rg.bonus or len(batch.reqs) != 1:
        return original(self, batch, future_indices, batch_result)
    from sglang.srt.managers.overlap_utils import RelayPayload
    slot = batch.reqs[0].kv.req_pool_idx
    if rg.pending is not None and rg.pending[3] != slot:
        rg.flush()                              # another request's held input: written before this one is held
    rg.pending = (self.future_map, future_indices, RelayPayload.from_draft_input(nxt), slot)   # supersedes ours
    return None                                 # (its beam relay is a no-op under speculative decoding)


def _resolve_spec_extras(original, self, batch):
    """FutureMap._resolve_spec_extras (the gather before a forward): the held input, for the held request."""
    rg = ROUND
    held = rg.pending if rg is not None else None
    di = batch.spec_info
    if held is None or di is None or di.future_indices is None:
        return original(self, batch)
    if len(batch.reqs) == 1 and batch.reqs[0].kv.req_pool_idx == held[3]:
        p = held[2]                             # this graph's state buffers
        di.topk_p, di.topk_index, di.bonus_tokens, di.hidden_states = (p.topk_p, p.topk_index, p.bonus_tokens,
                                                                       p.hidden_states)
        di.dsa_topk_indices = p.dsa_topk_indices if di.future_dsa_topk_indices_available else None
        rg.skipped += 1
        return None
    rg.flush()
    return original(self, batch)


def _flush_first(original, self, *args, **kwargs):
    """Any other access to the relay: the held stash first, so whatever follows sees (or overwrites) it in order."""
    if ROUND is not None and not ROUND.flushing:
        ROUND.flush()
    return original(self, *args, **kwargs)


class RoundGraph:

    @classmethod
    def build(cls, worker):
        dw, tw = worker._draft_worker, worker._target_worker
        why = None
        if dw is None:
            why = 'no draft on this rank'
        else:
            target, draft = tw.model_runner.model, dw.draft_runner.model
            k = worker.speculative_num_steps
            troute, droute = getattr(target, 'aa_route', None), getattr(draft, 'aa_route', None)
            step = getattr(droute, 'step', None)
            from sglang.srt.runtime_context import get_spec
            if worker.topk != 1 or worker.speculative_num_draft_tokens != k + 1 or k < 1:
                why = f'eagle-topk {worker.topk}, steps {k}, draft tokens {worker.speculative_num_draft_tokens}'
            elif getattr(worker, 'adaptive_controller', None) is not None or get_spec().speculative_use_rejection_sampling:
                why = 'adaptive speculation / rejection sampling'
            elif troute is None or k + 1 not in troute.rows:
                why = 'the target\'s batch-1 loop is off'
            elif not ({'nvfp4/attn_full', 'nvfp4/attn_full_1m'} & set(troute.bound)
                      and 'nvfp4/attn_noidx' in troute.bound):
                why = 'the target attention operators are not bound (SGLang attention needs its metadata)'
            elif step is None or step.step is None or step.chain is None:
                why = 'mtp_draft and mtp_chain must both be bound'
            elif k + 1 not in step.step_rows or 1 not in step.chain_rows:
                why = f'mtp_draft rows {sorted(step.step_rows)}, mtp_chain rows {sorted(step.chain_rows)}'
            elif tw.model_runner.decode_cuda_graph_runner is None:
                why = 'no target CUDA graph runner'
        if why:
            logger.info('nv_glm53_tp8 round: off (%s)', why)
            return None
        rg = cls(worker)
        rg.capture()
        return rg

    def __init__(self, worker):
        from sglang.srt.layers.logits_processor import LogitsMetadata
        from sglang.srt.model_executor.forward_batch_info import CaptureHiddenMode, ForwardMode
        from sglang.srt.speculative.eagle_utils import (TreeMaskMode, build_tree_kernel_efficient,
                                                        get_draft_recurrent_hidden_state_spec)
        self.worker = worker
        dw, tw = worker._draft_worker, worker._target_worker
        self.dw, self.tw = dw, tw
        self.target, self.draft = tw.model_runner.model, dw.draft_runner.model
        self.troute = self.target.aa_route                          # model.TargetRoute: verify_forward, rows
        self.step = self.draft.aa_route.step                        # DraftStep: .step (mtp_draft), .chain (mtp_chain)
        self.trunner = tw.model_runner.decode_cuda_graph_runner
        self.k = k = worker.speculative_num_steps
        self.N = N = k + 1
        dev = torch.device('cuda', torch.cuda.current_device())
        H, hdtype = get_draft_recurrent_hidden_state_spec(dw.draft_runner)
        assert H == config.HIDDEN, H
        i64, i32 = torch.int64, torch.int32
        # the carried state: read at the top of the round, rewritten at its end
        self.L = torch.zeros(1, dtype=i64, device=dev)
        self.bonus = torch.zeros(1, dtype=i64, device=dev)
        self.d1 = torch.zeros(1, dtype=i64, device=dev)
        self.h = torch.zeros(1, H, dtype=hdtype, device=dev)
        self.sel = torch.full((1, config.INDEX_TOPK), -1, dtype=i32, device=dev)
        self.sel[0, 0] = 0                                          # warm-up / capture: position 0 only
        # outputs and scratch
        self.slots = torch.full((1, config.INDEX_TOPK), -1, dtype=i32, device=dev)   # sel' as SGLang's DSA seed
        self.pack = torch.zeros(N + 2, dtype=i64, device=dev)       # predict[N] | accept_len | L'
        self.predict = torch.zeros(N, dtype=i32, device=dev)
        self.accept_index = torch.full((1, N), -1, dtype=i32, device=dev)
        self.ncorrect = torch.zeros(1, dtype=i32, device=dev)
        self.L_new = torch.zeros(1, dtype=i64, device=dev)
        self.dids = torch.zeros(N, dtype=i64, device=dev)
        self.offsets = torch.arange(N, dtype=i64, device=dev)
        self.topk_p = torch.ones(1, 1, dtype=torch.float32, device=dev)
        # sampling: the request's parameters per verify row (SGLang repeat_interleaves them over the k + 1 rows), the
        # target-only kernel's zero draft probs, and the rank-0 pack (2N + 1 values, padded to 16 bytes)
        from sglang.srt.runtime_context import get_spec
        f32 = torch.float32
        self.temperature = torch.ones(1, 1, dtype=f32, device=dev)
        self.top_k_rows = torch.full((N,), 50, dtype=i32, device=dev)
        self.top_p_rows = torch.full((N,), 0.9, dtype=f32, device=dev)
        self.zero_draft_probs = torch.zeros(1, N, config.VOCAB, dtype=f32, device=dev)
        self.rank_pack = torch.zeros(-(-(2 * N + 1) // 4) * 4, dtype=f32, device=dev)
        self.rank0 = 1.0 if _tp_group(tw.model_runner).rank_in_group == 0 else 0.0
        self.thresholds = (get_spec().speculative_accept_threshold_single, get_spec().speculative_accept_threshold_acc)
        self.simulate = _simulation(N)                              # (lower, upper, P(upper)) or None
        # the greedy argmax without full logits (when both lm_head slices are plain)
        self.target_predict = torch.zeros(N, dtype=i64, device=dev)
        self.vocab_start = self._plain_lm_head()
        self.local_argmax = LOCAL_ARGMAX and self.vocab_start is not None
        # the topk = 1 chain's retrieve arrays, from SGLang's own tree builder (token values do not enter them)
        _, _, ri, rn, rs, _ = build_tree_kernel_efficient(
            torch.zeros(1, dtype=i64, device=dev), dw._topk1_parents_prealloc[:1], dw._topk1_score_indices_prealloc[:1],
            torch.zeros(1, k, dtype=i64, device=dev), torch.full((1,), 64, dtype=i64, device=dev), 0, 1, k, N,
            TreeMaskMode.QLEN_ONLY, None)
        want = (list(range(N)), list(range(1, N)) + [-1], [-1] * N)
        got = (ri.view(-1).tolist(), rn.view(-1).tolist(), rs.view(-1).tolist())
        assert got == want, f'topk = 1 tree is not the chain {want}: {got}'
        self.retrieve_index, self.retrieve_next_token, self.retrieve_next_sibling = ri.clone(), rn.clone(), rs.clone()
        self.md_decode = LogitsMetadata(forward_mode=ForwardMode.DECODE, capture_hidden_mode=CaptureHiddenMode.LAST)
        self._md_extend = (LogitsMetadata, ForwardMode.DRAFT_EXTEND_V2, CaptureHiddenMode.FULL)
        self.fb = self.attn_backend = None
        self.graphs = {}                                            # ((sample, top_k, top_p), mode) -> CUDAGraph
        self.key = None                                             # this request's graph
        self.mode = None                                            # the indexer plan of the last round (route.mode)
        self.valid, self.owner, self.calls = False, None, 0
        self.fallback = {}                                          # reason -> decode rounds left to SGLang
        self.pending = None                         # (FutureMap, indices, payload, req_pool_idx): a held stash
        self.flushing = False
        self.skipped = 0                            # resolves served from the state buffers
        self.fired = set()

    def _plain_lm_head(self):
        """This rank's first vocabulary id if the target's and the draft's lm_head are plain vocabulary slices (no
        padding, rank-ordered, no bias, no logit scale / softcap, gathered over the whole TP group), else None."""
        from sglang.srt.distributed import get_tp_group
        tp = get_tp_group()
        start = None
        for model in (self.target, self.draft):
            lp, head = model.logits_processor, model.lm_head
            si, per = getattr(head, 'shard_indices', None), getattr(head, 'num_embeddings_per_partition', None)
            if (si is None or per is None or per * tp.world_size != config.VOCAB or head.weight.shape[0] != per
                    or si.org_vocab_start_index != tp.rank_in_group * per
                    or si.org_vocab_end_index - si.org_vocab_start_index != per
                    or getattr(head, 'bias', None) is not None or lp.logit_scale is not None
                    or lp.final_logit_softcapping or not lp.do_tensor_parallel_all_gather
                    or getattr(lp, 'use_attn_tp_group', False)):
                logger.info('nv_glm53_tp8 round: full-vocabulary argmax (%s lm_head is not a plain slice)',
                            type(model).__name__)
                return None
            start = si.org_vocab_start_index
        return start

    def _argmax(self, model, hidden, out):
        """The token argmax over the gathered logits would pick, into ``out`` (int64 [rows]), from this rank's
        lm_head slice and a (value, id) exchange."""
        from sglang.srt.distributed import tensor_model_parallel_all_gather
        local = model.logits_processor._compute_lm_head(hidden, model.lm_head, None)   # [rows, V / TP]
        every = tensor_model_parallel_all_gather(local_pair(local, self.vocab_start).unsqueeze(0), dim=0)
        out.copy_(combine_pairs(every))

    # ----------------------------------------------------------------------------- the round
    @torch.no_grad()                    # as the model's forward: capture runs at init, where autograd is still on
    def _body(self, key):
        from sglang.srt.layers.dp_attention import set_dp_buffer_len, set_is_extend_in_batch
        from sglang.srt.model_executor.forward_context import ForwardContext, forward_context
        from sglang.srt.speculative.eagle_utils import verify_tree_greedy_func
        k, N, fb = self.k, self.N, self.fb
        ids, pos = fb.input_ids, fb.positions                       # the target runner's static [N] buffers
        dd, draft = self.step.draft, self.draft
        torch.add(self.offsets, self.L, out=pos)                    # L + arange(k + 1)
        torch.add(pos, layout.BASE, out=fb.out_cache_loc)           # the identity slots (route.py's check reads them)
        ids[0:1].copy_(self.bonus)
        ids[1:2].copy_(self.d1)
        set_dp_buffer_len(None, N, False, None)
        set_is_extend_in_batch(False)
        # [draft decodes, fused] SGLang's draft(): d_{i+1} at L + i under the carried selection
        with _draft_tp_context(self.dw):
            hid = self.h
            for i in range(k - 1):
                hidden = self.step.chain.run(dd, ids[i + 1:i + 2], pos[i:i + 1], hid, self.sel)
                if self.local_argmax:
                    self._argmax(draft, hidden, ids[i + 2:i + 3])
                    hid = hidden                    # what the logits processor stores under LAST capture
                else:
                    lo = draft.logits_processor(ids[i + 1:i + 2], hidden, draft.lm_head, self.md_decode)
                    torch.argmax(lo.next_token_logits, dim=-1, out=ids[i + 2:i + 3])
                    hid = lo.hidden_states
        # [target verify, fused] the target's forward at k + 1 rows (verify_forward), then the accept
        greedy_local = key == GREEDY and self.local_argmax
        with _forward_context(ForwardContext, forward_context, self.attn_backend, fb):
            if greedy_local:
                if EAGER:
                    assert route.batch1(fb, self.troute.rows, N)        # (the route's slot check, eager only)
                verified_hidden = self.troute.verify_forward(ids, pos, fb, logits=False)
            else:
                out = self.target.forward(ids, pos, fb)
                verified_hidden = out.hidden_states
        self.predict.zero_()
        self.accept_index.fill_(-1)
        if _sampled(key):
            self._sample_accept(out.next_token_logits, ids, key)
        else:
            if greedy_local:
                self._argmax(self.target, verified_hidden, self.target_predict)
                target_predict = self.target_predict.view(1, N)
            else:
                target_predict = torch.argmax(out.next_token_logits, dim=-1).view(1, N)
            verify_tree_greedy_func(predicts=self.predict, accept_index=self.accept_index,
                                    accept_token_num=self.ncorrect, candidates=ids.view(1, N),
                                    retrieve_index=self.retrieve_index, retrieve_next_token=self.retrieve_next_token,
                                    retrieve_next_sibling=self.retrieve_next_sibling, target_predict=target_predict,
                                    topk=1)
        if key == SIMULATED:
            self._simulate_accept()
        accept = self.ncorrect + 1
        torch.add(self.L, accept, out=self.L_new)
        self.pack[:N].copy_(self.predict)
        self.pack[N:N + 1].copy_(accept)
        self.pack[N + 1:].copy_(self.L_new)
        last = (accept - 1).to(torch.int64)                         # the last accepted row (SGLang's select_index)
        self.bonus.copy_(self.predict.index_select(0, last))
        self.dids.copy_(self.predict)                               # SGLang: next_token_ids.to(int64)
        # [draft extend, fused] the verified rows; logits at the last accepted row only
        LogitsMetadata, mode, capture = self._md_extend
        with _draft_tp_context(self.dw):
            if self.step.sliced is not None:    # ops/draft_topk.py's long-mode select reads this round's positions
                self.step.sliced.pos = pos
            hx = self.step.step.run(dd, self.dids, pos, verified_hidden)
            selection = self.step.step.selection(dd, N)
            torch.index_select(hx, 0, last, out=self.h)
            if self.local_argmax:
                self._argmax(draft, self.h, self.d1)
            else:
                lo = draft.logits_processor(self.dids, hx, draft.lm_head,
                                            LogitsMetadata(forward_mode=mode, capture_hidden_mode=capture,
                                                           draft_extend_select_index=last))
                torch.argmax(lo.next_token_logits, dim=-1, out=self.d1)
        torch.index_select(selection, 0, last, out=self.sel)
        torch.where(self.sel >= 0, self.sel + layout.BASE, self.sel, out=self.slots)
        self.L.copy_(self.L_new)

    def _sample_accept(self, logits, ids, key):
        """eagle_sample's sampling branch (target-only), then rank 0's result on every rank."""
        top_k_renorm_prob, top_p_renorm_prob, tree_speculative_sampling_target_only = _sampling_kernels()
        N = self.N
        probs = torch.softmax(logits / self.temperature, dim=-1)
        if key[1]:
            probs = top_k_renorm_prob(probs, self.top_k_rows)
        if key[2]:
            probs = top_p_renorm_prob(probs, self.top_p_rows)
        coins = torch.rand((1, N), dtype=torch.float32, device=logits.device)
        coins_final = torch.rand((1,), dtype=torch.float32, device=logits.device)
        self.zero_draft_probs.zero_()
        tree_speculative_sampling_target_only(
            predicts=self.predict, accept_index=self.accept_index, accept_token_num=self.ncorrect,
            candidates=ids.view(1, N), retrive_index=self.retrieve_index, retrive_next_token=self.retrieve_next_token,
            retrive_next_sibling=self.retrieve_next_sibling, uniform_samples=coins,
            uniform_samples_for_final_sampling=coins_final, target_probs=probs.view(1, N, -1),
            draft_probs=self.zero_draft_probs, threshold_single=self.thresholds[0], threshold_acc=self.thresholds[1],
            deterministic=True)
        self._rank0_result()

    def _simulate_accept(self):
        """SGLang's generate_simulated_accept_index (match-expected, token mode fixed) over the real accept: lower or
        upper accepted tokens (P(upper) = L - floor(L)), every predicted token 100; then rank 0's on every rank."""
        lower, upper, p_upper = self.simulate
        coin = torch.rand((1,), dtype=torch.float32, device=self.ncorrect.device)
        self.ncorrect.copy_((coin < p_upper).to(torch.int32) * (upper - lower) + (lower - 1))
        self.predict.fill_(100)
        self._rank0_result()

    def _rank0_result(self):
        """(predict, accept_index, accepted) of rank 0 on every rank, as SGLang broadcasts them: an all-reduce of the
        rank-0-masked values as fp32 (exact: ids < 2^24); torch.distributed's broadcast is not capturable."""
        from sglang.srt.distributed import tensor_model_parallel_all_reduce
        N, pack = self.N, self.rank_pack
        pack[:N].copy_(self.predict)
        pack[N:2 * N].copy_(self.accept_index.view(-1))
        pack[2 * N:2 * N + 1].copy_(self.ncorrect)
        pack.mul_(self.rank0)
        agreed = tensor_model_parallel_all_reduce(pack)
        self.predict.copy_(agreed[:N])
        self.accept_index.view(-1).copy_(agreed[N:2 * N])
        self.ncorrect.copy_(agreed[2 * N:2 * N + 1])

    def capture(self):
        from sglang.srt.distributed.parallel_state import graph_capture
        from sglang.srt.model_executor.runner_utils.capture_mode import model_capture_mode
        from sglang.srt.model_executor.runner_utils.pool import get_or_create_global_graph_capture_stream
        # the runner's own capture batch: its static input_ids / positions / logits buffer, TARGET_VERIFY, FULL hidden
        self.fb, self.attn_backend, _ = self.trunner.capture_prepare(1, num_tokens=self.N)
        if EAGER:
            logger.info('nv_glm53_tp8 round: k = %d, eager (GLM53_ROUND_EAGER=1)', self.k)
            return
        tp = _tp_group(self.tw.model_runner)
        pool = torch.cuda.graph_pool_handle()                       # one pool: a round replays one graph at a time
        # 0.5.23 captures every graph inside the runner's model context (the layout of its model's shared experts)
        model_ctx = getattr(self.trunner, 'model_context', None)
        with (model_ctx() if model_ctx is not None else contextlib.nullcontext()), \
                model_capture_mode(), graph_capture(stream=get_or_create_global_graph_capture_stream()) as ctx:
            for mode in route.modes():
                with route.forced(mode):
                    for key in KEYS + ((SIMULATED,) if self.simulate else ()):
                        for _ in range(2):                          # as SGLang's backend: two warm-ups, then capture
                            torch.cuda.synchronize()
                            tp.barrier()
                            self._body(key)
                        torch.cuda.synchronize()
                        tp.barrier()
                        graph = torch.cuda.CUDAGraph()
                        with torch.cuda.graph(graph, pool=pool, stream=ctx.stream):
                            self._body(key)
                        self.graphs[key, mode] = graph
        torch.cuda.synchronize()
        logger.info('nv_glm53_tp8 round: one CUDA graph per round, k = %d (%d draft decodes, verify, accept, draft extend), '
                    '%d graphs: %s; argmax %s', self.k, self.k - 1, len(self.graphs),
                    ', '.join(f'{_name(k)}/{m}' for k, m in self.graphs), 'local' if self.local_argmax else 'full-vocabulary')

    # ----------------------------------------------------------------------------- serving
    def why_not(self, worker, batch):
        """None if this round is the graph's, else why not (host-side only, no device sync). A prefill or an idle
        batch is not a decode round: 'prefill' / 'idle', not counted as a fallback."""
        from sglang.srt.speculative.eagle_info import EagleDraftInput
        from sglang.srt.speculative.spec_utils import SIMULATE_ACC_LEN
        mode = batch.forward_mode
        if mode.is_extend() or batch.is_extend_in_batch:
            return 'prefill'
        if mode.is_idle():
            return 'idle'
        if len(batch.reqs) != 1:
            return 'batch > 1'
        si, s = batch.spec_info, batch.sampling_info
        if not isinstance(si, EagleDraftInput) or worker.speculative_num_steps != self.k:
            return 'draft input / steps'
        if not s.is_all_greedy and s.sampling_seed is not None:
            return 'seeded sampling'
        if (s.acc_additive_penalties is not None or s.acc_scaling_penalties is not None or s.logit_bias is not None
                or getattr(s, 'need_min_p_sampling', False) or getattr(batch, 'has_custom_logit_processor', False)
                or batch.has_grammar or batch.return_logprob or getattr(batch, 'return_hidden_states', False)):
            return 'penalty / min_p / custom_logit_processor / grammar / logprob / hidden'
        if SIMULATE_ACC_LEN > 0 and self.simulate is None:
            return 'simulated accept (method / token mode not served)'
        if route.too_long(batch):
            return 'past the operators\' capacity'
        if FALLBACK_EVERY and (self.calls + sum(self.fallback.values())) % FALLBACK_EVERY == FALLBACK_EVERY - 1:
            return 'forced (GLM53_ROUND_FALLBACK_EVERY)'
        if self.valid and self.owner is batch.reqs[0]:
            return None
        if si.hidden_states is None or si.dsa_topk_indices is None or si.bonus_tokens is None:
            return 'no carried draft state'
        return None

    def key_of(self, s):
        """The graph for a request: the simulation when it is on (whatever the sampling: SGLang overwrites the result
        too), else greedy, or sampling with / without SGLang's top-k / top-p renorm."""
        if self.simulate is not None:
            return SIMULATED
        if s.is_all_greedy:
            return GREEDY
        return (True, bool(s.need_top_k_sampling), bool(s.need_top_p_sampling))

    def flush(self):
        """Write a held stash for real (something other than our next round is about to read the relay)."""
        held, self.pending = self.pending, None
        if held is not None:
            self.flushing = True                    # FutureMap.stash's own hook would flush again
            try:
                held[0].stash(held[1], held[2])
            finally:
                self.flushing = False

    def count(self, why):
        """Fallback bookkeeping: decode rounds left to SGLang, by reason, logged with the served count."""
        if why in ('prefill', 'idle'):
            return
        self.fallback[why] = self.fallback.get(why, 0) + 1
        self._maybe_log()

    def _maybe_log(self):
        n = self.calls + sum(self.fallback.values())
        if n % 2000 == 0:
            logger.info('nv_glm53_tp8 round: %d decode rounds, %d one graph, SGLang: %s; FutureMap gathers skipped %d',
                        n, self.calls, self.fallback or 'none', self.skipped)

    def _load(self, batch):
        """The five carried values from SGLang's draft input (the FutureMap resolve already ran)."""
        si = batch.spec_info
        self.L.copy_(batch.seq_lens.view(1))
        self.bonus.copy_(si.bonus_tokens.view(1))
        self.d1.copy_(si.topk_index.view(1))
        self.h.copy_(si.hidden_states.view(1, -1))
        slots = si.dsa_topk_indices.view(1, config.INDEX_TOPK)
        torch.where(slots >= 0, slots - layout.BASE, slots, out=self.sel)
        s = batch.sampling_info
        self.key = self.key_of(s)
        if _sampled(self.key):
            self.temperature.copy_(s.temperatures.view(1, 1))
            self.top_k_rows.copy_(s.top_ks.view(1).expand(self.N))
            self.top_p_rows.copy_(s.top_ps.view(1).expand(self.N))
        self.owner, self.valid = batch.reqs[0], True

    def run(self, batch, on_publish):
        from sglang.srt.layers.logits_processor import LogitsProcessorOutput
        from sglang.srt.managers.utils import GenerationBatchResult
        from sglang.srt.speculative.eagle_info import EagleDraftInput
        if not (self.valid and self.owner is batch.reqs[0]):
            self._load(batch)
        self.calls += 1
        if route.ROUTE_CHECK and self.key not in self.fired:
            self.fired.add(self.key)
            logger.info('nv_glm53_tp8 round fired: k = %d, %s, %s', self.k, _name(self.key), 'eager' if EAGER else 'graph')
        self._maybe_log()
        if MARKS:
            with torch.profiler.record_function('aa:round'):
                self._step()
        else:
            self._step()
        N = self.N
        fresh = self.pack.clone()           # the D2H'd tokens must survive the next replay
        new_seq_lens = fresh[N + 1:]
        if on_publish is not None:
            on_publish(new_seq_lens)
        # the state buffers themselves: the scheduler stashes them into the FutureMap right after this returns
        nxt = EagleDraftInput(topk_p=self.topk_p, topk_index=self.d1.view(1, 1), hidden_states=self.h,
                              dsa_topk_indices=self.slots, bonus_tokens=self.bonus)
        return GenerationBatchResult(
            logits_output=LogitsProcessorOutput(next_token_logits=None), next_token_ids=fresh[:N],
            can_run_cuda_graph=True, speculative_num_draft_tokens=N, next_draft_input=nxt,
            accept_lens=fresh[N:N + 1], new_seq_lens=new_seq_lens, extra_keep_alive_refs=[fresh])

    def _step(self):
        mode = route.mode()             # the allocator's high-water mark: the same on every rank
        if mode != self.mode:
            self.mode = mode
            if route.ROUTE_CHECK:
                logger.info('nv_glm53_tp8 round: %s indexer plan from here (reach %s)', mode, route.reach(None))
        if EAGER:
            with route.forced(mode):
                self._body(self.key)
        else:
            self.graphs[self.key, mode].replay()


def _sampling_kernels():
    """(top_k_renorm_prob, top_p_renorm_prob, tree_speculative_sampling_target_only): SGLang 0.5.23 took the
    sampling kernels into sglang.kernels.ops (sgl_kernel no longer exports them); 0.5.19 had them on sgl_kernel."""
    try:
        from sglang.kernels.ops.sampling.renorm import top_k_renorm_prob, top_p_renorm_prob
        from sglang.kernels.ops.speculative.sampling import tree_speculative_sampling_target_only
    except ImportError:
        from sgl_kernel import top_k_renorm_prob, top_p_renorm_prob, tree_speculative_sampling_target_only
    return top_k_renorm_prob, top_p_renorm_prob, tree_speculative_sampling_target_only


def _forward_context(ForwardContext, forward_context, attn_backend, fb):
    """The forward context the runners enter around a captured forward. SGLang 0.5.23 takes the batch too (it
    publishes forward_batch.moe_num_token_non_padded on the context), 0.5.19 did not."""
    import inspect
    if 'forward_batch' in inspect.signature(forward_context).parameters:
        return forward_context(ForwardContext(attn_backend=attn_backend), forward_batch=fb)
    return forward_context(ForwardContext(attn_backend=attn_backend))


def _tp_group(model_runner):
    """The TP GroupCoordinator: SGLang 0.5.23 took model_runner.tp_group away (runtime_context.get_parallel())."""
    tp = getattr(model_runner, 'tp_group', None)
    if tp is not None:
        return tp
    from sglang.srt.runtime_context import get_parallel
    return get_parallel().tp_group


def _draft_tp_context(dw):
    """The draft worker's TP context: 0.5.19 EagleDraftWorker.draft_tp_context(tp_group), 0.5.23
    spec_utils.draft_tp_context(dw.parallel_layout)."""
    if hasattr(dw, 'parallel_layout'):
        from sglang.srt.speculative.spec_utils import draft_tp_context
        return draft_tp_context(dw.parallel_layout)
    return dw.draft_tp_context(dw.draft_runner.tp_group)


def local_pair(local, start):
    """[rows, 2] fp32: each row's first maximum over this rank's vocabulary slice and its vocabulary id."""
    value, index = torch.max(local, dim=-1)
    return torch.stack((value.float(), (index + start).float()), dim=-1)


def combine_pairs(every):
    """[TP, rows, 2] (rank order) -> [rows] fp32 ids: the largest value, the lowest rank (= lowest id) on a tie."""
    best = every[..., 0].argmax(dim=0, keepdim=True)
    return torch.gather(every[..., 1], 0, best).view(-1)


GREEDY = (False, False, False)
SIMULATED = ('simulated',)
KEYS = (GREEDY, (True, False, False), (True, False, True), (True, True, False), (True, True, True))


def _simulation(N):
    """(lower, upper, P(upper)) of SGLANG_SIMULATE_ACC_LEN as SGLang's sample_simulated_acc_len (match-expected) draws
    it over [1, N], or None when the simulation is off or not the served method / token mode."""
    from sglang.srt.speculative.spec_utils import SIMULATE_ACC_LEN, SIMULATE_ACC_METHOD, SIMULATE_ACC_TOKEN_MODE
    if SIMULATE_ACC_LEN <= 0:
        return None
    if SIMULATE_ACC_METHOD != 'match-expected' or SIMULATE_ACC_TOKEN_MODE != 'fixed':
        logger.info('nv_glm53_tp8 round: simulation %s / %s not in the graph, SGLang\'s round', SIMULATE_ACC_METHOD,
                    SIMULATE_ACC_TOKEN_MODE)
        return None
    L = max(1.0, min(float(N), SIMULATE_ACC_LEN))
    lower = int(L // 1)
    upper = lower + 1 if lower < N else lower
    return lower, upper, (L - lower) if upper != lower else 0.0


def _sampled(key):
    return key in KEYS and key[0]


def _name(key):
    if key == SIMULATED:
        return 'simulated accept'
    if not key[0]:
        return 'greedy'
    return 'sampling' + ('+top_k' if key[1] else '') + ('+top_p' if key[2] else '')
