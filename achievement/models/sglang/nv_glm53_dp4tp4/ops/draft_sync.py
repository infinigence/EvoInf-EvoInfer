"""Keep every DP rank's draft forwards in the CUDA graph while the whole-NextN draft operators are bound -- no extra
collective.

The draft operators (mtp_extend / mtp_chain) run inside the draft CUDA graphs only and do their own DP all-gather /
reduce-scatter (symmetric memory over the TP4 group); an eager draft forward is SGLang's NextN, whose collectives are
NCCL's. A step where some ranks replay the graph and others run eager deadlocks (out/sglang0523/glm hang1 / hang2:
decode stops ~60 s into AgentX on a fake-PD node, GPUs spinning).

SGLang 0.5.23 already makes the graph-or-eager choice of the draft forwards collectively: every rank's admission bit
(spec_info.cuda_graph_compatible, dp_attn._spec_input_cuda_graph_compatible) is min-reduced in the per-step DP sync
(MLPSyncBatchInfo -> forward_batch.can_run_dp_draft_cuda_graph), and an idle rank replays the graph padded. One check
after that sync is the rank's own (EagleDraftWorker.draft):

    if can_run and not idle and self.seed_dsa_topk_from_draft_extend and draft_input.dsa_topk_indices is None:
        can_run = False          # this rank alone runs the draft eager

i.e. a rank whose batch has no DSA top-k seed from a draft extend (requests just admitted on a PD decode node) leaves
the graph. The graph runner itself serves a missing seed: EAGLEDraftCudaGraphRunner's replay zero-fills its seed
buffer when spec_info.dsa_topk_indices is None. So prepare_for_draft is wrapped: when the synced decision is "graph"
and the seed is missing, the rank hands the graph that same zero seed (int32 zeros of the buffer's width) instead of
leaving -- every rank stays in the graph, nothing extra is communicated. Output tokens are unaffected (the target's
verify decides them); only that step's drafts of those requests start from the zero seed.

The per-request-width check at the top of both draft runners' can_run_graph (spec_info.num_tokens_per_req !=
captured_req_width) is also the rank's own; it is not expected on this layout and only counted (logged at the first
and every 500th occurrence) so a remaining divergence shows in the log.
"""
from __future__ import annotations

import logging

import torch

logger = logging.getLogger(__name__)

_DONE = False
_COUNT = {'zero_seed': 0, 'seed_vote': 0, 'width_draft': 0, 'width_extend': 0}


def _count(what, detail=''):
    _COUNT[what] += 1
    n = _COUNT[what]
    if n == 1 or n % 500 == 0:
        logger.info('nv_glm53_dp4tp4 draft sync: %s x%d %s', what, n, detail)


def install():
    """Idempotent; every rank, once the draft operators are bound."""
    global _DONE
    if _DONE:
        return
    _DONE = True
    from sglang.srt.speculative import eagle_worker_v2 as w2
    from sglang.srt.speculative.eagle_draft_cuda_graph_runner import EAGLEDraftCudaGraphRunner
    from sglang.srt.speculative.eagle_draft_extend_cuda_graph_runner import EAGLEDraftExtendCudaGraphRunner

    orig_prepare = w2.prepare_for_draft

    def prepare_for_draft(draft_input, req_to_token_pool, batch, cuda_graph_runner, *args, **kwargs):
        forward_batch, can_run, plan = orig_prepare(draft_input, req_to_token_pool, batch, cuda_graph_runner,
                                                    *args, **kwargs)
        if can_run and not forward_batch.forward_mode.is_idle() and draft_input.dsa_topk_indices is None:
            buf = getattr(getattr(cuda_graph_runner, 'buffers', None), 'dsa_seed_topk', None)
            if buf is not None:
                draft_input.dsa_topk_indices = torch.zeros((forward_batch.batch_size, buf.shape[1]),
                                                           dtype=buf.dtype, device=buf.device)
                _count('zero_seed', f'(bs {forward_batch.batch_size}: a draft graph replayed with the zero seed '
                                    f'instead of this rank alone going eager)')
        return forward_batch, can_run, plan

    w2.prepare_for_draft = prepare_for_draft

    from sglang.srt.managers.scheduler_components import dp_attn
    orig_vote = dp_attn._spec_input_cuda_graph_compatible

    def _spec_input_cuda_graph_compatible(local_batch):
        if not orig_vote(local_batch):
            _count('seed_vote', '(a missing DSA seed no longer sends every DP rank eager: graph + zero seed)')
        return True

    dp_attn._spec_input_cuda_graph_compatible = _spec_input_cuda_graph_compatible

    def counting(cls, what):
        orig = cls.can_run_graph

        def can_run_graph(self, forward_batch):
            si = forward_batch.spec_info
            if (si is not None and getattr(si, 'num_tokens_per_req', 0) > 0
                    and si.num_tokens_per_req != self.captured_req_width):
                _count(what, f'(per-request width {si.num_tokens_per_req} vs captured {self.captured_req_width}: '
                             f'this rank alone eager)')
            return orig(self, forward_batch)

        cls.can_run_graph = can_run_graph

    counting(EAGLEDraftCudaGraphRunner, 'width_draft')
    counting(EAGLEDraftExtendCudaGraphRunner, 'width_extend')
    logger.info('nv_glm53_dp4tp4 draft sync: a missing DSA seed replays the draft graph (zero seed) on every rank; '
                'no extra collective')
