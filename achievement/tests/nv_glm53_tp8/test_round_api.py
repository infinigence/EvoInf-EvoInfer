"""Every SGLang 0.5.19 / 0.5.23 attribute spec_round.py reads, checked on the real classes (CPU): a fake in the other tests can
carry a name SGLang does not have (Req.req_pool_idx is Req.kv.req_pool_idx; out/round/s2 crashed on it)."""
import dataclasses
import inspect

import pytest

pytest.importorskip('nv_glm53_tp8.model.forward.spec_round')


def fields(cls):
    names = {f.name for f in dataclasses.fields(cls)} if dataclasses.is_dataclass(cls) else set()
    return names | set(getattr(cls, '__annotations__', {})) | set(dir(cls))


def assigned(cls):
    """self.<name> = ... anywhere in the class's source (attributes set in __init__ and friends)."""
    src = inspect.getsource(cls)
    return {line.split('self.', 1)[1].split('=')[0].split(':')[0].split('.')[0].strip()
            for line in src.splitlines() if 'self.' in line and '=' in line.split('self.', 1)[1]}


def test_schedule_batch_and_req():
    from sglang.srt.managers.schedule_batch import Req, ReqKvInfo, ScheduleBatch
    need = {'forward_mode', 'is_extend_in_batch', 'reqs', 'spec_info', 'sampling_info', 'has_grammar',
            'return_logprob', 'seq_lens', 'seq_lens_cpu', 'seq_lens_sum'}
    assert need <= fields(ScheduleBatch) | assigned(ScheduleBatch), need - fields(ScheduleBatch)
    assert 'kv' in assigned(Req) and 'req_pool_idx' in fields(ReqKvInfo)


def test_sampling_info():
    from sglang.srt.sampling.sampling_batch_info import SamplingBatchInfo
    need = {'is_all_greedy', 'acc_additive_penalties', 'acc_scaling_penalties', 'logit_bias', 'sampling_seed',
            'need_top_k_sampling', 'need_top_p_sampling', 'temperatures', 'top_ks', 'top_ps'}
    assert need <= fields(SamplingBatchInfo) | assigned(SamplingBatchInfo), need - fields(SamplingBatchInfo)


def test_draft_input_and_relay():
    from sglang.srt.managers.overlap_utils import FutureMap, RelayPayload
    from sglang.srt.managers.utils import GenerationBatchResult
    from sglang.srt.speculative.eagle_info import EagleDraftInput
    need = {'topk_p', 'topk_index', 'bonus_tokens', 'hidden_states', 'dsa_topk_indices', 'future_indices',
            'future_dsa_topk_indices_available'}
    assert need <= fields(EagleDraftInput)
    assert callable(RelayPayload.from_draft_input) and {'stash', '_resolve_spec_extras'} <= set(dir(FutureMap))
    assert 'next_draft_input' in fields(GenerationBatchResult)


def test_workers():
    from sglang.srt.managers.scheduler import Scheduler
    from sglang.srt.speculative.eagle_worker_v2 import EagleDraftWorker, EAGLEWorkerV2
    assert {'_draft_worker', '_target_worker', 'speculative_num_steps', 'topk', 'speculative_num_draft_tokens',
            'adaptive_controller'} <= assigned(EAGLEWorkerV2)
    have = assigned(EagleDraftWorker) | fields(EagleDraftWorker)
    assert {'draft_runner', '_topk1_parents_prealloc', '_topk1_score_indices_prealloc'} <= have
    # the draft TP context: 0.5.19 EagleDraftWorker.draft_tp_context, 0.5.23 spec_utils.draft_tp_context(parallel_layout)
    if 'draft_tp_context' not in have:
        from sglang.srt.speculative.spec_utils import draft_tp_context  # noqa: F401
        assert 'parallel_layout' in have
    assert 'future_map' in assigned(Scheduler) and '_relay_forward_payload' in dir(Scheduler)


def test_lm_head_and_logits_processor():
    from sglang.srt.layers.logits_processor import LogitsProcessor
    from sglang.srt.layers.vocab_parallel_embedding import ParallelLMHead, VocabParallelEmbeddingShardIndices
    assert {'shard_indices', 'num_embeddings_per_partition'} <= assigned(ParallelLMHead) | assigned(
        ParallelLMHead.__mro__[1]) | fields(ParallelLMHead)
    assert {'org_vocab_start_index', 'org_vocab_end_index'} <= fields(VocabParallelEmbeddingShardIndices)
    assert {'logit_scale', 'final_logit_softcapping', 'do_tensor_parallel_all_gather'} <= assigned(LogitsProcessor)
    assert callable(LogitsProcessor._compute_lm_head)



def test_round_body_runs_without_autograd(monkeypatch):
    """The round graph is captured at init with autograd on, and its body calls verify_forward directly, past the
    model forward's @torch.no_grad() (out/round/a1: DLPack refused a grad tensor in the custom all-reduce)."""
    import torch
    from nv_glm53_tp8.model.forward import spec_round
    seen = []

    class Stop(Exception):
        pass

    def probe(*args, **kwargs):
        seen.append(torch.is_grad_enabled())
        raise Stop
    monkeypatch.setattr(spec_round.route, 'batch1', probe)   # (unused) keep the body from reaching the GPU
    rg = spec_round.RoundGraph.__new__(spec_round.RoundGraph)
    rg.k, rg.N, rg.fb = 4, 5, None                           # the body's first use of fb raises inside no_grad
    torch.set_grad_enabled(True)
    try:
        rg._body(spec_round.GREEDY)
    except Exception:                                        # noqa: BLE001 -- only the grad mode matters here
        pass
    assert torch.is_grad_enabled()                           # restored afterwards
    import inspect
    src = inspect.getsource(spec_round.RoundGraph)
    assert '@torch.no_grad()' in src.split('def _body')[0].rsplit('\n', 3)[-2], '_body must run under no_grad'
