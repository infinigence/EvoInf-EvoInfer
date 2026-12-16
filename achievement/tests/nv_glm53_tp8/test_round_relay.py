"""spec_round.py's FutureMap skip on CPU, with fakes: what is held, served from the state buffers, flushed, in order."""
from types import SimpleNamespace

import pytest

spec_round = pytest.importorskip('nv_glm53_tp8.model.forward.spec_round')


class FakeFutureMap:
    """Records the relay calls that reach SGLang's methods; stash goes through the module's hook as the patched
    class's would."""

    def __init__(self):
        self.calls = []

    def stash(self, indices, payload):
        return spec_round._flush_first(lambda s, i, p: s.calls.append(('stash', i, p.bonus_tokens)), self,
                                       indices, payload)

    def resolve(self, batch):
        return spec_round._resolve_spec_extras(lambda s, b: s.calls.append(('resolve', b.reqs[0].kv.req_pool_idx)),
                                               self, batch)


def round_graph():
    rg = spec_round.RoundGraph.__new__(spec_round.RoundGraph)
    rg.bonus, rg.pending, rg.flushing, rg.skipped = object(), None, False, 0
    return rg


def draft_input(bonus, dsa=True):
    return SimpleNamespace(bonus_tokens=bonus, topk_p='p', topk_index='i', hidden_states='h', dsa_topk_indices='s',
                           draft_probs=None, future_indices='fi', future_dsa_topk_indices_available=dsa)


def batch(slot, spec_info=None):
    return SimpleNamespace(reqs=[SimpleNamespace(kv=SimpleNamespace(req_pool_idx=slot))], spec_info=spec_info,
                           beam_tail=None)


def relay(sched, b, nxt):
    return spec_round._relay_forward_payload(lambda s, bb, fi, r: s.future_map.stash(fi, SimpleNamespace(
        bonus_tokens=r.next_draft_input.bonus_tokens)), sched, b, 'fi', SimpleNamespace(next_draft_input=nxt))


@pytest.fixture
def setup(monkeypatch):
    rg = round_graph()
    monkeypatch.setattr(spec_round, 'ROUND', rg)
    fm = FakeFutureMap()
    return rg, fm, SimpleNamespace(future_map=fm)


def test_ours_held_then_served_from_state(setup):
    rg, fm, sched = setup
    relay(sched, batch(3), draft_input(rg.bonus))
    assert fm.calls == [] and rg.pending is not None             # held, not written
    di = draft_input(None)
    fm.resolve(batch(3, di))
    assert fm.calls == [] and rg.skipped == 1                     # not gathered
    assert di.bonus_tokens is rg.bonus and di.hidden_states == 'h' and di.dsa_topk_indices == 's'


def test_dsa_seed_only_when_available(setup):
    rg, fm, sched = setup
    relay(sched, batch(3), draft_input(rg.bonus))
    di = draft_input(None, dsa=False)
    fm.resolve(batch(3, di))
    assert di.dsa_topk_indices is None


def test_other_request_flushes_first(setup):
    rg, fm, sched = setup
    relay(sched, batch(3), draft_input(rg.bonus))
    fm.resolve(batch(5, draft_input(None)))
    assert fm.calls == [('stash', 'fi', rg.bonus), ('resolve', 5)] and rg.pending is None


def test_sglang_stash_after_ours_writes_ours_first(setup):
    rg, fm, sched = setup
    relay(sched, batch(3), draft_input(rg.bonus))
    theirs = object()
    relay(sched, batch(3), draft_input(theirs))                   # an SGLang round of the same request
    assert fm.calls == [('stash', 'fi', rg.bonus), ('stash', 'fi', theirs)] and rg.pending is None


def test_two_rounds_of_ours_never_write(setup):
    rg, fm, sched = setup
    for _ in range(3):
        relay(sched, batch(3), draft_input(rg.bonus))
        fm.resolve(batch(3, draft_input(None)))
    assert fm.calls == [] and rg.skipped == 3
