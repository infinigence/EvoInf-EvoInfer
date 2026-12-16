"""spec_round.py's graph keys on CPU: which graph a request gets, and SGLang's match-expected draw of the simulation."""
from types import SimpleNamespace

import pytest

spec_round = pytest.importorskip('nv_glm53_tp8.model.forward.spec_round')


def rg(simulate=None):
    r = spec_round.RoundGraph.__new__(spec_round.RoundGraph)
    r.simulate = simulate
    return r


def info(greedy, top_k=False, top_p=False):
    return SimpleNamespace(is_all_greedy=greedy, need_top_k_sampling=top_k, need_top_p_sampling=top_p)


def test_keys():
    assert rg().key_of(info(True)) == spec_round.GREEDY
    assert rg().key_of(info(False, top_p=True)) == (True, False, True)
    for s in (info(True), info(False, True, True)):                 # the simulation wins over the sampling
        assert rg((2, 3, 0.99)).key_of(s) == spec_round.SIMULATED
    assert not spec_round._sampled(spec_round.SIMULATED) and not spec_round._sampled(spec_round.GREEDY)
    assert all(spec_round._sampled(k) for k in spec_round.KEYS[1:])
    assert spec_round._name(spec_round.SIMULATED) == 'simulated accept'


@pytest.mark.parametrize('L, N, want', [(2.99, 4, (2, 3, 0.99)), (2.99, 5, (2, 3, 0.99)), (4.0, 4, (4, 4, 0.0)),
                                        (7.5, 4, (4, 4, 0.0)), (0.5, 4, (1, 2, 0.0))])
def test_simulation_draw(monkeypatch, L, N, want):
    import sglang.srt.speculative.spec_utils as su
    monkeypatch.setattr(su, 'SIMULATE_ACC_LEN', L)
    monkeypatch.setattr(su, 'SIMULATE_ACC_METHOD', 'match-expected')
    monkeypatch.setattr(su, 'SIMULATE_ACC_TOKEN_MODE', 'fixed')
    lo, up, p = spec_round._simulation(N)
    assert (lo, up) == want[:2] and abs(p - want[2]) < 1e-9
    # the same law as SGLang's sample_simulated_acc_len: E = lower + p (up != lower)
    assert abs(lo + p * (up - lo) - max(1.0, min(N, L))) < 1e-9 or L < 1


def test_simulation_off_or_other(monkeypatch):
    import sglang.srt.speculative.spec_utils as su
    monkeypatch.setattr(su, 'SIMULATE_ACC_LEN', -1)
    assert spec_round._simulation(4) is None
    monkeypatch.setattr(su, 'SIMULATE_ACC_LEN', 2.99)
    monkeypatch.setattr(su, 'SIMULATE_ACC_METHOD', 'multinomial')
    monkeypatch.setattr(su, 'SIMULATE_ACC_TOKEN_MODE', 'fixed')
    assert spec_round._simulation(4) is None
