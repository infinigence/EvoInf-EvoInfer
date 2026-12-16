"""spec_round.install() on CPU: every hook it registers names a real SGLang 0.5.19 attribute and a defined function
of ours (a missing one only fails at server start-up, out/round/s1/NOTE.txt)."""
import importlib

import pytest

spec_round = pytest.importorskip('nv_glm53_tp8.model.forward.spec_round')
from sglang.srt.plugins.hook_registry import HookRegistry  # noqa: E402


def registered(monkeypatch, **env):
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    mod = importlib.reload(spec_round)
    calls = []
    monkeypatch.setattr(HookRegistry, 'register', classmethod(lambda cls, target, fn, kind=None: calls.append(
        (target, fn, kind))))
    mod.install()
    return mod, calls


def resolve(dotted):
    module, _, attr = dotted.rpartition('.')
    module, cls = module.rpartition('.')[0], module.rpartition('.')[2]
    return getattr(getattr(importlib.import_module(module), cls), attr)


@pytest.mark.parametrize('skip', ['1', '0'])
def test_every_hook_target_and_function_exists(monkeypatch, skip):
    mod, calls = registered(monkeypatch, GLM53_FUSED_ROUND='1', GLM53_ROUND_FUTURE_SKIP=skip)
    targets = {t for t, _, _ in calls}
    assert f'{mod.WORKER}.forward_batch_generation' in targets and f'{mod.WORKER}.init_cuda_graphs' in targets
    assert (f'{mod.SCHEDULER}._relay_forward_payload' in targets) == (skip == '1')
    for target, fn, _ in calls:
        assert callable(fn), target
        assert callable(resolve(target)), f'{target} is not an attribute of SGLang 0.5.19'
    importlib.reload(spec_round)


def test_off_registers_nothing(monkeypatch):
    _, calls = registered(monkeypatch, GLM53_FUSED_ROUND='0')
    assert calls == []
    importlib.reload(spec_round)
