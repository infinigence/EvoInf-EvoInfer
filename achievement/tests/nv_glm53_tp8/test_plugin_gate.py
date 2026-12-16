"""CPU check of the entry point's gate: nv_glm53_tp8.register installs the batch-1 hooks only for its own model package."""
import sys
import types

import pytest

import nv_glm53_tp8.model.forward
from nv_glm53_tp8 import plugin


@pytest.fixture
def installs(monkeypatch):
    calls = []
    fake = types.ModuleType('nv_glm53_tp8.model.forward.hooks')
    fake.install = lambda: calls.append('install')
    monkeypatch.setitem(sys.modules, 'nv_glm53_tp8.model.forward.hooks', fake)
    monkeypatch.setattr(nv_glm53_tp8.model.forward, 'hooks', fake, raising=False)
    for name in ('GLM53_KV_ROUTE', 'GLM53_PROFILE_MARKS', 'GLM53_STACK_DUMP'):
        monkeypatch.delenv(name, raising=False)
    return calls


@pytest.mark.parametrize('package', ['nv_kimik3_tp8dcp8ep8.model', 'nv_glm53_dp4tp4.model'])
def test_other_plugins_packages_register_nothing(monkeypatch, installs, package):
    monkeypatch.setenv('SGLANG_EXTERNAL_MODEL_PACKAGE', package)
    plugin.register()
    assert installs == []


@pytest.mark.parametrize('package', ['nv_glm53_tp8.model', None])
def test_own_package_or_unset_installs_the_batch1_hooks(monkeypatch, installs, package):
    if package is None:
        monkeypatch.delenv('SGLANG_EXTERNAL_MODEL_PACKAGE', raising=False)
    else:
        monkeypatch.setenv('SGLANG_EXTERNAL_MODEL_PACKAGE', package)
    plugin.register()
    assert installs == ['install']
