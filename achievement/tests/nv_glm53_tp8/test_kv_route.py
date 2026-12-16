"""The plugin's KV-route switch on CPU: identity installs the batch-1 route's hooks, paged installs nothing."""
import pytest

from nv_glm53_tp8 import plugin
from nv_glm53_tp8.model.forward import hooks


def test_kv_route_switch(monkeypatch):
    calls = []
    monkeypatch.setattr(hooks, 'install', lambda: calls.append('bs1'))
    monkeypatch.delenv('GLM53_PROFILE_MARKS', raising=False)
    monkeypatch.delenv('GLM53_KV_ROUTE', raising=False)
    assert plugin.kv_route() == 'identity'
    plugin.register()
    assert calls == ['bs1']
    monkeypatch.setenv('GLM53_KV_ROUTE', 'paged')
    plugin.register()
    assert calls == ['bs1']                         # paged: SGLang's allocator and tree cache, no fused route yet
    monkeypatch.setenv('GLM53_KV_ROUTE', 'segment')
    with pytest.raises(AssertionError):
        plugin.kv_route()
