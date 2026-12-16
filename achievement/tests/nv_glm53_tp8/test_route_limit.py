"""CPU checks of the length gate: past the operators' capacity the fused route and the CUDA graphs are refused."""
from types import SimpleNamespace

import torch

from nv_glm53_tp8.model.forward import hooks, route
from nv_glm53_tp8.mem import layout


def fb(seq, cpu=True):
    return SimpleNamespace(seq_lens_cpu=torch.tensor([seq]) if cpu else None, seq_lens_sum=seq)


def test_limit_and_graph_gate(monkeypatch):
    from nv_glm53_tp8.mem import identity_allocator
    monkeypatch.setattr(identity_allocator, 'CURRENT', None)
    monkeypatch.setattr(route, 'LIMIT', None)
    assert not route.too_long(fb(10 ** 6))                      # nothing bound: no limit
    route.set_limit(layout.OLD_MAX_CAPACITY)
    route.set_limit(10 ** 7)                                    # the draft's larger capacity does not raise it
    assert route.LIMIT == layout.OLD_MAX_CAPACITY
    assert not route.too_long(fb(128048)) and not route.too_long(fb(128048, cpu=False))
    assert route.too_long(fb(layout.OLD_MAX_CAPACITY - route.MARGIN + 1))
    calls = []
    original = lambda self, b: calls.append(b) or True
    assert hooks._graph_gate(original, None, fb(1000)) is True and len(calls) == 1
    assert hooks._graph_gate(original, None, fb(10 ** 6)) is False and len(calls) == 1
    # spec v2 overlap: no host-side lengths on the batch -> refuse, unless the allocator says
    assert route.too_long(SimpleNamespace(seq_lens_cpu=None, seq_lens_sum=None))


def test_allocator_high_water_mark(monkeypatch):
    from nv_glm53_tp8.mem.identity_allocator import IdentityAllocator
    from nv_glm53_tp8.mem import identity_allocator
    monkeypatch.setattr(route, 'LIMIT', 4 * 64)
    a = IdentityAllocator(8 * 64, 64, torch.uint8, torch.device('cpu'), SimpleNamespace())
    assert identity_allocator.CURRENT is a
    blind = SimpleNamespace(seq_lens_cpu=None, seq_lens_sum=None)
    t = lambda v: torch.tensor([v])
    slots = a.alloc_extend(t(0), t(0), t(200), t(200), t(-1), 200)
    assert a.top_position() == 256 and not route.too_long(blind)
    a.alloc_extend(t(200), t(200), t(300), t(300), t(64 + 199), 100)
    assert a.top_position() == 320 and route.too_long(blind)
    a.free(BASE_ALL(a))
    assert a.top_position() == 0 and not route.too_long(blind)


def BASE_ALL(a):
    from nv_glm53_tp8.mem.layout import BASE
    return torch.arange(BASE, BASE + 8 * 64)
