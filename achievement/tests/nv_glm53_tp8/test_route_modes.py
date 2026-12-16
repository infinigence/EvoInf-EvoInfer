"""CPU checks of attn_full_1m's two indexer plans: the capacities, the mode a forward takes, the graph keys."""
from types import SimpleNamespace

import pytest
import torch

from nv_glm53_tp8 import config
from nv_glm53_tp8.mem import layout
from nv_glm53_tp8.model.forward import route

M1 = 1 << 20


def test_op_capacity(monkeypatch):
    monkeypatch.setattr(layout, 'OP_MAX_CAPACITY', None)
    active = lambda ctx: layout.active_capacity(ctx, 10 ** 8)
    # a 1M server: the eight 128k slices, the speculative page past them left to SGLang
    assert active(M1) == M1 + 64 and layout.op_capacity(active(M1), True) == (M1, layout.SHORT_CAPACITY)
    # attn_full_1m off: attn_full alone, capped at 128k + a page as before
    assert layout.op_capacity(active(M1), False) == (layout.OLD_MAX_CAPACITY, None)
    # a 128k server never needs the long plan: attn_full, today's capacity
    assert layout.op_capacity(active(128 * 1024), True) == (layout.OLD_MAX_CAPACITY, None)
    assert layout.op_capacity(active(32768), True) == (32768 + 64, None)
    # past 128k and short of 1M: slices a whole number of 8192-token tiles
    cap, short = layout.op_capacity(active(200_000), True)
    assert (cap, short) == (196608, layout.SHORT_CAPACITY) and (cap // config.TP) % 8192 == 0
    # a pool smaller than the context: the pool bounds it
    assert layout.op_capacity(layout.active_capacity(M1, 300_000), True)[0] == 262144
    # the probe override still caps both
    monkeypatch.setattr(layout, 'OP_MAX_CAPACITY', 1 << 62)
    assert layout.op_capacity(active(M1), False) == (M1 + 64, None)
    assert layout.op_capacity(active(M1), True) == (M1, layout.SHORT_CAPACITY)


def test_long_prefix(monkeypatch):
    from nv_glm53_tp8.mem import identity_allocator
    from nv_glm53_tp8.mem.identity_allocator import IdentityAllocator
    monkeypatch.setattr(route, 'SHORT', None)
    monkeypatch.setattr(route, 'FORCED', None)
    assert route.modes() == ('short',) and not route.long_prefix(None)       # attn_full: one plan
    monkeypatch.setattr(route, 'SHORT', 4 * 64)
    assert route.modes() == ('short', 'long')
    monkeypatch.setattr(identity_allocator, 'CURRENT', None)
    assert route.long_prefix(None)                                          # no length known: long, right everywhere
    fb = lambda n: SimpleNamespace(seq_lens_cpu=torch.tensor([n]), seq_lens_sum=n)
    assert not route.long_prefix(fb(4 * 64 - route.MARGIN)) and route.long_prefix(fb(4 * 64 - route.MARGIN + 1))
    a = IdentityAllocator(8 * 64, 64, torch.uint8, torch.device('cpu'), SimpleNamespace())
    t = lambda v: torch.tensor([v])
    a.alloc_extend(t(0), t(0), t(200), t(200), t(-1), 200)
    assert not route.long_prefix(fb(10 ** 6)) and route.mode() == 'short'   # the allocator wins over the batch
    a.alloc_extend(t(200), t(200), t(300), t(300), t(64 + 199), 100)
    assert route.long_prefix(None) and route.mode() == 'long'
    with route.forced('short'):                                             # a capture pins the mode
        assert route.mode() == 'short'
        with route.forced('long'):
            assert route.long_prefix(None)
        assert not route.long_prefix(None)
    assert route.FORCED is None
    with pytest.raises(AssertionError):
        with route.forced('medium'):
            pass


def test_graph_keys(monkeypatch):
    hooks = pytest.importorskip('nv_glm53_tp8.model.forward.hooks')
    from sglang.srt.model_executor.runner.shape_key import ShapeKey
    monkeypatch.setattr(route, 'SHORT', 128)
    import dataclasses
    # the last field: 0.5.19's dsa_variant, 0.5.23's attention_variant
    last = 'dsa_variant' if 'dsa_variant' in {f.name for f in dataclasses.fields(ShapeKey)} else 'attention_variant'
    make = lambda self, size, stream_idx=None, variant_label=None, variant=None: ShapeKey(
        size=size, stream_idx=stream_idx, variant_label=variant_label, **{last: variant})
    runner = SimpleNamespace()
    assert hooks._graph_key(make, runner, 1) == ShapeKey(size=1)            # no long pass: SGLang's keys
    runner.aa_long_sizes, runner.aa_capturing_long = set(), True
    with route.forced('long'):                                              # the long pass records its sizes
        long1 = hooks._graph_key(make, runner, 1, None, 'lora')
    assert runner.aa_long_sizes == {1} and long1 == ShapeKey(size=1, variant_label='lora+aa-long')
    runner.aa_capturing_long = False
    with route.forced('long'):
        assert hooks._graph_key(make, runner, 1).variant_label == hooks.LONG_TAG
        assert hooks._graph_key(make, runner, 4) == ShapeKey(size=4)       # bs > 1: one graph, SGLang's forward
    with route.forced('short'):
        assert hooks._graph_key(make, runner, 1) == ShapeKey(size=1)
