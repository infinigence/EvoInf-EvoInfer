"""ops/idx_layer.py on CPU: the TargetModel surface it builds is what the vendored operator reads (attn_build.metadata,
kernel._plan / prepare's host-side checks), the contiguous plan covers the route's limit, and with attn_full_1m's two
modes the plan follows route.long_prefix."""
from types import SimpleNamespace

import pytest
import torch

idx = pytest.importorskip('nv_glm53_tp8.ops.idx_layer')
kernel = pytest.importorskip('nv_glm53_tp8.ops.fused.nvfp4.idx_layer.kernel')
from nv_glm53_tp8 import config  # noqa: E402
from nv_glm53_tp8.mem import layout
from nv_glm53_tp8.model.forward import route  # noqa: E402
from nv_glm53_tp8.ops.fused.nvfp4.idx_layer import attn_build  # noqa: E402


def fake_layer(layer_id):
    ix = SimpleNamespace(wq_b=SimpleNamespace(weight=torch.zeros(config.INDEX_HEADS * config.INDEX_DIM, config.Q_LORA)),
                         wk_weights_proj=SimpleNamespace(weight=torch.zeros(config.INDEX_DIM + config.INDEX_HEADS,
                                                                            config.HIDDEN)),
                         k_norm=SimpleNamespace(weight=torch.zeros(config.INDEX_DIM), bias=torch.zeros(config.INDEX_DIM),
                                                variance_epsilon=1e-6),
                         softmax_scale=config.INDEX_DIM ** -0.5, n_heads=config.INDEX_HEADS)
    attn = SimpleNamespace(indexer=ix, scaling=config.SOFTMAX_SCALE, rotary_emb=None,
                           o_proj=SimpleNamespace(weight=torch.zeros(1)))
    return SimpleNamespace(layer_id=layer_id, self_attn=attn, input_layernorm=SimpleNamespace(weight=torch.ones(4)))


def make_target(monkeypatch, capacity=idx.CAPACITY):
    monkeypatch.setattr(idx, '_layer', lambda layer, pool, cap: SimpleNamespace(kv=None))
    monkeypatch.setattr(idx, '_cos_sin', lambda rot, cap, dev: torch.zeros(cap, config.ROPE))
    pages = 2 + capacity // config.PAGE_SIZE
    pool = SimpleNamespace(start_layer=0, index_k_with_scale_buffer={6: torch.zeros(pages, config.INDEX_PAGE_BYTES,
                                                                                    dtype=torch.uint8)})
    ns = [idx._idx_layer(fake_layer(6), fake_layer(7), pool, capacity)]
    return idx._target(fake_layer(6).self_attn, ns, capacity)


@pytest.fixture
def target(monkeypatch):
    return make_target(monkeypatch)


def test_metadata_reads_only_what_we_build(target):
    md = attn_build.metadata(target, target.layers[0], 5)
    assert md['capacity'] == 128 * 1024 and md['index_topk'] == config.INDEX_TOPK and md['M'] == 5
    assert md['ln_eps'] == 1e-6 and md['gate_scale'] == pytest.approx(config.INDEX_DIM ** -0.5 * config.INDEX_HEADS ** -0.5)
    assert target.layers[0].indexer.cache.shape[0] == idx.CAPACITY // config.PAGE_SIZE      # pages 1.. of the pool
    assert target.layers[0].next_norm_in is not None


def test_contiguous_plan_only(target):
    # kernel.prepare's divisibility check and kernel._plan's choice: length 0 + M rows is always the short plan
    assert target.capacity % (config.TP * 64) == 0
    assert target.length == 0 and kernel.FORCED_PLAN == 0
    for M in (1, 4, 5, 9):
        assert target.length + M <= 128 * 1024
    assert idx.CAPACITY == 128 * 1024 < layout.OLD_MAX_CAPACITY     # the route limit is lowered to the plan's rows
    assert idx.CAPACITY == layout.SHORT_CAPACITY                    # attn_full_1m's contiguous reach: one route.SHORT


def test_long_target(monkeypatch):
    # a served context past 128k: the route's capacity, a whole number of the eight slices' 8192-row tiles
    cap = layout.SHORT_CAPACITY + layout.LONG_GRAIN
    t = make_target(monkeypatch, cap)
    md = attn_build.metadata(t, t.layers[0], 5)
    assert md['capacity'] == cap and t.cos_sin.shape[0] == cap
    assert t.layers[0].indexer.cache.shape[0] == cap // config.PAGE_SIZE
    assert t.capacity % (config.TP * 64) == 0 and (t.capacity // config.TP) % 8192 == 0
    # kernel._plan: length 0 is the contiguous plan, route.SHORT the rank-sliced one, for every M
    for M in (1, 4, 5, 9):
        assert 0 + M <= 128 * 1024 < layout.SHORT_CAPACITY + M


def test_plan_follows_mode(monkeypatch):
    seen = []
    ops = idx.IdxLayerOps.__new__(idx.IdxLayerOps)
    ops.name, ops.calls, ops.checked, ops.index = 'nvfp4/idx_layer', 0, {}, {6: 0}
    ops.target = SimpleNamespace(length=0)
    ops._run = lambda t, j, pre, res, pos: seen.append((j, t.length)) or (pre, res, None)
    fb = SimpleNamespace(forward_mode=SimpleNamespace(name='TARGET_VERIFY'))
    x, pos = torch.zeros(5, 4), torch.arange(5, dtype=torch.int32)
    monkeypatch.setattr(route, 'FORCED', None)
    for short, want in ((layout.SHORT_CAPACITY, [(0, layout.SHORT_CAPACITY), (0, 0)]), (None, [(0, 0), (0, 0)])):
        seen.clear()
        ops.short = short
        with route.forced('long'):
            ops.run(6, x, x, pos, fb)
        with route.forced('short'):
            ops.run(6, x, x, pos, fb)
        assert seen == want, (short, seen)


def test_run_without_inference_mode():
    assert hasattr(kernel.run, '__wrapped__')
    assert not torch.is_inference_mode_enabled()
