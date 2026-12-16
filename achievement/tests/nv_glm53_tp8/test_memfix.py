"""CPU checks of mem/memfix.py: the chain / draft sharing rule, the rope cache, the packer's row-prefix property."""
import types

import torch

from nv_glm53_tp8.mem import memfix
from nv_glm53_tp8.ops.fused.nvfp4.mtp_chain.gemv import pack_tiles


def test_pack_tiles_of_a_row_prefix_is_a_flat_prefix():
    g = torch.Generator().manual_seed(0)
    a, b = torch.randn(64, 48, generator=g), torch.randn(32, 48, generator=g)
    whole, head = pack_tiles(torch.cat((a, b))), pack_tiles(a)
    assert torch.equal(memfix._fit(whole, head), head)


def _states(monkeypatch, sw, cw):
    draft = object()
    step = types.SimpleNamespace(__name__='step_pkg')
    chain = types.SimpleNamespace(__name__='chain_pkg')
    mods = {'step_pkg.kernel': types.SimpleNamespace(_STATE={id(draft): types.SimpleNamespace(w=sw)}),
            'chain_pkg.kernel': types.SimpleNamespace(_STATE={id(draft): types.SimpleNamespace(w=cw)})}
    monkeypatch.setattr(memfix.importlib, 'import_module', lambda name: mods[name])
    return step, chain, draft


def test_chain_takes_only_byte_identical_tensors(monkeypatch):
    g = torch.Generator().manual_seed(1)
    up = torch.randn(8, 16, generator=g)
    qkv = torch.randn(96, 16, generator=g)
    sw = {'up': up, 'qkv': pack_tiles(qkv), 'o': torch.randn(16, 16, generator=g)}
    cw = {'up': up.clone(), 'qkv': pack_tiles(qkv[:64]), 'o': torch.randn(16, 16, generator=g), 'own': torch.ones(4)}
    step, chain, draft = _states(monkeypatch, sw, cw)
    freed = memfix.share_chain_weights(step, chain, draft)
    assert cw['up'].data_ptr() == sw['up'].data_ptr()
    assert cw['qkv'].data_ptr() == sw['qkv'].data_ptr() and torch.equal(cw['qkv'], pack_tiles(qkv[:64]))
    assert cw['o'].data_ptr() != sw['o'].data_ptr()              # different bytes: kept
    assert 'own' in cw and freed == (up.numel() + 64 * 16) * 4


def test_rope_cache_hands_out_prefix_views(monkeypatch):
    monkeypatch.setattr(memfix, '_ROPE', {})
    calls = []

    def build(rot, cap, dev):
        calls.append(cap)
        t = torch.zeros(cap, 4)
        n = min(cap, rot.max_pos)
        t[:n] = torch.arange(n, dtype=torch.float32)[:, None]
        return t

    rot = types.SimpleNamespace(max_pos=100, base=1e4)
    big = memfix.cached_cos_sin(build, rot, 120, 'cpu')
    small = memfix.cached_cos_sin(build, rot, 110, 'cpu')
    again = memfix.cached_cos_sin(build, rot, 110, 'cpu')
    assert small.data_ptr() == big.data_ptr() and again.data_ptr() == big.data_ptr()
    assert calls == [120, 110]                                   # one fresh build to check the first reuse
    other = memfix.cached_cos_sin(build, types.SimpleNamespace(max_pos=100, base=5e5), 110, 'cpu')
    assert other.data_ptr() != big.data_ptr()


def test_canon_shares_equal_bytes_only():
    c = memfix.Canon()
    a = torch.randn(64, 32).to(torch.bfloat16)
    c.add(a)
    clone = a.clone().view(-1)
    got = c.share(clone, 'x o')
    assert got.data_ptr() == a.data_ptr() and tuple(got.shape) == tuple(clone.shape)
    other = a.clone()
    other[3, 4] += 1
    assert c.share(other, 'x o').data_ptr() == other.data_ptr()         # differs: kept, registered
    again = other.clone()
    assert c.share(again, 'y q').data_ptr() == other.data_ptr()         # the first copy is the kept one
    assert c.share(a.float(), 'x f').dtype == torch.float32               # another dtype never matches
    assert c.saved == {'x o': a.numel() * 2, 'y q': a.numel() * 2}


def test_plan_hook_shares_and_drops():
    class _Plan:
        def __init__(self, w):
            self.bf = {'qkv': w.clone().view(-1), 'o': w.clone().view(-1)}
    w = torch.randn(16, 8).to(torch.bfloat16)
    saved = memfix.CANON
    memfix.CANON = memfix.Canon()
    try:
        memfix.CANON.add(w)
        memfix._hook_plan_class(_Plan, 'p', ('qkv',))
        memfix._hook_plan_class(_Plan, 'p', ('qkv',))                    # idempotent
        P = _Plan(w)
        assert 'qkv' not in P.bf and P.bf['o'].data_ptr() == w.data_ptr()
    finally:
        memfix.CANON = saved
