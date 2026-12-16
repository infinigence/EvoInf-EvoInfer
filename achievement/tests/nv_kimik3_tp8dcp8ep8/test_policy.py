"""FusedPolicy / plan: the switches and the registry (the k3dcpep* operators bound by default)."""
import pytest

from nv_kimik3_tp8dcp8ep8.ops import registry as fused
from nv_kimik3_tp8dcp8ep8.ops.registry import ROLES, FusedPolicy, plan


def test_defaults_bind_the_k3dcpep_operators():
    p = FusedPolicy({})
    assert p.enabled and all(getattr(p, r) for r in ROLES)
    assert {r: plan(r, p) for r in ROLES} == {'mla': ['k3dcpep_mla'], 'kda': ['k3dcpep_kda'], 'moe': ['k3dcpep_moe'],
                                              'mlp': ['k3dcpep_mlp'], 'layer': ['k3layer']}
    assert fused.VERIFY_ROWS == tuple(8 * b for b in fused.VERIFY_BS) and 8 * 44 in fused.VERIFY_ROWS and min(fused.VERIFY_BS) >= fused.MIN_BS


def test_empty_override_is_sglang():
    p = FusedPolicy({'K3_OP_MLA': '', 'K3_FUSED_KDA': '0'})
    assert plan('mla', p) == [] and plan('kda', p) == [] and plan('moe', p) == ['k3dcpep_moe']


def test_master_off():
    p = FusedPolicy.off()
    assert not p.enabled and not any(getattr(p, r) for r in ROLES)


def test_unknown_operator_rejected():
    with pytest.raises(ValueError):
        FusedPolicy({'K3_OP_MOE': 'k3/nope'})


def test_role_switch_and_override(monkeypatch):
    monkeypatch.setitem(fused.REGISTRY, 'k3/test_moe', ('json', (8,)))
    p = FusedPolicy({'K3_OP_MOE': 'k3/test_moe', 'K3_OP_MLA': ''})
    assert plan('moe', p) == ['k3/test_moe'] and plan('mla', p) == []
    assert plan('moe', FusedPolicy({'K3_OP_MOE': 'k3/test_moe', 'K3_FUSED_MOE': '0'})) == []
    assert plan('moe', FusedPolicy({'K3_OP_MOE': 'k3/test_moe', 'K3_FUSED': '0'})) == []
    module, rows = fused.load('k3/test_moe')
    assert module.__name__ == 'json' and rows == (8,)
