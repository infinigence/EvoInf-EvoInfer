"""CPU check of the K-split o_proj 2-CTA switch (ops/adapters.py apply_ks_2cta): the layer operator's attention module
runs its K-split o_proj (54 <= rows per rank <= 96) on Gemm2CtaKS up to KS_2CTA_MAXM = 60 rows by default; on a DP4
fake-PD decode node that width (padded bs 10) deadlocked 5 times in 5 runs (out/sglang0523/glm ht1/2/3/7/9) while the
1-CTA GemmKS ran 2 x 20 min / ~6000 replays clean (ht6/ht8). The adapter hands the operator the setting."""
from types import SimpleNamespace

import pytest

from nv_glm53_dp4tp4.ops import adapters


def _op(ks=1):
    return SimpleNamespace(attn=SimpleNamespace(KS_2CTA=ks))


def test_env_override_wins():
    assert adapters.ks_2cta_setting({'GLM53_KS_2CTA': '0'}) == 0
    assert adapters.ks_2cta_setting({'GLM53_KS_2CTA': '1'}) == 1
    assert adapters.ks_2cta_setting({'GLM53_KS_2CTA': ''}) is None


def test_default_follows_module_constant(monkeypatch):
    monkeypatch.setattr(adapters, 'KS_2CTA_DEFAULT', None)
    assert adapters.ks_2cta_setting({}) is None
    monkeypatch.setattr(adapters, 'KS_2CTA_DEFAULT', '0')
    assert adapters.ks_2cta_setting({}) == 0


@pytest.mark.parametrize('env,expect', [({'GLM53_KS_2CTA': '0'}, 0), ({'GLM53_KS_2CTA': '1'}, 1)])
def test_apply_sets_the_operator_switch(env, expect):
    op = _op()
    assert adapters.apply_ks_2cta(op, env) == expect
    assert op.attn.KS_2CTA == expect


def test_apply_leaves_operators_without_the_switch_alone():
    op = SimpleNamespace(attn=SimpleNamespace())          # dp4_layer_noidx_v2: no K-split path
    assert adapters.apply_ks_2cta(op, {'GLM53_KS_2CTA': '0'}) is None
    assert adapters.apply_ks_2cta(SimpleNamespace(), {'GLM53_KS_2CTA': '0'}) is None


def test_unset_keeps_the_operator_default(monkeypatch):
    monkeypatch.setattr(adapters, 'KS_2CTA_DEFAULT', None)
    op = _op(ks=1)
    assert adapters.apply_ks_2cta(op, {}) is None and op.attn.KS_2CTA == 1


def test_shipped_default_disables_the_2cta_variant():
    """The fix: once KS_2CTA_DEFAULT is '0' the operator never compiles Gemm2CtaKS unless GLM53_KS_2CTA=1 asks."""
    if adapters.KS_2CTA_DEFAULT is None:
        pytest.skip('2-CTA still on by default (diagnosis pending)')
    op = _op(ks=1)
    assert adapters.apply_ks_2cta(op, {}) == 0 and op.attn.KS_2CTA == 0
