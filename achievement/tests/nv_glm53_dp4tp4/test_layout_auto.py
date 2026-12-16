"""GLM53_WEIGHT_LAYOUT=auto: relayout on a PD decode node, native elsewhere, with native's operator defaults."""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from nv_glm53_dp4tp4.ops.registry import FusedPolicy
from nv_glm53_dp4tp4.mem import fixmem


@pytest.mark.parametrize('mode, layout', [('decode', 'relayout'), ('null', 'native'), (None, 'native'),
                                          ('prefill', 'native')])
def test_auto(mode, layout):
    env = {}
    got, _ = fixmem.resolve_layout(SimpleNamespace(disaggregation_mode=mode), env)
    assert got == layout and env['GLM53_WEIGHT_LAYOUT'] == layout
    p = FusedPolicy(env)
    if layout == 'native':
        assert p.operators['layer_idx'] == 'nvfp4/dp4_layer_idx_fm'
        assert not p.mtp_extend and not p.mtp_chain
    else:
        assert p.operators['layer_idx'] == 'nvfp4/dp4_layer_idx_v2'
        assert p.mtp_extend and p.mtp_chain


def test_forced_and_env_wins():
    env = {'GLM53_WEIGHT_LAYOUT': 'relayout'}
    assert fixmem.resolve_layout(SimpleNamespace(disaggregation_mode='null'), env)[0] == 'relayout'
    env = {'GLM53_WEIGHT_LAYOUT': 'native', 'GLM53_FUSED_MTP_EXTEND': '1'}
    assert fixmem.resolve_layout(SimpleNamespace(disaggregation_mode='decode'), env)[0] == 'native'
    assert FusedPolicy(env).mtp_extend
    with pytest.raises(AssertionError):
        fixmem.resolve_layout(None, {'GLM53_WEIGHT_LAYOUT': 'tiled'})
