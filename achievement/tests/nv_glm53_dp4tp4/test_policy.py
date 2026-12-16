"""CPU checks of the switches, the layer roles and the layout constants (no GPU, no server)."""
import json
import os
from pathlib import Path

import pytest

from nv_glm53_dp4tp4 import config
from nv_glm53_dp4tp4.ops.registry import ROLES, FusedPolicy, plan

CKPT = Path(os.environ['GLM53_MODEL_PATH']) / 'config.json' if os.environ.get('GLM53_MODEL_PATH') else None


def test_layer_roles():
    assert len(config.INDEXED_LAYERS) == 21 and len(config.SHARED_LAYERS) == 57
    assert config.INDEXED_LAYERS[:4] == (0, 1, 2, 6) and config.INDEXED_LAYERS[-1] == 74
    assert [config.dense(i) for i in range(4)] == [True, True, True, False]


def test_layout():
    assert config.ATTN_TP == 1 and config.LOCAL_HEADS == 64 and config.MOE_INTER_LOCAL == 512
    good = {'tp': 4, 'dp': 4, 'attn_tp': 1, 'moe_tp': 4, 'moe_ep': 1, 'dense_tp': 1, 'attn_cp': 1}
    assert config.check_parallel(good) is None
    assert 'moe_ep' in config.check_parallel(dict(good, moe_ep=4, moe_tp=1))


@pytest.mark.skipif(CKPT is None or not CKPT.exists(), reason='GLM53_MODEL_PATH not set or checkpoint not mounted')
def test_hf_config():
    config.check_hf_config(json.loads(CKPT.read_text()))


def test_policy_defaults_and_switches():
    p = FusedPolicy({})
    assert p.enabled and all(getattr(p, r) for r in ROLES)
    assert {r: plan(r, p) for r in ROLES} == {
        'attn_idx': ['nvfp4/dp4_attn_idx_fm'], 'attn_noidx': ['nvfp4/dp4_attn_noidx'], 'moe': ['nvfp4/dp4_moe'],
        'ffn': ['nvfp4/dp4_ffn'], 'layer': [], 'layer_idx': ['nvfp4/dp4_layer_idx_v2'],
        'layer_noidx': ['nvfp4/dp4_layer_noidx_v2'], 'mtp_attn': [], 'mtp_moe': [],
        'mtp_extend': ['nvfp4/dp4_mtp_extend'], 'mtp_chain': ['nvfp4/dp4_mtp_chain']}
    assert plan('mtp_chain', FusedPolicy({'GLM53_FUSED_MTP_CHAIN': '0'})) == []
    # the pre-fixmem operators stay selectable (A/B): GLM53_OP_<ROLE>=<name>
    assert plan('layer_idx', FusedPolicy({'GLM53_OP_LAYER_IDX': 'nvfp4/dp4_layer_idx'})) == ['nvfp4/dp4_layer_idx']
    assert plan('layer_noidx', FusedPolicy({'GLM53_FUSED_LAYER_NOIDX': '0'})) == []
    off = FusedPolicy.off()
    assert not off.enabled and not any(getattr(off, r) for r in ROLES) and all(plan(r, off) == [] for r in ROLES)
    no_moe = FusedPolicy({'GLM53_FUSED_MOE': '0'})
    assert not no_moe.moe and plan('moe', no_moe) == [] and plan('ffn', no_moe) == ['nvfp4/dp4_ffn']
    assert plan('ffn', FusedPolicy({'GLM53_OP_FFN': ''})) == []
    with pytest.raises(ValueError):
        FusedPolicy({'GLM53_OP_MOE': 'nope'})


def test_registry_rows():
    from nv_glm53_dp4tp4.ops.registry import REGISTRY
    from nv_glm53_dp4tp4.ops.adapters import ADAPTERS
    # the whole-NextN draft operators bind through ops/draft.py (route.DraftRoute), not an adapter
    assert set(REGISTRY) == set(ADAPTERS) | {'nvfp4/dp4_mtp_extend', 'nvfp4/dp4_mtp_chain'}
    assert config.VERIFY_ROWS[0] == 6 and config.VERIFY_ROWS[-1] == 240 and len(config.VERIFY_ROWS) == 40
    assert config.MOE_ROWS[0] == 24 and config.MOE_ROWS[-1] == 960
    assert config.KV_ROW_BYTES == 656 and config.INDEX_PAGE_BYTES == 8448
    assert config.LAYER_ROWS[0] == 6 and config.LAYER_ROWS[-1] == 192 and len(config.LAYER_ROWS) == 32
    assert config.MTP_EXTEND_ROWS == config.LAYER_ROWS and config.MTP_CHAIN_ROWS == tuple(range(1, 33))


def test_layer_operator_layers():
    # the two layer operators hold every MoE layer between them (route.py: a suffix of the layers)
    idx = [i for i in config.INDEXED_LAYERS if not config.dense(i)]
    noidx = [i for i in config.SHARED_LAYERS if not config.dense(i)]
    assert len(idx) == 18 and len(noidx) == 57 and sorted(idx + noidx) == list(range(config.DENSE_LAYERS, config.LAYERS))
