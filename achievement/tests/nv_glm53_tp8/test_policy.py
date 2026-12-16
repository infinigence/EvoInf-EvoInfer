"""CPU checks of the operator binding (nv_glm53_tp8/ops/registry): the switches, and which operator each layer role gets."""
from nv_glm53_tp8 import config
from nv_glm53_tp8.ops.registry import FusedPolicy, attention_plan, chain_plan, draft_plan, ffn_plan, layer_plan, moe_plan


def policy(**env):
    return FusedPolicy(env)


def test_master_switch_turns_every_operator_off():
    p = policy(GLM53_FUSED='0')
    assert not p.enabled and not any(getattr(p, f) for f in FusedPolicy.FLAGS)
    assert attention_plan(True, p) == [] and attention_plan(False, p) == []
    assert moe_plan(p) == [] and ffn_plan(p) == []
    assert layer_plan(False, False, p) == [] and draft_plan(p) == [] and chain_plan(p, True) == []
    assert FusedPolicy.off().as_dict() == p.as_dict()


def test_defaults_bind_the_whole_family():
    p = policy()
    assert attention_plan(True, p) == ['nvfp4/attn_full']
    assert attention_plan(False, p) == ['nvfp4/attn_noidx']
    assert attention_plan(True, p, draft=True) == ['nvfp4/attn_full']
    assert moe_plan(p) == ['nvfp4/moe_nvfp4'] and ffn_plan(p) == ['nvfp4/ffn_fp8']
    assert layer_plan(False, False, p) == ['nvfp4/noidx_layer']
    assert draft_plan(p) == ['nvfp4/mtp_draft'] and chain_plan(p, True) == ['nvfp4/mtp_chain']


def test_layer_operator_skips_indexed_and_last_layers():
    p = policy()
    assert layer_plan(True, False, p) == []
    assert layer_plan(False, True, p) == []


def test_chain_needs_the_index_share():
    assert chain_plan(policy(), False) == []


def test_per_block_switches():
    p = policy(GLM53_FUSED_NOIDX_LAYER='0', GLM53_DRAFT_ATTN_FULL='0')
    assert layer_plan(False, False, p) == []
    assert attention_plan(True, p, draft=True) == []
    assert attention_plan(True, p) == ['nvfp4/attn_full']


def test_indexed_layers_follow_the_freq_rule():
    full = [i for i in range(config.LAYERS) if config.indexed(i)]
    assert full[:5] == [0, 1, 2, 6, 10] and full[-1] == 74 and len(full) == 21   # the checkpoint's indexer_types


def test_idx_layer_plan():
    from nv_glm53_tp8.ops.registry import idx_layer_plan
    p = policy()
    assert idx_layer_plan(True, False, p) == ['nvfp4/idx_layer']
    assert idx_layer_plan(True, True, p) == []                    # the dense indexed layers 0..2 keep attn_full + FFN
    assert idx_layer_plan(False, False, p) == []                  # shared layers are noidx_layer's
    assert idx_layer_plan(True, False, policy(GLM53_FUSED_IDX_LAYER='0')) == []
    layers = [i for i in range(config.LAYERS) if idx_layer_plan(config.indexed(i), i < config.DENSE_LAYERS, p)]
    assert layers == list(range(6, 75, 4)) and len(layers) == 18
    assert all(layer_plan(config.indexed(i + 1), i + 1 == config.LAYERS - 1, p) for i in layers), \
        'every idx_layer is followed by a noidx_layer'
