"""fixmem's layout inverses on CPU at the real shapes: an operator's copy of a layer (weights_for) restored
(restore) is SGLang's tensors bit for bit, and kv_b_proj recomposed from w_kc | w_vc is the checkpoint's."""
from __future__ import annotations

from types import SimpleNamespace

import torch

from nv_glm53_dp4tp4 import config
from nv_glm53_dp4tp4.mem.fixmem import Scratch

H, LH, QL, KL, R, N, V = (config.HIDDEN, config.LOCAL_HEADS, config.Q_LORA, config.KV_LORA, config.ROPE, config.NOPE,
                          config.V_DIM)
IW = config.INDEX_HEADS * config.INDEX_DIM


def _bf16(*shape):
    return torch.randn(*shape).to(torch.bfloat16)


def _sgl_layer(indexed):
    """A layer's tensors as SGLang leaves them (deepseek_weight_loader.post_load_weights' w_kc / w_vc split)."""
    kv_b = _bf16(LH * (N + V), KL)
    w_kc, w_vc = kv_b.unflatten(0, (-1, N + V)).split([N, V], dim=1)
    ns = SimpleNamespace(layer_id=6 if indexed else 3, indexed=indexed, fused_qkv_a=_bf16(QL + KL + R, H),
                         q_a_norm=_bf16(QL), kv_a_norm=_bf16(KL), q_b=_bf16(LH * (N + R), QL),
                         w_kc=w_kc.transpose(1, 2).contiguous().transpose(1, 2),
                         w_vc=w_vc.contiguous().transpose(1, 2), o_proj=_bf16(H, LH * V), indexer=None)
    if indexed:
        ns.indexer = SimpleNamespace(wq_b=_bf16(IW, QL), wk_weights_proj=_bf16(config.INDEX_DIM + config.INDEX_HEADS, H),
                                     k_norm_w=_bf16(config.INDEX_DIM), k_norm_b=_bf16(config.INDEX_DIM),
                                     k_norm_eps=config.INDEX_EPS)
    return ns, kv_b


def _check(op, indexed):
    ns, kv_b = _sgl_layer(indexed)
    w = op.weights_for(ns)
    S = Scratch('cpu')
    dst = SimpleNamespace(fused_qkv_a=S.fused_qkv_a, q_b=S.q_b, kc=S.kc, vc=S.vc, o_proj=S.o_proj, wq_b=S.wq_b,
                          wk_weights_proj=S.wk_weights_proj)
    op.restore(w, dst)
    S.compose_kv_b()
    assert torch.equal(S.fused_qkv_a, ns.fused_qkv_a)
    assert torch.equal(S.q_b, ns.q_b)
    assert torch.equal(S.o_proj, ns.o_proj)
    assert torch.equal(S.kc.transpose(1, 2), ns.w_kc) and S.kc.transpose(1, 2).stride() == ns.w_kc.stride()
    assert torch.equal(S.vc.transpose(1, 2), ns.w_vc) and S.vc.transpose(1, 2).stride() == ns.w_vc.stride()
    assert torch.equal(S.kv_b, kv_b)
    if indexed:
        assert torch.equal(S.wq_b, ns.indexer.wq_b)
        assert torch.equal(S.wk_weights_proj, ns.indexer.wk_weights_proj)


def test_noidx_restore():
    from nv_glm53_dp4tp4.ops.fused.nvfp4.dp4_layer_noidx_fm.dp4_attn_noidx import kernel as op
    _check(op, False)


def test_idx_restore():
    from nv_glm53_dp4tp4.ops.fused.nvfp4.dp4_layer_idx_fm.dp4_attn_idx import kernel as op
    _check(op, True)


def test_dense_idx_restore():
    from nv_glm53_dp4tp4.ops.fused.nvfp4.dp4_attn_idx_fm import kernel as op
    _check(op, True)
