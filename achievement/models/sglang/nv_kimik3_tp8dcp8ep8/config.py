"""Kimi-K3, TP8 + DCP8 + EP8, as constants.

This package serves one checkpoint (Kimi-K3: KimiK3ForConditionalGeneration, MXFP4 routed
experts, BF16 attention / shared experts / dense MLP / router / embeddings / lm_head) with its DSPARK draft
(Kimi-K3-DSpark). Operators hard-code shapes, so the shapes are constants here and asserted
against the HF text config at load, never read from it.

Layer roles (0-based; the checkpoint lists them 1-based, SGLang's KimiLinearConfig.is_kda_layer adds the 1):

  attention   KDA (KimiK3DeltaAttention, linear attention with a recurrent state) on 69 layers, MLA
              (KimiK3MLAAttention, DCP-sharded KV) on the 24 layers MLA_LAYERS
  feed-forward  layer 0 the dense KimiK3MLP, layers 1..92 KimiK3MoE (896 experts, top 16, 2 shared, latent 3584)
  residual    the attention-residual stream (AttnResidual, block 12): layer i writes the bank when i % 12 == 0
"""
from __future__ import annotations

HIDDEN = 7168
LAYERS = 93
DENSE_LAYERS = 1                  # first_k_dense_replace
VOCAB = 163840
EPS = 1e-5
HEADS = 96                        # MLA heads and KDA heads
Q_LORA, KV_LORA = 1536, 512
NOPE, ROPE, V_DIM = 128, 64, 128
KDA_HEAD_DIM, KDA_CONV = 128, 4
EXPERTS, TOP_K, SHARED_EXPERTS = 896, 16, 2
MOE_INTER = 3072
LATENT = 3584                     # routed_expert_hidden_size
DENSE_INTER = 33792
ATTN_RES_BLOCK = 12
PAGE_SIZE = 64

TP, DCP, EP = 8, 8, 8             # the parallel layout the launch scripts pin (scripts/k3/launch.sh)

_FULL_ATTN_1BASED = (4, 8, 12, 16, 20, 24, 28, 32, 36, 40, 44, 48, 52, 56, 60, 64, 68, 72, 76, 80, 84, 88, 92, 93)
MLA_LAYERS = tuple(i - 1 for i in _FULL_ATTN_1BASED)
KDA_LAYERS = tuple(i for i in range(LAYERS) if i not in MLA_LAYERS)


def mla(layer_id: int) -> bool:
    """Whether target layer ``layer_id`` is an MLA layer (else KDA)."""
    return layer_id in MLA_LAYERS


def dense(layer_id: int) -> bool:
    """Whether target layer ``layer_id`` has the dense MLP (else MoE)."""
    return layer_id < DENSE_LAYERS


def check_hf_config(t: dict):
    """Assert the HF text config is the one these constants describe."""
    want = {'hidden_size': HIDDEN, 'num_hidden_layers': LAYERS, 'first_k_dense_replace': DENSE_LAYERS,
            'vocab_size': VOCAB, 'num_attention_heads': HEADS, 'q_lora_rank': Q_LORA, 'kv_lora_rank': KV_LORA,
            'qk_nope_head_dim': NOPE, 'qk_rope_head_dim': ROPE, 'v_head_dim': V_DIM,
            'num_experts': EXPERTS, 'num_experts_per_token': TOP_K, 'num_shared_experts': SHARED_EXPERTS,
            'moe_intermediate_size': MOE_INTER, 'routed_expert_hidden_size': LATENT,
            'intermediate_size': DENSE_INTER, 'moe_layer_freq': 1, 'attn_res_block_size': ATTN_RES_BLOCK}
    bad = {k: (t.get(k), v) for k, v in want.items() if t.get(k) != v}
    assert not bad, f'not Kimi-K3: {bad}'
    lin = t.get('linear_attn_config') or {}
    full = tuple(lin.get('full_attn_layers') or ())
    kda = tuple(lin.get('kda_layers') or ())
    assert full == _FULL_ATTN_1BASED, f'full_attn_layers {full}'
    assert tuple(i - 1 for i in kda) == KDA_LAYERS, 'kda_layers disagree with KDA_LAYERS'
    assert lin.get('head_dim') == KDA_HEAD_DIM and lin.get('short_conv_kernel_size') == KDA_CONV, lin
