"""GLM-5.3-NVFP4, TP8, as constants.

This package serves exactly one checkpoint (nvidia/GLM-5.3-NVFP4, ModelOpt MIXED_PRECISION: NVFP4 routed experts,
per-tensor FP8 dense MLPs in layers 0..2, BF16 attention / indexer / shared experts / router / embeddings / lm_head,
a BF16 MTP layer 78) at TP8 on NVIDIA SM103. The fused operators (nv_glm53_tp8/ops/fused/nvfp4) hard-code these shapes, so they are
constants here and asserted against the HF config at load, never read from it.

Route-independent: what a route lays out in the KV pool, and how far its operators' plans reach, is the route's
(nv_glm53_tp8/mem/layout.py for the batch-1 route).
"""
from __future__ import annotations

HIDDEN = 6144
LAYERS = 78                       # target layers 0..77
MTP_LAYER = 78                    # the NextN layer
DENSE_LAYERS = 3                  # first_k_dense_replace
VOCAB = 154880
EPS = 1e-5
HEADS = 64
LOCAL_HEADS = 8                   # TP8
Q_LORA, KV_LORA = 2048, 512
NOPE, ROPE, V_DIM = 192, 64, 256
INDEX_HEADS, INDEX_DIM, INDEX_TOPK = 32, 128, 2048
INDEX_TOPK_FREQ, INDEX_SKIP_TOPK_OFFSET = 4, 3   # full-indexer layers 0, 1, 2, 6, 10, ..., 74 (21); the rest are 'shared'
EXPERTS, TOP_K, MOE_INTER, ROUTED_SCALE = 256, 8, 2048, 2.5
DENSE_INTER = 12288
PAGE_SIZE = 64                    # KV / index-cache page, SGLang's DSA page size
SOFTMAX_SCALE = (NOPE + ROPE) ** -0.5

TP = 8
NVFP4_ROWS = tuple(range(1, 10))  # verify / decode widths the target operators were tuned and checked for
DRAFT_ROWS = tuple(range(1, 7))   # mtp_draft
CHAIN_ROWS = (1,)                 # mtp_chain
PAGED_ROWS = tuple(range(1, 101))
# the paged route's whole-layer and MTP operators (glm-*-paged): up to 24 requests, n rows each -- verify and draft
# extend at k = 3 / 4 (n = 4 / 5), the chain one row per request
PAGED_MAX_REQUESTS = 24
PAGED_VERIFY_N = (4, 5)

# KV layout the operators read and write: SGLang's trtllm DSA layout (--kv-cache-dtype fp8_e4m3,
# --dsa-prefill-backend trtllm --dsa-decode-backend trtllm): 512 fp8 latent + 64 fp8 rope bytes, scale 1
KV_ROW_BYTES = 576
INDEX_PAGE_BYTES = PAGE_SIZE * (INDEX_DIM + 4)   # 64 x fp8 keys then 64 x fp32 scales

def indexed(layer_id: int) -> bool:
    """Whether target layer ``layer_id`` owns a DSA indexer: SGLang's dsa_layer_skips_topk with index_topk_freq /
    index_skip_topk_offset (configs/model_config.py), which reproduces the checkpoint's explicit ``indexer_types``."""
    return max(layer_id - INDEX_SKIP_TOPK_OFFSET + 1, 0) % INDEX_TOPK_FREQ == 0


def check_hf_config(c: dict):
    """Assert the HF config is the one these constants describe."""
    want = {'hidden_size': HIDDEN, 'num_hidden_layers': LAYERS, 'first_k_dense_replace': DENSE_LAYERS,
            'vocab_size': VOCAB, 'num_attention_heads': HEADS, 'q_lora_rank': Q_LORA, 'kv_lora_rank': KV_LORA,
            'qk_nope_head_dim': NOPE, 'qk_rope_head_dim': ROPE, 'v_head_dim': V_DIM, 'index_n_heads': INDEX_HEADS,
            'index_head_dim': INDEX_DIM, 'index_topk': INDEX_TOPK, 'index_topk_freq': INDEX_TOPK_FREQ,
            'index_skip_topk_offset': INDEX_SKIP_TOPK_OFFSET,
            'n_routed_experts': EXPERTS, 'num_experts_per_tok': TOP_K, 'moe_intermediate_size': MOE_INTER,
            'intermediate_size': DENSE_INTER, 'routed_scaling_factor': ROUTED_SCALE,
            'num_nextn_predict_layers': 1}
    bad = {k: (c.get(k), v) for k, v in want.items() if c.get(k) != v}
    assert not bad, f'not GLM-5.3: {bad}'
    assert c.get('index_topk_pattern') is None and c.get('cli_factor', 1) in (None, 1), 'indexed() assumes the freq rule'
    types = c.get('indexer_types')
    if types is not None:
        assert [t == 'full' for t in types] == [indexed(i) for i in range(LAYERS)], 'indexer_types disagree with indexed()'
    assert c.get('index_share_for_mtp_iteration'), 'mtp_chain is bound only under the MTP index share'


def server_args():
    try:
        from sglang.srt.runtime_context import get_server_args
    except ImportError:
        from sglang.srt.server_args import get_global_server_args as get_server_args
    return get_server_args()
