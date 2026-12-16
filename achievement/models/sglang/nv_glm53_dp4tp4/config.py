"""GLM-5.3-NVFP4 at DP4 TP4 (DP attention), as constants.

This package serves one checkpoint (nvidia/GLM-5.3-NVFP4, ModelOpt MIXED_PRECISION: NVFP4 routed experts, per-tensor
FP8 dense MLPs in layers 0..2, BF16 attention / indexer / shared expert / router / embeddings / lm_head, a BF16 MTP
layer 78) on four NVIDIA SM103 GPUs in one parallel layout, the production decode node's (scripts/nv_glm53_dp4tp4/launch.sh):

  --tp-size 4 --dp-size 4 --enable-dp-attention --moe-dense-tp-size 1 --enable-dp-lm-head

  attention       attn_tp = tp / dp = 1: every rank holds all 64 heads and the whole indexer, and runs its own DP
                  rank's requests (a verify: 6 rows per request at EAGLE num-draft-tokens 6)
  routed experts  TP4 over the intermediate: rank r holds all 256 experts' slice [512 r, 512 (r + 1)) of 2048, and
                  runs every DP rank's rows (gathered: dp x the local padded rows)
  shared expert   TP4 the same way (gate | up 512 + 512, down [6144, 512])
  dense MLP       layers 0..2 fully data parallel (moe_dense_tp_size 1): the whole 12288 intermediate per rank on its
                  local rows, no collective
  lm_head         vocab-parallel over attn_tp (1): the whole vocabulary per rank, no collective

Operators hard-code shapes, so the shapes are constants here and asserted against the HF config and the server's
parallel state at load, never read from them.
"""
from __future__ import annotations

HIDDEN = 6144
LAYERS = 78                       # target layers 0..77
MTP_LAYER = 78                    # the NextN layer
DENSE_LAYERS = 3                  # first_k_dense_replace
VOCAB = 154880
EPS = 1e-5
HEADS = 64
Q_LORA, KV_LORA = 2048, 512
NOPE, ROPE, V_DIM = 192, 64, 256
INDEX_HEADS, INDEX_DIM, INDEX_TOPK = 32, 128, 2048
INDEX_TOPK_FREQ, INDEX_SKIP_TOPK_OFFSET = 4, 3   # full-indexer layers 0, 1, 2, 6, 10, ..., 74 (21); the rest are 'shared'
EXPERTS, TOP_K, MOE_INTER, ROUTED_SCALE = 256, 8, 2048, 2.5
SHARED_INTER = 2048               # n_shared_experts 1 x moe_intermediate_size
DENSE_INTER = 12288
PAGE_SIZE = 64                    # KV / index-cache page, SGLang's DSA page size
SOFTMAX_SCALE = (NOPE + ROPE) ** -0.5

# the parallel layout scripts/dp4/launch.sh pins
TP, DP = 4, 4
ATTN_TP = TP // DP                # 1
MOE_TP = TP                       # routed and shared experts, sharded over the intermediate
DENSE_TP = 1                      # --moe-dense-tp-size 1
LOCAL_HEADS = HEADS // ATTN_TP    # 64
MOE_INTER_LOCAL = MOE_INTER // MOE_TP        # 512
SHARED_INTER_LOCAL = SHARED_INTER // MOE_TP  # 512

# EAGLE (NextN) with --speculative-num-steps 5 --speculative-eagle-topk 1 --speculative-num-draft-tokens 6: a verify
# hands every target layer 6 rows per request
DRAFT_TOKENS = 6
# the graph batch sizes (per DP rank) the dp4tp4 tasks score: a verify of b requests is 6 b local rows at the
# attention and the dense MLP, DP x 6 b gathered rows at the MoE
GRAPH_BS = (12, 16, 20, 24, 28, 32, 36, 40)
MAX_BS = 40
VERIFY_ROWS = tuple(DRAFT_TOKENS * b for b in range(1, MAX_BS + 1))            # attention, dense MLP: 6 .. 240
MOE_ROWS = tuple(DP * DRAFT_TOKENS * b for b in range(1, MAX_BS + 1))          # the gathered MoE rows: 24 .. 960
LAYER_MAX_BS = 32
LAYER_ROWS = tuple(DRAFT_TOKENS * b for b in range(1, LAYER_MAX_BS + 1))       # 6 .. 192
MTP_MAX_BS = 32
MTP_EXTEND_ROWS = tuple(DRAFT_TOKENS * b for b in range(1, MTP_MAX_BS + 1))      # 6 .. 192
MTP_CHAIN_ROWS = tuple(range(1, MTP_MAX_BS + 1))                                # 1 .. 32
# SGLang's DSA pools for --kv-cache-dtype fp8_e4m3 under the flashmla_kv backends
KV_ROW_BYTES = KV_LORA + KV_LORA // 128 * 4 + ROPE * 2        # 656: E4M3 latent, 4 FP32 tile scales, BF16 rope
INDEX_PAGE_BYTES = PAGE_SIZE * (INDEX_DIM + 4)                # 8448: 64 E4M3 keys of 128, then 64 FP32 scales
INDEX_EPS = 1e-6                                              # the indexer's k_norm (LayerNorm)


def indexed(layer_id: int) -> bool:
    """Whether target layer ``layer_id`` owns a DSA indexer: SGLang's dsa_layer_skips_topk with index_topk_freq /
    index_skip_topk_offset (configs/model_config.py), which reproduces the checkpoint's explicit ``indexer_types``."""
    return max(layer_id - INDEX_SKIP_TOPK_OFFSET + 1, 0) % INDEX_TOPK_FREQ == 0


def dense(layer_id: int) -> bool:
    """Whether target layer ``layer_id`` has the dense MLP (else the MoE)."""
    return layer_id < DENSE_LAYERS


INDEXED_LAYERS = tuple(i for i in range(LAYERS) if indexed(i))
SHARED_LAYERS = tuple(i for i in range(LAYERS) if not indexed(i))


def check_hf_config(c: dict):
    """Assert the HF config is the one these constants describe."""
    want = {'hidden_size': HIDDEN, 'num_hidden_layers': LAYERS, 'first_k_dense_replace': DENSE_LAYERS,
            'vocab_size': VOCAB, 'num_attention_heads': HEADS, 'q_lora_rank': Q_LORA, 'kv_lora_rank': KV_LORA,
            'qk_nope_head_dim': NOPE, 'qk_rope_head_dim': ROPE, 'v_head_dim': V_DIM, 'index_n_heads': INDEX_HEADS,
            'index_head_dim': INDEX_DIM, 'index_topk': INDEX_TOPK, 'index_topk_freq': INDEX_TOPK_FREQ,
            'index_skip_topk_offset': INDEX_SKIP_TOPK_OFFSET,
            'n_routed_experts': EXPERTS, 'num_experts_per_tok': TOP_K, 'moe_intermediate_size': MOE_INTER,
            'n_shared_experts': 1, 'intermediate_size': DENSE_INTER, 'routed_scaling_factor': ROUTED_SCALE,
            'num_nextn_predict_layers': 1}
    bad = {k: (c.get(k), v) for k, v in want.items() if c.get(k) != v}
    assert not bad, f'not GLM-5.3: {bad}'
    assert c.get('index_topk_pattern') is None and c.get('cli_factor', 1) in (None, 1), 'indexed() assumes the freq rule'
    types = c.get('indexer_types')
    if types is not None:
        assert [t == 'full' for t in types] == [indexed(i) for i in range(LAYERS)], 'indexer_types disagree with indexed()'


def parallel_layout() -> dict:
    """This process's parallel layout, read from SGLang's parallel context (after the groups are built)."""
    from sglang.srt.runtime_context import get_parallel
    p = get_parallel()
    return {'tp': p.tp_size, 'dp': p.attn_dp_size, 'attn_tp': p.attn_tp_size, 'moe_tp': p.moe_tp_size,
            'moe_ep': p.moe_ep_size, 'dense_tp': p.moe_dense_tp_size, 'attn_cp': p.attn_cp_size}


def check_parallel(layout: dict):
    """Why ``layout`` is not the one the constants describe, or None."""
    want = {'tp': TP, 'dp': DP, 'attn_tp': ATTN_TP, 'moe_tp': MOE_TP, 'moe_ep': 1, 'dense_tp': DENSE_TP, 'attn_cp': 1}
    bad = {k: (layout.get(k), v) for k, v in want.items() if layout.get(k) != v}
    return f'parallel layout {bad}' if bad else None


def server_args():
    try:
        from sglang.srt.runtime_context import get_server_args
    except ImportError:
        from sglang.srt.server_args import get_global_server_args as get_server_args
    return get_server_args()
