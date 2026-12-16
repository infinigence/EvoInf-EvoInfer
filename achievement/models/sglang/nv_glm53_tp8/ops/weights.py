"""Every tensor below is one SGLang already holds after load_weights / process_weights_after_loading; nothing is
re-quantized here. What the operators want and where SGLang keeps it (0.5.19, models/deepseek_v2.py,
layers/attention/dsa/dsa_indexer.py, layers/quantization/modelopt_quant.py, models/deepseek_nextn.py):

  attention (attn_full / attn_noidx / noidx_layer / mtp_*)
    qkv      self_attn.fused_qkv_a_proj_with_mqa.weight   BF16 [2624, 6144], replicated
    q_b      self_attn.q_b_proj.weight                    BF16 [2048, 2048] per rank (column cut)
    o_proj   self_attn.o_proj.weight                      BF16 [6144, 2048] per rank (row cut)
    q_norm / k_norm   self_attn.q_a_layernorm.weight / kv_a_layernorm.weight
    w_kc / w_vc       self_attn.w_kc / w_vc               built from kv_b_proj in load_weights; OMOE wants
                                                          [8, 192, 512] K-major and [8, 512, 256] -- check layout
    cos_sin  self_attn.rotary_emb.cos_sin_cache           OMOE: fp32 [cap, 64] cos(32) | sin(32), is_neox=False --
                                                          check dtype / rows
    indexer  self_attn.indexer.{wq_b.weight, cat(wk.weight, weights_proj.weight), k_norm.weight/.bias (fp32),
                                k_norm.variance_epsilon, softmax_scale * n_heads ** -0.5 (gate_scale)}
    norm_in  input_layernorm.weight (attn_noidx, noidx_layer), post_attention_layernorm.weight (noidx_layer),
             the NEXT layer's input_layernorm.weight (noidx_layer)
  moe (moe_nvfp4, after ModelOptNvFp4FusedMoEMethod.process_weights_after_loading for flashinfer_trtllm)
    mlp.gate.weight (BF16), mlp.gate.e_score_correction_bias (fp32), mlp.experts.{w13_input_scale_quant (= 1/a1),
    w13_weight, w13_weight_scale, w2_weight, w2_weight_scale, g1_scale_c, g1_alphas, g2_alphas},
    mlp.shared_experts.gate_up_proj.weight (BF16 [512, 6144], gate|up), mlp.shared_experts.down_proj.weight
    -> requires --disable-shared-experts-fusion (the operator wants the BF16 shared expert separate)
  ffn (ffn_fp8, ModelOptFp8LinearMethod)
    mlp.gate_up_proj.weight.t() (contiguous [3072, 6144] e4m3), .weight_scale, .input_scale; mlp.down_proj likewise
  draft (mtp_draft / mtp_chain, DeepseekModelNextN)
    model.embed_tokens (needs the FULL table: SGLang's is vocab-sharded -> all_gather once at prepare),
    model.enorm / hnorm / eh_proj (ROW cut to [6144, 1536] per rank: SGLang keeps it replicated -> slice),
    model.shared_head.norm, the decoder layer's attention / indexer as above, its BF16 experts as plain
    up|gate [E, 512, 6144] / [E, 6144, 256] per rank (mtp_draft re-packs them itself)

Each route's binders (nv_glm53_tp8/ops) still build their operator's dicts / namespaces themselves, the cache views
included; what every route shares moves here as a second route needs it.
"""
from __future__ import annotations

import torch

from .. import config


def cos_sin(rotary_emb, capacity, device):
    """fp32 [capacity, 64]: cos(32) | sin(32) per position, SGLang's own table recomputed at full precision; with
    GLM53_MEMFIX one table per rotary configuration, prefix views for smaller capacities (mem/memfix.py)."""
    from ..mem.memfix import MEMFIX, cached_cos_sin
    if MEMFIX:
        return cached_cos_sin(_cos_sin, rotary_emb, capacity, device)
    return _cos_sin(rotary_emb, capacity, device)


def _cos_sin(rotary_emb, capacity, device):
    table = rotary_emb._compute_cos_sin_cache()
    assert table.shape[1] == config.ROPE, table.shape
    if table.shape[0] < capacity:
        # the capacity's spare page past a context of max_position_embeddings: rows no position ever reads
        assert capacity - table.shape[0] <= config.PAGE_SIZE, (table.shape, capacity)
        table = torch.cat((table, table.new_zeros(capacity - table.shape[0], table.shape[1])))
    return table[:capacity].to(torch.float32).to(device).contiguous()


def full_embedding(embed):
    """The whole [vocab, hidden] table from the vocab-parallel shards (collective over the TP group, once at bind)."""
    import torch.distributed as dist
    from sglang.srt.distributed import get_tp_group
    tp = get_tp_group()
    shard = embed.weight.data                                    # [per-rank padded rows, hidden]
    parts = [torch.empty_like(shard) for _ in range(tp.world_size)]
    dist.all_gather(parts, shard.contiguous(), group=tp.device_group)
    # the vocab is a multiple of the padding (154880 = 2420 x 64) and of TP, so the shards tile it with no padding
    # rows in between: rank r holds rows [r * 19360, (r + 1) * 19360)
    assert embed.num_embeddings_per_partition * tp.world_size == config.VOCAB, \
        (embed.num_embeddings_per_partition, 'padded vocab shards: drop each shard\'s padding before concatenating')
    full = torch.cat(parts, 0).contiguous()
    assert tuple(full.shape) == (config.VOCAB, config.HIDDEN) and full.dtype == torch.bfloat16, full.shape
    return full
