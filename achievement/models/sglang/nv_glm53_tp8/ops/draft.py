"""nvfp4/mtp_draft in place of SGLang's NextN forward for the draft extend (EAGLE v2's DRAFT_EXTEND_V2)."""
from __future__ import annotations

import logging
from types import SimpleNamespace

import torch
import torch.distributed as dist

from sglang.srt.distributed import get_tp_group

from .. import config
from ..mem import layout
from ..model.forward import route
from .registry import chain_plan, draft_plan, load
from . import ROUTE_CHECK
from .weights import cos_sin as _cos_sin, full_embedding as _full_embedding

logger = logging.getLogger(__name__)


def _draft_object(nextn_model, pool, capacity):
    tp = get_tp_group()
    assert tp.world_size == config.TP and dist.get_world_size() == config.TP, \
        'mtp_draft rendezvous on WORLD: TP8 with no DP / PP is required'
    dec = nextn_model.decoder
    attn, mlp, ix = dec.self_attn, dec.mlp, dec.self_attn.indexer
    dev = attn.o_proj.weight.device
    r = tp.rank_in_group
    I = config.MOE_INTER // config.TP

    layer = SimpleNamespace()
    layer.qkv = SimpleNamespace(weight=attn.fused_qkv_a_proj_with_mqa.weight)
    layer.q_b = SimpleNamespace(weight=attn.q_b_proj.weight)
    layer.o_proj = SimpleNamespace(weight=attn.o_proj.weight)
    layer.q_norm, layer.k_norm = attn.q_a_layernorm.weight, attn.kv_a_layernorm.weight
    layer.w_kc, layer.w_vc = attn.w_kc, attn.w_vc
    layer.norm_in, layer.norm_post = dec.input_layernorm.weight, dec.post_attention_layernorm.weight
    assert tuple(layer.w_kc.shape) == (config.LOCAL_HEADS, config.NOPE, config.KV_LORA)
    assert tuple(layer.w_vc.shape) == (config.LOCAL_HEADS, config.KV_LORA, config.V_DIM)
    wk_weights = (ix.wk_weights_proj.weight if hasattr(ix, 'wk_weights_proj')
                  else torch.cat((ix.wk.weight, ix.weights_proj.weight), 0).to(torch.bfloat16).contiguous())
    assert tuple(wk_weights.shape) == (config.INDEX_DIM + config.INDEX_HEADS, config.HIDDEN)
    layer.indexer = SimpleNamespace(
        wq_b=SimpleNamespace(weight=ix.wq_b.weight), wk_weights=wk_weights,
        k_norm_w=ix.k_norm.weight, k_norm_b=ix.k_norm.bias, ln_eps=float(ix.k_norm.variance_epsilon),
        gate_scale=float(ix.softmax_scale * ix.n_heads ** -0.5))
    # the draft pool's one layer, at this model's layer id, through the identity views
    kv = pool.kv_buffer[0]
    assert kv.dtype == torch.uint8 and tuple(kv.shape[1:]) == (1, config.KV_ROW_BYTES) and kv.shape[0] >= layout.BASE + capacity
    layer.kv = kv[layout.BASE:layout.BASE + capacity]
    ixc = pool.index_k_with_scale_buffer[0]
    assert ixc.dtype == torch.uint8 and ixc.shape[1] == config.INDEX_PAGE_BYTES and ixc.shape[0] >= 1 + capacity // config.PAGE_SIZE
    layer.indexer.cache = ixc[1:1 + capacity // config.PAGE_SIZE]
    # the BF16 MoE as SGLang leaves it for the trtllm runner (BlockMajorK, unshuffled by the operator's prepare)
    e = mlp.experts
    assert mlp.num_fused_shared_experts == 0 and mlp.shared_experts is not None, '--disable-shared-experts-fusion'
    # BlockMajorK: [E, K*2/128, N, 64] BF16 -- w13 [E, 96, 512, 64] (K = 6144), w2 [E, 4, 6144, 64] (K = 256)
    assert e.w13_weight.dtype == torch.bfloat16 and e.w2_weight.dtype == torch.bfloat16
    assert tuple(e.w13_weight.shape) == (config.EXPERTS, config.HIDDEN * 2 // 128, 2 * I, 64), \
        f'w13 not in trtllm BlockMajorK layout: {tuple(e.w13_weight.shape)}'
    assert tuple(e.w2_weight.shape) == (config.EXPERTS, I * 2 // 128, config.HIDDEN, 64), \
        f'w2 not in trtllm BlockMajorK layout: {tuple(e.w2_weight.shape)}'
    layer.mlp = SimpleNamespace(
        router_w=mlp.gate.weight, router_bias=mlp.gate.e_score_correction_bias.float(),
        w13=e.w13_weight, w2=e.w2_weight,
        shared_gate_up=SimpleNamespace(weight=mlp.shared_experts.gate_up_proj.weight),
        shared_down=SimpleNamespace(weight=mlp.shared_experts.down_proj.weight))
    assert tuple(layer.mlp.shared_gate_up.weight.shape) == (2 * I, config.HIDDEN)
    assert tuple(layer.mlp.shared_down.weight.shape) == (config.HIDDEN, I)

    d = SimpleNamespace()
    d.tp = SimpleNamespace(rank=r, world=tp.world_size, group=tp)
    d.layer, d.device, d.capacity = layer, dev, capacity
    d.cfg = SimpleNamespace(hidden=config.HIDDEN, routed_scale=config.ROUTED_SCALE, index_topk=config.INDEX_TOPK,
                            q_lora=config.Q_LORA, kv_lora=config.KV_LORA, rope=config.ROPE, nope=config.NOPE,
                            v_dim=config.V_DIM)
    d.local_heads, d.eps, d.softmax_scale = config.LOCAL_HEADS, config.EPS, float(attn.scaling)
    d.enorm, d.hnorm, d.head_norm = nextn_model.enorm.weight, nextn_model.hnorm.weight, nextn_model.shared_head.norm.weight
    eh = nextn_model.eh_proj.weight                                  # nn.Linear [6144, 12288], replicated
    assert tuple(eh.shape) == (config.HIDDEN, 2 * config.HIDDEN), eh.shape
    cols = 2 * config.HIDDEN // config.TP
    d.eh_proj = eh[:, r * cols:(r + 1) * cols].contiguous()          # this rank's K-slice [6144, 1536]
    d.cos_sin = _cos_sin(attn.rotary_emb, capacity, dev)
    d.embed = _full_embedding(nextn_model.embed_tokens)
    return d


class DraftStep:
    """The bound draft operators for the NextN model: mtp_draft for the refresh (SGLang's draft extend) and
    mtp_chain for a chain step handed the refresh row's selection (SGLang's draft decode under the index share).
    Both build from the same draft object; each keeps its own re-laid-out weights and seam buffers (~2.4 GB each)."""

    def __init__(self, nextn_model, pool, capacity, policy, share, short=None):
        self.step_name = self.chain_name = None
        self.step = self.chain = None
        self.sliced = None                  # ops/draft_topk.py: mtp_draft's indexer rank-sliced in the long mode
        self.step_rows = self.chain_rows = set()
        names = draft_plan(policy)
        chain_names = chain_plan(policy, share)
        if not names and not chain_names:
            return
        self.draft = _draft_object(nextn_model, pool, capacity)
        if names:
            self.step_name = names[0]
            self.step, rows = load(self.step_name)
            self.step_rows = set(rows)
            self.step.prepare(self.draft)                                # collective: symmetric memory + compile
            logger.info('nv_glm53_tp8 draft: %s prepared for M in %s', self.step_name, sorted(self.step_rows))
            if short is not None:
                from .draft_topk import SlicedSelect
                route.SHORT = short
                self.sliced = SlicedSelect(self.step, self.draft, self.step_rows)   # collective
        if chain_names:
            self.chain_name = chain_names[0]
            self.chain, rows = load(self.chain_name)
            self.chain_rows = set(rows)
            self.chain.prepare(self.draft)                               # collective
            logger.info('nv_glm53_tp8 draft: %s prepared for M in %s', self.chain_name, sorted(self.chain_rows))
        from ..mem import memfix
        if memfix.MEMFIX:
            if self.step is not None and self.chain is not None:
                memfix.share_chain_weights(self.step, self.chain, self.draft)
            memfix.share_embed_shard(nextn_model.embed_tokens, self.draft.embed)
            self.draft.eh_proj = None            # the K-slice both prepares packed from: never read after them
            memfix.CANON.report('after the target warm-up (its attention plans built)')
            memfix.release('draft operators bound')
        self.calls = self.chain_calls = 0
        self.chain_sel = None

    @property
    def bound(self):
        return {n: [config.MTP_LAYER] for n in (self.step_name, self.chain_name) if n}

    def run(self, ids, positions, prev_hidden, forward_batch):
        self.calls += 1
        if self.calls == 1 and ROUTE_CHECK:
            logger.info('nv_glm53_tp8 %s fired: M=%d mode=%s', self.step_name, ids.numel(), forward_batch.forward_mode.name)
        # [draft step, fused] eh glue, the three seams, attention with its indexer, the BF16 MoE, shared_head.norm
        pos = positions.to(torch.int64)
        if self.sliced is not None:
            self.sliced.pos = pos            # the wrapped score / top-k launches take the positions as a tensor
        out = self.step.run(self.draft, ids.to(torch.int64), pos, prev_hidden)
        return out, self.step.selection(self.draft, ids.numel())

    def run_chain(self, ids, positions, prev_hidden, slots, forward_batch):
        """``slots``: the carried row's top-2048 as SGLang keeps it (physical slots, -1 padded; under the draft-decode
        graph the runner's static buffer). The operator's MLA reads the selection pointer baked at capture, so the
        positions go into one static buffer of ours by a captured copy."""
        self.chain_calls += 1
        if self.chain_calls == 1 and ROUTE_CHECK:
            logger.info('nv_glm53_tp8 %s fired: M=%d mode=%s', self.chain_name, ids.numel(), forward_batch.forward_mode.name)
        M = ids.numel()
        if self.chain_sel is None:
            self.chain_sel = torch.full((max(self.chain_rows), config.INDEX_TOPK), -1, dtype=torch.int32,
                                        device=ids.device)
        sel = self.chain_sel[:M]
        sel.copy_(torch.where(slots >= 0, slots - layout.BASE, slots).view(M, config.INDEX_TOPK))
        # [chain step, fused] the same step over the handed selection, no indexer, this step's MLA row written
        return self.chain.run(self.draft, ids.to(torch.int64), positions.to(torch.int64), prev_hidden, sel)
