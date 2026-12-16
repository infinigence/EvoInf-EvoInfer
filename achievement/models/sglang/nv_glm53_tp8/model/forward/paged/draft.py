"""  DRAFT_EXTEND_V2 (the refresh): B requests x n = k + 1 rows     nvfp4/paged_mtp_draft -> (hidden, selection)
      embedding + enorm | hnorm + the replicated EH projection, the input norm, indexer attention (both caches
      written at out_cache_loc), the seams, the BF16 MoE, shared_head.norm; its top-2048 (physical slots) goes out
      through SGLang's own index share, as the NextN forward publishes its own (IndexTopKShareState.publish: the
      draft-extend seed, rows picked by dsa_seed_topk_select)
  DECODE under the index share (a chain step): one row per request  nvfp4/paged_mtp_chain over the carried selection
      the same step with no indexer, attending over the seed (spec_info.dsa_topk_indices), writing its own MLA row

SGLang's logits processor follows both, as after its own forward. The arguments are what SGLang's DSA backend hands
its kernels, exactly as the tasks' native recordings took them: positions and
out_cache_loc of the ForwardBatch, seq_lens = each request's first row's position (padding rows: SGLang's fill value
1 -- their out_cache_loc is 0, slot 0 being reserved), the backend's real_page_table (one row per request) at the route's
fixed width (route.fit). The chain's selection is copied into a static buffer of ours first (its MLA bakes the pointer
into a captured graph).

What the operators read is glm52's DraftModel (the task benchmark's load_draft), built from SGLang's DeepseekModelNextN
by reference as ops/draft.py does, with the whole draft pools (kv_buffer[0], index_k_with_scale_buffer[0]) and
``eh_proj_full`` (SGLang's replicated [6144, 12288] matrix). Each operator re-lays out its own copy of the BF16 experts
(~2.4 GB per rank each); the full embedding table is gathered once and shared. ``prepare`` is collective; ``warm``
builds every (B, n) plan the graphs will ask for before any capture (model/forward/paged/layers.py).
"""
from __future__ import annotations

import logging
from types import SimpleNamespace

import torch
import torch.distributed as dist

from sglang.srt.distributed import get_tp_group
from sglang.srt.layers.attention.index_topk_share import IndexTopKShareState

from .... import config
from ....ops import ROUTE_CHECK, traced
from ....ops.weights import cos_sin as _cos_sin, full_embedding
from ....ops.registry import load, paged_draft_plan

logger = logging.getLogger(__name__)


def _draft_object(nextn_model, pool, context_len):
    """glm52's DraftModel surface from SGLang's DeepseekModelNextN, over the whole draft pools."""
    tp = get_tp_group()
    assert tp.world_size == config.TP and dist.get_world_size() == config.TP, \
        'the paged MTP operators rendezvous on WORLD: TP8 with no DP / PP is required'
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
    assert dec.input_layernorm.variance_epsilon == config.EPS == dec.post_attention_layernorm.variance_epsilon
    assert tuple(layer.w_kc.shape) == (config.LOCAL_HEADS, config.NOPE, config.KV_LORA)
    assert tuple(layer.w_vc.shape) == (config.LOCAL_HEADS, config.KV_LORA, config.V_DIM)
    wk_weights = (ix.wk_weights_proj.weight if hasattr(ix, 'wk_weights_proj')
                  else torch.cat((ix.wk.weight, ix.weights_proj.weight), 0).to(torch.bfloat16).contiguous())
    assert tuple(wk_weights.shape) == (config.INDEX_DIM + config.INDEX_HEADS, config.HIDDEN)
    # the NextN decoder is the draft pool's one layer (pool layer 0; checkpoint layer 78), both pools whole
    kv = pool.kv_buffer[0]
    assert kv.dtype == torch.uint8 and tuple(kv.shape[1:]) == (1, config.KV_ROW_BYTES), kv.shape
    cache = pool.index_k_with_scale_buffer[0]
    assert cache.dtype == torch.uint8 and cache.shape[1] == config.INDEX_PAGE_BYTES, (cache.dtype, cache.shape)
    layer.kv = kv
    layer.indexer = SimpleNamespace(
        wq_b=SimpleNamespace(weight=ix.wq_b.weight), wk_weights=wk_weights,
        k_norm_w=ix.k_norm.weight, k_norm_b=ix.k_norm.bias, ln_eps=float(ix.k_norm.variance_epsilon),
        gate_scale=float(ix.softmax_scale * ix.n_heads ** -0.5), cache=cache)
    # the BF16 MoE as SGLang leaves it for the trtllm runner (BlockMajorK; the operators unshuffle their own copies)
    e = mlp.experts
    assert mlp.num_fused_shared_experts == 0 and mlp.shared_experts is not None, '--disable-shared-experts-fusion'
    assert e.w13_weight.dtype == torch.bfloat16 and e.w2_weight.dtype == torch.bfloat16
    assert tuple(e.w13_weight.shape) == (config.EXPERTS, config.HIDDEN * 2 // 128, 2 * I, 64), tuple(e.w13_weight.shape)
    assert tuple(e.w2_weight.shape) == (config.EXPERTS, I * 2 // 128, config.HIDDEN, 64), tuple(e.w2_weight.shape)
    layer.mlp = SimpleNamespace(
        router_w=mlp.gate.weight, router_bias=mlp.gate.e_score_correction_bias.float(),
        w13=e.w13_weight, w2=e.w2_weight,
        shared_gate_up=SimpleNamespace(weight=mlp.shared_experts.gate_up_proj.weight),
        shared_down=SimpleNamespace(weight=mlp.shared_experts.down_proj.weight))

    d = SimpleNamespace()
    d.tp = SimpleNamespace(rank=r, world=tp.world_size, group=tp)
    d.layer, d.device = layer, dev
    d.cfg = SimpleNamespace(hidden=config.HIDDEN, routed_scale=config.ROUTED_SCALE, index_topk=config.INDEX_TOPK,
                            q_lora=config.Q_LORA, kv_lora=config.KV_LORA, rope=config.ROPE, nope=config.NOPE,
                            v_dim=config.V_DIM)
    d.local_heads, d.eps, d.softmax_scale = config.LOCAL_HEADS, config.EPS, float(attn.scaling)
    d.enorm, d.hnorm, d.head_norm = nextn_model.enorm.weight, nextn_model.hnorm.weight, nextn_model.shared_head.norm.weight
    eh = nextn_model.eh_proj.weight                                  # nn.Linear [6144, 12288], replicated
    assert tuple(eh.shape) == (config.HIDDEN, 2 * config.HIDDEN) and eh.dtype == torch.bfloat16, eh.shape
    d.eh_proj_full = eh
    cols = 2 * config.HIDDEN // config.TP
    d.eh_proj = eh[:, r * cols:(r + 1) * cols]                        # the K-shard, as the task's draft carries it
    d.cos_sin = _cos_sin(attn.rotary_emb, context_len + config.PAGE_SIZE, dev)
    d.embed = full_embedding(nextn_model.embed_tokens)
    return d


class PagedDraftRoute:
    """paged_mtp_draft / paged_mtp_chain bound over the NextN model (collective). ``lm``: GlmMoeDsaForCausalLMNextN;
    ``width``: the block-table width every call gets (route.fit); ``req_to_token``: SGLang's, for GLM53_ROUTE_CHECK."""

    def __init__(self, lm, policy, pool, context_len, width, req_to_token=None):
        self.lm, self.width, self.refresh, self.chain, self.calls = lm, width, None, None, {}
        self.req_to_token, self.checked = req_to_token, 0
        share = bool(getattr(lm.config, 'index_share_for_mtp_iteration', False))
        names = paged_draft_plan(policy, share)
        if not any(names):
            return
        self.draft = _draft_object(lm.model, pool, context_len)
        ops = []
        for name in names:
            if name is None:
                ops.append(None)
                continue
            module, _ = load(name)
            module.prepare(self.draft)                                   # collective: every rank, same order
            ops.append(SimpleNamespace(name=name, module=module, run=module.run.__wrapped__))
            logger.info('nv_glm53_tp8 draft: %s prepared', name)
        self.refresh, self.chain = ops
        self.chain_sel = self.chain_table = None

    @property
    def bound(self):
        return {op.name: [config.MTP_LAYER] for op in (self.refresh, self.chain) if op is not None}

    @staticmethod
    def _seq_lens(positions, out_cache_loc, B, n):
        """Each request's first row's position; SGLang's fill value 1 on its padding rows (slot 0)."""
        first = positions.view(B, n)[:, 0]
        return torch.where(out_cache_loc.view(B, n)[:, 0] == 0, 1, first).to(torch.int32)

    def _batch(self, positions, forward_batch, B, n):
        from sglang.srt.model_executor.forward_context import get_attn_backend
        from .route import check_batch, fit
        table = getattr(getattr(get_attn_backend(), 'forward_metadata', None), 'real_page_table', None)
        if table is None:
            return None
        M = B * n
        if n > 1 and table.shape[0] >= M:                # expanded: one row per token, a request's n rows repeat
            table = table[:M:n]
        loc = forward_batch.out_cache_loc.to(torch.int64)
        out = (positions.to(torch.int64), loc, self._seq_lens(positions, loc, B, n), fit(table[:B], self.width))
        if ROUTE_CHECK:
            check_batch(self, forward_batch, n, *out)
        return out

    def forward(self, input_ids, positions, forward_batch):
        """The NextN model's forward when this route serves it, else None."""
        fb, M = forward_batch, input_ids.shape[0]
        mode, B = fb.forward_mode, fb.batch_size
        if B < 1 or B > config.PAGED_MAX_REQUESTS or M % B:
            return None
        if self.refresh is not None and mode.is_draft_extend_v2() and M // B in config.PAGED_VERIFY_N:
            return self.refresh_forward(input_ids, positions, fb, B, M // B)
        carried = fb.reuse_dsa_topk_indices and fb.spec_info.dsa_topk_indices is not None
        if self.chain is not None and mode.is_decode() and carried and M == B:
            return self.chain_forward(input_ids, positions, fb, B)
        return None

    def _fired(self, op, M, B, mode):
        n = self.calls[op.name] = self.calls.get(op.name, 0) + 1
        if n == 1 and ROUTE_CHECK:
            logger.info('nv_glm53_tp8 %s fired: M=%d B=%d mode=%s', op.name, M, B, mode.name)

    def refresh_forward(self, input_ids, positions, forward_batch, B, n):
        batch = self._batch(positions, forward_batch, B, n)
        if batch is None:
            return None
        op = self.refresh
        self._fired(op, B * n, B, forward_batch.forward_mode)
        # [draft refresh, fused, paged] eh, indexer attention, the seams, the BF16 MoE, shared_head.norm
        hidden, selection = traced(f'{op.name}', lambda: op.run(
            self.draft, input_ids.to(torch.int64), batch[0], forward_batch.spec_info.hidden_states, *batch[1:]),
            ids=input_ids, positions=batch[0], out_cache_loc=batch[1], seq_lens=batch[2], block_table=batch[3])
        share = IndexTopKShareState.from_mtp_carry(forward_batch)
        if share.should_publish:
            share.update(selection)
            share.publish()
        return self.lm.logits_processor(input_ids, hidden, self.lm.lm_head, forward_batch)

    def chain_forward(self, input_ids, positions, forward_batch, B):
        if self.chain_table is None:
            self.chain_table = torch.zeros(config.PAGED_MAX_REQUESTS, self.width or 1, dtype=torch.int32,
                                           device=input_ids.device)
        loc = forward_batch.out_cache_loc.to(torch.int64)
        batch = (positions.to(torch.int64), loc, self._seq_lens(positions, loc, B, 1), self.chain_table[:B])
        if ROUTE_CHECK:
            from .route import check_batch
            check_batch(self, forward_batch, 1, *batch, own_rows=None)
        op = self.chain
        self._fired(op, B, B, forward_batch.forward_mode)
        if self.chain_sel is None:
            self.chain_sel = torch.full((config.PAGED_MAX_REQUESTS, config.INDEX_TOPK), -1, dtype=torch.int32,
                                        device=input_ids.device)
        sel = self.chain_sel[:B]
        sel.copy_(forward_batch.spec_info.dsa_topk_indices.reshape(-1, config.INDEX_TOPK)[:B])
        # [draft chain step, fused, paged] the same step over the carried seed: no indexer, its own MLA row written
        hidden = traced(f'{op.name}', lambda: op.run(
            self.draft, input_ids.to(torch.int64), batch[0], forward_batch.spec_info.hidden_states, *batch[1:], sel),
            ids=input_ids, positions=batch[0], out_cache_loc=batch[1], seq_lens=batch[2], block_table=batch[3],
            selection=sel)
        return self.lm.logits_processor(input_ids, hidden, self.lm.lm_head, forward_batch)

    def warm(self, bs, n):
        """Every refresh (B, n) and chain (B, 1) plan built now, eagerly, in SGLang's padding form (collective)."""
        dev = self.draft.device
        W = self.width
        g = torch.Generator(device=dev).manual_seed(0)       # replicated, real-looking (model/forward/paged/layers.py warm)
        for B in bs:
            # the chain takes the refresh's selection (its first row per request), as the index share carries it in
            # a round: never an all -1 seed (model/forward/paged/layers.py warm)
            seed = torch.full((B, config.INDEX_TOPK), -1, dtype=torch.int32, device=dev)
            for op, rows in ((self.refresh, n), (self.chain, 1)):
                if op is None:
                    continue
                M = B * rows
                logger.info('nv_glm53_tp8 draft warm: %s B=%d M=%d', op.name, B, M)
                args = (torch.zeros(M, dtype=torch.int64, device=dev), torch.zeros(M, dtype=torch.int64, device=dev),
                        torch.randn(M, config.HIDDEN, generator=g, device=dev).to(torch.bfloat16),
                        torch.zeros(M, dtype=torch.int64, device=dev), torch.ones(B, dtype=torch.int32, device=dev),
                        torch.zeros(B, W, dtype=torch.int32, device=dev))
                if op is self.chain:
                    op.run(self.draft, *args, seed)
                else:
                    seed = op.run(self.draft, *args)[1].view(B, rows, config.INDEX_TOPK)[:, 0].clone()
                    logger.info('nv_glm53_tp8 draft warm: seed valid entries per request %s',
                                (seed >= 0).sum(1)[:4].tolist())
                torch.cuda.synchronize(dev)
        dist.barrier()
        logger.info('nv_glm53_tp8 draft warmed: refresh n=%d, chain, B in %s at block-table width %d', n, list(bs), W)
