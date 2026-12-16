"""  DRAFT_EXTEND_V2   B = 1 .. config.MTP_MAX_BS requests x 6 rows, inside the draft-extend runner's CUDA-graph capture
                    (and its warm-up): begin_forward, then run(draft, ids, positions, prev_hidden, out_cache_loc,
                    seq_lens, block_table) -> (hidden, selection); the selection goes where SGLang's NextN forward puts
                    its top-k (spec_info.dsa_seed_topk_capture through dsa_seed_topk_select; dsa_topk_indices when the
                    batch reuses it)
  DECODE            B = 1 .. config.MTP_MAX_BS requests x 1 row, a draft decode step inside the draft runner's capture,
                    over spec_info.dsa_topk_indices (the seed): run(..., selection) -> hidden

  seq_lens          extend: each request's committed length before the verify (SGLang hands the draft extend
                    seq_lens + 6; padding requests carry the fill value: clamped to 1, as the benchmark pads); decode:
                    ForwardBatch.seq_lens, the committed length after the verify, one metadata for the round's steps
  block_table       req_to_token[req_pool_indices, ::PAGE] // PAGE: [B, ceil(context / 64)] int32, the pages of each
                    request (static width: the graph's)

Every other forward (eager, prefill / extend, wider graphs, idle) is SGLang's NextN forward on every rank -- the
choice depends on the graph width and mode only, so the ranks agree. The BF16 experts come back to the checkpoint's
layout (up rows | gate rows, [E, 1024, 6144] / [E, 6144, 512]) from FlashInfer's TRT-LLM layout SGLang leaves
(unquant.py UnquantizedFusedMoEMethod: the w3/w1 row permutation and the 128-byte BlockMajorK blocks) for the
operators' prepare only; the copies are dropped after it.

Draft fixmem (``GLM53_DRAFT_FIXMEM``, on unless ``0``): the experts are held once. Both operators re-lay the experts
out the same way (64 gate | 64 up rows per W13 tile, [rows / 128][K / 64][128][64] tiles; the extend's W1t carries the
shared expert's 8 tiles after the routed ones, the chain's does not) -- checked bit for bit per expert at bind --, so
the chain's prepare is handed views of the extend's W1t / W2t instead of making its own. And SGLang's own copy of the
routed experts (w13_weight / w2_weight, FlashInfer's layout) is released: its parameters point at a zero-stride
placeholder of the same shape, and before each NextN forward SGLang runs itself (prefill / extend, idle, eager) the
two tensors are rebuilt exactly from the W1t / W2t tiles (one gather each, ``_Experts``; checked bit for bit against
SGLang's tensors at bind, before the release) into transient tensors that are dropped after the forward. Released only
when every draft CUDA-graph width is one the operators serve (config.MTP_MAX_BS): a wider graph would capture
SGLang's forward.

The non-expert weights, also under ``GLM53_DRAFT_FIXMEM``: every weight the chain's prepare re-lays out (dpc/gemm2
.block_weight) that is bit for bit a tensor -- or an aligned slice of one -- the extend already holds is handed that
tensor instead (eh_proj, q_b, w_kc, w_vc, o_proj, the 64-row q_a | kv_a and eh_proj slice); and SGLang's own NextN
eh_proj and attention tensors (fused_qkv_a, q_b, kv_b_proj, w_kc, w_vc, o_proj, the indexer's wq_b / wk_weights_proj)
are released like the experts: rebuilt exactly from the extend's tiled copies (ops/fixmem.py's fast restores on the
extend's dp4_attn_idx layer, ops/untile.py for eh_proj; checked bit for bit at bind) into a transient scratch around
every NextN forward SGLang runs itself.
"""
from __future__ import annotations

import logging
from types import SimpleNamespace

import torch

from .. import config
from .adapters import _check_norm, _layer

logger = logging.getLogger(__name__)

# the draft's one copy of each weight (GLM53_DRAFT_FIXMEM, GLM53_DRAFT_FIXMEM_GLUE): mem/draft_fixmem.py
from ..mem.draft_fixmem import (DRAFT_FIXMEM, DRAFT_FIXMEM_GLUE, _Dedup, _Experts, _Glue,  # noqa: E402,F401
                                _pool, _unshuffle_experts)


class DraftOps:
    """The bound draft operators over the draft runner's NextN model (``nextn``: DeepseekModelNextN)."""

    def __init__(self, nextn, runner, ops):
        from sglang.srt.distributed import get_tp_group
        assert runner is not None, 'the draft operators bind to the draft KV pools: no model runner at bind'
        self.nextn, self.ops, self.calls = nextn, ops, {k: 0 for k in ops}
        self.restores = {}                  # (mode, bs, capturing) -> NextN restores (sglang_forward)
        self.req_to_token = runner.req_to_token_pool.req_to_token
        dec = nextn.decoder
        attn, mlp = dec.self_attn, dec.mlp
        pool = runner.token_to_kv_pool
        cos_sin = attn.rotary_emb.cos_sin_cache
        assert cos_sin.dtype == torch.float32 and cos_sin.shape[1] == config.ROPE, cos_sin.shape
        assert abs(float(attn.scaling) - config.SOFTMAX_SCALE) < 1e-9, attn.scaling
        # the draft pool holds the NextN layer alone (its layer index: the pool's start_layer, not 78)
        assert len(pool.kv_buffer) == 1, len(pool.kv_buffer)
        w = _layer(attn, pool, pool.start_layer, True, cos_sin)
        w.layer_id = config.MTP_LAYER
        H = config.HIDDEN
        embed = nextn.embed_tokens.weight
        assert embed.dtype == torch.bfloat16 and embed.shape[1] == H and embed.is_contiguous(), \
            ('the NextN embedding is not whole on every rank', embed.dtype, tuple(embed.shape))
        eh = nextn.eh_proj.weight
        assert eh.dtype == torch.bfloat16 and tuple(eh.shape) == (H, 2 * H), (eh.dtype, tuple(eh.shape))
        e, g, s = mlp.experts, mlp.gate, mlp.shared_experts
        w13, w2 = _unshuffle_experts(e)
        router = g.weight if g.weight.dtype == torch.bfloat16 else g.weight.to(torch.bfloat16)
        assert tuple(router.shape) == (config.EXPERTS, H), tuple(router.shape)
        sgu, sd = s.gate_up_proj.weight, s.down_proj.weight
        assert sgu.dtype == sd.dtype == torch.bfloat16 and sd.shape[0] == H, (sgu.dtype, tuple(sd.shape))
        w.mlp = SimpleNamespace(router_w=router.contiguous(), router_bias=g.e_score_correction_bias.float(),
                                w13=w13, w2=w2, shared_gate_up=sgu, shared_down=sd)
        w.embed, w.eh_proj = embed, eh
        w.enorm = _check_norm(nextn.enorm, 'NextN enorm')
        w.hnorm = _check_norm(nextn.hnorm, 'NextN hnorm')
        w.norm_in = _check_norm(dec.input_layernorm, 'NextN input_layernorm')
        w.norm_post = _check_norm(dec.post_attention_layernorm, 'NextN post_attention_layernorm')
        w.head_norm = _check_norm(nextn.shared_head.norm, 'NextN shared_head.norm')
        w.eps, w.moe, w.bound = config.EPS, None, None
        tp = get_tp_group()
        assert tp.world_size == config.TP, tp.world_size
        self.draft = SimpleNamespace(
            rank=tp.rank_in_group, world=tp.world_size, device=torch.device('cuda', torch.cuda.current_device()),
            comm=None, group=tp.device_group, cpu_group=tp.cpu_group, group_name=tp.cpu_group.group_name, layer=w,
            cos_sin=cos_sin, eps=config.EPS, softmax_scale=float(attn.scaling), router_top_k=config.TOP_K,
            kv=w.kv, index_cache=w.index_cache)
        self.experts = self.glue = None
        shared = None                           # the extend's (W1t, W2t), handed to the chain (DRAFT_FIXMEM)
        ext = None                              # the extend's operator module (its tensors: the chain's dedupe pool)
        for name, (op, _) in ops.items():
            if hasattr(op, 'prepare'):
                if name == 'mtp_chain' and shared is not None:
                    self._prepare_chain_on(op, shared, w13, w2, sgu, sd, ext)
                else:
                    op.prepare(self.draft)
            torch.cuda.synchronize()
            if name == 'mtp_extend' and DRAFT_FIXMEM:
                st = op._ST.get('st')
                shared = (st.W1t, st.W2t) if st is not None else None
                ext = op if st is not None else None
            logger.info('nv_glm53_dp4tp4 draft: %s prepared (rank %d)', name, self.draft.rank)
        w.mlp.w13 = w.mlp.w2 = None             # the operators hold their own re-laid-out copies
        del w13, w2
        torch.cuda.empty_cache()
        # every DP rank takes the same graph-or-eager decision for the draft forwards (ops/draft_sync.py)
        from . import draft_sync
        draft_sync.install()
        if DRAFT_FIXMEM and shared is not None:
            self._release_experts(e, shared, runner)
        if DRAFT_FIXMEM_GLUE and ext is not None:
            self._release_glue(nextn, attn, ext, runner)

    def _prepare_chain_on(self, op, shared, w13, w2, sgu, sd, ext=None):
        """The chain's prepare with its pack_experts handed views of the extend's W1t / W2t (its own layout, checked
        bit for bit per expert against what its pack_experts would make from the same weights)."""
        MOE = op.MOE
        W1t, W2t = shared
        E, G1T = MOE.E, MOE.G1T
        H, I = config.HIDDEN, config.MOE_INTER // config.TP
        for ex in range(E):
            up, gate = w13[ex, :I], w13[ex, I:]
            gated = torch.stack((gate.reshape(G1T, 64, H), up.reshape(G1T, 64, H)), dim=1).reshape(2 * I, H)
            ok = (torch.equal(MOE.tile_rows(gated), W1t[G1T * ex: G1T * (ex + 1)])
                  and torch.equal(MOE.tile_rows(w2[ex]), W2t[48 * ex: 48 * (ex + 1)]))
            assert ok, f'draft fixmem: expert {ex}: the chain\'s tiles differ from the extend\'s'
        assert torch.equal(MOE.tile_rows(sd.contiguous()), W2t[48 * E:]), 'draft fixmem: shared expert W2 tiles'
        own = MOE.pack_experts
        MOE.pack_experts = lambda mlp, dev: (W1t[:E * G1T], W2t)
        G2 = getattr(op, 'G2', None)
        own_blk = getattr(G2, 'block_weight', None)
        dedup = _Dedup(_pool(ext, skip=(W1t, W2t))) if DRAFT_FIXMEM_GLUE and ext is not None and own_blk is not None \
            else None
        if dedup is not None:
            G2.block_weight = lambda w, *a, **k: dedup(own_blk(w, *a, **k))
        try:
            op.prepare(self.draft)
        finally:
            MOE.pack_experts = own
            if dedup is not None:
                G2.block_weight = own_blk
        logger.info('nv_glm53_dp4tp4 draft fixmem: mtp_chain reads mtp_extend\'s expert tiles (%.2f GiB not copied)',
                    (W1t[:E * G1T].numel() + W2t.numel()) * 2 / 2**30)
        if dedup is not None:
            torch.cuda.empty_cache()
            logger.info('nv_glm53_dp4tp4 draft fixmem: mtp_chain shares %d of its %d other weights with mtp_extend '
                        '(%.3f GiB not copied; kept: %s)', dedup.shared, dedup.seen, dedup.saved / 2**30,
                        ', '.join(dedup.kept) or 'none')

    @staticmethod
    def _graph_max(runner):
        """The widest draft CUDA graph the server captures (the decode graphs' max batch: the draft decode and draft
        extend runners capture the same widths), or None when it cannot be read."""
        from .adapters import _graph_bs
        bs = _graph_bs(runner)
        if bs:
            return max(bs)
        sa = getattr(runner, 'server_args', None)
        if sa is None:
            sa = config.server_args()
        cfg = getattr(sa, 'cuda_graph_config', None)
        dec = cfg.get('decode') if isinstance(cfg, dict) else getattr(cfg, 'decode', None)
        for v in ((dec.get('max_bs') if isinstance(dec, dict) else getattr(dec, 'max_bs', None)),
                  getattr(sa, 'cuda_graph_max_bs_decode', None), getattr(sa, 'cuda_graph_max_bs', None)):
            if v:
                return int(v)
        return None

    def _release_experts(self, experts, shared, runner):
        widest = self._graph_max(runner)
        if widest is None or widest > config.MTP_MAX_BS:
            logger.warning('nv_glm53_dp4tp4 draft fixmem: draft graphs up to %s requests exceed the operators\' %d: '
                           'SGLang\'s experts kept', widest, config.MTP_MAX_BS)
            return
        x = _Experts(experts, *shared)
        x.check()
        gib = x.release()
        self.experts = x
        logger.info('nv_glm53_dp4tp4 draft fixmem: SGLang\'s NextN experts released (%.2f GiB), rebuilt for its own '
                    'forwards; checked bit for bit', gib)

    def _release_glue(self, nextn, attn, ext, runner):
        """SGLang's NextN eh_proj and attention tensors released (see the module docstring), when every draft graph
        width is one the operators serve and every tensor rebuilds exactly from the extend's copies."""
        widest = self._graph_max(runner)
        if widest is None or widest > config.MTP_MAX_BS:
            logger.warning('nv_glm53_dp4tp4 draft fixmem: draft graphs up to %s requests exceed the operators\' %d: '
                           'SGLang\'s NextN attention kept', widest, config.MTP_MAX_BS)
            return
        st = ext._ST.get('st')
        lay = getattr(getattr(ext, 'attn', None), '_LAYERS', {}).get(0)
        if st is None or lay is None or not hasattr(attn.indexer, 'wk_weights_proj'):
            logger.warning('nv_glm53_dp4tp4 draft fixmem: no extend attention copy to rebuild from: SGLang\'s NextN '
                           'attention kept')
            return
        g = _Glue(nextn, attn, lay, st.w_eh)
        why = g.check()
        if why is not None:
            logger.warning('nv_glm53_dp4tp4 draft fixmem: %s: SGLang\'s NextN attention kept', why)
            return
        gib = g.release(self.draft.layer, st.lay)
        self.glue = g
        logger.info('nv_glm53_dp4tp4 draft fixmem: SGLang\'s NextN eh_proj + attention released (%.2f GiB), rebuilt '
                    'for its own forwards; checked bit for bit', gib)

    def sglang_forward(self, orig, *args):
        """SGLang's NextN forward, its released experts and attention rebuilt for it and dropped after
        (synchronized: the transient tensors go back to the allocator only once every kernel reading them is done).
        Inside a CUDA-graph capture the rebuilt tensors stay, owned by the graph (never expected: see
        _release_experts)."""
        held = [x for x in (self.experts, self.glue) if x is not None]
        if not held:
            return orig(*args)
        fb = args[2] if len(args) > 2 else None
        key = (getattr(getattr(fb, 'forward_mode', None), 'name', '?'), int(getattr(fb, 'batch_size', -1) or -1),
               torch.cuda.is_current_stream_capturing())
        self.restores[key] = self.restores.get(key, 0) + 1
        n = sum(self.restores.values())
        if n == 1 or n % 200 == 0:
            logger.warning('nv_glm53_dp4tp4 draft fixmem: %d NextN restores so far (draft forwards the operators '
                           'declined); by (mode, bs, capturing): %s', n,
                           dict(sorted(self.restores.items(), key=lambda kv: -kv[1])[:8]))
        kept = [x.restore() for x in held]
        try:
            return orig(*args)
        finally:
            if torch.cuda.is_current_stream_capturing():
                for x, k in zip(held, kept):
                    x.pinned.append(k)
                logger.warning('nv_glm53_dp4tp4 draft fixmem: SGLang\'s NextN forward captured: its rebuilt weights '
                               'pinned (%d)', len(held[0].pinned))
            else:
                torch.cuda.current_stream().synchronize()
                for x in held:
                    x.drop()
                del kept

    def _table(self, fb, B):
        P = config.PAGE_SIZE
        rows = self.req_to_token[fb.req_pool_indices[:B]]
        return (rows[:, ::P] // P).to(torch.int32)

    def forward(self, input_ids, positions, fb):
        """The served call's hidden, or None (SGLang's NextN forward)."""
        from sglang.srt.model_executor.runner_utils.capture_mode import get_is_capture_mode
        if not get_is_capture_mode():
            return None
        mode, B, M = fb.forward_mode, fb.batch_size, input_ids.shape[0]
        if not 1 <= B <= config.MTP_MAX_BS:
            return None
        si, d = fb.spec_info, self.draft
        if mode.is_draft_extend_v2() and 'mtp_extend' in self.ops and M == config.DRAFT_TOKENS * B:
            op, rows = self.ops['mtp_extend']
            if M not in rows:
                return None
            seq = (fb.seq_lens[:B] - config.DRAFT_TOKENS).clamp_min(1).to(torch.int32)
            table, pos, loc = self._table(fb, B), positions.to(torch.int64), fb.out_cache_loc.to(torch.int64)
            if hasattr(op, 'begin_forward'):
                op.begin_forward(d, pos, loc, seq, table)
            from .debug import hangtrace
            hangtrace.bump(hangtrace.EXT_BEGIN)
            hidden, sel = op.run(d, input_ids, pos, si.hidden_states[:M], loc, seq, table)
            hangtrace.bump(hangtrace.EXT_END)
            # SGLang 0.5.23's own hand-off of the NextN selection (DeepseekModelNextN.forward's index_topk_share
            # .publish()): dsa_topk_indices when reused, the seed buffer through write_mtp_seed (the backend's
            # prepare_mtp_seed_indices included)
            from sglang.srt.layers.attention.index_topk_share import IndexTopKShareState
            IndexTopKShareState(fb, sel).publish()
            self._fired('mtp_extend', B)
            return hidden
        if mode.is_decode() and 'mtp_chain' in self.ops and M == B:
            op, rows = self.ops['mtp_chain']
            seed = si.dsa_topk_indices
            if M not in rows or not fb.reuse_dsa_topk_indices or seed is None:
                return None
            from .debug import hangtrace
            hangtrace.bump(hangtrace.CHAIN_BEGIN)
            hidden = op.run(d, input_ids, positions.to(torch.int64), si.hidden_states[:M],
                            fb.out_cache_loc.to(torch.int64), fb.seq_lens[:B].to(torch.int32), self._table(fb, B),
                            seed[:B])
            hangtrace.bump(hangtrace.CHAIN_END)
            self._fired('mtp_chain', B)
            return hidden
        return None

    def _fired(self, role, B):
        self.calls[role] += 1
        if self.calls[role] == 1:
            logger.info('nv_glm53_dp4tp4 draft: %s served a graph of %d requests', role, B)
