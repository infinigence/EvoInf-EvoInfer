"""The paged route: the fused operators bound on SGLang's own modules, over SGLang's own paged KV.

Nothing of the KV is ours: SGLang's PagedTokenToKVPoolAllocator places the tokens, its pools hold them, and every
operator reads the batch exactly as SGLang's DSA backend hands its own kernels --

  positions, out_cache_loc   the ForwardBatch's
  seq_lens                   the committed length of each request (TARGET_VERIFY: ForwardBatch.seq_lens; DECODE:
                             seq_lens - 1), int32: request b's n rows sit at positions seq_lens[b] .. seq_lens[b] + n - 1
  block_table                the DSA backend's ``real_page_table`` of this forward (its metadata, CUDA-graph static
                             buffers included): [B, W] physical page ids, one row per request, at one fixed width
                             (``fit``: ceil(req_to_token width / 64), the graphs' own) so every plan an operator keys by
                             W is the one built before capture
  selection                  SGLang's format (physical KV slots, -1 padded)

Operators, two families:

A forward is routed when it is TARGET_VERIFY or DECODE with M = B x n rows, n <= 5, M in config.PAGED_ROWS; it takes
the whole-iteration loop when those serve (B, n) (B <= 24, n = 4 / 5), else SGLang's loop with the blocks armed.
Anything else (prefill / extend, idle, dummy shapes) returns None and runs as SGLang's. The block attention operators
keep per-(layer, M) output buffers and compile on first use (SGLang's eager warm-up before each capture); the whole
iterations are warmed at bind for every graph shape (``graph_shapes``; their compile inside a capture never returns).
The draft's operators are model/forward/paged/draft.py's.
"""
from __future__ import annotations

import logging
import os
import types
from types import SimpleNamespace

import torch

from sglang.srt.layers.attention.index_topk_share import IndexTopKShareState
from sglang.srt.model_executor.forward_context import get_attn_backend
from sglang.srt.models import glm4_moe as _sgl
from sglang.srt.utils import BumpAllocator

from .... import config
from ....compat import RESIDUAL_STREAM, get_attn_tp_context
from ....ops import ROUTE_CHECK, traced
from ....ops import ffn as _ffn, moe as _moe
from ....ops.weights import cos_sin as _cos_sin
from ....ops.registry import load

logger = logging.getLogger(__name__)

MAX_N = 5           # rows per request: plain decode (1), verify at k = 3 (4) or k = 4 (5)

# GLM53_PAGED_SET="MODULE:NAME=VALUE[,NAME=VALUE...][;MODULE:...]": module-level switches of the operators' own
# variants, set before they are loaded / compiled (MODULE relative to nv_glm53_tp8.ops.fused.nvfp4, e.g.
# "bs_moe.bsmoe_big:PDL=0"); every NAME must already exist. The operator trees stay as vendored.
PAGED_SET = os.environ.get('GLM53_PAGED_SET', '')


def apply_paged_set(spec=PAGED_SET):
    import importlib
    done = []
    for part in filter(None, (p.strip() for p in spec.split(';'))):
        modname, items = part.split(':', 1)
        mod = importlib.import_module(f'nv_glm53_tp8.ops.fused.nvfp4.{modname}')
        for item in filter(None, (s.strip() for s in items.split(','))):
            name, value = item.split('=', 1)
            assert hasattr(mod, name), f'GLM53_PAGED_SET: no switch {name} in {mod.__name__}'
            old = getattr(mod, name)
            new = type(old)(float(value)) if isinstance(old, (bool, int)) else type(old)(value)
            setattr(mod, name, new)
            done.append(f'{modname}.{name} {old} -> {new}')
    if done:
        logger.info('nv_glm53_tp8 paged switches: %s', ', '.join(done))


def graph_shapes(model_runner):
    """What the CUDA graphs of this server will ask the operators for: the captured batch sizes (none when graphs
    are off), the rows per request of verify / draft extend (k + 1), the block-table width (route ``fit``)."""
    sa = model_runner.server_args
    # 0.5.19: --cuda-graph-bs fills cuda_graph_bs_decode; without it, 1 .. cuda_graph_max_bs_decode
    bs = list(getattr(sa, 'cuda_graph_bs_decode', None) or range(1, (getattr(sa, 'cuda_graph_max_bs_decode', 0) or 0) + 1))
    if getattr(sa, 'disable_cuda_graph', False) or getattr(sa, 'disable_decode_cuda_graph', False):
        bs = []
    bs = sorted(set(bs))
    width = -(-model_runner.req_to_token_pool.req_to_token.shape[1] // config.PAGE_SIZE)
    return SimpleNamespace(bs=bs, n=sa.speculative_num_draft_tokens or 1, width=width)


def fit(table, width):
    """The page table at ``width`` columns, int32 contiguous: cut (the graphs' own width already) or zero-padded
    (an eager forward's narrower metadata; the columns past a request's length are never read)."""
    if width is None:
        return table.to(torch.int32).contiguous()
    if table.shape[1] >= width:
        return table[:, :width].to(torch.int32).contiguous()
    return torch.nn.functional.pad(table.to(torch.int32), (0, width - table.shape[1]))


def check_batch(owner, fb, n, positions, out_cache_loc, seq_lens, table, limit=50, own_rows=True):
    """GLM53_ROUTE_CHECK (eager forwards): the rows' positions and slots against SGLang's req_to_token, and the page
    table against it over what the operator reads -- through the call's own rows (``own_rows``: verify, draft extend),
    or the committed prefix only (a draft decode: SGLang's table there need not hold the page the step writes; the
    chain reads the seed's slots, its table only sizes the plan). ``owner``: holds ``req_to_token`` and the
    ``checked`` count. Dummy batches (every slot 0) and padding rows (slot 0) are skipped."""
    if (owner.req_to_token is None or owner.checked >= limit or torch.cuda.is_current_stream_capturing()
            or int(out_cache_loc.max()) == 0):
        return
    owner.checked += 1
    P = config.PAGE_SIZE
    for b in range(seq_lens.shape[0]):
        if int(out_cache_loc[b * n]) == 0:
            continue
        L = int(seq_lens[b]) + n
        row = owner.req_to_token[int(fb.req_pool_indices[b])]
        pos = positions[b * n:(b + 1) * n]
        assert torch.equal(pos.cpu(), torch.arange(L - n, L)), f'request {b}: positions {pos.tolist()}'
        assert torch.equal(row[pos].to(torch.int64), out_cache_loc[b * n:(b + 1) * n]), f'request {b}: out_cache_loc'
        if own_rows is None:            # a table the operator does not read (the chain's): positions and slots only
            continue
        read = L if own_rows else L - n
        want = row[:read:P].to(torch.int64) // P
        assert torch.equal(table[b, :want.shape[0]].to(torch.int64), want), f'request {b}: page table'
    logged = owner.__dict__.setdefault('checked_modes', set())
    if fb.forward_mode.name not in logged:
        logged.add(fb.forward_mode.name)
        logger.info('nv_glm53_tp8 paged route check (%s): page table, positions and slots agree (B=%d n=%d W=%d)',
                    fb.forward_mode.name, seq_lens.shape[0], n, table.shape[1])


class Batch:
    """The routed forward's batch in the operators' arguments (set by PagedRoute.forward, read by the wrappers)."""

    def __init__(self):
        self.active = False
        self.positions = self.out_cache_loc = self.seq_lens = self.block_table = None


def _layer(attn, pool, layer_id, indexed):
    """glm52's layer namespace (what the operators read) over SGLang's modules and pools, by reference."""
    H, LH, QL, KL, R, N, V = (config.HIDDEN, config.LOCAL_HEADS, config.Q_LORA, config.KV_LORA, config.ROPE,
                              config.NOPE, config.V_DIM)
    kv = pool.kv_buffer[layer_id - pool.start_layer]                     # the whole pool: [slots, 1, 576] uint8
    assert kv.dtype == torch.uint8 and tuple(kv.shape[1:]) == (1, config.KV_ROW_BYTES), kv.shape
    ns = SimpleNamespace(qkv=SimpleNamespace(weight=attn.fused_qkv_a_proj_with_mqa.weight),
                         q_b=SimpleNamespace(weight=attn.q_b_proj.weight),
                         o_proj=SimpleNamespace(weight=attn.o_proj.weight),
                         q_norm=attn.q_a_layernorm.weight, k_norm=attn.kv_a_layernorm.weight,
                         w_kc=attn.w_kc, w_vc=attn.w_vc, kv=kv, indexer=None)
    assert tuple(ns.qkv.weight.shape) == (QL + KL + R, H) and ns.qkv.weight.dtype == torch.bfloat16
    assert tuple(ns.q_b.weight.shape) == (LH * (N + R), QL) and tuple(ns.o_proj.weight.shape) == (H, LH * V)
    assert tuple(ns.w_kc.shape) == (LH, N, KL) and tuple(ns.w_vc.shape) == (LH, KL, V)
    if indexed:
        ix = attn.indexer
        if hasattr(ix, 'wk_weights_proj'):
            wk_weights = ix.wk_weights_proj.weight                       # [128 + 32, 6144]: wk rows then gates
        else:
            wk_weights = torch.cat((ix.wk.weight, ix.weights_proj.weight), 0).to(torch.bfloat16).contiguous()
        assert tuple(wk_weights.shape) == (config.INDEX_DIM + config.INDEX_HEADS, H)
        cache = pool.get_index_k_with_scale_buffer(layer_id)             # [pages, 64 * 132] uint8
        assert cache.dtype == torch.uint8 and cache.shape[1] == config.INDEX_PAGE_BYTES, cache.shape
        ns.indexer = SimpleNamespace(wq_b=SimpleNamespace(weight=ix.wq_b.weight), wk_weights=wk_weights,
                                     k_norm_w=ix.k_norm.weight, k_norm_b=ix.k_norm.bias,
                                     ln_eps=float(ix.k_norm.variance_epsilon),
                                     gate_scale=float(ix.softmax_scale * ix.n_heads ** -0.5), cache=cache)
    return ns


def _attn_forward(self, positions, hidden_states, forward_batch, zero_allocator, layer_scatter_modes=None,
                  llama_4_scaling=None, prev_topk_indices=None, **kwargs):
    b = self.aa_batch
    if (not b.active or kwargs or llama_4_scaling is not None or not isinstance(hidden_states, torch.Tensor)
            or (not self.aa_indexed and prev_topk_indices is None)):
        return self.aa_orig_forward(positions, hidden_states, forward_batch, zero_allocator, layer_scatter_modes,
                                    llama_4_scaling, prev_topk_indices, **kwargs)
    self.calls += 1
    if self.calls == 1 and ROUTE_CHECK:
        logger.info('nv_glm53_tp8 %s fired: layer %d M=%d B=%d mode=%s', self.aa_name, self.layer_id,
                    hidden_states.shape[0], b.seq_lens.shape[0], forward_batch.forward_mode.name)
    t = self.aa_target
    if self.aa_indexed:
        # [attention block, fused, paged] projections, norms, indexer over each request's pages, top-2048 (physical
        # slots), both cache writes, sparse MLA, W_vc, O projection; its selection rides the decoder's topk slot
        return traced(f'{self.aa_name} layer {self.layer_id}', lambda: self.module.run(
            t, self.aa_index, hidden_states, b.positions, b.out_cache_loc, b.seq_lens, b.block_table),
            x=hidden_states, positions=b.positions, out_cache_loc=b.out_cache_loc, seq_lens=b.seq_lens,
            block_table=b.block_table)
    # [attention block, fused, paged, shared layer] the same block over the selection handed down
    out = traced(f'{self.aa_name} layer {self.layer_id}', lambda: self.module.run(
        t, self.aa_index, hidden_states, b.positions, b.out_cache_loc, b.seq_lens, b.block_table, prev_topk_indices),
        x=hidden_states, positions=b.positions, out_cache_loc=b.out_cache_loc, seq_lens=b.seq_lens,
        block_table=b.block_table, selection=prev_topk_indices)
    return out, prev_topk_indices


def _bind_attn(model, policy, pool, cos_sin, batch, skip=()):
    """bs_attn_idx / bs_attn_noidx on the target layers' self_attn: one glm52 target per operator over its layers
    (``skip``: layers a whole-iteration operator owns)."""
    plans = {True: 'nvfp4/bs_attn_idx' if policy.attn_full else None,
             False: 'nvfp4/bs_attn_noidx' if policy.attn_noidx else None}
    attn0 = model.layers[0].self_attn
    bound = {}
    for indexed, name in plans.items():
        ids = [i for i in range(config.LAYERS) if config.indexed(i) == indexed and i not in skip]
        if name is None or not ids:
            continue
        module, rows = load(name)
        layers = [_layer(model.layers[i].self_attn, pool, i, indexed) for i in ids]
        target = SimpleNamespace(layers=layers, eps=config.EPS, softmax_scale=float(attn0.scaling), cos_sin=cos_sin)
        module.prepare(target)
        for k, i in enumerate(ids):
            attn = model.layers[i].self_attn
            attn.aa_target, attn.aa_index, attn.aa_indexed, attn.aa_name = target, k, indexed, name
            attn.aa_batch, attn.module, attn.rows, attn.calls = batch, module, set(rows), 0
            attn.aa_orig_forward = attn.forward
            attn.forward = types.MethodType(_attn_forward, attn)
        bound[name] = ids
    return bound


class PagedRoute:
    """The paged route of the target model (model/glm_dsa.py: ``forward`` -> output or None). ``graph``:
    ``graph_shapes`` of the runner (the whole iterations are warmed for its batch sizes; its width is ``fit``'s)."""

    def __init__(self, lm, policy, pool, context_len, req_to_token=None, graph=None):
        m = lm.model
        apply_paged_set()
        self.lm, self.batch, self.prologue, self.req_to_token, self.checked = lm, Batch(), [], req_to_token, 0
        self.width = graph.width if graph is not None else None
        attn0 = m.layers[0].self_attn
        cos_sin = _cos_sin(attn0.rotary_emb, context_len + config.PAGE_SIZE, attn0.o_proj.weight.device)
        from .layers import PagedLayers
        self.layers = PagedLayers(m, policy, pool, cos_sin)              # collective prepares
        skip = set(self.layers.ids)
        bound = dict(self.layers.bound)
        for binder, name in ((_ffn.bind, 'nvfp4/bs_ffn'), (_moe.bind, 'nvfp4/bs_moe')):
            names, prologue = binder(m, policy, name) if binder is _ffn.bind else binder(m, policy, name, skip)
            bound.update(names)
            self.prologue += prologue
        bound.update(_bind_attn(m, policy, pool, cos_sin, self.batch, skip))
        self.wrapped = [mod for mod in m.modules() if hasattr(mod, 'active') and hasattr(mod, 'module')]
        self.rows = set(config.PAGED_ROWS)
        self.bound = bound
        if graph is not None and self.layers.ops:
            self.layers.warm([(B, graph.n) for B in graph.bs
                              if self.layers.serves(B, graph.n) and B * graph.n in self.rows], self.width)
        logger.info('nv_glm53_tp8 target: paged route for M in 1..%d (operators bound: %s)', max(self.rows),
                    {k: len(v) for k, v in bound.items()} or 'none, SGLang layers')

    def _batch(self, positions, fb):
        """The operators' batch arguments and n, or None when this forward is not one the route serves."""
        mode = fb.forward_mode
        M, B = positions.shape[0], fb.batch_size
        if not (mode.is_target_verify() or mode.is_decode()) or M not in self.rows or B < 1 or M % B:
            return None
        n = M // B
        if n > MAX_N or (mode.is_decode() and n != 1):
            return None
        # SGLang 0.5.19's ForwardBatch carries no backend: the forward context holds the one this forward runs
        table = getattr(getattr(get_attn_backend(), 'forward_metadata', None), 'real_page_table', None)
        if table is None:
            return None
        # the DSA backend's page table: one row per request, or per verify row (expanded) -- the request's rows repeat
        if table.shape[0] >= M and n > 1:
            table = table[:M:n]
        seq_lens = fb.seq_lens[:B] if mode.is_target_verify() else fb.seq_lens[:B] - 1
        out = (positions.to(torch.int64), fb.out_cache_loc.to(torch.int64), seq_lens.to(torch.int32),
               fit(table[:B], self.width))
        if ROUTE_CHECK:
            check_batch(self, fb, n, *out)
        return out, n

    def forward(self, input_ids, positions, forward_batch):
        got = self._batch(positions, forward_batch)
        if got is None:
            return None
        args, n = got
        b = self.batch
        b.positions, b.out_cache_loc, b.seq_lens, b.block_table = args
        # the whole-iteration loop below is SGLang 0.5.19's layer interface (not ported to 0.5.23's residual stream)
        whole = bool(self.layers.ops) and self.layers.serves(args[2].shape[0], n) and not RESIDUAL_STREAM
        for prologue in self.prologue:      # the MoE / FFN re-arms, once per forward (captured with it)
            prologue(input_ids.device)
        b.active = True
        for mod in self.wrapped:
            mod.active = True
        try:
            if whole:
                return self._forward(input_ids, positions, forward_batch, args)
            return _sgl.GlmMoeDsaForCausalLM.forward(self.lm, input_ids, positions, forward_batch)
        finally:
            b.active = False
            for mod in self.wrapped:
                mod.active = False

    def _forward(self, input_ids, positions, forward_batch, args):
        """DeepseekV2Model.forward for the shape the route admits (first and last PP rank, no TBO, no CP, no aux
        capture) with the whole iterations in place of SGLang's layers 3..77, then DeepseekV2ForCausalLM's logits
        processing (model/forward/loop.py TargetRoute._verify_forward, over the paged operators)."""
        m, L = self.lm.model, self.layers
        with get_attn_tp_context().maybe_input_scattered(forward_batch):
            L.prologue(input_ids.shape[0])       # the operators' MoE re-arms, once per (captured) forward
            hidden = m.embed_tokens(input_ids)
            residual = None
            share = IndexTopKShareState(forward_batch, None)
            zero = BumpAllocator(buffer_size=config.LAYERS * 2, dtype=torch.float32, device=hidden.device)
            gemm_zero = (BumpAllocator(buffer_size=m.gemm_output_zero_allocator_size, dtype=torch.float32,
                                       device=hidden.device) if m.gemm_output_zero_allocator_size > 0 else None)
            seamed = False      # (hidden, residual) are already layer i's (pre, residual): a fused layer ran its seam
            mode = forward_batch.forward_mode.name
            for i, layer in enumerate(m.layers):
                if L.fused[i]:
                    # [layer, fused, paged] the whole iteration, ending with layer i + 1's input seam (77: final norm)
                    if not seamed:
                        hidden, residual = L.seam_input(i, hidden, residual, forward_batch)
                    hidden, residual, topk = L.run(i, hidden, residual, args, share.topk_indices, mode)
                    if topk is not None:
                        share.update(topk)
                    seamed = True
                    continue
                if seamed:      # SGLang's layer after a fused one: its prepare_attn passes the pair through
                    comm = m.layers[i].layer_communicator
                    assert hasattr(comm, 'aa_orig_prepare_attn'), f'layer {i} after a fused layer: no passthrough'
                    comm.aa_seamed = True
                    seamed = False
                hidden, residual, topk = layer(positions, hidden, forward_batch, residual, zero, gemm_zero, None,
                                               prev_topk_indices=share.topk_indices,
                                               captured_last_layer_outputs=None,
                                               next_full_attention_layer_id=m.next_full_attention_layer_id.get(i))
                share.update(topk)
            if not seamed:      # else the last layer's operator ran the final norm as its next input seam
                hidden, _ = m.norm(hidden, residual)
        return self.lm.logits_processor(input_ids, hidden, self.lm.lm_head, forward_batch, None)
