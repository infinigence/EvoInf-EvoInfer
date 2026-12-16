"""Adapters: SGLang's loaded modules <-> an operator's interface, one per REGISTRY name.

An adapter is an object with

  make(op, rows, mods, ctx) -> [run, ...]
      called once per role at bind time (after process_weights_after_loading, before graph capture, every rank in
      the same order). ``op`` is the operator's module, ``rows`` the row counts it serves, ``mods`` the role's
      [(layer id, SGLang module)] (ops/registry.py: the role's class), ``ctx.runner`` the target's ModelRunner (its
      KV pools). Returns one ``run`` per module, in order. Check the layout of the weights it will read here (dtype /
      shape / post-processing), not on the hot path.
  run(*args, **kwargs)
      called with exactly the arguments SGLang's forward of that module gets, inside a route only. Returns what
      SGLang's forward would (the same tensor contract, below), or None to leave the call to SGLang's forward (a row
      count outside ``rows``, a mode it does not serve).
  prologue(op, fwd)   (optional)
      once per routed forward before layer 0 (``fwd.positions``, ``fwd.forward_batch``, ``fwd.device``): per-forward
      planning (the attention operators' begin_forward), CUDA-graph re-arms of persistent kernels. Captured with the
      forward.

The calls SGLang 0.5.19 makes at DP4 TP4 (sglang/srt/models/deepseek_v2.py, DeepseekV2DecoderLayer.forward; the
collectives around them are sglang/srt/layers/communicator.py's, docs/ARCHITECTURE.md 3.5):

  attn_idx / attn_noidx / mtp_attn
      self_attn(positions=, hidden_states=, forward_batch=, zero_allocator=, llama_4_scaling=None,
                layer_scatter_modes=, prev_topk_indices=)
      hidden_states: the input seam's normed rows of this DP rank [M_local, 6144] (M_local = 6 x the graph batch in a
      verify, padded rows included). Returns the o_proj output [M_local, 6144] -- complete: attn_tp is 1, nothing is
      reduced after it -- and on a full-indexer layer the tuple (out, topk) with topk SGLang's selection (physical KV
      slots, -1 padded, [M_local, 2048] int32) for the shared layers after it. A shared layer receives that selection
      as prev_topk_indices and returns (out, prev_topk_indices).
  moe / mtp_moe
      mlp(hidden_states, forward_batch, gemm_output_zero_allocator)
      hidden_states: every DP rank's post-attention-seam normed rows, gathered (MAX_LEN padding: DP x M_local rows,
      rank r's at [r M_local, (r + 1) M_local); SUM_LEN: the ranks' real rows back to back). Returns this rank's TP4
      partial [M_global, 6144] when the decoder publishes get_forward().mlp_reduce_scatter (postprocess_layer then
      reduce-scatters it), else the all-reduced sum (SGLang's MoE all-reduces itself unless
      sglang.srt.layers.moe.utils.should_skip_post_experts_all_reduce(is_tp_path=True)): an adapter must reproduce
      that choice.
  ffn
      mlp(hidden_states, forward_batch, gemm_output_zero_allocator=None)
      hidden_states: this DP rank's rows [M_local, 6144]; returns the whole output (moe_dense_tp_size 1: no collective).
  layer
      layer(positions, hidden_states, forward_batch, residual, zero_allocator, gemm_output_zero_allocator,
            llama_4_scaling, prev_topk_indices=, captured_last_layer_outputs=, next_full_attention_layer_id=)
      -> (hidden_states, residual, topk_indices)
"""
from __future__ import annotations

import logging
import os
from types import SimpleNamespace

import torch

from .. import config
from . import ROUTE_CHECK

logger = logging.getLogger(__name__)


# ----------------------------------------------------------------------------------------------------------- MoE, FFN
def _check_moe(mlp, layer_id):
    e, g, s = mlp.experts, mlp.gate, mlp.shared_experts
    E, I, H = config.EXPERTS, config.MOE_INTER_LOCAL, config.HIDDEN
    where = f'layer {layer_id} MoE'
    assert mlp.num_fused_shared_experts == 0 and s is not None, \
        f'{where}: shared expert fused into the routed experts (--disable-shared-experts-fusion)'
    assert not getattr(mlp, '_shared_expert_tp1', False), f'{where}: TP1 shared expert, not the TP4 slice'
    assert hasattr(e, 'g1_scale_c'), f'{where}: experts not post-processed for flashinfer_trtllm (no g1_scale_c)'
    assert e.w13_weight.dtype == torch.uint8 and tuple(e.w13_weight.shape) == (E, 2 * I, H // 2), e.w13_weight.shape
    assert e.w2_weight.dtype == torch.uint8 and tuple(e.w2_weight.shape) == (E, H, I // 2), e.w2_weight.shape
    assert e.w13_weight_scale.dtype == torch.float8_e4m3fn and e.w13_weight_scale.numel() == E * 2 * I * H // 16
    assert e.w2_weight_scale.dtype == torch.float8_e4m3fn and e.w2_weight_scale.numel() == E * H * I // 16
    for name in ('g1_scale_c', 'g1_alphas', 'g2_alphas'):
        t = getattr(e, name)
        assert t.dtype == torch.float32 and t.numel() == E, (where, name, t.dtype, t.shape)
    up = getattr(e, 'g1_alphas_up', None)       # the operator takes one gemm1 alpha: gate and up must share it
    assert up is None or torch.equal(up, e.g1_alphas), f'{where}: g1_alphas_up != g1_alphas'
    assert e.w13_input_scale_quant.dtype == torch.float32 and e.w13_input_scale_quant.numel() == 1
    assert g.weight.dtype == torch.bfloat16 and tuple(g.weight.shape) == (E, H)
    assert g.e_score_correction_bias is not None and g.e_score_correction_bias.dtype == torch.float32
    su, sd = s.gate_up_proj.weight, s.down_proj.weight
    assert su.dtype == torch.bfloat16 and tuple(su.shape) == (2 * I, H), su.shape
    assert sd.dtype == torch.bfloat16 and tuple(sd.shape) == (H, I), sd.shape
    assert mlp.routed_scaling_factor == config.ROUTED_SCALE


class Moe:
    """nvfp4/dp4_moe in front of DeepseekV2MoE.forward (layers 3..77): router, top-8, the 256 NVFP4 experts' TP4 slice
    and the shared expert's, on every DP rank's gathered rows; this rank's partial, all-reduced exactly when SGLang's
    forward_normal would be."""

    @staticmethod
    def make(op, rows, mods, ctx):
        from sglang.srt.distributed import tensor_model_parallel_all_reduce
        from sglang.srt.layers.moe.utils import should_skip_post_experts_all_reduce

        def one(layer_id, mlp):
            _check_moe(mlp, layer_id)
            e, g, s = mlp.experts, mlp.gate, mlp.shared_experts
            args = (g.weight, g.e_score_correction_bias, e.w13_input_scale_quant, e.w13_weight, e.w13_weight_scale,
                    e.w2_weight, e.w2_weight_scale, e.g1_scale_c, e.g1_alphas, e.g2_alphas, s.gate_up_proj.weight,
                    s.down_proj.weight)
            reduce = mlp.tp_size > 1

            def run(hidden_states, forward_batch=None, gemm_output_zero_allocator=None, *rest, **kwargs):
                if (rest or kwargs or hidden_states.shape[0] not in rows or hidden_states.dtype != torch.bfloat16
                        or not hidden_states.is_contiguous()):
                    return None
                out = op.run(hidden_states, *args)
                if reduce and not should_skip_post_experts_all_reduce(is_tp_path=True):
                    out = tensor_model_parallel_all_reduce(out)
                return out
            return run

        return [one(i, mod) for i, mod in mods]

    @staticmethod
    def prologue(op, fwd):
        op.rearm(fwd.device)


def _one_scale(scale, what):
    """The requantized per-tensor max scale as an FP32 [1] device tensor. On the flashinfer-bmm path it is the scalar;
    on the cutlass path SGLang broadcasts that same scalar channelwise (convert_to_channelwise): every channel equal."""
    flat = scale.detach().float().flatten()
    assert torch.all(flat == flat[0]), f'{what}: channelwise FP8 scales differ, not one max scale'
    return flat[:1].clone()


class Ffn:
    """nvfp4/dp4_ffn in front of DeepseekV2MLP.forward (layers 0..2, ModelOpt per-tensor FP8, the whole 12288
    intermediate per rank: --moe-dense-tp-size 1, so nothing reduces the output)."""

    @staticmethod
    def make(op, rows, mods, ctx):
        def one(layer_id, mlp):
            gu, dn = mlp.gate_up_proj, mlp.down_proj
            assert gu.weight.dtype == torch.float8_e4m3fn and dn.weight.dtype == torch.float8_e4m3fn, \
                f'layer {layer_id}: dense MLP not per-tensor FP8'
            assert gu.input_scale.numel() == 1 and dn.input_scale.numel() == 1
            assert not (dn.reduce_results and dn.tp_size > 1), f'layer {layer_id}: dense MLP is TP-sharded'
            # ModelOptFp8LinearMethod leaves ``weight`` as the [K, N] view of a row-major [N, K] buffer
            w_gu, w_dn = gu.weight.t(), dn.weight.t()
            assert w_gu.is_contiguous() and w_dn.is_contiguous()
            assert tuple(w_gu.shape) == (2 * config.DENSE_INTER, config.HIDDEN), w_gu.shape
            assert tuple(w_dn.shape) == (config.HIDDEN, config.DENSE_INTER), w_dn.shape
            args = (w_gu, _one_scale(gu.weight_scale, 'gate_up'), gu.input_scale.reshape(1).float(),
                    w_dn, _one_scale(dn.weight_scale, 'down'), dn.input_scale.reshape(1).float())

            def run(x, forward_batch=None, gemm_output_zero_allocator=None, *rest, **kwargs):
                if rest or kwargs or x.shape[0] not in rows or x.dtype != torch.bfloat16:
                    return None
                return op.run(x, *args)
            return run

        return [one(i, mod) for i, mod in mods]

    @staticmethod
    def prologue(op, fwd):
        op.rearm(fwd.device)


# ---------------------------------------------------------------------------------------------------------- attention
class PagedBatch:
    """The routed forward's TARGET_VERIFY batch in the attention operators' arguments, read from the ForwardBatch and
    the DSA backend's metadata exactly as SGLang hands its own kernels; built once per forward by the first attention
    prologue (both attention roles share it):

      positions, out_cache_loc   the ForwardBatch's (int64): request b's 6 rows at positions seq_lens[b] .. + 5
      seq_lens                   ForwardBatch.seq_lens[:B] (int32): each request's committed length
      block_table                the backend's ``real_page_table`` of this forward (CUDA graphs: its static buffer),
                                 one row per verify row there, de-expanded to one per request: [B, W] int32

    ``args`` is None when the forward is not one the operators serve (prefill / extend, idle, decode)."""

    def __init__(self, req_to_token):
        self.req_to_token, self.fwd, self.args, self.checked = req_to_token, None, None, 0

    def refresh(self, fwd):
        if fwd is not self.fwd:
            self.fwd, self.args = fwd, self._build(fwd.positions, fwd.forward_batch)
        return self.args

    def _build(self, positions, fb):
        from sglang.srt.model_executor.forward_context import get_attn_backend
        if not fb.forward_mode.is_target_verify():
            return None
        n, B, M = config.DRAFT_TOKENS, fb.batch_size, positions.shape[0]
        if not 1 <= B <= config.MAX_BS or M != n * B:
            return None
        table = getattr(getattr(get_attn_backend(), 'forward_metadata', None), 'real_page_table', None)
        if table is None:
            return None
        if table.shape[0] >= M:         # one row per verify row: request b's rows repeat its pages
            table = table[:M:n]
        if table.shape[0] < B:
            return None
        args = SimpleNamespace(M=M, B=B, positions=positions.to(torch.int64),
                               out_cache_loc=fb.out_cache_loc.to(torch.int64),
                               seq_lens=fb.seq_lens[:B].to(torch.int32),
                               block_table=table[:B].to(torch.int32).contiguous())
        if ROUTE_CHECK and self.checked < 20 and not torch.cuda.is_current_stream_capturing():
            self._check(fb, args)
        return args

    def _check(self, fb, a):
        """GLM53_ROUTE_CHECK (eager forwards): the page table against SGLang's req_to_token, the rows' positions and
        slots against the page table. Dummy batches (every slot 0) are skipped."""
        if self.req_to_token is None or int(a.out_cache_loc.max()) == 0:
            return
        self.checked += 1
        P, n = config.PAGE_SIZE, config.DRAFT_TOKENS
        for b in range(a.B):
            L = int(a.seq_lens[b]) + n
            want = self.req_to_token[int(fb.req_pool_indices[b]), :L:P].to(torch.int64) // P
            assert torch.equal(a.block_table[b, :want.shape[0]].to(torch.int64), want), f'request {b}: page table'
            pos = a.positions[b * n:(b + 1) * n]
            assert torch.equal(pos.cpu(), torch.arange(L - n, L)), f'request {b}: positions {pos.tolist()}'
            slots = a.block_table[b, pos // P].to(torch.int64) * P + pos % P
            assert torch.equal(slots, a.out_cache_loc[b * n:(b + 1) * n]), f'request {b}: out_cache_loc'
        if self.checked == 1:
            logger.info('nv_glm53_dp4tp4 paged batch check: page table, positions and slots agree (B=%d W=%d)', a.B,
                        a.block_table.shape[1])


_PAGED: PagedBatch | None = None


def _paged(runner):
    global _PAGED
    if _PAGED is None:
        _PAGED = PagedBatch(runner.req_to_token_pool.req_to_token)
    return _PAGED


def weights_ns(attn, layer_id, indexed):
    H, LH, QL, KL, R, N, V = (config.HIDDEN, config.LOCAL_HEADS, config.Q_LORA, config.KV_LORA, config.ROPE,
                              config.NOPE, config.V_DIM)
    ns = SimpleNamespace(layer_id=layer_id, indexed=indexed,
                         fused_qkv_a=attn.fused_qkv_a_proj_with_mqa.weight, q_a_norm=attn.q_a_layernorm.weight,
                         kv_a_norm=attn.kv_a_layernorm.weight, q_b=attn.q_b_proj.weight, w_kc=attn.w_kc,
                         w_vc=attn.w_vc, o_proj=attn.o_proj.weight, indexer=None)
    for name, shape in (('fused_qkv_a', (QL + KL + R, H)), ('q_b', (LH * (N + R), QL)), ('o_proj', (H, LH * V)),
                        ('w_kc', (LH, N, KL)), ('w_vc', (LH, KL, V)), ('q_a_norm', (QL,)), ('kv_a_norm', (KL,))):
        t = getattr(ns, name)
        assert t.dtype == torch.bfloat16 and tuple(t.shape) == shape, (layer_id, name, t.dtype, tuple(t.shape))
    if indexed:
        ix = attn.indexer
        if hasattr(ix, 'wk_weights_proj'):
            wk_weights = ix.wk_weights_proj.weight                  # [128 + 32, 6144]: wk rows then the gates
        else:
            wk_weights = torch.cat((ix.wk.weight, ix.weights_proj.weight), 0).to(torch.bfloat16).contiguous()
        assert tuple(wk_weights.shape) == (config.INDEX_DIM + config.INDEX_HEADS, H) and wk_weights.dtype == torch.bfloat16
        assert tuple(ix.wq_b.weight.shape) == (config.INDEX_HEADS * config.INDEX_DIM, QL)
        k_norm = ix.k_norm
        assert getattr(k_norm, 'bias', None) is not None, f'layer {layer_id}: indexer k_norm is not a LayerNorm'
        assert abs(float(k_norm.variance_epsilon) - config.INDEX_EPS) < 1e-12, k_norm.variance_epsilon
        ns.indexer = SimpleNamespace(wq_b=ix.wq_b.weight, wk_weights_proj=wk_weights, k_norm_w=k_norm.weight,
                                     k_norm_b=k_norm.bias, k_norm_eps=float(k_norm.variance_epsilon))
    return ns


def _layer(attn, pool, layer_id, indexed, cos_sin):
    ns = weights_ns(attn, layer_id, indexed)
    kv = pool.kv_buffer[layer_id - pool.start_layer]             # the whole pool: [slots, 1, 656]
    kv = kv if kv.dtype == torch.uint8 else kv.view(torch.uint8)
    assert tuple(kv.shape[1:]) == (1, config.KV_ROW_BYTES) and kv.shape[0] % config.PAGE_SIZE == 0, kv.shape
    ns.cos_sin, ns.kv, ns.index_cache = cos_sin, kv, None
    if indexed:
        cache = pool.get_index_k_with_scale_buffer(layer_id)        # [pages, 64 * 132]
        cache = cache if cache.dtype == torch.uint8 else cache.view(torch.uint8)
        assert cache.dim() == 2 and cache.shape[1] == config.INDEX_PAGE_BYTES, cache.shape
        ns.index_cache = cache
    return ns


def _target(mods, runner):
    """glm52's target namespace over the role's layers: ``layers[k]`` is layer ``layer_ids[k]``."""
    assert runner is not None, 'the attention operators bind to the KV pools: no model runner at bind'
    pool = runner.token_to_kv_pool
    attn0 = mods[0][1]
    cos_sin = attn0.rotary_emb.cos_sin_cache                       # fp32 [max positions, 64]: cos(32) | sin(32)
    assert cos_sin.dtype == torch.float32 and cos_sin.dim() == 2 and cos_sin.shape[1] == config.ROPE, cos_sin.shape
    assert cos_sin.shape[0] >= runner.model_config.context_len + config.DRAFT_TOKENS, cos_sin.shape
    assert abs(float(attn0.scaling) - config.SOFTMAX_SCALE) < 1e-9, attn0.scaling
    layers = [_layer(attn, pool, i, config.indexed(i), cos_sin) for i, attn in mods]
    return SimpleNamespace(layers=layers, layer_ids=tuple(i for i, _ in mods), cos_sin=cos_sin, eps=config.EPS,
                           softmax_scale=float(attn0.scaling))


class _Attn:
    """The two attention operators: one glm52 target over the role's layers, prepared once; the PagedBatch's
    begin_forward per forward; ``run`` k for layer layer_ids[k]."""

    indexed: bool

    def __init__(self):
        self.target = self.batch = None

    def make(self, op, rows, mods, ctx):
        self.target, self.batch = _target(mods, ctx.runner), _paged(ctx.runner)
        assert all(config.indexed(i) == self.indexed for i, _ in mods)
        self._prepare(op, ctx.runner)
        return [self._run(op, k) for k in range(len(mods))]

    def _prepare(self, op, runner):
        op.prepare(self.target)

    def prologue(self, op, fwd):
        a = self.batch.refresh(fwd)
        if a is not None and hasattr(op, 'begin_forward'):
            op.begin_forward(self.target, a.positions, a.out_cache_loc, a.seq_lens, a.block_table)

    def _args(self, hidden_states, llama_4_scaling):
        a = self.batch.args
        if (a is None or llama_4_scaling is not None or not isinstance(hidden_states, torch.Tensor)
                or hidden_states.shape[0] != a.M or hidden_states.dtype != torch.bfloat16):
            return None
        return a


class AttnIdx(_Attn):
    """nvfp4/dp4_attn_idx in front of DeepseekV2AttentionMLA.forward of the 21 full-indexer layers: projections,
    norms, both cache writes, the DSA indexer over each request's pages, top-2048 as physical slots (the decoder's
    topk slot carries it to the shared layers), sparse MLA, W_vc, o_proj."""

    indexed = True

    def _run(self, op, k):
        target = self.target

        def run(positions, hidden_states, forward_batch, zero_allocator, layer_scatter_modes=None,
                llama_4_scaling=None, prev_topk_indices=None, input_on_attn_tp_slices=False):
            # 0.5.23 passes input_on_attn_tp_slices (attention input split over the attention-TP ranks): never at
            # attn_tp 1, declined if it were
            a = None if input_on_attn_tp_slices else self._args(hidden_states, llama_4_scaling)
            if a is None:
                return None
            return op.run(target, k, hidden_states, a.positions, a.out_cache_loc, a.seq_lens, a.block_table)
        return run


class AttnNoidx(_Attn):
    """nvfp4/dp4_attn_noidx in front of DeepseekV2AttentionMLA.forward of the 57 shared layers: the same block over
    the selection handed down (prev_topk_indices), which it returns unchanged."""

    indexed = False

    def _prepare(self, op, runner):
        # the operator compiles a plan per verify width in prepare (a plan first compiled inside a graph capture
        # never returns): the widths SGLang captures, when the server says which (DP4_PREPARE_B's job), else 1..40
        bs = _graph_bs(runner)
        if bs and hasattr(op, 'PREPARE_B'):
            op.PREPARE_B = tuple(b for b in bs if b <= config.MAX_BS)
            logger.info('nv_glm53_dp4tp4 nvfp4/dp4_attn_noidx: plans for the captured widths %s', op.PREPARE_B)
        op.prepare(self.target)

    def _run(self, op, k):
        target = self.target

        def run(positions, hidden_states, forward_batch, zero_allocator, layer_scatter_modes=None,
                llama_4_scaling=None, prev_topk_indices=None, input_on_attn_tp_slices=False):
            # 0.5.23 passes input_on_attn_tp_slices (attention input split over the attention-TP ranks): never at
            # attn_tp 1, declined if it were
            a = None if input_on_attn_tp_slices else self._args(hidden_states, llama_4_scaling)
            if (a is None or prev_topk_indices is None or prev_topk_indices.dtype != torch.int32
                    or tuple(prev_topk_indices.shape) != (a.M, config.INDEX_TOPK)):
                return None
            out = op.run(target, k, hidden_states, a.positions, a.out_cache_loc, a.seq_lens, a.block_table,
                         prev_topk_indices)
            return out, prev_topk_indices
        return run


# ------------------------------------------------------------------------------------------------------- whole layer
# fixmem (ops/fixmem.py): the shared-layer operator's plans for the captured widths only
FIXMEM_PREPARE_B = os.environ.get('GLM53_FIXMEM', '1') != '0'
# blocked W13 (GLM53_LAYER_BLK13): mem/blk13.py
from ..mem.blk13 import _blk13_in_place, _blk13_on, _moe_module  # noqa: E402


KS_2CTA_DEFAULT = '0'      # the 1-CTA GemmKS at every K-split width (GLM53_KS_2CTA=1 restores the 2-CTA variant)


def ks_2cta_setting(env=os.environ):
    """What the idx layer operator's K-split o_proj runs on: None (the operator's default), 0 (the 1-CTA GemmKS at
    every width) or 1 (the 2-CTA Gemm2CtaKS up to its KS_2CTA_MAXM rows). GLM53_KS_2CTA overrides KS_2CTA_DEFAULT."""
    v = env.get('GLM53_KS_2CTA', KS_2CTA_DEFAULT)
    return None if v is None or v == '' else int(v)


def apply_ks_2cta(op, env=os.environ):
    """Set the switch on the layer operator's attention module (dp4_layer_idx_v2.dp4_attn_idx.kernel.KS_2CTA, read at
    each o_ks compile); returns the value applied (None: left alone / no such module)."""
    v = ks_2cta_setting(env)
    attn = getattr(op, 'attn', None)
    if v is None or not hasattr(attn, 'KS_2CTA'):
        return None
    attn.KS_2CTA = v
    return v


def layer_batch(fwd):
    """The routed forward's PagedBatch when the layer operators run it, else None: a TARGET_VERIFY of 1 ..
    config.LAYER_MAX_BS requests per DP rank inside SGLang's CUDA-graph capture (the warm-up runs before each capture
    included: the operators compile their plans there). Every other forward (eager, wider graphs) is SGLang's layers.

    The choice has to be the same on every DP rank -- the operators' collectives are their own, and a rank that leaves
    them deadlocks the step (out/sglang0523/glm g20p_ov_ng: the step stops inside run_eagle_verify, GPUs spinning).
    The graph widths are captured together, but what _build reads is this rank's own batch (batch_size, the row count,
    the DSA backend's real_page_table), and under DP attention the ranks' batches differ. So the answer is reduced
    over the ranks: a replay where any rank cannot run the operators runs SGLang's layers everywhere. The reduction is
    the DP metadata SGLang already synchronized for this forward (global_num_tokens: every rank's row count of this
    step, all-gathered in the scheduler's MLP sync before the forward) -- no extra collective, and nothing the CUDA
    graph would capture, since it is read on the host before the replay."""
    from sglang.srt.model_executor.runner_utils.capture_mode import get_is_capture_mode
    if _PAGED is None or not get_is_capture_mode():
        return None
    a = _PAGED.refresh(fwd)
    if a is None or a.B > config.LAYER_MAX_BS:
        return None
    rows = getattr(fwd.forward_batch, 'global_num_tokens_cpu', None)
    if rows is not None:                    # every rank's rows this step (None: no DP sync, single rank)
        n = config.DRAFT_TOKENS
        if any(r is None or r <= 0 or r % n or r // n > config.LAYER_MAX_BS for r in rows):
            if ROUTE_CHECK:
                logger.info('nv_glm53_dp4tp4 layer operators stand down: rows per rank %s', list(rows))
            return None
    return a


def _check_norm(norm, where):
    w = norm.weight
    assert w.dtype == torch.bfloat16 and tuple(w.shape) == (config.HIDDEN,), (where, w.dtype, tuple(w.shape))
    assert abs(float(norm.variance_epsilon) - config.EPS) < 1e-12, (where, norm.variance_epsilon)
    return w.contiguous()


class Layer:
    """nvfp4/dp4_layer_idx / nvfp4/dp4_layer_noidx over the decoder layers their role names (the MoE layers, 3 ..
    77): the route's loop (route.py) calls ``mod.aa_layer_run(pre, residual, batch, selection)`` from the layer's
    input seam's output and residual to the next layer's (input_layernorm of layer L + 1; after layer 77 the model's
    final norm, the same fused_add_rmsnorm) in the forwards layer_batch() picks; the wrapper on the layer's own
    forward declines every call (SGLang's layer: its rank-local operators are not bound on these layers).

    ``target`` is the benchmark's (glm_dp4tp4layer_common.build_target): SGLang's TP4 group (the DP-attention group at
    attention TP 1), per layer the attention as the rank-local adapters bind it (_layer: the weights and pools by
    reference), ``norm_post`` / ``norm_next`` / ``eps`` and the MoE's TP4 slice under ``mlp`` (the Moe adapter's
    tensors); ``comm`` / ``moe`` / ``bound`` (the benchmark's baseline objects, which ``run`` must not use) are None.
    prepare(target) once at bind on every rank together (its symmetric-memory rendezvous)."""

    def __init__(self, indexed):
        self.indexed, self.target, self.batch = indexed, None, None

    def make(self, op, rows, mods, ctx):
        from sglang.srt.distributed import get_tp_group
        runner, model = ctx.runner, ctx.model
        assert all(config.indexed(i) == self.indexed and not config.dense(i) for i, _ in mods)
        self.batch = _paged(runner)
        base = _target([(i, layer.self_attn) for i, layer in mods], runner)
        for k, (i, layer) in enumerate(mods):
            w = base.layers[k]
            _check_moe(layer.mlp, i)
            e, g, s = layer.mlp.experts, layer.mlp.gate, layer.mlp.shared_experts
            w.mlp = SimpleNamespace(router_w=g.weight, router_bias=g.e_score_correction_bias,
                                    act_scale_inv=e.w13_input_scale_quant, w13=e.w13_weight,
                                    w13_scale=e.w13_weight_scale, w2=e.w2_weight, w2_scale=e.w2_weight_scale,
                                    g1_scale_c=e.g1_scale_c, g1_alphas=e.g1_alphas, g2_alphas=e.g2_alphas,
                                    shared_gate_up=s.gate_up_proj.weight, shared_down=s.down_proj.weight)
            nxt = model.layers[i + 1].input_layernorm if i + 1 < config.LAYERS else model.norm
            w.norm_post = _check_norm(layer.post_attention_layernorm, f'layer {i} post_attention_layernorm')
            w.norm_next = _check_norm(nxt, f'layer {i} next norm')
            w.eps, w.moe, w.bound = config.EPS, None, None
        tp = get_tp_group()
        assert tp.world_size == config.TP, tp.world_size
        self.target = SimpleNamespace(
            rank=tp.rank_in_group, world=tp.world_size, device=torch.device('cuda', torch.cuda.current_device()),
            comm=None, group=tp.device_group, cpu_group=tp.cpu_group, group_name=tp.cpu_group.group_name,
            layers=base.layers, layer_ids=base.layer_ids, cos_sin=base.cos_sin, eps=config.EPS,
            softmax_scale=base.softmax_scale, router_top_k=config.TOP_K)
        blk13, why = _blk13_on(runner)
        own_block = None
        if blk13:
            # the blocked W13 in SGLang's own tensor (no second copy: 768 MB per layer would be ~58 GB per rank)
            own_block = _blk13_in_place(op, base.layers, mods)
        else:
            # the unblocked G1 on SGLang's W13 as it is
            if hasattr(op, 'BLK13'):                    # dp4_layer_idx(_v2): its module switch
                op.BLK13 = 0
            elif hasattr(getattr(op, 'MOE', None), 'block_w13'):
                op.MOE.block_w13 = lambda w13: None     # dp4_layer_noidx(_v2): gemm1_blocked=None
        logger.info('nv_glm53_dp4tp4 %s: blocked W13 %s (%s)', 'idx' if self.indexed else 'noidx',
                    'on, in place' if blk13 else 'off', why)
        # dp4_layer_idx_v2's K-split o_proj (54 <= rows per rank <= 96): the 2-CTA GEMM variant (its KS_2CTA, up to
        # KS_2CTA_MAXM = 60 rows) deadlocks rarely on a DP4 fake-PD decode node at the padded 60-row width
        # (out/sglang0523/glm ht1/ht2/ht3/ht7/ht9: one 2-CTA cluster never reaches the split-K reduction, the other
        # 71 spin on it, every peer then waits on this rank). The 1-CTA GemmKS at that width costs ~1 %.
        ks2 = apply_ks_2cta(op)
        if ks2 is not None:
            logger.info('nv_glm53_dp4tp4 idx: K-split o_proj 2-CTA variant %s (GLM53_KS_2CTA)', 'on' if ks2 else 'off')
        snap = os.environ.get('GLM53_MEM_SNAPSHOT')       # debug: where the operator's prepare puts its memory
        if snap and self.target.rank == 0:
            torch.cuda.synchronize()
            free0 = torch.cuda.mem_get_info()[0]
            torch.cuda.memory._record_memory_history(max_entries=200000)
        if FIXMEM_PREPARE_B and not self.indexed and hasattr(getattr(op, 'ATT', None), 'PREPARE_B'):
            # fixmem: the shared-layer attention's plans for the widths SGLang captures only (DP4_PREPARE_B's job): the
            # layer operator runs in captured verifies alone, each plan's buffers are memory
            bs = _graph_bs(runner)
            if bs:
                op.ATT.PREPARE_B = tuple(b for b in bs if b <= config.LAYER_MAX_BS)
                logger.info('nv_glm53_dp4tp4 nvfp4/dp4_layer_noidx: plans for the captured widths %s', op.ATT.PREPARE_B)
        if hasattr(op, 'prepare'):
            op.prepare(self.target)
        if own_block is not None:
            _moe_module(op).block_w13 = own_block
        if snap and self.target.rank == 0:
            torch.cuda.synchronize()
            tag = 'idx' if self.indexed else 'noidx'
            torch.cuda.memory._dump_snapshot(f'{snap}/{tag}.pickle')
            torch.cuda.memory._record_memory_history(enabled=None)
            logger.info('nv_glm53_dp4tp4 mem snapshot %s: prepare took %.2f GB (device free %.2f -> %.2f GB)', tag,
                        (free0 - torch.cuda.mem_get_info()[0]) / 2**30, free0 / 2**30, torch.cuda.mem_get_info()[0] / 2**30)
        logger.info('nv_glm53_dp4tp4 %s: prepared over layers %s', 'nvfp4/dp4_layer_' + ('idx' if self.indexed else
                    'noidx'), list(self.target.layer_ids))
        runs = []
        for k, (i, layer) in enumerate(mods):
            layer.aa_layer_run = self._run(op, k)
            runs.append(lambda *args, **kwargs: None)
        return runs

    def _run(self, op, k):
        target = self.target
        if self.indexed:
            def run(pre, residual, a, selection):
                return op.run(target, k, pre, residual, a.positions, a.out_cache_loc, a.seq_lens, a.block_table)
        else:
            def run(pre, residual, a, selection):
                assert selection is not None and selection.dtype == torch.int32 \
                    and tuple(selection.shape) == (a.M, config.INDEX_TOPK), 'no selection handed down'
                pre_next, res_next = op.run(target, k, pre, residual, a.positions, a.out_cache_loc, a.seq_lens,
                                            a.block_table, selection)
                return pre_next, res_next, selection
        return run

    def prologue(self, op, fwd):
        a = layer_batch(fwd)
        if a is not None and hasattr(op, 'begin_forward'):
            op.begin_forward(self.target, a.positions, a.out_cache_loc, a.seq_lens, a.block_table)


def _graph_bs(runner):
    """The decode / verify CUDA-graph batch sizes the server captures, or None."""
    cfg = getattr(getattr(runner, 'server_args', None), 'cuda_graph_config', None)
    decode = cfg.get('decode') if isinstance(cfg, dict) else getattr(cfg, 'decode', None)
    bs = decode.get('bs') if isinstance(decode, dict) else getattr(decode, 'bs', None)
    return tuple(int(b) for b in bs) if bs else None


ADAPTERS: dict[str, object] = {
    'nvfp4/dp4_attn_idx': AttnIdx(),
    'nvfp4/dp4_attn_noidx': AttnNoidx(),
    'nvfp4/dp4_moe': Moe,
    'nvfp4/dp4_ffn': Ffn,
    'nvfp4/dp4_layer_idx': Layer(indexed=True),
    'nvfp4/dp4_layer_noidx': Layer(indexed=False),
    'nvfp4/dp4_layer_idx_v2': Layer(indexed=True),
    'nvfp4/dp4_layer_noidx_v2': Layer(indexed=False),
    # fixmem versions (ops/registry.py): the same interfaces
    'nvfp4/dp4_attn_idx_fm': AttnIdx(),
    'nvfp4/dp4_layer_idx_fm': Layer(indexed=True),
    'nvfp4/dp4_layer_noidx_fm': Layer(indexed=False),
}
