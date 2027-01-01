"""Adapters: SGLang's loaded module <-> an operator's interface, one per REGISTRY name.

An adapter is an object (a module or a namespace) with

  make(mod, op, rows, layer_id) -> run
      called once per bound module at bind time (after process_weights_after_loading, before graph capture, every
      rank in the same order). ``mod`` is SGLang's module (ops/registry.py: the role's class), ``op`` the
      operator's module, ``rows`` the row counts it serves. Check the layout of the weights it will read here
      (dtype / shape / post-processing), not on the hot path.
  run(*args, **kwargs)
      called with exactly the arguments SGLang's forward of that module gets, inside the route's loop only. Returns
      what SGLang's forward would (the same tensor contract: e.g. self_attn's o_proj partial when SGLang defers the
      reduce, the MoE's TP-reduced output unless the next seam reduces), or None to leave the call to SGLang's
      forward (a row count outside ``rows``, a mode it does not serve).
  prologue(op, device)   (optional)
      once per routed forward before layer 0 (CUDA-graph re-arms of persistent kernels).
  finish(op)   (optional)
      once after every module of the role was made (collective, every rank: an operator's own prepare). ``make`` may
      return None for a module it does not serve: that module is not wrapped.

The signatures SGLang 0.5.19 calls (sglang/srt/models/kimi_k3.py):

  mla / kda   self_attn(hidden_states=, positions=, forward_batch=, zero_allocator=)
  moe         mlp(hidden_states, prefix_sum=, forward_batch=)    (attn-res path; prefix_sum is folded into the tail add)
  mlp         mlp(hidden_states, prefix_sum=, forward_batch=)
  layer       layer(positions=, hidden_states=, forward_batch=, residual=, attn_res=, zero_allocator=,
                    input_sharded=, keep_sharded=) -> (hidden_states, residual, sharded)

and SGLang 0.5.23 (compat.V0523; the layer_boundary decoder):

  mla / kda   the same; the return value the o_proj TP partial (the layer's stage boundary owes the sum and completes
              it in K3's fused all-reduce from the symmetric o_proj buffer)
  moe         mlp(hidden_states, prefix_sum=)       no forward_batch: the route's CURRENT.fb
  mlp         mlp(hidden_states)                    returns the TP partial (down_proj reduce_results=False: the
                                                    stage boundary owes the sum and adds the residual)
  layer       layer(positions=, hidden_states=, forward_batch=, zero_allocator=, capture_gathered=) -> hidden_states;
              the residual stream is forward_batch.residual_stream, the bank the model's attn_bank (CURRENT.bank)
"""
from __future__ import annotations

import functools
import logging

import torch

from .. import config

logger = logging.getLogger(__name__)
ROWS = 8                          # DSPARK block 7 + the bonus row: rows per request in a verify
FORWARD = [0]                     # the route's forward count (route.TargetRoute.forward): per-forward caches key on it


class _Current:
    """What the route's loop hands the adapters SGLang 0.5.23 no longer passes: the forward batch (set for the
    duration of a routed forward, else None) and the model's attention-residual bank holder (set at bind)."""
    fb = None
    bank = None


CURRENT = _Current()


def _fb(forward_batch):
    """The call's forward batch, or the routed forward's (0.5.23 calls the MoE / dense MLP without one)."""
    return forward_batch if forward_batch is not None else CURRENT.fb


def _decode_loc(be, fb):
    """The verify's KV write locations as the MLA kernels take them: 0.5.19's out-of-graph translated copy when it
    has one, else out_cache_loc (0.5.23: physical on every pool, eager or captured)."""
    loc = getattr(be, '_decode_kernel_loc', None)
    return fb.out_cache_loc if loc is None else loc


def _verify_bs(fb, n, rows):
    """The verify's request count if this forward is one the k3dcpep* operators serve (TARGET_VERIFY, static layout,
    8 rows per request, ``n`` in ``rows``, not FlashInfer's autotune dummy run), else None."""
    from sglang.srt.layers.logits_processor import get_in_autotune_dummy_run
    if not fb.forward_mode.is_target_verify() or n not in rows or get_in_autotune_dummy_run():
        return None
    spec = fb.spec_info
    if spec is None or spec.draft_token_num != ROWS or getattr(spec, 'ragged_verify_layout', None) is not None:
        return None
    bs = fb.batch_size
    return bs if bs * ROWS == n else None


def _want(t, shape, dtype, what):
    assert tuple(t.shape) == tuple(shape) and t.dtype == dtype, \
        f'{what}: {t.dtype} {tuple(t.shape)}, the operator wants {dtype} {tuple(shape)}'
    return t


def _contiguous(w, layer_id):
    """Assert the weights' layout, and hand them out detached (the same storage): SGLang leaves some parameters
    requires_grad (KDA conv_weights, A_log, ...), which CuTe-DSL's from_dlpack refuses to export (out/agentx/r1 ops
    try 2)."""
    for k, t in w.items():
        assert t.is_contiguous(), f'layer {layer_id}: {k} not contiguous {tuple(t.stride())}'
        w[k] = t.detach()


def _backends(fb):
    """(the MLA backend, the KDA backend) this forward runs, from SGLang's forward context (what RadixAttention /
    RadixLinearAttention call): HybridLinearAttnBackend (full_attn_backend | linear_attn_backend), its full side a
    HybridAttnBackend (prefill | decode, picked per forward mode) over the cute-dsl MLA backend (out/agentx/r1 ops
    tries 1 and 3)."""
    from sglang.srt.layers.attention.trtllm_mla_backend import TRTLLMMLABackend
    from sglang.srt.model_executor.forward_context import get_attn_backend
    top = get_attn_backend()
    full, kda = getattr(top, 'full_attn_backend', top), getattr(top, 'linear_attn_backend', None)
    for _ in range(4):
        if isinstance(full, TRTLLMMLABackend):
            break
        if hasattr(full, '_select_backend'):
            full = full._select_backend(fb.forward_mode)
        elif hasattr(full, 'full_attn_backend'):
            full = full.full_attn_backend
        else:
            break
    assert isinstance(full, TRTLLMMLABackend), f'MLA backend {type(full).__name__} (top {type(top).__name__})'
    return full, kda


def _symm_partial(mod, partial):
    """The attention partial in the fused all-reduce's symmetric o_proj buffer (the decoder layer's
    k3_ar_fusion.all_reduce pulls it through the buffer's multicast alias)."""
    from sglang.srt.models import kimi_k3 as _sgl
    out = _sgl._k3_symm_o_proj_out(mod.o_proj, partial)
    out.copy_(partial)
    return out


def _rearm(op, device):
    op.rearm(device)


# --------------------------------------------------------------------------------------------- MLA (24 layers)
class MLA:
    """KimiK3MLAAttention.forward of a DCP8 verify: ``run_attn`` (q_a | kv_a, the norms, full-head q_b, W_UK, the fp8
    KV write of this rank's rows, the split-KV attention over this rank's cyclic slice, packed into SGLang's
    all-to-all send layout [8, N, 12, 514]), SGLang's all-to-all over the DCP group (dcp_a2a_lse_reduce's), then
    ``run_out`` (LSE combine, W_UV, the output gate, o_proj) into the symmetric o_proj buffer.
    """

    def __init__(self):
        self.batch = None             # ((FORWARD, bs), the forward's metadata in the operator's form): the 24 layers'
        self.workspace = {}           # device -> the operator's workspace

    def make(self, mod, op, rows, layer_id):
        return functools.partial(self.run, mod, op, rows, self.weights(mod, layer_id))

    @staticmethod
    def weights(mod, layer_id):
        assert mod.use_output_gate and mod.all_reduce_fusion, f'layer {layer_id}: MLA without gate / fused AR'
        assert mod.w_kc_qrep is not None and mod.q_b_proj_qrep_weight is not None, \
            f'layer {layer_id}: no --dcp-replicate-q-proj weights'
        for norm in (mod.q_a_layernorm, mod.kv_a_layernorm):
            assert abs(norm.variance_epsilon - config.EPS) < 1e-12, norm.variance_epsilon
        bf16, H, h = torch.bfloat16, config.HIDDEN, config.HEADS // config.TP
        w = dict(
            w_qkv_a=_want(mod.fused_qkv_a_proj_with_mqa.weight, (config.Q_LORA + config.KV_LORA + config.ROPE, H),
                          bf16, 'fused_qkv_a_proj_with_mqa'),
            q_a_norm=_want(mod.q_a_layernorm.weight, (config.Q_LORA,), bf16, 'q_a_layernorm'),
            kv_a_norm=_want(mod.kv_a_layernorm.weight, (config.KV_LORA,), bf16, 'kv_a_layernorm'),
            w_q_b=_want(mod.q_b_proj_qrep_weight, (config.HEADS * (config.NOPE + config.ROPE), config.Q_LORA), bf16,
                        'q_b_proj_qrep_weight'),
            w_kc=_want(mod.w_kc_qrep, (config.HEADS, config.NOPE, config.KV_LORA), bf16, 'w_kc_qrep'),
            w_g=_want(mod.g_proj.weight, (h * config.V_DIM, H), bf16, 'g_proj'),
            w_o=_want(mod.o_proj.weight, (H, h * config.V_DIM), bf16, 'o_proj'))
        _contiguous(w, layer_id)
        # post_load_weights' view of kv_b's v rows: [12, 128, 512] contiguous, seen as [12, 512, 128] (the benchmark's)
        w['w_vc'] = _want(mod.w_vc, (h, config.KV_LORA, config.V_DIM), bf16, 'w_vc').detach()
        assert w['w_vc'].stride() == (config.V_DIM * config.KV_LORA, 1, config.KV_LORA), w['w_vc'].stride()
        return w

    def _batch(self, fb, bs, device):
        """This forward's verify metadata in the operator's (rank-0) form: built by its first MLA layer, reused."""
        key = (FORWARD[0], bs)
        if self.batch is not None and self.batch[0] == key:
            return self.batch[1]
        from sglang.srt.models import kimi_k3 as _sgl
        par = _sgl.get_parallel()
        assert par.dcp_enabled and par.dcp_size == config.DCP, (par.dcp_enabled, par.dcp_size)
        rank = par.dcp_rank
        be, _ = _backends(fb)
        md = getattr(fb, 'decode_trtllm_mla_metadata', None) or be.forward_decode_metadata
        assert md.seq_lens_k is not None and md.global_seq_lens_k is not None, 'no DCP verify lengths'
        loc = _decode_loc(be, fb)
        ws = self.workspace.get(device)
        if ws is None:
            ws = self.workspace[device] = torch.zeros(be.workspace_buffer.numel() * be.workspace_buffer.element_size(),
                                                      dtype=torch.int8, device=device)
        # the graph's page table is a column slice of a wider buffer: the operator reads a compact [bs, W] one
        b = dict(loc=torch.where(loc > 0, loc.to(torch.int64) - rank, -1),
                 block_tables=md.block_kv_indices[:bs].contiguous(),
                 seq_lens=md.seq_lens_k[:bs],
                 causal=md.global_seq_lens_k[:bs].to(torch.int32) - rank, max_seq_len=int(md.max_seq_len_k),
                 workspace=ws, backend=be, group=par.dcp_group)
        for k in ('block_tables', 'seq_lens'):
            assert b[k].dtype == torch.int32 and b[k].is_contiguous(), (k, b[k].dtype, b[k].stride())
        self.batch = (key, b)
        return b

    def run(self, mod, op, rows, w, *args, hidden_states=None, forward_batch=None, **kwargs):
        fb = forward_batch
        if hidden_states is None or fb is None:
            return None
        N = hidden_states.shape[0]
        bs = _verify_bs(fb, N, rows)
        if bs is None:
            return None
        b = self._batch(fb, bs, hidden_states.device)
        be, radix = b['backend'], mod.attn_mqa_for_dcp_decode
        scale = getattr(mod, 'aa_bmm1_scale', None)
        if scale is None:
            scale = mod.aa_bmm1_scale = float(be._compute_decode_bmm1_scale(radix))
        kv = be.token_to_kv_pool.get_key_buffer(radix.layer_id)
        kv = kv.view(-1, config.PAGE_SIZE, config.KV_LORA + config.ROPE).unsqueeze(1)
        send = torch.empty((config.DCP, N, config.HEADS // config.DCP, config.KV_LORA + 2), dtype=torch.bfloat16,
                           device=hidden_states.device)
        op.run_attn(hidden_states, w['w_qkv_a'], w['q_a_norm'], w['kv_a_norm'], w['w_q_b'], w['w_kc'], kv, b['loc'],
                    b['block_tables'], b['seq_lens'], b['causal'], b['max_seq_len'], scale, b['workspace'], send)
        recv = torch.empty_like(send)
        b['group'].all_to_all_single(recv.reshape(-1).view(torch.uint8), send.reshape(-1).view(torch.uint8))
        return _symm_partial(mod, op.run_out(recv, hidden_states, w['w_vc'], w['w_g'], w['w_o']))


# --------------------------------------------------------------------------------------------- KDA (69 layers)
class KDA:
    """KimiK3DeltaAttention.forward of a verify: the whole layer up to its o_proj partial (projections, the short conv
    over the request's 8 steps continuing its conv state, the gated delta-rule verify reading the recurrent state,
    the replay-SSM rings, the gated RMSNorm, o_proj) on the layer's mamba pool views (SGLang's KDA backend's), into
    the symmetric o_proj buffer. Padded requests carry slot -1: the operator reads and writes no state for them."""

    prologue = staticmethod(_rearm)

    def make(self, mod, op, rows, layer_id):
        assert abs(float(mod.attn.lower_bound) - op.LOWER_BOUND) < 1e-12, mod.attn.lower_bound
        return functools.partial(self.run, mod, op, rows, layer_id, self.weights(mod, layer_id))

    @staticmethod
    def weights(mod, layer_id):
        attn = mod.attn
        assert mod.all_reduce_fusion and mod.use_full_rank_gate and mod._bfa_w is not None, \
            f'layer {layer_id}: KDA without fused AR / full-rank gate / merged [f_a | b]'
        assert getattr(attn, 'bias', None) is None, f'layer {layer_id}: a conv bias'
        assert abs(float(attn.lower_bound) + 5.0) < 1e-12, attn.lower_bound
        assert abs(float(mod.o_norm.eps) - config.EPS) < 1e-12, mod.o_norm.eps
        bf16, f32, H = torch.bfloat16, torch.float32, config.HIDDEN
        d = config.HEADS // config.TP * config.KDA_HEAD_DIM                                 # 1536
        w = dict(
            w_qkvg=_want(mod.fused_qkvg_proj.weight, (4 * d, H), bf16, 'fused_qkvg_proj'),
            w_bfa=_want(mod._bfa_w, (144, H), bf16, '_bfa_w'),
            w_fb=_want(mod._bfa_f_b_w, (d, config.KDA_HEAD_DIM), bf16, '_bfa_f_b_w'),
            conv_w=_want(attn.conv_weights, (3 * d, config.KDA_CONV), f32, 'conv_weights'),
            A_log=_want(attn.A_log.reshape(-1), (config.HEADS // config.TP,), f32, 'A_log'),
            dt_bias=_want(attn.dt_bias, (d,), f32, 'dt_bias'),
            o_norm=_want(mod.o_norm.weight, (config.KDA_HEAD_DIM,), bf16, 'o_norm'),
            w_o=_want(mod.o_proj.weight, (H, d), bf16, 'o_proj'))
        _contiguous(w, layer_id)
        return w

    @staticmethod
    def state(mod, fb, bs, layer_id):
        """The verify's KDA state views of the layer (the k3dcpep / k3layer ``ctx``), or None when this is not the
        replay-SSM verify the operators write the rings of."""
        _, kda = _backends(fb)
        cache = kda.req_to_token_pool.mamba2_layer_cache(mod.attn.layer_id)
        if getattr(cache, 'intermediate_ssm', None) is not None or getattr(cache, 'replayssm_rawv', None) is None:
            return None               # not the replay-SSM verify whose rings the operator writes
        idx = kda.forward_metadata.mamba_cache_indices[:bs]
        if idx.dtype != torch.int32:
            idx = idx.to(torch.int32)
        conv, ssm, win = cache.conv[0], cache.temporal, cache.intermediate_conv_window[0][:bs]
        rings = (cache.replayssm_rawv, cache.replayssm_rawk, cache.replayssm_g, cache.replayssm_beta)
        if not getattr(mod, 'aa_kda_checked', False):
            d3 = 3 * config.HEADS // config.TP * config.KDA_HEAD_DIM
            assert tuple(conv.shape[1:]) == (config.KDA_CONV - 1, d3) and conv.dtype == torch.bfloat16, conv.shape
            assert tuple(win.shape[1:]) == (ROWS, config.KDA_CONV - 1, d3), win.shape
            assert tuple(ssm.shape[1:]) == (config.HEADS // config.TP, 128, 128) and ssm.dtype == torch.bfloat16
            for t in (conv, ssm, win, *rings):
                assert t.is_contiguous(), f'layer {layer_id}: a KDA state view is strided {tuple(t.stride())}'
            mod.aa_kda_checked = True
        return dict(cache_indices=idx, conv_state=conv, ssm_state=ssm, conv_window=win, ring_rawv=rings[0],
                    ring_rawk=rings[1], ring_g=rings[2], ring_beta=rings[3])

    def run(self, mod, op, rows, layer_id, w, *args, hidden_states=None, forward_batch=None, **kwargs):
        fb = forward_batch
        if hidden_states is None or fb is None:
            return None
        bs = _verify_bs(fb, hidden_states.shape[0], rows)
        ctx = None if bs is None else self.state(mod, fb, bs, layer_id)
        if ctx is None:
            return None
        partial = op.run(hidden_states, w['w_qkvg'], w['w_bfa'], w['w_fb'], w['conv_w'], w['A_log'], w['dt_bias'],
                         w['o_norm'], w['w_o'], ctx['conv_state'], ctx['ssm_state'], ctx['cache_indices'],
                         ctx['conv_window'], ctx['ring_rawv'], ctx['ring_rawk'], ctx['ring_g'], ctx['ring_beta'])
        return _symm_partial(mod, partial)


# --------------------------------------------------------------------------------------------- MoE (layers 1..92)
class MoE:
    """KimiK3MoE.forward (attn-res path) of a verify: ``run_front`` (the merged front GEMM, router, MXFP8 rows, this
    rank's 112 MXFP4 experts, the shared expert's down GEMM) into SGLang's [latent | shared] symmetric buffer,
    SGLang's two all-reduces (the shared partial, then the latent partial -- without its fused norm), ``run_back``
    (the latent RMSNorm, the up projection, + shared + prefix)."""

    def make(self, mod, op, rows, layer_id):
        w = self.weights(mod, layer_id)
        return functools.partial(self.run, op, rows, w, w['local_expert_offset'])

    @staticmethod
    def weights(mod, layer_id):
        assert mod._eligible_for_fused_front and mod._front_w is not None, f'layer {layer_id}: no merged front'
        assert list(mod._front_sizes) == [2 * 768, config.EXPERTS, config.LATENT], mod._front_sizes
        assert not getattr(mod, '_dp_attention', False) and not mod._ep_a2a, f'layer {layer_id}: DP attention / EP a2a'
        assert abs(mod.routed_expert_norm.variance_epsilon - config.EPS) < 1e-12
        ex = mod.experts
        assert ex.moe_ep_size == config.EP, ex.moe_ep_size
        bf16, f32, H = torch.bfloat16, torch.float32, config.HIDDEN
        local = config.EXPERTS // config.EP
        w = dict(
            w_front=_want(mod._front_w, (2 * 768 + config.EXPERTS + config.LATENT, H), bf16, '_front_w'),
            e_bias=_want(mod.gate.e_score_correction_bias, (config.EXPERTS,), f32, 'e_score_correction_bias'),
            w13=_want(ex.w13_weight, (local, 2 * config.MOE_INTER, config.LATENT // 2), torch.uint8, 'w13_weight'),
            w13_scale=ex.w13_weight_scale,
            w2=_want(ex.w2_weight, (local, config.LATENT, config.MOE_INTER // 2), torch.uint8, 'w2_weight'),
            w2_scale=ex.w2_weight_scale,
            gemm1_alpha=_want(ex.gemm1_alpha, (local,), f32, 'gemm1_alpha'),
            gemm1_beta=_want(ex.gemm1_clamp_limit, (local,), f32, 'gemm1_clamp_limit'),
            w_shared_down=_want(mod.shared_experts.down_proj.weight, (H, 768), bf16, 'shared down_proj'),
            norm_w=_want(mod.routed_expert_norm.weight, (config.LATENT,), bf16, 'routed_expert_norm'),
            w_up=_want(mod.routed_expert_up_proj.weight, (H, config.LATENT), bf16, 'routed_expert_up_proj'))
        assert tuple(w['w13_scale'].shape) == (local, 2 * config.MOE_INTER, config.LATENT // 32), w['w13_scale'].shape
        assert tuple(w['w2_scale'].shape) == (local, config.LATENT, config.MOE_INTER // 32), w['w2_scale'].shape
        _contiguous(w, layer_id)
        w['local_expert_offset'] = local * ex.moe_ep_rank
        return w

    def run(self, op, rows, w, offset, hidden_states, *args, prefix_sum=None, forward_batch=None, **kwargs):
        forward_batch = _fb(forward_batch)
        if forward_batch is None or prefix_sum is None:
            return None
        N = hidden_states.shape[0]
        if _verify_bs(forward_batch, N, rows) is None:
            return None
        from ..compat import k3_ar_fusion as _ar
        k3_ar_fusion = _ar()
        if not k3_ar_fusion.enabled():
            return None
        H, L = config.HIDDEN, config.LATENT
        buf = k3_ar_fusion.symm_buffer(k3_ar_fusion.MOE_LATENT_SHARED, N, L + H, hidden_states.dtype).view(-1)
        latent, shared = buf[:N * L].view(N, L), buf[N * L:].view(N, H)
        op.run_front(hidden_states, w['w_front'], w['e_bias'], w['w13'], w['w13_scale'], w['gemm1_alpha'],
                     w['gemm1_beta'], w['w2'], w['w2_scale'], w['w_shared_down'], offset, latent, shared)
        # SGLang's two collectives in its order (the latent's must follow the shared one's: shared pull semaphores),
        # on the one stream: nothing may run beside the operators' persistent kernels
        k3_ar_fusion.all_reduce_low_sm(shared, num_blocks=4, unroll=8)
        k3_ar_fusion.all_reduce(latent)
        return op.run_back(latent, shared, prefix_sum, w['norm_w'], w['w_up'])


# --------------------------------------------------------------------------------------------- dense MLP (layer 0)
class MLP:
    """KimiK3MLP.forward of layer 0 in a verify: gate_up, SiTU-and-mul, down (``run``: the TP partial), then the
    all-reduce down_proj would do and the prefix add (0.5.19). On 0.5.23 SGLang's down_proj does not reduce
    (reduce_results=False): the layer's FFN stage boundary owes the TP sum and the residual add, so the partial is
    what SGLang's module returns and what the adapter returns."""

    def make(self, mod, op, rows, layer_id):
        from ..compat import V0523
        assert not getattr(mod, '_dp_attention', False) and not mod._dense_attn_tp
        self.partial = V0523
        assert mod.down_proj.reduce_results != self.partial, (mod.down_proj.reduce_results, V0523)
        act = mod.act_fn
        assert (act.beta, act.linear_beta) == (4.0, 25.0), (act.beta, act.linear_beta)
        inter = config.DENSE_INTER // config.TP
        w = dict(w_gate_up=_want(mod.gate_up_proj.weight, (2 * inter, config.HIDDEN), torch.bfloat16, 'gate_up_proj'),
                 w_down=_want(mod.down_proj.weight, (config.HIDDEN, inter), torch.bfloat16, 'down_proj'))
        _contiguous(w, layer_id)
        return functools.partial(self.run, op, rows, w)

    def run(self, op, rows, w, hidden_states, *args, prefix_sum=None, forward_batch=None, **kwargs):
        forward_batch = _fb(forward_batch)
        if forward_batch is None or _verify_bs(forward_batch, hidden_states.shape[0], rows) is None:
            return None
        if self.partial:
            return op.run(hidden_states, w['w_gate_up'], w['w_down'])
        from sglang.srt.distributed import tensor_model_parallel_all_reduce
        out = tensor_model_parallel_all_reduce(op.run(hidden_states, w['w_gate_up'], w['w_down']))
        return out if prefix_sum is None else out + prefix_sum


# --------------------------------------------------------------------------------------------- whole decoder layers
class K3Layer:
    """    SGLang's non-write layer is exactly the task's layer: it enters with ``hidden_states`` the whole running prefix
    ``h`` and ``residual`` None, aggregates over ``attn_res.block_residual`` (the bank) with ``num_valid_blocks`` =
    ``prev_valid_blocks`` rows (``nvb``), and returns h_next = up + shared + x with residual None. Not served: layer
    0 (the dense MLP), the block-write layers (12, 24, ..., 84: they snapshot h into the bank and leave it out of the
    output) and SP-MoE layers -- their modules stay with the role operators / SGLang. Each tree gets its ``target``
    (rank, groups, max_rows 384, its layers' weights dicts in layer order) and its own ``prepare`` at ``finish``.

    MLA: the operator runs as DCP rank r itself, so out_cache_loc and the global lengths go in as the engine has
    them; ``max_seq_len`` and the decode constants are put into the layer's dict from the backend on first use.
    """

    MAX_ROWS = 384

    def __init__(self):
        self.layers = {'kda': [], 'mla': []}      # kind -> [(layer id, weights dict)] in bind order
        self.targets = {}                         # kind -> the tree's target (after finish)
        self.kernels = {}                         # kind -> the tree's kernel module
        self.mods = {}                            # layer id -> SGLang's decoder layer (the in-place restores)
        self.relaid = {}                          # layer id -> (w13, w2): SGLang's tensors in the operators' layout
        self.front = {}                           # layer id -> SGLang's _front_w with this rank's rows moved first
        self.restores = 0                         # SGLang forwards of a re-laid layer (each restores, then re-lays)

    def make(self, mod, op, rows, layer_id):
        if config.dense(layer_id) or mod.is_block_write_layer or getattr(mod, '_sp_moe', False):
            return None
        assert mod.prev_valid_blocks == -(-layer_id // config.ATTN_RES_BLOCK), (layer_id, mod.prev_valid_blocks)
        kind = 'mla' if config.mla(layer_id) else 'kda'
        self.mods[layer_id] = mod
        w = {'layer_id': layer_id, 'nvb': mod.prev_valid_blocks}
        w.update((MLA if kind == 'mla' else KDA).weights(mod.self_attn, layer_id))
        w.update(MoE.weights(mod.mlp, layer_id))
        bf16 = torch.bfloat16
        for key, norm in (('input_norm', mod.input_layernorm), ('post_attn_norm', mod.post_attention_layernorm),
                          ('attn_res_norm', mod.self_attention_res_norm), ('mlp_res_norm', mod.mlp_res_norm)):
            assert abs(norm.variance_epsilon - config.EPS) < 1e-12, (key, norm.variance_epsilon)
            w[key] = _want(norm.weight, (config.HIDDEN,), bf16, key).detach()
        for key, proj in (('attn_res_proj', mod.self_attention_res_proj), ('mlp_res_proj', mod.mlp_res_proj)):
            w[key] = _want(proj.weight, (1, config.HIDDEN), bf16, key).detach().reshape(-1)
        if kind == 'mla':
            from sglang.srt.environ import envs
            w.update(skip_softmax=envs.SGLANG_SKIP_SOFTMAX_DECODE_THRESHOLD_SCALE_FACTOR.get(), lse_base_e=True)
        index = len(self.layers[kind])
        self.layers[kind].append((layer_id, w))
        from ..compat import V0523
        return functools.partial(self.run_0523 if V0523 else self.run, kind, index, mod, rows)

    def finish(self, op):
        """Every rank, the same order: each tree's prepare over its target (symmetric buffers, compiles)."""
        import importlib
        import os
        from types import SimpleNamespace
        from sglang.srt.distributed import get_tp_group
        # both trees' experts on SGLang's own weights: by default kda gathers all 896 experts
        # onto every rank and keeps a block-ordered copy of the local ones, mla a tile-major copy, per layer -- ~1.85 GB
        # a layer each, which never fit next to SGLang's. K3_BALANCED_EP stays off. K3_WBLOCKS / K3_W_TILED are on where
        # fused.wlayout_on() says (K3_WLAYOUT: a PD decode node by default), and then the layout is made in SGLang's
        # own w13 / w2 storage (relayout_experts, in place) and handed to the trees in place of their copies: no second
        # copy, SGLang's row-major one is gone. A forward SGLang runs on such a layer (prefill, a verify the operator
        # declines) restores the row-major bytes around it (_restored_forward).
        os.environ.setdefault('K3_BALANCED_EP', '0')
        from .registry import wlayout_on
        on, why = wlayout_on()
        os.environ.setdefault('K3_WBLOCKS', '1' if on else '0')
        os.environ.setdefault('K3_W_TILED', '1' if on else '0')
        inplace = {'kda': os.environ['K3_WBLOCKS'] == '1', 'mla': os.environ['K3_W_TILED'] == '1'}
        logger.info('nv_kimik3_tp8dcp8ep8 k3layer expert layouts: K3_WBLOCKS=%s K3_W_TILED=%s (%s), in SGLang\'s storage',
                    os.environ['K3_WBLOCKS'], os.environ['K3_W_TILED'], why)
        tp = get_tp_group()
        assert tp.world_size == config.TP, tp.world_size
        device = torch.device('cuda', torch.cuda.current_device())
        for kind in ('kda', 'mla'):
            if not self.layers[kind]:
                continue
            kernel = importlib.import_module(f'{op.__name__}.{kind}.kernel')
            target = SimpleNamespace(rank=tp.rank_in_group, world=tp.world_size, device=device,
                                     group=tp.device_group, cpu_group=tp.cpu_group,
                                     group_name=tp.cpu_group.group_name, max_rows=self.MAX_ROWS,
                                     layers=[w for _, w in self.layers[kind]],
                                     layer_ids=tuple(L for L, _ in self.layers[kind]), comm=None)
            if inplace[kind]:
                self._relay_in_place(kind, kernel)
                with _trees_take_relaid(kind, kernel, self.layers[kind]):
                    kernel.prepare(target)
                _check_no_copies(kind, kernel, target)
            else:
                kernel.prepare(target)
            if kind == 'kda' and front_on(on):
                self._front_in_place(kernel, target)
            self.targets[kind], self.kernels[kind] = target, kernel
        for layer_id in sorted(self.relaid):      # after every wrap: SGLang's own forwards (the front rows need none:
            mod = self.mods[layer_id]             # _install_front_gemm puts SGLang's front GEMM columns back)
            mod.aa_orig_forward = functools.partial(_restored_forward, self, layer_id, self.relaid[layer_id], None,
                                                    mod.aa_orig_forward)
        if self.relaid:
            logger.info('nv_kimik3_tp8dcp8ep8 k3layer: %d layers\' experts re-laid in place (%.2f GB, no copy)', len(self.relaid),
                        sum(t.numel() for ts in self.relaid.values() for t in ts) / 1e9)
        if self.front:
            torch.cuda.empty_cache()                      # the trees' k3_front_local copies, dropped
            logger.info('nv_kimik3_tp8dcp8ep8 k3layer: %d kda layers\' local front rows read in place from SGLang\'s _front_w '
                        '(%.2f GB of copies released)', len(self.front),
                        len(self.front) * FRONT_LOCAL * config.HIDDEN * 2 / 1e9)

    def _front_in_place(self, kernel, target):
        return inplace.front_in_place(self, kernel, target)

    def _relay_in_place(self, kind, kernel):
        return inplace.relay_in_place(self, kind, kernel)

    def prologue(self, op, device):
        for kind, kernel in self.kernels.items():
            if callable(getattr(kernel, 'prologue', None)):
                kernel.prologue(self.targets[kind])

    def run(self, kind, index, mod, rows, *args, positions=None, hidden_states=None, forward_batch=None,
            residual=None, attn_res=None, zero_allocator=None, input_sharded=False, keep_sharded=False):
        fb = forward_batch
        if fb is None or hidden_states is None or attn_res is None or residual is not None or input_sharded:
            return None
        N = hidden_states.shape[0]
        bs = _verify_bs(fb, N, rows)
        target = self.targets.get(kind)
        if bs is None or target is None or N > self.MAX_ROWS:
            return None
        w = target.layers[index]
        bank = attn_res.block_residual
        if attn_res.num_valid_blocks != w['nvb'] or tuple(bank.shape) != (N, 8, config.HIDDEN):
            return None
        ctx = self._ctx(kind, w, mod, fb, bs)
        if ctx is None:
            return None
        h_next = self.kernels[kind].run(target, index, hidden_states.contiguous(), bank, ctx)
        return h_next, None, False

    def run_0523(self, kind, index, mod, rows, *args, positions=None, hidden_states=None, forward_batch=None,
                 zero_allocator=None, capture_gathered=None, **kwargs):
        """SGLang 0.5.23's KimiK3DecoderLayer.forward. The layer's input is the stream h: written by the previous
        layer (a latent MoE writes the next stream at its exit: the stream holds h, nothing pending), or -- after the
        dense layer 0 -- its pending contribution (the MLP's TP partial, owed its sum, + the residual), folded here
        into h as SGLang's fold does. The output is h_next, written as the stream (what a latent MoE's REPLACE_AT_EXIT
        leaves), so the next layer, the DSPARK capture and the final read see SGLang's state."""
        fb = forward_batch
        if fb is None or hidden_states is None or capture_gathered is not None or kwargs or args:
            return None
        stream = getattr(fb, 'residual_stream', None)
        holder = CURRENT.bank
        attn_res = None if holder is None else holder.current
        if stream is None or attn_res is None:
            return None
        pending = stream.pending
        if pending is None:
            if not isinstance(hidden_states, torch.Tensor) or stream.residual is not hidden_states:
                return None
            N = hidden_states.shape[0]
        else:
            update = pending.update
            if update is None or not update.is_plain_add or pending.value is None:
                return None
            N = pending.value.shape[0]
        bs = _verify_bs(fb, N, rows)
        target = self.targets.get(kind)
        if bs is None or target is None or N > self.MAX_ROWS:
            return None
        w = target.layers[index]
        bank = attn_res.block_residual
        if (attn_res.num_valid_blocks != w['nvb'] or tuple(bank.shape) != (N, 8, config.HIDDEN)
                or getattr(attn_res, 'written_on_slice', False)):
            return None
        ctx = self._ctx(kind, w, mod, fb, bs)
        if ctx is None:
            return None
        if pending is not None:                   # complete the owed sum, add the residual: the stream written as h
            from sglang.srt.layers.layer_boundary.residual import batch as _rb
            hidden_states = _rb.fold(hidden_states, fb)
        h_next = self.kernels[kind].run(target, index, hidden_states.contiguous(), bank, ctx)
        stream.write(h_next)
        return h_next

    def _ctx(self, kind, w, mod, fb, bs):
        """The layer's state views for the tree (KDA's state pool, MLA's KV / page table), or None to decline."""
        if kind == 'kda':
            return KDA.state(mod.self_attn, fb, bs, w['layer_id'])
        else:
            be, _ = _backends(fb)
            md = getattr(fb, 'decode_trtllm_mla_metadata', None) or be.forward_decode_metadata
            if md.seq_lens_k is None or md.global_seq_lens_k is None:
                return None
            radix = mod.self_attn.attn_mqa_for_dcp_decode
            if 'bmm1_scale' not in w:
                w['bmm1_scale'] = float(be._compute_decode_bmm1_scale(radix))
            w['max_seq_len'] = int(md.max_seq_len_k)
            loc = _decode_loc(be, fb)
            kv = be.token_to_kv_pool.get_key_buffer(radix.layer_id)
            return dict(kv_cache=kv.view(-1, config.PAGE_SIZE, config.KV_LORA + config.ROPE).unsqueeze(1),
                        out_cache_loc=loc.to(torch.int64), block_tables=md.block_kv_indices[:bs].contiguous(),
                        seq_lens=md.seq_lens_k[:bs], causal_seqs=md.global_seq_lens_k[:bs].to(torch.int32))


# the experts' and the KDA front rows' layouts in SGLang's own storage: mem/inplace.py
from ..mem import inplace  # noqa: E402
from ..mem.inplace import (FRONT_LOCAL, _check_no_copies, _restored_forward, _trees_take_relaid,  # noqa: E402
                           front_on)


ADAPTERS: dict[str, object] = {
    'k3dcpep_mla': MLA(),
    'k3dcpep_kda': KDA(),
    'k3dcpep_moe': MoE(),
    'k3dcpep_mlp': MLP(),
    'k3layer': K3Layer(),
}
