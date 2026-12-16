"""  inject   dspark_verify.commit_hidden -> DSparkDraftMixin.write_target_hidden_kv, eager, after every verify
  forward  DraftBlockProposer._run_forward -> the draft model's forward (TARGET_VERIFY, 7 rows a request), in the
           draft's CUDA graph
  propose  DsparkDraftSampler.__call__, the draft graph's tail hook (lm_head + all-gather + 7 markov steps, the
           folded proposal, greedy + sampling)

The operator does all three in one ``run(target, inp)``. Here it serves forward + propose: SGLang's injection stays
as it is (eager, at the verify's commit: the slots it writes belong to the requests of that verify, and a request
finished in between may have its slots reused by a prefill before the next draft), and ``run`` gets an empty
``target_hidden`` (its injection is skipped: ``if ninj > 0``). The draft model's ``forward`` calls it -- captured
into the draft graph, after the backend's metadata rebuild the graph records -- and returns its final-norm hidden;
the sampler's hook then only copies the operator's tokens into ``sampler.out``, its corrected logits being
``sampler.corrected_out`` itself (the operator's output buffer, set at bind).

Served: a TARGET_VERIFY draft forward of ``bs`` requests x 7 rows, ``bs`` a graph width in K3_DSPARK_MIN_BS (20) ..
44 (the operator's MAX_BS; its task scored 20 .. 32 even, 40, 44), with the folded sampler in place and no
confidence head. Everything else -- other widths, eager forwards past the graphs, an unfolded proposal -- is
SGLang's, unchanged.

SGLang 0.5.23 (compat.V0523) renamed the sampler's state: no ``folded_sampling`` / ``corrected_out`` / ``temperatures``
/ ``greedy_mask`` attributes; the folded proposal is SGLANG_DSPARK_FOLDED_PROPOSAL, the sampling params are
``sampler.params`` (temperatures clamped at 1e-5, greedy_mask = top_k <= 1), and the [max_bs, 7, V] step logits the
sampling accept reads are ``sampler.step_logits`` (None with SGLANG_DSPARK_USE_GREEDY_DRAFT), here the operator's
corrected-logits buffer itself; with SGLANG_OPT_DSV41_DSPARK_MID_FOLD the tail also writes ``verify_ids``
([anchor | draft tokens]). A draft sampler run by the NVIDIA megakernel plugin is not served.

Switches: K3_DSPARK_OP (1; 0: SGLang's draft everywhere), K3_DSPARK_MIN_BS (20).
"""
from __future__ import annotations

import logging
import os
from types import SimpleNamespace

import torch

logger = logging.getLogger(__name__)

ENABLED = os.environ.get('K3_DSPARK_OP', '1') != '0'
MIN_BS = int(os.environ.get('K3_DSPARK_MIN_BS', '20'))
MAX_BS = 44                       # fused/k3dspark kernel.MAX_BS: its buffers
GAMMA = 7
VOCAB, VOCAB_LOCAL, HIDDEN, LAYERS, TP = 163840, 20480, 7168, 5, 8
Q_LOCAL, KV_LOCAL = 512, 128
MASK_TOKEN = 163824


def _want(t, shape, dtype, what):
    assert tuple(t.shape) == tuple(shape) and t.dtype == dtype, f'{what}: {t.dtype} {tuple(t.shape)}, want {dtype} {shape}'
    assert t.is_contiguous(), f'{what}: not contiguous {tuple(t.stride())}'
    return t.detach()


def weights(model):
    """The rank's weights in the operator's layout (the task's k3dspark_weights.py), from the loaded draft modules and
    the target's attached embedding / lm_head shards. SGLang's tensors by reference, except w_kv_stacked (a 17.5 MB
    stack of each layer's k | v rows, the injection GEMM's B) and k_norm_stacked (FP32 [5, 64])."""
    from sglang.srt.distributed import get_tp_group      # 0.5.23 dropped get_tensor_model_parallel_rank
    rank = get_tp_group().rank_in_group
    bf16, f32 = torch.bfloat16, torch.float32
    assert len(model.layers) == LAYERS, len(model.layers)
    layers = []
    for i, layer in enumerate(model.layers):
        a, m = layer.self_attn, layer.mlp
        assert a.num_heads == 8 and a.num_kv_heads == 2 and a.head_dim == 64, (a.num_heads, a.num_kv_heads, a.head_dim)
        layers.append({
            'input_norm': _want(layer.input_layernorm.weight, (HIDDEN,), bf16, f'{i} input_layernorm'),
            'post_attn_norm': _want(layer.post_attention_layernorm.weight, (HIDDEN,), bf16, f'{i} post_attn_norm'),
            'w_qkv': _want(a.qkv_proj.weight, (Q_LOCAL + 2 * KV_LOCAL, HIDDEN), bf16, f'{i} qkv_proj'),
            'q_norm': _want(a.q_norm.weight, (64,), bf16, f'{i} q_norm'),
            'k_norm': _want(a.k_norm.weight, (64,), bf16, f'{i} k_norm'),
            'w_o': _want(a.o_proj.weight, (HIDDEN, Q_LOCAL), bf16, f'{i} o_proj'),
            'w_gate_up': _want(m.gate_up_proj.weight, (2 * 1792, HIDDEN), bf16, f'{i} gate_up_proj'),
            'w_down': _want(m.down_proj.weight, (HIDDEN, 1792), bf16, f'{i} down_proj'),
        })
    mk = model.markov_head
    from sglang.srt.models.dspark import VanillaMarkov
    assert isinstance(mk, VanillaMarkov), f'markov head {type(mk).__name__}: the operator is VanillaMarkov\'s'
    assert not model.logits_mup_width_multiplier, 'a muP draft head: the operator has no logits division'
    cos_sin = layers and model.layers[0].self_attn.rotary_emb.cos_sin_cache
    assert cos_sin.shape[1] == 64, cos_sin.shape
    if cos_sin.dtype != f32:                                     # bf16 -> f32 is exact
        cos_sin = cos_sin.float()
    lm_head, embed = model.lm_head, model.embed_tokens
    assert lm_head is not None and embed is not None, 'attach_shared_modules has not run'
    assert int(lm_head.org_vocab_size) == VOCAB
    w = {
        'layers': layers,
        'fc': _want(model.fc.weight, (HIDDEN, 5 * HIDDEN), bf16, 'fc'),
        'hidden_norm': _want(model.hidden_norm.weight, (HIDDEN,), bf16, 'hidden_norm'),
        'norm': _want(model.norm.weight, (HIDDEN,), bf16, 'norm'),
        'w_kv_stacked': torch.cat([L['w_qkv'][Q_LOCAL:Q_LOCAL + 2 * KV_LOCAL] for L in layers]).contiguous(),
        'k_norm_stacked': torch.stack([L['k_norm'] for L in layers]).float().contiguous(),
        'markov_w1': _want(mk.markov_w1.weight, (VOCAB, 256), bf16, 'markov_w1'),
        'markov_w2': _want(mk.markov_w2.weight, (VOCAB, 256), bf16, 'markov_w2'),
        'embed': _want(embed.weight[:VOCAB_LOCAL], (VOCAB_LOCAL, HIDDEN), bf16, 'embed_tokens shard'),
        'lm_head': _want(lm_head.weight[:VOCAB_LOCAL], (VOCAB_LOCAL, HIDDEN), bf16, 'lm_head shard'),
        'vocab_start': VOCAB_LOCAL * rank,
        'cos_sin_cache': cos_sin.contiguous(),
    }
    return w


class Round:
    """One per draft model (every rank, bound in the same order before the draft graphs are captured)."""

    def __init__(self, model, model_runner):
        import importlib
        from sglang.srt.distributed import get_tp_group
        tp = get_tp_group()
        assert tp.world_size == TP, tp.world_size
        from . import dsl_compat
        dsl_compat.install()
        self.op = importlib.import_module('nv_kimik3_tp8dcp8ep8.ops.fused.k3dspark.kernel')
        device = torch.device('cuda', torch.cuda.current_device())
        w = weights(model)
        pool = self.pool = model_runner.token_to_kv_pool      # the draft's pool (ForwardBatch carries none)
        lid = model.layers[0].self_attn.attn.layer_id
        k0 = pool.get_key_buffer(lid)
        assert k0.dtype == torch.float8_e4m3fn and tuple(k0.shape[1:]) == (2, 64), (k0.dtype, tuple(k0.shape))
        assert not getattr(pool, 'use_hnd', False), 'an HND draft pool: the operator reads NHD rows'
        w.update(page_size=int(model_runner.page_size), max_context_len=int(model_runner.model_config.context_len),
                 kv_dtype=k0.dtype)
        self.target = SimpleNamespace(rank=tp.rank_in_group, world=tp.world_size, device=device,
                                      group=tp.device_group, cpu_group=tp.cpu_group,
                                      group_name=tp.cpu_group.group_name, w=w, comm=None, max_bs=MAX_BS,
                                      vocab=VOCAB, gamma=GAMMA, rows=GAMMA, mask_token=MASK_TOKEN)
        self.op.prepare(self.target)                              # collective: symmetric memory, compiles
        st = self.op._state(self.target)
        self.logits = st.logits                                   # [MAX_BS, 7, V] bf16: the corrected logits
        self.noise = torch.empty(GAMMA * MAX_BS * VOCAB, dtype=torch.float32, device=device)
        self.empty_hidden = torch.empty((0, 5 * HIDDEN), dtype=torch.bfloat16, device=device)
        self.empty_i64 = torch.empty((0,), dtype=torch.int64, device=device)
        self.empty_loc = torch.empty((0, 8), dtype=torch.int64, device=device)
        self.empty_i32 = torch.empty((0,), dtype=torch.int32, device=device)
        self.layer_ids = [L.self_attn.attn.layer_id for L in model.layers]
        self.sampler = None
        self.tokens = None                                        # the last served round's [bs, 7] tokens
        self.served = 0
        self.seen = set()
        logger.info('nv_kimik3_tp8dcp8ep8 draft: k3dspark round bound (bs %d .. %d, page %d, context %d)', MIN_BS, MAX_BS,
                    w['page_size'], w['max_context_len'])

    def attach_sampler(self, sampler):
        """The folded sampler: its corrected logits (0.5.23: step logits) become the operator's buffer (the hook
        copies nothing)."""
        if sampler is self.sampler:
            return
        self.sampler = sampler
        if not hasattr(sampler, 'params'):                       # 0.5.19
            if sampler.folded_sampling:
                sampler.corrected_out = self.logits.view(MAX_BS * GAMMA, VOCAB)
            return
        assert sampler.max_bs <= MAX_BS and sampler.gamma == GAMMA, (sampler.max_bs, sampler.gamma)
        if getattr(sampler, '_megakernel_steps', None) is not None or sampler.greedy_draft:
            return                                                # the megakernel's own buffers / no step logits
        dtype = sampler.markov_head.step_logits_dtype(torch.bfloat16)
        assert dtype == self.logits.dtype, f'step logits {dtype}: the operator writes {self.logits.dtype}'
        if sampler.step_logits is not None:                       # allocated by an eager warmup call before the bind
            logger.info('nv_kimik3_tp8dcp8ep8 draft: the sampler\'s step logits replaced by the round\'s buffer')
        sampler.step_logits = self.logits[:sampler.max_bs]       # [max_bs, 7, V], contiguous

    def _sampler_ok(self, s):
        """Whether the sampler's tail is one the round stands in for (folded, no confidence head, anchor sampled)."""
        if s is None or s.confidence_out is not None or not s.sample_from_anchor:
            return False
        if not hasattr(s, 'params'):                              # 0.5.19
            return bool(s.folded_sampling)
        from sglang.srt.environ import envs
        if not envs.SGLANG_DSPARK_FOLDED_PROPOSAL.get() or getattr(s, '_megakernel_steps', None) is not None:
            return False
        if envs.SGLANG_DSPARK_DEFER_CONTEXT_KV.get():   # the context-KV store moves into the draft graph: SGLang's
            return False
        return s.greedy_draft or (s.step_logits is not None and s.step_logits.data_ptr() == self.logits.data_ptr())

    def _sampling(self, bs):
        """(temperatures, greedy_mask) [:bs] the draft graph stages before its replay."""
        s = self.sampler
        p = getattr(s, 'params', None)
        if p is None:                                             # 0.5.19
            return s.temperatures[:bs], s.greedy_mask[:bs]
        return p.temperatures[:bs], p.greedy_mask[:bs]

    def serves(self, input_ids, forward_batch):
        """``bs`` if this draft forward is one the operator serves, else None."""
        if not self._sampler_ok(self.sampler):
            return None
        fb = forward_batch
        if not fb.forward_mode.is_target_verify() or fb.input_embeds is not None:
            return None
        from sglang.srt.layers.logits_processor import get_in_autotune_dummy_run
        if get_in_autotune_dummy_run():             # FlashInfer's autotune forwards: SGLang's (dummy metadata)
            return None
        bs = fb.batch_size
        if not (MIN_BS <= bs <= MAX_BS) or input_ids.numel() != bs * GAMMA:
            return None
        spec = fb.spec_info
        if spec is not None and getattr(spec, 'ragged_verify_layout', None) is not None:
            return None
        return bs

    def forward(self, input_ids, positions, forward_batch):
        """The round's forward + propose; the final-norm hidden [7 bs, 7168] (SGLang's draft forward's output)."""
        from sglang.srt.layers.logits_processor import LogitsProcessorOutput
        from sglang.srt.model_executor.forward_context import get_attn_backend
        bs = self.serves(input_ids, forward_batch)
        if bs is None:
            return None
        md = get_attn_backend().forward_metadata
        pool = self.pool
        noise = self.noise[:GAMMA * bs * VOCAB].view(GAMMA, bs, VOCAB)
        noise.exponential_()                                      # in the graph: every replay redraws (SGLang's)
        temperatures, greedy_mask = self._sampling(bs)
        inp = dict(target_hidden=self.empty_hidden, inj_positions=self.empty_i64, inj_loc_2d=self.empty_loc,
                   commit_lens=self.empty_i32,
                   block_ids=input_ids.view(bs, GAMMA), positions=positions, cache_loc=forward_batch.out_cache_loc,
                   page_table=md.page_table[:bs], cache_seqlens=md.cache_seqlens_int32[:bs],
                   k_cache=[pool.get_key_buffer(i) for i in self.layer_ids],
                   v_cache=[pool.get_value_buffer(i) for i in self.layer_ids],
                   temperatures=temperatures, greedy_mask=greedy_mask, exp_noise=noise,
                   corrected_out=self.logits, real=bs)
        tokens, _ = self.op.run(self.target, inp)
        self.tokens = tokens
        self.served += 1
        key = (bs, torch.cuda.is_current_stream_capturing())
        if key not in self.seen:
            self.seen.add(key)
            logger.info('nv_kimik3_tp8dcp8ep8 draft: k3dspark round served bs=%d capturing=%s', *key)
        h = self.op._state(self.target).h[:bs * GAMMA]
        return LogitsProcessorOutput(next_token_logits=None, hidden_states=h)

    def propose(self, sampler, hidden_states, input_ids):
        """The sampler hook's work after a served forward: the tokens into ``sampler.out`` (and 0.5.23's
        ``verify_ids`` [anchor | tokens] when the sampler keeps them)."""
        bs = hidden_states.shape[0] // GAMMA
        sampler.out[:bs * GAMMA].copy_(self.tokens.reshape(-1))
        verify_ids = getattr(sampler, 'verify_ids', None)
        if verify_ids is not None:
            anchor = input_ids.view(bs, GAMMA)[:, :1]
            torch.cat([anchor, self.tokens.view(bs, GAMMA).to(verify_ids.dtype)], dim=1, out=verify_ids[:bs])


def install_sampler_hooks():
    """DsparkDraftSampler: register with our draft model when built, and skip its proposal after a served round."""
    from sglang.srt.speculative.dspark_components import dspark_draft_sampler as mod
    cls = mod.DsparkDraftSampler
    if getattr(cls, 'aa_hooked', False):
        return
    init, call = cls.__init__, cls.__call__

    def __init__(self, *args, **kwargs):
        init(self, *args, **kwargs)
        r = getattr(self.model, 'aa_dspark', None)
        if r is not None:
            r.attach_sampler(self)
        self.model.aa_sampler = self

    def __call__(self, hidden_states, input_ids):
        r = getattr(self.model, 'aa_dspark', None)
        if r is not None and getattr(self.model, 'aa_dspark_served', False):
            self.model.aa_dspark_served = False
            return r.propose(self, hidden_states, input_ids)
        return call(self, hidden_states, input_ids)

    cls.__init__, cls.__call__, cls.aa_hooked = __init__, __call__, True
