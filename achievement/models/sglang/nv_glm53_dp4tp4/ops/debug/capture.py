"""The server runs with CUDA graphs (stock SGLang 0.5.19 crashes eager -- --disable-cuda-graph -- in the EAGLE draft
extend under DP attention: DeepGEMM's paged MQA logits "_batch_size == batch_size", out/capture/r1-eager); the one
forward a round records is made eager on every rank at once, so the wrappers run. The target model class
(model/glm_dsa.py) installs this before its route is decided, on every rank:

  Trigger   (every rank) in front of the target runner's DecodeCudaGraphRunner.can_run_graph: rounds come from the
            driver (scripts/dp4/capture_lens.py), which writes ``<dir>/arm.json`` -- ``{"name", "bs", "skip",
            "weights"}`` -- while the server holds no request; then every rank counts the TARGET_VERIFY forwards in
            which all DP ranks verify ``bs`` requests (``global_num_tokens``: 6 bs rows each -- the same count on every
            rank, so every rank decides the same) and answers "no graph" for the ``skip + 1``-th, which then runs
            eagerly on all ranks (the same collectives, in ProcessGroupNCCL instead of the graphs' pynccl)
  Capture   (rank 0 only: DP rank 0, attention TP 1) wraps the ``self_attn.forward`` of ``ATTN_LAYERS`` and the
            ``mlp.forward`` of ``MLP_LAYERS`` and records that eager forward:

  attention layer   what SGLang hands self_attn -- the input seam's normed rows ``hidden`` [M, 6144] of this DP rank
                    (M = 6 x the batch), and on a shared layer the selection it attends over (``prev_topk``, SGLang's
                    format: physical KV slots, -1 padded) -- and what it returns (``out`` [M, 6144], whole: attention
                    TP 1; ``topk`` on an indexed layer)
  dense MLP layer   the post-attention seam's normed rows ``x`` [M, 6144] and ``out`` (no collective)
  MoE layer         ``x``: the gathered rows of every DP rank (MAX_LEN: DP x M, rank r's at [r M, (r + 1) M)), and
                    ``out``: this rank's return value (its TP4 partial when the decoder asked for the reduce-scatter,
                    ``reduce_scatter`` 1, else the all-reduced sum)
  the batch         positions, out_cache_loc, seq_lens, req_pool_indices, each request's req_to_token row (its slots for
                    positions [0, seq_len + rows per request), -1 past them), the real / padded batch, the DP ranks'
                    token counts and the padding mode

and, once the forward returned, writes them under ``<dir>/<name>/`` with the KV pool pages the batch reaches (every page
of every request's row, the verify rows' included) for each attention layer: its MLA KV rows (``kv_l<L>``: [pages, 64,
row bytes] uint8, the --kv-cache-dtype fp8_e4m3 layout of the DSA backend in use) and, on an indexed layer, its DSA
index-key pages (``index_l<L>``: [pages, 64 * 132] uint8). ``pages`` lists the physical page ids ascending; row r of a
saved page tensor is page ``pages[r]``. The rows the verify wrote at out_cache_loc are saved as written. With
``weights`` the recorded layers' module tensors (SGLang's post-load layout, rank 0's shard) go to ``w_<kind>_l<L>``.
``DONE`` is written last; the driver waits for it before the next round.

  GLM53_CAPTURE_RANKS=all   every DP rank records its own view of the forward (its batch, its attention rows, its KV
                            pool pages) into ``<dir>/<name>/rank<r>/``, each with its own ``DONE``
  GLM53_CAPTURE_LAYER=L,..  decoder layers whose call is recorded whole (``layer_l<L>``): the (hidden, residual) SGLang
                            handed DeepseekV2DecoderLayer.forward -- before the layer's input RMSNorm seam -- and the
                            (hidden, residual) it returned (before the next layer's seam), and a full layer's top-k
  GLM53_CAPTURE_KV=L,..     the attention layers whose pool pages are saved (default: every GLM53_CAPTURE_ATTN layer):
                            the layers after the recorded ones only need their ``hidden`` (the next layer's seam output)
"""
from __future__ import annotations

import json
import logging
import os
import threading
import time
import types
from pathlib import Path

import torch

from ... import config

logger = logging.getLogger(__name__)

DIR = os.environ.get('GLM53_CAPTURE_DIR', '')
ATTN_LAYERS = tuple(int(x) for x in os.environ.get('GLM53_CAPTURE_ATTN', '6,7,38,39,74,75').split(',') if x)
MLP_LAYERS = tuple(int(x) for x in os.environ.get('GLM53_CAPTURE_MLP', '0,1,2,3,40,77').split(',') if x)
LAYER_LAYERS = tuple(int(x) for x in os.environ.get('GLM53_CAPTURE_LAYER', '').split(',') if x)
KV_LAYERS = tuple(int(x) for x in os.environ.get('GLM53_CAPTURE_KV', ','.join(map(str, ATTN_LAYERS))).split(',') if x)
ALL_RANKS = os.environ.get('GLM53_CAPTURE_RANKS', '0') == 'all'
DRAFT = os.environ.get('GLM53_CAPTURE_DRAFT', '0') == '1'   # record the round's draft forwards instead (DraftCapture)
CHUNK_PAGES = 2048


def _c(t):
    return None if t is None else t.detach().clone()


class Trigger:
    """Every rank: which TARGET_VERIFY forward of the armed round runs eagerly (and is recorded on rank 0)."""

    def __init__(self, runner):
        self.runner = runner
        self.round, self.finished, self.polled, self.seen = None, set(), 0.0, 0
        self.last = (None, False)       # (forward batch, answer): SGLang asks twice per verify (eagle_utils, _forward_raw)
        self.fired = None               # the round whose forward was just made eager (rank 0's Capture takes it)

    def _poll(self):
        now = time.time()
        if now - self.polled < 1.0:
            return
        self.polled = now
        try:
            cfg = json.loads((Path(DIR) / 'arm.json').read_text())
        except (OSError, ValueError):
            return
        if cfg.get('name') and cfg['name'] not in self.finished:
            self.round, self.seen = cfg, 0
            logger.info('nv_glm53_dp4tp4 capture: round %s armed (%d requests per DP rank, skip %d)', cfg['name'],
                        cfg['bs'], cfg.get('skip', 0))

    def eager(self, fb):
        """True for the one forward to record (on every rank the same)."""
        if fb is self.last[0]:
            return self.last[1]
        answer = False
        if self.round is None:
            self._poll()
        if self.round is not None and fb.forward_mode.is_target_verify():
            rows = int(self.round['bs']) * config.DRAFT_TOKENS
            counts = list(fb.global_num_tokens_cpu or [])
            if counts and all(int(n) == rows for n in counts):
                self.seen += 1
                if self.seen > int(self.round.get('skip', 0)):
                    answer, self.fired = not DRAFT, self.round
                    self.finished.add(self.round['name'])
                    self.round = None
                    logger.info('nv_glm53_dp4tp4 capture: forward %d of round %s %s', self.seen, self.fired['name'],
                                'arms the draft recording' if DRAFT else 'runs eagerly')
        self.last = (fb, answer)
        return answer


class Capture:
    def __init__(self, lm, runner, trigger, rank=0):
        self.lm, self.pool, self.trigger, self.rank = lm, runner.token_to_kv_pool, trigger, rank
        self.req_to_token = runner.req_to_token_pool.req_to_token
        self.round, self.armed, self.rec, self.writer = None, False, {}, None

    # ----------------------------------------------------------------------------- the trigger
    def begin(self, fb):
        self.armed = False
        if self.trigger.fired is None or not fb.forward_mode.is_target_verify():
            return
        if torch.cuda.is_current_stream_capturing():
            return
        self.round, self.trigger.fired = self.trigger.fired, None
        self.armed, self.rec = True, {}
        real = getattr(fb, '_original_batch_size', None) or fb.batch_size
        logger.info('nv_glm53_dp4tp4 capture: recording round %s: a TARGET_VERIFY of %d requests (%d padded), %d rows',
                    self.round['name'], real, fb.batch_size, fb.positions.shape[0])

    def end(self, fb):
        if not self.armed:
            return
        self.armed = False
        self._save(fb)
        self.round = None

    # ----------------------------------------------------------------------------- the wrappers
    def wrap_attn(self, attn, L):
        orig = attn.forward

        def forward(this, positions, hidden_states, forward_batch, zero_allocator, layer_scatter_modes=None,
                    llama_4_scaling=None, prev_topk_indices=None):
            out = orig(positions, hidden_states, forward_batch, zero_allocator, layer_scatter_modes, llama_4_scaling,
                       prev_topk_indices)
            if self.armed:
                assert isinstance(hidden_states, torch.Tensor), f'layer {L}: quantized attention input'
                r = {'hidden': _c(hidden_states), 'positions': _c(positions)}
                if prev_topk_indices is not None and not config.indexed(L):
                    r['prev_topk'] = _c(prev_topk_indices)
                if isinstance(out, tuple):
                    r['out'] = _c(out[0])
                    if out[1] is not None and config.indexed(L):
                        r['topk'] = _c(out[1])
                else:
                    r['out'] = _c(out)
                self.rec[f'attn_l{L}'] = r
            return out

        attn.forward = types.MethodType(forward, attn)

    def wrap_mlp(self, mlp, L):
        orig = mlp.forward

        def forward(this, x, forward_batch=None, gemm_output_zero_allocator=None, *args, **kwargs):
            out = orig(x, forward_batch, gemm_output_zero_allocator, *args, **kwargs)
            if self.armed:
                assert isinstance(x, torch.Tensor), f'layer {L}: quantized MLP input'
                from sglang.srt.layers.moe.utils import should_skip_post_experts_all_reduce
                r = {'x': _c(x), 'out': _c(out)}
                if not config.dense(L):
                    r['reduce_scatter'] = torch.tensor(
                        int(should_skip_post_experts_all_reduce(is_tp_path=True)), dtype=torch.int32)
                self.rec[f'mlp_l{L}'] = r
            return out

        mlp.forward = types.MethodType(forward, mlp)

    def wrap_layer(self, layer, L):
        orig = layer.forward

        def forward(this, positions, hidden_states, forward_batch, residual, *args, **kwargs):
            if self.armed:
                assert isinstance(hidden_states, torch.Tensor) and residual is not None, f'layer {L}: input'
                r = {'in_hidden': _c(hidden_states), 'in_residual': _c(residual)}
            out = orig(positions, hidden_states, forward_batch, residual, *args, **kwargs)
            if self.armed:
                hidden, res, topk = out
                r['out_hidden'], r['out_residual'] = _c(hidden), _c(res)
                if topk is not None:
                    r['out_topk'] = _c(topk)
                self.rec[f'layer_l{L}'] = r
            return out

        layer.forward = types.MethodType(forward, layer)

    # ----------------------------------------------------------------------------- the dump
    def _save(self, fb):
        from sglang.srt.layers.dp_attention import get_dp_local_info

        torch.cuda.synchronize()
        if self.writer is not None:
            self.writer.join()          # the previous round's files
        t0 = time.time()
        out = Path(DIR) / self.round['name']
        if ALL_RANKS:
            out = out / f'rank{self.rank}'
        out.mkdir(parents=True, exist_ok=True)
        P = config.PAGE_SIZE
        real = getattr(fb, '_original_batch_size', None) or fb.batch_size
        M, B = fb.positions.shape[0], fb.batch_size
        N = M // B
        seq_lens = fb.seq_lens.to(torch.int64)
        reach = int(seq_lens[:real].max()) + N
        idx = fb.req_pool_indices[:real].to(torch.int64)
        rows = self.req_to_token[idx, :reach].to(torch.int64)
        lens = seq_lens[:real] + N                  # rows each real request's slots are valid for
        valid = torch.arange(reach, device=rows.device).unsqueeze(0) < lens.unsqueeze(1)
        slots = torch.cat((rows[valid], fb.out_cache_loc[:real * N].to(torch.int64)))
        pages = torch.unique(slots // P)            # ascending
        start, count = get_dp_local_info(fb)
        batch = {'positions': fb.positions.to(torch.int64), 'out_cache_loc': fb.out_cache_loc.to(torch.int64),
                 'seq_lens': seq_lens, 'req_pool_indices': fb.req_pool_indices.to(torch.int64),
                 'req_to_token': torch.where(valid, rows, torch.full_like(rows, -1)).to(torch.int32),
                 'pages': pages}
        files = {'batch': {k: v.contiguous().cpu() for k, v in batch.items()}}
        for name, r in self.rec.items():
            files[name] = {k: v.contiguous().cpu() for k, v in r.items()}
        pool = self.pool
        row_bytes = {}
        for L in KV_LAYERS:
            kv = pool.kv_buffer[L - pool.start_layer]                       # [slots, 1, row bytes]
            kv = kv.view(torch.uint8).view(kv.shape[0], -1)
            row_bytes[L] = kv.shape[1]
            pages_kv = kv[: kv.shape[0] // P * P].view(-1, P, kv.shape[1])  # [pool pages, 64, row bytes]
            files[f'kv_l{L}'] = {'kv': _gather_rows(pages_kv, pages)}
            if config.indexed(L):
                ix = pool.get_index_k_with_scale_buffer(L)                  # [pages, 64 * 132] uint8
                assert ix.dtype == torch.uint8 and ix.shape[1] == P * (config.INDEX_DIM + 4), (ix.dtype, ix.shape)
                files[f'index_l{L}'] = {'index': _gather_rows(ix, pages)}
        weights = {}
        if self.round.get('weights'):
            for L in ATTN_LAYERS:
                files[f'w_attn_l{L}'], weights[f'w_attn_l{L}'] = _module_tensors(self.lm.model.layers[L].self_attn)
            for L in MLP_LAYERS:
                files[f'w_mlp_l{L}'], weights[f'w_mlp_l{L}'] = _module_tensors(self.lm.model.layers[L].mlp)
        meta = {'name': self.round['name'], 'bs': real, 'bs_padded': B, 'rows_per_request': N, 'M': M,
                'seq_lens': seq_lens[:real].tolist(), 'positions_head': fb.positions[:real * N:N].tolist(),
                'pages': int(pages.numel()), 'pool_slots': int(pool.kv_buffer[0].shape[0]),
                'kv_row_bytes': row_bytes, 'attn_layers': list(ATTN_LAYERS), 'mlp_layers': list(MLP_LAYERS),
                'kv_layers': list(KV_LAYERS), 'layer_layers': list(LAYER_LAYERS), 'rank': self.rank,
                'num_token_non_padded': int(fb.num_token_non_padded_cpu) if fb.num_token_non_padded_cpu is not None
                else None,
                'global_num_tokens': list(map(int, fb.global_num_tokens_cpu or [])),
                'dp_padding_mode': fb.dp_padding_mode.name if fb.dp_padding_mode is not None else None,
                'dp_local_start': int(start), 'dp_local_count': int(count),
                'layout': config.parallel_layout(), 'module_attrs': weights,
                'round': self.round, 'forward_mode': fb.forward_mode.name,
                'saved_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}
        logger.info('nv_glm53_dp4tp4 capture: %d pages of %d layers copied to the host in %.1f s', pages.numel(),
                    len(KV_LAYERS), time.time() - t0)
        # the files are written by a thread once the forward has returned (the watchdog would kill a forward that
        # writes ~10 GB); DONE marks the end of the writes
        self.writer = threading.Thread(target=_write, args=(out, files, meta), daemon=False)
        self.writer.start()


def _module_tensors(mod):
    """Every tensor a module holds -- parameters, buffers, and plain tensor attributes (w_kc / w_vc, scales SGLang's
    post-processing leaves) -- by dotted name, detached on the host; and its scalar attributes."""
    tensors, attrs, seen = {}, {}, set()
    for prefix, m in mod.named_modules():
        for k, v in vars(m).items():
            name = f'{prefix}.{k}' if prefix else k
            if isinstance(v, torch.Tensor) and k not in ('_parameters', '_buffers'):
                if id(v) not in seen:
                    seen.add(id(v))
                    tensors[name] = v.detach().contiguous().cpu()
            elif isinstance(v, (int, float, bool, str)) and not k.startswith('_'):
                attrs[name] = v
        for k, v in list(m._parameters.items()) + list(m._buffers.items()):
            if v is not None and id(v) not in seen:
                seen.add(id(v))
                tensors[f'{prefix}.{k}' if prefix else k] = v.detach().contiguous().cpu()
    return tensors, attrs


def _gather_rows(src, index):
    """``src[index]`` on the host, gathered on the device ``CHUNK_PAGES`` rows at a time."""
    out = torch.empty((index.numel(), *src.shape[1:]), dtype=src.dtype, pin_memory=True)
    for i in range(0, index.numel(), CHUNK_PAGES):
        out[i:i + CHUNK_PAGES].copy_(src[index[i:i + CHUNK_PAGES]])
    return out


def _write(out, files, meta):
    from safetensors.torch import save_file
    t0 = time.time()
    for name, tensors in files.items():
        save_file({k: v for k, v in tensors.items()}, str(out / f'{name}.safetensors'))
    (out / 'meta.json').write_text(json.dumps(meta, indent=1))
    (out / 'DONE').write_text('')
    logger.info('nv_glm53_dp4tp4 capture: written to %s in %.1f s', out, time.time() - t0)


def _patch_graph_runner(trigger):
    """DecodeCudaGraphRunner.can_run_graph answers False for the trigger's forward on the target's runner (the draft's
    runners -- other model runners -- are left alone)."""
    from sglang.srt.model_executor.runner.decode_cuda_graph_runner import DecodeCudaGraphRunner
    orig = DecodeCudaGraphRunner.can_run_graph

    def can_run_graph(self, forward_batch):
        if getattr(self, 'model_runner', None) is trigger.runner and trigger.eager(forward_batch):
            return False
        return orig(self, forward_batch)

    DecodeCudaGraphRunner.can_run_graph = can_run_graph


def install(lm, runner):
    """On every rank: the Trigger in front of the target runner's graph decision; on rank 0 also the wrappers of the
    recorded layers. Returns rank 0's Capture (None elsewhere, and without GLM53_CAPTURE_DIR)."""
    if not DIR:
        return None
    import torch.distributed as dist
    if runner is None:
        logger.warning('nv_glm53_dp4tp4 capture: no model runner at bind (no warmup hook), capture off')
        return None
    trigger = Trigger(runner)
    _patch_graph_runner(trigger)
    _TRIGGER[0] = trigger
    rank = dist.get_rank() if dist.is_initialized() else 0
    if DRAFT:
        logger.info('nv_glm53_dp4tp4 capture: armed (rounds from %s/arm.json) on rank %d: the draft forwards after the '
                    'round\'s verify (DraftCapture)', DIR, rank)
        return None
    if rank != 0 and not ALL_RANKS:
        return None
    cap = Capture(lm, runner, trigger, rank)
    layers = lm.model.layers
    for L in ATTN_LAYERS:
        cap.wrap_attn(layers[L].self_attn, L)
    for L in MLP_LAYERS:
        cap.wrap_mlp(layers[L].mlp, L)
    for L in LAYER_LAYERS:
        cap.wrap_layer(layers[L], L)
    logger.info('nv_glm53_dp4tp4 capture: armed (rounds from %s/arm.json) on rank %d%s, attention layers %s, MLP layers %s, '
                'decoder layers %s, KV pools of %s', DIR, rank, ' (every rank)' if ALL_RANKS else '', ATTN_LAYERS,
                MLP_LAYERS, LAYER_LAYERS, KV_LAYERS)
    return cap


_TRIGGER = [None]
_DRAFT = [None]
STEPS = 4                       # the draft decode graph's forwards: --speculative-num-steps 5 - 1
TAP_ROWS = 256                  # >= the decode graph's widest batch (MAX_BS per rank)


class DraftCapture:
    def __init__(self, lm, runner, rank):
        self.lm, self.runner, self.rank = lm, runner, rank
        self.pool = runner.token_to_kv_pool
        self.req_to_token = runner.req_to_token_pool.req_to_token
        self.tap = torch.zeros(STEPS, TAP_ROWS, config.HIDDEN, dtype=torch.bfloat16, device=runner.device)
        self.step = 0
        self.captured = 0               # tap copies made under graph capture (0: the tap is not in the graphs)
        self.round = self.rec = None
        self.writer = None

    def after_forward(self, fb, out):
        """The NextN forward's hidden of a draft decode step into the tap (inside the graph's capture too)."""
        if not fb.forward_mode.is_decode() or getattr(out, 'hidden_states', None) is None:
            return
        h = out.hidden_states
        self.tap[self.step % STEPS, :h.shape[0]].copy_(h)
        self.step += 1
        self.captured += int(torch.cuda.is_current_stream_capturing())

    def extend_done(self, gr, fb, out):
        trig = _TRIGGER[0]
        if trig is None or trig.fired is None or self.round is not None:
            return
        self.round, trig.fired = trig.fired, None
        torch.cuda.synchronize()
        if self.writer is not None:
            self.writer.join()          # the previous round's files
        b, N = gr.buffers, config.DRAFT_TOKENS
        bs = gr.raw_bs
        n = bs * N
        assert bs == int(self.round['bs']), (bs, self.round)
        acc = b.num_accept_tokens[:bs].to(torch.int64)
        pos = b.positions[:n].to(torch.int64)
        seq = pos[::N]                                  # committed length before the verify
        # every position a request reaches in the round: the extend's 6 rows, the decode steps' seq + acc + s
        reach = torch.maximum(seq + N, seq + acc + STEPS)
        rows = self.req_to_token[b.req_pool_indices[:bs].to(torch.int64), :int(reach.max())].to(torch.int64)
        valid = torch.arange(rows.shape[1], device=rows.device).unsqueeze(0) < reach.unsqueeze(1)
        pages = torch.unique(rows[valid] // config.PAGE_SIZE)
        self.rec = {'extend': {
            'ids': b.input_ids[:n], 'positions': pos, 'out_cache_loc': b.out_cache_loc[:n].to(torch.int64),
            'prev_hidden': b.hidden_states[:n], 'seq_lens_fb': b.seq_lens[:bs].to(torch.int64),
            'req_pool_indices': b.req_pool_indices[:bs].to(torch.int64), 'accept': acc,
            'topk': b.dsa_seed_topk_capture[:n], 'hidden': out.hidden_states[:n]}}
        self.rec['extend'] = {k: v.contiguous().cpu() for k, v in self.rec['extend'].items()}
        self.rec['batch'] = {'req_to_token': torch.where(valid, rows, torch.full_like(rows, -1)).to(torch.int32).cpu(),
                             'pages': pages.cpu()}
        P = config.PAGE_SIZE
        assert len(self.pool.kv_buffer) == 1, len(self.pool.kv_buffer)
        kv = self.pool.kv_buffer[0]
        kv = kv.view(torch.uint8).view(kv.shape[0], -1)
        ix = self.pool.get_index_k_with_scale_buffer(self.pool.start_layer)
        self.rec['kv'] = {'kv': _gather_rows(kv[: kv.shape[0] // P * P].view(-1, P, kv.shape[1]), pages)}
        self.rec['index'] = {'index': _gather_rows(ix, pages)}
        self.meta = {'name': self.round['name'], 'rank': self.rank, 'bs': bs, 'bs_padded': gr.bs,
                     'global_num_tokens': list(map(int, fb.global_num_tokens_cpu or [])),
                     'seq_lens': seq.tolist(), 'accept': acc.tolist(), 'pages': int(pages.numel()),
                     'kv_row_bytes': int(kv.shape[1]), 'pool_slots': int(kv.shape[0]),
                     'layout': config.parallel_layout(), 'round': self.round}
        logger.info('nv_glm53_dp4tp4 capture: draft extend of round %s recorded (%d requests, %d pages), accept %s',
                    self.round['name'], bs, pages.numel(), acc.tolist())

    def decode_inputs(self, fb):
        if self.rec is None or 'chain' in self.rec:
            return None
        si = fb.spec_info
        assert si.dsa_topk_indices is not None, 'the draft decode has no seed'
        return {'positions': fb.positions.to(torch.int64).clone(), 'out_cache_loc': fb.out_cache_loc.to(torch.int64).clone(),
                'seq_lens': fb.seq_lens.to(torch.int64).clone(), 'req_pool_indices': fb.req_pool_indices.to(torch.int64).clone(),
                'ids0': si.topk_index.to(torch.int64).clone(), 'prev_hidden': si.hidden_states.clone(),
                'seed': si.dsa_topk_indices.clone()}

    def decode_done(self, gr, inputs, out):
        from sglang.srt.speculative.eagle_utils import per_step_draft_out_cache_loc
        torch.cuda.synchronize()
        bs = gr.raw_bs
        loc = per_step_draft_out_cache_loc(inputs['out_cache_loc'], bs, 1, STEPS + 1)
        chain = dict(inputs, out_cache_loc=torch.stack([loc[s] for s in range(STEPS)]),
                     draft_tokens=out[2][:bs].to(torch.int64), hidden=self.tap[:, :bs].clone())
        self.rec['chain'] = {k: v.contiguous().cpu() for k, v in chain.items()}
        out_dir = Path(DIR) / self.round['name'] / f'rank{self.rank}'
        out_dir.mkdir(parents=True, exist_ok=True)
        self.meta['saved_utc'] = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
        self.meta['tap_captured_steps'] = self.captured
        logger.info('nv_glm53_dp4tp4 capture: draft decode of round %s recorded (tap copies captured: %d)',
                    self.round['name'], self.captured)
        self.writer = threading.Thread(target=_write, args=(out_dir, self.rec, self.meta), daemon=False)
        self.writer.start()
        self.round = self.rec = None


def _patch_draft_runners(cap):
    from sglang.srt.speculative.eagle_draft_cuda_graph_runner import EAGLEDraftCudaGraphRunner
    from sglang.srt.speculative.eagle_draft_extend_cuda_graph_runner import EAGLEDraftExtendCudaGraphRunner

    ext_execute = EAGLEDraftExtendCudaGraphRunner.execute

    def extend_execute(self, forward_batch):
        out = ext_execute(self, forward_batch)
        if getattr(self, 'model_runner', None) is cap.runner:
            cap.extend_done(self, forward_batch, out)
        return out

    dec_execute = EAGLEDraftCudaGraphRunner.execute
    dec_capture = EAGLEDraftCudaGraphRunner.capture_one_shape

    def decode_execute(self, forward_batch):
        mine = getattr(self, 'model_runner', None) is cap.runner
        inputs = cap.decode_inputs(forward_batch) if mine else None
        out = dec_execute(self, forward_batch)
        if inputs is not None:
            cap.decode_done(self, inputs, out)
        return out

    def decode_capture(self, *args, **kwargs):
        cap.step = 0                    # the tap's step index: every captured run is the 4 steps from step 0
        return dec_capture(self, *args, **kwargs)

    EAGLEDraftExtendCudaGraphRunner.execute = extend_execute
    EAGLEDraftCudaGraphRunner.execute = decode_execute
    EAGLEDraftCudaGraphRunner.capture_one_shape = decode_capture


def install_draft(lm, runner):
    """On every rank under GLM53_CAPTURE_DRAFT=1: the draft recorder (NextN model class, before its graphs are
    captured). Returns it (None otherwise)."""
    if not (DIR and DRAFT) or runner is None:
        return None
    import torch.distributed as dist
    cap = DraftCapture(lm, runner, dist.get_rank() if dist.is_initialized() else 0)
    _DRAFT[0] = cap
    _patch_draft_runners(cap)
    logger.info('nv_glm53_dp4tp4 capture: draft recorder installed on rank %d', cap.rank)
    return cap
