"""The model classes (model/glm_dsa.py) install this before their route is decided. It wraps, per instance, the
``self_attn.forward`` of ``ATTN_LAYERS`` and the ``mlp.forward`` of ``MLP_LAYERS``, and the target model's forward.
Nothing is recorded until a TARGET_VERIFY forward of exactly ``GLM53_CAPTURE_BS`` requests (default 20) arrives, the
``GLM53_CAPTURE_SKIP``-th such one (default 0: the first); that one forward records, on every rank,

  per attention layer   what SGLang hands self_attn -- the input-seam-normed rows ``hidden`` [M, 6144], and on a shared
                        layer the selection it attends over (``prev_topk``, SGLang's format: physical KV slots, -1 padded)
                        -- and what it returns (``out``, this rank's partial before the all-reduce; ``topk`` on an indexed
                        layer)
  per MLP layer         the post-attention-seam-normed rows ``x`` [M, 6144] and the returned ``out``
  the batch             positions, out_cache_loc, seq_lens, req_pool_indices and each request's req_to_token row (its
                        slots for positions [0, seq_len + rows per request))

and, once the forward returned, rank 0 writes them under ``GLM53_CAPTURE_DIR`` together with the KV pool pages the batch
reaches -- every page of every request's req_to_token row, the verify rows' pages included -- for each attention layer:
its MLA KV rows (``kv_l<L>``: [pages, 64, 576] uint8) and, on an indexed layer, its DSA index-key pages
(``index_l<L>``: [pages, 64 * 132] uint8). ``pages`` lists the physical page ids in ascending order; row r of a saved
page tensor is page ``pages[r]``. The KV rows the verify wrote at out_cache_loc are saved as written (a consumer that
re-runs the layer resets them first). Every rank checksums its recorded inputs; ``meta.json`` carries the eight sums
(attention inputs and KV are replicated across TP ranks, so they must agree).

``DONE`` is written last; the driver (scripts/capture_bs.py) waits for it.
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

from .... import config

logger = logging.getLogger(__name__)

DIR = os.environ.get('GLM53_CAPTURE_DIR', '')
BS = int(os.environ.get('GLM53_CAPTURE_BS', '20'))
SKIP = int(os.environ.get('GLM53_CAPTURE_SKIP', '0'))
ATTN_LAYERS = tuple(int(x) for x in os.environ.get('GLM53_CAPTURE_ATTN', '6,7,38,39,74,75').split(',') if x)
MLP_LAYERS = tuple(int(x) for x in os.environ.get('GLM53_CAPTURE_MLP', '0,1,2,3,40,77').split(',') if x)


class Capture:
    def __init__(self, lm, pool, req_to_token):
        self.lm, self.seen, self.armed, self.done = lm, 0, False, False
        self.pool, self.req_to_token = pool, req_to_token      # the target runner's KV pool and req_to_token [reqs, ctx]
        self.rec, self.writer = {}, None

    # ----------------------------------------------------------------------------- the trigger
    def begin(self, forward_batch):
        from sglang.srt.model_executor.runner_utils.capture_mode import get_is_capture_mode
        self.armed = False
        if self.done or not forward_batch.forward_mode.is_target_verify() or forward_batch.batch_size != BS:
            return
        if get_is_capture_mode() or torch.cuda.is_current_stream_capturing():
            return
        if int(forward_batch.out_cache_loc.max()) == 0:
            return          # a runner dummy batch (FlashInfer autotune, warm-ups): every row writes padding slot 0
        self.seen += 1
        if self.seen <= SKIP:
            return
        self.armed, self.rec = True, {}
        logger.info('nv_glm53_tp8 capture: recording a TARGET_VERIFY forward of %d requests, %d rows',
                    BS, forward_batch.positions.shape[0])

    def end(self, forward_batch):
        if not self.armed:
            return
        self.armed, self.done = False, True
        self._save(forward_batch)

    # ----------------------------------------------------------------------------- the wrappers
    def wrap_attn(self, attn, L):
        orig = attn.forward

        def forward(this, positions, hidden_states, forward_batch, zero_allocator, layer_scatter_modes=None,
                    llama_4_scaling=None, prev_topk_indices=None):
            out = orig(positions, hidden_states, forward_batch, zero_allocator, layer_scatter_modes, llama_4_scaling,
                       prev_topk_indices)
            if self.armed:
                assert isinstance(hidden_states, torch.Tensor), f'layer {L}: quantized attention input'
                r = {'hidden': hidden_states.clone()}
                if prev_topk_indices is not None and not config.indexed(L):
                    r['prev_topk'] = prev_topk_indices.clone()
                if isinstance(out, tuple):
                    r['out'] = out[0].clone()
                    if out[1] is not None and config.indexed(L):
                        r['topk'] = out[1].clone()
                else:
                    r['out'] = out.clone()
                self.rec[f'attn_l{L}'] = r
            return out

        attn.forward = types.MethodType(forward, attn)

    def wrap_mlp(self, mlp, L):
        orig = mlp.forward

        def forward(this, x, forward_batch=None, gemm_output_zero_allocator=None, *args, **kwargs):
            out = orig(x, forward_batch, gemm_output_zero_allocator, *args, **kwargs)
            if self.armed:
                assert isinstance(x, torch.Tensor), f'layer {L}: quantized MLP input'
                self.rec[f'mlp_l{L}'] = {'x': x.clone(), 'out': out.clone()}
            return out

        mlp.forward = types.MethodType(forward, mlp)

    # ----------------------------------------------------------------------------- the dump
    def _save(self, fb):
        import torch.distributed as dist
        from sglang.srt.distributed import get_tp_group

        tp = get_tp_group()
        torch.cuda.synchronize()
        sums = {}
        for name, r in sorted(self.rec.items()):
            for key, t in sorted(r.items()):
                if key in ('hidden', 'x', 'prev_topk'):
                    sums[f'{name}.{key}'] = float(t.double().sum().item())
        every = [None] * tp.world_size
        dist.all_gather_object(every, sums, group=tp.cpu_group)
        if tp.rank_in_group != 0:
            return
        t0 = time.time()
        out = Path(DIR)
        out.mkdir(parents=True, exist_ok=True)
        P = config.PAGE_SIZE
        M, B = fb.positions.shape[0], fb.batch_size
        N = M // B
        seq_lens = fb.seq_lens.to(torch.int64)
        reach = int(seq_lens.max()) + N
        # the runner's pools (registered by the model hook): SGLang's ForwardBatch carries neither
        rows = self.req_to_token[fb.req_pool_indices.to(torch.int64), :reach].to(torch.int64)
        lens = seq_lens + N                         # rows each request's slots are valid for
        valid = torch.arange(reach, device=rows.device).unsqueeze(0) < lens.unsqueeze(1)
        slots = torch.cat((rows[valid], fb.out_cache_loc.to(torch.int64)))
        pages = torch.unique(slots // P)            # ascending
        batch = {'positions': fb.positions.to(torch.int64), 'out_cache_loc': fb.out_cache_loc.to(torch.int64),
                 'seq_lens': seq_lens, 'req_pool_indices': fb.req_pool_indices.to(torch.int64),
                 'req_to_token': torch.where(valid, rows, torch.full_like(rows, -1)).to(torch.int32),
                 'pages': pages}
        # Inside the forward only the device -> host copies (page chunks, so no layer-sized temporary on the full
        # device); the files are written by a thread once the forward has returned -- SGLang's watchdog (300 s) would
        # kill a forward that writes ~12 GB. DONE marks the end of the writes.
        files = {'batch': {k: v.contiguous().cpu() for k, v in batch.items()}}
        for name, r in self.rec.items():
            files[name] = {k: v.contiguous().cpu() for k, v in r.items()}
        pool = self.pool
        for L in ATTN_LAYERS:
            kv = pool.kv_buffer[L - pool.start_layer]                       # [slots, 1, 576] uint8
            assert kv.dtype == torch.uint8 and tuple(kv.shape[1:]) == (1, config.KV_ROW_BYTES), (kv.dtype, kv.shape)
            pages_kv = kv[: kv.shape[0] // P * P].view(-1, P, config.KV_ROW_BYTES)   # [pool pages, 64, 576]
            files[f'kv_l{L}'] = {'kv': _gather_rows(pages_kv, pages)}
            if config.indexed(L):
                ix = pool.get_index_k_with_scale_buffer(L)                  # [pages, 64 * 132] uint8
                assert ix.dtype == torch.uint8 and ix.shape[1] == config.INDEX_PAGE_BYTES, (ix.dtype, ix.shape)
                files[f'index_l{L}'] = {'index': _gather_rows(ix, pages)}
        meta = {'bs': B, 'rows_per_request': N, 'M': M, 'seq_lens': seq_lens.tolist(),
                'positions_head': fb.positions[::N].tolist(), 'pages': int(pages.numel()),
                'pool_slots': int(pool.kv_buffer[0].shape[0]), 'attn_layers': list(ATTN_LAYERS),
                'mlp_layers': list(MLP_LAYERS), 'rank_input_sums': every,
                'forward_mode': fb.forward_mode.name, 'saved_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}
        logger.info('nv_glm53_tp8 capture: %d pages of %d layers copied to the host in %.1f s', pages.numel(),
                    len(ATTN_LAYERS), time.time() - t0)
        self.writer = threading.Thread(target=_write, args=(out, files, meta), daemon=False)
        self.writer.start()


CHUNK_PAGES = 2048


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
        save_file(tensors, str(out / f'{name}.safetensors'))
    (out / 'meta.json').write_text(json.dumps(meta, indent=1))
    (out / 'DONE').write_text('')
    logger.info('nv_glm53_tp8 capture: written to %s in %.1f s', out, time.time() - t0)


def install(lm, pool, req_to_token):
    """Wrap the target's layers and return the Capture (None without GLM53_CAPTURE_DIR). ``pool`` / ``req_to_token``:
    the target runner's token_to_kv_pool and req_to_token_pool.req_to_token."""
    if not DIR:
        return None
    assert pool is not None and req_to_token is not None, 'capture needs the runner\'s pools'
    cap = Capture(lm, pool, req_to_token)
    layers = lm.model.layers
    for L in ATTN_LAYERS:
        cap.wrap_attn(layers[L].self_attn, L)
    for L in MLP_LAYERS:
        cap.wrap_mlp(layers[L].mlp, L)
    logger.info('nv_glm53_tp8 capture: armed for bs=%d (skip %d), attention layers %s, MLP layers %s -> %s',
                BS, SKIP, ATTN_LAYERS, MLP_LAYERS, DIR)
    return cap
