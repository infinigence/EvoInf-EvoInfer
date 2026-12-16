"""The route (route.py) calls ``begin`` / ``end`` around every forward and sets ``layer`` before each decoder layer.
Nothing is recorded until a TARGET_VERIFY forward of exactly ``K3_CAPTURE_BS`` requests (default 48) arrives, the
``K3_CAPTURE_SKIP``-th such one (default 0: the first); that forward records, on every rank, at the layers below:

  MLA ``MLA_LAYERS``    self_attn's input rows and returned partial; the cute-dsl decode call's arguments and results
                        (fp8 q, this rank's page table / local and global lengths, out / lse); every rank's heads 0..11
                        of out / lse (what rank 0 receives in the DCP all-to-all) and rank 0's combined result
  KDA ``KDA_LAYERS``    self_attn's input rows and partial; the verify backend's inputs (mixed_qkv, a, b) and core
                        output; the batch's KDA state slots before (conv, recurrent) and after (conv, the per-step conv
                        windows, the four replay-SSM rings)
  MoE ``MOE_LAYERS``    the block input, prefix_sum and output; every rank's latent and shared-expert partials (the two
                        all-reduce inputs) and rank 0's all-reduce outputs; the routed MoE call's inputs (mxfp8 rows,
                        packed top-k) and output
  MLP ``MLP_LAYERS``    layer 0's dense MLP input and partial
  weights               rank 0's loaded module tensors (post-processed: what the kernels read) of those layers

Rank 0 then writes everything under ``K3_CAPTURE_DIR`` (the MLA KV pool pages the batch reaches, rank 0's DCP slice, as
of after the forward: the verify rows at out_cache_loc as written). ``DONE`` is written last; scripts/k3/capture_bs.py
waits for it.
"""
from __future__ import annotations

import json
import logging
import os
import threading
import time
from pathlib import Path

import torch

logger = logging.getLogger(__name__)

DIR = os.environ.get('K3_CAPTURE_DIR', '')
BS = int(os.environ.get('K3_CAPTURE_BS', '48'))
SKIP = int(os.environ.get('K3_CAPTURE_SKIP', '0'))
ROUNDS = os.environ.get('K3_CAPTURE_ROUNDS', '0') == '1'


def _layers(name, default):
    return tuple(int(x) for x in os.environ.get(name, default).split(',') if x)


MLA_LAYERS = _layers('K3_CAPTURE_MLA', '3,47,91')
KDA_LAYERS = _layers('K3_CAPTURE_KDA', '1,45,89')
MOE_LAYERS = _layers('K3_CAPTURE_MOE', '2,46,90')
MLP_LAYERS = _layers('K3_CAPTURE_MLP', '0')
WHOLE_LAYERS = _layers('K3_CAPTURE_WHOLE', '')
KV_LAYERS = _layers('K3_CAPTURE_KV', ','.join(map(str, MLA_LAYERS)))
ALL_RANKS = os.environ.get('K3_CAPTURE_ALL_RANKS', '0') == '1'
H_LOCAL = 12                    # heads per rank after the DCP merge (96 / 8)
# record keys every rank holds the same (all-ranks mode: written once, by rank 0, with every rank's sums in meta.json)
REPLICATED = {
    'batch': {'positions', 'out_cache_loc', 'seq_lens', 'req_pool_indices'},
    'layer': {'h_in', 'bank', 'h_out'},
    'mla': {'hidden', 'q_fp8'},
    'kda': {'hidden'},
    'moe': {'x', 'prefix_sum', 'y', 'latent_normed', 'shared_reduced', 'moe_x', 'moe_x_scale', 'moe_topk_ids'},
}

CAP = None                      # the active Capture (patched functions look here)


def _c(t):
    return None if t is None else t.detach().clone()


class Capture:
    def __init__(self, model):
        self.model = model
        self.seen, self.armed, self.done, self.layer = 0, False, False, -1
        self.rec, self.writer = {}, None
        # the round being waited for: (out dir, bs, skip); without rounds the one fixed capture
        self.round = None if ROUNDS else (Path(DIR), BS, SKIP)
        self.finished, self.polled = set(), 0.0
        self.only, self.kv_layers, self.weights = None, KV_LAYERS, False     # the round's narrowing (arm.json)

    def _poll(self):
        """Rounds: arm from ``arm.json`` when it names a round not recorded yet (at most once a second)."""
        now = time.time()
        if now - self.polled < 1.0:
            return
        self.polled = now
        try:
            cfg = json.loads((Path(DIR) / 'arm.json').read_text())
        except (OSError, ValueError):
            return
        if cfg.get('name') and cfg['name'] not in self.finished:
            self.round = (Path(DIR) / cfg['name'], int(cfg['bs']), int(cfg.get('skip', 0)))
            self.seen, self.done = 0, False
            self.only = None if cfg.get('layers') is None else {int(x) for x in cfg['layers']}
            self.kv_layers = KV_LAYERS if cfg.get('kv') is None else tuple(int(x) for x in cfg['kv'])
            self.weights = bool(cfg.get('weights', False))
            logger.info('nv_kimik3_tp8dcp8ep8 capture: round %s armed (%d requests, skip %d)', cfg['name'],
                        self.round[1], self.round[2])

    # ----------------------------------------------------------------------------- the trigger
    def begin(self, fb):
        self.armed = False
        if self.round is None:
            self._poll()
        if self.round is None or self.done:
            return
        _, bs, skip = self.round
        if not fb.forward_mode.is_target_verify() or fb.batch_size != bs:
            return
        if torch.cuda.is_current_stream_capturing():
            return
        if int(fb.out_cache_loc.max()) == 0:
            return              # a runner dummy batch (autotune, warm-ups): every row writes padding slot 0
        self.seen += 1
        if self.seen <= skip:
            return
        self.armed, self.rec, self.layer = True, {}, -1
        self.rec['batch'] = {'positions': _c(fb.positions), 'out_cache_loc': _c(fb.out_cache_loc),
                             'seq_lens': _c(fb.seq_lens), 'req_pool_indices': _c(fb.req_pool_indices)}
        logger.info('nv_kimik3_tp8dcp8ep8 capture: recording a TARGET_VERIFY forward of %d requests, %d rows',
                    bs, fb.positions.shape[0])

    def end(self, fb):
        if not self.armed:
            return
        self.armed, self.done = False, True
        self._save(fb)
        if ROUNDS:
            self.finished.add(self.round[0].name)
            self.round = None

    def at(self, kind):
        """The record of the current layer if it is one of ``kind``'s captured layers, else None."""
        if not self.armed:
            return None
        want = {'mla': MLA_LAYERS, 'kda': KDA_LAYERS, 'moe': MOE_LAYERS, 'mlp': MLP_LAYERS, 'layer': WHOLE_LAYERS}[kind]
        if self.layer not in want or (self.only is not None and self.layer not in self.only):
            return None
        return self.rec.setdefault(f'{kind}_l{self.layer}', {})

    def layer_in(self, hidden, attn_res):
        """Before a decoder layer (the route's loop): its input prefix and the bank rows it aggregates over."""
        r = self.at('layer')
        if r is not None:
            nvb = int(attn_res.num_valid_blocks)
            r.update(h_in=_c(hidden), bank=attn_res.block_residual[:, :nvb].clone(), nvb=nvb)

    def layer_out(self, hidden):
        r = self.at('layer')
        if r is not None:
            r['h_out'] = _c(hidden)

    # ----------------------------------------------------------------------------- the dump
    def _save(self, fb):
        import torch.distributed as dist
        from sglang.srt.distributed import get_tp_group

        tp = get_tp_group()
        torch.cuda.synchronize()
        if ALL_RANKS:
            return self._save_ranks(fb, tp)
        if self.writer is not None:
            self.writer.join()          # the previous round's files
        out_dir, bs, _ = self.round
        # every rank's pieces rank 0 needs: the heads 0..11 an MLA layer sends rank 0, the MoE all-reduce inputs
        for name, r in sorted(self.rec.items()):
            for key in [k for k in sorted(r) if k.startswith('to0_')]:
                t = r.pop(key).contiguous()
                out = torch.empty((tp.world_size, *t.shape), dtype=t.dtype, device=t.device)
                dist.all_gather_into_tensor(out, t, group=tp.device_group)
                r[key[4:] + '_ranks'] = out
        sums = {f'{n}.{k}': float(t.double().sum().item()) for n, r in sorted(self.rec.items())
                for k, t in sorted(r.items()) if k in ('hidden', 'x', 'prefix_sum')}
        every = [None] * tp.world_size
        dist.all_gather_object(every, sums, group=tp.cpu_group)
        if tp.rank_in_group != 0:
            return
        t0 = time.time()
        pools = {name: r.pop('kv') for name, r in self.rec.items() if 'kv' in r}     # the whole pool: pages only
        files = {name: {k: v.contiguous().cpu() for k, v in r.items() if isinstance(v, torch.Tensor)}
                 for name, r in self.rec.items()}
        scalars = {name: {k: v for k, v in r.items() if not isinstance(v, torch.Tensor)}
                   for name, r in self.rec.items()}
        # rank 0's MLA KV pages the batch reaches (its DCP slice); the page tables of the three layers are the same
        for L in MLA_LAYERS:
            r = self.rec.get(f'mla_l{L}')
            if r is None or f'mla_l{L}' not in pools:
                continue
            kv = pools[f'mla_l{L}']
            bt, lens = r['block_tables'].long(), r['seq_lens_local'].long()
            used = (lens + 63) // 64
            valid = torch.arange(bt.shape[1], device=bt.device).unsqueeze(0) < used.unsqueeze(1)
            pages = torch.unique(bt[valid])
            rows = kv.view(torch.uint8).view(kv.shape[0], -1)                # [pages, 64 * 576] bytes
            files[f'kv_l{L}'] = {'kv': _gather_rows(rows, pages).view(-1, 64, kv.shape[-1]),
                                 'pages': pages.cpu()}
        weights = {}
        for kind, layers in (('mla', MLA_LAYERS), ('kda', KDA_LAYERS), ('moe', MOE_LAYERS), ('mlp', MLP_LAYERS)):
            for L in layers:
                layer = self.model.layers[L]
                mod = layer.self_attn if kind in ('mla', 'kda') else layer.mlp
                tensors, attrs = _module_tensors(mod)
                files[f'w_{kind}_l{L}'] = tensors
                weights[f'w_{kind}_l{L}'] = attrs
        meta = {'bs': bs, 'rows': int(fb.positions.shape[0]), 'seq_lens': fb.seq_lens.tolist(),
                'mla_layers': list(MLA_LAYERS), 'kda_layers': list(KDA_LAYERS), 'moe_layers': list(MOE_LAYERS),
                'mlp_layers': list(MLP_LAYERS), 'scalars': scalars, 'module_attrs': weights,
                'rank_input_sums': every, 'forward_mode': fb.forward_mode.name,
                'saved_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}
        logger.info('nv_kimik3_tp8dcp8ep8 capture: copied to the host in %.1f s', time.time() - t0)
        self.writer = threading.Thread(target=_write, args=(out_dir, files, meta), daemon=False)
        self.writer.start()


    def _save_ranks(self, fb, tp):
        """All-ranks mode: every rank writes rank<r>/ (its own tensors), rank 0 also common/ and meta.json."""
        import torch.distributed as dist

        if self.writer is not None:
            self.writer.join()
        out_dir, bs, _ = self.round
        rank, world = tp.rank_in_group, tp.world_size
        rec = dict(self.rec)
        for name, r in rec.items():
            for key in [k for k in r if k.startswith('to0_')]:     # the all-reduce inputs: this rank's partials
                t = r.pop(key)
                if key in ('to0_latent', 'to0_shared'):
                    r[key[4:] + '_partial'] = t
        own, common, sums = {}, {}, {}
        for name, r in sorted(rec.items()):
            kind = name.split('_l')[0]
            rep = REPLICATED.get(kind, set())
            for k, v in sorted(r.items()):
                if not isinstance(v, torch.Tensor) or k == 'kv':
                    continue
                if k in rep:
                    x = v.view(torch.uint8) if v.dtype.itemsize == 1 and v.dtype != torch.bool else v
                    sums[f'{name}.{k}'] = (float(x.double().sum().item()), float(x.double().abs().sum().item()))
                    if rank == 0:
                        common.setdefault(name, {})[k] = v
                else:
                    own.setdefault(name, {})[k] = v
        every = [None] * world
        dist.all_gather_object(every, sums, group=tp.cpu_group)
        t0 = time.time()
        files = {n: {k: v.contiguous().cpu() for k, v in r.items()} for n, r in own.items()}
        for L in self.kv_layers:          # this rank's DCP slice of the KV pages the batch reaches
            r = rec.get(f'mla_l{L}')
            if r is None or 'kv' not in r:
                continue
            kv = r['kv']
            bt, lens = r['block_tables'].long(), r['seq_lens_local'].long()
            used = (lens + 63) // 64
            valid = torch.arange(bt.shape[1], device=bt.device).unsqueeze(0) < used.unsqueeze(1)
            pages = torch.unique(bt[valid])
            rows = kv.view(torch.uint8).view(kv.shape[0], -1)
            files[f'kv_l{L}'] = {'kv': _gather_rows(rows, pages).view(-1, 64, kv.shape[-1]), 'pages': pages.cpu()}
        checks = {}
        if self.weights:
            for L in sorted({int(n.split('_l')[1]) for n in rec if n.startswith('layer_l')}):
                checks[f'l{L}'] = _module_checksums(self.model.layers[L])
        scalars = {n: {k: v for k, v in r.items() if not isinstance(v, torch.Tensor)} for n, r in rec.items()}
        rank_meta = {'rank': rank, 'scalars': scalars, 'saved_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}
        meta = None
        if rank == 0:
            names = sorted(every[0])
            meta = {'bs': bs, 'rows': int(fb.positions.shape[0]), 'seq_lens': fb.seq_lens.tolist(), 'world': world,
                    'records': sorted(rec), 'kv_layers': list(self.kv_layers), 'forward_mode': fb.forward_mode.name,
                    'replicated': {k: [e.get(k) for e in every] for k in names},
                    'replicated_equal': all(len({tuple(e.get(k) or ()) for e in every}) == 1 for k in names),
                    'scalars': scalars, 'saved_utc': rank_meta['saved_utc']}
            files_common = {n: {k: v.contiguous().cpu() for k, v in r.items()} for n, r in common.items()}
        else:
            files_common = {}
        logger.info('nv_kimik3_tp8dcp8ep8 capture: rank %d copied to the host in %.1f s', rank, time.time() - t0)
        self.writer = threading.Thread(target=_write_ranks, daemon=False,
                                       args=(out_dir, rank, world, files, files_common, rank_meta, checks, meta))
        self.writer.start()


def _module_checksums(mod):
    """Byte checksums of every tensor a module tree holds (as _module_tensors finds them), on the device: name ->
    [shape, dtype, sum of bytes, position-weighted sum of bytes]."""
    out, seen = {}, set()
    for prefix, m in mod.named_modules():
        items = list(m._parameters.items()) + list(m._buffers.items()) + [
            (k, v) for k, v in vars(m).items() if isinstance(v, torch.Tensor)]
        for k, v in items:
            if v is None or not isinstance(v, torch.Tensor) or v.device.type != 'cuda':
                continue
            key = f'{prefix}.{k}' if prefix else k
            ident = (v.data_ptr(), tuple(v.shape), tuple(v.stride()), v.dtype)
            if key in out or ident in seen:
                continue
            seen.add(ident)
            out[key] = [list(v.shape), str(v.dtype), *byte_checksum(v)]
    return out


def byte_checksum(t, chunk=1 << 26):
    """(sum of the bytes, sum of byte * (index % 65521 + 1)) of a tensor's contiguous bytes, as Python ints; the
    workload converter and the task benchmarks compute the same on their rebuilt weights."""
    b = t.detach().contiguous().view(torch.uint8).reshape(-1)
    s1 = s2 = 0
    for i in range(0, b.numel(), chunk):
        part = b[i:i + chunk].to(torch.int64)
        w = (torch.arange(i, i + part.numel(), device=b.device, dtype=torch.int64) % 65521) + 1
        s1 += int(part.sum().item())
        s2 += int((part * w).sum().item())
    return s1, s2


def _write_ranks(out, rank, world, files, common, rank_meta, checks, meta):
    t0 = time.time()
    mine = out / f'rank{rank}'
    _write(mine, files, rank_meta)
    if checks:
        (mine / 'weights.json').write_text(json.dumps(checks))
    if rank != 0:
        return
    _write(out / 'common', common, {'rank': 0})
    while not all((out / f'rank{r}' / 'DONE').exists() for r in range(world)):
        time.sleep(2)
    (out / 'meta.json').write_text(json.dumps(meta, indent=1, default=str))
    (out / 'DONE').write_text('')
    logger.info('nv_kimik3_tp8dcp8ep8 capture: every rank written to %s (%.1f s)', out, time.time() - t0)


CHUNK_ROWS = 2048


def _gather_rows(src, index):
    """``src[index]`` on the host, gathered on the device ``CHUNK_ROWS`` rows at a time."""
    out = torch.empty((index.numel(), *src.shape[1:]), dtype=src.dtype, pin_memory=True)
    for i in range(0, index.numel(), CHUNK_ROWS):
        out[i:i + CHUNK_ROWS].copy_(src[index[i:i + CHUNK_ROWS]])
    return out


def _module_tensors(mod):
    """Every tensor a module tree holds (parameters, buffers, and plain tensor attributes such as merged weights),
    host copies keyed by dotted name, plus its scalar attributes (ints / floats / bools / short tuples)."""
    tensors, attrs, seen = {}, {}, set()
    for prefix, m in mod.named_modules():
        items = list(m._parameters.items()) + list(m._buffers.items()) + [
            (k, v) for k, v in vars(m).items() if isinstance(v, torch.Tensor)]
        for k, v in items:
            if v is None or not isinstance(v, torch.Tensor) or v.device.type != 'cuda':
                continue
            key = f'{prefix}.{k}' if prefix else k
            ident = (v.data_ptr(), tuple(v.shape), tuple(v.stride()), v.dtype)
            if key in tensors or ident in seen:
                continue
            seen.add(ident)
            tensors[key] = v.detach().contiguous().cpu()
        for k, v in vars(m).items():
            if isinstance(v, (bool, int, float, str)) or (
                    isinstance(v, (tuple, list)) and len(v) <= 16 and all(isinstance(x, (int, float)) for x in v)):
                attrs[f'{prefix}.{k}' if prefix else k] = v
    return tensors, attrs


def _write(out, files, meta):
    from safetensors.torch import save_file
    t0 = time.time()
    out.mkdir(parents=True, exist_ok=True)
    for name, tensors in files.items():
        # one-byte float types (fp8, e8m0 scales) as their bytes; the metadata lists every tensor's real dtype
        dtypes = {k: str(v.dtype) for k, v in tensors.items()}
        plain = {k: (v.view(torch.uint8) if v.dtype.itemsize == 1 and v.dtype not in (torch.uint8, torch.int8, torch.bool)
                     else v) for k, v in tensors.items()}
        save_file(plain, str(out / f'{name}.safetensors'), metadata={'dtypes': json.dumps(dtypes)})
    (out / 'meta.json').write_text(json.dumps(meta, indent=1, default=str))
    (out / 'DONE').write_text('')
    logger.info('nv_kimik3_tp8dcp8ep8 capture: written to %s in %.1f s', out, time.time() - t0)


# --------------------------------------------------------------------------------- the patches (every rank)
def _patch_mla():
    from sglang.srt.layers.attention import cutedsl_mla_backend as cb
    from sglang.srt.models.deepseek_common.attention_forward_methods import forward_mla as fm

    orig_kernel = cb.CuteDslMLABackend._run_decode_kernel

    def _run_decode_kernel(self, query, kv_cache, block_tables, seq_lens, max_seq_len, layer, *, causal_seqs=None,
                           cp_world=1, cp_rank=0, return_lse=False):
        out = orig_kernel(self, query, kv_cache, block_tables, seq_lens, max_seq_len, layer, causal_seqs=causal_seqs,
                          cp_world=cp_world, cp_rank=cp_rank, return_lse=return_lse)
        r = CAP.at('mla') if CAP is not None else None
        if r is not None:
            from sglang.srt.environ import envs
            r.update(q_fp8=_c(query), block_tables=_c(block_tables), seq_lens_local=_c(seq_lens),
                     causal_seqs=_c(causal_seqs), raw_out=_c(out[0]), raw_lse=_c(out[1]), kv=kv_cache,
                     max_seq_len=int(max_seq_len), bmm1_scale=float(self._compute_decode_bmm1_scale(layer)),
                     skip_softmax=envs.SGLANG_SKIP_SOFTMAX_DECODE_THRESHOLD_SCALE_FACTOR.get(),
                     cp_world=int(cp_world), cp_rank=int(cp_rank), kv_shape=list(kv_cache.shape),
                     workspace_bytes=int(self.workspace_buffer.numel()))
        return out

    cb.CuteDslMLABackend._run_decode_kernel = _run_decode_kernel

    orig_reduce = fm.dcp_a2a_lse_reduce

    def dcp_a2a_lse_reduce(cp_attn_out, cp_attn_lse, cp_group, *args, **kwargs):
        out = orig_reduce(cp_attn_out, cp_attn_lse, cp_group, *args, **kwargs)
        r = CAP.at('mla') if CAP is not None else None
        if r is not None:
            r.update(attn_out=_c(cp_attn_out), attn_lse=_c(cp_attn_lse), combined=_c(out),
                     to0_out=cp_attn_out[:, :H_LOCAL].contiguous(), to0_lse=cp_attn_lse[:, :H_LOCAL].contiguous(),
                     lse_base_e=bool(kwargs.get('is_lse_base_on_e', args[0] if args else True)))
        return out

    fm.dcp_a2a_lse_reduce = dcp_a2a_lse_reduce


def _patch_kda():
    from sglang.srt.layers.attention.linear import kda_backend as kb

    orig = kb.KDAAttnBackend._forward_target_verify

    def _forward_target_verify(self, layer, forward_batch, mixed_qkv, a, b):
        r = CAP.at('kda') if CAP is not None else None
        if r is None:
            return orig(self, layer, forward_batch, mixed_qkv, a, b)
        fm = self.forward_metadata
        cache = self.req_to_token_pool.mamba2_layer_cache(layer.layer_id)
        bs = mixed_qkv.shape[0] // forward_batch.spec_info.draft_token_num
        idx = fm.mamba_cache_indices[:bs].long()
        r.update(mixed_qkv=_c(mixed_qkv), a=_c(a), b=_c(b), cache_indices=_c(fm.mamba_cache_indices[:bs]),
                 query_start_loc=_c(fm.query_start_loc), conv_before=cache.conv[0][idx].clone(),
                 ssm_before=cache.temporal[idx].clone(), lower_bound=float(layer.lower_bound),
                 ragged=forward_batch.spec_info.ragged_verify_layout is not None,
                 inter_ssm=getattr(cache, 'intermediate_ssm', None) is not None)
        out = orig(self, layer, forward_batch, mixed_qkv, a, b)
        r.update(core_out=_c(out), conv_after=cache.conv[0][idx].clone(), ssm_after=cache.temporal[idx].clone(),
                 conv_window=cache.intermediate_conv_window[0][:bs].clone(),
                 ring_rawv=cache.replayssm_rawv[idx].clone(), ring_rawk=cache.replayssm_rawk[idx].clone(),
                 ring_g=cache.replayssm_g[idx].clone(), ring_beta=cache.replayssm_beta[idx].clone())
        return out

    kb.KDAAttnBackend._forward_target_verify = _forward_target_verify


def _patch_moe():
    from ...compat import k3_ar_fusion
    ar = k3_ar_fusion()
    from sglang.srt.layers.quantization import mxfp4

    orig_norm, orig_low = ar.all_reduce_norm, ar.all_reduce_low_sm

    def all_reduce_norm(x, weight, eps=1e-6, *, num_tokens):
        r = CAP.at('moe') if CAP is not None else None
        if r is not None:
            r.update(to0_latent=x[:num_tokens].clone(), norm_eps=float(eps))
        out = orig_norm(x, weight, eps, num_tokens=num_tokens)
        if r is not None:
            r['latent_normed'] = x[:num_tokens].clone()
        return out

    def all_reduce_low_sm(x, residual=None, **kwargs):
        r = CAP.at('moe') if CAP is not None else None
        if r is not None:
            r['to0_shared'] = x.clone()
        out = orig_low(x, residual, **kwargs)
        if r is not None:
            r['shared_reduced'] = x.clone()
        return out

    ar.all_reduce_norm, ar.all_reduce_low_sm = all_reduce_norm, all_reduce_low_sm

    orig_moe = mxfp4.trtllm_fp4_block_scale_routed_moe

    def trtllm_fp4_block_scale_routed_moe(*args, **kwargs):
        out = orig_moe(*args, **kwargs)
        r = CAP.at('moe') if CAP is not None else None
        if r is not None:
            r.update(moe_topk_ids=_c(kwargs['topk_ids']), moe_x=_c(kwargs['hidden_states']),
                     moe_x_scale=_c(kwargs['hidden_states_scale']), moe_out=_c(kwargs['output']),
                     moe_args=json.dumps({k: v for k, v in kwargs.items() if isinstance(v, (int, float, bool, str))}))
        return out

    mxfp4.trtllm_fp4_block_scale_routed_moe = trtllm_fp4_block_scale_routed_moe


def wrap_layers(model):
    """Instance wrappers on the captured layers' self_attn / mlp: their inputs and returned partials."""
    import types
    from ... import config

    def attn_wrapper(mod, kind):
        orig = mod.forward

        def forward(this, *args, **kwargs):
            r = CAP.at(kind) if CAP is not None else None
            hidden = kwargs.get('hidden_states', args[1] if kind == 'mla' and len(args) > 1 else (args[0] if args else None))
            if r is not None:
                r['hidden'] = _c(hidden)
            out = orig(*args, **kwargs)
            if r is not None:
                r['out'] = _c(out[0] if isinstance(out, tuple) else out)
            return out

        mod.forward = types.MethodType(forward, mod)

    def mlp_wrapper(mod, kind):
        orig = mod.forward

        def forward(this, hidden_states, *args, **kwargs):
            r = CAP.at(kind) if CAP is not None else None
            if r is not None:
                r['x'] = _c(hidden_states)
                if kwargs.get('prefix_sum') is not None:
                    r['prefix_sum'] = _c(kwargs['prefix_sum'])
            out = orig(hidden_states, *args, **kwargs)
            if r is not None:
                r['y'] = _c(out)
            return out

        mod.forward = types.MethodType(forward, mod)

    def act_wrapper(act):
        # the dense MLP's partial never leaves down_proj (RowParallelLinear reduces inside): record the activation,
        # the partial is act @ down_proj.weight.T on rank 0
        orig = act.forward

        def forward(this, x):
            out = orig(x)
            r = CAP.at('mlp') if CAP is not None else None
            if r is not None:
                r.update(gate_up=_c(x), act=_c(out))
            return out

        act.forward = types.MethodType(forward, act)

    for L in MLA_LAYERS:
        assert config.mla(L), L
        attn_wrapper(model.layers[L].self_attn, 'mla')
    for L in KDA_LAYERS:
        assert not config.mla(L), L
        attn_wrapper(model.layers[L].self_attn, 'kda')
    for L in WHOLE_LAYERS:
        assert not config.dense(L), L
    for L in MOE_LAYERS:
        assert not config.dense(L), L
        mlp_wrapper(model.layers[L].mlp, 'moe')
    for L in MLP_LAYERS:
        assert config.dense(L), L
        mlp = model.layers[L].mlp
        mlp_wrapper(mlp, 'mlp')
        act_wrapper(mlp.act_fn)


def install(model):
    """The Capture over the language model's ``model`` (KimiK3LinearModel), or None without K3_CAPTURE_DIR."""
    global CAP
    if not DIR:
        return None
    _patch_mla()
    _patch_kda()
    _patch_moe()
    wrap_layers(model)
    CAP = Capture(model)
    logger.info('nv_kimik3_tp8dcp8ep8 capture: armed for %s -> %s; MLA %s KDA %s MoE %s MLP %s whole %s KV %s%s',
                'rounds (arm.json)' if ROUNDS else f'a TARGET_VERIFY of {BS} requests (skip {SKIP})', DIR, MLA_LAYERS,
                KDA_LAYERS, MOE_LAYERS, MLP_LAYERS, WHOLE_LAYERS, KV_LAYERS, ' on every rank' if ALL_RANKS else '')
    return CAP
