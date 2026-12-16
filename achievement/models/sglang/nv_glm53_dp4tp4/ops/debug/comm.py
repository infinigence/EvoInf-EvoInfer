"""Which collectives SGLang runs, from where (``GLM53_COMM_TRACE=<dir>``, debug).

Installed by the model classes in every TP worker (scheduler) process before the first forward. It wraps the public
collectives of SGLang's GroupCoordinator (sglang/srt/distributed/parallel_state.py) and torch.distributed's, and
records each distinct call -- op, group (its unique name and size), dtype, shape, the all-reduce backend SGLang picks
(custom AR / torch symm-mem / pynccl / ...), the first SGLang frames that issued it, and the forward it ran in (the
routes set ``phase``: 'target <MODE>' / 'draft <MODE>', with '+capture' while a CUDA graph is captured; a graph replays
what its capture recorded) -- with a count. Every new key is logged once and the table rewritten to
``<dir>/comm_rank<global rank>.json``; scripts/dp4/comm_report.py folds the ranks' tables into the form of docs/ARCHITECTURE.md 3.5.
"""
from __future__ import annotations

import json
import logging
import os
import sys
import threading
import time
from pathlib import Path

import torch

logger = logging.getLogger(__name__)

DIR = os.environ.get('GLM53_COMM_TRACE', '')

_GROUP_METHODS = ('all_reduce', 'quant_all_reduce', 'fused_allreduce_rmsnorm', 'fused_allreduce_rmsnorm_quant_per_group',
                  'reduce_scatter_tensor', 'reduce_scatter', 'reduce_scatterv', 'reduce_scatter_along_dim',
                  'all_gather_into_tensor', 'all_gather', 'all_gatherv', 'all_to_all_single', 'gather', 'broadcast',
                  'broadcast_object', 'broadcast_object_list', 'all_gather_object', 'broadcast_tensor_dict',
                  'send', 'recv', 'send_object', 'recv_object', 'send_tensor_dict', 'recv_tensor_dict', 'barrier')
_TORCH_FUNCS = ('all_reduce', 'all_gather_into_tensor', 'all_gather', 'reduce_scatter_tensor', 'all_to_all_single',
                'broadcast', 'all_gather_object', 'broadcast_object_list', 'gather_object', 'barrier', 'send', 'recv')
# frames skipped when naming the caller: the collectives' own plumbing
_PLUMBING = ('/distributed/', '/torch/', 'nv_glm53_dp4tp4/ops/debug/comm.py', '/_ops.py', '/contextlib.py')

_state = threading.local()
_table: dict[tuple, dict] = {}
_lock = threading.Lock()
_out: Path | None = None
_rank = -1


def set_phase(phase: str | None):
    """The forward the next collectives belong to (None: outside any forward -- the scheduler's)."""
    _state.phase = phase


def _phase():
    phase = getattr(_state, 'phase', None) or 'scheduler'
    if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
        phase += '+capture'
    return phase


def _site(depth=4):
    f, out = sys._getframe(2), []
    while f is not None and len(out) < depth:
        name = f.f_code.co_filename
        if not any(p in name for p in _PLUMBING):
            short = name.split('/sglang/srt/')[-1] if '/sglang/srt/' in name else name.rsplit('/', 2)[-1]
            out.append(f'{short}:{f.f_code.co_name}:{f.f_lineno}')
        f = f.f_back
    return ' <- '.join(out)


def _desc(args, kwargs):
    for a in list(args) + list(kwargs.values()):
        if isinstance(a, torch.Tensor):
            return str(a.dtype).replace('torch.', ''), tuple(a.shape), a.device.type
        if isinstance(a, (list, tuple)) and a and isinstance(a[0], torch.Tensor):
            return str(a[0].dtype).replace('torch.', ''), (len(a), *a[0].shape), a[0].device.type
    return '-', (), '-'


def _note(op, group, size, args, kwargs, backend=None):
    if getattr(_state, 'busy', False):           # a collective issued by another one (their plumbing): skip
        return
    dtype, shape, dev = _desc(args, kwargs)
    key = (op, group, size, dtype, shape, dev, _phase(), _site())
    with _lock:
        e = _table.get(key)
        new = e is None
        if new:
            e = _table[key] = {'op': op, 'group': group, 'group_size': size, 'dtype': dtype, 'shape': list(shape),
                               'device': dev, 'phase': key[6], 'site': key[7], 'count': 0, 'backend': backend,
                               'first_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}
        e['count'] += 1
        if backend and not e.get('backend'):
            e['backend'] = backend
    if new:
        logger.info('nv_glm53_dp4tp4 comm: %s %s[%d] %s %s %s (%s) at %s', op, group, size, dtype, list(shape), dev,
                    key[6], key[7])
        _dump()


def _dump():
    if _out is None:
        return
    with _lock:
        rows = sorted(_table.values(), key=lambda e: (e['phase'], e['site'], e['op']))
    tmp = _out.with_suffix('.tmp')
    tmp.write_text(json.dumps({'rank': _rank, 'entries': rows}, indent=1))
    tmp.replace(_out)


def _wrap_group(cls, name):
    orig = getattr(cls, name, None)
    if orig is None or getattr(orig, '_aa_traced', False):
        return

    def traced(self, *args, **kwargs):
        backend = None
        if name == 'all_reduce' and args and isinstance(args[0], torch.Tensor):
            try:
                backend = self._resolve_outplace_all_reduce_method(args[0]) or 'inplace/pynccl'
            except Exception:  # noqa: BLE001 -- diagnostics only
                backend = '?'
        _note(name, getattr(self, 'unique_name', '?'), getattr(self, 'world_size', -1), args, kwargs, backend)
        _state.busy = True
        try:
            return orig(self, *args, **kwargs)
        finally:
            _state.busy = False

    traced._aa_traced = True
    traced.__wrapped__ = orig
    setattr(cls, name, traced)


def _wrap_torch(name):
    import torch.distributed as dist
    orig = getattr(dist, name, None)
    if orig is None or getattr(orig, '_aa_traced', False):
        return

    def traced(*args, **kwargs):
        group = kwargs.get('group')
        if group is None:
            group = next((a for a in args if isinstance(a, dist.ProcessGroup)), None)
        try:
            size = dist.get_world_size(group) if dist.is_initialized() else -1
            gname = 'WORLD' if group is None else f'{group.name()}:{dist.get_backend(group)}'
        except Exception:  # noqa: BLE001
            size, gname = -1, '?'
        _note(f'torch.distributed.{name}', gname, size, args, kwargs)
        return orig(*args, **kwargs)

    traced._aa_traced = True
    traced.__wrapped__ = orig
    setattr(dist, name, traced)


def install():
    """Wrap the collectives (idempotent). No-op without GLM53_COMM_TRACE."""
    global _out, _rank
    if not DIR or _out is not None:
        return
    import torch.distributed as dist
    from sglang.srt.distributed import parallel_state
    _rank = dist.get_rank() if dist.is_initialized() else int(os.environ.get('RANK', '0'))
    out = Path(DIR)
    out.mkdir(parents=True, exist_ok=True)
    _out = out / f'comm_rank{_rank}.json'
    for name in _GROUP_METHODS:
        _wrap_group(parallel_state.GroupCoordinator, name)
    for name in _TORCH_FUNCS:
        _wrap_torch(name)
    logger.info('nv_glm53_dp4tp4 comm: tracing collectives of rank %d -> %s', _rank, _out)
