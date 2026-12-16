"""GLM53_HANG_TRACE=<dir> (debug only; default off): locate a DP-rank hang of the plugin on a PD decode node.

Two records per rank (rank = the TP4 group rank = the DP rank at attn_tp 1):

  host trace  <dir>/rank<r>.trace, one line per graph-or-eager decision of every runner that holds operator code:
              the target's DecodeCudaGraphRunner (TARGET_VERIFY) and the draft's EAGLEDraftCudaGraphRunner /
              EAGLEDraftExtendCudaGraphRunner -- the runner, the forward mode, this rank's batch, every rank's request
              counts (original_global_num_tokens_cpu, the DP sync's), the per-request width vs the captured one, the
              DP-synced flag, and the answer. Every rank must answer the same for the same step: the operators'
              collectives are their own.
  device      int32 counters bumped by a tiny kernel before and after every target layer (both the layer operators and
  counters    SGLang's layers), around the routed forward, and around the draft operators -- captured into the CUDA
              graphs, so a replay counts too. A layer whose 'before' is ahead of its 'after' is where the stream stopped.

Dump: when <dir>/dump appears, every rank's watcher thread copies the counters to the host on its own stream (the
main stream may be spinning), and writes <dir>/rank<r>.dump: the counters summarized and the last 40 trace lines.
out/sglang0523/glm/stackwatch.sh touches it before sending SIGABRT.
"""
from __future__ import annotations

import collections
import logging
import os
import threading
import time

import torch

logger = logging.getLogger(__name__)

DIR = os.environ.get('GLM53_HANG_TRACE', '')
ON = bool(DIR)

# counter slots
LAYER0 = 0            # 2 i: layer i before, 2 i + 1: after (i < 78)
FWD_BEGIN, FWD_END = 170, 171
EXT_BEGIN, EXT_END, CHAIN_BEGIN, CHAIN_END = 180, 181, 182, 183
STAGE0 = 200          # idx_v2 run() stages: 0 entry, 1 attention done, 2 a2a/bcast, 3 o_ks/o_tp, 4 seam, 5 moe, 6 rs
NSLOTS = 256

PROG = None
_RANK = None
_TAIL = collections.deque(maxlen=40)
_FILE = None
_SEQ = [0]
_LOCK = threading.Lock()
_PATCHED = False


def bump(slot):
    """One counter kernel (captured when called inside a capture)."""
    if PROG is not None:
        PROG[slot:slot + 1].add_(1)


def _rank():
    try:
        import torch.distributed as dist
        return dist.get_rank() if dist.is_initialized() else 0
    except Exception:  # noqa: BLE001
        return 0


def _trace(text):
    with _LOCK:
        _SEQ[0] += 1
        line = f'{_SEQ[0]} {time.time():.3f} {text}'
        _TAIL.append(line)
        if _FILE is not None:
            _FILE.write(line + '\n')
            _FILE.flush()


def _describe(fb, runner):
    si = getattr(fb, 'spec_info', None)
    w = getattr(si, 'num_tokens_per_req', None)
    cap = getattr(runner, 'captured_req_width', None)
    mode = getattr(getattr(fb, 'forward_mode', None), 'name', '?')
    return (f'mode={mode} bs={getattr(fb, "batch_size", "?")} '
            f'gbs={list(getattr(fb, "original_global_num_tokens_cpu", None) or [])} '
            f'gnt={list(getattr(fb, "global_num_tokens_cpu", None) or [])} '
            f'w={w} cap={cap} dpok={getattr(fb, "can_run_decode_cuda_graph", None)}/'
            f'{getattr(fb, "can_run_dp_draft_cuda_graph", None)}')


def _patch(cls, tag):
    orig_can, orig_exec = cls.can_run_graph, cls.execute

    def can_run_graph(self, forward_batch, *a, **k):
        r = orig_can(self, forward_batch, *a, **k)
        mr = getattr(self, 'model_runner', None)
        who = tag + ('(draft)' if getattr(mr, 'is_draft_worker', False) and tag == 'T' else '')
        _trace(f'{who} can={int(bool(r))} {_describe(forward_batch, self)}')
        return r

    def execute(self, forward_batch, *a, **k):
        _trace(f'{tag} replay')
        return orig_exec(self, forward_batch, *a, **k)

    cls.can_run_graph, cls.execute = can_run_graph, execute


class _Pinned:
    """Pinned host mirrors of the device tensors the dump reads, ALL allocated at thread start (fixed sizes): a pinned
    allocation during the hang blocked the watcher (ht9run: its thread sat in a .to('cpu') forever), and one during a
    CUDA-graph capture invalidates the capture (global capture mode; ht10run). Nothing here calls into CUDA until the
    dump; the source tensors are looked up then."""

    SIZES = {'prog': NSLOTS, 'idx_rec': 8, 'oks_cnt': 64, 'otp_cnt': 64, 'oks_dbg': 512}

    def __init__(self):
        self.bufs = {k: torch.empty(n, dtype=torch.int32).pin_memory() for k, n in self.SIZES.items()}

    @staticmethod
    def _source(name):
        if name == 'prog':
            return PROG
        if name == 'idx_rec':
            from ..fused.nvfp4.dp4_layer_idx_v2 import kernel as kidx
            from ..fused.nvfp4.dp4_layer_idx_v2.dp4l_stall import STALL_REC
            comm = kidx._ST.get('comm')
            return comm.ctr[STALL_REC:STALL_REC + 8] if comm is not None else None
        from ..fused.nvfp4.dp4_layer_idx_v2.dp4_attn_idx import kernel as kattn
        return kattn._SCRATCH.get(name)

    def read(self, name, stream):
        """The mirror's values after one D2H copy on `stream` (None: no such tensor yet)."""
        try:
            t = self._source(name)
        except Exception:  # noqa: BLE001
            t = None
        if t is None:
            return None
        h = self.bufs[name]
        n = min(t.numel(), h.numel())
        with torch.cuda.stream(stream):
            h[:n].copy_(t.view(-1)[:n], non_blocking=True)
        stream.synchronize()
        return h[:n].tolist()


def _watch():
    trig = os.path.join(DIR, 'dump')
    torch.cuda.set_device(PROG.device)      # a new thread starts on device 0
    side = torch.cuda.Stream()
    pinned = _Pinned()
    path = os.path.join(DIR, f'rank{_RANK}.dump')
    while True:
        time.sleep(1.0)
        if not os.path.exists(trig):
            continue
        # written in pieces: whatever a blocked copy leaves behind is still on disk
        with open(path, 'w') as f:
            f.write(f'rank {_RANK} at {time.time():.3f}\n')
            f.write('trace tail:\n' + '\n'.join(_TAIL) + '\n')
            f.flush()
            try:
                v = pinned.read('prog', side)
                before, after = v[0:156:2], v[1:156:2]
                open_layers = [(i, before[i], after[i]) for i in range(78) if before[i] != after[i]]
                f.write(f'forward begin/end {v[FWD_BEGIN]}/{v[FWD_END]}\n'
                        f'draft extend begin/end {v[EXT_BEGIN]}/{v[EXT_END]}  chain begin/end {v[CHAIN_BEGIN]}/{v[CHAIN_END]}\n'
                        f'layer 0 before/after {before[0]}/{after[0]}  layer 77 before/after {before[77]}/{after[77]}\n'
                        f'layers with before != after: {open_layers}\n'
                        f'idx_v2 stages entry/attn/a2a/oks/seam/moe/rs: {v[STAGE0:STAGE0 + 7]}\n')
                f.flush()
                for key, text in _stall_records(pinned, side):
                    f.write(f'{key}: {text}\n')
                    f.flush()
            except Exception as e:  # noqa: BLE001
                f.write(f'dump failed: {e!r}\n')
        logger.warning('nv_glm53_dp4tp4 hangtrace: rank %s dumped', _RANK)
        return


def _stall_records(pinned, stream):
    """The layer operators' stall records (dp4l_stall.py: ctr[STALL_REC .. +7] of each Comm) and the K-split o_proj's
    counters, decoded one by one (a generator: each piece is written as soon as it is read)."""
    names = {1: 'gather(FA row)', 2: 'rs(FB row)', 3: 'rsum(FB rank)', 4: 'tp_in(FD)', 5: 'tp_out(FD)',
             7: 'L-gather GL poll', 8: 'L-rs recv poll', 9: 'L-seamall att poll', 10: 'a2a GOK poll',
             11: 'kseam RK(fp32) poll', 12: 'kseam GL poll'}   # 7..12: fields = row, thread, chunk/src/pend, rounds
    try:
        r = pinned.read('idx_rec', stream)
        if r is not None:
            yield 'stall records', (None if r[0] == 0 else
                                    dict(wait=names.get(r[1], r[1]), row=r[2], src_rank_or_thread=r[3],
                                         target_or_chunk=r[4], seen_or_rounds=r[5], M=r[6], rank=r[7]))
    except Exception as e:  # noqa: BLE001
        yield 'stall records', f'error {e!r}'
    # the K-split / TP o_proj GEMMs' split-K tile counters (dp4_attn_idx.kernel _scratch 'oks_cnt' / 'otp_cnt':
    # 2 x ksplit arrivals per tile per launch, reset by the last; a tile left below that is a CTA that never arrived)
    for name in ('oks_cnt', 'otp_cnt', 'oks_dbg'):
        try:
            v = pinned.read(name, stream)
            if v is None:
                continue
            if name == 'oks_dbg':
                    # Gemm2CtaKS per CTA c = tile * 3 + ks (48 x 3): [2c] entries, [2c+1] exits, [288 + c] stage
                n = 144
                ent, ex, st = v[0:2 * n:2], v[1:2 * n:2], v[2 * n:3 * n]
                mx = max(ent) if ent else 0
                yield name, dict(launches=mx,
                                 not_started=[(c // 3, c % 3) for c in range(n) if ent[c] < mx],
                                 in_flight={(c // 3, c % 3): dict(stage=st[c], entries=ent[c], exits=ex[c])
                                            for c in range(n) if ent[c] != ex[c] or st[c]})
            else:
                yield name, {i: x for i, x in enumerate(v) if x}
        except Exception as e:  # noqa: BLE001
            yield name, f'error {e!r}'


def install():
    """Idempotent, every scheduler process (target and draft share it). Call after torch.distributed is up."""
    global PROG, _RANK, _FILE, _PATCHED
    if not ON or _PATCHED:
        return
    _PATCHED = True
    os.makedirs(DIR, exist_ok=True)
    _RANK = _rank()
    _FILE = open(os.path.join(DIR, f'rank{_RANK}.trace'), 'a', buffering=1)
    PROG = torch.zeros(NSLOTS, dtype=torch.int32, device=torch.device('cuda', torch.cuda.current_device()))
    from sglang.srt.model_executor.runner.decode_cuda_graph_runner import DecodeCudaGraphRunner
    from sglang.srt.speculative.eagle_draft_cuda_graph_runner import EAGLEDraftCudaGraphRunner
    from sglang.srt.speculative.eagle_draft_extend_cuda_graph_runner import EAGLEDraftExtendCudaGraphRunner
    _patch(DecodeCudaGraphRunner, 'T')
    _patch(EAGLEDraftCudaGraphRunner, 'D')
    _patch(EAGLEDraftExtendCudaGraphRunner, 'X')
    threading.Thread(target=_watch, name='aa-hangtrace', daemon=True).start()
    logger.warning('nv_glm53_dp4tp4 hangtrace: on (rank %d, %s)', _RANK, DIR)
