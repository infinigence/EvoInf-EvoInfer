"""GLM53_VERIFY_TIMER=<n>: the target's TARGET_VERIFY forwards timed on the device, a log line every n of them.

Installed on the target's ModelRunner at bind (model/glm_dsa.py): ``ModelRunner.forward`` of a verify between two
CUDA events on the current stream (the graph replay or the eager forward, input staging and the logits processor
included), read back without a sync once the end event has completed. Keyed by the verify's width -- the busiest DP
rank's requests (global_num_tokens / 6: the graph every rank replays is the smallest captured one holding it). Every
n verifies the window's per-width count, mean, median, p10 and p90 (ms) go to the log:

  nv_glm53_dp4tp4 vtimer: bs=32 n=97 mean=61.20 med=61.15 p10=60.90 p90=61.60 ms

(scripts/dp4/vtimer_report.py reads them back). Off (no wrapper) when unset or 0.
"""
from __future__ import annotations

import collections
import logging
import os

import torch

from ... import config

logger = logging.getLogger(__name__)

EVERY = int(os.environ.get('GLM53_VERIFY_TIMER', '0') or 0)


def _width(fb):
    g = getattr(fb, 'global_num_tokens_cpu', None)
    if g:
        return -(-max(int(x) for x in g) // config.DRAFT_TOKENS)
    return int(fb.batch_size)


class _Timer:
    def __init__(self):
        self.pending = collections.deque()
        self.window = collections.defaultdict(list)
        self.count = 0

    def drain(self):
        while self.pending and self.pending[0][2].query():
            bs, start, end = self.pending.popleft()
            self.window[bs].append(start.elapsed_time(end))
            self.count += 1
            if self.count % EVERY == 0:
                self.flush()

    def flush(self):
        for bs in sorted(self.window):
            v = sorted(self.window[bs])
            n = len(v)
            q = lambda f: v[min(n - 1, int(f * n))]
            logger.info('nv_glm53_dp4tp4 vtimer: bs=%d n=%d mean=%.3f med=%.3f p10=%.3f p90=%.3f ms', bs, n,
                        sum(v) / n, q(0.5), q(0.1), q(0.9))
        self.window.clear()


def install(runner):
    if not EVERY or runner is None or getattr(runner, 'aa_vtimer', None) is not None:
        return
    timer = runner.aa_vtimer = _Timer()
    orig = runner.forward

    def forward(forward_batch, *args, **kwargs):
        if not forward_batch.forward_mode.is_target_verify() or torch.cuda.is_current_stream_capturing():
            return orig(forward_batch, *args, **kwargs)
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        out = orig(forward_batch, *args, **kwargs)
        end.record()
        timer.pending.append((_width(forward_batch), start, end))
        timer.drain()
        return out

    runner.forward = forward
    logger.info('nv_glm53_dp4tp4 vtimer: timing the target\'s verify forwards, a line every %d', EVERY)
