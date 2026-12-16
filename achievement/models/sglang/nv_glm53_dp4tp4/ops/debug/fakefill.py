"""GLM53_FAKEPD_FILL_INDEX=1 (benchmarks on a fake-PD decode node only; default off).

With the switch, every index-key page of the target's (and the draft's) pool is filled once at bind with
non-degenerate keys: E4M3 values of N(0, 1) noise and scales 1.0 -- so the scores spread as real keys' do. Only the
values change (no allocation, no layout change); the KV cache itself is left as SGLang allocated it.
"""
from __future__ import annotations

import logging
import os

import torch

from ... import config

logger = logging.getLogger(__name__)

ON = os.environ.get('GLM53_FAKEPD_FILL_INDEX', '0') == '1'


def fill(runner, layer_ids, who):
    """Fill the index-key pages of ``layer_ids`` in ``runner``'s pool (collective-free, every rank its own pool)."""
    if not ON or runner is None:
        return
    pool = runner.token_to_kv_pool
    P, D = config.PAGE_SIZE, config.INDEX_DIM
    gen = torch.Generator(device='cuda').manual_seed(20261111 + torch.cuda.current_device())
    total = 0
    for i in layer_ids:
        buf = pool.get_index_k_with_scale_buffer(i)
        buf = buf if buf.dtype == torch.uint8 else buf.view(torch.uint8)
        assert buf.dim() == 2 and buf.shape[1] == config.INDEX_PAGE_BYTES, (i, tuple(buf.shape))
        keys, scales = buf[:, :P * D], buf[:, P * D:]
        step = 4096                                   # pages per chunk (bounded transient memory)
        for a in range(0, buf.shape[0], step):
            b = min(a + step, buf.shape[0])
            noise = torch.randn((b - a, P * D), generator=gen, device=buf.device, dtype=torch.float32)
            keys[a:b].copy_(noise.to(torch.float8_e4m3fn).view(torch.uint8))
            scales[a:b].copy_(torch.ones((b - a, P), device=buf.device, dtype=torch.float32).view(torch.uint8))
        total += buf.numel()
    torch.cuda.synchronize()
    logger.warning('nv_glm53_dp4tp4 %s: GLM53_FAKEPD_FILL_INDEX=1 -- %d layers\' index-key pages filled with noise '
                   '(%.2f GiB; fake-PD benchmarks only)', who, len(layer_ids), total / 2 ** 30)
