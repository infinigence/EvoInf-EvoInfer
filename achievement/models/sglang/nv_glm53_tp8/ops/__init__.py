"""What every route shares: the glue that does not depend on how a route lays out the KV pool.

  weights.py  SGLang's loaded modules -> the tensors the operators take (the RoPE table; the mapping notes)
  pools.py    this process's device KV pools as the model hooks register them
  moe.py      moe_nvfp4 in front of DeepseekV2MoE.forward (no KV: any batch whose rows fit the operator's widths)
  ffn.py      ffn_fp8 in front of the dense layers' DeepseekV2MLP (likewise)

A route (nv_glm53_tp8/model/forward: one request, slot = BASE + position; nv_glm53_tp8/model/forward/paged: SGLang's paged allocator, later) owns
its allocator / tree cache, its predicate of which forwards it serves, its cache-addressing operators and its layer
loop; model/glm_dsa.py hands the forwards it serves to it.

``GLM53_ROUTE_CHECK=1`` (debug): every operator logs "<op> fired" on its first call, and the route checks its KV
invariant on eager forwards.
"""
from __future__ import annotations

import os

ROUTE_CHECK = os.environ.get('GLM53_ROUTE_CHECK', '0') != '0'

# ``GLM53_OP_TRACE=N`` (debug): the first N eager calls of every paged-route operator log their inputs (finite, row
# diversity, extremes, the batch's metadata) and synchronize after the call, so a hanging launch is the last "in"
# line without its "out" (operators that spin on cross-CTA flags hang the whole device rather than fail)
OP_TRACE = int(os.environ.get('GLM53_OP_TRACE', '0'))
OP_TRACE_DUMP = os.environ.get('GLM53_OP_TRACE_DUMP', '')
# GLM53_OP_TRACE_DUMP_M=10,5: dump only calls whose first tensor input has that many rows
OP_TRACE_DUMP_M = {int(x) for x in os.environ.get('GLM53_OP_TRACE_DUMP_M', '').split(',') if x}
_traced = [0]


def traced(name, fn, **inputs):
    """fn() under GLM53_OP_TRACE: inputs summarized before, a device sync and an "out" line after."""
    import logging
    import torch
    if not OP_TRACE or _traced[0] >= OP_TRACE or torch.cuda.is_current_stream_capturing():
        return fn()
    _traced[0] += 1
    log = logging.getLogger(__name__)
    parts = []
    for k, t in inputs.items():
        if not isinstance(t, torch.Tensor):
            parts.append(f'{k}={t}')
            continue
        f = t.float() if t.is_floating_point() else t
        s = f'{k}{tuple(t.shape)}{str(t.dtype)[6:]}'
        if t.numel():
            s += f' min {f.min().item():.4g} max {f.max().item():.4g}'
            if t.is_floating_point():
                s += f' nonfinite {int((~torch.isfinite(f)).sum())}'
            if t.dim() == 2 and t.shape[0] > 1:
                s += f' distinct rows {torch.unique(t.view(t.shape[0], -1), dim=0).shape[0]}'
            if not t.is_floating_point():
                s += f' neg {int((t < 0).sum())}'
        parts.append(s)
    log.info('nv_glm53_tp8 trace in  %d %s: %s', _traced[0], name, ' | '.join(parts))
    rows = next((t.shape[0] for t in inputs.values() if isinstance(t, torch.Tensor)), None)
    if OP_TRACE_DUMP and (not OP_TRACE_DUMP_M or rows in OP_TRACE_DUMP_M):       # GLM53_OP_TRACE_DUMP=<dir>: the call's tensor inputs, for an offline one-GPU repro
        rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
        os.makedirs(OP_TRACE_DUMP, exist_ok=True)
        torch.save({k: (t.detach().cpu() if isinstance(t, torch.Tensor) else t) for k, t in inputs.items()},
                   os.path.join(OP_TRACE_DUMP, f'{_traced[0]:04d}-{name.replace("/", "_").replace(" ", "_")}-rank{rank}.pt'))
    out = fn()
    torch.cuda.synchronize()
    log.info('nv_glm53_tp8 trace out %d %s', _traced[0], name)
    return out
