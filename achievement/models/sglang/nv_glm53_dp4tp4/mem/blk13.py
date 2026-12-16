"""The layer operators' blocked W13, re-laid IN PLACE in SGLang's own tensor on a PD decode node (GLM53_LAYER_BLK13),
with SGLang's own MoE forward of a layer reading a transient inverse if it ever runs with rows."""
from __future__ import annotations

import logging
import os

import torch

from .. import config

logger = logging.getLogger(__name__)

# The layer operators' blocked W13 (moe_dp4.block_w13: every G1 TMA box one contiguous 16 KB block, bit-identical
# results, ~1 % faster verify) -- a layout only the decode verify reads. GLM53_LAYER_BLK13:
#   auto (default)  on a PD-disaggregated decode node only (server_args.disaggregation_mode == 'decode'), where SGLang's
#                   own MoE never runs with rows (no prefill / extend; every verify / draft width a captured graph the
#                   operators serve); off on a mixed (non-disaggregated) or prefill node
#   0               off everywhere (the decode node too)
#   1               on whatever the node (tests on a mixed node: every prefill then pays the restores below)
# On: each layer's W13 is re-laid out IN PLACE (SGLang's tensor holds the blocked bytes; no copy, the KV pool keeps its
# size) and SGLang's own MoE forward of the layer, if one ever runs with rows, reads W13 rebuilt into a transient
# tensor (_Blk13Restore: the exact inverse, checked bit for bit at bind).
LAYER_BLK13 = os.environ.get('GLM53_LAYER_BLK13', 'auto').strip().lower()
assert LAYER_BLK13 in ('auto', '0', '1'), f'GLM53_LAYER_BLK13={LAYER_BLK13}: auto, 0 or 1'


def _blk13_on(runner):
    """Whether the layer operators read the blocked W13 on this node (GLM53_LAYER_BLK13), and why."""
    if LAYER_BLK13 != 'auto':
        return LAYER_BLK13 == '1', f'GLM53_LAYER_BLK13={LAYER_BLK13}'
    sa = getattr(runner, 'server_args', None)
    if sa is None:
        sa = config.server_args()
    mode = str(getattr(sa, 'disaggregation_mode', 'null') or 'null').lower()
    return mode == 'decode', f'disaggregation_mode={mode}'


def _moe_module(op):
    """The operator's MoE module (moe_dp4: block_w13 and the blocked shape constants)."""
    for name in ('moe', 'MOE'):
        m = getattr(op, name, None)
        if m is not None and hasattr(m, 'block_w13'):
            return m
    raise AttributeError(f'{op.__name__}: no MoE module with block_w13')


class _Blk13Restore:
    """SGLang's W13 of the layers whose tensor holds the blocked layout, rebuilt for SGLang's own MoE forward of the
    layer (a transient tensor, dropped after the call; the allocator orders its reuse on the stream). Never expected on
    a decode node; under a CUDA-graph capture the rebuild is captured with the forward (correct, slower)."""

    def __init__(self, moe):
        self.moe, self.calls = moe, 0

    def unblock(self, w13):
        m = self.moe
        b = w13.view(torch.uint8).reshape(m.NE, m.G1_TILES, m.KT1, 128, 128)
        return b.permute(0, 1, 3, 2, 4).contiguous().view(w13.dtype).reshape(w13.shape)

    def wrap(self, experts, layer_id):
        orig, me = experts.forward, self

        def forward(hidden_states, *args, **kwargs):
            if getattr(hidden_states, 'shape', (0,))[0] == 0:
                return orig(hidden_states, *args, **kwargs)
            w = experts.w13_weight
            blocked = w.data
            w.data = me.unblock(blocked)
            me.calls += 1
            if me.calls == 1 or torch.cuda.is_current_stream_capturing():
                logger.warning('nv_glm53_dp4tp4 blk13: SGLang\'s MoE of layer %d ran with rows (%s): W13 rebuilt for it',
                               layer_id, 'captured' if torch.cuda.is_current_stream_capturing() else 'eager')
            try:
                return orig(hidden_states, *args, **kwargs)
            finally:
                w.data = blocked

        experts.forward = forward


@torch.no_grad()
def _blk13_in_place(op, layers, mods):
    """Every layer's W13 re-laid out in place (block_w13's bytes written back into SGLang's tensor, each checked to
    invert exactly), the operator's block_w13 turned into a view for its prepare, SGLang's MoE forwards wrapped."""
    moe = _moe_module(op)
    restore = _Blk13Restore(moe)
    for w, (i, layer) in zip(layers, mods):
        w13 = w.mlp.w13
        blk = moe.block_w13(w13)
        assert torch.equal(restore.unblock(blk.view(w13.dtype).reshape(w13.shape)).view(torch.uint8),
                           w13.view(torch.uint8)), f'blk13: layer {i}: block_w13 does not invert'
        w13.view(torch.uint8).view(-1).copy_(blk.view(-1))
        del blk
        restore.wrap(layer.mlp.experts, i)
    torch.cuda.synchronize()
    own = moe.block_w13
    moe.block_w13 = lambda t: t.view(torch.uint8).reshape(moe.NE, moe.G1_TILES, moe.KT1, 128, 128)
    if hasattr(op, 'BLK13'):
        op.BLK13 = 1
    return own
