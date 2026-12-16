"""Which SGLang this process runs: 0.5.19 (the kimi-k3 overlay image) or 0.5.23 (venv-sglang0523).

0.5.23 rewrote Kimi-K3's decoder around SGLang's layer_boundary package: a layer is
``layer(positions, hidden_states, forward_batch, zero_allocator, capture_gathered=None) -> hidden_states`` and the
residual stream / attention-residual bank live on ``forward_batch.residual_stream`` and the model's ``attn_bank``
instead of being passed between layers; the MoE / dense MLP no longer get ``forward_batch``; the dense MLP returns
its TP partial (its stage boundary owes the sum). The route and the adapters branch on ``V0523``.
"""
from __future__ import annotations

import importlib.util

try:
    V0523 = importlib.util.find_spec('sglang.srt.layers.layer_boundary') is not None
except ImportError:             # no SGLang here (CPU tests outside the containers)
    V0523 = False


def server_args():
    try:
        from sglang.srt.runtime_context import get_server_args
        return get_server_args()
    except ImportError:
        from sglang.srt.server_args import get_global_server_args
        return get_global_server_args()


def disaggregation_mode():
    """--disaggregation-mode as resolved ('null', 'prefill', 'decode'): 0.5.23's runtime_context config bag, else
    ServerArgs' attribute (0.5.19)."""
    try:
        from sglang.srt.runtime_context import get_disagg
        return get_disagg().disaggregation_mode
    except ImportError:
        return getattr(server_args(), 'disaggregation_mode', 'null')


def k3_ar_fusion():
    """sglang.srt.layers.k3_ar_fusion (0.5.19) / sglang.srt.layers.communication.k3_ar_fusion (0.5.23)."""
    try:
        from sglang.srt.layers.communication import k3_ar_fusion as mod
    except ImportError:
        from sglang.srt.layers import k3_ar_fusion as mod
    return mod
