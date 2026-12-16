"""What differs between the SGLang versions the batch-1 route runs on (0.5.19, 0.5.23), in one place.

0.5.23 moved the layer seams out of ``layers/communicator.py`` (LayerCommunicator.prepare_attn / prepare_mlp /
postprocess_layer, a (hidden, residual) pair handed from layer to layer) into ``layers/layer_boundary``: every decoder
layer has an ``attn_boundary`` / ``ffn_boundary`` (StageBoundary) whose ``prepare`` completes the previous stage's
pending contribution (its all-reduce, fused with the residual add and the norm when it can be) and writes the
residual into ``forward_batch.residual_stream``; a layer takes and returns the hidden states only. ``RESIDUAL_STREAM``
says which of the two this SGLang has.
"""
from __future__ import annotations

try:                                    # SGLang 0.5.23
    from sglang.srt.layers.layer_boundary.residual import batch as rb
    from sglang.srt.layers.layer_boundary.adapters.attention import AttentionInputs, get_attn_tp_context
    RESIDUAL_STREAM = True
except ImportError:                     # SGLang 0.5.19
    rb = None
    from sglang.srt.layers.communicator import AttentionInputs, get_attn_tp_context
    RESIDUAL_STREAM = False

__all__ = ['AttentionInputs', 'RESIDUAL_STREAM', 'get_attn_tp_context', 'rb']
