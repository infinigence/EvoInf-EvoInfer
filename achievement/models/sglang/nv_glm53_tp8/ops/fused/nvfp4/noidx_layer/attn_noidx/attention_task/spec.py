"""The operator, written down: tensors, layouts, computation, precision.

    run_attention(inputs, weights, caches, metadata) -> attended

The attention island of a GLM-5.2 decode layer that has NO indexer of its own -- a 'shared' layer,
57 of the 78 layers. One call processes M new token rows of ONE sequence: it appends their latent
key rows to the paged FP8 KV cache and runs absorbed multi-head latent attention over only the
tokens that the preceding full-indexer layer selected. That selection is an INPUT here (the
engine hands the last full layer's top-k to every shared layer that follows it).

`reference.py` is this specification in executable form: the shared-layer branch of
`glm52/target.py::decode_forward`, kernel by kernel. Symbols below: M rows, H = 8 heads,
capacity = cache rows (multiple of 64), p[m] = positions[m], len[m] = p[m] + 1, K = topk.

TENSORS
  inputs    hidden     BF16  [M, 6144]            the UN-normalized residual-stream rows (the layer
                                                  input before its RMSNorm; in the engine this norm
                                                  is fused into the TP allreduce seam)
            positions  INT64 [M]                  absolute token positions, strictly increasing
            selection  INT32 [M, K]               the preceding full layer's choice for row m:
                                                  min(len[m], K) distinct token indices <= p[m] in
                                                  its first slots (ANY order), then -1
  caches    kv         UINT8 [capacity, 1, 576]   row t: 512 FP8 latent bytes | 64 FP8 rotated-key bytes
  weights   see weight_shapes(); `cos_sin` is the constant rotary table FP32 [capacity, 64] = cos | sin
  metadata  python scalars only (see METADATA_KEYS); never changes between calls
  returns   attended   BF16  [M, 6144]

Between two calls only `inputs` and `caches` CONTENTS change (same storage, same shapes).
`weights` and `metadata` are constant, so anything derived only from them is setup, not work.
"""
from __future__ import annotations

import torch

PAGE = 64
KV_ROW_BYTES = 576            # 512 latent + 64 rope
KV_LATENT = 512

SEQUENCE_ROWS = 128 * 1024

METADATA_KEYS = ('M', 'hidden', 'q_lora', 'kv_lora', 'rope', 'nope', 'v_dim', 'local_heads', 'topk',
                 'softmax_scale', 'eps', 'capacity', 'page_size', 'context')

STRIDED_WEIGHTS = ()          # every tensor in a bundle is contiguous


def weight_shapes(d):
    """name -> (shape, dtype) for every tensor under `weights` (nested names are dotted).

    All three attention linears are BF16 here: on the GLM-5.3-NVFP4 checkpoint the ModelOpt
    MIXED_PRECISION map quantizes only the routed experts (NVFP4) and the three dense MLPs
    (per-tensor FP8); attention, the indexer, the shared experts, the router, embed / lm_head and
    the MTP layer are left unquantized, so `qkv`, `q_b` and `o_proj` arrive as plain [out, in]
    BF16 matrices with NO scale tensor. The KV cache stays FP8 on both checkpoint formats, so
    `fp8.py` and the cache layout are unchanged."""
    H, f32, b16 = d['local_heads'], torch.float32, torch.bfloat16
    qk = d['nope'] + d['rope']
    kv_a = d['kv_lora'] + d['rope']

    lin = {'qkv': (d['q_lora'] + kv_a, d['hidden']), 'q_b': (H * qk, d['q_lora']),
           'o_proj': (d['hidden'], H * d['v_dim'])}
    out = {name + '.weight': ((n, k), b16) for name, (n, k) in lin.items()}
    out.update({
        'norm_in': ((d['hidden'],), b16),
        'q_norm': ((d['q_lora'],), b16), 'k_norm': ((d['kv_lora'],), b16),
        'w_kc': ((H, d['nope'], d['kv_lora']), b16), 'w_vc': ((H, d['kv_lora'], d['v_dim']), b16),
        'cos_sin': ((d['capacity'], d['rope']), f32),
    })
    return out


WORKLOAD_GRID = {'M': (1, 2, 3, 4, 5, 6, 7, 8, 9), 'context': (1024, 10240, 102400), 'prompts': 3}


def workload_names():
    return tuple(f'm{m}-c{c}-p{p}' for m in WORKLOAD_GRID['M']
                 for c in WORKLOAD_GRID['context'] for p in range(WORKLOAD_GRID['prompts']))


CALIBRATION_STATE = 'uncalibrated'
PRECISION = {
    # per-row relative L2 / cosine of `attended` against the captured output.
    'attended': {'rel_l2_max': 0.08, 'cosine_min': 0.997},
    # relative L2 of the DEQUANTIZED KV rows a call writes.
    'caches': {'kv_rows_rel_l2_max': 0.08},
}
