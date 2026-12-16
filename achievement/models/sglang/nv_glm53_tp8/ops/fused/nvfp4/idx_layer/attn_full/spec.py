"""The operator, written down: tensors, layouts, computation, precision.

    run_attention(inputs, weights, caches, metadata) -> (attended, selection)

One call processes M new token rows of ONE sequence against that sequence's live paged prefix:
it scores the prefix with a light multi-head "indexer", keeps the top-k tokens per row, and runs
latent attention over only those tokens. It also appends the M new rows to both caches.

`reference.py` is this specification in executable form. Symbols below: M rows, H = 8 heads,
capacity = cache rows (multiple of 64), p[m] = positions[m], len[m] = p[m] + 1.

TENSORS
  inputs    pre        BF16  [M, 6144]            hidden rows (already normalized)
            positions  INT64 [M]                  absolute token positions, strictly increasing
  caches    kv         UINT8 [capacity, 1, 576]   row t: 512 FP8 latent bytes | 64 FP8 rotated-key bytes
            indexer    UINT8 [capacity/64, 8448]  page g: 64*128 FP8 key bytes, then 64 float32 scales;
                                                  token t -> page t // 64, slot t % 64
  weights   see weight_shapes(); `cos_sin` is the constant rotary table FP32 [capacity, 64] = cos | sin
  metadata  python scalars only (see METADATA_KEYS); never changes between calls
  returns   attended   BF16  [M, 6144]
            selection  INT32 [M, 2048]            chosen token indices, valid prefix then -1

Between two calls only `inputs` and `caches` CONTENTS change (same storage, same shapes).
`weights` and `metadata` are constant, so anything derived only from them is setup, not work.

COMPUTATION  (FP8 = E4M3FN, saturating round-to-nearest-even; see fp8.py for the primitives)
  1  u        = bf16_linear(pre, qkv)                             [M, 2048 | 512 | 64]
     q_lat    = rmsnorm(u[:, :2048], q_norm, eps)   key_lat = rmsnorm(u[:, 2048:2560], k_norm, eps)
     q        = bf16_linear(q_lat, q_b)  -> [M, H, 192 | 64]
  2  iq       = bf16_linear(q_lat, indexer.wq_b) -> [M, 32, 128]
     ik | g   = pre @ indexer.wk_weights^T            -> [M, 128] | [M, 32]        (BF16 GEMM)
     index query: rotate the first 64 dims of every head (interleaved pairs, row p[m] of cos_sin),
                  quantize each head to FP8 with one float32 scale s_q[m, h];
                  gate[m, h] = g[m, h] * gate_scale * s_q[m, h]                    (float32)
     index key:   layernorm(ik, k_norm_w, k_norm_b, ln_eps) in float32, rotate its first 64 dims,
                  round to BF16, s_k = max(1e-4, amax) / 448, store FP8(ik / s_k) and s_k at token p[m]
  3  score[m, t] = sum_h gate[m, h] * relu( <iq8[m, h], ik8[t]> ) * s_k[t]          for t < len[m]
     selection[m] = the min(len[m], 2048) best-scoring t < len[m], then -1 padding
  4  a        = q[:, :, :192] @ w_kc -> [M, H, 512];  r = rotate(q[:, :, 192:]) (all 64 dims)
     q8       = FP8(a | r) with scale 1;  kv row p[m] = FP8(key_lat | rotate(u[:, 2560:])) with scale 1
     (the new rows are written BEFORE they are read: row m may select tokens p[0..m])
  5  c[m, h]  = sum_j softmax_j( softmax_scale * <q8[m, h], kv8[sel[m, j]]> ) * kv8[sel[m, j], :512]
  6  attended = bf16_linear( (c @ w_vc).reshape(M, 2048), o_proj )
"""
from __future__ import annotations

import torch

PAGE = 64
KV_ROW_BYTES = 576            # 512 latent + 64 rope
KV_LATENT = 512
INDEX_KEY_BYTES = 128
INDEX_SCALE_BYTES = 4
INDEX_ROW_BYTES = INDEX_KEY_BYTES + INDEX_SCALE_BYTES
INDEX_AMAX_FLOOR = 1e-4

METADATA_KEYS = ('M', 'hidden', 'q_lora', 'kv_lora', 'rope', 'nope', 'v_dim', 'local_heads', 'index_heads',
                 'index_dim', 'index_topk', 'softmax_scale', 'eps', 'ln_eps', 'gate_scale', 'capacity',
                 'page_size', 'context')

STRIDED_WEIGHTS = ()          # every tensor in a bundle is contiguous


def weight_shapes(d):
    """name -> (shape, dtype) for every tensor under `weights` (nested names are dotted).

    All four attention linears are BF16 here: on the GLM-5.3-NVFP4 checkpoint the ModelOpt
    MIXED_PRECISION map quantizes only the routed experts (NVFP4) and the three dense MLPs
    (per-tensor FP8); attention, the indexer, the shared experts, the router, embed / lm_head and
    the MTP layer are left unquantized, so `qkv`, `q_b`, `o_proj` and `indexer.wq_b` arrive as
    plain [out, in] BF16 matrices with NO scale tensor. The KV cache and the indexer key cache
    stay FP8 on both checkpoint formats, so `fp8.py` and the cache layouts are unchanged."""
    H, f32, b16 = d['local_heads'], torch.float32, torch.bfloat16
    qk = d['nope'] + d['rope']
    kv_a = d['kv_lora'] + d['rope']

    lin = {'qkv': (d['q_lora'] + kv_a, d['hidden']), 'q_b': (H * qk, d['q_lora']),
           'o_proj': (d['hidden'], H * d['v_dim']), 'indexer.wq_b': (d['index_heads'] * d['index_dim'], d['q_lora'])}
    out = {name + '.weight': ((n, k), b16) for name, (n, k) in lin.items()}
    out.update({
        'q_norm': ((d['q_lora'],), b16), 'k_norm': ((d['kv_lora'],), b16),
        'w_kc': ((H, d['nope'], d['kv_lora']), b16), 'w_vc': ((H, d['kv_lora'], d['v_dim']), b16),
        'indexer.wk_weights': ((d['index_dim'] + d['index_heads'], d['hidden']), b16),
        'indexer.k_norm_w': ((d['index_dim'],), f32), 'indexer.k_norm_b': ((d['index_dim'],), f32),
        'cos_sin': ((d['capacity'], d['rope']), f32),
    })
    return out


SEQUENCE_ROWS = 128 * 1024
WORKLOAD_GRID = {'M': (1, 2, 3, 4, 5, 6, 7, 8, 9), 'context': (1024, 10240, 102400), 'prompts': 3}


def workload_names():
    return tuple(f'm{m}-c{c}-p{p}' for m in WORKLOAD_GRID['M']
                 for c in WORKLOAD_GRID['context'] for p in range(WORKLOAD_GRID['prompts']))


CALIBRATION_STATE = 'uncalibrated'
PRECISION = {
    # per-row relative L2 / cosine of `attended` against the captured output.
    'attended': {'rel_l2_max': 0.05, 'cosine_min': 0.9985,
                 'rel_l2_max_selection_diff': 0.20, 'cosine_min_selection_diff': 0.98},
    'selection': {'rank_slack': 96},
    # relative L2 of the DEQUANTIZED rows a call writes.
    'caches': {'kv_rows_rel_l2_max': 0.08, 'index_rows_rel_l2_max': 0.08},
}
