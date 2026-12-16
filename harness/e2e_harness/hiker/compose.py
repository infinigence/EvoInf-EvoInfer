"""Model-agnostic offline real-tensor composition utilities for capture tasks.

Supports the "minimal seed capture + offline real-tensor composition" workflow:

  1. Record a small number of high-coverage steady-state seed batches from the live serving
     engine (across ``>= 3`` distinct layers and all ranks).
  2. Use the helpers here to plan standard intra-batch KV length distributions, slice real
     recorded per-request KV page lists without generating synthetic data, compose padded
     multi-rank batches (including ``bs_real == 0`` IDLE ranks) with explicit framework-derived
     fill constants, and emit validated ``workload.jsonl`` manifests.

All helpers work with ``torch.Tensor`` when PyTorch is installed and also accept plain Python
lists so zero-GPU CI can test them directly.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Iterable, Mapping, Sequence

try:  # pragma: no cover - optional in lightweight host environments without PyTorch
    import torch as _torch
except ImportError:  # pragma: no cover
    _torch = None


LENGTH_DISTRIBUTIONS: tuple[str, ...] = (
    "uniform_short",
    "uniform_mid_short",
    "one_long_rest_short",
    "two_long_rest_short",
    "mixed_bimodal",
    "uniform_long",
)


def _is_tensor(obj) -> bool:
    return _torch is not None and isinstance(obj, _torch.Tensor)


def plan_length_distribution(
    distribution: str,
    batch_size: int,
    max_context_length: int,
    *,
    short_len: int | None = None,
    mid_len: int | None = None,
    long_len: int | None = None,
) -> list[int]:
    """Return deterministic per-request KV lengths in ``[1, max_context_length]``.

    Supports all standard intra-batch KV length archetypes required for ``seq_len``-sensitive
    attention blocks and whole-layer workloads:
      - ``uniform_short``: all requests at ``short_len``
      - ``uniform_mid_short``: all requests at ``mid_len``
      - ``one_long_rest_short``: request 0 at ``long_len``, remaining at ``short_len``
      - ``two_long_rest_short``: requests 0..1 at ``long_len``, remaining at ``short_len``
      - ``mixed_bimodal``: graduated spread from ``short_len`` up to ``long_len``
      - ``uniform_long``: all requests at ``long_len``
    """
    if batch_size < 0:
        raise ValueError(f"batch_size must be >= 0, got {batch_size}")
    if max_context_length <= 0:
        raise ValueError(f"max_context_length must be positive, got {max_context_length}")
    if batch_size == 0:
        return []

    max_ctx = int(max_context_length)
    eff_long = max(1, min(max_ctx, int(long_len) if long_len is not None else max_ctx))
    eff_short = max(
        1,
        min(
            eff_long,
            int(short_len) if short_len is not None else min(512, max(64, eff_long // 16)),
        ),
    )
    eff_mid = max(
        eff_short,
        min(
            eff_long,
            int(mid_len) if mid_len is not None else min(2048, max(eff_short * 2, eff_long // 4)),
        ),
    )

    if distribution == "uniform_short":
        return [eff_short] * batch_size
    if distribution == "uniform_mid_short":
        return [eff_mid] * batch_size
    if distribution == "uniform_long":
        return [eff_long] * batch_size
    if distribution == "one_long_rest_short":
        return [eff_long] + [eff_short] * (batch_size - 1)
    if distribution == "two_long_rest_short":
        n_long = min(2, batch_size)
        return [eff_long] * n_long + [eff_short] * (batch_size - n_long)
    if distribution == "mixed_bimodal":
        if batch_size == 1:
            return [eff_mid]
        if batch_size == 2:
            return [eff_short, eff_long]
        out: list[int] = []
        for i in range(batch_size):
            frac = i / (batch_size - 1)
            val = int(round(eff_short + frac * (eff_long - eff_short)))
            out.append(max(1, min(eff_long, val)))
        return out
    raise ValueError(
        f"unknown length distribution {distribution!r}; expected one of {LENGTH_DISTRIBUTIONS}"
    )


def slice_request_kv_pages(
    req_pages,
    target_seq_len: int,
    page_size: int,
    *,
    pad_value: int = -1,
    width: int | None = None,
):
    """Truncate a real recorded per-request KV page list to ``target_seq_len`` without synthetic IDs.

    Returns ``(sliced_pages, effective_seq_len)`` where ``effective_seq_len`` is clamped to the
    available recorded pages (``min(target_seq_len, n_valid_pages * page_size)``) and trailing
    slots up to ``width`` (defaults to ``len(req_pages)``) are filled with ``pad_value``.
    """
    if page_size <= 0:
        raise ValueError(f"page_size must be positive, got {page_size}")
    if target_seq_len < 0:
        raise ValueError(f"target_seq_len must be >= 0, got {target_seq_len}")

    need_pages = int(math.ceil(target_seq_len / page_size)) if target_seq_len > 0 else 0

    if _is_tensor(req_pages):
        flat = req_pages.reshape(-1)
        valid = flat[flat >= 0]
        keep = min(int(valid.numel()), need_pages)
        eff_len = min(int(target_seq_len), keep * page_size)
        out_width = int(flat.numel()) if width is None else max(int(width), keep)
        out = _torch.full((out_width,), pad_value, dtype=flat.dtype, device=flat.device)
        if keep > 0:
            out[:keep] = valid[:keep]
        return out, eff_len

    raw = [int(p) for p in req_pages]
    valid_list = [p for p in raw if p >= 0]
    keep = min(len(valid_list), need_pages)
    eff_len = min(int(target_seq_len), keep * page_size)
    out_width = len(raw) if width is None else max(int(width), keep)
    out_list = valid_list[:keep] + [int(pad_value)] * (out_width - keep)
    return out_list, eff_len


def compose_batch_tensors(
    items: Sequence,
    *,
    target_batch: int | None = None,
    pad_fill: int | float = 0,
    rows_per_request: int = 1,
    template_row=None,
):
    """Concatenate real per-request tensors/lists along dim 0 and pad uniformly to ``target_batch``.

    Supports asymmetric DP-padded multi-rank composition, including ``items == []`` IDLE ranks
    (provide ``template_row`` so the returned padded tensor preserves exact shape, dtype, and
    device). Never synthesizes random values; padded tail rows are filled strictly with the
    caller-supplied, framework-derived ``pad_fill`` constant.
    """
    if rows_per_request <= 0:
        raise ValueError(f"rows_per_request must be positive, got {rows_per_request}")
    n_real = len(items)
    b_total = max(n_real, int(target_batch)) if target_batch is not None else n_real
    target_rows = b_total * rows_per_request

    if n_real == 0:
        if template_row is None:
            raise ValueError("template_row is required when composing an empty (IDLE-rank) batch")
        if _is_tensor(template_row):
            tail = tuple(template_row.shape[1:]) if template_row.ndim >= 2 else tuple(template_row.shape)
            return _torch.full(
                (target_rows, *tail),
                pad_fill,
                dtype=template_row.dtype,
                device=template_row.device,
            )
        row_width = len(template_row) if isinstance(template_row, (list, tuple)) else None
        if row_width is None:
            return [pad_fill] * target_rows
        return [[pad_fill] * row_width for _ in range(target_rows)]

    first = items[0]
    if _is_tensor(first):
        cat = _torch.cat([x for x in items], dim=0)
        pad_n = target_rows - int(cat.shape[0])
        if pad_n < 0:
            raise ValueError(f"composed rows ({cat.shape[0]}) exceed target_rows ({target_rows})")
        if pad_n == 0:
            return cat
        pad = _torch.full((pad_n, *cat.shape[1:]), pad_fill, dtype=cat.dtype, device=cat.device)
        return _torch.cat([cat, pad], dim=0)

    # Pure-Python list fallback: items is a list of per-request row lists (or flat scalars).
    rows = []
    is_2d = isinstance(first, (list, tuple)) and (len(first) == 0 or isinstance(first[0], (list, tuple)))
    if is_2d:
        for req in items:
            rows.extend([list(r) for r in req])
        pad_n = target_rows - len(rows)
        if pad_n < 0:
            raise ValueError(f"composed rows ({len(rows)}) exceed target_rows ({target_rows})")
        width = len(rows[0]) if rows else 0
        rows.extend([[pad_fill] * width for _ in range(pad_n)])
        return rows

    is_1d_row = isinstance(first, (list, tuple))
    if is_1d_row:
        rows = [list(r) for r in items]
        pad_n = target_rows - len(rows)
        if pad_n < 0:
            raise ValueError(f"composed rows ({len(rows)}) exceed target_rows ({target_rows})")
        width = len(rows[0]) if rows else 0
        rows.extend([[pad_fill] * width for _ in range(pad_n)])
        return rows

    rows = list(items)
    pad_n = target_rows - len(rows)
    if pad_n < 0:
        raise ValueError(f"composed rows ({len(rows)}) exceed target_rows ({target_rows})")
    rows.extend([pad_fill] * pad_n)
    return rows


def write_workload_jsonl(path: str | Path, entries: Iterable[Mapping]) -> Path:
    """Validate and write a canonical Hiker ``workload.jsonl`` file (deduplicated UUIDs)."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    seen: set[str] = set()
    lines: list[str] = []
    for idx, raw in enumerate(entries):
        if not isinstance(raw, Mapping):
            raise ValueError(f"workload entry #{idx} must be a mapping")
        uuid = str(raw.get("uuid") or "").strip()
        if not uuid:
            raise ValueError(f"workload entry #{idx} is missing a non-empty 'uuid'")
        if uuid in seen:
            raise ValueError(f"duplicate workload uuid: {uuid!r}")
        seen.add(uuid)
        entry = dict(raw)
        entry.setdefault("axes", {"case": uuid})
        entry.setdefault("inputs", {})
        entry.setdefault("tolerance", {})
        lines.append(json.dumps(entry, ensure_ascii=False))
    if not lines:
        raise ValueError("workload.jsonl must contain at least one workload entry")
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out
