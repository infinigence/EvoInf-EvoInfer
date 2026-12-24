"""Operator blocks: the operator -> layer -> engine decomposition.

A block is one rank-local module of a decoder layer (an attention block, a MoE block, a
dense FFN) on rank 0's shard, with the collectives around it left to the framework. The
whole decoder layer, collectives included, is the `layer` stage on the full group, seeded
with the blocks' judged bests. Only blocks whose measured share of the step clears
`selection.min_e2e_share` become operator tasks; the rest are tuned inside the layer.
"""

from __future__ import annotations

import math
import re

SHARE_TOLERANCE = 0.05
BLOCK_KEY = "block:"
LAYER_KEY = "layer:"


def block_key(block_id):
    return BLOCK_KEY + block_id


def layer_key(variant_id):
    return LAYER_KEY + variant_id


def is_layer_key(key):
    return key == "layer" or (isinstance(key, str) and key.startswith(LAYER_KEY))


def normalize_blocks(cfg):
    decomposition = cfg.setdefault("decomposition", {})
    if decomposition.setdefault("strategy", "blocks") != "blocks":
        raise ValueError("decomposition.strategy must be blocks")
    hints = decomposition.setdefault("hints", [])
    if not isinstance(hints, list) or not all(isinstance(h, str) for h in hints):
        raise ValueError("decomposition.hints must be a list of discovery guidance strings")
    for layout in cfg["parallel"]:
        normalize_layer_variants(layout)
        normalize_layer_archetypes(layout)
        normalize_routes(layout)
    limit = decomposition.setdefault("max_blocks", 8)
    if type(limit) is not int or not 1 <= limit <= 32:
        raise ValueError("decomposition.max_blocks must be 1..32")
    selection = cfg.setdefault("selection", {})
    threshold = selection.setdefault("min_e2e_share", 0.05)
    if isinstance(threshold, bool) or not isinstance(threshold, (int, float)):
        raise ValueError("selection.min_e2e_share must be a number")
    if not 0 <= threshold < 1:
        raise ValueError("selection.min_e2e_share must be in [0, 1)")
    tuned = selection.setdefault("max_blocks", 4)
    if type(tuned) is not int or not 1 <= tuned <= limit:
        raise ValueError("selection.max_blocks must be 1..decomposition.max_blocks")


def normalize_layer_variants(layout):
    """Optional heterogeneous decoder layer variants (e.g., linear_mid, sparse_mid, tail_moe).

    When omitted or empty, the layout uses the single default `layer` stage (fully backward
    compatible). When declared, each variant gets its own `layer.<id>` cell, review chain, and
    frozen task contract under key `layer:<id>`.
    """
    variants = layout.setdefault("layer_variants", [])
    if not isinstance(variants, list):
        raise ValueError(f"{layout['name']}: layer_variants must be a list")
    seen = set()
    for v in variants:
        if isinstance(v, str):
            vid = v
        elif isinstance(v, dict):
            vid = v.get("id", "")
        else:
            raise ValueError(f"{layout['name']}: layer_variants entries must be strings or objects")
        if not re.fullmatch(r"[a-z0-9_]+", vid) or vid in seen or vid in ("block", "layer", "route"):
            raise ValueError(
                f"{layout['name']}: layer variant id {vid!r} must be unique, lowercase and path-safe"
            )
        seen.add(vid)


def layer_keys(layout):
    """Contract/capability keys for this layout's layer stage(s)."""
    variants = layout.get("layer_variants") or []
    if not variants:
        return ("layer",)
    return tuple(
        layer_key(v["id"] if isinstance(v, dict) else v)
        for v in variants
    )


def layer_variant_ids(layout):
    """Variant IDs for heterogeneous layouts, or () for the default single `layer` stage."""
    variants = layout.get("layer_variants") or []
    return tuple(v["id"] if isinstance(v, dict) else v for v in variants)


def normalize_layer_archetypes(layout):
    """Optional stratified layer archetype counts (e.g., index_source=8, consumer=30, local_only=2).

    When declared, capture validation enforces that offline captures cover every declared
    archetype instead of sampling 100% of one layer kind.
    """
    raw = layout.setdefault("layer_archetypes", [])
    if not isinstance(raw, list):
        raise ValueError(f"{layout['name']}: layer_archetypes must be a list")
    seen = set()
    norm = []
    for item in raw:
        if not isinstance(item, dict):
            raise ValueError(f"{layout['name']}: layer_archetypes entries must be objects")
        aid = item.get("id", "")
        if not isinstance(aid, str) or not re.fullmatch(r"[a-z0-9_-]+", aid) or aid in seen:
            raise ValueError(f"{layout['name']}: layer_archetypes id {aid!r} must be unique and path-safe")
        cnt = item.get("count")
        if type(cnt) is not int or cnt < 1:
            raise ValueError(f"{layout['name']}: layer_archetypes[{aid}].count must be a positive integer")
        seen.add(aid)
        norm.append({"id": aid, "count": cnt})
    layout["layer_archetypes"] = norm


def normalize_routes(layout):
    """Composite routes after the layer (speculative drafts, extra heads) are deployment
    facts: each layout declares its own, the harness knows only `layer` (and declared variants)."""
    routes = layout.setdefault("routes", [])
    if not isinstance(routes, list):
        raise ValueError(f"{layout['name']}: routes must be a list")
    known = {"layer", *layer_keys(layout)}
    for route in routes:
        rid = route.get("id", "")
        if not re.fullmatch(r"[a-z0-9_]+", rid) or rid in known or rid in ("block", "route"):
            raise ValueError(f"{layout['name']}: route id {rid!r} must be new, lowercase and path-safe")
        after = route.setdefault("after", ["layer"])
        if not after or not set(after) <= known:
            raise ValueError(f"route {rid}: after must name layer, a layer:<variant>, or earlier routes")
        if not isinstance(route.get("instructions"), str) or not route["instructions"].strip():
            raise ValueError(f"route {rid}: instructions must describe what the route tunes")
        known.add(rid)


def composite_names(layout):
    return (*layer_keys(layout), *(r["id"] for r in layout.get("routes", [])))


def validate_block_plan(plan, request):
    from .evidence import require

    require(isinstance(plan, dict) and plan.get("schema_version") == 1, "block_plan v1 required")
    blocks = plan.get("blocks", [])
    limit = request["config"]["decomposition"]["max_blocks"]
    require(
        0 < len(blocks) <= limit,
        f"block_plan has {len(blocks)} blocks; 1..{limit} module-level blocks expected "
        "(an attention block, a MoE block, a dense FFN), not kernel-level fragments",
    )
    ids = [b.get("id", "") for b in blocks]
    require(
        len(ids) == len(set(ids)) and all(re.fullmatch(r"[A-Za-z0-9_-]+", i) for i in ids),
        "duplicate or invalid block IDs",
    )
    world = request["parallel"]["world_size"]
    for b in blocks:
        require(
            type(b.get("supported")) is bool
            and b.get("reason")
            and b.get("source_refs")
            and b.get("operations"),
            f"block {b['id']} needs source operations and support evidence",
        )
        if not b["supported"]:
            continue
        binding = b.get("engine_binding") or {}
        require(
            binding.get("symbol") and binding.get("call"),
            f"block {b['id']} needs engine_binding {{symbol, call}}: the framework entry the "
            "operator replaces, so integrate binds it instead of a replay ABI",
        )
        require(
            type(b.get("gpus")) is int and 0 < b["gpus"] <= world,
            f"block {b['id']} has an invalid GPU requirement",
        )
        require(
            b["gpus"] == 1 or b.get("gpus_reason"),
            f"block {b['id']} asks for {b.get('gpus')} GPUs; operator blocks run on rank 0's "
            "shard with collectives left to the framework, so a wider block needs gpus_reason",
        )
        require(
            isinstance(b.get("task_ids"), list) and len(b["task_ids"]) == 1,
            f"block {b['id']} must map to exactly one task (one cell per block)",
        )
    require(any(b["supported"] for b in blocks), "no supported block to tune")
    return plan


def validate_block_shares(shares, plan):
    from .evidence import require

    supported = {b["id"] for b in plan["blocks"] if b["supported"]}
    require(isinstance(shares, dict), "baseline block_shares must map block id -> share")
    require(
        set(shares) == supported,
        "baseline block_shares must cover exactly the supported blocks: missing "
        f"{sorted(supported - set(shares))}, unknown {sorted(set(shares) - supported)}",
    )
    for bid, share in shares.items():
        require(
            not isinstance(share, bool)
            and isinstance(share, (int, float))
            and math.isfinite(share)
            and 0 <= share <= 1,
            f"block share for {bid} must be a fraction in [0, 1]",
        )
    require(
        sum(shares.values()) <= 1 + SHARE_TOLERANCE,
        f"block shares sum to {sum(shares.values()):.3f}; a step cannot exceed 100%",
    )


def select_blocks(blocks, shares, min_share, max_tuned):
    """Return {block:<id>: capability}; only the largest blocks above the threshold are tuned."""
    ranked = sorted(
        (b for b in blocks if b["supported"]),
        key=lambda b: (-shares[b["id"]], b["id"]),
    )
    eligible = [b["id"] for b in ranked if shares[b["id"]] >= min_share]
    tuned = set(eligible[:max_tuned])
    caps = {}
    for b in blocks:
        cap = {**b}
        if b["supported"]:
            share = shares[b["id"]]
            cap["e2e_share"] = share
            if b["id"] not in tuned:
                cap["supported"] = False
                cap["reason"] = (
                    f"e2e share {share:.2%} below selection threshold {min_share:.0%}; "
                    "tuned inside the layer stage"
                    if share < min_share
                    else f"e2e share {share:.2%} outside the top {max_tuned} blocks"
                )
        caps[block_key(b["id"])] = cap
    return caps


def tuning_capabilities(discovered, cfg, baseline=None):
    """Composite capabilities plus, once the baseline has passed, one entry per block."""
    caps = dict(discovered["capabilities"])
    if baseline is not None:
        selection = cfg["selection"]
        caps.update(
            select_blocks(
                discovered["block_plan"]["blocks"],
                baseline["block_shares"],
                selection["min_e2e_share"],
                selection["max_blocks"],
            )
        )
    return caps


def amdahl_expected_e2e_speedup(block_shares, block_speedups):
    """Estimate theoretical end-to-end speedup from rank-local block wins via Amdahl's Law.

    ``expected_e2e_speedup = 1 / (1 - sum_i share_i * max(0, 1 - 1 / speedup_i))``.
    Also reports per-block E2E contribution and the dominant remaining bottleneck.
    """
    saved_share = 0.0
    per_block = {}
    dominant = None
    dominant_rem = -1.0
    for bid, raw_share in sorted((block_shares or {}).items()):
        if not isinstance(raw_share, (int, float)) or isinstance(raw_share, bool) or raw_share <= 0:
            continue
        share = float(raw_share)
        raw_sp = (block_speedups or {}).get(bid)
        sp = (
            float(raw_sp)
            if isinstance(raw_sp, (int, float)) and not isinstance(raw_sp, bool) and raw_sp > 0
            else 1.0
        )
        saved = share * max(0.0, 1.0 - (1.0 / sp)) if sp > 1.0 else 0.0
        rem = share / max(sp, 1.0)
        saved_share += saved
        per_block[bid] = {
            "share": round(share, 6),
            "speedup": round(sp, 6),
            "saved_share": round(saved, 6),
            "remaining_share": round(rem, 6),
            "e2e_gain_pct": round(saved * 100.0, 3),
        }
        if rem > dominant_rem:
            dominant_rem = rem
            dominant = bid
    expected = 1.0 / max(1e-6, 1.0 - min(0.999999, saved_share))
    return {
        "expected_e2e_speedup": round(expected, 6),
        "saved_share": round(saved_share, 6),
        "per_block": per_block,
        "dominant_bottleneck": dominant,
    }


def frozen_task_ids(caps, captured, key):
    """Task IDs a tuning request must match.

    Discover may declare per-case task IDs while capture freezes one task per stage; accept
    the capture set whenever it is a non-empty subset of the discovered set.
    """
    discover_ids = set(caps[key]["task_ids"])
    contracts = (captured or {}).get("task_contracts", {}).get(key, [])
    frozen = {c["task_id"] for c in contracts}
    if frozen and frozen <= discover_ids:
        return frozen
    return discover_ids
