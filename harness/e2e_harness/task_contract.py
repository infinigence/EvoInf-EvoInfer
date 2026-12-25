"""What a frozen operator/layer task must prove before a 10-14 h cell is spent on it.

Three-document cell architecture:
  * ``TASK.md``       — frozen operator/layer contract (scoring, keep rule, baseline table,
                        workloads, correctness gate, engine binding; hardware-agnostic).
  * ``DEVICE.md``     — static site/hardware & profiling handbook configured in ``cell.device_doc``
                        (container runtime, GPU lease / ``hiker gpu-run``, NCU/IKET/nsys recipes).
  * ``ADDITIONAL.md`` — task-level & dynamic tuning guidance (``profile_focus``, ``attempt_topics``,
                        user hints from ``cell.additional_doc``, and controller-appended blocks such
                        as layer seed inheritance and stage review feedback).

Legacy ``cell.agents_template`` / ``AGENTS.md`` configurations remain fully supported.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

AGENT_SLOTS = (
    "task_id",
    "environment",
    "mounts",
    "gpu_lease",
    "bench_command",
    "profile_focus",
    "attempt_topics",
    "keep_threshold",
    "network",
    "workload_provenance",
)
ADDITIONAL_SLOTS = (
    "task_id",
    "profile_focus",
    "attempt_topics",
    "workload_provenance",
    "keep_threshold",
    "bench_command",
)
DEFAULT_DEVICE_SECTIONS = ("Environment", "GPU", "Profiling")
SEEDS_DIR = "dataset/references/e2etool-seeds"
TASK_ROLES = ("precision", "workload", "dump", "smoke", "noise", "baseline_table")
GENERIC_NCCL_KERNEL_RE = re.compile(r"\bnccl(?:Dev)?Kernel_", re.IGNORECASE)
CUSTOM_COLLECTIVE_KERNEL_RE = re.compile(
    r"(?:k3_ar|all_reduce_low_sm|all_reduce_push|push_plane|multimem|mnnvl|"
    r"custom_ar|custom_all_?reduce|decode_cp_a2a|nvshmem|symm_mem|mscclpp|"
    r"triton_.*all_?reduce|flashinfer.*(?:alltoall|all_?reduce|a2a))",
    re.IGNORECASE,
)


def pct(fraction):
    return f"{round(fraction * 100, 3):g}%"


def render_agents(template, slots):
    missing = set(AGENT_SLOTS) - set(slots)
    unknown = set(slots) - set(AGENT_SLOTS)
    if missing or unknown:
        raise ValueError(f"AGENTS.md slots: missing {sorted(missing)}, unknown {sorted(unknown)}")
    for name, value in slots.items():
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"AGENTS.md slot {name} must be non-empty text")
    text = template
    for name in AGENT_SLOTS:
        text = text.replace("{{" + name + "}}", slots[name].strip())
    left = re.findall(r"\{\{[a-z_]+\}\}", text)
    if left:
        raise ValueError(f"AGENTS.md template has unfilled slots {sorted(set(left))}")
    return text


def stage_of(stage_key):
    """block:<id> -> block; layer / layer:<id> -> layer; a declared route id -> route."""
    if stage_key.startswith("block:"):
        return "block"
    return "layer" if (stage_key == "layer" or stage_key.startswith("layer:")) else "route"


def agents_template(cfg, stage="layer"):
    """The experiment's template for this cell stage: one path, or {block, layer, route, default}."""
    value = (cfg.get("cell") or {}).get("agents_template")
    if isinstance(value, dict):
        value = value.get(stage) or value.get("default")
    if not value:
        raise ValueError(f"cell.agents_template has no template for {stage} cells")
    return Path(value)


def device_doc(cfg, stage="layer"):
    """Return the configured static DEVICE.md path for this stage, or None if not configured."""
    value = (cfg.get("cell") or {}).get("device_doc")
    if isinstance(value, dict):
        value = value.get(stage) or value.get("default")
    return Path(value) if value else None


def additional_docs(cfg, stage_key="layer"):
    """Return ordered unique static ADDITIONAL.md paths matching ``stage_key`` (e.g. ``block:moe``)."""
    value = (cfg.get("cell") or {}).get("additional_doc")
    if not value:
        return []
    if isinstance(value, str):
        return [Path(value)]
    if not isinstance(value, dict):
        return []
    stage = stage_of(stage_key)
    ordered = []
    seen = set()
    for key in ("default", stage, stage_key):
        raw = value.get(key)
        if not raw:
            continue
        p = Path(raw)
        norm = str(p)
        if norm not in seen:
            seen.add(norm)
            ordered.append(p)
    return ordered


def render_additional_md(
    task_id,
    *,
    profile_focus="",
    attempt_topics="",
    workload_provenance="",
    keep_threshold="",
    bench_command="",
    notes="",
):
    """Render a clean task-level ADDITIONAL.md from structured task metadata."""
    lines = [f"# Additional Tuning Guidance — {task_id}", ""]
    if profile_focus:
        lines.extend(["## Profiling Focus", "", str(profile_focus).strip(), ""])
    if attempt_topics:
        lines.extend(["## Attempt Topics", "", str(attempt_topics).strip(), ""])
    if workload_provenance:
        lines.extend(["## Workload Provenance", "", str(workload_provenance).strip(), ""])
    if keep_threshold or bench_command:
        lines.append("## Quick Reference")
        lines.append("")
        if keep_threshold:
            lines.append(f"- Keep threshold: `{keep_threshold}`")
        if bench_command:
            lines.append(f"- Reference benchmark command: `{bench_command}`")
        lines.append("")
    if notes:
        lines.extend(["## Additional Notes", "", str(notes).strip(), ""])
    return "\n".join(lines).rstrip() + "\n"


def parse_attempt_topics(text):
    """Extract ``[(topic_id, description), ...]`` from ADDITIONAL.md or a comma/bullet list.

    Supports:
      * Markdown table rows under ``## Attempt Topics`` (``| `topic` | description |``)
      * Bullet lines (``- `topic`: description`` or ``- topic — description``)
      * Inline comma-separated topic lists (``front-gemm, routing, quant``)
    """
    if not text or not text.strip():
        return []
    lines = text.splitlines()
    section_lines = []
    in_section = False
    for line in lines:
        stripped = line.strip()
        if stripped.startswith("#"):
            heading = stripped.lstrip("#").strip().lower()
            if "attempt" in heading and "topic" in heading:
                in_section = True
                continue
            if in_section:
                break
        elif in_section:
            section_lines.append(line)
    target = section_lines if section_lines else lines

    topics = []
    seen = set()

    def _add(raw_id, desc=""):
        slug = re.sub(r"[^a-z0-9_-]+", "-", raw_id.strip().lower()).strip("-_")
        if not slug or slug in ("topic", "file", "focus", "e-g") or slug in seen:
            return
        seen.add(slug)
        topics.append((slug, desc.strip() or raw_id.strip()))

    for line in target:
        s = line.strip()
        if not s or s.startswith("<!--"):
            continue
        # Markdown table row: | `topic` | focus | or | `topic` | `topics/x.md` | focus |
        if s.startswith("|") and s.endswith("|"):
            cells = [c.strip().strip("`") for c in s.strip("|").split("|")]
            if not cells or all(set(c) <= {"-", ":"} for c in cells):
                continue
            if cells[0].lower() in ("topic", "id", "name"):
                continue
            desc = cells[-1] if len(cells) >= 2 else cells[0]
            _add(cells[0], desc)
            continue
        # Bullet line: - `topic`: description  OR  - topic: description
        m = re.match(r"^[-*+]\s+`?([A-Za-z0-9_.-]+)`?\s*(?:[:—–-]\s*(.*))?$", s)
        if m:
            _add(m.group(1), m.group(2) or m.group(1))
            continue
        # Inline "Suggested attempt topics: a, b, c" or plain comma-separated line inside Attempt Topics
        if in_section or "attempt_topics" in s.lower() or "suggested topics" in s.lower():
            payload = s.split(":", 1)[1] if ":" in s else s
            payload = re.sub(r"^\s*e\.g\.?\s*", "", payload, flags=re.IGNORECASE)
            if "," in payload:
                for part in payload.split(","):
                    clean = part.strip().strip("`").strip(".")
                    if clean:
                        _add(clean, clean)
    return topics


def doc_section_problems(text, sections, filename="TASK.md"):
    headings = [
        line.lstrip("#").strip().lower() for line in text.splitlines() if line.startswith("#")
    ]
    return [
        f"{filename} has no '{name}' section (use a Markdown heading like '## {name}', not inline bold)"
        for name in sections
        if not any(name.lower() in h for h in headings)
    ]


def task_md_problems(text, sections):
    return doc_section_problems(text, sections, filename="TASK.md")


BENCH_CALL = re.compile(r"([\w./-]+\.py)\s+--task\s+([A-Za-z0-9_.-]+)")
BENCH_CD = re.compile(r"\bcd\s+([^\s&;\"']+)")
BENCH_CHOICES = re.compile(r"choices\s*=\s*\[([^\]]*)\]")
QUOTED = re.compile(r"[\"']([^\"']+)[\"']")


def bench_problems(command):
    """The bench a task names must implement the task it names.

    This round's task authoring advertised `bench.py --task layer` for a tool whose --task
    choices were only the four block names. The layer cell learned that after it had started,
    on the round's clock, and had to find the serve-level harness itself. Read the tool the
    contract points at and compare its choices.
    """
    problems = []
    roots = [Path(r) for r in BENCH_CD.findall(command or "")]
    for script, task in BENCH_CALL.findall(command or ""):
        tool = next((r / script for r in roots if (r / script).is_file()), None)
        if tool is None:
            continue
        match = BENCH_CHOICES.search(tool.read_text(errors="replace"))
        if match is None:
            continue
        available = QUOTED.findall(match.group(1))
        if task not in available:
            problems.append(
                f"bench_command names --task {task}, which {tool.name} does not implement "
                f"(it has {', '.join(sorted(available))})"
            )
    return list(dict.fromkeys(problems))


def _load(item, base):
    from .evidence import artifact_path

    return artifact_path(item, base)


def _json(item, base):
    return json.loads(Path(_load(item, base)).read_text())


def _check_cuda_graph_smoke(smoke, tid):
    """Reject eager-fallback baselines: all operator and layer tasks must benchmark under CUDA Graph."""
    if not isinstance(smoke, dict):
        return
    if smoke.get("cuda_graph") is False:
        raise ValueError(
            f"{tid}: smoke ran with cuda_graph=False; every operator/layer task MUST use CUDA Graph "
            "as baseline (move metadata planning, page-map compaction, and KV pool setup outside the "
            "graph into setup()/build())"
        )
    per = smoke.get("per_workload")
    if isinstance(per, dict):
        eager_w = [w for w, row in per.items() if isinstance(row, dict) and row.get("cuda_graph") is False]
        if eager_w:
            raise ValueError(
                f"{tid}: workloads {eager_w[:5]} ran with cuda_graph=False; eager baseline fallback is forbidden"
            )


def _extract_kernel_names(entries):
    names = []
    if not isinstance(entries, (list, tuple)):
        return names
    for entry in entries:
        if isinstance(entry, str) and entry.strip():
            names.append(entry.strip())
        elif isinstance(entry, dict) and entry.get("name"):
            names.append(str(entry["name"]).strip())
    return names


def _collect_live_kernel_strings(doc):
    """Extract live CUDA/collective kernel names from a baseline result or share_evidence JSON."""
    names = []
    if not isinstance(doc, dict):
        return names
    for k, v in doc.items():
        kl = str(k).lower()
        if any(tok in kl for tok in ("top_kernel", "collective_kernel", "live_collective")):
            if isinstance(v, list):
                names.extend(_extract_kernel_names(v))
            elif isinstance(v, dict):
                for sub_k, sub_v in v.items():
                    if isinstance(sub_v, list):
                        names.extend(_extract_kernel_names(sub_v))
                    elif isinstance(sub_k, str) and sub_k.strip():
                        names.append(sub_k.strip())
            elif isinstance(v, str) and v.strip():
                names.append(v.strip())
        elif kl == "collective_backend" and isinstance(v, str) and v.strip():
            names.append(v.strip())
        elif "collective_sub_breakdown" in kl and isinstance(v, dict):
            for sub_k in v.keys():
                if isinstance(sub_k, str) and sub_k.strip():
                    names.append(sub_k.strip())
    return names


def _baseline_live_collective_info(request):
    """Inspect passed baseline dependencies (best-effort) for live serving collective kernels."""
    names = []
    deps = (request or {}).get("dependencies") or {}
    for job_id, row in deps.items():
        if not isinstance(row, dict):
            continue
        if not (str(job_id).endswith(".baseline") or row.get("stage") == "baseline"):
            continue
        res_path = row.get("result_path")
        if not res_path:
            continue
        try:
            res_p = Path(res_path)
            if not res_p.is_file():
                continue
            res_doc = json.loads(res_p.read_text())
        except Exception:
            continue
        names.extend(_collect_live_kernel_strings(res_doc))
        se = res_doc.get("share_evidence")
        se_path = se.get("path") if isinstance(se, dict) else (se if isinstance(se, str) else None)
        if se_path:
            try:
                sp = Path(se_path)
                if sp.is_file():
                    names.extend(_collect_live_kernel_strings(json.loads(sp.read_text())))
            except Exception:
                pass
    live_nccl = [n for n in names if GENERIC_NCCL_KERNEL_RE.search(n)]
    live_custom = [n for n in names if CUSTOM_COLLECTIVE_KERNEL_RE.search(n)]
    return {
        "live_kernels": names,
        "live_nccl": live_nccl,
        "live_custom": live_custom,
        "live_has_nccl": bool(live_nccl),
        "live_has_custom_collective": bool(live_custom),
    }


def _check_smoke_kernels(smoke, tid, gates):
    """Reject silent reference fallbacks (e.g. quantized op silently falling back to Triton BF16)."""
    if not isinstance(smoke, dict):
        return
    names = _extract_kernel_names(smoke.get("top_kernels"))
    if not names:
        return

    forbidden = list(gates.get("forbidden_reference_kernels") or []) + list(smoke.get("forbidden_kernels") or [])
    for pat in forbidden:
        rx = re.compile(pat, re.IGNORECASE)
        hits = [n for n in names if rx.search(n)]
        if hits:
            raise ValueError(
                f"{tid}: reference smoke top_kernels matched forbidden fallback pattern {pat!r}: {hits[:3]}; "
                "fix reference.py so it executes the serving engine's real production kernel path"
            )

    required = list(smoke.get("required_kernels") or [])
    if required:
        matched_any = any(
            re.search(pat, n, re.IGNORECASE) for pat in required for n in names
        )
        if not matched_any:
            raise ValueError(
                f"{tid}: reference smoke top_kernels {names[:5]} matched none of required_kernels {required}; "
                "reference.py may have silently fallen back to a non-production path"
            )


def _check_collective_fidelity(smoke, contract, stage_key, request, gates, *, flexible=False):
    """Prevent multi-GPU layer/route reference.py from downgrading custom serving collectives to generic NCCL.

    If live serving runs fast custom/MNNVL/multimem collectives (e.g. k3_ar_fusion, all_reduce_low_sm,
    decode_cp_a2a_alltoall) while offline reference.py uses generic `dist.all_reduce` / `dist.all_to_all_single`
    (`ncclDevKernel_*`), the offline layer baseline is artificially inflated and tuning/integration can
    ship slow NCCL collectives into production serving.
    """
    if not isinstance(smoke, dict):
        return
    gpus = contract.get("gpus")
    if gpus is None:
        gpus = smoke.get("world_size")
    if gpus is None:
        cap = (request or {}).get("capabilities", {}).get(stage_key, {})
        gpus = cap.get("gpus")
    try:
        gpus_int = int(gpus) if gpus is not None else 1
    except (TypeError, ValueError):
        gpus_int = 1
    if gpus_int <= 1:
        return

    names = _extract_kernel_names(smoke.get("top_kernels"))
    simulated = bool((request or {}).get("simulate")) or bool(smoke.get("simulated"))
    if (
        not flexible
        and not simulated
        and gates.get("require_multi_gpu_smoke_kernels", True)
        and not names
    ):
        raise ValueError(
            f"{tid if (tid := contract.get('task_id', stage_key)) else stage_key}: "
            f"multi-GPU task (gpus={gpus_int}) requires non-empty smoke.top_kernels from "
            "`eval.py --profile-smoke` to prove real production compute and collective kernels ran "
            "(no silent generic NCCL or eager fallback)"
        )

    if not gates.get("require_collective_parity", True) or not names:
        return

    tid = contract.get("task_id", stage_key)
    nccl_hits = [n for n in names if GENERIC_NCCL_KERNEL_RE.search(n)]
    if not nccl_hits:
        return

    # Collect live serving collective signals from smoke metadata and r0.baseline evidence.
    live_info = _baseline_live_collective_info(request)
    smoke_live = _extract_kernel_names(smoke.get("live_collective_kernels"))
    backend_hint = str(smoke.get("collective_backend") or "").strip()
    if backend_hint:
        smoke_live.append(backend_hint)
    smoke_live_nccl = [n for n in smoke_live if GENERIC_NCCL_KERNEL_RE.search(n)]
    smoke_live_custom = [n for n in smoke_live if CUSTOM_COLLECTIVE_KERNEL_RE.search(n)]

    live_has_nccl = live_info["live_has_nccl"] or bool(smoke_live_nccl)
    live_custom = live_info["live_custom"] + smoke_live_custom
    live_has_custom = bool(live_custom)

    if live_has_custom and not live_has_nccl:
        raise ValueError(
            f"{tid}: multi-GPU reference smoke.top_kernels executed generic NCCL kernel(s) {nccl_hits[:3]}, "
            f"contradicting live serving custom collective(s) {live_custom[:3]} (with no live NCCL observed). "
            "Wire the serving engine's real production collective path (e.g. k3_ar_fusion / custom_all_reduce / "
            "MNNVL A2A) into reference.py instead of substituting `dist.all_reduce` / `dist.all_to_all_single`."
        )

    if not live_has_nccl:
        justified = (
            smoke.get("nccl_expected_in_serving") is True
            and isinstance(smoke.get("collective_parity_note"), str)
            and bool(smoke["collective_parity_note"].strip())
        )
        if not justified:
            raise ValueError(
                f"{tid}: multi-GPU reference smoke.top_kernels executed generic NCCL kernel(s) {nccl_hits[:3]} "
                "without live serving NCCL confirmation. Multi-GPU `layer`/`route` reference.py MUST reuse "
                "the serving engine's actual production collectives (never substitute `dist.all_reduce` / "
                "`dist.all_to_all_single` when live serving uses custom/MNNVL/multimem collectives). "
                "If live serving genuinely runs generic NCCL for this collective, record live NCCL kernels "
                "in r0.baseline share_evidence or set `smoke.nccl_expected_in_serving=true` with a non-empty "
                "`smoke.collective_parity_note`."
            )


def _to_ms(value: float, unit: str) -> float:
    u = str(unit or "ms").strip().lower()
    if u in ("us", "usec", "microsecond", "microseconds"):
        return value / 1000.0
    if u in ("s", "sec", "second", "seconds"):
        return value * 1000.0
    return value


def _check_baseline_latency_parity(table_doc, workloads, tid, gates):
    """When ``baseline_table.serving_profile_ms`` is provided, verify offline baseline latency is
    within ``gates.baseline_parity_bounds`` (default [0.5, 2.0]) of the live serving profile."""
    if not isinstance(table_doc, dict):
        return
    serving_ms = table_doc.get("serving_profile_ms")
    if serving_ms is None:
        return
    if isinstance(serving_ms, bool) or not isinstance(serving_ms, (int, float)) or serving_ms <= 0:
        raise ValueError(f"{tid}: baseline_table.serving_profile_ms must be a positive number")
    per = table_doc.get("per_workload") or {}
    unit = table_doc.get("unit", "ms")
    vals = sorted(_to_ms(float(per[w]), unit) for w in workloads if w in per)
    if not vals:
        return
    median_ms = vals[len(vals) // 2]
    ratio = median_ms / float(serving_ms)
    low, high = gates.get("baseline_parity_bounds") or [0.5, 2.0]
    if ratio < float(low) or ratio > float(high):
        justification = str(table_doc.get("parity_justification") or "").strip()
        if justification and not gates.get("strict_baseline_parity", True):
            return
        raise ValueError(
            f"{tid}: offline baseline median {median_ms:.4f} ms diverges from serving_profile_ms "
            f"{float(serving_ms):.4f} ms (ratio={ratio:.2f}x outside [{low}, {high}]); "
            "check for silent fallback or extra per-call overhead in reference.py"
        )


def _check_negative_controls(precision, tid):
    from .evidence import require

    controls = precision.get("negative_controls")
    if controls is None:
        return
    if isinstance(controls, dict):
        items = [(k, v) for k, v in controls.items()]
    elif isinstance(controls, list):
        items = [(c.get("name", f"#{i}"), c.get("caught")) for i, c in enumerate(controls) if isinstance(c, dict)]
    else:
        raise ValueError(f"{tid}: precision.negative_controls must be a dict or list of {{name, caught}}")
    require(bool(items), f"{tid}: precision.negative_controls must not be empty when provided")
    missed = [name for name, caught in items if caught is not True]
    require(
        not missed,
        f"{tid}: precision gate failed to catch injected negative-control bug(s): {missed}; "
        "tighten the gate or fix reference calibration before freezing the task",
    )


def validate_task_contract(contract, stage_key, request, base):
    from .evidence import number, require

    cfg = request["config"]
    tid = contract["task_id"]
    flexible = (cfg.get("gates") or {}).get("contract_mode", "strict") == "flexible"
    roles = contract.get("recipe_evidence", {})
    workloads = set(contract["workload_ids"])
    if flexible:
        # Flexible mode keeps only the load-bearing trust boundary: if smoke or precision
        # negative-control evidence is supplied, every workload must pass smoke and every
        # declared injected bug must be caught by the frozen gate.
        if "smoke" in roles:
            smoke = _json(roles["smoke"], base)
            require(
                smoke.get("passed") is True and workloads <= set(smoke.get("workloads", [])),
                f"{tid}: smoke must show the frozen evaluator passing an identity candidate on every workload",
            )
        if "smoke" in roles:
            smoke_data = _json(roles["smoke"], base)
            _check_cuda_graph_smoke(smoke_data, tid)
            _check_smoke_kernels(smoke_data, tid, cfg.get("gates") or {})
            _check_collective_fidelity(
                smoke_data, contract, stage_key, request, cfg.get("gates") or {}, flexible=True
            )
        if "baseline_table" in roles:
            _check_baseline_latency_parity(_json(roles["baseline_table"], base), workloads, tid, cfg.get("gates") or {})
        if "precision" in roles:
            _check_negative_controls(_json(roles["precision"], base), tid)
        for doc_key in ("task_md", "device_md", "additional_md", "agents_md"):
            if contract.get(doc_key):
                _load(contract[doc_key], base)
        return

    for role in TASK_ROLES:
        require(role in roles, f"{tid}: task missing {role} construction evidence")
        _load(roles[role], base)

    smoke = _json(roles["smoke"], base)
    require(
        smoke.get("passed") is True and workloads <= set(smoke.get("workloads", [])),
        f"{tid}: smoke must show the frozen evaluator passing an identity candidate on every "
        "workload; a task the harness cannot run unchanged is not frozen",
    )
    _check_cuda_graph_smoke(smoke, tid)
    _check_smoke_kernels(smoke, tid, cfg.get("gates") or {})
    _check_collective_fidelity(
        smoke, contract, stage_key, request, cfg.get("gates") or {}, flexible=False
    )
    noise = _json(roles["noise"], base)
    per = noise.get("per_workload", {})
    require(
        isinstance(noise.get("runs"), int) and noise["runs"] >= 2 and workloads <= set(per),
        f"{tid}: noise needs >= 2 baseline-as-candidate runs covering every workload",
    )
    spread = sorted(number(per[w], "noise") for w in workloads)
    p90 = spread[min(len(spread) - 1, int(0.9 * len(spread)))]
    keep = number(noise.get("keep_threshold"), "keep_threshold", strict=True)
    require(
        keep >= p90,
        f"{tid}: keep_threshold {pct(keep)} is inside the measured p90 noise {pct(p90)}",
    )
    table_doc = _json(roles["baseline_table"], base)
    table = table_doc.get("per_workload", {})
    require(workloads <= set(table), f"{tid}: baseline_table misses workloads")
    for w in workloads:
        number(table[w], f"baseline time of {w}", strict=True)
    _check_baseline_latency_parity(table_doc, workloads, tid, cfg.get("gates") or {})
    precision = _json(roles["precision"], base)
    require(
        precision.get("tolerance") and precision.get("engine_reference"),
        f"{tid}: precision must record the tolerance and how it was calibrated against the "
        "engine's own output",
    )
    _check_negative_controls(precision, tid)

    require(contract.get("task_md"), f"{tid}: task_md {{path,sha256}} required")
    text = Path(_load(contract["task_md"], base)).read_text()
    sections = (cfg.get("cell") or {}).get("preflight", {}).get("task_sections", [])
    problems = task_md_problems(text, sections)
    problems += [f"TASK.md does not list workload {w}" for w in sorted(workloads) if w not in text]
    if pct(keep) not in text:
        problems.append(f"TASK.md does not state the keep threshold {pct(keep)}")
    cap = request["capabilities"].get(stage_key, {})
    symbol = (cap.get("engine_binding") or {}).get("symbol")
    if symbol:
        require(
            contract.get("engine_binding") == symbol,
            f"{tid}: engine_binding must be the discovered entry {symbol}",
        )
        if symbol not in text:
            problems.append(f"TASK.md does not name the engine entry {symbol}")
    if (stage_key == "layer" or stage_key.startswith("layer:")) and SEEDS_DIR not in text:
        problems.append(f"TASK.md must point the layer at its operator seeds in repo/{SEEDS_DIR}")
    require(not problems, f"{tid}: " + "; ".join(problems))

    stage = stage_of(stage_key)
    cell_cfg = cfg.get("cell") or {}
    dev_path = device_doc(cfg, stage)
    has_legacy_template = bool(cell_cfg.get("agents_template"))

    if dev_path is not None:
        require(dev_path.is_file(), f"{tid}: configured cell.device_doc does not exist: {dev_path}")
        dev_text = dev_path.read_text()
        require(bool(dev_text.strip()), f"{tid}: configured cell.device_doc is empty: {dev_path}")
        dev_sections = (cell_cfg.get("preflight") or {}).get(
            "required_device_sections", list(DEFAULT_DEVICE_SECTIONS)
        )
        dev_problems = doc_section_problems(dev_text, dev_sections, filename="DEVICE.md")
        require(not dev_problems, f"{tid}: " + "; ".join(dev_problems))

        has_additional = bool(contract.get("additional_md")) or isinstance(
            contract.get("additional_slots"), dict
        )
        has_legacy_agents = bool(contract.get("agents_md")) and isinstance(
            contract.get("agents_slots"), dict
        )
        require(
            has_additional or has_legacy_agents,
            f"{tid}: additional_md {{path,sha256}} or additional_slots required when cell.device_doc is configured",
        )
        if contract.get("additional_md"):
            add_text = Path(_load(contract["additional_md"], base)).read_text()
            require(bool(add_text.strip()), f"{tid}: additional_md is empty")
        if isinstance(contract.get("additional_slots"), dict):
            aslots = contract["additional_slots"]
            if aslots.get("task_id") is not None:
                require(aslots.get("task_id") == tid, f"{tid}: additional_slots.task_id differs")
            if aslots.get("keep_threshold") is not None:
                require(
                    aslots.get("keep_threshold") == pct(keep),
                    f"{tid}: additional_slots.keep_threshold differs",
                )
            for req_key in ("profile_focus", "attempt_topics"):
                val = aslots.get(req_key)
                require(
                    isinstance(val, str) and bool(val.strip()),
                    f"{tid}: additional_slots.{req_key} must be non-empty text",
                )
            bench = bench_problems(aslots.get("bench_command"))
            require(not bench, f"{tid}: " + "; ".join(bench))
        if has_legacy_template and contract.get("agents_md"):
            require(
                isinstance(contract.get("agents_slots"), dict),
                f"{tid}: agents_slots required alongside agents_md",
            )
            slots = contract["agents_slots"]
            require(slots.get("task_id") == tid, f"{tid}: agents_slots.task_id differs")
            require(slots.get("keep_threshold") == pct(keep), f"{tid}: agents keep_threshold differs")
            bench = bench_problems(slots.get("bench_command"))
            require(not bench, f"{tid}: " + "; ".join(bench))
            expected = render_agents(agents_template(cfg, stage).read_text(), slots)
            require(
                Path(_load(contract["agents_md"], base)).read_text() == expected,
                f"{tid}: AGENTS.md is not the campaign template rendered with agents_slots",
            )
        return

    require(
        contract.get("agents_md") and isinstance(contract.get("agents_slots"), dict),
        f"{tid}: agents_md and agents_slots required; render AGENTS.md with `run.py render-agents`",
    )
    slots = contract["agents_slots"]
    require(slots.get("task_id") == tid, f"{tid}: agents_slots.task_id differs")
    require(slots.get("keep_threshold") == pct(keep), f"{tid}: agents keep_threshold differs")

    bench = bench_problems(slots.get("bench_command"))
    require(not bench, f"{tid}: " + "; ".join(bench))
    expected = render_agents(agents_template(cfg, stage).read_text(), slots)
    require(
        Path(_load(contract["agents_md"], base)).read_text() == expected,
        f"{tid}: AGENTS.md is not the campaign template rendered with agents_slots",
    )
