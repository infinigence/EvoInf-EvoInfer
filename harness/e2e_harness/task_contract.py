"""What a frozen operator/layer task must prove before a 10-14 h cell is spent on it.

TASK.md carries the scoring method, the calibrated noise and keep rule, the baseline table
and the engine entry; AGENTS.md is the experiment's template with task slots, never a copy
from another cell.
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
SEEDS_DIR = "dataset/references/e2etool-seeds"
TASK_ROLES = ("precision", "workload", "dump", "smoke", "noise", "baseline_table")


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


def task_md_problems(text, sections):
    headings = [
        line.lstrip("#").strip().lower() for line in text.splitlines() if line.startswith("#")
    ]
    return [
        f"TASK.md has no '{name}' section (use a Markdown heading like '## {name}', not inline bold)"
        for name in sections
        if not any(name.lower() in h for h in headings)
    ]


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
            _check_cuda_graph_smoke(_json(roles["smoke"], base), tid)
        if "precision" in roles:
            _check_negative_controls(_json(roles["precision"], base), tid)
        for doc_key in ("task_md", "agents_md"):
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
    table = _json(roles["baseline_table"], base).get("per_workload", {})
    require(workloads <= set(table), f"{tid}: baseline_table misses workloads")
    for w in workloads:
        number(table[w], f"baseline time of {w}", strict=True)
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

    require(
        contract.get("agents_md") and isinstance(contract.get("agents_slots"), dict),
        f"{tid}: agents_md and agents_slots required; render AGENTS.md with `run.py render-agents`",
    )
    slots = contract["agents_slots"]
    require(slots.get("task_id") == tid, f"{tid}: agents_slots.task_id differs")
    require(slots.get("keep_threshold") == pct(keep), f"{tid}: agents keep_threshold differs")

    bench = bench_problems(slots.get("bench_command"))
    require(not bench, f"{tid}: " + "; ".join(bench))
    expected = render_agents(agents_template(cfg, stage_of(stage_key)).read_text(), slots)
    require(
        Path(_load(contract["agents_md"], base)).read_text() == expected,
        f"{tid}: AGENTS.md is not the campaign template rendered with agents_slots",
    )
