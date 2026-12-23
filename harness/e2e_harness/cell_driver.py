"""Cell policy: preflight of agent-facing files and the cell.driver settings.

Stdlib only, so an optimizer's launcher can import it from the optimizer's Python.
"""

from __future__ import annotations

import re
from pathlib import Path

from .task_contract import DEFAULT_DEVICE_SECTIONS, SEEDS_DIR, doc_section_problems, task_md_problems

DEFAULT_TASK_SECTIONS = [
    "Objective",
    "Scoring",
    "Start",
    "Contract",
    "Rules",
    "Correctness",
    "Workloads",
    "Engine",
]
# Supervisor mechanics only; what a cell is comes from the experiment's cell.driver.
DRIVER_DEFAULTS = {
    "min_free_gb": 60,
    "fast_rounds": 5,
    "fast_window_s": 1800,
    "probe_every_s": 900,
    "setup_seconds": 3600,
    "idle_exit_s": 300,
    "fast_crash_s": 300,
    "max_fast_crashes": 3,
    "finish_on": "deadline",
    "seeds_dir": SEEDS_DIR,
    "decision_file": "notes/stop_decision.json",
    "min_hours": 0.0,
    "max_hours": None,
    "extend_step_hours": 2.0,
    "plateau_minutes": 0.0,
    "momentum_minutes": 30.0,
}
CELL_STAGES = ("block", "layer", "route")
# Stages that only measure or decide without editing model code. The controller freezes the
# model snapshot for these, so the prompt must not invite writing evidence into it.
BENCHMARK_STAGES = ("round", "e2e", "e2e_full", "baseline", "reprofile", "decide", "review")
STRING_KEYS = (
    "agent_dir",
    "seeds_dir",
    "visible_root",
    "done_marker",
    "decision_file",
    "rounds_glob",
    "prune_glob",
    "driver_pattern",
    "agent_cli_pattern",
    "capture_instructions",
)


def normalize_cell(cfg, root, result_kinds):
    cell = cfg.setdefault("cell", {})
    preflight = cell.setdefault("preflight", {})
    preflight.setdefault("task_sections", list(DEFAULT_TASK_SECTIONS))
    preflight.setdefault("required_device_sections", list(DEFAULT_DEVICE_SECTIONS))
    preflight.setdefault("forbidden_patterns", [])
    preflight.setdefault("required_skills", [])
    for key in ("task_sections", "required_device_sections", "forbidden_patterns", "required_skills"):
        value = preflight[key]
        if not isinstance(value, list) or not all(isinstance(v, str) and v for v in value):
            raise ValueError(f"cell.preflight.{key} must be a list of non-empty strings")
    for pattern in preflight["forbidden_patterns"]:
        re.compile(pattern)
    cell_skills = {item["id"] for item in (cfg.get("skills") or {}).get("cell", [])}
    missing = sorted(set(preflight["required_skills"]) - cell_skills)
    if missing:
        raise ValueError(
            f"cell.preflight.required_skills {missing} are not configured in skills.cell; "
            "every tuning cell must receive them"
        )
    dev_doc = cell.get("device_doc")
    if isinstance(dev_doc, dict):
        if not dev_doc or not set(dev_doc) <= {*CELL_STAGES, "default"}:
            raise ValueError("cell.device_doc maps block/layer/route/default to DEVICE.md files")
        cell["device_doc"] = {
            k: str(_existing(root, v, f"cell.device_doc.{k}")) for k, v in dev_doc.items()
        }
    elif dev_doc:
        cell["device_doc"] = str(_existing(root, dev_doc, "cell.device_doc"))

    add_doc = cell.get("additional_doc")
    if isinstance(add_doc, dict):
        for k in add_doc:
            valid_key = (
                k in (*CELL_STAGES, "default")
                or k.startswith(("block:", "layer:", "route:"))
            )
            if not valid_key:
                raise ValueError(
                    "cell.additional_doc keys must be default, block/layer/route, or block:<id>/layer:<id>/route:<id>"
                )
        cell["additional_doc"] = {
            k: str(_existing(root, v, f"cell.additional_doc.{k}")) for k, v in add_doc.items()
        }
    elif add_doc:
        cell["additional_doc"] = str(_existing(root, add_doc, "cell.additional_doc"))

    template = cell.get("agents_template")
    if isinstance(template, dict):
        if not template or not set(template) <= {*CELL_STAGES, "default"}:
            raise ValueError("cell.agents_template maps block/layer/route/default to template files")
        cell["agents_template"] = {
            k: str(_existing(root, v, f"cell.agents_template.{k}")) for k, v in template.items()
        }
    elif template:
        cell["agents_template"] = str(_existing(root, template, "cell.agents_template"))
    if not cell.get("device_doc") and not cell.get("agents_template") and cfg.get("workflow", "staged") != "autonomous":
        raise ValueError(
            "cell.device_doc or cell.agents_template is required: provide a static DEVICE.md "
            "(GPU runner, profilers, mounts, network) or a legacy AGENTS.md template"
        )
    links = cell.get("skill_links", [])
    if not isinstance(links, list) or not all(
        isinstance(v, str) and v and not Path(v).is_absolute() and ".." not in Path(v).parts
        for v in links
    ):
        raise ValueError("cell.skill_links lists cell-relative directories to link each skill into")
    driver = cell.get("driver")
    if driver is None:
        return
    overrides = driver.get("stages", {})
    if not isinstance(overrides, dict) or not set(overrides) <= set(CELL_STAGES):
        raise ValueError("cell.driver.stages overrides the driver for block/layer/route cells")
    for override in overrides.values():
        _resolve_files(override, root)
        _normalize_driver({**{k: v for k, v in driver.items() if k != "stages"}, **override}, root, result_kinds)
    _resolve_files(driver, root)
    _normalize_driver(driver, root, result_kinds)
    stage_budget = cfg["budget"].setdefault("stage_seconds_by_stage", {})
    for stage, value in driver["hours"].items():
        eff_driver = driver_for(driver, stage)
        max_h = hours_setting(eff_driver, "max_hours", stage, value)
        stage_budget.setdefault(stage, int(max(value, max_h) * 3600 + eff_driver["setup_seconds"]))


def driver_for(driver, stage):
    """The base driver with this stage's overrides applied."""
    merged = {k: v for k, v in driver.items() if k != "stages"}
    merged.update(driver.get("stages", {}).get(stage, {}))
    return merged


def hours_setting(driver, key, stage, default=0.0):
    """Resolve a scalar or per-stage dict hour limit (min_hours / max_hours)."""
    val = driver.get(key)
    if val is None:
        return float(default)
    if isinstance(val, dict):
        if stage in val:
            return float(val[stage])
        return float(default)
    return float(val)


def _resolve_files(driver, root):
    files = driver.get("files", {})
    if not isinstance(files, dict) or not all(isinstance(v, str) for v in files.values()):
        raise ValueError("cell.driver.files maps cell-relative paths to text or @file")
    for rel, template in files.items():
        if template.startswith("@"):
            files[rel] = "@" + str(_existing(root, template[1:], f"cell.driver.files[{rel}]"))


# A device chosen through {var.*} is a constant the GPU lease never sees: r2 ran three cells on
# GPU 0 that way. Devices come from {gpus}, the job's leased gpu_ids.
DEVICE_VAR = re.compile(r"(?i)(?:visible_devices|\bdevices?|\bgpus?|\bcards?)\W{0,3}\{var\.[^}]+\}")
DEVICE_VAR_NAME = re.compile(r"(?i)gpu|device|card")


def _device_vars(driver):
    """Where the driver names a device through {var.*} rather than {gpus}."""
    texts = {f"vars.{k}": "" for k in driver.get("vars", {}) if DEVICE_VAR_NAME.search(k)}
    for rel, template in driver.get("files", {}).items():
        if not template.startswith("@"):
            texts[f"files[{rel}]"] = template
        elif template.endswith(".in"):
            texts[f"files[{rel}]"] = Path(template[1:]).read_text(errors="replace")
    texts.update({f"env.{k}": v for k, v in driver.get("env", {}).items()})
    for key in ("prepare", "launch", "fixlock_argv"):
        texts[key] = " ".join(driver.get(key) or [])
    texts["result.argv"] = " ".join((driver.get("result") or {}).get("argv") or [])
    texts["probe_argv"] = " ".join(" ".join(a) for a in driver.get("probe_argv", []))
    return sorted(where for where, text in texts.items()
                  if where.startswith("vars.") or DEVICE_VAR.search(text))


def _normalize_driver(driver, root, result_kinds):
    for key, default in DRIVER_DEFAULTS.items():
        driver.setdefault(key, default)
    hours = driver.get("hours")
    if not isinstance(hours, dict) or not {"block", "layer"} <= set(hours) or not set(hours) <= set(CELL_STAGES):
        raise ValueError("cell.driver.hours needs block and layer (route optional)")
    for name, value in hours.items():
        if isinstance(value, bool) or not isinstance(value, (int, float)) or value <= 0:
            raise ValueError(f"cell.driver.hours.{name} must be positive")
    if driver["finish_on"] not in ("deadline", "result", "adaptive"):
        raise ValueError(
            "cell.driver.finish_on is deadline (use the whole budget), result (stop once the "
            "result check passes), or adaptive (agent-guided stop/extend with guardrails)"
        )
    _validate_hours_limit(driver.get("min_hours"), "min_hours", hours, allow_zero=True)
    _validate_hours_limit(driver.get("max_hours"), "max_hours", hours, allow_none=True, floor_hours=hours)
    for num_key, strict in (
        ("extend_step_hours", True),
        ("plateau_minutes", False),
        ("momentum_minutes", False),
        ("fast_crash_s", False),
    ):
        val = driver.get(num_key)
        kind = "positive" if strict else "non-negative"
        if isinstance(val, bool) or not isinstance(val, (int, float)) or (val <= 0 if strict else val < 0):
            raise ValueError(f"cell.driver.{num_key} must be a {kind} number")
    mfc = driver.get("max_fast_crashes")
    if isinstance(mfc, bool) or not isinstance(mfc, int) or mfc < 0:
        raise ValueError("cell.driver.max_fast_crashes must be a non-negative integer")
    if not _argv(driver.get("launch")):
        raise ValueError("cell.driver.launch must be the argv that runs the cell")
    for key in ("prepare", "fixlock_argv", "validate_argv"):
        if key in driver and not _argv(driver[key]):
            raise ValueError(f"cell.driver.{key} must be an argv list")
    for key in STRING_KEYS:
        if key in driver and (not isinstance(driver[key], str) or not driver[key]):
            raise ValueError(f"cell.driver.{key} must be a non-empty string")
    probes = driver.get("probe_argv", [])
    if not isinstance(probes, list) or not all(_argv(p) for p in probes):
        raise ValueError("cell.driver.probe_argv must be a list of argv lists")
    seed = driver.get("seed")
    if seed is not None and (not isinstance(seed, dict) or not isinstance(seed.get("source"), str)):
        raise ValueError("cell.driver.seed must be {source, ref?, drop?}")
    drop = (seed or {}).get("drop", [])
    if not isinstance(drop, list) or not all(
        isinstance(v, str) and v and not Path(v).is_absolute() and ".." not in Path(v).parts for v in drop
    ):
        raise ValueError("cell.driver.seed.drop lists repository-relative paths to remove")
    for key in ("env", "vars", "agents"):
        value = driver.get(key, {})
        if not isinstance(value, dict) or not all(isinstance(v, str) for v in value.values()):
            raise ValueError(f"cell.driver.{key} must map names to strings")
    if not all(re.fullmatch(r"[A-Za-z0-9_-]+", role) and model for role, model in driver.get("agents", {}).items()):
        raise ValueError("cell.driver.agents maps path-safe roles to model ids, rendered as {agent.<role>}")
    devices = _device_vars(driver)
    if devices:
        raise ValueError(f"cell.driver {', '.join(devices)} picks a device through {{var.*}}; use {{gpus}}, "
                         "the job's leased GPUs (run.py cell takes --gpus)")
    required = driver.get("required_files", [])
    if not isinstance(required, list) or not all(isinstance(v, str) for v in required):
        raise ValueError("cell.driver.required_files lists optimizer-relative paths")
    fields = driver.get("contract_fields", [])
    if not isinstance(fields, list) or not all(isinstance(v, str) for v in fields):
        raise ValueError("cell.driver.contract_fields lists extra string fields each contract carries")
    result = driver.get("result") or {}
    if result.get("kind") not in result_kinds:
        raise ValueError(f"cell.driver.result.kind must be one of {', '.join(sorted(result_kinds))}")
    if result["kind"] == "command" and not _argv(result.get("argv")):
        raise ValueError("cell.driver.result.argv must write the collected best to {output}")


def _validate_hours_limit(value, name, base_hours, allow_zero=False, allow_none=False, floor_hours=None):
    if value is None:
        if allow_none:
            return
        raise ValueError(f"cell.driver.{name} cannot be null")
    if isinstance(value, dict):
        if not set(value) <= set(CELL_STAGES):
            raise ValueError(f"cell.driver.{name} keys must be a subset of {CELL_STAGES}")
        items = value.items()
    else:
        items = [(stage, value) for stage in base_hours]
    kind = "non-negative" if allow_zero else "positive"
    for stage, v in items:
        if isinstance(v, bool) or not isinstance(v, (int, float)) or (v < 0 if allow_zero else v <= 0):
            raise ValueError(f"cell.driver.{name}.{stage} must be {kind}")
        if floor_hours and stage in floor_hours and v < floor_hours[stage]:
            raise ValueError(
                f"cell.driver.{name}.{stage} ({v}) must be >= cell.driver.hours.{stage} ({floor_hours[stage]})"
            )


def _existing(root, value, name):
    path = (Path(root) / Path(value).expanduser()).resolve()
    if not path.is_file():
        raise ValueError(f"{name} does not exist: {path}")
    return path


def _argv(value):
    return isinstance(value, list) and value and all(isinstance(v, str) for v in value)


def stage_seconds(cfg, stage):
    return cfg["budget"].get("stage_seconds_by_stage", {}).get(stage, cfg["budget"]["stage_seconds"])


def preflight_cell(cell, preflight):
    """Refuse to start an agent on instructions that cannot be right for this task."""
    cell = Path(cell)
    task = cell / "TASK.md"
    problems = []
    if not task.is_file() or not task.read_text().strip():
        problems.append("cell has no TASK.md")
    else:
        problems += task_md_problems(task.read_text(), preflight.get("task_sections", []))
    device_md = cell / "DEVICE.md"
    if device_md.is_file() or preflight.get("require_device_doc"):
        if not device_md.is_file() or not device_md.read_text().strip():
            problems.append("cell has no non-empty DEVICE.md")
        else:
            dev_sections = preflight.get("required_device_sections", list(DEFAULT_DEVICE_SECTIONS))
            problems += doc_section_problems(device_md.read_text(), dev_sections, filename="DEVICE.md")
    staged = cell / ".e2etool-skills"
    for name in preflight.get("required_skills", []):
        sdir = staged / name
        if not sdir.is_dir():
            problems.append(f"required skill {name} is not staged in .e2etool-skills/")
        else:
            files = [p for p in sdir.rglob("*") if p.is_file() and p.stat().st_size > 0]
            if not files:
                problems.append(f"required skill {name} is an empty directory (uninitialized submodule?)")
    patterns = [re.compile(p, re.IGNORECASE) for p in preflight.get("forbidden_patterns", [])]
    for doc in sorted([*cell.glob("*.md"), *(cell / "repo").glob("*.md")]):
        text = doc.read_text(errors="replace")
        for pattern in patterns:
            match = pattern.search(text)
            if match:
                problems.append(
                    f"{doc.relative_to(cell)} mentions '{match.group(0)}' "
                    f"(forbidden pattern {pattern.pattern!r}); it was copied from another experiment"
                )
    if problems:
        raise ValueError("cell preflight failed:\n- " + "\n- ".join(problems))


def link_skills(cell, links):
    """Expose staged skills where each agent CLI discovers them (e.g. .claude/skills)."""
    staged = Path(cell) / ".e2etool-skills"
    if not staged.is_dir():
        return
    for rel in links:
        folder = Path(cell) / rel
        folder.mkdir(parents=True, exist_ok=True)
        for skill in sorted(p for p in staged.iterdir() if p.is_dir()):
            link = folder / skill.name
            if not link.exists() and not link.is_symlink():
                link.symlink_to(skill.resolve())


def append_doc_block(cell, filename, heading, body):
    """Add one section to ``filename`` exactly once, however often the cell is relaunched."""
    doc = Path(cell) / filename
    text = doc.read_text() if doc.exists() else ""
    if f"\n## {heading}\n" in f"\n{text}":
        return
    prefix = "\n\n" if text and not text.endswith("\n\n") else ("" if text.endswith("\n\n") else "")
    if text and text.endswith("\n") and not text.endswith("\n\n"):
        prefix = "\n"
    with doc.open("a") as f:
        f.write(f"{prefix}## {heading}\n\n{body.strip()}\n")


def append_additional_block(cell, heading, body):
    """Add one dynamic section to ADDITIONAL.md exactly once."""
    append_doc_block(cell, "ADDITIONAL.md", heading, body)


def append_agents_block(cell, heading, body):
    """Add one section to AGENTS.md exactly once, however often the cell is relaunched."""
    append_doc_block(cell, "AGENTS.md", heading, body)


def append_dynamic_guidance(cell, heading, body):
    """Append dynamic controller guidance to ADDITIONAL.md (and legacy AGENTS.md when DEVICE.md is absent)."""
    append_additional_block(cell, heading, body)
    if not (Path(cell) / "DEVICE.md").is_file():
        append_agents_block(cell, heading, body)
