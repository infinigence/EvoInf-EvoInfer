"""Real task startup/cancellation checks. Never invokes a kernel-search agent."""

from __future__ import annotations

import fcntl
import os
import re
import shutil
from pathlib import Path

from .extensions import get_hardware, get_optimizer


def require_executable(program, what):
    """Fail now on a command that cannot start, not when the stage reaches it hours later.

    A bare name resolves through PATH. Relative paths and templated names resolve only inside
    the stage workspace, so they are left to the stage.
    """
    if "{" in program or (os.sep in program and not os.path.isabs(program)):
        return
    resolved = program if os.path.isabs(program) else shutil.which(program)
    if resolved is None:
        raise ValueError(f"{what} {program!r} is not on PATH on this host")
    if not os.path.isfile(resolved) or not os.access(resolved, os.X_OK):
        raise ValueError(
            f"{what} {program!r} does not exist or is not executable on this host; "
            "a path copied from another machine?"
        )


def check_agent_commands(cfg):
    agent = cfg["agent"]
    require_executable(agent["argv"][0], "agent.argv[0]")
    for stage, argv in sorted(agent.get("stage_commands", {}).items()):
        require_executable(argv[0], f"agent.stage_commands.{stage}[0]")


def check_cell_templates(cfg):
    """Verify cell.agents_template and cell.driver.files templates have no unknown placeholders."""
    cell = cfg.get("cell") or {}
    problems = []
    agents_tpl = cell.get("agents_template")
    if agents_tpl:
        from .task_contract import AGENT_SLOTS

        known_slots = set(AGENT_SLOTS)
        items = agents_tpl.items() if isinstance(agents_tpl, dict) else [("default", agents_tpl)]
        for stage, path in items:
            text = Path(path).read_text()
            unknown = sorted(
                s for s in set(re.findall(r"\{\{([a-z_]+)\}\}", text)) if s not in known_slots
            )
            if unknown:
                problems.append(
                    f"cell.agents_template[{stage}] ({path}): unknown slots "
                    f"{['{{' + s + '}}' for s in unknown]} (allowed: {sorted(known_slots)})"
                )
    driver = cell.get("driver")
    if not driver:
        return problems
    from .cell_driver import CELL_STAGES, driver_for

    stages = list(driver.get("hours", {}).keys()) or list(CELL_STAGES)
    for stage in stages:
        eff = driver_for(driver, stage)
        known_agents = set(eff.get("agents", {}).keys())
        known_vars = set(eff.get("vars", {}).keys())
        for rel, template in eff.get("files", {}).items():
            if template.startswith("@") and not template.endswith(".in"):
                continue
            text = Path(template[1:]).read_text() if template.startswith("@") else template
            for role in sorted(set(re.findall(r"\{agent\.([A-Za-z0-9_-]+)\}", text))):
                if role not in known_agents:
                    problems.append(f"{stage} files[{rel}]: unknown {{agent.{role}}} (defined: {sorted(known_agents)})")
            for var in sorted(set(re.findall(r"\{var\.([A-Za-z0-9_-]+)\}", text))):
                if var not in known_vars:
                    problems.append(f"{stage} files[{rel}]: unknown {{var.{var}}} (defined: {sorted(known_vars)})")
    return problems


def locks_available(cfg, ids):
    results = {}
    for folder in [cfg["gpu_pool"]["reservation_dir"], *cfg["gpu_pool"]["lock_dirs"]]:
        for device in ids:
            path = Path(folder) / f"gpu-{device}.lock"
            if not path.exists():
                results[str(path)] = True
                continue
            fd = os.open(path, os.O_RDWR)
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                results[str(path)] = True
            except BlockingIOError:
                results[str(path)] = False
            finally:
                os.close(fd)
    return results


def run_startup_check(cfg, run_dir, tasks):
    root = Path(run_dir).resolve()
    root.mkdir(parents=True, exist_ok=True)
    if (root / "startup-report.json").exists():
        raise ValueError("use a fresh startup-check run directory to preserve evidence")
    check_agent_commands(cfg)
    optimizer = get_optimizer(cfg["optimizer"])
    optimizer.check_platform(get_hardware(cfg["hardware"]))
    method = getattr(optimizer, "startup_check", None)
    if not callable(method):
        raise ValueError(
            "optimizer needs startup_check(config,run_dir,tasks); no implicit real search fallback"
        )
    return method(cfg, str(root), tasks)
