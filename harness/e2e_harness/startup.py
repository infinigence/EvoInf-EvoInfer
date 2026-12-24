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


def check_hiker_repo_capabilities(
    hiker_repo: str | Path,
    *,
    require_multi_gpu: bool = False,
    require_extra_ro_mounts: bool = False,
    require_non_root: bool = False,
    check_skills: bool = True,
) -> list[str]:
    """Probe an external EvoKernel/Hiker checkout for empty skill submodules and optional patch capabilities.

    Returns a list of human-readable actionable problems (empty if all checks pass or if
    ``hiker_repo`` is not an EvoKernel checkout).
    """
    repo = Path(hiker_repo)
    if not (repo / "src" / "hiker").is_dir():
        return []
    problems: list[str] = []

    if check_skills:
        skills_dir = repo / "skills"
        if skills_dir.is_dir():
            for child in sorted(skills_dir.iterdir()):
                if not child.is_dir() or child.name.startswith("."):
                    continue
                files = [
                    p
                    for p in child.rglob("*")
                    if p.is_file() and ".git" not in p.parts and p.stat().st_size > 0
                ]
                skill_md = child / "SKILL.md"
                if not files or (skill_md.exists() and skill_md.stat().st_size == 0):
                    problems.append(
                        f"EvoKernel skill directory '{child}' is empty (likely uninitialized git submodule); "
                        f"run `git -C {repo} submodule update --init --recursive` before launching cells"
                    )

    if require_multi_gpu:
        custom_op_py = repo / "src" / "hiker" / "bench" / "adapters" / "sol_execbench" / "custom_op.py"
        if not custom_op_py.is_file() or "def required_gpus(" not in custom_op_py.read_text(errors="replace"):
            problems.append(
                f"EvoKernel checkout at {repo} lacks multi-GPU (`gpus > 1`) lease support; "
                "apply patches/hiker/0001-multi-gpu-and-eval-env.patch"
            )

    if require_extra_ro_mounts:
        runner_py = repo / "src" / "hiker" / "gpu_runner" / "runner.py"
        if not runner_py.is_file() or "HIKER_EXTRA_RO_MOUNTS" not in runner_py.read_text(errors="replace"):
            problems.append(
                f"EvoKernel checkout at {repo} lacks HIKER_EXTRA_RO_MOUNTS support; "
                "apply patches/hiker/0001-multi-gpu-and-eval-env.patch or pass assets via HIKER_BENCH_REPO"
            )

    if require_non_root:
        container_py = repo / "src" / "hiker" / "infra" / "container.py"
        if not container_py.is_file() or "HIKER_CONTAINER_USER" not in container_py.read_text(errors="replace"):
            problems.append(
                f"EvoKernel checkout at {repo} lacks HIKER_CONTAINER_USER non-root container support; "
                "apply patches/hiker/0002-non-root-container-user-and-snapshot-copytree.patch"
            )

    return problems


def check_hiker_capabilities(cfg) -> list[str]:
    """Check EvoKernel checkout capabilities implied by ``cfg``."""
    opt = cfg.get("optimizer") or {}
    if opt.get("kind") != "hiker" or not opt.get("repo"):
        return []
    driver = (cfg.get("cell") or {}).get("driver") or {}
    env = dict(driver.get("env") or {})
    for stage_override in (driver.get("stages") or {}).values():
        if isinstance(stage_override, dict):
            env.update(stage_override.get("env") or {})
    needs_multi_gpu = any(int(p.get("world_size", 1)) > 1 for p in (cfg.get("parallel") or []))
    return check_hiker_repo_capabilities(
        opt["repo"],
        require_multi_gpu=needs_multi_gpu,
        require_extra_ro_mounts=bool(env.get("HIKER_EXTRA_RO_MOUNTS")),
        require_non_root=bool(env.get("HIKER_CONTAINER_USER")),
        check_skills=True,
    )


def check_cell_templates(cfg):
    """Verify cell.device_doc, cell.additional_doc, legacy cell.agents_template,
    cell.driver.files templates, and EvoKernel checkout capabilities."""
    cell = cfg.get("cell") or {}
    problems = []
    dev_doc = cell.get("device_doc")
    if dev_doc:
        from .task_contract import DEFAULT_DEVICE_SECTIONS, doc_section_problems

        req_sections = (cell.get("preflight") or {}).get(
            "required_device_sections", list(DEFAULT_DEVICE_SECTIONS)
        )
        items = dev_doc.items() if isinstance(dev_doc, dict) else [("default", dev_doc)]
        for stage, path in items:
            p = Path(path)
            if not p.is_file():
                problems.append(f"cell.device_doc[{stage}] does not exist: {p}")
                continue
            text = p.read_text()
            if not text.strip():
                problems.append(f"cell.device_doc[{stage}] ({p}) is empty")
                continue
            for sec_err in doc_section_problems(text, req_sections, filename=f"cell.device_doc[{stage}] ({p.name})"):
                problems.append(sec_err)

    add_doc = cell.get("additional_doc")
    if add_doc:
        items = add_doc.items() if isinstance(add_doc, dict) else [("default", add_doc)]
        for key, path in items:
            p = Path(path)
            if not p.is_file():
                problems.append(f"cell.additional_doc[{key}] does not exist: {p}")
            elif not p.read_text().strip():
                problems.append(f"cell.additional_doc[{key}] ({p}) is empty")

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
    problems.extend(check_hiker_capabilities(cfg))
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
