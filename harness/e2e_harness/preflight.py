"""Pre-flight validator for stage outputs before returning control to the engine.

Agents and adversarial Builder/Reviewer loops can invoke `run.py preflight --request <req>`
inside the current attempt so schema, SHA256, skill receipt, task_contracts, and git
cleanliness issues are caught and fixed before burning a controller retry.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

from .blocks import frozen_task_ids
from .cell_driver import BENCHMARK_STAGES, CELL_STAGES
from .config import read_json
from .evidence import validate_result
from .extensions import get_optimizer


def _git(repo: str, *args: str) -> str:
    return subprocess.check_output(["git", "-C", repo, *args], text=True, timeout=60).strip()


def check_stage(
    request_path: str | Path,
    frozen_model_head: str | None = None,
    frozen_opt_head: str | None = None,
) -> list[str]:
    """Return a list of validation errors for the stage attempt described by request_path."""
    errors: list[str] = []
    request = read_json(request_path)
    out_path = Path(request["output_path"])
    if not out_path.is_file():
        return [f"missing result JSON at {out_path}"]

    try:
        result = read_json(out_path)
    except Exception as exc:
        return [f"invalid JSON in {out_path}: {exc}"]

    try:
        validate_result(result, request, out_path.parent)
    except Exception as exc:
        errors.append(f"validate_result failed: {type(exc).__name__}: {exc}")

    stage = request["stage"]
    if stage == "capture":
        caps = request.get("capabilities", {})
        contracts = result.get("task_contracts", {})
        for name, cap in caps.items():
            if cap.get("supported"):
                got = {c.get("task_id") for c in contracts.get(name, [])}
                want = frozen_task_ids(caps, result, name)
                if got != want:
                    errors.append(
                        f"capture task_contracts mismatch for {name}: "
                        f"got {sorted(got)}, expected {sorted(want)}"
                    )

    if not request.get("simulate", False):
        ws = request["workspace"]
        opt_ws = request["optimizer_workspace"]
        for label, repo in (("workspace", ws), ("optimizer_workspace", opt_ws)):
            try:
                dirty = _git(repo, "status", "--porcelain")
                if dirty:
                    errors.append(f"{label} ({repo}) has uncommitted changes:\n{dirty}")
            except Exception as exc:
                errors.append(f"git status check failed on {label} ({repo}): {exc}")

        if stage in ("integrate", "serving_opt", "compose") or (
            stage == "optimize" and not (result.get("stop") is True and result.get("no_changes") is True)
        ):
            try:
                cur_head = _git(ws, "rev-parse", "HEAD")
                cand = result.get("candidate_commit")
                if cand != cur_head:
                    errors.append(
                        f"{stage} candidate_commit={cand!r} != workspace HEAD={cur_head}"
                    )
            except Exception as exc:
                errors.append(f"git HEAD check failed on workspace: {exc}")

        if frozen_model_head and stage in BENCHMARK_STAGES:
            try:
                cur = _git(ws, "rev-parse", "HEAD")
                if cur != frozen_model_head:
                    errors.append(
                        f"{stage} modified frozen workspace HEAD ({frozen_model_head} -> {cur})"
                    )
            except Exception as exc:
                errors.append(f"frozen workspace check failed: {exc}")

        if frozen_opt_head and stage in CELL_STAGES:
            try:
                cur = _git(opt_ws, "rev-parse", "HEAD")
                if cur != frozen_opt_head:
                    changed = _git(opt_ws, "diff", "--name-only", frozen_opt_head, "HEAD").split()
                    allowed = get_optimizer(request["config"]["optimizer"]).registration_paths
                    disallowed = [
                        c for c in changed if not any(c.startswith(pref) for pref in allowed)
                    ]
                    if disallowed or not changed:
                        errors.append(
                            f"{stage} modified frozen optimizer_workspace HEAD "
                            f"({frozen_opt_head} -> {cur}): {sorted(disallowed or changed)}"
                        )
            except Exception as exc:
                errors.append(f"frozen optimizer check failed: {exc}")

    return errors
