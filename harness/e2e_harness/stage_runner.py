"""Generic Python stage wrapper replacing ad-hoc shell glue for bounded tuning stages.

Stages frozen skills into `<attempt_dir>/cell`, initializes or inherits `ATTEMPTS.md` /
`NOTES.md` / `RESULT.md`, snapshots verified commits into `.last_good.json`, executes the
configured stage command, and automatically rolls back to the last preflight-verified
snapshot if the stage budget expires mid-edit.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

from .cell_skills import install_cell_skills
from .config import read_json, write_json
from .evidence import file_hash
from .preflight import check_stage

LAST_GOOD_NAME = ".last_good.json"
INHERITED_LEDGER_FILES = ("ATTEMPTS.md", "NOTES.md", "RESULT.md")


def _git(repo: str | Path, *args: str) -> str:
    return subprocess.check_output(["git", "-C", str(repo), *args], text=True, timeout=60).strip()


def prepare_stage_cell(request_path: str | Path) -> dict:
    """Prepare `<attempt_dir>/cell` for a stage attempt, inheriting prior attempt notes if present."""
    request = read_json(request_path)
    attempt_dir = Path(request["request_path"]).resolve().parent
    cell_dir = attempt_dir / "cell"
    (cell_dir / ".tmp").mkdir(parents=True, exist_ok=True)

    staging_json = cell_dir / "skill-staging.json"
    staging_sha = ""
    skills_manifest = request.get("skills_manifest") or ""
    if skills_manifest and Path(skills_manifest).is_file() and not (cell_dir / ".e2etool-skills").is_dir():
        install_cell_skills(skills_manifest, cell_dir, str(cell_dir))
    if staging_json.is_file():
        staging_sha = file_hash(staging_json)

    stage = request["stage"]
    target = (
        request.get("block_id")
        or request.get("layer_variant")
        or request.get("route_id")
        or request.get("track")
        or "default"
    )
    layout_name = (request.get("parallel") or {}).get("name", "")
    rank_mapping = (request.get("parallel") or {}).get("rank_mapping", "")

    prior = request.get("prior_attempt") or {}
    prior_files = prior.get("files") or {}

    attempts_path = cell_dir / "ATTEMPTS.md"
    if not attempts_path.exists():
        if prior_files.get("ATTEMPTS.md") and Path(prior_files["ATTEMPTS.md"]).is_file():
            inherited = Path(prior_files["ATTEMPTS.md"]).read_text(errors="replace")
            attempts_path.write_text(
                inherited.rstrip()
                + f"\n\n<!-- Inherited from attempt-{prior.get('attempt', '?')} "
                + f"(error: {prior.get('error', '')}) -->\n"
            )
        else:
            attempts_path.write_text(
                "# Attempts Ledger (append every win AND dead end; never repeat closed ideas)\n\n"
            )

    result_md = cell_dir / "RESULT.md"
    if not result_md.exists():
        if prior_files.get("RESULT.md") and Path(prior_files["RESULT.md"]).is_file():
            shutil.copy2(prior_files["RESULT.md"], result_md)
        else:
            result_md.write_text(
                f"# Scoreboard (stage={stage} target={target})\n\n"
                "| Submission | Description | Precision | Baseline (ms) | Candidate (ms) | Speedup | Verdict |\n"
                "|---|---|---|---:|---:|---:|---|\n"
            )

    notes_path = cell_dir / "NOTES.md"
    if not notes_path.exists():
        prior_banner = ""
        if prior:
            prior_banner = (
                f"\n- **Inherited from attempt-{prior.get('attempt', '?')}**: "
                f"commit=`{prior.get('inherited_commit') or 'none'}`, "
                f"prior_error=`{prior.get('error', '')}`.\n"
            )
        notes_path.write_text(
            f"# Tuning Stage Board: stage={stage} target={target} layout={layout_name}\n\n"
            "## INIT\n\n"
            f"- **Topology**: `{layout_name}` — {rank_mapping}\n"
            f"- **Request**: `{request['request_path']}`\n"
            f"{prior_banner}"
        )

    return {
        "cell_dir": str(cell_dir),
        "staging_json": str(staging_json) if staging_json.is_file() else "",
        "staging_sha": staging_sha,
        "attempts_md": str(attempts_path),
        "notes_md": str(notes_path),
        "result_md": str(result_md),
    }


def record_last_good(
    request_path: str | Path,
    cell_dir: str | Path | None = None,
    frozen_model_head: str | None = None,
    frozen_opt_head: str | None = None,
) -> dict:
    """Validate current stage output via preflight and persist a restorable `.last_good.json`."""
    request = read_json(request_path)
    errs = check_stage(
        request_path,
        frozen_model_head=frozen_model_head,
        frozen_opt_head=frozen_opt_head,
    )
    if errs:
        raise ValueError("refusing to snapshot unverified state:\n- " + "\n- ".join(errs))

    attempt_dir = Path(request["request_path"]).resolve().parent
    cdir = Path(cell_dir).resolve() if cell_dir else attempt_dir / "cell"
    cdir.mkdir(parents=True, exist_ok=True)
    backup = cdir / ".last_good_result.json"
    out_path = Path(request["output_path"]).resolve()
    shutil.copy2(out_path, backup)

    ws = request["workspace"]
    ws_head = "cpu-simulation" if request.get("simulate", False) else _git(ws, "rev-parse", "HEAD")
    meta = {
        "workspace": ws,
        "workspace_head": ws_head,
        "output_path": str(out_path),
        "backup": str(backup),
        "backup_sha256": file_hash(backup),
        "stage": request["stage"],
        "job_id": request["job_id"],
    }
    write_json(cdir / LAST_GOOD_NAME, meta)
    return meta


def restore_last_good(cell_dir: str | Path, simulate: bool = False) -> bool:
    """Restore workspace and result.json to the last preflight-verified snapshot. Returns True if restored."""
    meta_path = Path(cell_dir) / LAST_GOOD_NAME
    if not meta_path.is_file():
        return False
    meta = read_json(meta_path)
    backup = Path(meta["backup"])
    if not backup.is_file():
        return False
    if not simulate and meta.get("workspace_head") and meta["workspace_head"] != "cpu-simulation":
        ws = meta["workspace"]
        subprocess.run(["git", "-C", ws, "reset", "--hard", meta["workspace_head"]], check=True, timeout=60)
        subprocess.run(["git", "-C", ws, "clean", "-fd"], check=True, timeout=60)
    shutil.copy2(backup, meta["output_path"])
    return True


def run_stage_command(
    request_path: str | Path,
    command: list[str],
    frozen_model_head: str | None = None,
    frozen_opt_head: str | None = None,
) -> tuple[int, list[str]]:
    """Run a stage command inside a prepared cell with automatic `.last_good.json` rollback on preflight failure."""
    request = read_json(request_path)
    prep = prepare_stage_cell(request_path)
    cell_dir = Path(prep["cell_dir"])
    opt_ws = request["optimizer_workspace"]
    if frozen_opt_head is None and not request.get("simulate", False) and (Path(opt_ws) / ".git").exists():
        frozen_opt_head = _git(opt_ws, "rev-parse", "HEAD")

    env = os.environ.copy()
    env["E2ETOOL_CELL_DIR"] = str(cell_dir)
    env["E2ETOOL_REQUEST_JSON"] = str(Path(request_path).resolve())
    env["E2ETOOL_STAGING_JSON"] = prep["staging_json"]
    env["E2ETOOL_STAGING_SHA"] = prep["staging_sha"]
    if frozen_opt_head:
        env["E2ETOOL_FROZEN_OPT_HEAD"] = frozen_opt_head
    if request.get("wrap_up_signal"):
        env["E2ETOOL_WRAP_UP_SIGNAL"] = str(request["wrap_up_signal"])
    env["TMPDIR"] = str(cell_dir / ".tmp")

    # Run the stage driver; even on non-zero exit (e.g., graceful wrap-up / budget stop),
    # fall through to preflight + `.last_good.json` recovery so valid prior snapshots survive.
    subprocess.run(command, cwd=str(cell_dir), env=env, check=False)

    errs = check_stage(
        request_path,
        frozen_model_head=frozen_model_head,
        frozen_opt_head=frozen_opt_head,
    )
    if errs and restore_last_good(cell_dir, simulate=bool(request.get("simulate", False))):
        errs = check_stage(
            request_path,
            frozen_model_head=frozen_model_head,
            frozen_opt_head=frozen_opt_head,
        )
    return (0 if not errs else 2), errs
