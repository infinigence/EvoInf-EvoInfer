"""Hiker cell launcher: one `hiker run` directory inside a controller cell.

The controller's cell supervisor (``cell_campaign.Campaign``) restarts ``cell.driver.launch`` until the deadline and then
collects with ``cell.driver.result.kind = hiker_ledger``. This helper is what ``launch`` runs::

    python3 -m e2e_harness.hiker.cell --cell {root} --hiker <Hiker checkout> --task {task} --gpus {gpus} \
        --seconds {seconds_left} --run-yaml <template.yaml> --secrets <file KEY=VALUE, 0600> \
        [--skills-manifest {skills_manifest}] [--seeds-manifest {seeds_manifest}] [--env K=V ...]

On every (re)start it

  1. writes ``<cell>/hiker-run/run.yaml`` from the experiment's template, with the task, the GPU allow-list and the
     remaining seconds as the budget filled in (Hiker re-reads run.yaml per run; a restarted run resumes the same task
     directory, its ledger, submit repo and state files);
  2. installs ``secrets.env`` (mode 0600; keys never go into run.yaml, as Hiker requires);
  3. stages the controller's frozen cell skills into ``hiker-run/.agent-home/claude/skills/<id>/`` and, when
     ``--seeds-manifest`` is supplied, stages upstream passing block seeds into
     ``hiker-run/.agent-home/claude/e2etool-seeds/`` plus a focused ``e2etool-layer-seeds`` skill enforcing
     mandatory block-to-layer inheritance and forward-compute-only scope;
  4. records the Hiker version it runs (``git -C <hiker> rev-parse HEAD`` + dirty flag) and staged skills/seeds in
     ``hiker-run/e2e-cell.json``;
  5. execs ``hiker run`` from the Hiker checkout (via PYTHONPATH; Hiker is not installed into or modified).

Nothing here talks to a GPU: Hiker's own broker and ``hiker-gpud`` own the leases (the optimizer is
``managed_gpus = True``).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path


def render(template, values):
    text = Path(template).read_text()
    for k, v in values.items():
        text = text.replace("{" + k + "}", str(v))
    return text


def stage_skills(manifest_path, home):
    """Copy every frozen skill bundle of the manifest into the run's claude home; return the ids."""
    if not manifest_path:
        return []
    manifest = json.loads(Path(manifest_path).read_text())
    dest_root = Path(home) / "claude" / "skills"
    dest_root.mkdir(parents=True, exist_ok=True)
    ids = []
    for entry in manifest.get("entries", []):
        src, dest = Path(entry["path"]), dest_root / entry["id"]
        if dest.exists():
            shutil.rmtree(dest)
        shutil.copytree(src, dest, symlinks=False)
        entry_file = entry.get("entrypoint", "SKILL.md")
        if entry_file != "SKILL.md" and (dest / entry_file).is_file() and not (dest / "SKILL.md").exists():
            shutil.copyfile(dest / entry_file, dest / "SKILL.md")
        ids.append(entry["id"])
    return ids


def stage_seeds(manifest_path, home):
    """Copy staged upstream block seeds into the run's claude home and install a focused cell skill
    so the agent inside Hiker's container can directly read winning block kernels and knows the
    mandatory inheritance + forward-compute-only scope rules."""
    if not manifest_path:
        return []
    mp = Path(manifest_path)
    if not mp.is_file():
        return []
    manifest = json.loads(mp.read_text())
    entries = manifest.get("entries") or []
    if not entries:
        return []
    dest_root = Path(home) / "claude" / "e2etool-seeds"
    if dest_root.exists():
        shutil.rmtree(dest_root)
    dest_root.mkdir(parents=True, exist_ok=True)
    seeds_src_dir = Path(manifest.get("seeds_dir") or mp.parent)
    for meta_name in ("SEEDS.md", "seeds_manifest.json", "inherited_seeds.template.json"):
        src_meta = seeds_src_dir / meta_name
        if src_meta.is_file():
            shutil.copyfile(src_meta, dest_root / meta_name)
    staged_names = []
    block_entries = []
    for entry in entries:
        name = entry["name"]
        staged_names.append(name)
        if entry.get("is_block_seed"):
            block_entries.append(entry)
        src_dir = Path(entry["staged_dir"])
        dst_dir = dest_root / name
        if src_dir.is_dir():
            shutil.copytree(src_dir, dst_dir, symlinks=False)
    if manifest.get("stage") == "layer" and block_entries:
        template_payload = [
            {
                "name": e["name"],
                "source": e["source"],
                "submission_id": e["submission_id"],
                "status": "inherited",
            }
            for e in block_entries
        ]
        (dest_root / "inherited_seeds.template.json").write_text(
            json.dumps(template_payload, indent=2) + "\n"
        )
        skill_dir = Path(home) / "claude" / "skills" / "e2etool-layer-seeds"
        skill_dir.mkdir(parents=True, exist_ok=True)
        lines = [
            "---",
            "name: e2etool-layer-seeds",
            "description: Mandatory upstream block-kernel inheritance and forward-compute-only scope for layer tuning.",
            "---",
            "",
            "# Mandatory Upstream Block Seeds (Layer Stage)",
            "",
            "Staged read-only under `~/.claude/e2etool-seeds/` (index: `SEEDS.md`, `seeds_manifest.json`, `inherited_seeds.template.json`).",
            "",
            "## 1. Mandatory Block-Kernel Inheritance",
            "You **MUST** start from and compose EVERY passing upstream `block.*` winner below into the layer kernel.",
            "**NEVER** discard winning block kernels by restarting from unoptimized `reference.py`:",
            "",
        ]
        for entry in block_entries:
            lines.append(
                f"- `~/.claude/e2etool-seeds/{entry['name']}/` — "
                f"source=`{entry['source']}`, submission_id=`{entry['submission_id']}`, "
                f"all_geomean={entry.get('all_geomean', 'unknown')}"
            )
        lines.extend(
            [
                "",
                "Copy `~/.claude/e2etool-seeds/inherited_seeds.template.json` to `inherited_seeds.json` in your submission root (do **NOT** hand-type `submission_id` hashes!) and update `status`/`reason` as needed:",
                "```json",
                json.dumps(template_payload, indent=2),
                "```",
                'Allowed `status` values: `"inherited"`, `"superseded"` (replaced by a superior fused kernel), or `"rejected"` (tried in the layer and reverted due to verified incompatibility/regression). Both `"superseded"` and `"rejected"` require a concrete non-empty `"reason"`.',
                "",
                "## 2. Forward-Compute-Only Scope",
                "- Optimize **ONLY** forward-pass compute and in-layer collectives (attention, MoE/FFN, norms, activations, quantization, residuals, TP/EP/DP collectives).",
                "- Serving-framework metadata preparation, KV/page-table planning, and cross-layer host bookkeeping are **OUT OF SCOPE** — consume already-prepared metadata tensors as read-only inputs.",
                "",
            ]
        )
        (skill_dir / "SKILL.md").write_text("\n".join(lines))
    return staged_names


_SYSTEM_TOP_DIRS = frozenset({
    "bin", "boot", "dev", "etc", "lib", "lib32", "lib64",
    "proc", "root", "run", "sbin", "sys", "usr", "var", "sol-execbench",
})
_ABS_PATH_RE = re.compile(r"""(?:\\?['"])(/[^'"\s\\]{2,})(?:\\?['"])""")
_ATTEMPT_DIR_RE = re.compile(r"^attempt-\d+$")


def discover_workload_ro_mounts(hiker_dir: Path, task_id: str) -> list[str]:
    """Discover external read-only host directories referenced by a task's ``workload.jsonl`` or
    Python evaluator files (``eval.py``, ``task.py``, ``reference.py``).

    Hiker's isolated evaluation containers mount only the cell run directory, the benchmark/weights
    repo, and ``HIKER_EXTRA_RO_MOUNTS``. When a capture stage stores recorded seed tensors or
    helper modules outside the task directory (e.g. under a capture job's ``seeds/`` or ``work/``
    directory, referenced either in ``workload.jsonl`` or via ``sys.path.insert(0, ...)`` inside
    ``task.py`` / ``eval.py`` / ``reference.py``), appending those existing directories to
    ``HIKER_EXTRA_RO_MOUNTS`` ensures ``prepare_baseline`` and official evaluations can read them
    without weakening container isolation.
    """
    op_dir = Path(hiker_dir) / "ops" / task_id
    if not op_dir.is_dir():
        return []
    hiker_resolved = Path(hiker_dir).resolve()
    candidates: set[Path] = set()

    def _add_path(raw: str) -> None:
        p = Path(raw)
        try:
            if p.is_file():
                p = p.parent
            if not p.is_dir():
                return
            rp = p.resolve()
        except OSError:
            return
        if len(rp.parts) < 3 or rp.parts[1] in _SYSTEM_TOP_DIRS:
            return
        if rp == hiker_resolved or hiker_resolved in rp.parents:
            return
        # If a path lives under a capture job's `attempt-N/<subdir>` (e.g. `attempt-1/seeds`
        # whose helper modules read sibling `attempt-1/work/` recordings), promote the RO mount
        # to that `attempt-N` directory so sibling capture recordings are also readable.
        for anc in (rp, *rp.parents):
            if _ATTEMPT_DIR_RE.match(anc.name) and anc != hiker_resolved and hiker_resolved not in anc.parents:
                if len(anc.parts) >= 3 and anc.parts[1] not in _SYSTEM_TOP_DIRS:
                    rp = anc
                break
        candidates.add(rp)

    def _walk(obj):
        if isinstance(obj, dict):
            for k, v in obj.items():
                if isinstance(v, str) and v.startswith("/") and (
                    k in ("dir", "capture_dir", "seed_dir", "workload_dir", "path", "root")
                    or v.endswith((".safetensors", ".pt", ".pth", ".bin", ".npy", ".npz"))
                ):
                    _add_path(v)
                else:
                    _walk(v)
        elif isinstance(obj, list):
            for item in obj:
                _walk(item)

    wl_path = op_dir / "workload.jsonl"
    if wl_path.is_file():
        try:
            for line in wl_path.read_text(encoding="utf-8", errors="replace").splitlines():
                if not line.strip():
                    continue
                try:
                    _walk(json.loads(line))
                except json.JSONDecodeError:
                    continue
        except OSError:
            pass

    for py_name in ("task.py", "eval.py", "reference.py"):
        py_path = op_dir / py_name
        if not py_path.is_file():
            continue
        try:
            text = py_path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        for match in _ABS_PATH_RE.finditer(text):
            _add_path(match.group(1))

    # Prune redundant children already covered by an ancestor in `candidates`.
    ordered = sorted(candidates, key=lambda p: (len(p.parts), str(p)))
    kept: list[Path] = []
    for p in ordered:
        if any(p == k or k in p.parents for k in kept):
            continue
        kept.append(p)
    return [str(p) for p in kept]


def merge_ro_mounts(existing: str, extra: list[str]) -> str:
    parts: list[str] = []
    seen: set[str] = set()
    for raw in [*(existing.split(":") if existing else []), *extra]:
        item = raw.strip()
        if not item:
            continue
        norm = str(Path(item).resolve()) if Path(item).exists() else item
        if norm not in seen:
            seen.add(norm)
            parts.append(item)
    return ":".join(parts)


def claude_settings(hiker, home, extra_env):
    """Hiker's skeleton settings plus non-credential env (e.g. the small/fast model id for a third-party endpoint).
    Credentials and base URL are never written here: Hiker's driver injects them per run from run.yaml/secrets.env."""
    dest = Path(home) / "claude" / "settings.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    skeleton = Path(hiker) / "infra" / "claude-settings.json"
    data = json.loads(dest.read_text()) if dest.exists() else json.loads(skeleton.read_text())
    env = data.setdefault("env", {})
    for k, v in extra_env.items():
        if k.startswith("ANTHROPIC_") and k in ("ANTHROPIC_BASE_URL", "ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_API_KEY"):
            raise ValueError(f"{k} must not go into settings.json (it would override the run's provider)")
        env[k] = v
    dest.write_text(json.dumps(data, indent=2) + "\n")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--cell", required=True, type=Path)
    p.add_argument("--hiker", required=True, type=Path, help="Hiker checkout (the optimizer workspace)")
    p.add_argument("--task", required=True, help="Hiker task id, e.g. Custom/<op>")
    p.add_argument("--gpus", default="", help="comma-separated GPU indices for Hiker's own seed/official evals")
    p.add_argument("--seconds", type=float, required=True, help="budget: the cell's remaining seconds")
    p.add_argument("--reserve", type=float, default=900, help="seconds kept for the final evaluations + collect")
    p.add_argument("--run-yaml", required=True, type=Path, help="template with {task} {gpus_list} {budget}")
    p.add_argument("--secrets", type=Path)
    p.add_argument("--skills-manifest", default="")
    p.add_argument("--seeds-manifest", default="", help="staged seeds_manifest.json from cell_campaign (mandatory for layer cells)")
    p.add_argument("--settings-env", action="append", default=[], help="K=V into the agent's claude settings env")
    p.add_argument("--env", action="append", default=[], help="K=V for the hiker process (HIKER_* etc.)")
    p.add_argument("--run-name", default="hiker-run")
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args(argv)

    run = (a.cell / a.run_name).resolve()
    run.mkdir(parents=True, exist_ok=True)
    # Hiker's ContainerManager mounts {hiker}:{hiker}:ro and overlays -v {mask-runs}:{hiker}/runs;
    # a fresh git clone of Hiker has no runs/ directory (it is gitignored), so runc fails with EROFS
    # unless the mountpoint directory exists first.
    (a.hiker / "runs").mkdir(exist_ok=True)
    budget = max(600, int(a.seconds - a.reserve))
    gpus = [int(g) for g in a.gpus.split(",") if g.strip()]
    (run / "run.yaml").write_text(render(a.run_yaml, {
        "task": a.task, "budget": budget, "gpus_list": json.dumps(gpus) if gpus else "null"}))
    if a.secrets:
        dest = run / "secrets.env"
        dest.write_bytes(Path(a.secrets).read_bytes())
        os.chmod(dest, 0o600)
    home = run / ".agent-home"
    skills = stage_skills(a.skills_manifest, home)
    seeds = stage_seeds(a.seeds_manifest, home)
    claude_settings(a.hiker, home, dict(kv.split("=", 1) for kv in a.settings_env))
    head = subprocess.run(["git", "-C", str(a.hiker), "rev-parse", "HEAD"], capture_output=True, text=True).stdout
    dirty = subprocess.run(["git", "-C", str(a.hiker), "status", "--porcelain", "--", "src", "flows", "infra"],
                           capture_output=True, text=True).stdout
    (run / "e2e-cell.json").write_text(json.dumps({
        "hiker": str(a.hiker), "hiker_head": head.strip(), "hiker_code_dirty": bool(dirty.strip()),
        "task": a.task, "gpus": gpus, "budget_seconds": budget, "skills": skills, "seeds": seeds}, indent=2) + "\n")
    env = dict(os.environ)
    env.update(kv.split("=", 1) for kv in a.env)
    auto_ro = discover_workload_ro_mounts(a.hiker, a.task)
    if auto_ro:
        env["HIKER_EXTRA_RO_MOUNTS"] = merge_ro_mounts(env.get("HIKER_EXTRA_RO_MOUNTS", ""), auto_ro)
    env["PYTHONPATH"] = str(a.hiker / "src") + (":" + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    argv = [sys.executable, "-m", "hiker.cli.main", "run", str(run)]
    print(f"[hiker-cell] {' '.join(argv)} budget={budget}s gpus={gpus} skills={skills} seeds={seeds}", flush=True)
    if auto_ro:
        print(f"[hiker-cell] auto HIKER_EXTRA_RO_MOUNTS += {auto_ro}", flush=True)
    if a.dry_run:
        return 0
    os.chdir(a.hiker)
    os.execve(sys.executable, argv, env)


if __name__ == "__main__":
    sys.exit(main())
