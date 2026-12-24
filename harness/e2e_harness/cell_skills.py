"""Portable skill staging. No optimizer, hardware, container or third-party dependencies."""

from __future__ import annotations

import hashlib
import json
import re
import shutil
from pathlib import Path

from .cell_driver import append_dynamic_guidance


def install_cell_skills(manifest_path, cell, visible_root):
    """Copy an explicit skill manifest into a cell; usable without an optimizer or Docker for testing."""
    if manifest_path is None:
        return None
    if not Path(visible_root).is_absolute() or ".." in Path(visible_root).parts:
        raise ValueError("visible_root must be an absolute cell path")
    visible_root = visible_root.rstrip("/")
    manifest = json.loads(Path(manifest_path).read_text())

    def stable(value):
        return hashlib.sha256(
            json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()
        ).hexdigest()

    identity = stable([{k: v for k, v in e.items() if k != "path"} for e in manifest["entries"]])
    if identity != manifest["sha256"]:
        raise ValueError("cell skills manifest identity mismatch")
    cell = Path(cell).resolve()
    target = cell / ".e2etool-skills"
    if target.exists():
        raise ValueError("use a fresh cell for skill staging; existing bundle is never overwritten")
    target.mkdir(parents=True)
    installed, seen = [], set()
    for entry in manifest["entries"]:
        name = entry["id"]
        if not re.fullmatch(r"[A-Za-z0-9_-]+", name) or name in seen:
            raise ValueError("invalid/duplicate cell skill ID")
        seen.add(name)
        source = Path(entry["path"])
        if source.is_symlink() or not source.is_dir():
            raise ValueError("cell skill source is not a real directory")
        actual = {}
        for item in sorted(source.rglob("*")):
            rel = item.relative_to(source)
            if any(x in (".git", ".venv", "__pycache__") for x in rel.parts) or item.suffix in (".pyc", ".pyo"):
                continue
            if item.is_symlink():
                raise ValueError("cell skills cannot contain symlinks")
            if item.is_file():
                actual[rel.as_posix()] = hashlib.sha256(
                    item.read_bytes()
                ).hexdigest()
        if (
            actual != entry["files"]
            or stable(actual) != entry["sha256"]
            or entry["entrypoint"] not in actual
        ):
            raise ValueError("cell skill files changed or entrypoint missing")
        shutil.copytree(source, target / name, ignore=shutil.ignore_patterns(".git", ".venv", "__pycache__", "*.pyc", "*.pyo"))
        copied = {
            rel: hashlib.sha256((target / name / rel).read_bytes()).hexdigest() for rel in actual
        }
        if copied != actual:
            raise ValueError("cell skill copy changed")
        installed.append({**entry, "path": f"{visible_root}/.e2etool-skills/{name}"})
    local = {**manifest, "entries": installed}
    (target / "manifest.json").write_text(json.dumps(local, ensure_ascii=False, indent=2))
    index = [
        "# Skills supplied for this cell",
        "",
        "Read these entrypoints and their bundled references before tuning. Preserve frozen task/checker contracts.",
        "",
    ]
    index += [
        f"- {e['id']} ({e['scope']}/{e['role']}): {e['path']}/{e['entrypoint']} [sha256={e['sha256']}]"
        for e in installed
    ]
    (target / "INDEX.md").write_text("\n".join(index) + "\n")
    append_dynamic_guidance(
        cell,
        "Campaign skills",
        f"Read {visible_root}/.e2etool-skills/INDEX.md before executing this task. "
        "Bundles are read-only.",
    )
    (Path(cell) / "skill-staging.json").write_text(
        json.dumps({"sha256": identity, "entries": installed}, ensure_ascii=False, indent=2)
    )
    return target
