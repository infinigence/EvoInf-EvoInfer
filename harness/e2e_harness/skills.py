"""Explicit, hashed skill bundles shared by stage agents and native tuning cells."""

from __future__ import annotations

import hashlib
import re
import shutil
import uuid
from pathlib import Path

from .config import digest, read_json, write_json

SKILL_ROLES = ("task", "precision", "workload", "dump")


def normalize_skills(cfg, root):
    skills = cfg.setdefault("skills", {})
    skills.setdefault("cell", [])
    build = skills.setdefault("task_build", {})
    if set(build) - set(SKILL_ROLES):
        raise ValueError("task_build roles must be task/precision/workload/dump")
    size = skills.setdefault("max_bytes", 64 * 1024 * 1024)
    if type(size) is not int or size < 1:
        raise ValueError("skills.max_bytes must be positive")
    seen = set()
    for _scope, _role, entries in skill_groups(cfg):
        if not isinstance(entries, list):
            raise ValueError("skill selections must be lists")
        for item in entries:
            name = item.get("id", "")
            if not re.fullmatch(r"[A-Za-z0-9_-]+", name) or name in seen:
                raise ValueError("skill IDs must be unique and path-safe across all roles")
            seen.add(name)
            path = Path(item["path"]).expanduser()
            item["path"] = str((root / path).absolute())
            entry = item.setdefault("entrypoint", "SKILL.md")
            if Path(entry).is_absolute() or ".." in Path(entry).parts:
                raise ValueError("skill entrypoint must stay inside its bundle")
            # File existence is checked when freezing, so plan/init work without runtime assets.


def skill_groups(cfg):
    skills = cfg.get("skills", {})
    yield "cell", "tuning", skills.get("cell", [])
    for role in SKILL_ROLES:
        yield "task_build", role, skills.get("task_build", {}).get(role, [])


def skill_file_digest(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def skill_tree_files(root):
    root = Path(root)
    if root.is_symlink() or not root.is_dir():
        raise ValueError(f"skill root must be a real directory: {root}")
    files = {}
    for path in sorted(root.rglob("*")):
        rel = path.relative_to(root)
        if any(x in (".git", ".venv", "__pycache__") for x in rel.parts):
            continue
        if path.is_symlink():
            raise ValueError(f"skill symlinks are not portable: {path}")
        if path.is_file():
            files[rel.as_posix()] = skill_file_digest(path)
        elif not path.is_dir():
            raise ValueError(f"skill contains special file: {path}")
    return files


def verify_skill_manifest(manifest):
    entries = manifest["entries"]
    for entry in entries:
        files = skill_tree_files(entry["path"])
        if files != entry["files"] or digest(files) != entry["sha256"]:
            raise ValueError(f"skill snapshot changed: {entry['id']}")
        if entry["entrypoint"] not in files:
            raise ValueError(f"missing skill entrypoint: {entry['id']}")
    expected = digest([{k: v for k, v in e.items() if k != "path"} for e in entries])
    if manifest["sha256"] != expected:
        raise ValueError("skill manifest identity changed")
    return manifest


def freeze_skills(cfg, destination):
    destination = Path(destination).resolve()
    manifest_path = destination / "manifest.json"
    selection_sha = digest(cfg.get("skills", {}))
    if manifest_path.exists():
        manifest = read_json(manifest_path)
        if manifest.get("selection_sha") != selection_sha:
            raise ValueError("skill selections changed: use a fresh run directory")
        return verify_skill_manifest(manifest)
    staging = destination.with_name(destination.name + ".staging-" + uuid.uuid4().hex)
    staging.mkdir(parents=True)
    entries, total = [], 0
    try:
        for scope, role, specs in skill_groups(cfg):
            for spec in specs:
                source = Path(spec["path"])
                if source.is_symlink() or not source.exists():
                    raise ValueError(f"missing or symlink skill source: {source}")
                target = staging / spec["id"]
                if source.is_file():
                    total += source.stat().st_size
                else:
                    total += sum((source / f).stat().st_size for f in skill_tree_files(source))
                if total > cfg.get("skills", {}).get("max_bytes", 64 * 1024 * 1024):
                    raise ValueError("skill bundle exceeds skills.max_bytes")
                if source.is_file():
                    target.mkdir()
                    shutil.copy2(source, target / source.name)
                    entrypoint = source.name
                else:
                    shutil.copytree(
                        source,
                        target,
                        ignore=shutil.ignore_patterns(".git", ".venv", "__pycache__"),
                    )
                    entrypoint = spec.get("entrypoint", "SKILL.md")
                files = skill_tree_files(target)
                if entrypoint not in files:
                    raise ValueError(f"skill entrypoint missing: {source}/{entrypoint}")
                entries.append(
                    {
                        "id": spec["id"],
                        "scope": scope,
                        "role": role,
                        "path": str(destination / spec["id"]),
                        "entrypoint": entrypoint,
                        "files": files,
                        "sha256": digest(files),
                    }
                )
        manifest = {
            "schema_version": 1,
            "selection_sha": selection_sha,
            "entries": entries,
            "sha256": digest([{k: v for k, v in e.items() if k != "path"} for e in entries]),
        }
        write_json(staging / "manifest.json", manifest)
        staging.rename(destination)
        return verify_skill_manifest(manifest)
    finally:
        if staging.exists():
            shutil.rmtree(staging)


def stage_skills(manifest, stage, folder):
    entries = []
    for entry in manifest["entries"]:
        if entry["scope"] == "cell":
            use = stage not in ("discover", "baseline", "capture", "round", "e2e")
        else:
            use = stage in ("discover", "baseline", "capture") or (
                entry["role"] == "precision" and stage in ("integrate", "round", "e2e")
            )
        if use:
            entries.append(entry)
    selected = {
        "schema_version": 1,
        "entries": entries,
        "sha256": digest([{k: v for k, v in e.items() if k != "path"} for e in entries]),
    }
    path = Path(folder) / "skills.json"
    write_json(path, selected)
    return str(path), selected
