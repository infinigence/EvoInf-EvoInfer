"""Hiker cell launcher: one `hiker run` directory inside a controller cell.

The controller's cell supervisor (``cell_campaign.Campaign``) restarts ``cell.driver.launch`` until the deadline and then
collects with ``cell.driver.result.kind = hiker_ledger``. This helper is what ``launch`` runs::

    python3 -m e2e_harness.hiker.cell --cell {root} --hiker <Hiker checkout> --task {task} --gpus {gpus} \
        --seconds {seconds_left} --run-yaml <template.yaml> --secrets <file KEY=VALUE, 0600> \
        [--skills-manifest {skills_manifest}] [--seeds-manifest {seeds_manifest}] [--env K=V ...]

On every (re)start it

  1. validates the EvoKernel checkout (non-empty skill submodules and required multi-GPU / mount /
     non-root capabilities) before burning any GPU or LLM budget;
  2. generates a run-local ``<cell>/hiker-run/flow/{flow.py, prompts/round.md}`` that binds the
     cell's ``TASK.md``, ``DEVICE.md``, and ``ADDITIONAL.md`` (or legacy ``AGENTS.md``), initializes
     structured cross-round memory (``STATE.md``, ``JOURNAL.md``, ``attempts/``, ``profiles/``,
     ``tools/``), and enforces profiling-first workflow without modifying EvoKernel core code;
  3. writes ``<cell>/hiker-run/run.yaml`` from the experiment's template, injecting ``flow.dir: flow``,
     auto-disabling ``seed_eval`` when ``ops/<task>/timings.csv`` already covers every workload, and
     filling in ``{task}``, ``{gpus_list}``, and ``{budget}``;
  4. installs ``secrets.env`` (mode 0600; keys never go into run.yaml, as Hiker requires);
  5. stages and audits the controller's frozen cell skills into ``hiker-run/.agent-home/claude/skills/<id>/``
     and, when ``--seeds-manifest`` is supplied, stages upstream passing block seeds into
     ``hiker-run/.agent-home/claude/e2etool-seeds/`` plus a focused ``e2etool-layer-seeds`` skill enforcing
     mandatory block-to-layer inheritance and forward-compute-only scope;
  6. records the Hiker version, skill file/byte audit stats, flow/doc bindings, and staged seeds in
     ``hiker-run/e2e-cell.json``;
  7. execs ``hiker run`` from the Hiker checkout (via PYTHONPATH; Hiker is not installed into or modified).

Nothing here talks to a GPU: Hiker's own broker and ``hiker-gpud`` own the leases (the optimizer is
``managed_gpus = True``).
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

from ..startup import check_hiker_repo_capabilities
from ..task_contract import parse_attempt_topics


def render(template, values):
    text = Path(template).read_text()
    for k, v in values.items():
        text = text.replace("{" + k + "}", str(v))
    return text


def hydrate_hiker_skill_submodules(hiker_dir: Path) -> list[str]:
    """Populate empty EvoKernel ``skills/*`` submodule dirs from the local git origin chain.

    ``git clone`` of an EvoKernel checkout leaves submodule directories (e.g. ``skills/KernelWiki``,
    ``skills/iket-profiling-skill``, ``skills/ncu-report-skill``) empty. Walking local ``origin``
    remotes up to 3 hops restores populated skill trees into the isolated cell snapshot before
    preflight runs.
    """
    hiker_dir = Path(hiker_dir).resolve()
    dst_skills = hiker_dir / "skills"
    if not dst_skills.is_dir():
        return []
    empty_dirs = [
        child
        for child in sorted(dst_skills.iterdir())
        if child.is_dir()
        and not child.name.startswith(".")
        and not any(p.is_file() and ".git" not in p.parts for p in child.rglob("*"))
    ]
    if not empty_dirs:
        return []

    # Discover candidate local source repos by following `git remote get-url origin`.
    sources: list[Path] = []
    cur = hiker_dir
    seen = {str(cur)}
    for _ in range(3):
        proc = subprocess.run(
            ["git", "-C", str(cur), "remote", "get-url", "origin"],
            capture_output=True,
            text=True,
        )
        raw = (proc.stdout or "").strip()
        if proc.returncode != 0 or not raw or "://" in raw or raw.startswith("git@"):
            break
        cand = Path(raw).expanduser()
        if not cand.is_absolute():
            cand = (cur / cand).resolve()
        else:
            cand = cand.resolve()
        if str(cand) in seen or not cand.is_dir():
            break
        seen.add(str(cand))
        sources.append(cand)
        cur = cand

    hydrated: list[str] = []
    for dst_child in empty_dirs:
        for src_repo in sources:
            src_child = src_repo / "skills" / dst_child.name
            if not src_child.is_dir():
                continue
            if any(p.is_file() and ".git" not in p.parts for p in src_child.rglob("*")):
                shutil.rmtree(dst_child)
                shutil.copytree(
                    src_child,
                    dst_child,
                    symlinks=True,
                    ignore=shutil.ignore_patterns(".git"),
                )
                hydrated.append(dst_child.name)
                break
    return hydrated


def audit_skill_dirs(root: Path) -> list[dict]:
    """Return file-count and byte-size stats for every skill subdirectory under ``root``."""
    root = Path(root)
    if not root.is_dir():
        return []
    stats = []
    for child in sorted(root.iterdir()):
        if not child.is_dir() or child.name.startswith("."):
            continue
        files = [p for p in child.rglob("*") if p.is_file() and ".git" not in p.parts]
        total_bytes = sum(p.stat().st_size for p in files)
        skill_md = child / "SKILL.md"
        stats.append(
            {
                "id": child.name,
                "file_count": len(files),
                "total_bytes": total_bytes,
                "has_skill_md": skill_md.is_file() and skill_md.stat().st_size > 0,
            }
        )
    return stats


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
        if not src.is_dir():
            raise ValueError(f"staged cell skill directory missing: {src}")
        if dest.exists():
            shutil.rmtree(dest)
        shutil.copytree(src, dest, symlinks=False)
        entry_file = entry.get("entrypoint", "SKILL.md")
        if entry_file != "SKILL.md" and (dest / entry_file).is_file() and not (dest / "SKILL.md").exists():
            shutil.copyfile(dest / entry_file, dest / "SKILL.md")
        non_empty = [p for p in dest.rglob("*") if p.is_file() and p.stat().st_size > 0]
        if not non_empty or ((dest / "SKILL.md").exists() and (dest / "SKILL.md").stat().st_size == 0):
            raise ValueError(
                f"cell skill '{entry['id']}' staged from {src} is empty (no non-empty SKILL.md / files)"
            )
        ids.append(entry["id"])
    return ids


def has_complete_timings_csv(hiker_dir: Path, task_id: str) -> bool:
    """Return True when ``ops/<task>/timings.csv`` records a positive baseline_ms for every workload."""
    op_dir = Path(hiker_dir) / "ops" / task_id
    wl_path = op_dir / "workload.jsonl"
    timings_path = op_dir / "timings.csv"
    if not wl_path.is_file() or not timings_path.is_file():
        return False
    try:
        uuids = [
            str(json.loads(line).get("uuid", "")).strip()
            for line in wl_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    except (OSError, ValueError):
        return False
    if not uuids:
        return False
    recorded: set[str] = set()
    try:
        with timings_path.open(encoding="utf-8") as f:
            for row in csv.DictReader(f):
                key = str(row.get("workload") or row.get("uuid") or row.get("workload_index") or "").strip()
                raw_ms = row.get("baseline_ms")
                if not key or raw_ms is None or str(raw_ms).strip() == "":
                    continue
                val = float(raw_ms)
                if math.isfinite(val) and val > 0:
                    recorded.add(key)
    except (OSError, ValueError):
        return False
    for idx, uid in enumerate(uuids, start=1):
        if str(idx) not in recorded and (not uid or uid not in recorded):
            return False
    return True


def task_required_gpus(hiker_dir: Path, task_id: str) -> int:
    """Read optional ``gpus`` from ``ops/<task>/definition.json`` (default 1)."""
    defn = Path(hiker_dir) / "ops" / task_id / "definition.json"
    if not defn.is_file():
        return 1
    try:
        data = json.loads(defn.read_text(encoding="utf-8"))
        val = int(data.get("gpus", 1))
        return val if val >= 1 else 1
    except (OSError, ValueError, TypeError):
        return 1


def inject_run_yaml_overrides(
    yaml_text: str,
    *,
    flow_dir: str | None = None,
    seed_eval: bool | None = None,
) -> str:
    """Safely inject ``flow.dir`` and/or ``seed_eval`` into rendered ``run.yaml`` without PyYAML."""
    lines = yaml_text.splitlines()
    if flow_dir:
        flow_idx = None
        flow_indent = 0
        has_dir = False
        for i, line in enumerate(lines):
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            indent = len(line) - len(line.lstrip(" "))
            if flow_idx is None:
                if indent == 0 and stripped.startswith("flow:"):
                    flow_idx = i
                    flow_indent = indent
            else:
                if indent <= flow_indent:
                    break
                if re.match(r"^dir\s*:", stripped):
                    has_dir = True
                    break
        if flow_idx is not None and not has_dir:
            # Match child indentation of the flow block (default 2 spaces).
            child_indent = "  "
            for j in range(flow_idx + 1, len(lines)):
                s = lines[j].strip()
                if not s or s.startswith("#"):
                    continue
                ind = len(lines[j]) - len(lines[j].lstrip(" "))
                if ind > flow_indent:
                    child_indent = " " * ind
                break
            lines.insert(flow_idx + 1, f"{child_indent}dir: {flow_dir}")

    if seed_eval is not None:
        val_str = "true" if seed_eval else "false"
        replaced = False
        for i, line in enumerate(lines):
            if re.match(r"^\s*seed_eval\s*:", line):
                prefix = line[: len(line) - len(line.lstrip(" "))]
                lines[i] = f"{prefix}seed_eval: {val_str}"
                replaced = True
                break
        if not replaced:
            lines.append(f"seed_eval: {val_str}")
    return "\n".join(lines) + "\n"


_DEFAULT_ATTEMPT_TOPICS = (
    ("compute", "Core compute kernels (GEMM / attention / MMA / CuTe-DSL / CUDA / Triton)"),
    ("memory", "Memory layout, coalescing, shared-memory / TMEM staging, vectorization"),
    ("fusion", "Prologue / epilogue / cross-op fusion and intermediate buffer elimination"),
    ("structure", "Persistent scheduling, tile / warp specialization, CUDA graph & launch overhead"),
    ("measurement", "Profiling records (NCU / IKET / nsys) and local A/B microbenchmark notes"),
)


def write_cell_flow(
    run_dir: Path,
    task_id: str,
    *,
    e2e_dir: Path | None = None,
    seeds_manifest: Path | None = None,
    bench_assets: str | Path | None = None,
) -> dict:
    """Generate a run-local EvoKernel flow (`flow/flow.py` + `flow/prompts/round.md`).

    Binds the cell's ``TASK.md``, ``DEVICE.md``, and ``ADDITIONAL.md`` (or legacy ``AGENTS.md``)
    into every round prompt and initializes structured cross-round memory under ``state/``
    (``STATE.md``, ``JOURNAL.md``, ``attempts/SKILL.md``, ``attempts/topics/``, ``profiles/``,
    ``tools/``) with zero edits to EvoKernel's core source.
    """
    run_dir = Path(run_dir).resolve()
    e2e = Path(e2e_dir).resolve() if e2e_dir else (run_dir / "e2e")
    flow_root = run_dir / "flow"
    prompts_dir = flow_root / "prompts"
    prompts_dir.mkdir(parents=True, exist_ok=True)

    task_md = e2e / "TASK.md"
    device_md = e2e / "DEVICE.md"
    additional_md = e2e / "ADDITIONAL.md"
    agents_md = e2e / "AGENTS.md"

    doc_entries = []
    if task_md.is_file():
        doc_entries.append(("TASK.md", str(task_md), "Complete operator/layer contract, scoring, workloads, and binding rules"))
    if device_md.is_file():
        doc_entries.append(("DEVICE.md", str(device_md), "Hardware architecture, EvoKernel GPU usage, and NCU/IKET/nsys profiling handbook"))
    if additional_md.is_file():
        doc_entries.append(("ADDITIONAL.md", str(additional_md), "Task-specific profiling focus, attempt topics, and dynamic tuning guidance"))
    if not device_md.is_file() and agents_md.is_file():
        doc_entries.append(("AGENTS.md", str(agents_md), "Cell operating rules, environment, and benchmarking instructions"))

    # Parse attempt topics from ADDITIONAL.md (or legacy AGENTS.md) to seed state/attempts/SKILL.md.
    topic_source = ""
    if additional_md.is_file():
        topic_source = additional_md.read_text(encoding="utf-8", errors="replace")
    elif agents_md.is_file():
        topic_source = agents_md.read_text(encoding="utf-8", errors="replace")
    topics = parse_attempt_topics(topic_source)
    if not topics:
        topics = list(_DEFAULT_ATTEMPT_TOPICS)
    elif not any(t[0] == "measurement" for t in topics):
        topics.append(("measurement", "Profiling records (NCU / IKET / nsys) and local A/B microbenchmark notes"))

    topics_table = "\n".join(
        f"| `{tid}` | `topics/{tid}.md` | {desc.replace('|', '/')} |"
        for tid, desc in topics
    )

    # Check if this is a layer stage with upstream block results (and optional receipt requirement).
    layer_block_seeds = []
    require_inherit_receipt = False
    if seeds_manifest and Path(seeds_manifest).is_file():
        try:
            sm = json.loads(Path(seeds_manifest).read_text(encoding="utf-8"))
            if sm.get("stage") == "layer":
                layer_block_seeds = [e for e in (sm.get("entries") or []) if e.get("is_block_seed")]
                require_inherit_receipt = bool(sm.get("require_layer_seed_inheritance", False))
        except (OSError, ValueError):
            pass

    read_first_lines = ["1. EvoKernel task brief: `{{SPEC_PATH}}`"]
    step = 2
    for label, path_str, desc in doc_entries:
        read_first_lines.append(f"{step}. **`{label}`** (`{path_str}`): {desc} (**required reading in full**)")
        step += 1
    read_first_lines.append(
        f"{step}. Installed skills in your agent home: `hiker-framework`, `KernelWiki`, "
        "`ncu-report-skill`, `iket-profiling`, and `hiker-e2e` (use them actively for kernel design and profiling!)"
    )
    step += 1
    read_first_lines.extend(
        [
            f"{step}. Cross-round memory:",
            "   - `{{STATE_DIR}}/STATE.md` (current best solution, active bottleneck, ruled-out directions)",
            "   - `{{STATE_DIR}}/JOURNAL.md` (read the last 2-3 entries)",
            "   - `{{STATE_DIR}}/attempts/SKILL.md` (index of all attempts; read ONLY `topics/<topic>.md` for your current direction)",
        ]
    )

    layer_seed_block = ""
    if layer_block_seeds:
        seed_lines = []
        for e in layer_block_seeds:
            cands = e.get("candidates") or []
            cand_note = f", {len(cands)} passing candidate(s) under `candidates/`" if cands else ""
            seed_lines.append(
                f"- `{e['name']}` — source=`{e['source']}`, best submission_id=`{e['submission_id']}`, "
                f"all_geomean={e.get('all_geomean', 'unknown')}{cand_note} (`~/.claude/e2etool-seeds/{e['name']}/`)"
            )
        seed_bullets = "\n".join(seed_lines)
        receipt_note = (
            "\nCopy `~/.claude/e2etool-seeds/inherited_seeds.template.json` to `{{SUBMIT_DIR}}/inherited_seeds.json` "
            "(NEVER hand-type `submission_id` hashes!) and keep it committed in your submission before `hiker submit`.\n"
            if require_inherit_receipt
            else "\nSelect and compose the best-performing compatible block kernels as your starting point, "
            "then add cross-block and collective optimizations on top (see `ADDITIONAL.md` and `~/.claude/e2etool-seeds/SEEDS.md`).\n"
        )
        layer_seed_block = (
            "\n## Upstream Block Results (Layer Starting Point)\n\n"
            "All passing upstream `block.*` results are mounted read-only under `~/.claude/e2etool-seeds/` "
            "(full index in `~/.claude/e2etool-seeds/SEEDS.md` and `ADDITIONAL.md`):\n"
            f"{seed_bullets}\n"
            f"{receipt_note}"
        )

    assets_line = ""
    if bench_assets and str(bench_assets).strip():
        assets_line = (
            f"\n- **Read-only task assets (`bench_assets`)**: `{bench_assets}` "
            "(lightweight `capture/`, `baselines/`, `references/`, `docs/`; model weights are read on demand from the read-only checkpoint — never copy weights or dumps into `submit/` or `state/`)."
        )

    round_md = f"""You are an autonomous GPU kernel optimization agent named **{{{{AGENT_NAME}}}}** optimizing **`{task_id}`**. This is round **{{{{ROUND}}}}**.

## Read these first (MANDATORY)

{chr(10).join(read_first_lines)}

Your working directory is `{{{{SUBMIT_DIR}}}}`. Keep deliverables (`kernel.py`, helper `.py` modules, `solution.json`{', `inherited_seeds.json`' if (layer_block_seeds and require_inherit_receipt) else ''}) clean inside `{{{{SUBMIT_DIR}}}}`.
{layer_seed_block}
## EvoKernel GPU & Profiling Workflow

- **Profile first, then optimize**: before writing or tuning a kernel, run `ncu` / `run-iket` / `nsys` (exact commands & exit codes in `DEVICE.md`) on representative widest and narrowest workloads to identify the real bottleneck (memory bandwidth, compute/TC utilization, launch overhead, register spills, or sync bubbles).{assets_line}
- **GPU execution via EvoKernel (`hiker`)**:
  - Profiling & microbenchmarks: `hiker gpu-run -o $PWD/../state/logs/<name>.log --timeout 1800 <cmd...>` (**always pass `-o` with an absolute path under the task dir; NEVER put `--` before `<cmd>`!**)
  - Fast iteration: `hiker selftest --quick --timeout 1800`
  - Full verification: `hiker selftest --full --timeout 3000`
  - Official submission: `hiker submit -m "what changed and measured speedup"` (**do NOT block with `--wait`**; continue working while the broker scores asynchronously and check `hiker status [ticket]` later)
- **Workspace hygiene**: write profiling outputs under `{{{{STATE_DIR}}}}/profiles/` (new dir per run; run `ncu`/`run-iket`/`nsys` separately) and helper/A-B scripts under `{{{{STATE_DIR}}}}/tools/` (outside `{{{{SUBMIT_DIR}}}}` so `hiker submit` archives stay small and clean). Summarize large traces to markdown and delete raw multi-GB blobs after reading.
- **Measurement & attempts log discipline**: verify correctness and A/B speedup on >= 6 representative points before keeping a change; keep only improvements exceeding the noise-calibrated keep threshold in `TASK.md`; append every decided attempt (`idea / change / measurement / verdict / lesson`) to `{{{{STATE_DIR}}}}/attempts/topics/<topic>.md` and add one row to `{{{{STATE_DIR}}}}/attempts/SKILL.md`.

## Hard Rules (binding)

- **Single stream & stateless**: execute strictly on the caller's current stream (no extra `torch.cuda.Stream`, no cross-call event pipelining, no call-count/parity state) unless explicitly authorized in `TASK.md`.
- **Forward-compute-only & CUDA-graph capturable**: optimize only forward-pass compute (and in-layer collectives for `layer`); never mutate read-only input tensors or frozen task files.

## Budget for this round

**This round is capped at {{{{ROUND_HUMAN}}}}**; when the cap is hit the process is terminated (it does not wait for the whole task budget).
Task budget remaining: {{{{REMAINING_HUMAN}}}} (total {{{{BUDGET_HUMAN}}}}). **Leave at least 5 minutes before the cap to wrap up.**

## Submission status

{{{{SUBMIT_STATUS}}}}

## Round conventions (ralph_loop)

Each round is a fresh process; **the only cross-round memory is `{{{{STATE_DIR}}}}/`** plus git history in `{{{{SUBMIT_DIR}}}}`.

- **Start of round**: run `git status` and `git log --oneline -5`, read `STATE.md`, `attempts/SKILL.md`, and the relevant topic file, then continue from the current best.
- **End of round (mandatory, even if unfinished)**:
  1. Ensure `{{{{SUBMIT_DIR}}}}` holds the **verified best version** (roll back broken/slower edits; remove giant trace blobs from `{{{{SUBMIT_DIR}}}}`);
  2. Update `{{{{STATE_DIR}}}}/STATE.md` (overwrite concisely with current best, active bottleneck, ruled-out directions, next steps);
  3. Update `{{{{STATE_DIR}}}}/attempts/SKILL.md` and `{{{{STATE_DIR}}}}/attempts/topics/<topic>.md`;
  4. Append `### Round {{{{ROUND}}}} (UTC) -- one-line conclusion` to `{{{{STATE_DIR}}}}/JOURNAL.md`.
"""

    state_init = (
        f"# STATE -- current best solution and conclusions (`{task_id}`)\n\n"
        "<!-- Cross-round memory. Overwrite concisely at the end of each round. -->\n\n"
        "## Current implementation\n"
        "Not started yet. Read TASK.md, DEVICE.md, and ADDITIONAL.md completely first.\n\n"
        "## Best official score\n"
        "(none yet -- pass all workloads first, then beat baseline > 1.0x geomean)\n\n"
        "## Active bottleneck / profile evidence\n"
        "(none yet -- profile representative wide and narrow workloads with NCU / IKET / nsys)\n\n"
        "## Ruled out / dead ends\n"
        "(none)\n\n"
        "## Next steps\n"
        "1. Read `task/SPEC.md` and the mandatory cell docs (`TASK.md`, `DEVICE.md`, `ADDITIONAL.md`).\n"
        "2. Profile the baseline/starting kernel with NCU / IKET / nsys via `hiker gpu-run`.\n"
        "3. Implement targeted optimizations, verify with `hiker selftest --quick` and `--full`, and submit via `hiker submit`.\n"
    )
    journal_init = (
        f"# JOURNAL -- per-round log (`{task_id}`)\n\n"
        "<!-- Append one entry per round: ### Round N (UTC) -- one-line conclusion;\n"
        "     body: changes / data / conclusion / next steps. -->\n"
    )
    attempts_index_init = (
        "---\n"
        f"name: {re.sub(r'[^a-z0-9_-]+', '-', task_id.lower()).strip('-')}-attempts\n"
        f"description: Structured index of optimization attempts on {task_id}.\n"
        "---\n\n"
        f"# {task_id} Attempts Index\n\n"
        "Read this index at the start of every round, then read ONLY `topics/<topic>.md` for the direction\n"
        "you are working on. Append every decided attempt (kept, tie, slower, incorrect, abandoned) to its\n"
        "topic file and add one row below. Never edit or delete older entries.\n\n"
        "## Current Best\n"
        "- Commit: (none yet)\n"
        "- Official score (`score_mean` / `speedup_vs_baseline_geomean`): (none yet)\n\n"
        "## Official Submissions\n"
        "| Ticket | Commit | Passed | score_mean | geomean | Notes |\n"
        "|---|---|---:|---:|---:|---|\n\n"
        "## Topics\n"
        "| Topic | File | Focus |\n"
        "|---|---|---|\n"
        f"{topics_table}\n\n"
        "## Attempts\n"
        "| ID | UTC | Topic | Title | Verdict |\n"
        "|---|---|---|---|---|\n"
    )

    flow_py = f'''"""Run-local EvoKernel ralph_loop generated by e2e_harness.hiker.cell for {task_id}."""

from hiker import util
from hiker.flow import Flow, TaskHandle

STATE_INIT = {state_init!r}

JOURNAL_INIT = {journal_init!r}

ATTEMPTS_INDEX_INIT = {attempts_index_init!r}


class RalphLoop(Flow):
    name = "ralph_loop"

    def run(self, task: TaskHandle) -> None:
        task.ensure_state("STATE.md", STATE_INIT)
        task.ensure_state("JOURNAL.md", JOURNAL_INIT)
        (task.state_dir / "attempts" / "topics").mkdir(parents=True, exist_ok=True)
        (task.state_dir / "profiles").mkdir(parents=True, exist_ok=True)
        (task.state_dir / "tools").mkdir(parents=True, exist_ok=True)
        (task.state_dir / "logs").mkdir(parents=True, exist_ok=True)
        task.ensure_state("attempts/SKILL.md", ATTEMPTS_INDEX_INIT)
        agent = task.agents[0]
        n = 0
        while task.budget.remaining > self.min_round_secs:
            n += 1
            rt = self.round_timeout(task)
            prompt = task.render(
                "round.md",
                ROUND=n,
                AGENT_NAME=agent.name,
                ROUND_HUMAN=util.human_secs(rt),
            )
            task.round(agent, prompt, timeout=rt)
            if task.idle_streak >= self.max_idle:
                task.log(f"{{task.idle_streak}} consecutive rounds with no changes, converged")
                return task.finish("converged")
            if agent.fail_streak >= int(self.cfg.get("max_infra_streak", 30)):
                return task.finish("infra_failure")
        task.finish("budget_exhausted")
'''

    (flow_root / "flow.py").write_text(flow_py, encoding="utf-8")
    (prompts_dir / "round.md").write_text(round_md, encoding="utf-8")
    return {
        "flow_dir": str(flow_root),
        "docs": {label: path_str for label, path_str, _ in doc_entries},
        "topics": [t[0] for t in topics],
        "layer_block_seeds": [e["name"] for e in layer_block_seeds],
        "require_layer_seed_inheritance": require_inherit_receipt,
    }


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
        require_receipt = bool(manifest.get("require_layer_seed_inheritance", False))
        template_payload = [
            {
                "name": e["name"],
                "source": e["source"],
                "submission_id": e["submission_id"],
                "status": "inherited",
            }
            for e in block_entries
        ]
        if require_receipt:
            (dest_root / "inherited_seeds.template.json").write_text(
                json.dumps(template_payload, indent=2) + "\n"
            )
        skill_dir = Path(home) / "claude" / "skills" / "e2etool-layer-seeds"
        skill_dir.mkdir(parents=True, exist_ok=True)
        lines = [
            "---",
            "name: e2etool-layer-seeds",
            "description: Upstream block results staged for layer tuning and forward-compute-only scope.",
            "---",
            "",
            "# Upstream Block Results (Layer Stage)",
            "",
            "All passing upstream block results are staged read-only under `~/.claude/e2etool-seeds/` "
            "(index: `SEEDS.md`, `seeds_manifest.json`).",
            "",
            "## 1. Select & Compose Best Upstream Block Kernels",
            (
                "You **MUST** start from and compose EVERY passing upstream `block.*` winner below into the layer kernel."
                if require_receipt
                else "Inspect all mounted upstream `block.*` results (best + ranked passing `candidates/`) below and "
                "select/compose the fastest compatible block kernels as your layer starting point."
            ),
            "**NEVER** throw away verified block wins by starting blindly from unoptimized `reference.py`:",
            "",
        ]
        for entry in block_entries:
            lines.append(
                f"- `~/.claude/e2etool-seeds/{entry['name']}/` — "
                f"source=`{entry['source']}`, best submission_id=`{entry['submission_id']}`, "
                f"all_geomean={entry.get('all_geomean', 'unknown')}"
            )
            for sc in entry.get("candidates") or []:
                lines.append(
                    f"  - candidate rank #{sc['rank']}: `~/.claude/e2etool-seeds/{sc['rel_dir']}/` "
                    f"(geomean={sc['all_geomean']}, id=`{sc['submission_id']}`)"
                )
        if require_receipt:
            lines.extend(
                [
                    "",
                    "Copy `~/.claude/e2etool-seeds/inherited_seeds.template.json` to `inherited_seeds.json` in your submission root (do **NOT** hand-type `submission_id` hashes!) and update `status`/`reason` as needed:",
                    "```json",
                    json.dumps(template_payload, indent=2),
                    "```",
                    'Allowed `status` values: `"inherited"`, `"superseded"` (replaced by a superior fused kernel), or `"rejected"` (tried in the layer and reverted due to verified incompatibility/regression). Both `"superseded"` and `"rejected"` require a concrete non-empty `"reason"`.',
                ]
            )
        lines.extend(
            [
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
    p.add_argument("--bench-assets", default="", help="canonical read-only benchmark assets directory")
    p.add_argument("--no-flow", action="store_true", help="skip generating run-local flow/{flow.py,prompts/round.md}")
    p.add_argument(
        "--allow-empty-hiker-skills",
        action="store_true",
        help="bypass fail-fast check for empty skill directories under <hiker>/skills/",
    )
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args(argv)

    run = (a.cell / a.run_name).resolve()
    run.mkdir(parents=True, exist_ok=True)
    # Hiker's ContainerManager mounts {hiker}:{hiker}:ro and overlays -v {mask-runs}:{hiker}/runs;
    # a fresh git clone of Hiker has no runs/ directory (it is gitignored), so runc fails with EROFS
    # unless the mountpoint directory exists first.
    (a.hiker / "runs").mkdir(exist_ok=True)

    env = dict(os.environ)
    env.update(kv.split("=", 1) for kv in a.env)

    # Canonical lightweight read-only task assets directory (--bench-assets or E2E_BENCH_ASSETS_DIR).
    bench_assets = a.bench_assets or env.get("E2E_BENCH_ASSETS_DIR", "")
    resolved_assets = ""
    if bench_assets and Path(bench_assets).is_dir():
        resolved_assets = str(Path(bench_assets).resolve())
        env["E2E_BENCH_ASSETS_DIR"] = resolved_assets
        if not env.get("HIKER_BENCH_REPO"):
            env["HIKER_BENCH_REPO"] = resolved_assets
        elif str(Path(env["HIKER_BENCH_REPO"]).resolve()) != resolved_assets:
            env["HIKER_EXTRA_RO_MOUNTS"] = merge_ro_mounts(
                env.get("HIKER_EXTRA_RO_MOUNTS", ""), [resolved_assets]
            )

    auto_ro = discover_workload_ro_mounts(a.hiker, a.task)
    if auto_ro:
        env["HIKER_EXTRA_RO_MOUNTS"] = merge_ro_mounts(env.get("HIKER_EXTRA_RO_MOUNTS", ""), auto_ro)

    # Restore any empty git-submodule skill trees from local origin snapshots before preflight.
    hydrated_skills = hydrate_hiker_skill_submodules(a.hiker)
    if hydrated_skills:
        print(f"[hiker-cell] hydrated empty skill submodules from origin: {hydrated_skills}", flush=True)

    # Fail-fast preflight on EvoKernel checkout (empty skill submodules & required patches).
    req_gpus = task_required_gpus(a.hiker, a.task)
    cap_problems = check_hiker_repo_capabilities(
        a.hiker,
        require_multi_gpu=req_gpus > 1,
        require_extra_ro_mounts=bool(env.get("HIKER_EXTRA_RO_MOUNTS")),
        require_non_root=bool(env.get("HIKER_CONTAINER_USER")),
        check_skills=not a.allow_empty_hiker_skills,
    )
    if cap_problems:
        raise ValueError("EvoKernel preflight failed:\n- " + "\n- ".join(cap_problems))

    flow_meta = None
    if not a.no_flow:
        flow_meta = write_cell_flow(
            run,
            a.task,
            e2e_dir=run / "e2e",
            seeds_manifest=Path(a.seeds_manifest) if a.seeds_manifest else None,
            bench_assets=resolved_assets or None,
        )

    timings_complete = has_complete_timings_csv(a.hiker, a.task)
    budget = max(600, int(a.seconds - a.reserve))
    gpus = [int(g) for g in a.gpus.split(",") if g.strip()]
    rendered_yaml = render(
        a.run_yaml,
        {
            "task": a.task,
            "budget": budget,
            "gpus_list": json.dumps(gpus) if gpus else "null",
            "flow_dir": "flow",
            "seed_eval": "false" if timings_complete else "true",
        },
    )
    rendered_yaml = inject_run_yaml_overrides(
        rendered_yaml,
        flow_dir="flow" if flow_meta is not None else None,
        seed_eval=False if timings_complete else None,
    )
    (run / "run.yaml").write_text(rendered_yaml)

    if a.secrets:
        dest = run / "secrets.env"
        dest.write_bytes(Path(a.secrets).read_bytes())
        os.chmod(dest, 0o600)
    home = run / ".agent-home"
    skills = stage_skills(a.skills_manifest, home)
    seeds = stage_seeds(a.seeds_manifest, home)
    claude_settings(a.hiker, home, dict(kv.split("=", 1) for kv in a.settings_env))
    staged_skill_stats = audit_skill_dirs(home / "claude" / "skills")
    hiker_skill_stats = audit_skill_dirs(a.hiker / "skills")
    head = subprocess.run(["git", "-C", str(a.hiker), "rev-parse", "HEAD"], capture_output=True, text=True).stdout
    dirty = subprocess.run(["git", "-C", str(a.hiker), "status", "--porcelain", "--", "src", "flows", "infra"],
                           capture_output=True, text=True).stdout
    (run / "e2e-cell.json").write_text(json.dumps({
        "hiker": str(a.hiker),
        "hiker_head": head.strip(),
        "hiker_code_dirty": bool(dirty.strip()),
        "task": a.task,
        "task_gpus": req_gpus,
        "gpus": gpus,
        "budget_seconds": budget,
        "timings_csv_complete": timings_complete,
        "seed_eval_disabled": timings_complete,
        "bench_assets": resolved_assets or None,
        "flow": flow_meta,
        "skills": skills,
        "staged_skill_stats": staged_skill_stats,
        "hiker_skill_stats": hiker_skill_stats,
        "seeds": seeds,
    }, indent=2) + "\n")
    env["PYTHONPATH"] = str(a.hiker / "src") + (":" + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    argv = [sys.executable, "-m", "hiker.cli.main", "run", str(run)]
    print(
        f"[hiker-cell] {' '.join(argv)} budget={budget}s gpus={gpus} skills={skills} seeds={seeds} "
        f"flow={'flow' if flow_meta else 'default'} timings_complete={timings_complete}",
        flush=True,
    )
    if auto_ro:
        print(f"[hiker-cell] auto HIKER_EXTRA_RO_MOUNTS += {auto_ro}", flush=True)
    if a.dry_run:
        return 0
    os.chdir(a.hiker)
    os.execve(sys.executable, argv, env)


if __name__ == "__main__":
    sys.exit(main())
