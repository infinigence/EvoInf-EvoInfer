"""Deterministic block/layer/route stage: one tuning cell held up for its wall clock.

The experiment says what a cell is (`cell.driver`): where it comes from (a git seed or an
empty directory), which files to render into it, how to prepare and launch it, where the
agents read TASK.md, when it is done, and how its judged best is collected. The harness
delivers the frozen task's TASK.md / AGENTS.md and the operator seeds, preflights the cell,
keeps the launch alive until the deadline (restart on exit, continue an early done marker,
pause while every agent API fails, reap orphaned CLIs, prune scratch), then turns the
collected best into the stage result. No LLM drives it.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path

DONE_SLACK_S = 600


@dataclass(frozen=True)
class Watch:
    now: float
    deadline: float
    launcher_alive: bool
    done: bool
    rounds_gained: int
    idle_exits: int = 0
    result_ok: bool = False
    fast_crashes: int = 0


def decide(w, driver, can_probe):
    """One supervisor tick: finish, crash_stop, continue, wait, stop, start, pause or tick."""
    left = w.deadline - w.now
    if not w.launcher_alive and (w.result_ok or w.idle_exits >= driver["fast_rounds"]):
        return "finish"
    max_crashes = int(driver.get("max_fast_crashes", 0) or 0)
    if not w.launcher_alive and max_crashes > 0 and w.fast_crashes >= max_crashes:
        return "crash_stop"
    if w.done:
        if left > DONE_SLACK_S and not w.launcher_alive:
            return "continue"
        return "finish" if left <= DONE_SLACK_S else "wait"
    if left <= 0:
        return "stop"
    if not w.launcher_alive:
        return "start"
    if can_probe and w.rounds_gained >= driver["fast_rounds"]:
        return "pause"
    return "tick"


def file_ref(path):
    return {"path": str(path), "sha256": hashlib.sha256(Path(path).read_bytes()).hexdigest()}


def render(text, values):
    for key, value in values.items():
        text = text.replace("{" + key + "}", str(value))
    return text


class Campaign:
    def __init__(self, request, stop, tick_s=60.0):
        self.request, self.stop_event, self.tick_s = request, stop, tick_s
        from .cell_driver import DRIVER_DEFAULTS, driver_for

        self.driver = {**DRIVER_DEFAULTS, **driver_for(request["config"]["cell"]["driver"], request["stage"])}
        contracts = request["task_contracts"]
        if len(contracts) != 1:
            raise ValueError("a block/layer/route stage runs exactly one frozen task")
        self.contract = contracts[0]
        self.attempt = Path(request["output_path"]).parent
        self._apply_live_cell_hours_override()
        self.root = self.attempt / "cell"
        self.agent_dir = self.root / render(self.driver.get("agent_dir", "."), self.values(0))
        # A container driver mounts agent_dir elsewhere; skill paths and orphan cwds use that view.
        self.visible_root = self.driver.get("visible_root") or str(self.agent_dir.resolve())
        self.launcher = None
        self.launched_at = 0.0
        self.noted_pid = None
        self.idle_ends = []
        self.crash_ends = []
        self.last_exit_code = None
        self.crash_reason = None
        self._last_hiker_progress = None
        self.rounds_seen = []
        self.adaptive_decision = None
        self.extensions_applied = []

    def _apply_live_cell_hours_override(self):
        """Honor run-level budget_override.json `cell_hours` without interrupting running stages."""
        if len(self.attempt.parents) < 3:
            return
        override_path = self.attempt.parents[2] / "budget_override.json"
        if not override_path.is_file():
            return
        try:
            data = json.loads(override_path.read_text(encoding="utf-8"))
        except Exception:
            return
        cell_hours = data.get("cell_hours") if isinstance(data, dict) else None
        stage = self.request.get("stage")
        if isinstance(cell_hours, dict) and stage in cell_hours:
            val = cell_hours[stage]
            if isinstance(val, (int, float)) and float(val) > 0:
                hours = dict(self.driver.get("hours") or {})
                hours[stage] = float(val)
                self.driver["hours"] = hours

    def values(self, seconds_left):
        req = self.request
        bench_assets = str(req.get("bench_assets_dir") or "")
        if not bench_assets and len(self.attempt.parents) >= 3:
            cand_assets = self.attempt.parents[2] / "bench_assets"
            if cand_assets.is_dir():
                bench_assets = str(cand_assets.resolve())
        values = {
            "root": self.attempt / "cell",
            "attempt": self.attempt,
            "request": req["request_path"] if "request_path" in req else "",
            "stage": req["stage"],
            "task": self.contract["task_id"],
            "seconds_left": int(max(1, seconds_left)),
            "hours_left": round(max(1, seconds_left) / 3600, 3),
            "root_slug": str(self.attempt / "cell").replace("/", "-"),
            "optimizer": req["optimizer_workspace"],
            "model": req.get("workspace", ""),
            "baseline_model": req.get("baseline_workspace", ""),
            "bench_assets": bench_assets,
            "python": req.get("optimizer_python", sys.executable),
            "gpus": ",".join(map(str, req.get("gpu_ids", []))),
            "seed_ref": self.seed_ref(),
            "seed_base_ref": (self.driver.get("seed") or {}).get("ref") or self.seed_ref(),
        }
        for key, value in self.contract.items():
            if isinstance(value, str):
                values[f"contract.{key}"] = value
        for key, value in {**self.driver.get("vars", {}), **req.get("vars", {})}.items():
            values[f"var.{key}"] = str(value)
        for role, model in self.driver.get("agents", {}).items():
            values[f"agent.{role}"] = model
        agent_rel = render(self.driver.get("agent_dir", "."), values)
        seeds_dir = (self.attempt / "cell" / agent_rel / self.driver["seeds_dir"]).resolve()
        values["seeds_dir"] = str(seeds_dir)
        values["seeds_manifest"] = str(seeds_dir / "seeds_manifest.json")
        return values

    def argv(self, name, seconds_left=0):
        return [render(a, self.values(seconds_left)) for a in self.driver[name]]

    def log(self, message):
        with (self.root / "supervise.log").open("a") as f:
            f.write(f"[{time.strftime('%Y-%m-%dT%H:%M:%S%z')}] {message}\n")

    def env(self, seconds_left=0):
        env = os.environ.copy()
        env["PYTHONUNBUFFERED"] = "1"
        # Lock scripts log it, so a shared lock's contention can be traced to the cell that waited.
        env["E2ETOOL_JOB_ID"] = self.request["job_id"]
        for key, value in self.driver.get("env", {}).items():
            env[key] = render(value, self.values(seconds_left))
        return env

    def seed_ref(self):
        ref_file = self.root / ".seed-ref"
        if ref_file.is_file():
            text = ref_file.read_text().strip()
            if text:
                return text
        return (self.driver.get("seed") or {}).get("ref", "")

    def started_at(self):
        path = self.root / ".started_at"
        if not path.exists():
            path.write_text(str(int(time.time())))
        return float(path.read_text())

    def deadline(self):
        path = self.root / ".deadline"
        if not path.exists():
            hours = self.driver["hours"][self.request["stage"]]
            path.write_text(str(int(time.time() + hours * 3600)))
        return float(path.read_text())

    def materialize(self):
        """The cell's starting tree: a clone of the prior-round integrated workspace (round > 1)
        or the configured seed repository (round 1), or an empty directory."""
        if self.root.exists():
            return
        seed = self.driver.get("seed")
        ws = self.request.get("workspace")
        use_prior_ws = (
            self.request.get("round", 1) > 1
            and ws
            and (Path(ws) / ".git").exists()
        )
        if use_prior_ws:
            subprocess.run(
                ["git", "clone", "--quiet", "--no-hardlinks", str(ws), str(self.root)],
                check=True,
                timeout=self.driver["setup_seconds"],
            )
        elif seed:
            source = render(seed["source"], self.values(0))
            subprocess.run(
                ["git", "clone", "--quiet", "--no-hardlinks", source, str(self.root)],
                check=True,
                timeout=self.driver["setup_seconds"],
            )
            if seed.get("ref"):
                subprocess.run(
                    ["git", "-C", str(self.root), "checkout", "--quiet", seed["ref"]],
                    check=True,
                    timeout=300,
                )
        if use_prior_ws or seed:
            stale = [p for p in (seed or {}).get("drop", []) if (self.root / p).exists()]
            if stale:
                # A seed repository's own history (reports, notes of earlier rounds) would read to
                # the cell's agents as their current task; remove it in one commit they can see.
                subprocess.run(["git", "-C", str(self.root), "rm", "-r", "-q", "--", *stale], check=True)
                subprocess.run(
                    ["git", "-C", str(self.root), "-c", "user.name=e2etool", "-c", "user.email=e2etool@localhost",
                     "commit", "-q", "-m", "e2etool: drop the seed repository's earlier-round notes"],
                    check=True,
                )
            resolved = subprocess.check_output(
                ["git", "-C", str(self.root), "rev-parse", "HEAD"], text=True, timeout=60
            ).strip()
            (self.root / ".seed-ref").write_text(resolved + "\n")
        else:
            self.root.mkdir(parents=True)

    def render_files(self, seconds_left):
        vals = self.values(seconds_left)
        for rel, template in self.driver.get("files", {}).items():
            target = self.root / render(rel, vals)
            target.parent.mkdir(parents=True, exist_ok=True)
            if template.startswith("@") and not template.endswith(".in"):
                shutil.copyfile(template[1:], target)
                continue
            text = Path(template[1:]).read_text() if template.startswith("@") else template
            rendered = render(text, vals)
            unfilled = sorted(set(re.findall(r"\{(?:agent|var)\.[A-Za-z0-9_-]+\}", rendered)))
            if unfilled:
                raise ValueError(f"cell.driver.files[{rel}] has unfilled placeholders: {unfilled}")
            target.write_text(rendered)

    def prepare(self):
        from .cell_driver import append_dynamic_guidance, hours_setting, link_skills, preflight_cell
        from .cell_skills import install_cell_skills

        self.materialize()
        self.started_at()
        deadline = self.deadline()
        self.render_files(deadline - time.time())
        if self.driver.get("validate_argv"):
            proc = subprocess.run(
                self.argv("validate_argv", deadline - time.time()),
                cwd=self.root,
                env=self.env(deadline - time.time()),
                capture_output=True,
                text=True,
                timeout=min(300, self.driver["setup_seconds"]),
            )
            if proc.returncode != 0:
                detail = (proc.stderr or proc.stdout or "").strip()[-1000:]
                raise ValueError(f"cell.driver.validate_argv failed (exit {proc.returncode}): {detail}")
        if self.driver.get("prepare") and not (self.root / ".prepared").exists():
            with (self.root / "prepare.log").open("a") as log:
                subprocess.run(
                    self.argv("prepare", deadline - time.time()),
                    cwd=self.root,
                    env=self.env(deadline - time.time()),
                    check=True,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    timeout=self.driver["setup_seconds"],
                )
            (self.root / ".prepared").write_text("")
        self.agent_dir.mkdir(parents=True, exist_ok=True)
        self.deliver_task_docs()
        if self.driver["finish_on"] == "adaptive":
            stage = self.request["stage"]
            base_h = self.driver["hours"][stage]
            min_h = hours_setting(self.driver, "min_hours", stage, 0.0)
            max_h = hours_setting(self.driver, "max_hours", stage, base_h)
            plateau = self.driver.get("plateau_minutes", 0.0)
            dec_rel = render(self.driver["decision_file"], self.values(0))
            body = (
                f"This cell uses adaptive budget control (`finish_on=adaptive`, base {base_h:g}h, "
                f"min_hours={min_h:g}h, max_hours={max_h:g}h, plateau_minutes={plateau:g}).\n"
                f"Write `{dec_rel}` as JSON when you have verified evidence to stop early or extend:\n"
                "```json\n"
                "{\n"
                '  "action": "stop" | "continue" | "extend",\n'
                '  "reason": "why stopping/continuing/extending is justified",\n'
                '  "evidence": "measured headroom, roofline floor, or recent kept commits",\n'
                '  "floor_proven": false,\n'
                '  "estimated_remaining_gain_pct": 0.5\n'
                "}\n"
                "```\n"
                "- `stop` is honored after `min_hours` (or earlier only when `floor_proven: true` with evidence).\n"
                "- `extend` requests additional time up to `max_hours` when active improvements remain."
            )
            append_dynamic_guidance(self.agent_dir, "Autonomous Stop / Continue Protocol", body)
        correctness_mode = (
            self.request.get("correctness_mode")
            or (self.request["config"].get("gates") or {}).get("correctness_mode", "strict")
        )
        if correctness_mode == "semantic":
            append_dynamic_guidance(
                self.agent_dir,
                "Correctness Policy (Semantic Mode)",
                "Bit-exact (0-ULP) parity is NOT required for this campaign.\n"
                "- Accumulation reordering, tensor-core MMA rewrites, split-K reductions, and\n"
                "  non-bit-exact kernel fusions are explicitly allowed.\n"
                "- Verify numerical sanity (finite outputs, no NaN/Inf, reasonable relative error)\n"
                "  during tuning; final acceptance is judged by end-to-end test-case semantic\n"
                "  correctness (`quality_passed`) alongside performance and resource gates.",
            )
        prior_dec = self.request.get("prior_round_decision")
        if isinstance(prior_dec, dict) and prior_dec:
            rnd = self.request.get("round", 2)
            plines = [
                f"This is Round {rnd}. Your cell repository starts from the Round {rnd - 1} "
                f"integrated workspace HEAD (commit `{self.seed_ref()[:12]}`) — do NOT re-apply Round {rnd - 1} patches.",
            ]
            if prior_dec.get("reason"):
                plines.append(f"- Prior round decision rationale: {prior_dec['reason']}")
            if prior_dec.get("estimated_headroom_pct") is not None:
                plines.append(f"- Estimated remaining E2E headroom: {prior_dec['estimated_headroom_pct']}%")
            if prior_dec.get("next_focus"):
                plines.append("- Priority targets for this round (`next_focus`):")
                plines.extend(f"  - {item}" for item in prior_dec["next_focus"])
            if prior_dec.get("avoid"):
                plines.append("- Dead ends / saturated targets to avoid (`avoid`):")
                plines.extend(f"  - {item}" for item in prior_dec["avoid"])
            append_dynamic_guidance(
                self.agent_dir,
                f"Round {rnd} Guidance (from Round {rnd - 1} Decision)",
                "\n".join(plines),
            )
        review_fb = self.request.get("review_feedback")
        if isinstance(review_fb, dict) and review_fb:
            pass_no = self.request.get("pass_no", 2)
            lines = [f"This is refinement pass {pass_no}, launched after stage review."]
            if review_fb.get("reason"):
                lines.append(f"- Review rationale: {review_fb['reason']}")
            if review_fb.get("estimated_headroom_pct") is not None:
                lines.append(f"- Estimated remaining headroom: {review_fb['estimated_headroom_pct']}%")
            if review_fb.get("next_focus"):
                lines.append("- Priority targets (`next_focus`):")
                lines.extend(f"  - {item}" for item in review_fb["next_focus"])
            if review_fb.get("avoid"):
                lines.append("- Avoid repeating these dead ends (`avoid`):")
                lines.extend(f"  - {item}" for item in review_fb["avoid"])
            roof = review_fb.get("roofline_analysis")
            if isinstance(roof, dict) and roof.get("summary"):
                lines.append(f"- Roofline / profiling audit: {roof['summary']}")
            probe = review_fb.get("e2e_probe")
            if isinstance(probe, dict) and probe.get("ran"):
                lines.append(
                    f"- Patch E2E probe: passed={probe.get('passed')}, "
                    f"semantic_passed={probe.get('semantic_passed')}, "
                    f"speedup={probe.get('speedup')}, notes={probe.get('notes', '')}"
                )
            audit = review_fb.get("task_audit")
            if isinstance(audit, dict) and (audit.get("issues") or audit.get("recommendations")):
                lines.append("- Task & test-case audit notes:")
                lines.extend(f"  - Issue: {item}" for item in audit.get("issues", []))
                lines.extend(f"  - Recommendation: {item}" for item in audit.get("recommendations", []))
            append_dynamic_guidance(
                self.agent_dir,
                f"Stage Review Feedback (Pass {pass_no})",
                "\n".join(lines),
            )
        self.stage_seeds()
        if self.request.get("skills_manifest") and not (self.agent_dir / "skill-staging.json").exists():
            install_cell_skills(self.request["skills_manifest"], self.agent_dir, self.visible_root)
        link_skills(self.agent_dir, self.request["config"]["cell"].get("skill_links", []))
        self.exclude_from_git()
        preflight_cell(self.agent_dir, self.request["config"]["cell"]["preflight"])
        self.log(f"prepared {self.agent_dir}; deadline {time.ctime(deadline)}")

    def exclude_from_git(self):
        """Harness-delivered files must never land in the agents' commits."""
        info = self.root / ".git" / "info"
        if not info.is_dir():
            return
        base = self.agent_dir.resolve().relative_to(self.root.resolve()).as_posix()
        prefix = "" if base == "." else base + "/"
        # Paths under the agent directory (skills, seeds) and cell-root paths (rendered files).
        in_agent_dir = [".e2etool-skills/", "skill-staging.json", self.driver["seeds_dir"] + "/"]
        in_agent_dir += [
            f"{rel}/{p.name}"
            for rel in self.request["config"]["cell"].get("skill_links", [])
            for p in (self.agent_dir / ".e2etool-skills").glob("*")
            if p.is_dir()
        ]
        names = [prefix + n for n in in_agent_dir]
        names += [render(rel, self.values(0)) for rel in self.driver.get("files", {})]
        dec_rel = self.driver.get("decision_file")
        if dec_rel:
            names.append(prefix + render(dec_rel, self.values(0)))
        names += [".deadline", ".started_at", ".seed-ref", "supervise.log", "run.log", "prepare.log", "collect.log", ".prepared"]
        exclude = info / "exclude"
        have = exclude.read_text().splitlines() if exclude.exists() else []
        with exclude.open("a") as f:
            for name in names:
                if name not in have:
                    f.write(name + "\n")

    def _stage_key(self):
        stage = self.request.get("stage", "layer")
        if stage == "block" and self.request.get("block_id"):
            return f"block:{self.request['block_id']}"
        if stage == "layer" and self.request.get("layer_variant"):
            return f"layer:{self.request['layer_variant']}"
        if stage == "route" and self.request.get("route_id"):
            return f"route:{self.request['route_id']}"
        return self.request.get("contract_key") or stage

    def deliver_task_docs(self):
        from .task_contract import additional_docs, device_doc, render_additional_md

        # 1. Frozen operator/layer contract (TASK.md)
        task_item = self.contract.get("task_md")
        if task_item:
            shutil.copyfile(task_item["path"], self.agent_dir / "TASK.md")

        # 2. Static hardware & profiling handbook (DEVICE.md)
        dev_src = None
        if self.contract.get("device_md"):
            dev_src = Path(self.contract["device_md"]["path"])
        else:
            dev_src = device_doc(self.request.get("config") or {}, self.request.get("stage", "layer"))
        delivered_device = False
        if dev_src is not None and dev_src.is_file():
            shutil.copyfile(dev_src, self.agent_dir / "DEVICE.md")
            delivered_device = True

        # 3. Task-level + static user + live-override ADDITIONAL.md
        add_parts = []
        if self.contract.get("additional_md"):
            txt = Path(self.contract["additional_md"]["path"]).read_text().strip()
            if txt:
                add_parts.append(txt)
        elif isinstance(self.contract.get("additional_slots"), dict):
            s = self.contract["additional_slots"]
            add_parts.append(
                render_additional_md(
                    s.get("task_id") or self.contract["task_id"],
                    profile_focus=s.get("profile_focus", ""),
                    attempt_topics=s.get("attempt_topics", ""),
                    workload_provenance=s.get("workload_provenance", ""),
                    keep_threshold=s.get("keep_threshold", ""),
                    bench_command=s.get("bench_command", ""),
                    notes=s.get("notes", ""),
                ).strip()
            )
        for p in additional_docs(self.request.get("config") or {}, self._stage_key()):
            if p.is_file():
                txt = p.read_text().strip()
                if txt:
                    add_parts.append(txt)
        if len(self.attempt.parents) >= 3:
            live_add = self.attempt.parents[2] / "additional_override.md"
            if live_add.is_file():
                txt = live_add.read_text().strip()
                if txt:
                    add_parts.append(txt)
        if add_parts or delivered_device:
            body = "\n\n---\n\n".join(add_parts) if add_parts else (
                f"# Additional Tuning Guidance — {self.contract['task_id']}\n"
            )
            (self.agent_dir / "ADDITIONAL.md").write_text(body.rstrip() + "\n")

        # 4. Legacy AGENTS.md (or concise 3-doc pointer for CLIs that auto-read AGENTS.md)
        agents_item = self.contract.get("agents_md")
        if agents_item:
            shutil.copyfile(agents_item["path"], self.agent_dir / "AGENTS.md")
        elif delivered_device and not (self.agent_dir / "AGENTS.md").exists():
            (self.agent_dir / "AGENTS.md").write_text(
                f"# Cell Instructions — {self.contract['task_id']}\n\n"
                "Read these three documents in order before editing or running any kernel:\n"
                "1. `TASK.md` — frozen operator/layer contract, workloads, scoring, and correctness rules.\n"
                "2. `DEVICE.md` — hardware environment, GPU execution commands, and profiling handbook.\n"
                "3. `ADDITIONAL.md` — task-specific profiling focus, attempt topics, and dynamic guidance.\n"
            )

    def stage_seeds(self):
        from .cell_driver import append_dynamic_guidance
        from .evidence import required_block_seeds

        seeds = self.request.get("seeds") or []
        stage = self.request.get("stage")
        block_seeds = required_block_seeds(self.request)
        require_inherit = bool(
            (self.request.get("config", {}).get("gates") or {}).get("require_layer_seed_inheritance", False)
        )
        if stage in ("block", "route"):
            append_dynamic_guidance(
                self.agent_dir,
                "Forward-Compute-Only Scope",
                "Optimize ONLY forward-pass compute inside this operator/route task.\n"
                "- Serving-framework metadata preparation, KV/page-table planning, and host bookkeeping "
                "are OUT OF SCOPE — consume already-prepared metadata tensors as read-only inputs.",
            )
        if not seeds:
            if stage == "layer":
                append_dynamic_guidance(
                    self.agent_dir,
                    "Forward-Compute-Only Scope",
                    "Optimize ONLY forward-pass compute and in-layer collectives inside the decoder layer.\n"
                    "- Serving-framework metadata preparation, KV/page-table planning, and cross-layer "
                    "host bookkeeping are OUT OF SCOPE — consume already-prepared metadata tensors as read-only inputs.",
                )
            return
        target = self.agent_dir / self.driver["seeds_dir"]
        target.mkdir(parents=True, exist_ok=True)
        mandatory = stage == "layer" and bool(block_seeds) and require_inherit
        has_layer_blocks = stage == "layer" and bool(block_seeds)
        title = (
            "# MANDATORY Upstream Block Seeds staged by e2etool (MUST inherit into layer)"
            if mandatory
            else (
                "# Upstream Block Results staged by e2etool (select and compose the best for layer)"
                if has_layer_blocks
                else "# Judged bests staged by e2etool (read-only references)"
            )
        )
        index = [title, ""]
        manifest_entries = []
        for seed in seeds:
            folder = target / seed["name"]
            is_block = ".block." in str(seed.get("source") or "") or str(seed.get("name") or "").startswith("block-")
            staged_files = []
            for item in seed["kernel_exports"]:
                src = Path(item["path"])
                parts = src.parts
                rel = Path(*parts[parts.index("exports") + 1 :]) if "exports" in parts else Path(src.name)
                dest = folder / rel
                if not dest.exists():
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(src, dest)
                staged_files.append(
                    {
                        "relpath": rel.as_posix(),
                        "path": str(dest.resolve()),
                        "sha256": hashlib.sha256(dest.read_bytes()).hexdigest(),
                    }
                )
            staged_candidates = []
            for c_idx, cand in enumerate(seed.get("candidate_exports") or [], start=1):
                c_rank = int(cand.get("rank") or c_idx)
                c_sub = str(cand.get("submission_id") or f"rank{c_rank}")
                c_slug = re.sub(r"[^A-Za-z0-9_.-]+", "_", c_sub)[:32]
                c_dir = folder / "candidates" / f"rank{c_rank}-{c_slug}"
                c_files = []
                for item in cand.get("exports") or []:
                    src = Path(item["path"])
                    if not src.is_file():
                        continue
                    parts = src.parts
                    if "exports" in parts:
                        after = parts[parts.index("exports") + 1 :]
                        # Strip the per-commit subdirectory under exports/ (e.g. exports/<commit12>/kernel.py)
                        # so files land cleanly at candidates/rankK-<sub_id>/kernel.py.
                        rel = Path(*after[1:]) if len(after) >= 2 else Path(*after)
                    else:
                        rel = Path(src.name)
                    dest = c_dir / rel
                    if not dest.exists():
                        dest.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copyfile(src, dest)
                    c_files.append(
                        {
                            "relpath": rel.as_posix(),
                            "path": str(dest.resolve()),
                            "sha256": hashlib.sha256(dest.read_bytes()).hexdigest(),
                        }
                    )
                if c_files:
                    staged_candidates.append(
                        {
                            "rank": c_rank,
                            "submission_id": c_sub,
                            "all_geomean": cand.get("all_geomean", "unknown"),
                            "score_mean": cand.get("score_mean"),
                            "msg": (cand.get("msg") or "").strip(),
                            "rel_dir": f"{seed['name']}/candidates/rank{c_rank}-{c_slug}",
                            "files": c_files,
                        }
                    )
            tag = " [MANDATORY block seed]" if (mandatory and is_block) else (" [block result]" if (has_layer_blocks and is_block) else "")
            index.append(
                f"- `{seed['name']}/`{tag}: source=`{seed['source']}`, "
                f"best submission_id=`{seed['submission_id']}`, geomean all={seed['all_geomean']}"
            )
            for sc in staged_candidates:
                msg_part = f" — {sc['msg']}" if sc["msg"] else ""
                index.append(
                    f"  - candidate rank #{sc['rank']} (`{sc['rel_dir']}/`): "
                    f"submission_id=`{sc['submission_id']}`, geomean={sc['all_geomean']}{msg_part}"
                )
            manifest_entries.append(
                {
                    "name": seed["name"],
                    "source": seed["source"],
                    "submission_id": seed["submission_id"],
                    "all_geomean": seed["all_geomean"],
                    "is_block_seed": is_block,
                    "staged_dir": str(folder.resolve()),
                    "files": staged_files,
                    "candidates": staged_candidates,
                }
            )
        if mandatory:
            template_payload = [
                {
                    "name": s["name"],
                    "source": s["source"],
                    "submission_id": s["submission_id"],
                    "status": "inherited",
                }
                for s in block_seeds
            ]
            (target / "inherited_seeds.template.json").write_text(
                json.dumps(template_payload, indent=2) + "\n"
            )
            index.extend(
                [
                    "",
                    "## Mandatory Inheritance Receipt (`inherited_seeds.json`)",
                    "Your layer candidate MUST inherit every `[MANDATORY block seed]` above as its starting",
                    "implementation (never start from raw unoptimized `reference.py` and discard block wins).",
                    "Copy `inherited_seeds.template.json` to `inherited_seeds.json` in your submission root",
                    "(do NOT hand-type `submission_id` hashes!) and update `status`/`reason` as needed:",
                    "```json",
                    json.dumps(template_payload, indent=2),
                    "```",
                    'Allowed `status` values: `"inherited"`, `"superseded"`, or `"rejected"` (with a concrete non-empty `"reason"` required for `"superseded"` and `"rejected"`).',
                ]
            )
        (target / "SEEDS.md").write_text("\n".join(index) + "\n")
        manifest = {
            "schema_version": 1,
            "stage": stage,
            "require_layer_seed_inheritance": require_inherit,
            "seeds_dir": str(target.resolve()),
            "entries": manifest_entries,
        }
        (target / "seeds_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        if stage == "layer":
            lines = [
                "Optimize ONLY forward-pass compute and in-layer collectives inside the decoder layer.",
                "- Serving-framework metadata preparation, KV/page-table planning, and cross-layer host "
                "bookkeeping are OUT OF SCOPE — consume already-prepared metadata tensors as read-only inputs.",
            ]
            if has_layer_blocks:
                lines.append("")
                if mandatory:
                    lines.append(
                        f"MANDATORY BLOCK-SEED INHERITANCE (`gates.require_layer_seed_inheritance=true`): "
                        f"staged under `{self.driver['seeds_dir']}/` (`SEEDS.md`, `seeds_manifest.json`, "
                        f"`inherited_seeds.template.json`)."
                    )
                    lines.append(
                        "You MUST inherit and compose EVERY passing upstream block winner below into the "
                        "layer implementation — NEVER discard them by restarting from raw `reference.py`:"
                    )
                else:
                    lines.append(
                        f"ALL passing upstream block results are mounted read-only under "
                        f"`{self.driver['seeds_dir']}/` (index: `SEEDS.md`, `seeds_manifest.json`)."
                    )
                    lines.append(
                        "Inspect the mounted block results below, select and compose the fastest compatible "
                        "block kernels as your layer starting point (never throw away verified block wins by "
                        "starting blindly from raw `reference.py`), and build cross-block / collective fusion on top:"
                    )
                for entry in manifest_entries:
                    if not entry["is_block_seed"]:
                        continue
                    lines.append(
                        f"- `{entry['name']}/` (source=`{entry['source']}`, "
                        f"best submission_id=`{entry['submission_id']}`, "
                        f"all_geomean={entry.get('all_geomean', 'unknown')})"
                    )
                    for sc in entry.get("candidates") or []:
                        msg_part = f" — {sc['msg']}" if sc["msg"] else ""
                        lines.append(
                            f"  - rank #{sc['rank']} `{sc['rel_dir']}/` "
                            f"(geomean={sc['all_geomean']}, id=`{sc['submission_id']}`){msg_part}"
                        )
                if mandatory:
                    lines.append(
                        "Copy `inherited_seeds.template.json` to `inherited_seeds.json` (in your submission "
                        "root or cell root; NEVER hand-type `submission_id` hashes) and set `status` to "
                        "`'inherited'`, `'superseded'`, or `'rejected'` (non-empty `reason` required for "
                        "`'superseded'` / `'rejected'`)."
                    )
            heading = (
                "Mandatory Block-Seed Inheritance & Forward-Compute-Only Scope"
                if mandatory
                else "Upstream Block Results & Forward-Compute-Only Scope"
            )
            append_dynamic_guidance(self.agent_dir, heading, "\n".join(lines))

    def launcher_alive(self):
        return self.launcher is not None and self.launcher.poll() is None

    def cell_containers(self):
        try:
            ids = subprocess.run(
                ["docker", "ps", "-aq"], capture_output=True, text=True, timeout=30
            ).stdout.split()
        except (FileNotFoundError, subprocess.TimeoutExpired):
            return []
        if not ids:
            return []
        needle = str(self.root)
        try:
            out = subprocess.run(
                ["docker", "inspect", "-f", "{{.Id}}\t{{range .Mounts}}{{.Source}} {{end}}", *ids],
                capture_output=True,
                text=True,
                timeout=30,
            ).stdout
        except (FileNotFoundError, subprocess.TimeoutExpired):
            return []
        found = []
        for line in out.splitlines():
            cid, _, mounts = line.partition("\t")
            if cid and needle in mounts:
                found.append(cid)
        return found

    def start(self, remaining):
        for cid in self.cell_containers():
            self.log(f"removing leftover cell container {cid}")
            subprocess.run(["docker", "rm", "-f", cid], capture_output=True, timeout=60)
        if self.driver.get("fixlock_argv") and not self.locks_ok():
            self.log("GPU lock files not writable; running fixlock")
            subprocess.run(self.driver["fixlock_argv"], timeout=300)
        self.render_files(remaining)
        with (self.root / "run.log").open("a") as log:
            log.write(f"=== launch {time.ctime()}, {int(remaining)}s left ===\n")
            log.flush()
            self.launcher = subprocess.Popen(
                self.argv("launch", remaining),
                cwd=self.root,
                env=self.env(remaining),
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        self.launched_at = time.time()
        self.log(f"launched (pid {self.launcher.pid}) with {int(remaining)}s left")

    def locks_ok(self):
        dirs = self.request["config"]["gpu_pool"].get("lock_dirs", [])
        return all(os.access(p, os.W_OK) for d in dirs for p in Path(d).glob("gpu-*.lock"))

    def stop(self):
        if self.launcher_alive():
            try:
                os.killpg(self.launcher.pid, signal.SIGTERM)
                self.launcher.wait(timeout=30)
            except (ProcessLookupError, subprocess.TimeoutExpired):
                try:
                    os.killpg(self.launcher.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
        for cid in self.cell_containers():
            subprocess.run(["docker", "stop", "-t", "15", cid], capture_output=True, timeout=60)
            subprocess.run(["docker", "rm", "-f", cid], capture_output=True, timeout=60)

    def rounds(self):
        """Turns completed, summed over the state files named by cell.driver.rounds_glob."""
        pattern = self.driver.get("rounds_glob")
        if not pattern:
            return 0
        import glob

        pattern = os.path.expanduser(render(pattern, self.values(0)))
        paths = glob.glob(pattern) if os.path.isabs(pattern) else map(str, self.root.glob(pattern))
        total = 0
        for state in map(Path, paths):
            try:
                data = json.loads(state.read_text())
            except (OSError, ValueError):
                continue
            for flow_state in data.values():
                if isinstance(flow_state, dict) and isinstance(flow_state.get("rounds"), int):
                    total += flow_state["rounds"]
        return total

    def rounds_gained(self, now):
        self.rounds_seen.append((now, self.rounds()))
        window = self.driver["fast_window_s"]
        self.rounds_seen = [(t, r) for t, r in self.rounds_seen if now - t <= window]
        return self.rounds_seen[-1][1] - self.rounds_seen[0][1]

    def probe(self):
        for argv in self.driver.get("probe_argv", []):
            try:
                if subprocess.run(argv, capture_output=True, timeout=300).returncode == 0:
                    return True
            except subprocess.TimeoutExpired:
                continue
        return False

    def reap_orphans(self):
        """Kill agent CLIs re-parented to init while the flow driver is alive. Runs inside
        containers mounting the cell, or on the host when the cell has none."""
        driver, clis = self.driver.get("driver_pattern"), self.driver.get("agent_cli_pattern")
        if not driver or not clis:
            return
        script = (
            f"pgrep -f {shlex.quote(driver)} >/dev/null || exit 0; "
            f"for p in $(pgrep -f {shlex.quote(clis)} 2>/dev/null); do "
            '[ "$(awk "{print \\$4}" /proc/$p/stat 2>/dev/null)" = "1" ] || continue; '
            'cwd=$(readlink /proc/$p/cwd 2>/dev/null); '
            f'case "$cwd" in {shlex.quote(str(self.root))}*|{shlex.quote(self.visible_root)}*) ;; *) continue ;; esac; '
            'secs=$(awk "{print int(\\$1)}" /proc/uptime); '
            'start=$(awk "{print int(\\$22/100)}" /proc/$p/stat 2>/dev/null); '
            '[ $((secs - start)) -gt 300 ] || continue; '
            'echo "orphan $p"; pkill -P "$p" 2>/dev/null; kill "$p" 2>/dev/null; done'
        )
        targets = [["docker", "exec", cid, "sh", "-c", script] for cid in self.cell_containers()]
        for argv in targets or [["sh", "-c", script]]:
            out = subprocess.run(argv, capture_output=True, text=True, timeout=60).stdout
            for line in out.splitlines():
                if line.startswith("orphan "):
                    self.log(f"reaped orphaned agent {line.split()[1]}")

    def prune_disk(self):
        pattern = self.driver.get("prune_glob")
        if not pattern:
            return
        free_gb = shutil.disk_usage(self.root).free / 2**30
        if free_gb >= self.driver["min_free_gb"]:
            return
        scratch = sorted(
            (p for p in self.root.glob(pattern) if p.is_dir()),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        for old in scratch[2:]:
            self.log(f"disk {free_gb:.0f}G free; removing scratch {old}")
            shutil.rmtree(old, ignore_errors=True)

    def note_exit(self, now):
        """Record a finished launch once: track clean idle exits and fast non-zero crashes."""
        if self.launcher is None or self.launcher.poll() is None or self.noted_pid == self.launcher.pid:
            return
        self.noted_pid = self.launcher.pid
        rc = self.launcher.returncode
        self.last_exit_code = rc
        elapsed = now - self.launched_at
        if rc == 0 and elapsed < self.driver["idle_exit_s"]:
            self.idle_ends.append(now)
        elif rc != 0 and elapsed < float(self.driver.get("fast_crash_s", 300)):
            self.crash_ends.append((now, rc))

    def idle_exits(self, now):
        return sum(1 for t in self.idle_ends if now - t <= self.driver["fast_window_s"])

    def fast_crashes(self, now):
        return sum(1 for t, _ in self.crash_ends if now - t <= self.driver["fast_window_s"])

    def _tail_run_log(self, max_lines: int = 25, max_chars: int = 2000) -> str:
        log_path = self.root / "run.log"
        if not log_path.is_file():
            return ""
        try:
            lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            return ""
        tail = "\n".join(line for line in lines[-max_lines:] if line.strip())
        return tail[-max_chars:]

    def result_passes(self):
        if self.driver["finish_on"] != "result":
            return False
        try:
            return self.collect() is not None
        except (subprocess.SubprocessError, OSError, ValueError) as exc:
            self.log(f"result check failed to run: {exc}")
            return False

    def done_marker(self):
        rel = self.driver.get("done_marker")
        return self.root / render(rel, self.values(0)) if rel else None

    def decision_path(self):
        rel = self.driver.get("decision_file")
        return self.agent_dir / render(rel, self.values(0)) if rel else None

    def last_commit_time(self):
        started = self.started_at()
        result_cfg = self.driver.get("result") or {}
        if result_cfg.get("kind") == "hiker_ledger":
            from .hiker.ledger import hiker_progress

            run_dir = self.root / result_cfg.get("run_dir", "hiker-run")
            prog = hiker_progress(run_dir, self.contract["task_id"])
            self._last_hiker_progress = prog
            ts = float(prog.get("last_progress_ts") or 0.0)
            return max(started, ts)
        if not (self.root / ".git").exists():
            return started
        try:
            cur = subprocess.check_output(
                ["git", "-C", str(self.root), "rev-parse", "HEAD"], text=True, timeout=15
            ).strip()
            if cur and cur == self.seed_ref():
                return started
            ts = subprocess.check_output(
                ["git", "-C", str(self.root), "log", "-1", "--format=%ct"], text=True, timeout=15
            ).strip()
            return max(started, float(ts))
        except (subprocess.SubprocessError, OSError, ValueError):
            return started

    def read_adaptive_decision(self):
        path = self.decision_path()
        if path is None or not path.is_file():
            return None, None
        try:
            data = json.loads(path.read_text())
            if isinstance(data, dict):
                return data, path.stat().st_mtime
        except (OSError, ValueError):
            return None, None
        return None, None

    def adaptive_check(self, now, deadline):
        from .cell_driver import hours_setting

        if self.driver["finish_on"] != "adaptive":
            return None, None
        stage = self.request["stage"]
        base_h = self.driver["hours"][stage]
        min_s = hours_setting(self.driver, "min_hours", stage, 0.0) * 3600.0
        max_h = hours_setting(self.driver, "max_hours", stage, base_h)
        started = self.started_at()
        elapsed = max(0.0, now - started)
        max_deadline = started + max_h * 3600.0
        left = deadline - now

        dec, dec_mtime = self.read_adaptive_decision()
        dec_path = self.decision_path()
        if dec is not None:
            action = str(dec.get("action", "")).strip().lower()
            reason = str(dec.get("reason", "")).strip()
            evidence = str(dec.get("evidence", "")).strip()
            if action == "stop":
                if not reason or not evidence:
                    self.log("adaptive stop ignored: both non-empty reason and evidence are required")
                    if dec_path and dec_path.exists():
                        dec_path.rename(dec_path.with_name(f"{dec_path.name}.rejected-{int(now)}"))
                elif elapsed >= min_s or bool(dec.get("floor_proven")):
                    return "stop", {
                        "trigger": "agent_stop",
                        "elapsed_s": round(elapsed, 1),
                        "reason": reason,
                        "evidence": evidence,
                        "floor_proven": bool(dec.get("floor_proven")),
                        "estimated_remaining_gain_pct": dec.get("estimated_remaining_gain_pct"),
                    }
                else:
                    self.log(
                        f"adaptive stop rejected before min_hours ({elapsed / 3600:.2f}h < {min_s / 3600:.2f}h) "
                        "without floor_proven=true"
                    )
                    if dec_path and dec_path.exists():
                        dec_path.rename(dec_path.with_name(f"{dec_path.name}.rejected-{int(now)}"))
            elif action == "extend" and left <= DONE_SLACK_S and deadline < max_deadline - 1:
                step_s = float(self.driver["extend_step_hours"]) * 3600.0
                new_deadline = min(max_deadline, max(deadline, now) + step_s)
                if dec_path and dec_path.exists():
                    dec_path.rename(dec_path.with_name(f"{dec_path.name}.applied-{int(now)}"))
                return "extend", {
                    "trigger": "agent_extend",
                    "from_deadline": int(deadline),
                    "to_deadline": int(new_deadline),
                    "reason": reason or "agent requested extension",
                    "evidence": evidence,
                }

        # Bounded auto-extension on recent kept commits when max_hours > hours
        momentum_s = float(self.driver.get("momentum_minutes", 30.0)) * 60.0
        if (
            max_h > base_h
            and momentum_s > 0
            and left <= DONE_SLACK_S
            and deadline < max_deadline - 1
        ):
            last_commit = self.last_commit_time()
            if last_commit > started and (now - last_commit) <= momentum_s:
                step_s = float(self.driver["extend_step_hours"]) * 3600.0
                new_deadline = min(max_deadline, max(deadline, now) + step_s)
                detail = {
                    "trigger": "commit_momentum",
                    "from_deadline": int(deadline),
                    "to_deadline": int(new_deadline),
                    "last_commit_age_s": round(now - last_commit, 1),
                }
                if self._last_hiker_progress:
                    detail["hiker_best_score"] = self._last_hiker_progress.get("best_score")
                    detail["hiker_n_passing"] = self._last_hiker_progress.get("n_passing")
                return "extend", detail

        # Plateau early-stop when no new commits land for plateau_minutes after min_hours
        plateau_s = float(self.driver.get("plateau_minutes", 0.0)) * 60.0
        if plateau_s > 0 and elapsed >= min_s:
            last_commit = self.last_commit_time()
            idle_commit_s = now - last_commit
            recent_continue = (
                dec is not None
                and str(dec.get("action", "")).strip().lower() in ("continue", "extend")
                and dec_mtime is not None
                and (now - dec_mtime) < plateau_s
            )
            if idle_commit_s >= plateau_s and not recent_continue:
                detail = {
                    "trigger": "plateau",
                    "elapsed_s": round(elapsed, 1),
                    "idle_commit_minutes": round(idle_commit_s / 60.0, 2),
                }
                if self._last_hiker_progress:
                    detail["hiker_best_score"] = self._last_hiker_progress.get("best_score")
                    detail["hiker_n_passing"] = self._last_hiker_progress.get("n_passing")
                return "plateau", detail
        return None, None

    def supervise(self):
        from .cell_driver import hours_setting

        marker = self.done_marker()
        can_probe = bool(self.driver.get("probe_argv")) and bool(self.driver.get("rounds_glob"))
        min_s = hours_setting(self.driver, "min_hours", self.request["stage"], 0.0) * 3600.0
        while True:
            if self.stop_event.is_set():
                self.log("stage cancelled; stopping the run")
                self.stop()
                return "cancelled"
            now = time.time()
            deadline = self.deadline()
            adaptive_action, adaptive_detail = self.adaptive_check(now, deadline)
            if adaptive_action in ("stop", "plateau"):
                self.adaptive_decision = adaptive_detail
                self.log(f"adaptive supervisor finishing ({adaptive_action}): {adaptive_detail}")
                self.stop()
                return "finished"
            if adaptive_action == "extend":
                new_dl = adaptive_detail["to_deadline"]
                (self.root / ".deadline").write_text(str(int(new_dl)))
                self.extensions_applied.append(adaptive_detail)
                self.log(f"adaptive supervisor extended deadline to {time.ctime(new_dl)}: {adaptive_detail}")
                deadline = float(new_dl)
            alive = self.launcher_alive()
            fresh_exit = not alive and self.launcher is not None and self.noted_pid != self.launcher.pid
            self.note_exit(now)
            done_flag = bool(marker and marker.exists())
            if done_flag and self.driver["finish_on"] == "adaptive" and (now - self.started_at()) >= min_s:
                self.adaptive_decision = {
                    "trigger": "done_marker",
                    "elapsed_s": round(now - self.started_at(), 1),
                }
                self.log("adaptive supervisor honoring done marker after min_hours")
                self.stop()
                return "finished"
            watch = Watch(
                now=now,
                deadline=deadline,
                launcher_alive=alive,
                done=done_flag,
                rounds_gained=self.rounds_gained(now) if alive else 0,
                idle_exits=self.idle_exits(now),
                result_ok=fresh_exit and self.result_passes(),
                fast_crashes=self.fast_crashes(now),
            )
            action = decide(watch, self.driver, can_probe)
            if action == "crash_stop":
                codes = [rc for t, rc in self.crash_ends if now - t <= self.driver["fast_window_s"]]
                tail = self._tail_run_log()
                msg = (
                    f"cell launcher crashed {watch.fast_crashes} times under "
                    f"{self.driver.get('fast_crash_s', 300)}s (exit codes: {codes}); circuit breaker tripped"
                )
                if tail:
                    msg += f"\n--- run.log tail ---\n{tail}"
                self.crash_reason = msg
                self.log(msg)
                return "crashed"
            if action == "finish":
                if watch.result_ok:
                    self.log("the result check passes after the agent exited; supervisor finished")
                elif watch.idle_exits >= self.driver["fast_rounds"]:
                    self.log(f"{watch.idle_exits} clean exits under {self.driver['idle_exit_s']}s each in the fast window; supervisor finished")
                else:
                    self.log("cell marked done; supervisor finished")
                return "finished"
            if action == "stop":
                self.log("deadline reached; stopping the run")
                self.stop()
                return "finished"
            if action == "continue":
                marker.rename(marker.with_name(f"{marker.name}.{int(now)}"))
                self.log("cell marked done before the deadline: continuing")
                self.start(deadline - now)
            elif action == "start":
                if self.launcher is not None:
                    self.log(f"launch exited with {self.launcher.returncode}; restarting")
                self.start(deadline - now)
            elif action == "pause":
                self.log(f"PAUSED: {watch.rounds_gained} rounds in the fast window; agents failing")
                self.stop()
                paused = time.time()
                while not self.probe():
                    if self.stop_event.wait(self.driver["probe_every_s"]):
                        return "cancelled"
                    if self.deadline() != deadline:
                        break
                if self.deadline() != deadline:
                    self.log("deadline changed while paused (run.py finish); not moving it")
                    continue
                moved = deadline + (time.time() - paused)
                (self.root / ".deadline").write_text(str(int(moved)))
                self.rounds_seen = []
                self.log(f"RESUMED: an agent API answers; deadline moved to {time.ctime(moved)}")
                self.start(moved - time.time())
            elif action == "tick":
                self.reap_orphans()
                self.prune_disk()
            self.stop_event.wait(self.tick_s)

    def _load_inherited_seeds(self, collected):
        """Read inherited_seeds.json from exported winning files (authoritative) or cell root."""
        candidates = []
        for item in collected.get("kernel_exports") or []:
            p = Path(item.get("path", ""))
            if p.name == "inherited_seeds.json" and p.is_file():
                candidates.append(p)
        for p in (self.agent_dir / "inherited_seeds.json", self.root / "inherited_seeds.json"):
            if p.is_file():
                candidates.append(p)
        for path in candidates:
            try:
                data = json.loads(path.read_text())
            except (OSError, ValueError):
                continue
            if isinstance(data, dict) and isinstance(data.get("inherited_seeds"), list):
                return data["inherited_seeds"]
            if isinstance(data, list):
                return data
        return None

    def collect(self):
        kind = self.driver["result"]["kind"]
        return result_collectors(self.request["config"]["optimizer"])[kind](self)

    def compose(self, outcome):
        req = self.request
        out = {k: req[k] for k in ("run_id", "job_id", "attempt_id", "config_id")}
        out["simulated"] = False
        if self.driver.get("agents"):
            out["agent_models"] = dict(self.driver["agents"])
        entries = req.get("skills", {}).get("entries", [])
        if entries:
            out["skill_receipt"] = {e["id"]: e["sha256"] for e in entries}
        logs = [file_ref(p) for p in (self.root / "supervise.log", self.root / "run.log") if p.exists()]
        collected = None if outcome == "cancelled" else self.collect()
        if collected is None:
            if outcome == "cancelled":
                reason = "stage cancelled"
            elif outcome == "crashed" and self.crash_reason:
                reason = self.crash_reason
            else:
                reason = "the cell produced no judged candidate that passed correctness"
            out.update(status="failed", reason=reason, artifacts=logs or [file_ref(self.root / ".deadline")])
            return out
        out.update(status="ok", **collected)
        out["artifacts"] = [*collected.get("artifacts", []), *logs]
        if "inherited_seeds" not in out:
            found_inherited = self._load_inherited_seeds(collected)
            if found_inherited is not None:
                out["inherited_seeds"] = found_inherited
        staging = self.agent_dir / "skill-staging.json"
        if staging.exists():
            out["cell_skill_receipts"] = [
                {"task_id": self.contract["task_id"], "manifest": file_ref(staging)}
            ]
        if self.adaptive_decision or self.extensions_applied:
            out["adaptive_decision"] = {
                **(self.adaptive_decision or {"trigger": "deadline"}),
                "extensions_applied": list(self.extensions_applied),
            }
        return out

    def run(self):
        try:
            self.prepare()
            outcome = self.supervise()
        finally:
            self.stop()
        return self.compose(outcome)


def result_collectors(optimizer_config):
    """What cell.driver.result.kind may name: `command`, plus any kinds the optimizer supplies."""
    from .extensions import get_optimizer

    optimizer = get_optimizer(optimizer_config)
    return {**getattr(optimizer, "result_collectors", dict)(), "command": collect_command}


def collect_command(campaign):
    """The experiment's collector writes {evaluations|judges, kernel_exports, best} to {output}."""
    out = campaign.attempt / "collected.json"
    out.unlink(missing_ok=True)
    values = {**campaign.values(0), "output": out}
    argv = [render(a, values) for a in campaign.driver["result"]["argv"]]
    with (campaign.root / "collect.log").open("a") as log:
        subprocess.run(
            argv,
            cwd=campaign.agent_dir,
            env=campaign.env(),
            check=True,
            stdout=log,
            stderr=subprocess.STDOUT,
            timeout=campaign.driver["setup_seconds"],
        )
    if not out.exists():
        return None
    data = json.loads(out.read_text())
    if not data.get("kernel_exports"):
        return None
    data.setdefault("artifacts", []).append(file_ref(out))
    return data


def standalone(args):
    """One cell from an experiment config, outside a campaign (`run.py cell`)."""
    import uuid

    from .config import load_config, write_json

    cfg = load_config(args.config)
    if not (cfg.get("cell") or {}).get("driver"):
        raise ValueError("the experiment config has no cell.driver")
    out = Path(args.out).resolve()
    if out.exists():
        raise ValueError(f"{out} exists; a cell attempt always starts in a new directory")
    out.mkdir(parents=True)
    seeds = []
    for spec in args.seed:
        name, _, path = spec.partition("=")
        files = [Path(path)] if Path(path).is_file() else sorted(p for p in Path(path).rglob("*") if p.is_file())
        if not name or not files:
            raise ValueError(f"--seed {spec!r} must be name=<existing file or directory>")
        seeds.append(
            {
                "name": name,
                "source": str(Path(path).resolve()),
                "submission_id": name,
                "all_geomean": "see its report",
                "kernel_exports": [file_ref(f.resolve()) for f in files],
            }
        )
    from .skills import freeze_skills, stage_skills

    bundle = freeze_skills(cfg, out / "snapshots" / "skills")
    skills_path, selected = stage_skills(bundle, args.stage, out)
    contract = {
        "task_id": args.task_id,
        "benchmarks_sha": "standalone",
        "workload_ids": [],
        "task_md": file_ref(Path(args.task_md).resolve()),
    }
    if getattr(args, "device_md", None):
        contract["device_md"] = file_ref(Path(args.device_md).resolve())
    if getattr(args, "additional_md", None):
        contract["additional_md"] = file_ref(Path(args.additional_md).resolve())
    if getattr(args, "agents_md", None):
        contract["agents_md"] = file_ref(Path(args.agents_md).resolve())
    if not contract.get("device_md") and not contract.get("agents_md") and not (cfg.get("cell") or {}).get("device_doc"):
        raise ValueError("provide --device-md, --agents-md, or configure cell.device_doc in campaign.json")
    request = {
        "run_id": "standalone",
        "job_id": f"cell.{args.stage}.{args.task_id}",
        "attempt_id": uuid.uuid4().hex,
        "config_id": "standalone",
        "stage": args.stage,
        "simulate": False,
        "request_path": str(out / "request.json"),
        "output_path": str(out / "result.json"),
        "workspace": str(Path(args.model).resolve()) if args.model else cfg["model"]["repo"],
        "baseline_workspace": cfg["model"]["repo"],
        "optimizer_workspace": cfg["optimizer"]["repo"],
        "optimizer_python": cfg["optimizer"].get("python", sys.executable),
        "gpu_ids": [g for g in args.gpus.split(",") if g] if args.gpus else [],
        "task_contracts": [contract],
        "seeds": seeds,
        "vars": dict(v.split("=", 1) for v in args.var),
        "skills": selected,
        "skills_manifest": skills_path if selected["entries"] else None,
        "config": cfg,
    }
    write_json(request["request_path"], request)
    stop = threading.Event()
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda *_: stop.set())
    campaign = Campaign(request, stop, tick_s=args.tick)
    if args.prepare_only:
        campaign.prepare()
        return {"status": "ok", "reason": "prepared only; nothing launched", "cell": str(campaign.agent_dir)}
    result = campaign.run()
    write_json(request["output_path"], result)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request", required=True, type=Path)
    args = parser.parse_args(argv)
    request = json.loads(args.request.read_text())
    stop = threading.Event()
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda *_: stop.set())
    result = Campaign(request, stop).run()
    out = Path(request["output_path"])
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(result, indent=2, ensure_ascii=False))
    tmp.replace(out)
    # The controller judges status from result.json; a non-zero exit would hide the reason.
    return 0


if __name__ == "__main__":
    sys.exit(main())
