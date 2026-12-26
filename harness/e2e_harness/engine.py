from __future__ import annotations

import concurrent.futures
import csv
import json
import os
import re
import shutil
import signal
import sqlite3
import subprocess
import threading
import time
import uuid
from pathlib import Path

from .agent import AgentBackend, cleanup_containers, stage_command_takes_model, uses_cell_driver, uses_stage_command
from .config import GATEWAY_ERRORS, digest, matrix, model_for, read_json, referenced_files, write_json
from .evidence import compare, file_hash, physical_wall_reached, require, validate_result
from .extensions import get_hardware, get_optimizer
from .resources import Cancelled, GpuPool, exclusive_file, recover_process
from .skills import freeze_skills, stage_skills, verify_skill_manifest
from .startup import check_agent_commands
from .blocks import (
    amdahl_expected_e2e_speedup,
    block_key,
    effective_layer_variant_ids,
    frozen_task_ids,
    layer_key,
    layer_variant_ids,
    layer_variant_spec,
    tuning_capabilities,
)
from .cell_driver import BENCHMARK_STAGES, CELL_STAGES, stage_seconds
from .display import format_duration, render_report_markdown, summarize_job

TERMINAL = {"passed", "failed", "blocked", "skipped", "cancelled"}


def rearmable_blocked(job, rows):
    """Whether a blocked job may return to pending because every hard dependency now passed.

    A job that was blocked while a dependency was `failed` stays blocked in the journal even
    after the operator resets and re-runs that dependency; without this the whole downstream
    subtree needs a second manual `reset`.
    """
    hard = job.get("hard") or []
    return bool(hard) and all(
        (rows.get(dep) or {}).get("state") == "passed" for dep in hard
    )


def rearm(root, choose, in_place=False, hours=None):
    """Re-arm chosen jobs to pending.

    By default archives jobs/<key> and keeps prior error as feedback. With in_place=True,
    preserves the latest attempt's cell directory (git commits, notes, caches) so config/model
    fixes resume without discarding hours of tuning work.
    """
    root = Path(root).resolve()
    with exclusive_file(root / "controller.lock"):
        journal = Journal(root / "state.sqlite")
        try:
            rows = journal.rows()
            targets = choose(rows)
            for key in targets:
                require(key in rows, f"unknown job {key}")
                job_dir = root / "jobs" / key
                if in_place:
                    cells = sorted(
                        (p for p in job_dir.glob("attempt-*/cell") if p.is_dir()),
                        key=lambda p: int(p.parent.name.split("-")[1]),
                    )
                    payload = {"attempts": 0, "error": ""}
                    if cells:
                        payload["resume_cell"] = str(cells[-1])
                        if hours is not None:
                            payload["resume_hours"] = float(hours)
                    elif job_dir.exists():
                        job_dir.rename(job_dir.with_name(f"{key}.previous-{time.time_ns()}"))
                    journal.set(key, "pending", payload)
                else:
                    if job_dir.exists():
                        job_dir.rename(job_dir.with_name(f"{key}.previous-{time.time_ns()}"))
                    prior_err = rows[key].get("error", "")
                    if prior_err in ("campaign stopped/deadline", "campaign stopped by operator", "run stopped/deadline"):
                        prior_err = ""
                    journal.set(key, "pending", {"attempts": 0, "error": prior_err})
        finally:
            journal.close()
        (root / "STOP").unlink(missing_ok=True)
    return targets


def admit(ready, free_gpus, free_slots):
    """Pick ready jobs to start now; `ready` is [(job, gpu_need)] in plan order.

    Widest jobs go first and nothing narrower may jump a wide job that is waiting for cards,
    so 1-card blocks cannot starve an 8-card stage. Jobs needing no card only use a slot.
    """
    started, waiting_wide = [], False
    for job, need in sorted(ready, key=lambda item: -item[1]):
        if len(started) >= free_slots:
            break
        if need and (waiting_wide or need > free_gpus):
            waiting_wide = True
            continue
        started.append((job, need))
        free_gpus -= need
    return started


def git(repo, *args, **kwargs):
    return subprocess.check_output(["git", "-C", str(repo), *args], timeout=120, **kwargs)


def head(repo):
    return git(repo, "rev-parse", "HEAD", text=True).strip()


def clone_snapshot(source, target, include_dirty=False):
    source, target = Path(source), Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        return head(target)
    final_target = target
    target = final_target.with_name(final_target.name + f".staging-{uuid.uuid4().hex}")
    subprocess.run(
        ["git", "clone", "--quiet", "--no-hardlinks", str(source), str(target)],
        check=True,
        timeout=180,
    )
    # `git clone` leaves git submodule directories (such as EvoKernel's skills/KernelWiki,
    # iket-profiling-skill, ncu-report-skill) empty. Copy any populated submodule trees under
    # skills/ from the source checkout so isolated snapshots preserve all agent skills.
    src_skills = source / "skills"
    dst_skills = target / "skills"
    if src_skills.is_dir() and dst_skills.is_dir():
        for src_child in sorted(src_skills.iterdir()):
            if not src_child.is_dir() or src_child.name.startswith("."):
                continue
            dst_child = dst_skills / src_child.name
            has_src_files = any(p.is_file() and ".git" not in p.parts for p in src_child.rglob("*"))
            has_dst_files = dst_child.is_dir() and any(
                p.is_file() and ".git" not in p.parts for p in dst_child.rglob("*")
            )
            if has_src_files and not has_dst_files:
                if dst_child.exists():
                    shutil.rmtree(dst_child)
                shutil.copytree(
                    src_child,
                    dst_child,
                    symlinks=True,
                    ignore=shutil.ignore_patterns(".git"),
                )
    if include_dirty:
        diff = git(source, "diff", "HEAD", "--binary")
        if diff:
            subprocess.run(
                ["git", "-C", str(target), "apply", "--binary", "-"],
                input=diff,
                check=True,
                timeout=120,
            )
        untracked = git(source, "ls-files", "--others", "--exclude-standard", "-z").split(b"\0")
        for item in untracked:
            if not item:
                continue
            rel = Path(os.fsdecode(item))
            src, dst = source / rel, target / rel
            if src.is_symlink():
                raise ValueError(f"untracked symlink requires a committed snapshot: {src}")
            if src.stat().st_size > 16 * 1024 * 1024:
                raise ValueError(
                    f"untracked file exceeds snapshot limit; commit/ignore explicitly: {src}"
                )
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
        git(target, "add", "-A")
        if git(target, "status", "--porcelain").strip():
            git(
                target,
                "-c",
                "user.name=E2E Tool",
                "-c",
                "user.email=e2etool@localhost",
                "commit",
                "-qm",
                "Snapshot supplied working tree for isolated tuning",
            )
    commit = head(target)
    target.rename(final_target)
    return commit


def _e2e_decision(rows, job_id):
    row = (rows or {}).get(job_id) or {}
    if row.get("state") != "passed" or not row.get("result_path"):
        return None
    try:
        return read_json(row["result_path"]).get("decision")
    except Exception:
        return None


def _decide_result(rows, job_id):
    row = (rows or {}).get(job_id) or {}
    if row.get("state") != "passed" or not row.get("result_path"):
        return None
    try:
        return read_json(row["result_path"])
    except Exception:
        return None


def _block_amdahl_from_rows(block_shares, block_pass_groups, rows, min_block_e2e_gain=0.0):
    """Compute Amdahl expected E2E speedup once all block jobs in ``block_pass_groups`` are terminal."""
    if not rows or not block_shares or not block_pass_groups:
        return None
    all_jids = [jid for group in block_pass_groups.values() for jid in group]
    if not all_jids or not all((rows.get(jid) or {}).get("state") in TERMINAL for jid in all_jids):
        return None
    speedups = {}
    for bid, group in block_pass_groups.items():
        best_sp = None
        for jid in group:
            row = rows.get(jid) or {}
            if row.get("state") != "passed" or not row.get("result_path"):
                continue
            try:
                res = read_json(row["result_path"])
                gm = (res.get("best") or {}).get("all_geomean")
                if isinstance(gm, (int, float)) and not isinstance(gm, bool) and gm > 0:
                    best_sp = max(best_sp or 0.0, float(gm))
            except Exception:
                continue
        if best_sp is not None:
            speedups[bid] = best_sp
    summary = amdahl_expected_e2e_speedup(block_shares, speedups)
    if min_block_e2e_gain and float(min_block_e2e_gain) > 0:
        summary["min_block_e2e_gain"] = float(min_block_e2e_gain)
        summary["below_min_block_e2e_gain"] = summary["expected_e2e_speedup"] < float(min_block_e2e_gain)
    return summary


def _expand_review_chain(
    add,
    jobs,
    rows,
    round_no,
    hard,
    first_pass_id,
    *,
    review_target,
    base_name,
    max_passes,
    track,
    extra_review=None,
    extra_pass=None,
):
    """Expand multi-pass review -> refinement chains (.p2, .p3, ...) for any stage type.

    Returns (passes, chain_job_ids, settled_bool). Replaces four copy-pasted review loops.
    """
    passes = [first_pass_id]
    chain = [first_pass_id]
    cur = first_pass_id
    settled = True
    extra_review = extra_review or {}
    extra_pass = extra_pass or {}
    for pno in range(1, max_passes + 1):
        state = (rows.get(cur) or {}).get("state")
        if state not in TERMINAL:
            settled = False
            break
        if state != "passed" or pno >= max_passes:
            break
        rev_suffix = f"review.{base_name}" if pno == 1 else f"review.{base_name}.p{pno}"
        rev_id = add(rev_suffix, round_no, hard=[*hard, cur])
        jobs[-1].update(
            stage="review",
            review_target=review_target,
            pass_no=pno,
            reviewed_job=cur,
            pass_history_jobs=list(passes),
            **extra_review,
        )
        chain.append(rev_id)
        rev_state = (rows.get(rev_id) or {}).get("state")
        rev_res = _decide_result(rows, rev_id)
        if rev_state not in TERMINAL:
            settled = False
            break
        if rev_res and rev_res.get("decision") == "continue":
            next_pno = pno + 1
            next_id = add(f"{base_name}.p{next_pno}", round_no, hard=hard, soft=[cur, rev_id])
            jobs[-1].update(
                stage=review_target,
                pass_no=next_pno,
                prev_pass_job=cur,
                review_job=rev_id,
                track=track,
                **extra_pass,
            )
            chain.append(next_id)
            passes.append(next_id)
            cur = next_id
            continue
        break
    return passes, chain, settled


def build_plan(cfg, discoveries=None, baselines=None, rows=None):
    discoveries, baselines, rows = discoveries or {}, baselines or {}, rows or {}
    workflow = cfg.get("workflow", "staged")
    budget = cfg["budget"]
    policy = budget.get("round_policy", "autonomous" if workflow == "autonomous" else "fixed")
    max_rounds = budget.get("max_rounds", budget["rounds"]) if policy == "autonomous" else budget["rounds"]
    max_rejects = budget.get("max_consecutive_rejects", 1)
    auto_full = bool(budget.get("auto_full", False))
    sr = budget.get("stage_review") or {}
    serving_opt_enabled = bool(budget.get("serving_opt_enabled", False))
    review_block = bool(sr.get("block", False))
    review_layer = bool(sr.get("layer", False))
    review_serving = bool(sr.get("serving_opt", False)) and serving_opt_enabled
    max_block_passes = int(sr.get("max_block_passes", 3))
    max_layer_passes = int(sr.get("max_layer_passes", 2))
    max_serving_passes = int(sr.get("max_serving_passes", 2))
    reprofile_between = bool(budget.get("reprofile_between_rounds", False))
    parallel_tracks = bool(budget.get("parallel_tracks", False)) and serving_opt_enabled
    jobs = []
    for layout in cfg["parallel"]:
        prefix = layout["name"]
        variant_ids = layer_variant_ids(layout)

        def add(stage, round_no=0, hard=(), soft=(), prefix=prefix):
            job_id = f"{prefix}.r{round_no}.{stage}"
            jobs.append(
                {
                    "id": job_id,
                    "layout": prefix,
                    "round": round_no,
                    "stage": stage,
                    "hard": list(hard),
                    "soft": list(soft),
                }
            )
            return job_id

        if workflow == "autonomous":
            # Minimal trust-boundary loop: frozen baseline -> autonomous optimize rounds -> controller e2e.
            baseline = add("baseline")
            previous = []
            accepted_rounds = []
            round_commit_jobs = {}
            consecutive_rejects = 0
            rounds_finished = False
            for n in range(1, max_rounds + 1):
                opt_id = add("optimize", n, hard=[baseline], soft=previous)
                jobs[-1].update(track="autonomous")
                opt_state = (rows.get(opt_id) or {}).get("state")
                opt_res = _decide_result(rows, opt_id)
                if opt_state not in TERMINAL:
                    break
                if opt_state != "passed":
                    consecutive_rejects += 1
                    if consecutive_rejects >= max_rejects or n == max_rounds:
                        rounds_finished = True
                        break
                    previous = [opt_id]
                    continue
                if opt_res and opt_res.get("stop") is True and opt_res.get("no_changes") is True:
                    rounds_finished = True
                    break
                e2e = add("e2e", n, hard=[baseline, opt_id])
                jobs[-1].update(commit_job=opt_id, track="autonomous")
                round_commit_jobs[n] = opt_id
                dec_e2e = _e2e_decision(rows, e2e)
                e2e_state = (rows.get(e2e) or {}).get("state")
                if dec_e2e is not None:
                    if dec_e2e.get("accepted"):
                        accepted_rounds.append((n, dec_e2e))
                        consecutive_rejects = 0
                    else:
                        consecutive_rejects += 1
                elif e2e_state in ("failed", "blocked", "skipped", "cancelled"):
                    consecutive_rejects += 1
                if e2e_state not in TERMINAL:
                    break
                if opt_res and opt_res.get("stop") is True:
                    rounds_finished = True
                    break
                if consecutive_rejects >= max_rejects:
                    rounds_finished = True
                    break
                if n == max_rounds:
                    rounds_finished = True
                    break
                previous = [e2e]
            if auto_full and rounds_finished and accepted_rounds:
                best_r, best_dec = max(accepted_rounds, key=lambda item: item[1].get("speedup") or 0.0)
                if not best_dec.get("final", True):
                    win_commit = round_commit_jobs[best_r]
                    add("e2e_full", best_r, hard=[baseline, win_commit, f"{prefix}.r{best_r}.e2e"])
                    jobs[-1].update(commit_job=win_commit, track="autonomous")
            continue

        discover = add("discover")
        baseline = add("baseline", hard=[discover])
        capture = add("capture", hard=[discover, baseline])
        discovered = discoveries.get(prefix)
        if not discovered or prefix not in baselines:
            # Operator blocks and auto-discovered layer variants are chosen from baseline shares.
            continue
        variant_ids = effective_layer_variant_ids(layout, discovered)
        previous = []
        accepted_rounds = []
        round_commit_jobs = {}
        consecutive_rejects = 0
        rounds_finished = False
        for n in range(1, max_rounds + 1):
            prior_dec = _decide_result(rows, f"{prefix}.r{n - 1}.decide") if n > 1 else None
            track = (prior_dec or {}).get("next_track") or "kernel_layer"
            if track == "serving_host" and not serving_opt_enabled:
                track = "kernel_layer"
            do_re_capture = bool((prior_dec or {}).get("re_capture"))
            focus_blocks = (prior_dec or {}).get("focus_blocks")
            focus_variants = (prior_dec or {}).get("focus_layer_variants")

            if track == "compose":
                hard = [discover, baseline, capture]
                compose_id = add("compose", n, hard=hard, soft=previous)
                jobs[-1].update(track="compose", compose_sources=[])
                commit_job = compose_id
                round_commit_jobs[n] = commit_job
                round_id = add("round", n, hard=[discover, baseline, capture, commit_job])
                jobs[-1].update(commit_job=commit_job, track="compose")
                e2e = add("e2e", n, hard=[discover, baseline, capture, commit_job, round_id])
                jobs[-1].update(commit_job=commit_job, track="compose")
            elif track == "serving_host":
                hard = [discover, baseline, capture]
                serving_p1 = add("serving_opt", n, hard=hard, soft=previous)
                jobs[-1].update(pass_no=1, track="serving_host")
                serving_passes = [serving_p1]
                serving_settled = True
                if review_serving:
                    serving_passes, _, serving_settled = _expand_review_chain(
                        add, jobs, rows, n, hard, serving_p1,
                        review_target="serving_opt",
                        base_name="serving_opt",
                        max_passes=max_serving_passes,
                        track="serving_host",
                    )
                if review_serving and not serving_settled:
                    break
                commit_job = serving_passes[-1]
                round_commit_jobs[n] = commit_job
                round_id = add("round", n, hard=[discover, baseline, capture, commit_job])
                jobs[-1].update(commit_job=commit_job, track="serving_host")
                e2e = add("e2e", n, hard=[discover, baseline, capture, commit_job, round_id])
                jobs[-1].update(commit_job=commit_job, track="serving_host")
            else:
                if n > 1 and do_re_capture:
                    round_capture = add("capture", n, hard=[discover, baseline, *previous])
                    jobs[-1].update(track="kernel_layer")
                    hard = [discover, baseline, round_capture]
                else:
                    hard = [discover, baseline, capture]
                # Operator blocks run side by side on rank 0's shard; when budget.stage_review.block
                # is enabled, each passing block gets a review gate that may trigger further
                # refinement passes (.p2, .p3, ...) before advancing to the layer stage.
                all_blocks = discovered["block_plan"]["blocks"]
                if focus_blocks:
                    selected_blocks = [b for b in all_blocks if b["id"] in set(focus_blocks)]
                    active_blocks = selected_blocks or all_blocks
                else:
                    active_blocks = all_blocks
                modules = []
                block_pass_groups = {}
                all_blocks_settled = True
                for block in active_blocks:
                    bid = block["id"]
                    ckey = block_key(bid)
                    p1_id = add("block." + bid, n, hard=hard, soft=previous)
                    jobs[-1].update(stage="block", block_id=bid, contract_key=ckey, pass_no=1, track="kernel_layer")
                    if review_block:
                        pass_ids, chain_ids, settled = _expand_review_chain(
                            add, jobs, rows, n, hard, p1_id,
                            review_target="block",
                            base_name=f"block.{bid}",
                            max_passes=max_block_passes,
                            track="kernel_layer",
                            extra_review={"block_id": bid, "contract_key": ckey},
                            extra_pass={"block_id": bid, "contract_key": ckey},
                        )
                        modules.extend(chain_ids)
                        if not settled:
                            all_blocks_settled = False
                    else:
                        pass_ids = [p1_id]
                        modules.append(p1_id)
                    block_pass_groups[bid] = pass_ids

                if review_block and not all_blocks_settled:
                    break

                # Amdahl theoretical E2E gain from passing blocks + optional strong-block fast-track E2E.
                base_shares = (baselines or {}).get(prefix, {}).get("block_shares") or {}
                min_block_gain = float((cfg.get("gates") or {}).get("min_block_e2e_gain", 0.0) or 0.0)
                block_amdahl = _block_amdahl_from_rows(
                    base_shares, block_pass_groups, rows, min_block_e2e_gain=min_block_gain
                )
                ft_e2e = None
                ft_int = None
                if (
                    bool(budget.get("block_fast_track_e2e", False))
                    and block_amdahl is not None
                    and block_amdahl["expected_e2e_speedup"] >= float(budget.get("block_fast_track_min_e2e_speedup", 1.03))
                ):
                    ft_int = add("integrate.blocks", n, hard=hard, soft=modules)
                    jobs[-1].update(stage="integrate", track="block_fast_track", block_amdahl=block_amdahl)
                    ft_rnd = add("round.blocks", n, hard=[discover, baseline, capture, ft_int])
                    jobs[-1].update(stage="round", commit_job=ft_int, track="block_fast_track")
                    ft_e2e = add("e2e.blocks", n, hard=[discover, baseline, capture, ft_int, ft_rnd])
                    jobs[-1].update(stage="e2e", commit_job=ft_int, track="block_fast_track", block_amdahl=block_amdahl)

                # Layer stage(s): single default `layer` when layer_variants is empty, or one
                # independent `layer.<vid>` cell + review chain per declared heterogeneous variant.
                composite = {}
                composites = []
                all_layer_finals = []
                layers_settled = True
                if not variant_ids:
                    layer_p1 = add("layer", n, hard=hard, soft=modules)
                    jobs[-1].update(pass_no=1, block_pass_groups=block_pass_groups, track="kernel_layer")
                    if block_amdahl is not None:
                        jobs[-1]["block_amdahl"] = block_amdahl
                    if review_layer:
                        layer_passes, layer_chain, layers_settled = _expand_review_chain(
                            add, jobs, rows, n, hard, layer_p1,
                            review_target="layer",
                            base_name="layer",
                            max_passes=max_layer_passes,
                            track="kernel_layer",
                            extra_pass={"block_pass_groups": block_pass_groups},
                        )
                    else:
                        layer_passes, layer_chain = [layer_p1], [layer_p1]
                    composite["layer"] = layer_passes[-1]
                    composites.extend(layer_chain)
                    all_layer_finals.append(layer_passes[-1])
                else:
                    if focus_variants:
                        selected_variants = [v for v in variant_ids if v in set(focus_variants)]
                        active_variants = selected_variants or list(variant_ids)
                    else:
                        active_variants = list(variant_ids)
                    for vid in active_variants:
                        ckey = layer_key(vid)
                        vspec = layer_variant_spec(layout, discovered, vid)
                        v_blocks = (
                            set(vspec["blocks"])
                            if isinstance(vspec, dict) and vspec.get("blocks")
                            else None
                        )
                        variant_pass_groups = (
                            {bid: pids for bid, pids in block_pass_groups.items() if bid in v_blocks}
                            if v_blocks is not None
                            else block_pass_groups
                        )
                        lp1 = add(f"layer.{vid}", n, hard=hard, soft=modules)
                        jobs[-1].update(
                            stage="layer",
                            layer_variant=vid,
                            contract_key=ckey,
                            pass_no=1,
                            block_pass_groups=variant_pass_groups,
                            track="kernel_layer",
                        )
                        if review_layer:
                            v_passes, v_chain, settled = _expand_review_chain(
                                add, jobs, rows, n, hard, lp1,
                                review_target="layer",
                                base_name=f"layer.{vid}",
                                max_passes=max_layer_passes,
                                track="kernel_layer",
                                extra_review={"layer_variant": vid, "contract_key": ckey},
                                extra_pass={
                                    "layer_variant": vid,
                                    "contract_key": ckey,
                                    "block_pass_groups": variant_pass_groups,
                                },
                            )
                            if not settled:
                                layers_settled = False
                        else:
                            v_passes, v_chain = [lp1], [lp1]
                        composite[ckey] = v_passes[-1]
                        composites.extend(v_chain)
                        all_layer_finals.append(v_passes[-1])
                    composite["layer"] = all_layer_finals

                if review_layer and not layers_settled:
                    break

                for route in layout["routes"]:
                    soft_after = []
                    for dep_key in route["after"]:
                        val = composite.get(dep_key)
                        if isinstance(val, list):
                            soft_after.extend(val)
                        elif val is not None:
                            soft_after.append(val)
                    rid = add(
                        "route." + route["id"],
                        n,
                        hard=hard,
                        soft=soft_after,
                    )
                    jobs[-1].update(stage="route", route_id=route["id"], contract_key=route["id"], track="kernel_layer")
                    composite[route["id"]] = rid
                    composites.append(rid)
                integrate = add("integrate", n, hard=hard, soft=[*modules, *composites])
                jobs[-1].update(track="kernel_layer")
                if parallel_tracks:
                    srv_id = add("serving_opt", n, hard=hard, soft=previous)
                    jobs[-1].update(pass_no=1, track="serving_host")
                    compose_id = add("compose", n, hard=[*hard, integrate, srv_id])
                    jobs[-1].update(track="compose", compose_sources=[integrate, srv_id])
                    commit_job = compose_id
                    round_track = "compose"
                else:
                    commit_job = integrate
                    round_track = "kernel_layer"
                round_commit_jobs[n] = commit_job
                round_id = add("round", n, hard=[discover, baseline, capture, commit_job])
                jobs[-1].update(commit_job=commit_job, track=round_track)
                e2e = add("e2e", n, hard=[discover, baseline, capture, commit_job, round_id])
                jobs[-1].update(commit_job=commit_job, track=round_track)

            dec_e2e = _e2e_decision(rows, e2e)
            e2e_state = (rows.get(e2e) or {}).get("state")
            if dec_e2e is not None:
                if dec_e2e.get("accepted"):
                    accepted_rounds.append((n, dec_e2e))
                    consecutive_rejects = 0
                else:
                    consecutive_rejects += 1
            elif e2e_state in ("failed", "blocked", "skipped", "cancelled"):
                consecutive_rejects += 1

            if policy == "autonomous":
                if e2e_state not in TERMINAL:
                    break
                if n < max_rounds:
                    if consecutive_rejects >= max_rejects:
                        rounds_finished = True
                        break
                    decide_hard = [discover, baseline, capture, e2e]
                    if reprofile_between:
                        reprof_id = add("reprofile", n, hard=[discover, baseline, capture, commit_job, e2e])
                        jobs[-1].update(commit_job=commit_job, track=track)
                        decide_hard.append(reprof_id)
                    decide_id = add("decide", n, hard=decide_hard)
                    dec_res = _decide_result(rows, decide_id)
                    dec_state = (rows.get(decide_id) or {}).get("state")
                    if dec_res is None:
                        if dec_state in ("failed", "blocked", "skipped", "cancelled"):
                            rounds_finished = True
                        break
                    if dec_res.get("decision") == "continue":
                        previous = [decide_id]
                        continue
                    rounds_finished = True
                    break
                else:
                    rounds_finished = True
            else:
                previous = [e2e]
                if n == max_rounds and e2e_state in TERMINAL:
                    rounds_finished = True

        if auto_full and rounds_finished and accepted_rounds:
            best_r, best_dec = max(accepted_rounds, key=lambda item: item[1].get("speedup") or 0.0)
            if not best_dec.get("final", True):
                win_commit = round_commit_jobs.get(best_r, f"{prefix}.r{best_r}.integrate")
                add(
                    "e2e_full",
                    best_r,
                    hard=[
                        discover,
                        baseline,
                        capture,
                        win_commit,
                        f"{prefix}.r{best_r}.e2e",
                    ],
                )
                jobs[-1].update(commit_job=win_commit)
    return jobs


def gateway_error(log, patterns):
    """The first line of the agent log's tail that matches an auth, gateway or policy refusal."""
    try:
        with Path(log).open("rb") as f:
            f.seek(max(0, f.seek(0, os.SEEK_END) - 8192))
            tail = f.read().decode("utf-8", "replace")
    except FileNotFoundError:
        return None
    for line in tail.splitlines():
        if any(re.search(p, line) for p in patterns):
            return line.strip()[:500]
    return None


def dependents(plan, targets):
    """targets plus every job that depends on one of them, hard or soft, transitively."""
    closure = set(targets)
    grew = True
    while grew:
        grew = False
        for job in plan:
            if job["id"] not in closure and closure & set(job["hard"] + job["soft"]):
                closure.add(job["id"])
                grew = True
    return [job["id"] for job in plan if job["id"] in closure]


def passed_row(attempt, request, simulate, elapsed_s):
    """The journal row of a stage whose result validated, as execute and adopt record it."""
    workspace, optimizer = request["workspace"], request["optimizer_workspace"]
    return {
        "attempts": attempt,
        "request_path": request["request_path"],
        "result_path": request["output_path"],
        "result_sha256": file_hash(request["output_path"]),
        "workspace": workspace,
        "optimizer_workspace": optimizer,
        "workspace_commit": "cpu-simulation" if simulate else head(workspace),
        "optimizer_workspace_commit": "cpu-simulation" if simulate else head(optimizer),
        "elapsed_s": elapsed_s,
    }


def finish(root, job_id):
    """End a running cell now: its supervisor stops the launch at the next tick and collects."""
    db = sqlite3.connect(f"file:{root / 'state.sqlite'}?mode=ro", uri=True)
    try:
        row = db.execute("SELECT state FROM jobs WHERE id=?", (job_id,)).fetchone()
    finally:
        db.close()
    require(row is not None, f"unknown job {job_id}")
    require(row[0] == "running", f"{job_id} is {row[0]}, not running")
    cells = sorted((root / "jobs" / job_id).glob("attempt-*/cell/.deadline"),
                   key=lambda p: int(p.parent.parent.name.split("-")[1]))
    require(cells, f"{job_id} has no running cell; finish ends block, layer and route cells")
    deadline = cells[-1]
    was = int(float(deadline.read_text()))
    deadline.write_text(str(int(time.time())))
    return {"action": "finish", "job": job_id, "attempt": deadline.parent.parent.name,
            "deadline_was": was}


def adopt(root, job_id, attempt):
    """Record an attempt whose result validates as the job's pass, without rerunning it."""
    with exclusive_file(root / "controller.lock"):
        folder = root / "jobs" / job_id / attempt
        request = read_json(folder / "request.json")
        require(request["job_id"] == job_id, f"{folder} holds a request for {request['job_id']}")
        require(Path(request["output_path"]).parent == folder, "request output is outside the attempt")
        require(request["stage"] != "e2e", "e2e evidence comes from accept; rerun it instead")
        simulate = read_json(root / "identity.json")["simulate"]
        validate_result(read_json(request["output_path"]), request, folder)
        if not simulate:
            for key in ("workspace", "optimizer_workspace"):
                require(not git(request[key], "status", "--porcelain").strip(),
                        f"{key} has uncommitted changes")
        journal = Journal(root / "state.sqlite")
        try:
            require(job_id in journal.rows(), f"unknown job {job_id}")
            row = passed_row(int(attempt.split("-")[1]), request, simulate, None)
            journal.set(job_id, "passed", {**row, "adopted": attempt})
        finally:
            journal.close()
        (root / "STOP").unlink(missing_ok=True)
    return {"action": "adopt", "job": job_id, "attempt": attempt, "result_sha256": row["result_sha256"]}


class Journal:
    def __init__(self, path):
        self.db = sqlite3.connect(path)
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute(
            "CREATE TABLE IF NOT EXISTS jobs (id TEXT PRIMARY KEY, state TEXT NOT NULL, data TEXT NOT NULL)"
        )
        self.db.execute(
            "CREATE TABLE IF NOT EXISTS events (seq INTEGER PRIMARY KEY, ts REAL, job TEXT, state TEXT, detail TEXT)"
        )
        self.db.commit()

    def rows(self):
        return {
            key: {**json.loads(data), "state": state}
            for key, state, data in self.db.execute("SELECT id,state,data FROM jobs")
        }

    def set(self, job_id, state, data):
        encoded = json.dumps(data, ensure_ascii=False, allow_nan=False)
        with self.db:
            self.db.execute("INSERT OR REPLACE INTO jobs VALUES (?,?,?)", (job_id, state, encoded))
            self.db.execute(
                "INSERT INTO events(ts,job,state,detail) VALUES (?,?,?,?)",
                (time.time(), job_id, state, encoded),
            )

    def close(self):
        self.db.close()


class Controller:
    def __init__(self, cfg, run_dir, simulate=False, backend=None):
        if backend is None and not simulate:
            check_agent_commands(cfg)
        self.cfg = cfg
        self.root = Path(run_dir).resolve()
        self.simulate = simulate
        self.stop = threading.Event()
        self.stop_reason = None
        self.backend = backend or AgentBackend()
        self.hardware = get_hardware(cfg["hardware"])
        self.optimizer = get_optimizer(cfg["optimizer"])
        self.optimizer.check_platform(self.hardware)
        pool_cfg = dict(cfg["gpu_pool"])
        if simulate and pool_cfg.get("reservation_dir") == "/tmp/e2etool-reservations":
            pool_cfg["reservation_dir"] = str(self.root / "cpu-locks")
        self.pool = GpuPool(pool_cfg, self.stop, self.hardware, simulate)
        self.plan = build_plan(cfg)
        self.layouts = {p["name"]: p for p in cfg["parallel"]}
        self.caps = {}
        self.root.mkdir(parents=True, exist_ok=True)
        self.db = None
        self._budget_override_mtime = None

    def _reload_budget_override(self):
        """Hot-reload wall_seconds / stage_seconds from budget_override.json without restarting."""
        override_path = self.root / "budget_override.json"
        if not override_path.is_file():
            return False
        try:
            mtime = override_path.stat().st_mtime_ns
        except OSError:
            return False
        if mtime == self._budget_override_mtime:
            return False
        try:
            data = read_json(override_path)
        except Exception:
            return False
        updated = False
        if isinstance(data, dict):
            ws = data.get("wall_seconds")
            if type(ws) is int and ws > 0:
                self.cfg["budget"]["wall_seconds"] = ws
                self.deadline = self.identity["created_at"] + ws
                updated = True
            ss = data.get("stage_seconds")
            if type(ss) is int and ss > 0:
                self.cfg["budget"]["stage_seconds"] = ss
                updated = True
            ch = data.get("cell_hours")
            if isinstance(ch, dict):
                drv_hours = ((self.cfg.get("cell") or {}).get("driver") or {}).get("hours")
                sbs = self.cfg.get("budget", {}).get("stage_seconds_by_stage")
                for st, hrs in ch.items():
                    if isinstance(hrs, (int, float)) and float(hrs) > 0:
                        if isinstance(drv_hours, dict) and st in drv_hours:
                            drv_hours[st] = float(hrs)
                            updated = True
                        if isinstance(sbs, dict):
                            sbs[st] = max(int(float(hrs) * 3600) + 1800, 1800)
                            updated = True
        self._budget_override_mtime = mtime
        return updated

    def initialize(self):
        identity_path = self.root / "identity.json"
        fresh = not identity_path.exists()
        if fresh:
            self.identity = {
                "run_id": uuid.uuid4().hex,
                "config_hash": digest(self.cfg),
                "simulate": self.simulate,
                "created_at": time.time(),
                "files_sha256": referenced_files(self.cfg),
            }
        else:
            self.identity = read_json(identity_path)
            require(
                self.identity["config_hash"] == digest(self.cfg),
                "config changed: start a new run directory",
            )
            require(
                self.identity["simulate"] == self.simulate,
                "cannot mix CPU simulation with real runs",
            )
            files = referenced_files(self.cfg)
            changed = sorted(p for p in {*files, *self.identity.get("files_sha256", {})}
                             if files.get(p) != self.identity.get("files_sha256", {}).get(p))
            require(
                not changed,
                f"referenced file(s) changed since the run started: {changed}; start a new run "
                f"directory, or record the change with run.py extend {self.root}",
            )
        self.skill_bundle = freeze_skills(self.cfg, self.root / "snapshots" / "skills")
        # Canonical lightweight read-only asset package root (capture tensors, baseline source,
        # optional reference seeds, and docs). Model weights stay at the read-only model.weights
        # checkpoint and are never copied here.
        self.bench_assets_dir = (self.root / "bench_assets").resolve()
        for sub in ("capture", "baselines", "references", "docs"):
            (self.bench_assets_dir / sub).mkdir(parents=True, exist_ok=True)
        if fresh:
            self.identity["skills_sha256"] = self.skill_bundle["sha256"]
            if not self.simulate:
                self.identity["sources"] = {
                    kind: clone_snapshot(
                        self.cfg[kind]["repo"], self.root / "snapshots" / kind, True
                    )
                    for kind in ("model", "optimizer")
                }
            write_json(identity_path, self.identity)
            write_json(self.root / "config.json", self.cfg)
            write_json(self.root / "plan.json", self.plan)
        require(
            self.identity["skills_sha256"] == self.skill_bundle["sha256"],
            "frozen skill identity changed",
        )
        self.deadline = self.identity["created_at"] + self.cfg["budget"]["wall_seconds"]
        self._reload_budget_override()
        self.db = Journal(self.root / "state.sqlite")
        self.refresh_plan()
        rows = self.db.rows()
        for job in self.plan:
            current = rows.get(job["id"])
            if current is None:
                self.db.set(job["id"], "pending", {"attempts": 0})
            elif current["state"] == "running":
                # Recover owned resources before retrying an interrupted stage.
                job_dir = self.root / "jobs" / job["id"]
                for process_file in job_dir.glob("attempt-*/*.process.json"):
                    recover_process(process_file)
                for request_file in job_dir.glob("attempt-*/request.json"):
                    cleanup_containers(read_json(request_file))
                if job_dir.exists():
                    job_dir.rename(job_dir.with_name(job["id"] + f".interrupted-{time.time_ns()}"))
                self.db.set(
                    job["id"],
                    "pending",
                    {**current, "error": "interrupted stage recovered"},
                )
            elif current["state"] == "passed":
                require(
                    file_hash(current["result_path"]) == current["result_sha256"],
                    f"saved result tampered: {job['id']}",
                )
                request = read_json(current["request_path"])
                validate_result(
                    read_json(current["result_path"]),
                    request,
                    Path(current["result_path"]).parent,
                )
                if not self.simulate:
                    for key in ("workspace", "optimizer_workspace"):
                        require(
                            head(current[key]) == current[key + "_commit"],
                            f"saved checkout changed: {job['id']}",
                        )
                        require(
                            not git(current[key], "status", "--porcelain").strip(),
                            f"saved checkout dirty: {job['id']}",
                        )
        # Re-arm jobs that were blocked only because a dependency had failed: after the
        # operator resets and re-passes that dependency, a blocked job must become runnable
        # again without a second, manual `reset` of every downstream node.
        rows = self.db.rows()
        for job in self.plan:
            current = rows.get(job["id"])
            if current is None or current["state"] != "blocked":
                continue
            if rearmable_blocked(job, rows):
                self.db.set(job["id"], "pending", {**current, "error": ""})
                rows[job["id"]] = {"state": "pending"}
        # An expired wall budget used to turn every pending job into `cancelled` silently.
        # Say what happened and what to run instead.
        pending = [jid for jid, row in rows.items() if row["state"] in ("pending", "running")]
        if not self.simulate and time.time() >= self.deadline and pending:
            raise ValueError(
                "campaign wall budget expired at "
                f"{time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(self.deadline))}; "
                f"{len(pending)} job(s) still pending. Extend the budget first: "
                f"run.py extend {self.root} --wall-seconds <seconds>"
            )
        if not self.simulate:
            for kind, commit in self.identity["sources"].items():
                require(
                    head(self.root / "snapshots" / kind) == commit,
                    "immutable source snapshot changed",
                )

    def refresh_plan(self):
        rows = self.db.rows()
        discoveries = {}
        for name in self.layouts:
            row = rows.get(f"{name}.r0.discover", {})
            if row.get("state") == "passed":
                require(
                    file_hash(row["result_path"]) == row["result_sha256"],
                    "discovery evidence changed",
                )
                result = read_json(row["result_path"])
                validate_result(
                    result, read_json(row["request_path"]), Path(row["result_path"]).parent
                )
                discoveries[name] = result
        baselines = {}
        for name in self.layouts:
            row = rows.get(f"{name}.r0.baseline", {})
            if row.get("state") == "passed":
                require(
                    file_hash(row["result_path"]) == row["result_sha256"],
                    "baseline evidence changed",
                )
                baselines[name] = read_json(row["result_path"])
        self.caps = {
            name: tuning_capabilities(found, self.cfg, baselines.get(name), layout=self.layouts[name])
            for name, found in discoveries.items()
        }
        self.plan = build_plan(self.cfg, discoveries, baselines, rows)
        for job in self.plan:
            if job["id"] not in rows:
                self.db.set(job["id"], "pending", {"attempts": 0})
        write_json(self.root / "plan.json", self.plan)

    def lookup(self, rows, job, stage, round_no=0):
        key = f"{job['layout']}.r{round_no}.{stage}"
        data = rows.get(key, {})
        return read_json(data["result_path"]) if data.get("state") == "passed" else None

    def _best_passing_job(self, job_ids, rows):
        """Pick the highest-geomean passing job among multi-pass refinements (falling back to latest)."""
        best_id, best_score = None, None
        for jid in job_ids:
            row = rows.get(jid, {})
            if row.get("state") != "passed" or not row.get("result_path"):
                continue
            score = None
            try:
                res = read_json(row["result_path"])
                gm = (res.get("best") or {}).get("all_geomean")
                if isinstance(gm, (int, float)) and not isinstance(gm, bool):
                    score = float(gm)
            except Exception:
                score = None
            if best_id is None:
                best_id, best_score = jid, score
            elif score is not None and (best_score is None or score >= best_score):
                best_id, best_score = jid, score
            elif score is None and best_score is None:
                best_id = jid
        return best_id

    def seeds(self, job, rows):
        """Judged bests a cell starts from: its own previous pass/round, and its passed upstream
        blocks, layer or routes of this round."""
        sources = []
        if job.get("prev_pass_job"):
            sources.append(job["prev_pass_job"])
        elif job["round"] > 1:
            prev_base = job["id"].replace(f".r{job['round']}.", f".r{job['round'] - 1}.", 1)
            prev_passes = [prev_base] + sorted(
                jid for jid in rows if jid.startswith(prev_base + ".p")
            )
            winner = self._best_passing_job(prev_passes, rows)
            sources.append(winner or prev_base)
        pass_groups_by_winner = {}
        if job["stage"] == "layer" and job.get("block_pass_groups") is not None:
            for pass_ids in job["block_pass_groups"].values():
                winner = self._best_passing_job(pass_ids, rows)
                if winner and winner not in sources:
                    sources.append(winner)
                if winner:
                    pass_groups_by_winner[winner] = list(pass_ids)
        elif job["stage"] in ("layer", "route"):
            # The layer starts from the operator blocks; a route from what it runs after.
            for d in job["soft"]:
                if (".block." in d or ".route." in d or d.endswith(".layer") or ".layer." in d) and ".review." not in d:
                    if d not in sources:
                        sources.append(d)
        seeds = []
        for source in sources:
            row = rows.get(source, {})
            if row.get("state") != "passed":
                continue
            result = read_json(row["result_path"])
            best = result.get("best") or {}
            sub_id = best.get("submission_id") or next(
                (j.get("submission_id") for j in result.get("judges", []) + result.get("evaluations", [])),
                "unknown",
            )
            # Aggregate all passing candidate exports (top-K from this job + any other passing
            # passes of the same block) so layer cells can inspect and pick the best compatible kernels.
            candidates = []
            seen_subs = set()
            for cand in result.get("candidate_exports") or []:
                cid = str(cand.get("submission_id") or "")
                if cid and cid in seen_subs:
                    continue
                if cid:
                    seen_subs.add(cid)
                candidates.append(cand)
            for peer_id in pass_groups_by_winner.get(source, []):
                if peer_id == source:
                    continue
                peer_row = rows.get(peer_id, {})
                if peer_row.get("state") != "passed":
                    continue
                try:
                    peer_res = read_json(peer_row["result_path"])
                except Exception:
                    continue
                peer_cands = peer_res.get("candidate_exports") or [
                    {
                        "rank": len(candidates) + 1,
                        "submission_id": (peer_res.get("best") or {}).get("submission_id", peer_id),
                        "all_geomean": (peer_res.get("best") or {}).get("all_geomean", "unknown"),
                        "score_mean": (peer_res.get("best") or {}).get("score_mean"),
                        "msg": f"from {peer_id}",
                        "exports": peer_res.get("kernel_exports") or [],
                    }
                ]
                for cand in peer_cands:
                    cid = str(cand.get("submission_id") or "")
                    if cid and cid in seen_subs:
                        continue
                    if cid:
                        seen_subs.add(cid)
                    candidates.append(cand)

            def _cand_score(c):
                v = c.get("all_geomean")
                return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else -1.0

            if candidates:
                candidates.sort(key=_cand_score, reverse=True)
                candidates = [{**c, "rank": i} for i, c in enumerate(candidates, start=1)]

            entry = {
                "name": source.split(".", 2)[2].replace(".", "-"),
                "source": source,
                "submission_id": sub_id,
                "all_geomean": best.get("all_geomean", "unknown"),
                "kernel_exports": result["kernel_exports"],
            }
            if candidates:
                entry["candidate_exports"] = candidates
            seeds.append(entry)
        return seeds

    def gpu_need(self, job):
        stage = job["stage"]
        if stage in ("discover", "decide"):
            return 0
        if stage == "review":
            sr = self.cfg["budget"].get("stage_review") or {}
            world = self.layouts[job["layout"]]["world_size"]
            spec = sr.get("gpus", 0)
            if sr.get("e2e_probe") and spec == 0:
                return world
            if spec == "world_size":
                return world
            if spec == "inherit":
                target = job.get("review_target", "layer")
                if target == "serving_opt":
                    return world
                ckey = job.get("contract_key") or target
                return self.caps[job["layout"]][ckey]["gpus"]
            return min(int(spec), world)
        if stage in CELL_STAGES:
            return self.caps[job["layout"]][job.get("contract_key", stage)]["gpus"]
        return self.layouts[job["layout"]]["world_size"]

    def skip_reason(self, job, rows):
        if job["stage"] in CELL_STAGES:
            discovered = self.lookup(rows, job, "discover")
            if not discovered:
                return None
            cap = self.caps[job["layout"]][job.get("contract_key", job["stage"])]
            if not cap["supported"]:
                return f"N/A: {cap['reason']} ({cap['source_refs']})"
        if job["stage"] == "integrate":
            if not any(rows[k]["state"] == "passed" for k in job["soft"] if ".review." not in k):
                return "no passing optimization artifact; retain baseline"
        return None

    def _review_context(self, job, rows):
        sr = self.cfg["budget"].get("stage_review") or {}
        target = job.get("review_target", "block")
        if target == "block":
            max_passes = int(sr.get("max_block_passes", 3))
        elif target == "serving_opt":
            max_passes = int(sr.get("max_serving_passes", 2))
        else:
            max_passes = int(sr.get("max_layer_passes", 2))
        history = []
        for idx, jid in enumerate(job.get("pass_history_jobs") or [job.get("reviewed_job")], start=1):
            if not jid:
                continue
            row = rows.get(jid, {})
            entry = {
                "pass_no": idx,
                "job_id": jid,
                "state": row.get("state"),
                "elapsed_s": row.get("elapsed_s"),
                "result_path": row.get("result_path"),
            }
            if row.get("state") == "passed" and row.get("result_path"):
                try:
                    res = read_json(row["result_path"])
                    entry["best"] = res.get("best")
                    entry["adaptive_decision"] = res.get("adaptive_decision")
                    entry["serving_ab"] = res.get("serving_ab")
                    entry["step_breakdown_after"] = res.get("step_breakdown_after")
                    entry["artifacts"] = res.get("artifacts", [])
                except Exception:
                    pass
            history.append(entry)
        return {
            "target": target,
            "block_id": job.get("block_id"),
            "layer_variant": job.get("layer_variant"),
            "round": job["round"],
            "pass_no": job.get("pass_no", 1),
            "max_passes": max_passes,
            "remaining_passes": max(0, max_passes - int(job.get("pass_no", 1))),
            "min_headroom_pct": sr.get("min_headroom_pct", 1.0),
            "correctness_mode": self.cfg["gates"].get("correctness_mode", "strict"),
            "profile_roofline": bool(sr.get("profile_roofline", True)),
            "e2e_probe": bool(sr.get("e2e_probe", False)),
            "audit_task_and_cases": bool(sr.get("audit_task_and_cases", True)),
            "remaining_wall_seconds": max(0, int(self.deadline - time.time())),
            "estimated_pass_seconds": stage_seconds(self.cfg, target),
            "pass_history": history,
        }

    def _round_commit_job_id(self, layout_name, round_no, rows):
        """Return the commit-producing job id for round_no (optimize, compose, serving_opt, or integrate)."""
        opt_id = f"{layout_name}.r{round_no}.optimize"
        if (rows.get(opt_id) or {}).get("state") == "passed":
            return opt_id
        compose_id = f"{layout_name}.r{round_no}.compose"
        if (rows.get(compose_id) or {}).get("state") == "passed":
            return compose_id
        prefix = f"{layout_name}.r{round_no}.serving_opt"
        serving_passes = [
            jid
            for jid, row in rows.items()
            if (jid == prefix or jid.startswith(prefix + ".p")) and row.get("state") == "passed"
        ]
        if serving_passes:
            def _pass_num(jid):
                return 1 if jid == prefix else int(jid.rsplit(".p", 1)[1])
            return max(serving_passes, key=_pass_num)
        return f"{layout_name}.r{round_no}.integrate"

    def _latest_accepted_integrate(self, layout_name, rows, before_round):
        best_r = None
        for r in range(1, before_round):
            for e2e_id, commit_id in (
                (f"{layout_name}.r{r}.e2e", self._round_commit_job_id(layout_name, r, rows)),
                (f"{layout_name}.r{r}.e2e.blocks", f"{layout_name}.r{r}.integrate.blocks"),
            ):
                e2e_row = rows.get(e2e_id, {})
                commit_row = rows.get(commit_id, {})
                if e2e_row.get("state") == "passed" and commit_row.get("state") == "passed":
                    dec = _e2e_decision(rows, e2e_id) or {}
                    if dec.get("accepted"):
                        best_r = (r, commit_id)
                        break
        if best_r is not None:
            return Path(rows[best_r[1]]["workspace"])
        return None

    def _decision_context(self, job, rows):
        layout_name = job["layout"]
        layout = self.layouts[layout_name]
        history = []
        best = None
        for r in range(1, job["round"] + 1):
            e2e_id = f"{layout_name}.r{r}.e2e"
            dec = _e2e_decision(rows, e2e_id)
            commit_id = self._round_commit_job_id(layout_name, r, rows)
            commit_row = rows.get(commit_id, {})
            layer_row = rows.get(f"{layout_name}.r{r}.layer", {})
            reprof_row = rows.get(f"{layout_name}.r{r}.reprofile", {})
            track = (
                "compose"
                if commit_id.endswith(".compose")
                else ("serving_host" if ".serving_opt" in commit_id else "kernel_layer")
            )
            entry = {
                "round": r,
                "track": track,
                "e2e_state": (rows.get(e2e_id) or {}).get("state"),
                "accepted": bool(dec.get("accepted")) if dec else False,
                "speedup": dec.get("speedup") if dec else None,
                "case_speedups": dec.get("case_speedups") if dec else None,
                "reasons": dec.get("reasons") if dec else [],
                "final": dec.get("final") if dec else None,
                "commit_job": commit_id,
                "integrate_result": commit_row.get("result_path"),
                "layer_result": layer_row.get("result_path"),
                "e2e_result": (rows.get(e2e_id) or {}).get("result_path"),
                "reprofile_result": reprof_row.get("result_path") if reprof_row.get("state") == "passed" else None,
            }
            history.append(entry)
            if entry["accepted"] and (best is None or (entry["speedup"] or 0.0) > (best["speedup"] or 0.0)):
                best = entry
        latest_reprofile = self.lookup(rows, job, "reprofile", job["round"])
        cell_est = (
            stage_seconds(self.cfg, "block") + stage_seconds(self.cfg, "layer")
            if (self.cfg.get("cell") or {}).get("driver")
            else stage_seconds(self.cfg, "layer")
        )
        wall_status = physical_wall_reached(
            (latest_reprofile or {}).get("step_breakdown"),
            self.cfg["budget"].get("physical_wall"),
        )
        serving_opt_enabled = bool(self.cfg["budget"].get("serving_opt_enabled", False))
        return {
            "round": job["round"],
            "max_rounds": self.cfg["budget"].get("max_rounds", self.cfg["budget"]["rounds"]),
            "min_round_speedup": self.cfg["budget"].get("min_round_speedup", 1.01),
            "serving_opt_enabled": serving_opt_enabled,
            "serving_opt_threshold": self.cfg["budget"].get("serving_opt_threshold", 0.10),
            "available_tracks": (
                ["kernel_layer", "serving_host", "compose"]
                if serving_opt_enabled
                else ["kernel_layer", "compose"]
            ),
            "layer_variants": list(
                effective_layer_variant_ids(layout, self.lookup(rows, job, "discover"))
            ),
            "correctness_mode": self.cfg["gates"].get("correctness_mode", "strict"),
            "remaining_wall_seconds": max(0, int(self.deadline - time.time())),
            "estimated_next_round_seconds": cell_est,
            "current_winner": best,
            "latest_reprofile": latest_reprofile,
            "physical_wall_status": wall_status,
            "round_history": history,
            "stage_reviews": {
                jid: read_json(r["result_path"])
                for jid, r in rows.items()
                if f"{layout_name}.r{job['round']}.review." in jid
                and r.get("state") == "passed"
                and r.get("result_path")
            },
        }

    def workspace(self, job, rows, attempt_dir):
        target = attempt_dir / "model"
        if self.simulate:
            target.mkdir(parents=True, exist_ok=True)
            return target
        source = self.root / "snapshots" / "model"
        # Discovery creates reusable deployment adapters; subsequent stages inherit them.
        discover = rows.get(f"{job['layout']}.r0.discover", {})
        if discover.get("state") == "passed":
            source = Path(discover["workspace"])
        if job["stage"] in ("round", "e2e", "e2e_full", "reprofile"):
            commit_id = job.get("commit_job") or self._round_commit_job_id(job["layout"], job["round"], rows)
            source = Path(rows[commit_id]["workspace"])
        elif job["stage"] == "serving_opt" and job.get("prev_pass_job"):
            source = Path(rows[job["prev_pass_job"]]["workspace"])
        elif job["stage"] == "decide":
            latest = self._latest_accepted_integrate(job["layout"], rows, job["round"] + 1)
            if latest is not None:
                source = latest
        elif job["round"] > 1:
            prev_win = self._latest_accepted_integrate(job["layout"], rows, job["round"])
            if prev_win is not None:
                source = prev_win
        clone_snapshot(source, target)
        return target

    def _inherit_prior_attempt(self, job, attempt, folder, workspace, feedback):
        """Carry forward prior attempt ledgers (ATTEMPTS.md/NOTES.md/RESULT.md) and any
        verified `.last_good.json` commit so retries resume instead of restarting from scratch."""
        if attempt <= 1:
            return None
        prev_dir = self.root / "jobs" / job["id"] / f"attempt-{attempt - 1}"
        if not prev_dir.is_dir():
            return None
        prior_files = {}
        dst_dir = folder / "prior_attempt"
        for name in ("ATTEMPTS.md", "NOTES.md", "RESULT.md"):
            candidates = [prev_dir / "cell" / name, prev_dir / name]
            src = next((p for p in candidates if p.is_file()), None)
            if src is not None:
                dst_dir.mkdir(parents=True, exist_ok=True)
                dst = dst_dir / name
                shutil.copy2(src, dst)
                prior_files[name] = str(dst)
        inherited_commit = None
        last_good_path = prev_dir / "cell" / ".last_good.json"
        if not self.simulate and last_good_path.is_file():
            try:
                meta = read_json(last_good_path)
                prev_ws = Path(meta.get("workspace", ""))
                prev_head = meta.get("workspace_head")
                if prev_ws.is_dir() and prev_head and prev_head != "cpu-simulation":
                    # Seed this attempt's workspace from the prior attempt's verified commit.
                    shutil.rmtree(workspace, ignore_errors=True)
                    clone_snapshot(prev_ws, workspace)
                    git(workspace, "reset", "--hard", prev_head)
                    git(workspace, "clean", "-fd")
                    inherited_commit = head(workspace)
            except Exception:
                inherited_commit = None
        if not prior_files and not inherited_commit:
            return None
        return {
            "attempt": attempt - 1,
            "error": feedback,
            "inherited_commit": inherited_commit,
            "files": prior_files,
        }

    def execute(self, job, rows):
        current = rows[job["id"]]
        attempt = current.get("attempts", 0) + 1
        feedback = current.get("error", "")
        budget = self.cfg["budget"]
        gateway_waits = 0
        while attempt <= budget["attempts"]:
            self._reload_budget_override()
            if self.stop.is_set() or time.time() >= self.deadline:
                reason = self.stop_reason or (
                    "campaign deadline reached" if time.time() >= self.deadline else "campaign stopped by operator"
                )
                return "cancelled", {
                    "attempts": attempt - 1,
                    "error": reason,
                }
            folder = self.root / "jobs" / job["id"] / f"attempt-{attempt}"
            resume_cell = (
                Path(current["resume_cell"]).resolve()
                if (attempt == 1 and current.get("resume_cell"))
                else None
            )
            if folder.exists():
                # Defensive: a job re-armed by an operator must never reuse stale attempt files.
                archived = folder.with_name(folder.name + ".prev-" + uuid.uuid4().hex[:8])
                folder.rename(archived)
                if resume_cell is not None:
                    try:
                        rel = resume_cell.relative_to(folder)
                        resume_cell = archived / rel
                    except ValueError:
                        pass
            folder.mkdir(parents=True, exist_ok=True)
            if resume_cell is not None and resume_cell.is_dir():
                shutil.move(str(resume_cell), str(folder / "cell"))
                dl_file = folder / "cell" / ".deadline"
                resume_hours = current.get("resume_hours")
                if resume_hours is not None:
                    dl_file.write_text(str(int(time.time() + float(resume_hours) * 3600)))
                elif dl_file.exists():
                    try:
                        if float(dl_file.read_text()) <= time.time() + 60:
                            dl_file.unlink()
                    except ValueError:
                        dl_file.unlink(missing_ok=True)
            started = time.time()
            try:
                workspace = self.workspace(job, rows, folder)
                prior_attempt = self._inherit_prior_attempt(job, attempt, folder, workspace, feedback)
                discovered = self.lookup(rows, job, "discover")
                captured = (
                    (self.lookup(rows, job, "capture", job["round"]) if job["round"] > 1 else None)
                    or self.lookup(rows, job, "capture", 0)
                )
                layout = self.layouts[job["layout"]]
                stage = job["stage"]
                tuning = stage in CELL_STAGES
                managed = tuning and self.optimizer.managed_gpus
                count = self.gpu_need(job)
                caps = self.caps.get(job["layout"], {})
                private_optimizer = folder / "optimizer"
                # Per-attempt optimizer checkout avoids races when new task registration is needed.
                if not self.simulate:
                    opt_source = self.root / "snapshots" / "optimizer"
                    cap_row = (
                        rows.get(f"{job['layout']}.r{job['round']}.capture", {})
                        if job["round"] > 1
                        else {}
                    )
                    if cap_row.get("state") != "passed":
                        cap_row = rows.get(f"{job['layout']}.r0.capture", {})
                    if cap_row.get("state") == "passed":
                        opt_source = Path(cap_row["optimizer_workspace"])
                    clone_snapshot(opt_source, private_optimizer)
                dependency_results = {k: rows[k] for k in job["hard"] + job["soft"]}
                contract_lookup = (
                    job.get("contract_key") or job.get("review_target", stage)
                    if stage == "review"
                    else job.get("contract_key", stage)
                )
                task_contracts = (
                    captured["task_contracts"].get(contract_lookup, [])
                    if captured
                    else []
                )
                if tuning:
                    require(task_contracts, f"no frozen task contract for {stage}")
                    expected_ids = frozen_task_ids(
                        caps, captured, job.get("contract_key", stage)
                    )
                    require(
                        {c["task_id"] for c in task_contracts} == expected_ids,
                        "discovery/capture task IDs differ: capture="
                        f"{sorted(c['task_id'] for c in task_contracts)} discover="
                        f"{sorted(expected_ids)}",
                    )
                verify_skill_manifest(self.skill_bundle)
                skill_path, selected_skills = stage_skills(self.skill_bundle, stage, folder)
                config_id = digest(
                    {
                        "config": self.cfg,
                        "sources": self.identity.get("sources"),
                        "layout": layout,
                        "skills_sha256": self.skill_bundle["sha256"],
                    }
                )
                request = {
                    "run_id": self.identity["run_id"],
                    "job_id": job["id"],
                    "attempt_id": uuid.uuid4().hex,
                    "config_id": config_id,
                    "stage": stage,
                    "round": job["round"],
                    "pass_no": job.get("pass_no", 1),
                    "correctness_mode": self.cfg["gates"].get("correctness_mode", "strict"),
                    "block_plan": discovered.get("block_plan") if discovered else None,
                    "layer_plan": discovered.get("layer_plan") if discovered else None,
                    "block_id": job.get("block_id"),
                    "layer_variant": job.get("layer_variant"),
                    "route_id": job.get("route_id"),
                    "track": job.get("track"),
                    "skills_manifest": skill_path,
                    "skills": selected_skills,
                    "simulate": self.simulate,
                    "agent_model": model_for(self.cfg, stage),
                    "config": self.cfg,
                    "parallel": layout,
                    "matrix": matrix(self.cfg, layout),
                    "workspace": str(workspace),
                    "optimizer_workspace": str(private_optimizer),
                    "baseline_workspace": str(self.root / "snapshots" / "model"),
                    "bench_assets_dir": str(self.bench_assets_dir),
                    "dependencies": dependency_results,
                    "feedback": feedback,
                    "task_contracts": task_contracts,
                    "capabilities": caps,
                    "deployment_contract": discovered["deployment_contract"] if discovered else {},
                    "output_contract": "See prompt.md: OUTPUT_CONTRACT",
                    "managed_gpus": managed,
                    "optimizer_instructions": self.optimizer.instructions(),
                    "optimizer_result_contract": self.optimizer.result_contract(),
                    "hardware_instructions": self.hardware.instructions(),
                    "request_path": str(folder / "request.json"),
                    "prompt_path": str(folder / "prompt.md"),
                    "output_path": str(folder / "result.json"),
                    "log_path": str(folder / "agent.log"),
                    "cleanup_manifest": str(folder / "cleanup.json"),
                    "wrap_up_signal": str(folder / "WRAP_UP"),
                }
                if prior_attempt is not None:
                    request["prior_attempt"] = prior_attempt
                if self.cfg.get("cell"):
                    request["cell_policy"] = str(folder / "cell-policy.json")
                    write_json(request["cell_policy"], self.cfg["cell"])
                if stage in CELL_STAGES:
                    request["seeds"] = self.seeds(job, rows)
                if job.get("block_amdahl") is not None:
                    request["block_amdahl"] = job["block_amdahl"]
                if job.get("review_job"):
                    rev_res = _decide_result(rows, job["review_job"])
                    if rev_res:
                        request["review_feedback"] = {
                            k: rev_res.get(k)
                            for k in (
                                "decision",
                                "reason",
                                "estimated_headroom_pct",
                                "next_focus",
                                "avoid",
                                "roofline_analysis",
                                "e2e_probe",
                                "task_audit",
                            )
                            if rev_res.get(k) is not None
                        }
                if stage == "optimize":
                    imported_file = self.root / "imported_branches.json"
                    request["imported_branches"] = (
                        read_json(imported_file) if imported_file.is_file() else []
                    )
                    opt_history = []
                    best_entry = None
                    for r in range(1, job["round"]):
                        e2e_id = f"{job['layout']}.r{r}.e2e"
                        dec = _e2e_decision(rows, e2e_id)
                        opt_row = rows.get(f"{job['layout']}.r{r}.optimize", {})
                        opt_res = _decide_result(rows, f"{job['layout']}.r{r}.optimize") or {}
                        item = {
                            "round": r,
                            "summary": opt_res.get("summary") or opt_res.get("reason"),
                            "commit": opt_res.get("candidate_commit"),
                            "accepted": bool(dec.get("accepted")) if dec else False,
                            "speedup": dec.get("speedup") if dec else None,
                            "reasons": dec.get("reasons") if dec else [],
                            "e2e_result": (rows.get(e2e_id) or {}).get("result_path"),
                            "optimize_result": opt_row.get("result_path"),
                        }
                        opt_history.append(item)
                        if item["accepted"] and (
                            best_entry is None or (item["speedup"] or 0.0) > (best_entry["speedup"] or 0.0)
                        ):
                            best_entry = item
                    request["autonomous_context"] = {
                        "round": job["round"],
                        "max_rounds": self.cfg["budget"].get("max_rounds", self.cfg["budget"]["rounds"]),
                        "remaining_wall_seconds": max(0, int(self.deadline - time.time())),
                        "current_winner": best_entry,
                        "round_history": opt_history,
                    }
                if stage == "compose":
                    imported_file = self.root / "imported_branches.json"
                    request["imported_branches"] = (
                        read_json(imported_file) if imported_file.is_file() else []
                    )
                    compose_srcs = []
                    for src_jid in job.get("compose_sources") or []:
                        src_row = rows.get(src_jid) or {}
                        if src_row.get("state") == "passed":
                            compose_srcs.append(
                                {
                                    "job_id": src_jid,
                                    "workspace": src_row.get("workspace"),
                                    "commit": src_row.get("workspace_commit"),
                                    "result_path": src_row.get("result_path"),
                                }
                            )
                    request["compose_sources"] = compose_srcs
                if stage == "review":
                    request["review_context"] = self._review_context(job, rows)
                if stage == "decide":
                    request["decision_context"] = self._decision_context(job, rows)
                if job["round"] > 1:
                    prior_dec = _decide_result(rows, f"{job['layout']}.r{job['round'] - 1}.decide")
                    if prior_dec:
                        request["prior_round_decision"] = {
                            k: prior_dec.get(k)
                            for k in (
                                "decision",
                                "reason",
                                "estimated_headroom_pct",
                                "next_track",
                                "re_capture",
                                "focus_blocks",
                                "focus_layer_variants",
                                "next_focus",
                                "avoid",
                            )
                            if prior_dec.get(k) is not None
                        }
                    prior_reprof = self.lookup(rows, job, "reprofile", job["round"] - 1)
                    if prior_reprof:
                        request["latest_reprofile"] = prior_reprof
                    if self.cfg["budget"].get("round_baseline") == "previous_winner" and not self.simulate:
                        prev_win = self._latest_accepted_integrate(job["layout"], rows, job["round"])
                        if prev_win is not None:
                            request["campaign_baseline_workspace"] = request["baseline_workspace"]
                            request["baseline_workspace"] = str(prev_win)
                request["resource_id"] = (
                    request["run_id"] + "." + request["job_id"] + "." + request["attempt_id"]
                )
                request.update(self.optimizer.request_fields())
                request["comparison_ids"] = {
                    c["id"]: digest({"case": c, "deployment": request["deployment_contract"]})
                    for c in request["matrix"]
                }
                queue = min(self.cfg["budget"]["queue_seconds"], self.deadline - time.time())
                with self.pool.lease(count, managed, queue) as (cards, fds):
                    request["gpu_ids"] = cards
                    request["device_environment"] = self.hardware.environment(cards, managed)
                    request["container_device_argv"] = self.hardware.container_args(cards)
                    request["timeout_seconds"] = min(
                        stage_seconds(self.cfg, stage), self.deadline - time.time()
                    )
                    require(request["timeout_seconds"] > 0, "campaign deadline reached")
                    write_json(request["request_path"], request)
                    frozen_commit = head(workspace) if not self.simulate else "cpu-simulation"
                    frozen_optimizer = (
                        head(private_optimizer) if not self.simulate else "cpu-simulation"
                    )
                    try:
                        self.backend.execute(request, self.stop, fds)
                    except RuntimeError as exc:
                        # `e2e_harness.accept` exits with code 2 when it writes a complete,
                        # schema-valid rejected verdict (`status == "ok"`, `decision.accepted is False`).
                        # Accept that completed verdict so the controller records `REJECTED` instead
                        # of crashing and retrying 5x on the identical frozen commit.
                        out_path = Path(request["output_path"])
                        accepted_rejected_verdict = False
                        if (
                            stage in ("e2e", "e2e_full")
                            and "command exited 2;" in str(exc)
                            and out_path.is_file()
                        ):
                            try:
                                cand_res = read_json(out_path)
                                if (
                                    isinstance(cand_res, dict)
                                    and cand_res.get("status") == "ok"
                                    and isinstance(cand_res.get("decision"), dict)
                                    and cand_res["decision"].get("accepted") is False
                                ):
                                    accepted_rejected_verdict = True
                            except Exception:
                                accepted_rejected_verdict = False
                        if not accepted_rejected_verdict:
                            raise
                    except TimeoutError as exc:
                        # A stage that times out may still have written a valid result (e.g. a
                        # 12h cell whose driver exits exactly at the stage budget). Accept it
                        # when the evidence validates within a short grace window.
                        grace = float(self.cfg["budget"].get("grace_seconds", 120))
                        accepted = False
                        limit = time.monotonic() + grace
                        while time.monotonic() < limit:
                            if Path(request["output_path"]).is_file():
                                try:
                                    validate_result(
                                        read_json(request["output_path"]), request, folder
                                    )
                                    accepted = True
                                    break
                                except Exception:
                                    pass
                            time.sleep(2)
                        if not accepted:
                            raise
                        result = read_json(request["output_path"])
                        result["late_result_grace_seconds"] = round(grace, 1)
                        write_json(request["output_path"], result)
                        with Path(request["log_path"]).open("a") as log:
                            log.write(
                                f"\n[controller] accepted late result within {grace:.0f}s grace: {exc}\n"
                            )
                    verify_skill_manifest(self.skill_bundle)
                    result = read_json(request["output_path"])
                    validate_result(result, request, folder)
                    if stage == "capture":
                        for name, cap in caps.items():
                            if cap["supported"]:
                                expected_ids = frozen_task_ids(caps, result, name)
                                require(
                                    {c["task_id"] for c in result["task_contracts"].get(name, [])}
                                    == expected_ids,
                                    f"capture missing tasks for {name}",
                                )
                    if not self.simulate:
                        require(
                            not git(workspace, "status", "--porcelain").strip(),
                            "model changes must be committed, including adapters",
                        )
                        require(
                            not git(private_optimizer, "status", "--porcelain").strip(),
                            "optimizer changes must be committed",
                        )
                        if tuning:
                            # A tuning stage may register its own task and judge adapter, but
                            # must not touch existing checkers, precision math or evaluators.
                            if head(private_optimizer) != frozen_optimizer:
                                changed = git(
                                    private_optimizer,
                                    "diff",
                                    "--name-only",
                                    frozen_optimizer,
                                    "HEAD",
                                ).split()
                                allowed = self.optimizer.registration_paths
                                require(
                                    bool(changed)
                                    and all(
                                        any(str(x).startswith(pref) for pref in allowed)
                                        for x in changed
                                    ),
                                    "tuning changed trusted optimizer/checker: "
                                    f"{sorted(changed)}",
                                )
                        if stage in BENCHMARK_STAGES:
                            require(
                                head(workspace) == frozen_commit,
                                "benchmark stage changed frozen code",
                            )
                        if stage in ("integrate", "serving_opt", "compose") or (
                            stage == "optimize" and not (result.get("stop") is True and result.get("no_changes") is True)
                        ):
                            require(
                                result["candidate_commit"] == head(workspace),
                                "candidate commit mismatch",
                            )
                    if (
                        request["agent_model"]
                        and not uses_cell_driver(request)
                        and stage_command_takes_model(request)
                        and "agent_models" not in result
                    ):
                        result["agent_models"] = {"agent": request["agent_model"]}
                        write_json(request["output_path"], result)
                    if stage in ("e2e", "e2e_full"):
                        # A result without an acceptance record is the stage's own full measurement.
                        default_acc = {"suite": "full", "final": True} if stage == "e2e_full" else {"final": True}
                        result["decision"] = {
                            **(result.get("decision") or {}),
                            **compare(result, self.cfg["gates"]),
                            **result.get("acceptance", default_acc),
                            "notes": result.get("notes", []),
                        }
                        write_json(request["output_path"], result)
                return "passed", passed_row(attempt, request, self.simulate, time.time() - started)
            except Cancelled as exc:
                return "cancelled", {"attempts": attempt, "error": str(exc)}
            except Exception as exc:
                feedback = f"{type(exc).__name__}: {exc}"
                failure = {"error": feedback, "elapsed_s": time.time() - started}
                gateway = None
                if (
                    not (folder / "result.json").exists()
                    and not uses_cell_driver(request)
                    and (not uses_stage_command(request) or stage_command_takes_model(request))
                ):
                    gateway = gateway_error(folder / "agent.log", list(dict.fromkeys([*self.cfg["agent"]["gateway_errors"], *GATEWAY_ERRORS])))
                if gateway and gateway_waits < budget["gateway_retries"]:
                    # The agent never reached the task: back off and rerun the same attempt.
                    wait = min(budget["gateway_backoff_seconds"] * 2**gateway_waits, 1800)
                    gateway_waits += 1
                    write_json(folder / "failure.json",
                               {**failure, "gateway_error": gateway, "retry_after_s": wait})
                    if self.stop.wait(wait):
                        return "cancelled", {"attempts": attempt - 1, "error": feedback}
                    continue
                write_json(folder / "failure.json", failure)
                # When `round` explicitly reports `correctness_passed: false` on a frozen integrate
                # commit, retrying `round` on the identical frozen commit cannot fix the code bug;
                # fail fast so the controller can automatically rework upstream `integrate`.
                if stage == "round" and (folder / "result.json").is_file():
                    try:
                        round_res = read_json(folder / "result.json")
                    except Exception:
                        round_res = None
                    if isinstance(round_res, dict) and round_res.get("correctness_passed") is False:
                        return "failed", {
                            "attempts": attempt,
                            "error": feedback,
                            "round_correctness_failed": True,
                            "root_cause": round_res.get("root_cause"),
                        }
                attempt += 1
        return "failed", {
            "attempts": self.cfg["budget"]["attempts"],
            "error": feedback or "attempt budget exhausted",
        }

    def report(self):
        rows = self.db.rows()
        winners, decisions, round_decisions, stage_reviews, reprofiles = {}, {}, {}, {}, {}
        for job in self.plan:
            row = rows[job["id"]]
            if job["stage"] == "reprofile" and row["state"] == "passed":
                rp = read_json(row["result_path"])
                reprofiles[job["id"]] = {
                    k: rp.get(k)
                    for k in ("step_breakdown", "block_shares", "layer_variant_shares")
                    if rp.get(k) is not None
                }
                continue
            if job["stage"] == "review" and row["state"] == "passed":
                rres = read_json(row["result_path"])
                stage_reviews[job["id"]] = {
                    k: rres.get(k)
                    for k in (
                        "decision",
                        "reason",
                        "estimated_headroom_pct",
                        "next_focus",
                        "avoid",
                        "roofline_analysis",
                        "e2e_probe",
                        "task_audit",
                    )
                    if rres.get(k) is not None
                }
                continue
            if job["stage"] == "decide" and row["state"] == "passed":
                dres = read_json(row["result_path"])
                round_decisions[job["id"]] = {
                    k: dres.get(k)
                    for k in (
                        "decision",
                        "reason",
                        "estimated_headroom_pct",
                        "next_track",
                        "re_capture",
                        "focus_blocks",
                        "focus_layer_variants",
                        "next_focus",
                        "finalize",
                    )
                    if dres.get(k) is not None or k in ("decision", "reason", "estimated_headroom_pct", "next_focus", "finalize")
                }
                continue
            if job["stage"] not in ("e2e", "e2e_full") or row["state"] != "passed":
                continue
            decision = read_json(row["result_path"])["decision"]
            decisions[job["id"]] = decision
            name = job["layout"]
            is_final = bool(decision.get("final", True))
            cur = winners.get(name)
            better = (
                cur is None
                or (is_final and not cur.get("final", False))
                or (is_final == cur.get("final", False) and decision["speedup"] > cur["speedup"])
            )
            if decision["accepted"] and better:
                commit_id = job.get("commit_job") or self._round_commit_job_id(name, job["round"], rows)
                integrated = rows[commit_id]
                manifest = read_json(integrated["result_path"])
                winners[name] = {
                    "job": job["id"],
                    "commit_job": commit_id,
                    "track": job.get("track") or ("serving_host" if ".serving_opt" in commit_id else "kernel_layer"),
                    "speedup": decision["speedup"],
                    "workspace": integrated["workspace"],
                    "evidence": row["result_path"],
                    "commit": manifest["candidate_commit"],
                    "launch_argv": manifest["launch_argv"],
                    "rollback_argv": manifest["rollback_argv"],
                    "routes": manifest.get("routes", []),
                    "final": is_final,
                }
                if manifest.get("changes"):
                    winners[name]["changes"] = manifest["changes"]
                if not winners[name]["final"]:
                    winners[name]["pending"] = (
                        f"selected on the {decision.get('suite')} suite; final acceptance needs "
                        "the full suite on this candidate"
                    )
        for name in self.layouts:
            winners.setdefault(
                name,
                {
                    "selection": "baseline",
                    "reason": "no candidate passed all request-level gates",
                },
            )
        incomplete = any(
            r["state"] in ("pending", "running", "cancelled", "failed", "blocked")
            for r in rows.values()
        )
        block_amdahl_reports = {}
        for job in self.plan:
            if job.get("block_amdahl") is not None:
                key = f"{job['layout']}.r{job['round']}"
                block_amdahl_reports[key] = job["block_amdahl"]
        report = {
            "run_id": self.identity["run_id"],
            "simulated": self.simulate,
            "status": "incomplete" if incomplete else "complete",
            "winners": winners,
            "decisions": decisions,
            "round_decisions": round_decisions,
            "stage_reviews": stage_reviews,
            "reprofiles": reprofiles,
            "block_amdahl": block_amdahl_reports,
            "jobs": rows,
        }
        write_json(self.root / "report.json", report)
        write_json(self.root / "winner.json", {"simulated": self.simulate, "winners": winners})
        with (self.root / "matrix.csv").open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["job", "stage", "case_id", "state", "check", "evidence"])
            for job in self.plan:
                row = rows[job["id"]]
                for case in matrix(self.cfg, self.layouts[job["layout"]]):
                    writer.writerow(
                        [
                            job["id"],
                            job["stage"],
                            case["id"],
                            row["state"],
                            "checked" if row["state"] == "passed" else "unchecked",
                            row.get("result_path", ""),
                        ]
                    )
        (self.root / "report.md").write_text(
            render_report_markdown(
                self.root,
                report,
                self.plan,
                cfg=self.cfg,
                identity=self.identity,
            )
        )
        return report

    def _maybe_rework_integrate_from_round(self, round_job, round_data):
        """When `round` proves a correctness failure on a frozen upstream integrate commit,
        automatically re-arm that integrate job (bounded by `budget.max_integrate_reworks`)
        with the round's root-cause feedback and archived workspace path."""
        max_reworks = int(self.cfg["budget"].get("max_integrate_reworks", 1))
        if max_reworks <= 0:
            return False
        rows = self.db.rows()
        commit_id = round_job.get("commit_job") or self._round_commit_job_id(
            round_job["layout"], round_job["round"], rows
        )
        if not commit_id or commit_id not in rows:
            return False
        commit_row = rows[commit_id]
        round_row = rows[round_job["id"]]
        reworks = max(
            int(round_row.get("reworks_triggered") or 0),
            int(commit_row.get("round_reworks") or 0),
            len(list((self.root / "jobs").glob(f"{commit_id}.rework-*"))),
        )
        if reworks >= max_reworks:
            return False

        stamp = time.time_ns()
        archived_ws = commit_row.get("workspace") or ""
        commit_dir = self.root / "jobs" / commit_id
        if commit_dir.exists():
            archived_commit_dir = commit_dir.with_name(f"{commit_id}.rework-{reworks + 1}-{stamp}")
            commit_dir.rename(archived_commit_dir)
            if archived_ws:
                try:
                    rel = Path(archived_ws).resolve().relative_to(commit_dir.resolve())
                    archived_ws = str(archived_commit_dir / rel)
                except ValueError:
                    archived_ws = str(archived_commit_dir)
        round_dir = self.root / "jobs" / round_job["id"]
        if round_dir.exists():
            round_dir.rename(round_dir.with_name(f"{round_job['id']}.rework-{reworks + 1}-{stamp}"))

        rc = round_data.get("root_cause")
        rc_text = json.dumps(rc, ensure_ascii=False) if isinstance(rc, (dict, list)) else str(rc or "")
        parts = [
            f"DOWNSTREAM {round_job['id']} PROVED A CORRECTNESS FAILURE ON FROZEN {commit_id} COMMIT.",
            f"ERROR: {round_data.get('error', '')}",
        ]
        if archived_ws:
            parts.append(
                f"ARCHIVED PRIOR WORKSPACE: {archived_ws} (you may fetch/cherry-pick from it instead of starting from scratch)."
            )
        if rc_text:
            parts.append(f"ROOT CAUSE: {rc_text[:3000]}")
        rework_feedback = " ".join(p for p in parts if p)

        self.db.set(
            commit_id,
            "pending",
            {"attempts": 0, "error": rework_feedback, "round_reworks": reworks + 1},
        )
        self.db.set(
            round_job["id"],
            "pending",
            {"attempts": 0, "error": "", "reworks_triggered": reworks + 1},
        )
        print(
            f"REWORK {commit_id} <- {round_job['id']} (rework {reworks + 1}/{max_reworks})",
            flush=True,
        )
        return True

    def run(self):
        with exclusive_file(self.root / "controller.lock"):
            old_handlers = {}
            if threading.current_thread() is threading.main_thread():
                def _on_signal(*_):
                    self.stop_reason = self.stop_reason or "campaign interrupted by signal"
                    self.stop.set()

                for sig in (signal.SIGINT, signal.SIGTERM):
                    old_handlers[sig] = signal.signal(sig, _on_signal)
            try:
                self.initialize()
                workers = self.cfg["budget"]["workers"]
                pool_size = len(self.cfg["gpu_pool"]["ids"])
                with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as executor:
                    active = {}
                    while True:
                        self._reload_budget_override()
                        if (self.root / "STOP").exists():
                            self.stop_reason = self.stop_reason or "campaign stopped by operator"
                            self.stop.set()
                        elif time.time() >= self.deadline:
                            self.stop_reason = self.stop_reason or "campaign deadline reached"
                            self.stop.set()
                        self.refresh_plan()
                        rows = self.db.rows()
                        changed = False
                        ready = []
                        for job in self.plan:
                            row = rows[job["id"]]
                            if row["state"] != "pending":
                                continue
                            deps = [rows[d]["state"] for d in job["hard"] + job["soft"]]
                            if self.stop.is_set():
                                self.db.set(
                                    job["id"],
                                    "cancelled",
                                    {**row, "error": self.stop_reason or "campaign stopped/deadline"},
                                )
                                changed = True
                            elif all(s in TERMINAL for s in deps):
                                bad = [d for d in job["hard"] if rows[d]["state"] != "passed"]
                                if bad:
                                    self.db.set(
                                        job["id"],
                                        "blocked",
                                        {
                                            **row,
                                            "error": f"required dependencies failed: {bad}",
                                        },
                                    )
                                    changed = True
                                else:
                                    skip = self.skip_reason(job, rows)
                                    if skip:
                                        self.db.set(
                                            job["id"],
                                            "skipped",
                                            {**row, "reason": skip},
                                        )
                                        changed = True
                                    else:
                                        ready.append((job, self.gpu_need(job)))
                        in_use = sum(need for _, need in active.values())
                        for job, need in admit(ready, pool_size - in_use, workers - len(active)):
                            self.db.set(job["id"], "running", {**rows[job["id"]], "error": ""})
                            future = executor.submit(self.execute, job, rows)
                            active[future] = (job, need)
                            done_n = sum(1 for r in rows.values() if r["state"] == "passed")
                            tot_n = sum(1 for r in rows.values() if r["state"] != "skipped")
                            print(
                                f"START {job['id']} gpus={need} [{done_n}/{tot_n}]",
                                flush=True,
                            )
                            changed = True
                        for future in list(active):
                            if future.done():
                                job, _ = active.pop(future)
                                try:
                                    state, data = future.result()
                                except Exception as exc:
                                    state, data = "failed", {"error": repr(exc)}
                                self.db.set(job["id"], state, data)
                                el, summary = summarize_job(job, {"state": state, **data}, run_root=self.root)
                                tail = f" ({format_duration(el)}) — {summary}" if summary else ""
                                print(f"{state.upper()} {job['id']}{tail}", flush=True)
                                if (
                                    job["stage"] == "round"
                                    and state == "failed"
                                    and data.get("round_correctness_failed")
                                    and not self.stop.is_set()
                                ):
                                    self._maybe_rework_integrate_from_round(job, data)
                                changed = True
                        if changed:
                            self.refresh_plan()
                            self.report()
                        rows = self.db.rows()
                        if not active and all(r["state"] in TERMINAL for r in rows.values()):
                            break
                        if not changed:
                            time.sleep(0.1)
                return self.report()
            finally:
                self.stop.set()
                if self.db:
                    self.db.close()
                for sig, handler in old_handlers.items():
                    signal.signal(sig, handler)
