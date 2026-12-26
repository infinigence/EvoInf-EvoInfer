"""Human-readable flow visualization and live progress rendering for E2ETool runs.

Pure standard-library rendering so operators can inspect planned DAGs, monitor active
campaigns (`progress` / `watch`), and read structured `report.md` summaries without
parsing raw JSON or log files.
"""
from __future__ import annotations

import json
import os
import re
import sys
import time
from pathlib import Path

from .config import read_json

STATE_BADGE = {
    "passed": "PASS",
    "running": "RUN ",
    "pending": "WAIT",
    "skipped": "SKIP",
    "failed": "FAIL",
    "blocked": "BLKD",
    "cancelled": "STOP",
}

TERMINAL_STATES = {"passed", "failed", "blocked", "skipped", "cancelled"}


def format_duration(seconds):
    if seconds is None:
        return "-"
    try:
        total = max(0, int(round(float(seconds))))
    except (TypeError, ValueError):
        return "-"
    days, rem = divmod(total, 86400)
    hours, rem = divmod(rem, 3600)
    minutes, secs = divmod(rem, 60)
    if days:
        return f"{days}d{hours:02d}h"
    if hours:
        return f"{hours}h{minutes:02d}m"
    if minutes:
        return f"{minutes}m{secs:02d}s"
    return f"{secs}s"


def _shorten(text, limit=76):
    s = " ".join(str(text or "").split())
    if len(s) <= limit:
        return s
    return s[: limit - 3] + "..."


def _safe_read_json(path):
    try:
        p = Path(path)
        if p.is_file():
            return read_json(p)
    except Exception:
        pass
    return None


def _running_attempt_info(run_root, job_id, now):
    if not run_root:
        return None, None
    job_dir = Path(run_root) / "jobs" / job_id
    if not job_dir.is_dir():
        return None, None
    attempts = sorted(
        (p for p in job_dir.glob("attempt-*") if p.is_dir()),
        key=lambda p: int(p.name.split("-")[1]) if p.name.split("-")[1].isdigit() else 0,
    )
    if not attempts:
        return None, None
    latest = attempts[-1]
    started_at = None
    for marker in ("request.json", "prompt.md"):
        mp = latest / marker
        if mp.is_file():
            started_at = mp.stat().st_mtime
            break
    if started_at is None:
        started_at = latest.stat().st_mtime
    elapsed = max(0.0, now - started_at)
    latest_mtime = started_at
    for candidate in ("agent.log", "result.json", "stdout.log", "stderr.log"):
        cp = latest / candidate
        if cp.is_file():
            latest_mtime = max(latest_mtime, cp.stat().st_mtime)
    age = max(0.0, now - latest_mtime)
    return elapsed, f"{latest.name} (active {format_duration(age)} ago)"


def _effective_wall_budget(run_root, cfg):
    budget = (cfg or {}).get("budget") or {}
    wall = budget.get("wall_seconds")
    override = _safe_read_json(Path(run_root) / "budget_override.json") if run_root else None
    if isinstance(override, dict) and override.get("wall_seconds"):
        wall = override["wall_seconds"]
    return wall


def summarize_job(job, row, *, run_root=None, decisions=None, rows=None, now=None):
    """Return `(elapsed_seconds, one_line_summary)` for a single job row."""
    now = time.time() if now is None else now
    state = row.get("state", "pending")
    elapsed = row.get("elapsed_s")
    stage = job.get("stage", "")

    if state == "running":
        run_elapsed, note = _running_attempt_info(run_root, job["id"], now)
        return (run_elapsed if elapsed is None else elapsed), (note or "running")

    if state == "skipped":
        reason = row.get("reason") or row.get("error") or "skipped"
        return elapsed, _shorten(reason)

    if state in ("failed", "blocked", "cancelled"):
        err = row.get("error") or row.get("reason") or state
        return elapsed, _shorten(err)

    if state == "pending":
        deps = [
            d
            for d in (job.get("hard") or []) + (job.get("soft") or [])
            if (rows or {}).get(d, {}).get("state") not in TERMINAL_STATES
        ]
        if deps:
            short_deps = [d.split(".", 2)[-1] if d.startswith(job.get("layout", "") + ".") else d for d in deps]
            return None, _shorten("waiting on " + ", ".join(short_deps))
        return None, "ready"

    # Passed stage: extract human-meaningful metrics from result.json if present.
    res = _safe_read_json(row["result_path"]) if row.get("result_path") else None
    adopted_tag = " [adopted]" if row.get("adopted") else ""
    if not isinstance(res, dict):
        return elapsed, f"ok{adopted_tag}"

    if stage == "discover":
        blocks = [b.get("id") for b in (res.get("block_plan") or {}).get("blocks") or [] if isinstance(b, dict) and b.get("id")]
        lvars = [v.get("id") for v in (res.get("layer_plan") or {}).get("variants") or [] if isinstance(v, dict) and v.get("id")]
        spec = res.get("speculation")
        parts = []
        if blocks:
            parts.append("blocks: " + ", ".join(blocks))
        if len(lvars) >= 2:
            parts.append("layers: " + ", ".join(lvars))
        if spec:
            parts.append(f"spec={_shorten(spec, 28)}")
        return elapsed, _shorten("; ".join(parts) or "discovered") + adopted_tag

    if stage == "baseline":
        shares = res.get("block_shares") or {}
        parts = []
        if isinstance(shares, dict) and shares:
            ordered = sorted(shares.items(), key=lambda kv: -float(kv[1]))[:4]
            parts.append("shares: " + ", ".join(f"{k} {float(v) * 100:.1f}%" for k, v in ordered))
        meas = res.get("measurements")
        if isinstance(meas, list) and meas:
            parts.append(f"{len(meas)} cases")
        return elapsed, _shorten(" | ".join(parts) or "baseline frozen") + adopted_tag

    if stage == "capture":
        contracts = res.get("task_contracts") or {}
        if isinstance(contracts, dict) and contracts:
            keys = ", ".join(contracts.keys())
            return elapsed, _shorten(f"frozen {len(contracts)} tasks: {keys}") + adopted_tag
        return elapsed, f"captured{adopted_tag}"

    if stage in ("block", "layer", "route"):
        best = res.get("best") or {}
        if isinstance(best, dict) and best:
            score = best.get("score_mean") or best.get("speedup") or best.get("all_geomean")
            gm = best.get("all_geomean")
            sub = str(best.get("submission_id") or "")
            short_sub = sub.split("#", 1)[0][:8] if sub else ""
            bits = []
            if isinstance(score, (int, float)):
                bits.append(f"{score:.4f}x")
            if isinstance(gm, (int, float)) and gm != score:
                bits.append(f"geomean {gm:.4f}x")
            if short_sub:
                bits.append(f"sub {short_sub}")
            evals = res.get("evaluations")
            if isinstance(evals, list) and evals:
                bits.append(f"{len(evals)} evals")
            if bits:
                return elapsed, _shorten(", ".join(bits)) + adopted_tag
        return elapsed, f"passed{adopted_tag}"

    if stage in ("integrate", "compose", "serving_opt", "optimize"):
        if res.get("stop") and res.get("no_changes"):
            return elapsed, _shorten(f"stopped (no changes): {res.get('reason', '')}") + adopted_tag
        commit = str(res.get("candidate_commit") or "")[:10]
        routes = res.get("routes") or []
        parts = []
        if commit:
            parts.append(f"commit {commit}")
        if isinstance(routes, list) and routes:
            parts.append(f"{len(routes)} routes")
        if res.get("reason"):
            parts.append(str(res["reason"]))
        return elapsed, _shorten(" | ".join(parts) or "integrated") + adopted_tag

    if stage in ("e2e", "e2e_full"):
        dec = (decisions or {}).get(job["id"]) or res.get("decision")
        if isinstance(dec, dict):
            verdict = "ACCEPTED" if dec.get("accepted") else "REJECTED"
            spd = dec.get("speedup")
            spd_s = f" {spd:.4f}x" if isinstance(spd, (int, float)) else ""
            reasons = dec.get("reasons") or []
            tail = f" ({'; '.join(str(r) for r in reasons[:2])})" if reasons and not dec.get("accepted") else ""
            return elapsed, _shorten(f"{verdict}{spd_s}{tail}") + adopted_tag
        return elapsed, f"verified{adopted_tag}"

    if stage in ("decide", "review"):
        dec = res.get("decision") or "ok"
        nxt = res.get("next_track") or ""
        extra = f" -> {nxt}" if nxt else ""
        return elapsed, _shorten(f"decision={dec}{extra}: {res.get('reason', '')}") + adopted_tag

    if stage == "reprofile":
        dc = res.get("device_duty_cycle")
        parts = []
        if isinstance(dc, (int, float)):
            parts.append(f"duty_cycle={dc:.3f}")
        if res.get("physical_wall") is not None:
            parts.append(f"wall={res['physical_wall']}")
        return elapsed, _shorten(", ".join(parts) or "reprofiled") + adopted_tag

    return elapsed, f"ok{adopted_tag}"


def _short_stage_label(job):
    prefix = job.get("layout", "") + "."
    jid = job["id"]
    if jid.startswith(prefix):
        rest = jid[len(prefix) :]
        # Strip leading r0./r1. only when concise
        return rest
    return jid


def _progress_bar(done, total, width=24):
    if total <= 0:
        return "[" + "-" * width + "]"
    filled = int(round(width * min(done, total) / total))
    return "[" + "#" * filled + "-" * (width - filled) + "]"


def _format_layout_flow_line(layout_jobs, rows):
    """Group stages in flow order into a compact single-line pipeline diagram."""
    tokens = []
    block_tokens = []
    for job in layout_jobs:
        badge = STATE_BADGE.get(rows.get(job["id"], {}).get("state", "pending"), "????")
        label = _short_stage_label(job)
        tok = f"[{badge}] {label}"
        if job.get("stage") == "block":
            block_tokens.append(tok)
        else:
            if block_tokens:
                tokens.append("(" + " | ".join(block_tokens) + ")")
                block_tokens = []
            tokens.append(tok)
    if block_tokens:
        tokens.append("(" + " | ".join(block_tokens) + ")")
    return " -> ".join(tokens)


def render_flow_text(run_dir, *, now=None):
    """Render a full human-readable terminal progress view for a campaign run directory."""
    now = time.time() if now is None else now
    root = Path(run_dir).resolve()
    report = _safe_read_json(root / "report.json") or {}
    plan = _safe_read_json(root / "plan.json") or []
    identity = _safe_read_json(root / "identity.json") or {}
    cfg = _safe_read_json(root / "config.json") or {}

    rows = report.get("jobs") or {}
    decisions = report.get("decisions") or {}
    winners = report.get("winners") or {}

    # Fallback if plan.json is missing: synthesize order from report.jobs
    if not plan and rows:
        plan = [{"id": jid, "layout": jid.split(".", 1)[0], "stage": jid.split(".")[-1], "hard": [], "soft": []} for jid in rows]

    counts = {k: 0 for k in ("passed", "running", "pending", "skipped", "failed", "blocked", "cancelled")}
    for job in plan:
        st = rows.get(job["id"], {}).get("state", "pending")
        counts[st] = counts.get(st, 0) + 1
    active_total = len(plan) - counts["skipped"]
    done_active = counts["passed"]
    pct = int(round(100.0 * done_active / active_total)) if active_total else 100

    run_id = identity.get("run_id") or report.get("run_id") or ""
    run_label = f"{root.name} ({run_id[:8]})" if run_id and run_id != root.name else (root.name or run_id)
    workflow = cfg.get("workflow", "staged")
    status = str(report.get("status", "initializing")).upper()
    sim_tag = " [SIMULATED]" if report.get("simulated") else ""

    wall_budget = _effective_wall_budget(root, cfg)
    created_at = identity.get("created_at")
    wall_elapsed = (now - float(created_at)) if created_at else None
    wall_rem = (float(wall_budget) - wall_elapsed) if (wall_budget and wall_elapsed is not None) else None
    gpu_ids = ((cfg.get("gpu_pool") or {}).get("ids")) or []

    lines = [
        "=" * 84,
        f"EVOINF-EVOINFER FLOW   run={run_label}   workflow={workflow}   status={status}{sim_tag}",
        f"Progress : {_progress_bar(done_active, active_total)} {done_active}/{active_total} active stages ({pct}%)"
        f"  | pass={counts['passed']} run={counts['running']} wait={counts['pending']} skip={counts['skipped']}"
        + (f" fail={counts['failed']}" if counts["failed"] else "")
        + (f" blkd={counts['blocked']}" if counts["blocked"] else ""),
    ]
    time_bits = []
    if wall_elapsed is not None:
        time_bits.append(f"elapsed {format_duration(wall_elapsed)}")
    if wall_budget:
        time_bits.append(f"budget {format_duration(wall_budget)}")
    if wall_rem is not None:
        time_bits.append(f"remaining {format_duration(max(0.0, wall_rem))}")
    if gpu_ids:
        time_bits.append(f"gpus={gpu_ids}")
    if time_bits:
        lines.append("Budget   : " + "  |  ".join(time_bits))
    lines.append("=" * 84)

    layouts_meta = {l["name"]: l for l in (cfg.get("parallel") or []) if isinstance(l, dict) and l.get("name")}
    layout_order = []
    for job in plan:
        ly = job.get("layout") or "default"
        if ly not in layout_order:
            layout_order.append(ly)

    for ly in layout_order:
        ljobs = [j for j in plan if (j.get("layout") or "default") == ly]
        meta = layouts_meta.get(ly) or {}
        if meta:
            dims = f"world={meta.get('world_size')} tp={meta.get('tp', 1)} dp={meta.get('dp', 1)} ep={meta.get('ep', 1)}"
            lines.append(f"\nLayout: {ly}  ({dims})")
        else:
            lines.append(f"\nLayout: {ly}")
        lines.append("Flow  : " + _format_layout_flow_line(ljobs, rows))
        lines.append("")
        lines.append(f"  {'JOB':<26} {'STATE':<6} {'ELAPSED':>8}  SUMMARY")
        lines.append("  " + "-" * 80)
        for job in ljobs:
            row = rows.get(job["id"], {"state": "pending"})
            badge = STATE_BADGE.get(row.get("state", "pending"), "????")
            el, summary = summarize_job(job, row, run_root=root, decisions=decisions, rows=rows, now=now)
            lines.append(f"  {job['id']:<26} {badge:<6} {format_duration(el):>8}  {summary}")

    if winners:
        lines.append("\nSelected Winners:")
        for ly, w in winners.items():
            if w.get("selection") == "baseline":
                lines.append(f"  - {ly}: baseline ({w.get('reason', 'no candidate accepted yet')})")
            else:
                spd = w.get("speedup")
                spd_s = f"{spd:.4f}x" if isinstance(spd, (int, float)) else "?"
                commit = str(w.get("commit") or "")[:10]
                final_s = "FINAL" if w.get("final") else "fast-suite (full pending)"
                lines.append(f"  - {ly}: {spd_s} commit={commit} job={w.get('job')} [{final_s}]")
    return "\n".join(lines)


def render_plan_text(cfg, plan):
    """Render a campaign's planned optimization flow before execution."""
    workflow = cfg.get("workflow", "staged")
    budget = cfg.get("budget") or {}
    gates = cfg.get("gates") or {}
    gpu_ids = (cfg.get("gpu_pool") or {}).get("ids") or []
    lengths = cfg.get("lengths") or []
    lines = [
        "=" * 84,
        f"EVOINF-EVOINFER PLAN   workflow={workflow}   serving_opt={'ON' if budget.get('serving_opt_enabled') else 'OFF'}",
        f"Model     : repo={cfg['model']['repo']}  weights={cfg['model']['weights']}",
        f"Optimizer : kind={cfg['optimizer']['kind']}  repo={cfg['optimizer']['repo']}",
        f"Hardware  : gpus={gpu_ids}  batch_sizes={cfg['batch_sizes']} ({cfg.get('batch_scope')})",
        f"Lengths   : {len(lengths)} profiles ({', '.join(v['name'] for v in lengths)})",
        f"Budget    : wall={format_duration(budget.get('wall_seconds'))}  stage={format_duration(budget.get('stage_seconds'))}"
        f"  rounds={budget.get('rounds')}  policy={budget.get('round_policy')}",
        f"Gates     : min_speedup={gates.get('min_speedup')}  correctness={gates.get('correctness_mode')}"
        f"  contract={gates.get('contract_mode', 'strict')}",
        "=" * 84,
    ]
    layout_order = []
    for job in plan:
        ly = job.get("layout") or "default"
        if ly not in layout_order:
            layout_order.append(ly)
    for ly in layout_order:
        ljobs = [j for j in plan if (j.get("layout") or "default") == ly]
        lines.append(f"\nLayout: {ly}")
        lines.append("  Flow: " + " -> ".join(_short_stage_label(j) for j in ljobs))
        lines.append(f"  {'JOB':<26} {'STAGE':<14} {'DEPENDS ON'}")
        lines.append("  " + "-" * 74)
        for job in ljobs:
            deps = []
            for d in job.get("hard") or []:
                deps.append(d)
            for d in job.get("soft") or []:
                deps.append(f"{d}(soft)")
            lines.append(f"  {job['id']:<26} {job['stage']:<14} {', '.join(deps) or '(root)'}")
    lines.append(
        "\nNote: In staged workflow, rank-local block.* stages expand automatically after "
        "baseline measures per-operator shares."
    )
    return "\n".join(lines)


def _mermaid_node_id(job_id):
    return "n_" + re.sub(r"[^A-Za-z0-9_]", "_", job_id)


def render_report_markdown(run_dir, report, plan, *, cfg=None, identity=None, now=None):
    """Render an enriched Markdown report with a Mermaid flow diagram and stage metrics."""
    now = time.time() if now is None else now
    root = Path(run_dir).resolve()
    rows = report.get("jobs") or {}
    decisions = report.get("decisions") or {}
    winners = report.get("winners") or {}
    simulated = bool(report.get("simulated"))

    counts = {k: 0 for k in ("passed", "running", "pending", "skipped", "failed", "blocked", "cancelled")}
    for job in plan:
        st = rows.get(job["id"], {}).get("state", "pending")
        counts[st] = counts.get(st, 0) + 1
    active_total = len(plan) - counts["skipped"]
    done_active = counts["passed"]
    pct = int(round(100.0 * done_active / active_total)) if active_total else 100

    lines = [
        "# E2E optimization report",
        "",
        f"Simulation: **{simulated}**. Status: **{report['status']}**. "
        f"Progress: **{done_active}/{active_total}** active stages ({pct}%).",
        "",
        "CPU simulation proves controller behavior only; it is not model correctness or performance evidence."
        if simulated
        else "Candidate selection is based on matched request-level measurements, quality, tail latency and memory gates.",
        "",
    ]

    if plan:
        lines += ["## Flow Overview", "", "```mermaid", "flowchart LR"]
        known_ids = {j["id"] for j in plan}
        # Compute transitive reachability so the Mermaid graph shows direct flow edges
        # instead of noisy redundant transitive shortcuts (e.g. discover -> e2e).
        adj = {
            j["id"]: [d for d in (j.get("hard") or []) + (j.get("soft") or []) if d in known_ids]
            for j in plan
        }
        ancestors = {}

        def _all_ancestors(jid):
            if jid in ancestors:
                return ancestors[jid]
            seen = set()
            for dep in adj.get(jid, ()):
                seen.add(dep)
                seen.update(_all_ancestors(dep))
            ancestors[jid] = seen
            return seen

        for jid in known_ids:
            _all_ancestors(jid)

        for job in plan:
            nid = _mermaid_node_id(job["id"])
            badge = STATE_BADGE.get(rows.get(job["id"], {}).get("state", "pending"), "????").strip()
            label = f"{_short_stage_label(job)} [{badge}]"
            lines.append(f'    {nid}["{label}"]')
        for job in plan:
            dst = _mermaid_node_id(job["id"])
            direct_deps = adj[job["id"]]
            for dep in job.get("hard") or []:
                if dep in known_ids and not any(dep in ancestors[other] for other in direct_deps if other != dep):
                    lines.append(f"    {_mermaid_node_id(dep)} --> {dst}")
            for dep in job.get("soft") or []:
                if dep in known_ids and not any(dep in ancestors[other] for other in direct_deps if other != dep):
                    lines.append(f"    {_mermaid_node_id(dep)} -.-> {dst}")
        lines += ["```", ""]

    lines += [
        "## Stage Progress",
        "",
        "| Job | State | Elapsed | Summary | Evidence / reason |",
        "|---|---|---:|---|---|",
    ]
    for job in plan:
        row = rows.get(job["id"], {"state": "pending"})
        el, summary = summarize_job(job, row, run_root=root, decisions=decisions, rows=rows, now=now)
        detail = (
            str(row.get("result_path", row.get("error", row.get("reason", ""))))
            .replace("|", "\\|")
            .replace("\n", " ")
        )
        summary_md = summary.replace("|", "\\|").replace("\n", " ")
        lines.append(
            f"| {job['id']} | {row['state']} | {format_duration(el)} | {summary_md} | {detail} |"
        )
    lines += [
        "",
        "## Selected candidates",
        "",
        "```json",
        json.dumps(winners, ensure_ascii=False, indent=2),
        "```",
        "",
    ]
    pending = sorted(n for n, w in winners.items() if w.get("final") is False)
    if pending:
        lines += [f"Final acceptance pending (full suite) for: {', '.join(pending)}.", ""]
    return "\n".join(lines)


def watch_run(run_dir, *, interval=5.0, once=False, stream=None):
    """Periodically render live flow progress to a terminal until complete or interrupted."""
    out = stream or sys.stdout
    root = Path(run_dir).resolve()
    try:
        while True:
            text = render_flow_text(root)
            if not once and hasattr(out, "isatty") and out.isatty():
                out.write("\033[2J\033[H")
            out.write(text + "\n")
            out.flush()
            if once:
                return 0
            rep = _safe_read_json(root / "report.json") or {}
            if rep.get("status") == "complete":
                return 0
            time.sleep(max(0.5, float(interval)))
    except KeyboardInterrupt:
        return 0
