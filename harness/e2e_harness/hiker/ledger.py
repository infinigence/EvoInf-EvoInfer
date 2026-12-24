"""Hiker's authoritative results -> the generic receipt contract.

Hiker records every official evaluation in ``<run>/tasks/<Cat__name>/ledger/submissions.csv`` (one row per submitted
commit, evaluated by the host broker on a ``git archive`` snapshot) and per workload in that row's ``detail.csv``.
This module reads only those files, never anything the agent wrote, and turns the best fully passing row into the
generic receipt (``extensions.GenericOptimizer.validate``):

    {schema_version: 1, source: "authoritative", task_id, submission_id, benchmarks_sha, precision_sha,
     workload_results: [{workload_id, passed, baseline_ms, kernel_ms, ...}], exports: [{path, sha256}]}

Identity checks done here, before the receipt is written:
  * ``benchmarks_sha`` = :func:`problem_sha` of the problem Hiker actually staged (``task/problem``), which must equal
    the frozen task contract's ``benchmarks_sha`` (capture computes it with the same function on the op directory);
  * the staged ``eval.py`` must hash to ``precision_contract.evaluator_sha256`` (the gate lives in the evaluator);
  * every contract workload is in ``detail.csv`` with status PASSED, and nothing else is;
  * exports are the files of the evaluated commit, read with ``git show <commit>:<path>`` from Hiker's submit repo.

    python3 -m e2e_harness.hiker.ledger problem-sha <op_dir|task/problem>
"""

from __future__ import annotations

import csv
import datetime
import hashlib
import json
import subprocess
import sys
from pathlib import Path

PROBLEM_FILES = ("reference.py", "workload.jsonl", "eval.py", "timings.csv")


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def problem_sha(problem_dir):
    """Digest of what Hiker evaluates: definition.json without its inlined ``reference`` (Hiker inlines reference.py
    at staging) plus the other agent-visible files. Same value for the op directory and for the staged copy."""
    problem_dir = Path(problem_dir)
    h = hashlib.sha256()
    definition = json.loads((problem_dir / "definition.json").read_text())
    definition.pop("reference", None)
    if definition.get("hf_id") in ("", None):
        definition.pop("hf_id", None)
    h.update(b"definition.json\0" + json.dumps(definition, sort_keys=True, separators=(",", ":")).encode() + b"\0")
    for name in PROBLEM_FILES:
        p = problem_dir / name
        if p.is_file():
            h.update(name.encode() + b"\0" + p.read_bytes() + b"\0")
    return h.hexdigest()


def workload_ids(problem_dir):
    """uuid of each workload line, in line order (Hiker's ``workload_index`` is 1-based over these lines)."""
    lines = (Path(problem_dir) / "workload.jsonl").read_text().splitlines()
    return [json.loads(line)["uuid"] for line in lines if line.strip()]


def task_dir(run_dir, task_id):
    return Path(run_dir) / "tasks" / task_id.replace("/", "__")


def _rows(path):
    with Path(path).open() as f:
        return list(csv.DictReader(f))


def _num(v):
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    return x if x == x and x not in (float("inf"), float("-inf")) else None


def _parse_ts(raw) -> float | None:
    """Parse an ISO-8601 string or numeric Unix timestamp into epoch seconds."""
    if raw is None:
        return None
    s = str(raw).strip()
    if not s:
        return None
    try:
        val = float(s)
        return val if val == val and val > 0 else None
    except ValueError:
        pass
    try:
        iso = s[:-1] + "+00:00" if s.endswith("Z") else s
        dt = datetime.datetime.fromisoformat(iso)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=datetime.timezone.utc)
        return dt.timestamp()
    except ValueError:
        return None


def _row_timestamp(row: dict, tdir: Path) -> float | None:
    for key in ("ts_eval_end", "ts_submit", "commit_ts", "ts_eval_start", "timestamp"):
        ts = _parse_ts(row.get(key))
        if ts is not None:
            return ts
    detail_raw = row.get("detail_csv")
    if detail_raw:
        dp = Path(detail_raw)
        if not dp.is_absolute():
            dp = tdir / dp
        if dp.is_file():
            try:
                return dp.stat().st_mtime
            except OSError:
                pass
    commit = (row.get("commit") or "").strip()
    submit_repo = tdir / "submit"
    if commit and (submit_repo / ".git").exists():
        try:
            out = subprocess.check_output(
                ["git", "-C", str(submit_repo), "log", "-1", "--format=%ct", commit],
                text=True,
                stderr=subprocess.DEVNULL,
                timeout=10,
            ).strip()
            return _parse_ts(out)
        except (subprocess.SubprocessError, OSError):
            pass
    return None


def _submit_repo_head_info(tdir: Path) -> tuple[str | None, float | None, int]:
    """Return ``(head_sha, head_commit_ts, commit_count)`` for ``tdir/submit``."""
    repo = tdir / "submit"
    if not (repo / ".git").exists():
        return None, None, 0
    try:
        count = int(
            subprocess.check_output(
                ["git", "-C", str(repo), "rev-list", "--count", "HEAD"],
                text=True,
                stderr=subprocess.DEVNULL,
                timeout=10,
            ).strip()
            or "0"
        )
        if count <= 0:
            return None, None, 0
        out = subprocess.check_output(
            ["git", "-C", str(repo), "log", "-1", "--format=%H %ct"],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=10,
        ).strip()
        sha, _, ts_s = out.partition(" ")
        return sha or None, _parse_ts(ts_s), count
    except (subprocess.SubprocessError, OSError, ValueError):
        return None, None, 0


def hiker_progress(run_dir, task_id: str, *, eps: float = 0.005) -> dict:
    """Inspect a live or finished EvoKernel run directory for adaptive budget decisions.

    Reads ``tasks/<Cat__name>/ledger/submissions.csv`` and ``tasks/<Cat__name>/submit/``
    so ``cell_campaign``'s momentum extension and plateau early-stop see real EvoKernel
    submissions and score improvements rather than returning ``started_at()``.
    """
    tdir = task_dir(run_dir, task_id)
    ledger_path = tdir / "ledger" / "submissions.csv"
    head_sha, head_ts, commit_count = _submit_repo_head_info(tdir)
    # Ignore the single initial seed commit created by EvoKernel materialize().
    agent_commit_ts = head_ts if commit_count > 1 else None

    n_submissions = 0
    n_passing = 0
    best_score: float | None = None
    best_commit: str | None = None
    last_improvement_ts: float | None = None
    last_submission_ts: float | None = None
    evaluated_commits: set[str] = set()

    if ledger_path.is_file():
        try:
            rows = _rows(ledger_path)
        except OSError:
            rows = []
        for row in rows:
            n_submissions += 1
            commit = (row.get("commit") or "").strip()
            if commit:
                evaluated_commits.add(commit)
            ts = _row_timestamp(row, tdir)
            if ts is not None and (last_submission_ts is None or ts > last_submission_ts):
                last_submission_ts = ts
            if row.get("eval_status") != "ok":
                continue
            n_passed = _num(row.get("n_passed"))
            n_total = _num(row.get("n_total"))
            if n_total is not None and n_total > 0 and (n_passed is None or n_passed < n_total):
                continue
            score = _num(row.get("speedup_vs_baseline_geomean")) or _num(row.get("score_mean"))
            if score is None or score <= 0:
                continue
            n_passing += 1
            improved = best_score is None or score > best_score * (1.0 + max(0.0, float(eps)))
            if improved:
                best_score = score
                best_commit = commit or best_commit
                if ts is not None:
                    last_improvement_ts = ts

    has_pending_commit = bool(
        agent_commit_ts is not None
        and head_sha
        and head_sha not in evaluated_commits
        and (last_submission_ts is None or agent_commit_ts >= last_submission_ts)
    )

    if n_passing > 0:
        last_progress_ts = last_improvement_ts or last_submission_ts or 0.0
        if has_pending_commit and agent_commit_ts is not None:
            last_progress_ts = max(last_progress_ts, agent_commit_ts)
    else:
        last_progress_ts = max(last_submission_ts or 0.0, agent_commit_ts or 0.0)

    return {
        "n_submissions": n_submissions,
        "n_passing": n_passing,
        "best_score": best_score,
        "best_commit": best_commit,
        "last_improvement_ts": last_improvement_ts,
        "last_submission_ts": last_submission_ts,
        "last_commit_ts": agent_commit_ts,
        "has_pending_commit": has_pending_commit,
        "last_progress_ts": last_progress_ts,
    }


def passing_submissions(run_dir, contract, *, max_entries: int | None = None):
    """Return distinct passing official evaluations sorted descending by score.

    Each element is ``(score, row, by_id, detail_path)``.
    """
    tdir = task_dir(run_dir, contract["task_id"])
    ledger = tdir / "ledger" / "submissions.csv"
    if not ledger.exists():
        return []
    ids = workload_ids(tdir / "task" / "problem")
    want = set(contract["workload_ids"])
    by_commit: dict[str, tuple] = {}
    for row in _rows(ledger):
        if row.get("eval_status") != "ok" or not row.get("detail_csv") or not row.get("commit"):
            continue
        detail = Path(row["detail_csv"])
        if not detail.is_absolute():
            detail = tdir / detail
        if not detail.exists():
            continue
        details = _rows(detail)
        by_id = {}
        for d in details:
            idx = int(d["workload_index"])
            if 1 <= idx <= len(ids):
                by_id[ids[idx - 1]] = d
        if set(by_id) != want or len(details) != len(want):
            continue
        if not all(
            d["status"] == "PASSED" and _num(d["latency_ms"]) and _num(d["baseline_latency_ms"])
            for d in by_id.values()
        ):
            continue
        score = _num(row.get("speedup_vs_baseline_geomean")) or _num(row.get("score_mean")) or 0.0
        commit = row["commit"]
        prev = by_commit.get(commit)
        if prev is None or score > prev[0]:
            by_commit[commit] = (score, row, by_id, detail)
    ranked = sorted(by_commit.values(), key=lambda x: x[0], reverse=True)
    return ranked[:max_entries] if max_entries is not None else ranked


def best_passing(run_dir, contract):
    """(row, details, detail_path) of the best official evaluation that passed every contract workload, or None."""
    ranked = passing_submissions(run_dir, contract, max_entries=1)
    if not ranked:
        return None
    _, row, by_id, detail = ranked[0]
    return row, by_id, detail


def export_commit(repo, commit, dest):
    """Write every file of ``commit`` in Hiker's submit repo under ``dest``; return file refs."""
    names = subprocess.run(["git", "-C", str(repo), "ls-tree", "-r", "--name-only", commit],
                           check=True, capture_output=True, text=True).stdout.split()
    refs = []
    for name in names:
        if name.startswith(".") or "/." in name:
            continue
        data = subprocess.run(["git", "-C", str(repo), "show", f"{commit}:{name}"],
                              check=True, capture_output=True).stdout
        p = Path(dest) / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
        refs.append({"path": str(p.resolve()), "sha256": _sha(data)})
    return refs


def build_receipt(run_dir, contract, out_dir):
    """Write the receipt and evidence for ``contract`` under ``out_dir``; None if no passing evaluation exists."""
    from e2e_harness.config import digest

    found = best_passing(run_dir, contract)
    if not found:
        return None
    row, by_id, detail = found
    tdir = task_dir(run_dir, contract["task_id"])
    problem = tdir / "task" / "problem"
    staged_sha = problem_sha(problem)
    if staged_sha != contract["benchmarks_sha"]:
        raise ValueError(f"Hiker staged problem {staged_sha} != frozen benchmarks_sha {contract['benchmarks_sha']}")
    evaluator = _sha((problem / "eval.py").read_bytes())
    want_eval = (contract.get("precision_contract") or {}).get("evaluator_sha256")
    if want_eval != evaluator:
        raise ValueError(f"staged eval.py {evaluator} != precision_contract.evaluator_sha256 {want_eval}")
    out_dir = Path(out_dir)
    evidence = out_dir / "evidence" / contract["task_id"].replace("/", "__")
    evidence.mkdir(parents=True, exist_ok=True)
    for src, name in ((tdir / "ledger" / "submissions.csv", "submissions.csv"), (detail, "detail.csv"),
                      (detail.parent / "result.json", "result.json")):
        if src.exists():
            (evidence / name).write_bytes(src.read_bytes())
    exports = export_commit(tdir / "submit", row["commit"], out_dir / "exports" / row["commit"][:12])
    rows = []
    for wid in contract["workload_ids"]:
        d = by_id[wid]
        rows.append({"workload_id": wid, "passed": True, "baseline_ms": _num(d["baseline_latency_ms"]),
                     "kernel_ms": _num(d["latency_ms"]),
                     "reference_latency_ms": _num(d.get("reference_latency_ms")),
                     "baseline_source": d.get("baseline_source")})
    receipt = {
        "schema_version": 1, "source": "authoritative", "simulated": False,
        "evaluator": "hiker", "task_id": contract["task_id"],
        "submission_id": f"{row['commit']}#{row.get('ticket') or row.get('seq')}",
        "benchmarks_sha": staged_sha, "precision_sha": digest(contract["precision_contract"]),
        "workload_results": rows, "exports": exports,
        "hiker": {k: row.get(k) for k in ("seq", "ticket", "agent", "commit", "score_mean", "metric",
                                          "speedup_vs_baseline_geomean", "latency_geomean_ms", "ab_unstable",
                                          "n_passed", "n_total")},
        "raw": {name: {"path": str((evidence / name).resolve()), "sha256": _sha((evidence / name).read_bytes())}
                for name in ("submissions.csv", "detail.csv", "result.json") if (evidence / name).exists()},
    }
    path = evidence / "receipt.json"
    path.write_text(json.dumps(receipt, indent=2))
    return path, receipt, row


def collect_hiker_ledger(campaign):
    """cell.driver.result = {kind: hiker_ledger, run_dir: <relative to the cell root, default hiker-run>}."""
    run_dir = campaign.root / campaign.driver["result"].get("run_dir", "hiker-run")
    found = build_receipt(run_dir, campaign.contract, campaign.attempt)
    if not found:
        return None
    path, receipt, row = found
    ref = {"path": str(path.resolve()), "sha256": _sha(path.read_bytes())}
    raw = [{"path": v["path"], "sha256": v["sha256"]} for v in receipt["raw"].values()]
    geo = _num(row.get("speedup_vs_baseline_geomean"))

    # Export top-K passing commits (sorted descending by geomean) so downstream layer cells
    # can inspect and choose the best compatible block candidates instead of only one opaque blob.
    tdir = task_dir(run_dir, campaign.contract["task_id"])
    max_candidates = int(campaign.driver["result"].get("max_candidate_exports", 5))
    candidate_exports = []
    if max_candidates > 0:
        ranked = passing_submissions(run_dir, campaign.contract, max_entries=max_candidates)
        for rank_idx, (score, crow, _cby_id, cdetail) in enumerate(ranked, start=1):
            c_commit = crow["commit"]
            sub_id = f"{c_commit}#{crow.get('ticket') or crow.get('seq')}"
            if c_commit == row["commit"]:
                c_exports = [{"path": e["path"], "sha256": e["sha256"]} for e in receipt["exports"]]
            else:
                c_exports = export_commit(
                    tdir / "submit",
                    c_commit,
                    campaign.attempt / "exports" / f"rank{rank_idx}-{c_commit[:12]}",
                )
            candidate_exports.append(
                {
                    "rank": rank_idx,
                    "submission_id": sub_id,
                    "commit": c_commit,
                    "msg": (crow.get("msg") or "").strip(),
                    "all_geomean": _num(crow.get("speedup_vs_baseline_geomean")) or score,
                    "score_mean": _num(crow.get("score_mean")),
                    "detail_csv": str(cdetail.resolve()) if cdetail.exists() else "",
                    "exports": c_exports,
                }
            )

    out = {
        "evaluations": [{"task_id": receipt["task_id"], "receipt": ref}],
        "kernel_exports": [{"path": e["path"], "sha256": e["sha256"]} for e in receipt["exports"]],
        "artifacts": [ref, *raw],
        "best": {"submission_id": receipt["submission_id"], "verdict": "authoritative",
                 "all_geomean": geo, "score_mean": _num(row.get("score_mean"))},
    }
    if candidate_exports:
        out["candidate_exports"] = candidate_exports
    for exp in receipt["exports"]:
        p = Path(exp["path"])
        if p.name == "inherited_seeds.json" and p.is_file():
            try:
                parsed = json.loads(p.read_text())
            except (OSError, ValueError):
                continue
            if isinstance(parsed, dict) and isinstance(parsed.get("inherited_seeds"), list):
                out["inherited_seeds"] = parsed["inherited_seeds"]
                break
            if isinstance(parsed, list):
                out["inherited_seeds"] = parsed
                break
    return out


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if len(argv) == 2 and argv[0] == "problem-sha":
        print(problem_sha(argv[1]))
        return 0
    if len(argv) == 2 and argv[0] == "workload-ids":
        print(json.dumps(workload_ids(argv[1])))
        return 0
    print("usage: python3 -m e2e_harness.hiker.ledger problem-sha|workload-ids <op_dir|task/problem>",
          file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main())
