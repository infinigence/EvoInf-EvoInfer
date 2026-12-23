from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from . import __version__
from .config import digest, load_config, read_json, referenced_files, write_json
from .display import render_flow_text, render_plan_text, render_report_markdown, watch_run
from .engine import Controller, adopt, build_plan, clone_snapshot, dependents, finish, git, head, rearm
from .evidence import require
from .mock import MockBackend, demo_config
from .scaffold import scaffold_experiment
from .startup import check_agent_commands, check_cell_templates, run_startup_check


def run_root(run_dir):
    root = Path(run_dir).resolve()
    require((root / "identity.json").exists(), "not an initialized run directory")
    return root


def record_migration(root, entry):
    path = root / "migrations.json"
    migrations = read_json(path) if path.exists() else []
    write_json(path, [*migrations, {"at": time.time(), **entry}])


def main(argv=None):
    parser = argparse.ArgumentParser(description="Autonomous operator-to-E2E optimization")
    parser.add_argument("-V", "--version", action="version", version=f"EvoInf-EvoInfer v{__version__}")
    commands = parser.add_subparsers(dest="command", required=True)
    init = commands.add_parser("init", help="write an editable real campaign configuration")
    init.add_argument("--workflow", choices=["staged", "autonomous"], default="staged")
    init.add_argument("--model-repo", required=True)
    init.add_argument("--model-path", required=True)
    init.add_argument("--optimizer-repo", default=None)
    init.add_argument(
        "--optimizer-kind",
        default=None,
        help="hiker (default for staged), generic, kda, or plugin:/path/file.py:Factory",
    )
    init.add_argument("--bs", required=True, help="comma list or inclusive min:max[:step]")
    init.add_argument("--gpus", required=True, help="physical indices, e.g. 0,1,2,3")
    init.add_argument("--parallel", required=True, help="JSON list of rank layouts, or @file.json")
    init.add_argument(
        "--batch-scope",
        choices=["global_requests", "per_dp_rank"],
        default="global_requests",
    )
    init.add_argument("--skills", help="JSON file containing cell and task_build skill selections")
    init.add_argument(
        "--agent-argv", required=True, help='JSON argv of the site coding agent, e.g. ["my-agent","{prompt}"]'
    )
    init.add_argument("--cell", help="JSON file with the experiment's cell policy (driver, templates)")
    init.add_argument(
        "--lengths", required=True, help="JSON list of named length profiles, or @file.json"
    )
    init.add_argument("--out", required=True)
    for name in ("plan", "run"):
        p = commands.add_parser(name)
        p.add_argument("config")
        if name == "plan":
            p.add_argument(
                "--pretty",
                action="store_true",
                help="render a human-readable flow summary instead of raw JSON",
            )
            p.add_argument("--format", choices=["json", "text"], default="json")
        if name == "run":
            p.add_argument("--run-dir", required=True)
            p.add_argument(
                "--simulate",
                action="store_true",
                help="explicit CPU fixtures, never real optimization",
            )
    scaf = commands.add_parser(
        "scaffold",
        help="create an external experiment config workspace outside this repository",
    )
    scaf.add_argument("dest", help="external directory to populate (must be outside the repo)")
    scaf.add_argument("--workflow", choices=["staged", "autonomous"], default="staged")
    scaf.add_argument(
        "--optimizer-kind",
        choices=["hiker", "generic", "kda"],
        default="hiker",
        help="kernel optimizer adapter for staged workflow (default: hiker)",
    )
    scaf.add_argument("--force", action="store_true", help="overwrite files in a non-empty directory")
    resume = commands.add_parser("resume")
    resume.add_argument("run_dir")
    resume.add_argument(
        "--retry-failed",
        action="store_true",
        help="reset failed/blocked/cancelled stages; keeps passed evidence",
    )
    st_cmd = commands.add_parser("status", help="print run status (JSON by default; --pretty for flow view)")
    st_cmd.add_argument("run_dir")
    st_cmd.add_argument("--pretty", action="store_true", help="render human-readable flow progress view")
    st_cmd.add_argument("--format", choices=["json", "text", "markdown"], default="json")
    prog_cmd = commands.add_parser("progress", help="display a formatted flow progress snapshot for a run")
    prog_cmd.add_argument("run_dir")
    prog_cmd.add_argument("--format", choices=["text", "markdown", "json"], default="text")
    watch_cmd = commands.add_parser("watch", help="live-refresh terminal flow progress dashboard for a run")
    watch_cmd.add_argument("run_dir")
    watch_cmd.add_argument("--interval", type=float, default=5.0, help="refresh interval in seconds")
    watch_cmd.add_argument("--once", action="store_true", help="print once and exit")
    stop_cmd = commands.add_parser("stop", help="request graceful stop for a running campaign")
    stop_cmd.add_argument("run_dir")
    reset = commands.add_parser(
        "reset", help="re-arm jobs to pending and archive their attempt directories"
    )
    reset.add_argument("run_dir")
    reset.add_argument("jobs", nargs="*", help="job ids (default: failed/skipped/cancelled)")
    reset.add_argument("--include-passed", action="store_true")
    reset.add_argument("--with-dependents", action="store_true",
                       help="also reset every job downstream of the chosen ones, passed or not")
    reset.add_argument("--in-place", action="store_true",
                       help="preserve existing cell directory (git commits & notes) instead of archiving it")
    reset.add_argument("--hours", type=float, default=None,
                       help="with --in-place, set a fresh cell deadline of this many hours from resume")
    chk = commands.add_parser("check", help="validate campaign config, executables, and cell templates")
    chk.add_argument("config")
    end = commands.add_parser(
        "finish", help="end a running block/layer/route cell now; it stops, collects and validates"
    )
    end.add_argument("run_dir")
    end.add_argument("job")
    take = commands.add_parser(
        "adopt", help="record an existing attempt whose result validates as the job's pass"
    )
    take.add_argument("run_dir")
    take.add_argument("job")
    take.add_argument("attempt", help="attempt directory name, e.g. attempt-1")
    extend = commands.add_parser(
        "extend", help="extend campaign wall/stage budget with an audit record (supports --live)"
    )
    extend.add_argument("run_dir")
    extend.add_argument("--wall-seconds", type=int)
    extend.add_argument("--stage-seconds", type=int)
    extend.add_argument(
        "--cell-hours",
        action="append",
        default=[],
        help="override cell driver hours per stage as STAGE=HOURS (e.g. --cell-hours layer=1.0)",
    )
    extend.add_argument(
        "--live",
        action="store_true",
        help="write budget_override.json for a live running controller without stopping it",
    )
    demo = commands.add_parser("cpu-demo")
    demo.add_argument("--run-dir", required=True)
    startup = commands.add_parser(
        "startup-check", help="real task/broker/judge/GPU startup then interrupt before search"
    )
    startup.add_argument("config")
    startup.add_argument("--run-dir", required=True)
    startup.add_argument("--task", action="append", required=True)
    pack = commands.add_parser(
        "stage-skills", help="stage frozen skills for any KernelAgent cell; no GPU/runtime launch"
    )
    pack.add_argument("manifest")
    pack.add_argument("--cell-dir", required=True)
    pack.add_argument(
        "--visible-root", required=True, help="the cell directory's path inside the agent runtime"
    )
    cell_cmd = commands.add_parser(
        "stage-cell", help="preflight a prepared cell's TASK.md / DEVICE.md / AGENTS.md before any agent starts"
    )
    cell_cmd.add_argument("policy", help="request.cell_policy JSON")
    cell_cmd.add_argument("--cell-dir", required=True)
    one = commands.add_parser(
        "cell", help="hold one block/layer/route cell from an experiment config, outside a campaign"
    )
    one.add_argument("config", help="the experiment's campaign.json (cell.driver, cell.preflight)")
    one.add_argument("--stage", choices=["block", "layer", "route"], required=True)
    one.add_argument("--task-id", required=True)
    one.add_argument("--task-md", required=True)
    one.add_argument("--device-md", default=None, help="DEVICE.md path (defaults to cell.device_doc in config)")
    one.add_argument("--additional-md", default=None, help="optional task-level ADDITIONAL.md path")
    one.add_argument("--agents-md", default=None, help="legacy AGENTS.md path")
    one.add_argument("--out", required=True, help="new directory for this cell's attempt")
    one.add_argument("--model", help="model checkout the cell starts from (default: model.repo)")
    one.add_argument(
        "--seed", action="append", default=[], help="name=path of a judged best (file or directory)"
    )
    one.add_argument("--tick", type=float, default=60.0, help="supervisor interval in seconds")
    one.add_argument(
        "--var", action="append", default=[], help="name=value for {var.name} in the driver's files"
    )
    one.add_argument("--gpus", help="comma list of the GPUs this cell owns, rendered as {gpus}")
    one.add_argument(
        "--prepare-only", action="store_true", help="build and preflight the cell, launch nothing"
    )
    render = commands.add_parser(
        "render-agents", help="render a task's legacy AGENTS.md from the campaign template and slots"
    )
    render.add_argument("policy", help="request.cell_policy JSON")
    render.add_argument("slots", help="JSON object with the template slots")
    render.add_argument("--out", required=True)
    render.add_argument("--stage", choices=["block", "layer", "route"], default="layer")
    render_add = commands.add_parser(
        "render-additional", help="render a task-level ADDITIONAL.md from structured slots JSON"
    )
    render_add.add_argument("slots", help="JSON object with task_id, profile_focus, attempt_topics, etc.")
    render_add.add_argument("--out", required=True)
    pf = commands.add_parser(
        "preflight",
        help="validate a stage attempt's result.json, receipts, and git state before exiting",
    )
    pf.add_argument("--request", required=True, help="path to the attempt's request.json")
    pf.add_argument(
        "--frozen-model-head",
        default=None,
        help="expected HEAD SHA of workspace for read-only benchmark/review stages",
    )
    pf.add_argument(
        "--frozen-opt-head",
        default=None,
        help="expected HEAD SHA of optimizer_workspace during tuning stages",
    )
    sr_cmd = commands.add_parser(
        "stage-run",
        help="run a stage command inside a prepared cell with .last_good.json rollback and preflight",
    )
    sr_cmd.add_argument("--request", required=True, help="path to the attempt's request.json")
    sr_cmd.add_argument("--frozen-model-head", default=None)
    sr_cmd.add_argument("--frozen-opt-head", default=None)
    sr_cmd.add_argument("cmd", nargs=argparse.REMAINDER, help="command to run (prefix with --)")
    rg_cmd = commands.add_parser(
        "record-good",
        help="verify current stage state via preflight and persist .last_good.json snapshot",
    )
    rg_cmd.add_argument("--request", required=True)
    rg_cmd.add_argument("--cell-dir", default=None)
    rg_cmd.add_argument("--frozen-model-head", default=None)
    rg_cmd.add_argument("--frozen-opt-head", default=None)
    imp = commands.add_parser(
        "import-branch",
        help="snapshot an external optimization branch into this run for a compose stage",
    )
    imp.add_argument("run_dir")
    imp.add_argument("--name", required=True, help="path-safe alias for the imported branch")
    imp.add_argument("--repo", required=True, help="local git checkout to snapshot")
    imp.add_argument("--commit", default=None, help="optional commit SHA/ref to check out in snapshot")
    imp.add_argument("--track", choices=["kernel_layer", "serving_host", "external"], default="external")
    imp.add_argument("--description", default="", help="short provenance note")
    args = parser.parse_args(argv)
    if args.command == "import-branch":
        import re as _re

        root = run_root(args.run_dir)
        require(
            bool(_re.fullmatch(r"[A-Za-z0-9_.-]+", args.name)),
            f"invalid branch alias {args.name!r}",
        )
        src_repo = Path(args.repo).resolve()
        require(src_repo.is_dir(), f"source repo does not exist: {src_repo}")
        snap_dir = root / "imported_branches" / args.name
        require(not snap_dir.exists(), f"branch alias {args.name!r} already imported")
        commit_sha = clone_snapshot(src_repo, snap_dir, include_dirty=False)
        if args.commit:
            git(snap_dir, "checkout", "--quiet", args.commit)
            commit_sha = head(snap_dir)
        entry = {
            "name": args.name,
            "source_repo": str(src_repo),
            "snapshot_path": str(snap_dir),
            "commit": commit_sha,
            "track": args.track,
            "description": args.description,
            "imported_at": time.time(),
        }
        reg_path = root / "imported_branches.json"
        reg = read_json(reg_path) if reg_path.is_file() else []
        reg.append(entry)
        write_json(reg_path, reg)
        record_migration(root, {"action": "import-branch", **entry})
        print(json.dumps(entry, ensure_ascii=False, indent=2))
        return 0
    if args.command == "stage-run":
        from .stage_runner import run_stage_command

        cmd = list(args.cmd)
        if cmd and cmd[0] == "--":
            cmd = cmd[1:]
        require(bool(cmd), "stage-run requires a command after --")
        rc, errs = run_stage_command(
            args.request,
            cmd,
            frozen_model_head=args.frozen_model_head,
            frozen_opt_head=args.frozen_opt_head,
        )
        if errs:
            print("STAGE-RUN PREFLIGHT FAILED:", file=sys.stderr)
            for e in errs:
                print(f"  - {e}", file=sys.stderr)
        else:
            print("STAGE-RUN PREFLIGHT PASSED")
        return rc
    if args.command == "record-good":
        from .stage_runner import record_last_good

        meta = record_last_good(
            args.request,
            cell_dir=args.cell_dir,
            frozen_model_head=args.frozen_model_head,
            frozen_opt_head=args.frozen_opt_head,
        )
        print(json.dumps(meta, ensure_ascii=False, indent=2))
        return 0
    if args.command == "preflight":
        from .preflight import check_stage

        errs = check_stage(
            args.request,
            frozen_model_head=args.frozen_model_head,
            frozen_opt_head=args.frozen_opt_head,
        )
        if errs:
            print("PREFLIGHT FAILED:", file=sys.stderr)
            for e in errs:
                print(f"  - {e}", file=sys.stderr)
            return 2
        print("PREFLIGHT PASSED")
        return 0
    if args.command == "stage-cell":
        from .cell_driver import preflight_cell

        preflight_cell(args.cell_dir, read_json(args.policy).get("preflight", {}))
        print(json.dumps({"preflight": "passed"}))
        return 0
    if args.command == "cell":
        from .cell_campaign import standalone

        result = standalone(args)
        print(json.dumps({k: result.get(k) for k in ("status", "reason", "best", "cell")}, ensure_ascii=False))
        return 0 if result["status"] == "ok" else 2
    if args.command == "render-agents":
        from .task_contract import agents_template, render_agents

        policy = read_json(args.policy)
        policy = policy if "cell" in policy else {"cell": policy}
        template = agents_template(policy, args.stage)
        if not template.is_absolute():
            template = Path(args.policy).resolve().parent / template
        text = render_agents(template.read_text(), read_json(args.slots))
        Path(args.out).write_text(text)
        print(json.dumps({"agents_md": str(Path(args.out).resolve())}))
        return 0
    if args.command == "render-additional":
        from .task_contract import render_additional_md

        slots = read_json(args.slots)
        text = render_additional_md(
            slots.get("task_id", "task"),
            profile_focus=slots.get("profile_focus", ""),
            attempt_topics=slots.get("attempt_topics", ""),
            workload_provenance=slots.get("workload_provenance", ""),
            keep_threshold=slots.get("keep_threshold", ""),
            bench_command=slots.get("bench_command", ""),
            notes=slots.get("notes", ""),
        )
        Path(args.out).write_text(text)
        print(json.dumps({"additional_md": str(Path(args.out).resolve())}))
        return 0
    if args.command == "stage-skills":
        from .cell_skills import install_cell_skills

        root = install_cell_skills(args.manifest, args.cell_dir, args.visible_root)
        print(
            json.dumps(
                {
                    "host_path": str(root),
                    "cell_path": args.visible_root.rstrip("/") + "/.e2etool-skills",
                    "read_only": True,
                }
            )
        )
        return 0
    if args.command == "startup-check":
        report = run_startup_check(load_config(args.config), args.run_dir, args.task)
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0 if report["status"] == "passed" else 2
    if args.command == "init":
        bs = args.bs.split(":")
        batch = (
            {
                "min": int(bs[0]),
                "max": int(bs[1]),
                "step": int(bs[2]) if len(bs) == 3 else 1,
            }
            if len(bs) > 1
            else [int(x) for x in args.bs.split(",")]
        )
        layouts, lengths = (
            read_json(v[1:]) if v.startswith("@") else json.loads(v)
            for v in (args.parallel, args.lengths)
        )
        cfg = {
            "workflow": args.workflow,
            "model": {
                "repo": str(Path(args.model_repo).resolve()),
                "weights": str(Path(args.model_path).resolve()),
            },
            "batch_sizes": batch,
            "batch_scope": args.batch_scope,
            "parallel": layouts,
            "lengths": lengths,
            "gpu_pool": {"ids": [int(x) for x in args.gpus.split(",")]},
        }
        if args.optimizer_repo or args.optimizer_kind or args.workflow == "staged":
            opt_kind = args.optimizer_kind or ("hiker" if args.workflow == "staged" else None)
            require(args.optimizer_repo and opt_kind, "--optimizer-repo and --optimizer-kind required for staged workflow")
            cfg["optimizer"] = {
                "repo": str(Path(args.optimizer_repo).resolve()),
                "kind": opt_kind,
            }
            if opt_kind == "hiker":
                cfg["optimizer"]["managed_devices"] = True
                cfg["optimizer"]["registration_paths"] = ["ops/"]
        cfg["agent"] = {"argv": json.loads(args.agent_argv)}
        if args.cell:
            cfg["cell"] = read_json(args.cell)
            if cfg["cell"].get("agents_template"):
                base = Path(args.cell).resolve().parent
                cfg["cell"]["agents_template"] = str(base / cfg["cell"]["agents_template"])
        if args.skills:
            from .skills import normalize_skills

            cfg["skills"] = read_json(args.skills)
            normalize_skills(cfg, Path(args.skills).resolve().parent)
        if Path(args.out).exists():
            raise ValueError("configuration already exists")
        write_json(args.out, cfg)
        try:
            write_json(args.out, load_config(args.out))
        except Exception:
            Path(args.out).unlink()
            raise
        print(args.out)
        return 0
    if args.command == "reset":
        root = run_root(args.run_dir)

        def choose(rows):
            chosen = args.jobs or [
                key
                for key, row in rows.items()
                if row["state"] in ("failed", "skipped", "cancelled")
                or (args.include_passed and row["state"] == "passed")
            ]
            for key in chosen:
                require(key in rows, f"unknown job {key}")
            return dependents(read_json(root / "plan.json"), chosen) if args.with_dependents else chosen

        targets = rearm(root, choose, in_place=args.in_place, hours=args.hours)
        for key in targets:
            print("reset", key)
        record_migration(root, {"action": "reset", "jobs": targets,
                                "with_dependents": args.with_dependents,
                                "in_place": args.in_place, "hours": args.hours})
        return 0
    if args.command == "check":
        cfg = load_config(args.config)
        check_agent_commands(cfg)
        problems = check_cell_templates(cfg)
        if problems:
            raise ValueError("config template check failed:\n- " + "\n- ".join(problems))
        print(json.dumps({
            "status": "ok",
            "config": str(Path(args.config).resolve()),
            "workflow": cfg.get("workflow", "staged"),
            "round_policy": cfg["budget"]["round_policy"],
            "serving_opt_enabled": cfg["budget"]["serving_opt_enabled"],
            "stage_review": cfg["budget"]["stage_review"],
            "auto_full": cfg["budget"]["auto_full"],
            "correctness_mode": cfg["gates"]["correctness_mode"],
            "contract_mode": cfg["gates"].get("contract_mode", "strict"),
            "require_layer_seed_inheritance": cfg["gates"].get("require_layer_seed_inheritance", False),
            "finish_on": (cfg.get("cell", {}).get("driver") or {}).get("finish_on"),
        }, ensure_ascii=False, indent=2))
        return 0
    if args.command in ("finish", "adopt"):
        root = run_root(args.run_dir)
        entry = finish(root, args.job) if args.command == "finish" else adopt(root, args.job, args.attempt)
        record_migration(root, entry)
        print(json.dumps(entry))
        return 0
    if args.command == "extend":
        root = run_root(args.run_dir)
        cfg = read_json(root / "config.json")
        identity = read_json(root / "identity.json")
        override = read_json(root / "budget_override.json") if (root / "budget_override.json").exists() else {}
        if args.wall_seconds:
            cfg["budget"]["wall_seconds"] = args.wall_seconds
            override["wall_seconds"] = args.wall_seconds
        if args.stage_seconds:
            cfg["budget"]["stage_seconds"] = args.stage_seconds
            override["stage_seconds"] = args.stage_seconds
        if args.cell_hours:
            ch = dict(override.get("cell_hours") or {})
            drv_hours = (cfg.get("cell") or {}).get("driver", {}).get("hours")
            sbs = cfg.get("budget", {}).get("stage_seconds_by_stage")
            for item in args.cell_hours:
                if "=" not in item:
                    raise ValueError(f"--cell-hours expects STAGE=HOURS, got {item!r}")
                st, raw_h = item.split("=", 1)
                st = st.strip()
                hrs = float(raw_h.strip())
                if hrs <= 0:
                    raise ValueError(f"--cell-hours must be > 0, got {item!r}")
                ch[st] = hrs
                if isinstance(drv_hours, dict):
                    drv_hours[st] = hrs
                if isinstance(sbs, dict):
                    sbs[st] = max(int(hrs * 3600) + 1800, 1800)
            override["cell_hours"] = ch
        override["updated_at"] = time.time()
        write_json(root / "budget_override.json", override)
        if not args.live:
            write_json(root / "config.json", cfg)
            files = referenced_files(cfg)
            was = identity.get("files_sha256", {})
            identity.update(config_hash=digest(cfg), files_sha256=files)
            write_json(root / "identity.json", identity)
        else:
            files = identity.get("files_sha256", {})
            was = files
        record_migration(
            root,
            {
                "action": "extend",
                "live": bool(args.live),
                "wall_seconds": cfg["budget"]["wall_seconds"],
                "stage_seconds": cfg["budget"]["stage_seconds"],
                "config_hash": identity["config_hash"],
                "files_changed": {p: files.get(p) for p in sorted({*files, *was}) if files.get(p) != was.get(p)},
            },
        )
        print(
            "extended wall_seconds=%s stage_seconds=%s%s"
            % (
                cfg["budget"]["wall_seconds"],
                cfg["budget"]["stage_seconds"],
                " (live)" if args.live else "",
            )
        )
        return 0
    if args.command == "scaffold":
        info = scaffold_experiment(
            args.dest,
            workflow=args.workflow,
            optimizer_kind=args.optimizer_kind,
            force=args.force,
        )
        print(
            f"Created external experiment workspace: {info['directory']} "
            f"(workflow={info['workflow']}, optimizer={info['optimizer_kind']})"
        )
        for path in info["files"]:
            print(f"  - {path}")
        print(f"Next: review {Path(info['directory']) / 'CONFIG_CHECKLIST.md'}, edit campaign.json, then run `check` and `plan --pretty`.")
        return 0
    if args.command == "watch":
        root = run_root(args.run_dir)
        return watch_run(root, interval=args.interval, once=args.once)
    if args.command == "progress":
        root = run_root(args.run_dir)
        if args.format == "json":
            print(json.dumps(read_json(root / "report.json"), ensure_ascii=False, indent=2))
        elif args.format == "markdown":
            rep = read_json(root / "report.json")
            plan = read_json(root / "plan.json") if (root / "plan.json").is_file() else []
            cfg = read_json(root / "config.json") if (root / "config.json").is_file() else None
            ident = read_json(root / "identity.json") if (root / "identity.json").is_file() else None
            print(render_report_markdown(root, rep, plan, cfg=cfg, identity=ident))
        else:
            print(render_flow_text(root))
        return 0
    if args.command == "stop":
        (run_root(args.run_dir) / "STOP").touch()
        print("Stop requested; controller will clean up owned processes and containers.")
        return 0
    if args.command == "status":
        root = run_root(args.run_dir)
        fmt = "text" if args.pretty else args.format
        if fmt == "text":
            print(render_flow_text(root))
        elif fmt == "markdown":
            rep = read_json(root / "report.json")
            plan = read_json(root / "plan.json") if (root / "plan.json").is_file() else []
            cfg = read_json(root / "config.json") if (root / "config.json").is_file() else None
            ident = read_json(root / "identity.json") if (root / "identity.json").is_file() else None
            print(render_report_markdown(root, rep, plan, cfg=cfg, identity=ident))
        else:
            print(json.dumps(read_json(root / "report.json"), ensure_ascii=False, indent=2))
        return 0
    if args.command == "cpu-demo":
        root = Path(args.run_dir).resolve()
        root.mkdir(parents=True, exist_ok=True)
        config = root / "demo-input.json"
        cfg = demo_config()
        cfg["gpu_pool"]["reservation_dir"] = str(root / "cpu-locks")
        write_json(config, cfg)
        cfg = load_config(config)
        report = Controller(cfg, root, True, MockBackend()).run()
    elif args.command == "resume":
        root = run_root(args.run_dir)
        if args.retry_failed:
            targets = rearm(
                root,
                lambda rows: [
                    key
                    for key, row in rows.items()
                    if row["state"] in ("failed", "blocked", "cancelled")
                ],
            )
            record_migration(root, {"action": "retry-failed", "jobs": targets})
        cfg = read_json(root / "config.json")
        simulated = read_json(root / "identity.json")["simulate"]
        report = Controller(cfg, root, simulated, MockBackend() if simulated else None).run()
    else:
        cfg = load_config(args.config)
        if args.command == "plan":
            plan = build_plan(cfg)
            fmt = "text" if args.pretty else args.format
            if fmt == "text":
                print(render_plan_text(cfg, plan))
            else:
                print(json.dumps(plan, ensure_ascii=False, indent=2))
                print(
                    "Block jobs expand after the baseline's measured shares; plan shows bootstrap "
                    "stages only.",
                    file=sys.stderr,
                )
            return 0
        if args.simulate:
            cfg["gpu_pool"]["reservation_dir"] = str(Path(args.run_dir).resolve() / "cpu-locks")
        report = Controller(
            cfg, args.run_dir, args.simulate, MockBackend() if args.simulate else None
        ).run()
    print(f"Report: {Path(args.run_dir).resolve() / 'report.md'}")
    print(
        json.dumps(
            {
                "status": report["status"],
                "simulated": report["simulated"],
                "winners": report["winners"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0 if report["status"] == "complete" else 2


def entrypoint():
    try:
        return main()
    except (ValueError, KeyError, FileNotFoundError, BlockingIOError) as exc:
        print(f"e2etool: {exc}", file=sys.stderr)
        return 2
