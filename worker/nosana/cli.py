"""Command-line hook for build, validate, dry-run demo, live post, and the bridge.

    python3 examples/nosana_dry_run_demo.py
    PYTHONPATH=worker python3 -m nosana demo
    PYTHONPATH=worker python3 -m nosana build --track autoresearch --kind TRAIN ...
    NOSANA_DRY_RUN=0 NOSANA_MARKET=nvidia-3060 PYTHONPATH=worker python3 -m nosana post --file job.json
    PYTHONPATH=worker python3 -m nosana bridge --once
    PYTHONPATH=worker python3 -m nosana status --job <id>
    PYTHONPATH=worker python3 -m nosana logs --job <id> --definition job.json
    PYTHONPATH=worker python3 -m nosana usage --campaign 1
    PYTHONPATH=worker python3 -m nosana launch --preset autoresearch
    PYTHONPATH=worker python3 -m nosana leaderboard --db coordinator.sqlite3 --campaign 1
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import replace
from typing import Optional, Sequence

from .adapter import NosanaBackend
from .bridge import NosanaBridge, bridge_config_from_env
from .budget import BudgetLedger, budget_from_env, default_ledger_path, default_usage_dir
from .cli_dispatch import CliNosanaDispatcher
from .config import NosanaConfig, config_from_env
from .demo import format_report, run_demo
from .errors import NosanaError
from .jobdef import build_job_definition, dumps
from .launcher import LaunchRequest, launch
from .leaderboard import export_leaderboard
from .presets import list_presets, load_preset
from .schema import validate_job_definition
from .status import CliJobClient, parse_job_logs, receipt_from_parsed


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="nosana",
        description="SCDO Nosana GPU worker backend (dry-run by default)",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    demo = sub.add_parser("demo", help="dry-run TRAIN then independent VERIFY")
    demo.add_argument("--json", action="store_true", help="print the report as JSON")
    demo.add_argument(
        "--track",
        action="append",
        default=None,
        help="limit the demo to one track (repeatable); default is every registered track",
    )

    build = sub.add_parser("build", help="write a Nosana job definition")
    build.add_argument("--track", required=True)
    build.add_argument("--kind", required=True, choices=["TRAIN", "VERIFY"])
    build.add_argument("--seed", type=int, required=True)
    build.add_argument("--fixed-steps", type=int, required=True)
    build.add_argument("--dataset-hash", required=True)
    build.add_argument("--diff", default="")
    build.add_argument("--diff-file")
    build.add_argument("--job-id", type=int, default=0)
    build.add_argument("--campaign-id", type=int, default=0)
    build.add_argument("--timeout", type=int, help="job timeout in seconds")
    build.add_argument("--expose", type=int)
    build.add_argument("--hf-repo")
    build.add_argument("--image")
    build.add_argument("-o", "--output", help="write JSON here instead of stdout")

    validate = sub.add_parser("validate", help="check a job definition file")
    validate.add_argument("--file", required=True)

    post = sub.add_parser("post", help="post a job definition with the Nosana CLI")
    post.add_argument("--file", required=True)

    bridge = sub.add_parser("bridge", help="lease coordinator jobs and run them on Nosana")
    bridge.add_argument("--once", action="store_true", help="lease at most one job then exit")
    bridge.add_argument("--coord-url", help="coordinator base URL (default COORD_URL)")
    bridge.add_argument("--worker-id")
    bridge.add_argument("--operator")
    bridge.add_argument("--campaign-id", type=int)

    status = sub.add_parser("status", help="poll one Nosana job until a terminal state")
    status.add_argument("--job", required=True, help="Nosana job id")
    status.add_argument("--timeout", type=int, default=60, help="walltime deadline in seconds")
    status.add_argument("--poll", type=float, help="poll interval in seconds")

    logs = sub.add_parser("logs", help="collect and parse Nosana job logs")
    logs.add_argument("--job", required=True, help="Nosana job id")
    logs.add_argument("--definition", required=True, help="job definition JSON with results regexes")
    logs.add_argument("--logs-file", help="parse this log file instead of calling the CLI")

    usage = sub.add_parser("usage", help="write nosana-usage-<campaign>.json from the local ledger")
    usage.add_argument("--campaign", type=int, required=True)
    usage.add_argument("--ledger", help="SQLite ledger path")
    usage.add_argument("--out-dir", help="directory for the usage JSON")

    presets = sub.add_parser("presets", help="list or validate versioned track presets")
    presets.add_argument("--name", help="validate one preset instead of listing")

    launch_p = sub.add_parser("launch", help="one-command preset campaign launcher (dry-run by default)")
    launch_p.add_argument("--preset", required=True, help="preset id or path (autoresearch, gpu-bench, kernelbench, openevolve)")
    launch_p.add_argument("--coord-url", help="coordinator base URL (default COORD_URL; otherwise a local loopback coordinator)")
    launch_p.add_argument("--campaign-id", type=int, help="use an existing campaign instead of registering the preset")
    launch_p.add_argument("--campaign-name", help="override the preset campaign name")
    launch_p.add_argument("--no-register", action="store_true", help="do not POST a new campaign")
    launch_p.add_argument("--no-submit", action="store_true", help="do not POST the preset sample job")
    launch_p.add_argument("--local", action="store_true", help="start a temporary loopback coordinator")
    launch_p.add_argument("--market", help="Nosana market slug or address (live dispatch still needs NOSANA_DRY_RUN=0)")
    launch_p.add_argument("--image", help="container image or @sha256 digest pin")
    launch_p.add_argument("--max-jobs", type=int)
    launch_p.add_argument("--max-spend", type=float)
    launch_p.add_argument("--max-concurrent", type=int)
    launch_p.add_argument("--usage-dir")
    launch_p.add_argument("--ledger")
    launch_p.add_argument("--db", help="SQLite path when starting a local coordinator")
    launch_p.add_argument("--json", action="store_true", help="print the launch report as JSON")
    launch_p.add_argument(
        "--dry-run",
        action="store_true",
        help="force dry-run even if NOSANA_DRY_RUN=0 (live posting still requires NOSANA_DRY_RUN=0 without this flag)",
    )

    board = sub.add_parser("leaderboard", help="export public leaderboard JSON, Markdown, and HTML")
    board.add_argument("--campaign", type=int, required=True)
    board.add_argument("--db", help="coordinator SQLite database")
    board.add_argument("--coord-url", help="coordinator base URL")
    board.add_argument("--usage", help="optional nosana-usage-<campaign>.json report")
    board.add_argument("--out-dir", default=".", help="directory for leaderboard.json/.md/.html")
    return parser


def _read_diff(args: argparse.Namespace) -> str:
    if args.diff_file:
        with open(args.diff_file, "r", encoding="utf-8") as handle:
            return handle.read()
    return args.diff


def _cmd_demo(args: argparse.Namespace) -> int:
    report = run_demo(args.track)
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        sys.stdout.write(format_report(report))
    if any(row["verdict"] != "VERIFIED" for row in report["tracks"]):
        return 1
    return 0


def _cmd_build(args: argparse.Namespace, config: NosanaConfig) -> int:
    if args.image:
        config = replace(config, image=args.image)
    if args.expose is not None:
        config = replace(config, expose=args.expose)
    track_config = {}
    if args.hf_repo:
        track_config["hf_repo"] = args.hf_repo
    job = {
        "id": args.job_id,
        "campaign_id": args.campaign_id,
        "kind": args.kind,
        "track": args.track,
        "diff": _read_diff(args),
        "fixed_steps": args.fixed_steps,
        "seed": args.seed,
        "dataset_hash": args.dataset_hash,
        "track_config": track_config,
    }
    if args.timeout is not None:
        job["timeout_seconds"] = args.timeout
    definition = build_job_definition(job, config)
    text = dumps(definition)
    if args.output:
        with open(args.output, "w", encoding="utf-8") as handle:
            handle.write(text)
    else:
        sys.stdout.write(text)
    return 0


def _load(path: str):
    try:
        with open(path, "r", encoding="utf-8") as handle:
            payload = json.load(handle)
    except json.JSONDecodeError as exc:
        raise NosanaError(f"{path} is not JSON: {exc}") from exc
    if not isinstance(payload, dict):
        raise NosanaError(f"{path} must contain a JSON object")
    return payload


def _cmd_validate(args: argparse.Namespace) -> int:
    validate_job_definition(_load(args.file))
    print(f"valid {args.file}")
    return 0


def _cmd_post(args: argparse.Namespace, config: NosanaConfig) -> int:
    definition = _load(args.file)
    result = CliNosanaDispatcher().post(definition, config)
    print(json.dumps({
        "mode": result.mode,
        "state": result.state,
        "nosana_job_id": result.nosana_job_id,
        "definition_sha256": result.definition_sha256,
    }, indent=2))
    return 0


def _cmd_bridge(args: argparse.Namespace, config: NosanaConfig) -> int:
    bridge_cfg = bridge_config_from_env(once=True if args.once else None)
    if args.once:
        bridge_cfg.once = True
    if args.coord_url:
        bridge_cfg.coord_url = args.coord_url.rstrip("/")
    if args.worker_id:
        bridge_cfg.worker_id = args.worker_id
    if args.operator:
        bridge_cfg.operator = args.operator
    if args.campaign_id is not None:
        bridge_cfg.campaign_id = args.campaign_id
    worker = NosanaBridge(config, bridge_cfg)
    try:
        report = worker.run()
    finally:
        worker.close()
    print(json.dumps(report, indent=2, default=str))
    if any(row.get("refused") for row in report["results"]):
        return 3
    if any((row.get("receipt") or {}).get("status") == "failed" for row in report["results"] if row.get("job")):
        return 1
    return 0


def _cmd_status(args: argparse.Namespace, config: NosanaConfig) -> int:
    if config.dry_run:
        raise NosanaError("status polling requires NOSANA_DRY_RUN=0")
    client = CliJobClient(config, poll_seconds=args.poll if args.poll is not None else 5.0)
    status = client.wait(args.job, timeout_seconds=args.timeout, poll_seconds=args.poll)
    print(json.dumps({
        "nosana_job_id": status.nosana_job_id,
        "state": status.state,
        "node_id": status.node_id,
        "dropout": status.dropout,
    }, indent=2))
    return 0 if status.state == "COMPLETED" else 1


def _cmd_logs(args: argparse.Namespace, config: NosanaConfig) -> int:
    definition = _load(args.definition)
    validate_job_definition(definition)
    if args.logs_file:
        with open(args.logs_file, "r", encoding="utf-8") as handle:
            logs = handle.read()
    else:
        if config.dry_run:
            raise NosanaError("fetching logs requires NOSANA_DRY_RUN=0 or --logs-file")
        logs = CliJobClient(config).logs(args.job)
    parsed = parse_job_logs(logs, definition["ops"][0]["results"])
    receipt = receipt_from_parsed(parsed, logs)
    print(json.dumps({"parsed": parsed, "receipt": receipt}, indent=2))
    return 0


def _cmd_presets(args: argparse.Namespace) -> int:
    if args.name:
        preset = load_preset(args.name)
        print(json.dumps({
            "id": preset["id"],
            "version": preset["version"],
            "track": preset["track"],
            "schema": preset["schema"],
            "path": preset["path"],
        }, indent=2))
        return 0
    print(json.dumps({"presets": list_presets()}, indent=2))
    return 0


def _cmd_launch(args: argparse.Namespace) -> int:
    report = launch(LaunchRequest(
        preset=args.preset,
        coord_url=args.coord_url,
        campaign_id=args.campaign_id,
        campaign_name=args.campaign_name,
        register=not args.no_register,
        submit=not args.no_submit,
        local=bool(args.local or not (args.coord_url or os.environ.get("COORD_URL"))),
        market=args.market,
        image=args.image,
        max_jobs=args.max_jobs,
        max_spend=args.max_spend,
        max_concurrent=args.max_concurrent,
        usage_dir=args.usage_dir,
        ledger_path=args.ledger,
        db_path=args.db,
        dry_run=True if args.dry_run else None,
    ))
    if args.json:
        print(json.dumps(report, indent=2, default=str))
    else:
        print(
            f"preset={report['preset']['id']} campaign={report['campaign_id']} "
            f"mode={report['mode']} verdict={report.get('verdict')} "
            f"network_calls={report['network_calls']}"
        )
        if report.get("usage_path"):
            print(f"usage: {report['usage_path']}")
        if report.get("db_path"):
            print(f"db: {report['db_path']}")
    if report.get("refused"):
        return 3
    if report.get("verdict") == "MISMATCH":
        return 1
    return 0


def _cmd_leaderboard(args: argparse.Namespace) -> int:
    result = export_leaderboard(
        campaign_id=args.campaign,
        db_path=args.db,
        coord_url=args.coord_url,
        usage_path=args.usage,
        out_dir=args.out_dir,
        worker_token=os.environ.get("COORD_WORKER_TOKEN"),
        admin_token=os.environ.get("COORD_ADMIN_TOKEN"),
    )
    print(json.dumps({"paths": result["paths"], "entry_count": result["leaderboard"]["entry_count"]}, indent=2))
    return 0


def _cmd_usage(args: argparse.Namespace) -> int:
    ledger_path = args.ledger or default_ledger_path()
    ledger = BudgetLedger(ledger_path)
    try:
        budget = budget_from_env(campaign_id=args.campaign)
        path = ledger.export_usage(args.campaign, budget, args.out_dir or default_usage_dir())
        with open(path, encoding="utf-8") as handle:
            payload = json.load(handle)
    finally:
        ledger.close()
    print(json.dumps({"usage_path": path, "usage": payload}, indent=2))
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = _parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    try:
        if args.command == "demo":
            return _cmd_demo(args)
        if args.command == "usage":
            return _cmd_usage(args)
        if args.command == "presets":
            return _cmd_presets(args)
        if args.command == "launch":
            return _cmd_launch(args)
        if args.command == "leaderboard":
            return _cmd_leaderboard(args)
        config = config_from_env()
        if args.command == "build":
            return _cmd_build(args, config)
        if args.command == "validate":
            return _cmd_validate(args)
        if args.command == "post":
            return _cmd_post(args, config)
        if args.command == "bridge":
            return _cmd_bridge(args, config)
        if args.command == "status":
            return _cmd_status(args, config)
        if args.command == "logs":
            return _cmd_logs(args, config)
    except NosanaError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    parser.error(f"unknown command {args.command}")
    return 2


def backend_from_env() -> NosanaBackend:
    """Helper for callers that already hold a leased coordinator job."""
    return NosanaBackend(config_from_env())
