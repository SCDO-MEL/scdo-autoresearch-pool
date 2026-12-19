"""Command-line hook for build, validate, dry-run demo, and live post.

    python3 examples/nebius_dry_run_demo.py
    PYTHONPATH=worker python3 -m nebius demo
    PYTHONPATH=worker python3 -m nebius build --track kernelbench --kind TRAIN ...
    NEBIUS_DRY_RUN=0 PYTHONPATH=worker python3 -m nebius post --file job.json
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from typing import Optional, Sequence

from .adapter import NebiusBackend
from .cli_dispatch import CliNebiusDispatcher
from .config import NebiusConfig, config_from_env
from .demo import format_report, run_demo
from .errors import NebiusError
from .jobdef import build_job_spec, dumps
from .schema import validate_job_spec


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="nebius",
        description="SCDO Nebius AI Cloud GPU worker backend (dry-run by default)",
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

    build = sub.add_parser("build", help="write a Nebius job spec")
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
    build.add_argument("--image")
    build.add_argument("-o", "--output", help="write JSON here instead of stdout")

    validate = sub.add_parser("validate", help="check a job spec file")
    validate.add_argument("--file", required=True)

    post = sub.add_parser("post", help="create a Serverless AI job with the Nebius CLI")
    post.add_argument("--file", required=True)
    post.add_argument("--wait", action="store_true", help="poll logs for SCDO_RECEIPT")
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


def _cmd_build(args: argparse.Namespace, config: NebiusConfig) -> int:
    if args.image:
        config = replace(config, image=args.image)
    job = {
        "id": args.job_id,
        "campaign_id": args.campaign_id,
        "kind": args.kind,
        "track": args.track,
        "diff": _read_diff(args),
        "fixed_steps": args.fixed_steps,
        "seed": args.seed,
        "dataset_hash": args.dataset_hash,
        "track_config": {},
    }
    if args.timeout is not None:
        job["timeout_seconds"] = args.timeout
    spec = build_job_spec(job, config)
    text = dumps(spec)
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
        raise NebiusError(f"{path} is not JSON: {exc}") from exc
    if not isinstance(payload, dict):
        raise NebiusError(f"{path} must contain a JSON object")
    return payload


def _cmd_validate(args: argparse.Namespace) -> int:
    validate_job_spec(_load(args.file))
    print(f"valid {args.file}")
    return 0


def _cmd_post(args: argparse.Namespace, config: NebiusConfig) -> int:
    spec = _load(args.file)
    result = CliNebiusDispatcher().post(spec, config, wait=bool(args.wait))
    payload = {
        "mode": result.mode,
        "state": result.state,
        "nebius_job_id": result.nebius_job_id,
        "spec_sha256": result.spec_sha256,
    }
    if result.receipt is not None:
        payload["receipt"] = result.receipt
    print(json.dumps(payload, indent=2))
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = _parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    try:
        if args.command == "demo":
            return _cmd_demo(args)
        config = config_from_env()
        if args.command == "build":
            return _cmd_build(args, config)
        if args.command == "validate":
            return _cmd_validate(args)
        if args.command == "post":
            return _cmd_post(args, config)
    except NebiusError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    parser.error(f"unknown command {args.command}")
    return 2


def backend_from_env() -> NebiusBackend:
    """Helper for callers that already hold a leased coordinator job."""
    return NebiusBackend(config_from_env())
