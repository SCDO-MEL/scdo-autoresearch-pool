#!/usr/bin/env python3
"""Lightweight eval-bounty worker with a local deterministic demo rubric.

Lists open tasks from the coordinator, runs a CPU-only rubric, and submits
VALID results. ``--demo`` never needs a GPU.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Dict, Optional, Tuple

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "coordinator"))

from eval_bounty import canonical_eval_hash  # noqa: E402


def validate_coord_url(base: str, path: str) -> str:
    parsed = urllib.parse.urlparse(base)
    if parsed.scheme not in ("http", "https"):
        raise RuntimeError("coord URL must be http or https")
    if parsed.username or parsed.password:
        raise RuntimeError("coord URL must not contain credentials")
    if not parsed.hostname:
        raise RuntimeError("coord URL missing host")
    if path.startswith("//") or "://" in path:
        raise RuntimeError("refusing absolute API path")
    return urllib.parse.urljoin(base.rstrip("/") + "/", path.lstrip("/"))


def demo_rubric(manifest: Any, rubric_kind: str, worker_id: str = "local") -> Dict[str, Any]:
    """Deterministic CPU rubric used by ``--demo`` and unit tests."""
    digest = canonical_eval_hash({"manifest": manifest, "rubric": "demo-v1"})
    score = int(digest[:8], 16) / float(0xFFFFFFFF)
    evidence = canonical_eval_hash(
        {"digest": digest, "score": score, "kind": rubric_kind, "worker_id": worker_id}
    )
    return {
        "result_status": "VALID",
        "result_hash": digest,
        "score": score,
        "metrics": {"demo": True, "rubric": "demo-v1"},
        "evidence_sha256": evidence,
    }


def request_json(
    base: str,
    method: str,
    path: str,
    *,
    body: Optional[Dict[str, Any]] = None,
    token: Optional[str] = None,
    timeout: float = 30.0,
) -> Tuple[int, Any]:
    url = validate_coord_url(base, path)
    payload = None if body is None else json.dumps(body).encode("utf-8")
    headers = {"Accept": "application/json"}
    if payload is not None:
        headers["Content-Type"] = "application/json"
    if token:
        headers["Authorization"] = "Bearer " + token
    req = urllib.request.Request(url, data=payload, method=method, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:  # nosec B310
            raw = resp.read()
            return int(resp.status), json.loads(raw.decode("utf-8") or "{}")
    except urllib.error.HTTPError as exc:
        raw = exc.read()
        try:
            parsed = json.loads(raw.decode("utf-8") or "{}")
        except json.JSONDecodeError:
            parsed = {"error": raw.decode("utf-8", "replace")}
        return int(exc.code), parsed


def lease_and_submit(
    coord_url: str,
    worker_id: str,
    operator: str,
    token: Optional[str],
) -> Dict[str, Any]:
    query = urllib.parse.urlencode({"worker_id": worker_id})
    status, listing = request_json(
        coord_url, "GET", "/api/v1/eval/tasks?" + query, token=token
    )
    if status != 200:
        raise RuntimeError(f"list tasks failed: HTTP {status} {listing}")
    tasks = listing.get("tasks") or []
    if not tasks:
        return {"leased": None, "submitted": None}
    task = tasks[0]
    result = demo_rubric(
        task.get("manifest"), task.get("rubric_kind") or "exact_hash", worker_id
    )
    body = {
        "task_id": task["task_id"],
        "worker_id": worker_id,
        "operator": operator,
        "manifest_sha256": task["manifest_sha256"],
        **result,
    }
    submit_status, submitted = request_json(
        coord_url, "POST", "/api/v1/eval/submit", body=body, token=token
    )
    if submit_status != 200:
        raise RuntimeError(f"submit failed: HTTP {submit_status} {submitted}")
    return {"leased": task, "submitted": submitted}


def parse_args(argv: Optional[list] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="SCDO eval-bounty worker")
    parser.add_argument("--coord-url", default=os.environ.get("COORD_URL", "http://127.0.0.1:8787"))
    parser.add_argument("--worker-id", default=os.environ.get("WORKER_ID", "eval-worker"))
    parser.add_argument("--operator", default=os.environ.get("WORKER_OPERATOR", ""))
    parser.add_argument("--token", default=os.environ.get("COORD_WORKER_TOKEN", ""))
    parser.add_argument("--demo", action="store_true", help="run the local deterministic rubric")
    parser.add_argument(
        "--local-rubric",
        action="store_true",
        help="print the demo rubric for a sample manifest and exit",
    )
    return parser.parse_args(argv)


def main(argv: Optional[list] = None) -> int:
    args = parse_args(argv)
    if args.local_rubric:
        sample = {"task": "demo", "seed": 42}
        print(json.dumps(demo_rubric(sample, "exact_hash", args.worker_id), sort_keys=True))
        return 0
    operator = args.operator or args.worker_id
    token = args.token or None
    try:
        result = lease_and_submit(args.coord_url, args.worker_id, operator, token)
    except (RuntimeError, urllib.error.URLError, TimeoutError) as exc:
        print(f"eval worker error: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(result, sort_keys=True, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
