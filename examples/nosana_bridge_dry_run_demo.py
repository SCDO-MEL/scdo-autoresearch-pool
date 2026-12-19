#!/usr/bin/env python3
"""Offline coordinator ↔ Nosana bridge demo.

Spins up the real coordinator in-process on a temporary SQLite DB and shows:
TRAIN → independent VERIFY → VERIFIED across tracks, an inflated-claim
MISMATCH, a timeout/retry path, and a budget-cap refusal.

No Nosana network, no NOS, no live CLI.

    python3 examples/nosana_bridge_dry_run_demo.py
    python3 examples/nosana_bridge_dry_run_demo.py --json
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import tempfile
import threading
from typing import Any, Dict, List

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_ROOT, "coordinator"))
sys.path.insert(0, os.path.join(_ROOT, "worker"))

import app as coord  # noqa: E402
from nosana.bridge import BridgeConfig, NosanaBridge  # noqa: E402
from nosana.budget import BudgetLedger  # noqa: E402
from nosana.config import NosanaConfig  # noqa: E402
from nosana.errors import NosanaError  # noqa: E402
from nosana.jobdef import build_job_definition  # noqa: E402
from nosana.mock import MockNosanaMarket  # noqa: E402
from nosana.status import parse_job_logs, receipt_from_parsed  # noqa: E402
from tracks import ALL_TRACKS  # noqa: E402

_DIFFS = {
    "autoresearch": "--- a/train.py\n+++ b/train.py\n@@ -1 +1 @@\n-old\n+new\n",
    "autoresearch-mlx": "--- a/train.py\n+++ b/train.py\n@@ -1 +1 @@\n-old\n+mlx\n",
    "kernelbench": "def kernel(x):\n    return [v * v for v in x]\n",
    "openevolve": "def solve(n):\n    return n * (n - 1) // 2\n",
}
_BASELINE = {
    "autoresearch": 0.9979,
    "autoresearch-mlx": 0.9979,
    "kernelbench": 0.0,
    "openevolve": 0.0,
}


def _campaign_body(track: str, name: str) -> Dict[str, Any]:
    steps = 32 if track.startswith("autoresearch") else 1
    return {
        "name": name,
        "track": track,
        "fixed_steps": steps,
        "seed": 42,
        "dataset_hash": f"ds-{track}",
        "baseline_val_bpb": _BASELINE[track],
        "audit_rate": 0.0,
        "eps": 1e-6,
    }


def _bridge(base: str, ledger: BudgetLedger, usage_dir: str, worker_id: str, operator: str, campaign_id: int, **kwargs) -> NosanaBridge:
    cfg = BridgeConfig(
        coord_url=base,
        worker_id=worker_id,
        operator=operator,
        tracks=list(ALL_TRACKS),
        once=True,
        poll_seconds=0.0,
        usage_dir=usage_dir,
        ledger_path=ledger.path,
        campaign_id=campaign_id,
        independence_retries=2,
    )
    return NosanaBridge(
        NosanaConfig(dry_run=True),
        cfg,
        ledger=ledger,
        **kwargs,
    )


def _http_json(base: str, method: str, path: str, body=None):
    import urllib.request
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(
        base + path, data=data, method=method,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=10) as response:
        return json.loads(response.read().decode())


def run_demo() -> Dict[str, Any]:
    tmp = tempfile.mkdtemp(prefix="scdo-nosana-bridge-")
    db = os.path.join(tmp, "coord.sqlite3")
    ledger_path = os.path.join(tmp, "ledger.sqlite3")
    usage_dir = os.path.join(tmp, "usage")
    os.makedirs(usage_dir, exist_ok=True)
    store = coord.Store(db, rng=random.Random(0))
    httpd = coord.serve("127.0.0.1", 0, None, store=store)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{httpd.server_address[1]}"
    ledger = BudgetLedger(ledger_path)
    report: Dict[str, Any] = {
        "mode": "dry-run",
        "network_calls": 0,
        "tracks": [],
        "mismatch": None,
        "retry": None,
        "budget": None,
    }
    kept_env = {
        key: os.environ.get(key)
        for key in (
            "NOSANA_MAX_JOBS", "NOSANA_MAX_CONCURRENT", "NOSANA_MAX_SPEND",
            "NOSANA_MAX_RETRIES", "NOSANA_DRY_RUN",
        )
    }
    try:
        os.environ["NOSANA_DRY_RUN"] = "1"
        os.environ["NOSANA_MAX_JOBS"] = "100"
        os.environ["NOSANA_MAX_CONCURRENT"] = "4"
        os.environ["NOSANA_MAX_SPEND"] = "100"
        os.environ["NOSANA_MAX_RETRIES"] = "2"

        for track in ALL_TRACKS:
            campaign = store.create_campaign(_campaign_body(track, f"bridge-{track}"))
            store.create_job({"campaign_id": campaign["id"], "diff": _DIFFS[track]})
            train = _bridge(base, ledger, usage_dir, f"{track}-train", f"op-{track}-a", campaign["id"])
            train_out = train.run_once()
            verify = _bridge(base, ledger, usage_dir, f"{track}-verify", f"op-{track}-b", campaign["id"])
            verify_out = verify.run_once()
            board = store.leaderboard(campaign["id"])
            status = board["entries"][0]["status"] if board["entries"] else None
            report["tracks"].append({
                "track": track,
                "campaign_id": campaign["id"],
                "train_status": (train_out.get("coordinator") or {}).get("status"),
                "verify_status": (verify_out.get("coordinator") or {}).get("status"),
                "leaderboard_status": status,
                "train_node": (train_out.get("receipt") or {}).get("node_id"),
                "verify_node": (verify_out.get("receipt") or {}).get("node_id"),
                "independent_host": (verify_out.get("receipt") or {}).get("independent_host"),
                "backend": (train_out.get("receipt") or {}).get("backend"),
                "dry_run": (train_out.get("receipt") or {}).get("dry_run"),
            })
            report["network_calls"] += train.network_calls + verify.network_calls

        mismatch_c = store.create_campaign(_campaign_body("kernelbench", "bridge-mismatch"))
        diff = _DIFFS["kernelbench"]
        job = store.create_job({"campaign_id": mismatch_c["id"], "diff": diff})
        leased = store.lease({
            "worker_id": "claimer",
            "operator": "op-claim",
            "tracks": ["kernelbench"],
            "campaign_id": mismatch_c["id"],
        })
        store.submit_result(leased["job"]["id"], {
            "worker_id": "claimer",
            "receipt": {
                "metric_value": 99.0,
                "val_bpb": 99.0,
                "steps_completed": 1,
                "status": "ok",
                "diff_sha256": job["diff_sha256"],
            },
        })
        verifier = _bridge(base, ledger, usage_dir, "honest-verify", "op-honest", mismatch_c["id"])
        mismatch_out = verifier.run_once()
        report["mismatch"] = {
            "status": (mismatch_out.get("coordinator") or {}).get("status"),
            "verify_metric": (mismatch_out.get("receipt") or {}).get("metric_value"),
            "claimed": 99.0,
        }

        retry_c = store.create_campaign(_campaign_body("openevolve", "bridge-retry"))
        store.create_job({"campaign_id": retry_c["id"], "diff": _DIFFS["openevolve"]})
        calls = {"n": 0}

        def flaky(job, definition, attempt):
            calls["n"] += 1
            if calls["n"] == 1:
                raise NosanaError("timeout waiting for job dry-run-retry")
            node_id = f"retry-node-{attempt}"
            result = MockNosanaMarket(node_id).run(definition)
            parsed = parse_job_logs(result.logs, definition["ops"][0]["results"])
            receipt = receipt_from_parsed(parsed, result.logs)
            receipt["node_id"] = node_id
            return {
                "receipt": receipt,
                "logs": result.logs,
                "nosana_job_id": result.nosana_job_id,
                "definition_sha256": result.definition_sha256,
                "node_id": node_id,
                "state": "COMPLETED",
                "dry_run": True,
                "network": False,
            }

        retry_bridge = _bridge(
            base, ledger, usage_dir, "retry-worker", "op-retry", retry_c["id"],
            executor=flaky, sleeper=lambda _delay: None,
        )
        retry_out = retry_bridge.run_once()
        report["retry"] = {
            "attempts": calls["n"],
            "status": (retry_out.get("receipt") or {}).get("status"),
            "coordinator": (retry_out.get("coordinator") or {}).get("status"),
            "retried": calls["n"] > 1,
        }

        budget_c = store.create_campaign(_campaign_body("kernelbench", "bridge-budget"))
        store.create_job({"campaign_id": budget_c["id"], "diff": _DIFFS["kernelbench"]})
        store.create_job({"campaign_id": budget_c["id"], "diff": _DIFFS["kernelbench"] + "#2\n"})
        os.environ["NOSANA_MAX_JOBS"] = "1"
        first = _bridge(base, ledger, usage_dir, "budget-a", "op-budget-a", budget_c["id"])
        first_out = first.run_once()
        second = _bridge(base, ledger, usage_dir, "budget-b", "op-budget-b", budget_c["id"])
        second_out = second.run_once()
        report["budget"] = {
            "first_status": (first_out.get("receipt") or {}).get("status"),
            "refused": bool(second_out.get("refused")),
            "error": second_out.get("error"),
            "max_jobs": 1,
        }
        usage_path = os.path.join(usage_dir, f"nosana-usage-{budget_c['id']}.json")
        report["budget"]["usage_written"] = os.path.isfile(usage_path)
        _ = build_job_definition  # imported to keep the demo honest about definition build
        return report
    finally:
        for key, value in kept_env.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
        ledger.close()
        httpd.shutdown()
        httpd.server_close()
        store.close()


def format_report(report: Dict[str, Any]) -> str:
    lines = [
        "Nosana coordinator bridge — dry-run TRAIN → VERIFY",
        f"mode: {report['mode']}  network_calls: {report['network_calls']}",
        "",
    ]
    for row in report["tracks"]:
        lines.append(
            f"{row['track']}: {row['leaderboard_status']}"
            f"  train={row['train_status']} verify={row['verify_status']}"
            f"  independent_host={str(row['independent_host']).lower()}"
        )
        lines.append(
            f"  TRAIN node={row['train_node']}  VERIFY node={row['verify_node']}"
            f"  backend={row['backend']} dry_run={str(row['dry_run']).lower()}"
        )
    mismatch = report["mismatch"] or {}
    lines.append("")
    lines.append(
        f"inflated-claim MISMATCH: {mismatch.get('status')} "
        f"(claimed {mismatch.get('claimed')} vs verify {mismatch.get('verify_metric')})"
    )
    retry = report["retry"] or {}
    lines.append(
        f"timeout/retry: attempts={retry.get('attempts')} "
        f"receipt={retry.get('status')} coordinator={retry.get('coordinator')}"
    )
    budget = report["budget"] or {}
    lines.append(
        f"budget-cap refusal: refused={str(budget.get('refused')).lower()} "
        f"error={budget.get('error')}"
    )
    lines.append("")
    lines.append("dry-run complete (no Nosana network, no NOS tokens)")
    return "\n".join(lines) + "\n"


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Nosana bridge dry-run demo")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    report = run_demo()
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        sys.stdout.write(format_report(report))
    ok = (
        report["network_calls"] == 0
        and all(row["leaderboard_status"] == "VERIFIED" for row in report["tracks"])
        and (report["mismatch"] or {}).get("status") == "MISMATCH"
        and (report["retry"] or {}).get("retried")
        and (report["retry"] or {}).get("status") == "ok"
        and (report["budget"] or {}).get("refused")
    )
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
