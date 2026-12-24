#!/usr/bin/env python3
"""Local distributed GPU sharing demo.

Starts the real coordinator in-process, registers three simulated GPU owners,
leases TRAIN/VERIFY jobs across machines, records contribution credits, and
prints a simulated SCDO settlement report.

No GPU, no Docker, no chain RPC, no wallet, no spend.

    python3 examples/gpu_pool_demo.py
    python3 examples/gpu_pool_demo.py --json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import sys
import tempfile
import threading
import urllib.error
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "coordinator"))

import app as coord  # noqa: E402

FIXED_STEPS = 32
BASELINE = 0.997900
IMPROVE_DIFF = "--- a/train.py\n+++ b/train.py\n@@ -1 +1 @@\n-DEPTH = 8\n+DEPTH = 10\n"
CHEAT_DIFF = "--- a/train.py\n+++ b/train.py\n@@ -1 +1 @@\n-DEPTH = 8\n+DEPTH = 12\n"

WORKERS = (
    {
        "worker_id": "asus-3060",
        "operator": "ying",
        "gpu_name": "NVIDIA GeForce RTX 3060",
        "vram_gb": 12,
        "tracks": ["autoresearch"],
        "payout_address": "0x1111111111111111111111111111111111111111",
    },
    {
        "worker_id": "cloud-4090",
        "operator": "alice",
        "gpu_name": "NVIDIA GeForce RTX 4090",
        "vram_gb": 24,
        "tracks": ["autoresearch"],
        "payout_address": "0x2222222222222222222222222222222222222222",
    },
    {
        "worker_id": "lab-3080",
        "operator": "bob",
        "gpu_name": "NVIDIA GeForce RTX 3080",
        "vram_gb": 10,
        "tracks": ["autoresearch"],
        "payout_address": "0x3333333333333333333333333333333333333333",
    },
)


def call(base, method, path, body=None):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(
        base + path,
        data=data,
        method=method,
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            return resp.status, json.loads(resp.read())
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read())


def receipt(val, diff, gpu_name):
    return {
        "val_bpb": val,
        "metric_value": val,
        "steps_completed": FIXED_STEPS,
        "status": "ok",
        "diff_sha256": hashlib.sha256(diff.encode()).hexdigest(),
        "gpu_name": gpu_name,
        "dry_run": True,
        "hardware_verified": False,
    }


def lease(base, worker):
    _, body = call(
        base,
        "POST",
        "/api/v1/workers/lease",
        {
            "worker_id": worker["worker_id"],
            "operator": worker["operator"],
            "gpu_name": worker["gpu_name"],
            "tracks": worker["tracks"],
        },
    )
    return body.get("job")


def submit(base, job, worker, val, diff):
    _, body = call(
        base,
        "POST",
        f"/api/v1/jobs/{job['id']}/result",
        {"worker_id": worker["worker_id"], "receipt": receipt(val, diff, worker["gpu_name"])},
    )
    return body


def run_demo():
    tmp = tempfile.mkdtemp(prefix="scdo-gpu-pool-")
    store = coord.Store(os.path.join(tmp, "pool.sqlite3"), rng=random.Random(1))
    httpd = coord.serve("127.0.0.1", 0, None, store=store)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{httpd.server_address[1]}"
    report = {"coord_url": base, "steps": []}
    try:
        registered = []
        for worker in WORKERS:
            status, body = call(base, "POST", "/api/v1/workers/register", worker)
            if status != 200:
                raise RuntimeError(f"register failed: {body}")
            registered.append(body)
        report["registered"] = registered

        status, campaign = call(
            base,
            "POST",
            "/api/v1/campaigns",
            {
                "name": "gpu-share-demo",
                "fixed_steps": FIXED_STEPS,
                "seed": 42,
                "dataset_hash": "ds-demo",
                "baseline_val_bpb": BASELINE,
                "audit_rate": 0.0,
                "eps": 0.002,
            },
        )
        if status != 201:
            raise RuntimeError(f"campaign failed: {campaign}")
        cid = campaign["id"]
        report["campaign"] = campaign

        by_id = {w["worker_id"]: w for w in WORKERS}

        # 1. Baseline on the slow consumer card. Same step budget as every other GPU.
        _, job = call(base, "POST", "/api/v1/jobs", {"campaign_id": cid, "diff": "", "submitter": "demo"})
        leased = lease(base, by_id["asus-3060"])
        if not leased or leased["id"] != job["id"]:
            raise RuntimeError(f"baseline lease mismatch: {leased}")
        baseline_result = submit(base, leased, by_id["asus-3060"], BASELINE, "")
        report["steps"].append({"name": "baseline_train", "worker": "asus-3060", "result": baseline_result})

        # 2. Improvement on a faster card. VERIFY must land on a different operator.
        _, job = call(base, "POST", "/api/v1/jobs", {"campaign_id": cid, "diff": IMPROVE_DIFF, "submitter": "demo"})
        leased = lease(base, by_id["cloud-4090"])
        improve_result = submit(base, leased, by_id["cloud-4090"], 0.990100, IMPROVE_DIFF)
        report["steps"].append({"name": "sota_train", "worker": "cloud-4090", "result": improve_result})

        blocked = lease(base, by_id["cloud-4090"])
        report["steps"].append({"name": "same_operator_verify_blocked", "job": blocked})
        verify_job = lease(base, by_id["asus-3060"])
        if not verify_job or verify_job["kind"] != "VERIFY":
            raise RuntimeError(f"expected independent VERIFY, got {verify_job}")
        verify_result = submit(base, verify_job, by_id["asus-3060"], 0.990400, IMPROVE_DIFF)
        report["steps"].append({"name": "sota_verify", "worker": "asus-3060", "result": verify_result})

        # 3. Inflated claim. Independent VERIFY disagrees; trainer credits are voided.
        _, job = call(base, "POST", "/api/v1/jobs", {"campaign_id": cid, "diff": CHEAT_DIFF, "submitter": "demo"})
        leased = lease(base, by_id["lab-3080"])
        cheat_result = submit(base, leased, by_id["lab-3080"], 0.900000, CHEAT_DIFF)
        report["steps"].append({"name": "cheat_train", "worker": "lab-3080", "result": cheat_result})
        verify_job = lease(base, by_id["cloud-4090"])
        if not verify_job or verify_job["kind"] != "VERIFY":
            raise RuntimeError(f"expected cheat VERIFY, got {verify_job}")
        mismatch = submit(base, verify_job, by_id["cloud-4090"], 0.996000, CHEAT_DIFF)
        report["steps"].append({"name": "cheat_verify", "worker": "cloud-4090", "result": mismatch})

        _, pool = call(base, "GET", f"/api/v1/pool/{cid}")
        _, leaderboard = call(base, "GET", f"/api/v1/leaderboard/{cid}")
        _, contributions = call(base, "GET", f"/api/v1/contributions/{cid}")
        _, settlement = call(base, "GET", f"/api/v1/settlement/{cid}")
        report.update(
            pool=pool,
            leaderboard=leaderboard,
            contributions=contributions,
            settlement=settlement,
        )
        return report
    finally:
        httpd.shutdown()
        httpd.server_close()
        store.close()


def print_human(report):
    print("SCDO distributed GPU sharing demo (simulated workers, no chain)")
    print(f"campaign: {report['campaign']['name']}  fixed_steps={report['campaign']['fixed_steps']}")
    print("registered GPUs:")
    for worker in report["registered"]:
        print(
            f"  {worker['worker_id']:12} operator={worker['operator']:6} "
            f"{worker['gpu_name']}  {worker['vram_gb']} GB"
        )
    print("rounds:")
    for step in report["steps"]:
        result = step.get("result") or {}
        status = result.get("status") or ("blocked" if step.get("job") is None else "leased")
        worker = step.get("worker") or "-"
        print(f"  {step['name']:28} worker={worker:12} status={status}")
    print("leaderboard:")
    for entry in report["leaderboard"]["entries"]:
        print(
            f"  submission {entry['submission_id']} {entry['status']:10} "
            f"val_bpb={entry['val_bpb']:.6f} worker={entry['worker_id']}"
        )
    print("contribution credits (1 credit = 1 fixed step):")
    for worker in report["contributions"]["summary"]["workers"]:
        print(
            f"  {worker['worker_id']:12} credited={worker['credited_units']:3} "
            f"void={worker['void_units']:3} pending={worker['pending_units']:3} "
            f"train={worker['train_jobs']} verify={worker['verify_jobs']}"
        )
    settlement = report["settlement"]
    print(
        f"settlement: mode={settlement['mode']} broadcast={settlement['broadcast']} "
        f"chain_id={settlement['chain_id']} contract={settlement['contract']['address']}"
    )
    winner = settlement.get("best_verified") or {}
    if winner:
        print(
            f"  research bounty winner: submission {winner['submission_id']} "
            f"worker={winner['worker_id']} val_bpb_scaled={winner['val_bpb_scaled']}"
        )
    print(f"  {settlement['disclaimer']}")


def main():
    parser = argparse.ArgumentParser(description="Local SCDO GPU sharing demo")
    parser.add_argument("--json", action="store_true", help="print the full report as JSON")
    args = parser.parse_args()
    report = run_demo()
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print_human(report)
    settlement = report["settlement"]
    if settlement.get("broadcast") or settlement.get("mode") != "simulated":
        return 1
    statuses = {step["name"]: (step.get("result") or {}).get("status") for step in report["steps"]}
    if statuses.get("sota_verify") != "VERIFIED" or statuses.get("cheat_verify") != "MISMATCH":
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
