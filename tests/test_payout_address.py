"""Worker payout_address registration, migration, and payout calldata dry-run."""
from __future__ import annotations

import json
import os
import random
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "coordinator"))
sys.path.insert(0, os.path.join(ROOT, "tools"))

import app as coord  # noqa: E402
from pool import parse_payout_address, PoolError  # noqa: E402
import record_pool_snapshot as snap  # noqa: E402
import prepare_pool_payout as payout  # noqa: E402

SNAPSHOT_CLI = os.path.join(ROOT, "tools", "record_pool_snapshot.py")
PAYOUT_CLI = os.path.join(ROOT, "tools", "prepare_pool_payout.py")
PAYOUT = "0x302a51f26b9844ff8053aec4eff9ba219e7f0ee3"


def call(base, method, path, body=None):
    data = json.dumps(body).encode() if body is not None else None
    headers = {"Content-Type": "application/json"}
    req = urllib.request.Request(base + path, data=data, method=method, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            return resp.status, json.loads(resp.read())
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read())


def run_cli(cli, args):
    return subprocess.run(
        [sys.executable, cli, *args],
        cwd=ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=20,
    )


class PayoutAddressValidationTests(unittest.TestCase):
    def test_normalize_and_reject_malformed(self):
        self.assertEqual(
            parse_payout_address("  0x302A51F26b9844fF8053AEC4Eff9bA219e7F0ee3  "),
            PAYOUT,
        )
        self.assertIsNone(parse_payout_address(None))
        self.assertIsNone(parse_payout_address(""))
        for bad in (
            "wallet.json",
            "0xabc",
            "302A51F26b9844fF8053AEC4Eff9bA219e7F0ee3",
            "0x302A51F26b9844fF8053AEC4Eff9bA219e7F0ee3ff",
            "0xZZZA51F26b9844fF8053AEC4Eff9bA219e7F0ee3",
            123,
        ):
            with self.assertRaises(PoolError):
                parse_payout_address(bad)


class PayoutAddressCoordinatorTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.db_path = os.path.join(self.tmp, "t.sqlite3")
        store = coord.Store(self.db_path, rng=random.Random(1))
        self.httpd = coord.serve("127.0.0.1", 0, None, store=store)
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"

    def tearDown(self):
        self.httpd.shutdown()
        self.httpd.server_close()
        self.httpd.store.close()
        shutil.rmtree(self.tmp)

    def _campaign_with_credit(self, payout_address=None):
        body = {
            "worker_id": "asus-3060",
            "operator": "ying",
            "gpu_name": "NVIDIA GeForce RTX 3060",
            "tracks": ["autoresearch"],
        }
        if payout_address is not None:
            body["payout_address"] = payout_address
        st, registered = call(self.base, "POST", "/api/v1/workers/register", body)
        self.assertEqual(st, 200, registered)
        _, camp = call(
            self.base,
            "POST",
            "/api/v1/campaigns",
            {
                "name": "payout",
                "fixed_steps": 10,
                "dataset_hash": "ds",
                "baseline_val_bpb": 0.9,
                "audit_rate": 0.0,
            },
        )
        _, job = call(self.base, "POST", "/api/v1/jobs", {"campaign_id": camp["id"], "diff": ""})
        call(self.base, "POST", "/api/v1/workers/lease", {"worker_id": "asus-3060", "operator": "ying"})
        receipt = {
            "val_bpb": 0.95,
            "steps_completed": 10,
            "status": "ok",
            "diff_sha256": __import__("hashlib").sha256(b"").hexdigest(),
        }
        _, result = call(
            self.base,
            "POST",
            f"/api/v1/jobs/{job['id']}/result",
            {"worker_id": "asus-3060", "receipt": receipt},
        )
        self.assertEqual(result["status"], "ACCEPTED", result)
        return camp["id"], registered

    def test_register_optional_payout_and_reject_malformed(self):
        st, body = call(
            self.base,
            "POST",
            "/api/v1/workers/register",
            {"worker_id": "gpu-a", "payout_address": "0x302A51F26b9844fF8053AEC4Eff9bA219e7F0ee3"},
        )
        self.assertEqual(st, 200, body)
        self.assertEqual(body["payout_address"], PAYOUT)

        st, omitted = call(self.base, "POST", "/api/v1/workers/register", {"worker_id": "gpu-b"})
        self.assertEqual(st, 200, omitted)
        self.assertIsNone(omitted["payout_address"])

        st, empty = call(
            self.base,
            "POST",
            "/api/v1/workers/register",
            {"worker_id": "gpu-c", "payout_address": ""},
        )
        self.assertEqual(st, 200, empty)
        self.assertIsNone(empty["payout_address"])

        st, bad = call(
            self.base,
            "POST",
            "/api/v1/workers/register",
            {"worker_id": "gpu-d", "payout_address": "not-an-address"},
        )
        self.assertEqual(st, 400, bad)

    def test_contributions_include_payout_and_feed_snapshot_cli(self):
        cid, _ = self._campaign_with_credit("0x302A51F26b9844fF8053AEC4Eff9bA219e7F0ee3")
        st, contrib = call(self.base, "GET", f"/api/v1/contributions/{cid}")
        self.assertEqual(st, 200, contrib)
        self.assertEqual(contrib["entries"][0]["payout_address"], PAYOUT)
        self.assertEqual(contrib["summary"]["workers"][0]["payout_address"], PAYOUT)

        ledger_path = os.path.join(self.tmp, "ledger.json")
        with open(ledger_path, "w", encoding="utf-8") as fh:
            json.dump(contrib, fh)

        extracted = snap.extract_ledger(contrib, campaign_id=cid)
        digest = snap.ledger_hash(extracted)
        self.assertNotIn("payout_address", extracted["summary"]["workers"][0])
        again = snap.extract_ledger(
            {k: v for k, v in contrib.items() if k != "entries"} | {
                "entries": [{kk: vv for kk, vv in contrib["entries"][0].items() if kk != "payout_address"}],
                "campaign_id": cid,
                "summary": {
                    "totals": contrib["summary"]["totals"],
                    "workers": [
                        {kk: vv for kk, vv in contrib["summary"]["workers"][0].items() if kk != "payout_address"}
                    ],
                },
            },
            campaign_id=cid,
        )
        self.assertEqual(snap.ledger_hash(again), digest)

        proc = run_cli(
            SNAPSHOT_CLI,
            ["--campaign-id", str(cid), "--ledger", ledger_path, "--record-credits", "--json"],
        )
        self.assertEqual(proc.returncode, 0, proc.stderr + proc.stdout)
        plan = json.loads(proc.stdout)
        self.assertEqual(plan["mode"], "dry-run")
        self.assertFalse(plan["broadcast"])
        self.assertEqual(plan["recordCredits"]["payouts"], [PAYOUT])
        self.assertEqual(plan["recordCredits"]["units"], [10])
        self.assertNotIn("private", proc.stdout.lower())

        proc = run_cli(
            PAYOUT_CLI,
            [
                "--campaign-id",
                str(cid),
                "--snapshot-index",
                "0",
                "--ledger",
                ledger_path,
                "--json",
            ],
        )
        self.assertEqual(proc.returncode, 0, proc.stderr + proc.stdout)
        payout_plan = json.loads(proc.stdout)
        self.assertEqual(payout_plan["mode"], "dry-run")
        self.assertFalse(payout_plan["broadcast"])
        self.assertTrue(payout_plan["finalizePool"]["calldata"].startswith("0x0854d320"))
        self.assertTrue(payout_plan["claim"]["calldata"].startswith("0x379607f5"))
        self.assertEqual(payout_plan["workers"][0]["payout"], PAYOUT)
        self.assertNotIn("private", proc.stdout.lower())

    def test_legacy_db_without_payout_column_migrates(self):
        self.httpd.shutdown()
        self.httpd.server_close()
        self.httpd.store.close()

        legacy = os.path.join(self.tmp, "legacy.sqlite3")
        db = sqlite3.connect(legacy)
        db.executescript(
            """
            CREATE TABLE campaigns (
              id INTEGER PRIMARY KEY AUTOINCREMENT,
              name TEXT NOT NULL,
              baseline_hash TEXT,
              baseline_val_bpb REAL,
              target_val_bpb REAL,
              fixed_steps INTEGER NOT NULL,
              seed INTEGER NOT NULL,
              dataset_hash TEXT NOT NULL,
              audit_rate REAL NOT NULL,
              eps REAL NOT NULL,
              created_at REAL NOT NULL
            );
            CREATE TABLE workers (
              worker_id TEXT PRIMARY KEY,
              operator TEXT,
              gpu_name TEXT,
              last_seen REAL
            );
            CREATE TABLE jobs (
              id INTEGER PRIMARY KEY AUTOINCREMENT,
              campaign_id INTEGER NOT NULL,
              kind TEXT NOT NULL,
              diff TEXT NOT NULL,
              diff_sha256 TEXT NOT NULL,
              fixed_steps INTEGER NOT NULL,
              seed INTEGER NOT NULL,
              dataset_hash TEXT NOT NULL,
              status TEXT NOT NULL,
              submitter TEXT,
              leased_by TEXT,
              lease_expires REAL,
              verify_of INTEGER,
              created_at REAL NOT NULL
            );
            CREATE TABLE submissions (
              id INTEGER PRIMARY KEY AUTOINCREMENT,
              job_id INTEGER NOT NULL,
              campaign_id INTEGER NOT NULL,
              worker_id TEXT NOT NULL,
              val_bpb REAL NOT NULL,
              steps_completed INTEGER,
              diff_sha256 TEXT NOT NULL,
              receipt_json TEXT NOT NULL,
              receipt_sha256 TEXT NOT NULL,
              status TEXT NOT NULL,
              verify_reason TEXT,
              verify_job_id INTEGER,
              verify_val_bpb REAL,
              verify_worker_id TEXT,
              created_at REAL NOT NULL
            );
            INSERT INTO workers(worker_id, operator, gpu_name, last_seen)
            VALUES('legacy-gpu', 'ying', 'RTX 3060', 1.0);
            """
        )
        db.commit()
        db.close()

        store = coord.Store(legacy, rng=random.Random(1))
        try:
            cols = {r[1] for r in store.db.execute("PRAGMA table_info(workers)").fetchall()}
            self.assertIn("payout_address", cols)
            row = store.db.execute(
                "SELECT worker_id, payout_address FROM workers WHERE worker_id='legacy-gpu'"
            ).fetchone()
            self.assertEqual(row["worker_id"], "legacy-gpu")
            self.assertIsNone(row["payout_address"])
            registered = store.register_worker({"worker_id": "legacy-gpu", "operator": "ying"})
            self.assertIsNone(registered["payout_address"])
            updated = store.register_worker(
                {
                    "worker_id": "legacy-gpu",
                    "payout_address": "0x302A51F26b9844fF8053AEC4Eff9bA219e7F0ee3",
                }
            )
            self.assertEqual(updated["payout_address"], PAYOUT)
        finally:
            store.close()


class PayoutCliSafetyTests(unittest.TestCase):
    def test_cli_refuses_broadcast_and_missing_payout(self):
        ledger = os.path.join(ROOT, "tests", "fixtures", "pool_ledger_campaign1.json")
        proc = run_cli(
            PAYOUT_CLI,
            ["--campaign-id", "1", "--snapshot-index", "0", "--ledger", ledger, "--json"],
        )
        self.assertEqual(proc.returncode, 2, proc.stderr + proc.stdout)
        self.assertIn("payout_address", proc.stderr)

        proc = run_cli(
            PAYOUT_CLI,
            [
                "--campaign-id",
                "1",
                "--snapshot-index",
                "0",
                "--ledger",
                ledger,
                "--pool",
                os.path.join(ROOT, "tests", "fixtures", "pool_payouts_campaign1.json"),
                "--broadcast",
            ],
        )
        self.assertEqual(proc.returncode, 2)
        self.assertIn("dry-run only", proc.stderr)

        proc = run_cli(
            PAYOUT_CLI,
            ["--campaign-id", "1", "--snapshot-index", "0", "--ledger", "/etc/hosts", "--json"],
        )
        self.assertEqual(proc.returncode, 2)
        self.assertIn("must stay under", proc.stderr)

    def test_encode_finalize_matches_selector(self):
        data = payout.encode_finalize_pool(1, 0, [PAYOUT], [50])
        self.assertTrue(data.startswith("0x0854d320"))
        self.assertEqual(payout.encode_claim(1)[:10], "0x379607f5")


if __name__ == "__main__":
    unittest.main()
