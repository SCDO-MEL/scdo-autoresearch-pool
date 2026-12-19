"""Multi-track plugin tests for scdo-autoresearch-pool.

Covers:
  * SQLite migration from a pre-multi-track schema
  * Backward-compatible autoresearch campaigns / leases
  * Worker track capability filtering
  * TRAIN -> VERIFY -> VERIFIED and MISMATCH flows for
    autoresearch-mlx, kernelbench (maximize leaderboard), openevolve
    (real local Python evaluator, not mocked)
"""
import hashlib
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
sys.path.insert(0, os.path.join(ROOT, "worker"))

import app as coord  # noqa: E402
from tracks import ALL_TRACKS, get_adapter  # noqa: E402

FIX = os.path.join(ROOT, "tests", "fixtures")
KB_EVAL = os.path.join(FIX, "kernelbench_eval.py")
OE_EVAL = os.path.join(FIX, "openevolve_eval.py")

UPSTREAM_TRAIN_SNIPPET = '''from prepare import MAX_SEQ_LEN, TIME_BUDGET, Tokenizer, make_dataloader, evaluate_bpb
torch.manual_seed(42)
torch.cuda.manual_seed(42)
step = 0
while True:
    progress = min(total_training_time / TIME_BUDGET, 1.0)
    step += 1
    if step > 10 and total_training_time >= TIME_BUDGET:
        break
'''


def call(base, method, path, body=None):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(
        base + path, data=data, method=method, headers={"Content-Type": "application/json"}
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def sha_diff(diff: str) -> str:
    return hashlib.sha256(diff.encode()).hexdigest()


class MigrationAndCompatTests(unittest.TestCase):
    def test_migrate_old_schema_db(self):
        tmp = tempfile.mkdtemp()
        try:
            db = os.path.join(tmp, "old.sqlite3")
            conn = sqlite3.connect(db)
            conn.executescript(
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
                INSERT INTO campaigns(name,baseline_hash,baseline_val_bpb,target_val_bpb,fixed_steps,seed,
                  dataset_hash,audit_rate,eps,created_at)
                  VALUES('legacy',NULL,0.99,NULL,100,42,'ds',0.0,0.002,1.0);
                """
            )
            conn.commit()
            conn.close()

            store = coord.Store(db, rng=random.Random(0))
            row = store.db.execute("SELECT * FROM campaigns WHERE id=1").fetchone()
            self.assertEqual(row["track"], "autoresearch")
            self.assertEqual(row["metric_name"], "val_bpb")
            self.assertEqual(row["metric_direction"], "minimize")
            self.assertEqual(row["track_config"], "{}")

            # New campaign on migrated DB should also work
            c = store.create_campaign({
                "name": "new-kb",
                "track": "kernelbench",
                "fixed_steps": 1,
                "dataset_hash": "kb",
                "baseline_val_bpb": 1.0,
            })
            self.assertEqual(c["track"], "kernelbench")
            self.assertEqual(c["metric_name"], "speedup")
            self.assertEqual(c["metric_direction"], "maximize")
        finally:
            if "store" in locals():
                store.close()
            shutil.rmtree(tmp)

    def test_default_campaign_is_autoresearch(self):
        store = coord.Store(":memory:", rng=random.Random(0))
        c = store.create_campaign({
            "name": "plain", "fixed_steps": 10, "dataset_hash": "d", "baseline_val_bpb": 1.0,
        })
        self.assertEqual(c["track"], "autoresearch")
        self.assertEqual(c["metric_direction"], "minimize")
        self.assertEqual(c["metric_name"], "val_bpb")
        self.assertEqual(c["track_config"], {})


class TrackFilteringTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.store = coord.Store(os.path.join(self.tmp, "t.sqlite3"), rng=random.Random(1))
        self.httpd = coord.serve("127.0.0.1", 0, None, store=self.store)
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"

    def tearDown(self):
        self.httpd.shutdown()
        self.httpd.server_close()
        self.store.close()
        shutil.rmtree(self.tmp)

    def test_mlx_worker_skips_cuda_tracks(self):
        b = self.base
        _, ar = call(b, "POST", "/api/v1/campaigns", {
            "name": "ar", "fixed_steps": 10, "dataset_hash": "d", "baseline_val_bpb": 1.0, "audit_rate": 0,
        })
        _, kb = call(b, "POST", "/api/v1/campaigns", {
            "name": "kb", "track": "kernelbench", "fixed_steps": 1, "dataset_hash": "d",
            "baseline_val_bpb": 1.0, "audit_rate": 0,
        })
        _, mlx = call(b, "POST", "/api/v1/campaigns", {
            "name": "mlx", "track": "autoresearch-mlx", "fixed_steps": 10, "dataset_hash": "d",
            "baseline_val_bpb": 1.0, "audit_rate": 0,
        })
        call(b, "POST", "/api/v1/jobs", {"campaign_id": ar["id"], "diff": ""})
        call(b, "POST", "/api/v1/jobs", {"campaign_id": kb["id"], "diff": "k"})
        call(b, "POST", "/api/v1/jobs", {"campaign_id": mlx["id"], "diff": "m"})

        # Default tracks=["autoresearch"] — only AR job
        _, l = call(b, "POST", "/api/v1/workers/lease", {"worker_id": "legacy-w"})
        self.assertEqual(l["job"]["campaign_id"], ar["id"])
        self.assertEqual(l["job"]["track"], "autoresearch")
        # complete it so queue advances
        # Equals baseline -> ACCEPTED (no VERIFY) so the queue is empty of AR jobs
        call(b, "POST", f"/api/v1/jobs/{l['job']['id']}/result", {
            "worker_id": "legacy-w",
            "receipt": {"val_bpb": 1.0, "steps_completed": 10, "status": "ok",
                        "diff_sha256": sha_diff("")},
        })

        # MLX-only worker must skip kernelbench and take mlx
        _, l = call(b, "POST", "/api/v1/workers/lease", {
            "worker_id": "mac", "tracks": ["autoresearch-mlx"],
        })
        self.assertIsNotNone(l["job"])
        self.assertEqual(l["job"]["track"], "autoresearch-mlx")
        self.assertEqual(l["job"]["campaign_id"], mlx["id"])
        call(b, "POST", f"/api/v1/jobs/{l['job']['id']}/result", {
            "worker_id": "mac",
            "receipt": {"val_bpb": 0.98, "steps_completed": 10, "status": "ok",
                        "diff_sha256": sha_diff("m")},
        })

        # CUDA worker takes kernelbench
        _, l = call(b, "POST", "/api/v1/workers/lease", {
            "worker_id": "asus", "tracks": ["autoresearch", "kernelbench", "openevolve"],
        })
        self.assertEqual(l["job"]["track"], "kernelbench")
        self.assertIn("metric_direction", l["job"])
        self.assertEqual(l["job"]["metric_direction"], "maximize")


class MlxE2ETests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.store = coord.Store(os.path.join(self.tmp, "t.sqlite3"), rng=random.Random(2))
        self.httpd = coord.serve("127.0.0.1", 0, None, store=self.store)
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"

    def tearDown(self):
        self.httpd.shutdown()
        self.httpd.server_close()
        self.store.close()
        shutil.rmtree(self.tmp)

    def _run_worker(self, worker_id, operator, once=True):
        env = dict(
            os.environ,
            COORD_URL=self.base,
            WORKER_ID=worker_id,
            WORKER_OPERATOR=operator,
            WORKER_TRACKS="autoresearch-mlx",
            WORKER_DRY_RUN="1",
            WORKER_ONCE="1" if once else "0",
            # no AUTORESEARCH_REPO needed for mlx-only
        )
        # Clear AR repo requirement by not listing autoresearch
        env.pop("AUTORESEARCH_REPO", None)
        return subprocess.run(
            [sys.executable, os.path.join(ROOT, "worker", "worker.py")],
            env=env, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=60,
        )

    def test_mlx_verified_and_mismatch(self):
        b = self.base
        _, c = call(b, "POST", "/api/v1/campaigns", {
            "name": "mlx-e2e", "track": "autoresearch-mlx", "fixed_steps": 64,
            "seed": 42, "dataset_hash": "mlx-ds", "baseline_val_bpb": 1.0,
            "audit_rate": 0.0, "eps": 0.002,
        })
        self.assertEqual(c["track"], "autoresearch-mlx")
        diff = "--- a/train.py\n+++ b/train.py\n@@ -1 +1 @@\n-x\n+y\n"
        _, j = call(b, "POST", "/api/v1/jobs", {"campaign_id": c["id"], "diff": diff})

        p = self._run_worker("mac-train", "mac-op")
        self.assertEqual(p.returncode, 0, p.stderr + p.stdout)
        self.assertIn("VERIFYING", p.stdout)

        # Same operator cannot verify
        p2 = self._run_worker("mac-train-2", "mac-op")
        self.assertEqual(p2.returncode, 0, p2.stderr + p2.stdout)
        self.assertIn("no job", p2.stdout)

        # Independent verifier reproduces -> VERIFIED
        p3 = self._run_worker("mac-verify", "verify-op")
        self.assertEqual(p3.returncode, 0, p3.stderr + p3.stdout)
        self.assertIn("VERIFIED", p3.stdout)

        _, lb = call(b, "GET", f"/api/v1/leaderboard/{c['id']}")
        self.assertEqual(lb["track"], "autoresearch-mlx")
        self.assertEqual(lb["entries"][0]["status"], "VERIFIED")

        # MISMATCH path: submit a claim then verify with a forged different value via API
        _, j2 = call(b, "POST", "/api/v1/jobs", {"campaign_id": c["id"], "diff": "other"})
        _, l = call(b, "POST", "/api/v1/workers/lease", {
            "worker_id": "claimer", "operator": "a", "tracks": ["autoresearch-mlx"],
        })
        # Use metric_value alias
        _, r = call(b, "POST", f"/api/v1/jobs/{l['job']['id']}/result", {
            "worker_id": "claimer",
            "receipt": {"metric_value": 0.5, "steps_completed": 64, "status": "ok",
                        "diff_sha256": sha_diff("other")},
        })
        self.assertEqual(r["status"], "VERIFYING")
        _, l = call(b, "POST", "/api/v1/workers/lease", {
            "worker_id": "v2", "operator": "b", "tracks": ["autoresearch-mlx"],
        })
        _, rv = call(b, "POST", f"/api/v1/jobs/{l['job']['id']}/result", {
            "worker_id": "v2",
            "receipt": {"val_bpb": 0.9, "steps_completed": 64, "status": "ok",
                        "diff_sha256": sha_diff("other")},
        })
        self.assertEqual(rv["status"], "MISMATCH")


class KernelBenchE2ETests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.store = coord.Store(os.path.join(self.tmp, "t.sqlite3"), rng=random.Random(3))
        self.httpd = coord.serve("127.0.0.1", 0, None, store=self.store)
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"

    def tearDown(self):
        self.httpd.shutdown()
        self.httpd.server_close()
        self.store.close()
        shutil.rmtree(self.tmp)

    def _campaign(self):
        _, c = call(self.base, "POST", "/api/v1/campaigns", {
            "name": "kb-e2e",
            "track": "kernelbench",
            "metric_name": "speedup",
            "metric_direction": "maximize",
            "fixed_steps": 1,
            "seed": 42,
            "dataset_hash": "kb",
            "baseline_val_bpb": 1.0,
            "audit_rate": 0.0,
            "eps": 1e-9,
            "track_config": {
                "target_file": "kernel.py",
                "evaluator": KB_EVAL,
                "raw_file": True,
                "timeout": 30,
            },
        })
        return c

    def _run(self, worker_id, operator):
        env = dict(
            os.environ,
            COORD_URL=self.base,
            WORKER_ID=worker_id,
            WORKER_OPERATOR=operator,
            WORKER_TRACKS="kernelbench",
            WORKER_ONCE="1",
            WORKER_ALLOW_HOST_EVALUATOR="1",
        )
        env.pop("WORKER_DRY_RUN", None)  # use real evaluator
        env.pop("AUTORESEARCH_REPO", None)
        return subprocess.run(
            [sys.executable, os.path.join(ROOT, "worker", "worker.py")],
            env=env, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=60,
        )

    def test_maximize_sota_leaderboard_and_verify(self):
        b = self.base
        c = self._campaign()
        self.assertEqual(c["metric_direction"], "maximize")
        self.assertEqual(c["metric_name"], "speedup")

        slow = (
            "def kernel(x):\n"
            "    # slow reference style\n"
            "    out = []\n"
            "    for v in x:\n"
            "        out.append(v * v)\n"
            "    return out\n"
        )
        fast = (
            "def kernel(x):\n"
            "    # fast marker for evaluator boost\n"
            "    return [v * v for v in x]\n"
        )

        _, j1 = call(b, "POST", "/api/v1/jobs", {"campaign_id": c["id"], "diff": slow})
        p = self._run("kb-a", "op-a")
        self.assertEqual(p.returncode, 0, p.stderr + p.stdout)
        self.assertIn("VERIFYING", p.stdout)

        p = self._run("kb-v1", "op-v")
        self.assertEqual(p.returncode, 0, p.stderr + p.stdout)
        self.assertIn("VERIFIED", p.stdout)

        _, lb = call(b, "GET", f"/api/v1/leaderboard/{c['id']}")
        self.assertEqual(lb["metric_direction"], "maximize")
        sota1 = lb["sota_verified_metric_value"]
        self.assertGreater(sota1, 1.0)

        # Better (fast) kernel should beat SOTA under maximize
        _, j2 = call(b, "POST", "/api/v1/jobs", {"campaign_id": c["id"], "diff": fast})
        p = self._run("kb-b", "op-b")
        self.assertEqual(p.returncode, 0, p.stderr + p.stdout)
        self.assertIn("VERIFYING", p.stdout)  # sota

        p = self._run("kb-v2", "op-v2")
        self.assertEqual(p.returncode, 0, p.stderr + p.stdout)
        self.assertIn("VERIFIED", p.stdout)

        _, lb = call(b, "GET", f"/api/v1/leaderboard/{c['id']}")
        self.assertEqual(lb["entries"][0]["status"], "VERIFIED")
        # Leaderboard DESC for maximize: first entry has highest speedup
        self.assertGreaterEqual(lb["entries"][0]["val_bpb"], lb["entries"][-1]["val_bpb"])
        self.assertGreater(lb["sota_verified_metric_value"], sota1)

    def test_kernelbench_mismatch(self):
        b = self.base
        c = self._campaign()
        good = "def kernel(x):\n    return [v * v for v in x]\n"
        _, j = call(b, "POST", "/api/v1/jobs", {"campaign_id": c["id"], "diff": good})
        _, l = call(b, "POST", "/api/v1/workers/lease", {
            "worker_id": "k1", "operator": "oa", "tracks": ["kernelbench"],
        })
        # Claim an inflated speedup
        _, r = call(b, "POST", f"/api/v1/jobs/{l['job']['id']}/result", {
            "worker_id": "k1",
            "receipt": {"metric_value": 99.0, "speedup": 99.0, "steps_completed": 1,
                        "status": "ok", "diff_sha256": sha_diff(good), "correct": True},
        })
        self.assertEqual(r["status"], "VERIFYING")
        # Real verifier runs evaluator
        p = self._run("k-verify", "ov")
        self.assertEqual(p.returncode, 0, p.stderr + p.stdout)
        self.assertIn("MISMATCH", p.stdout)


class OpenEvolveE2ETests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.store = coord.Store(os.path.join(self.tmp, "t.sqlite3"), rng=random.Random(4))
        self.httpd = coord.serve("127.0.0.1", 0, None, store=self.store)
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"

    def tearDown(self):
        self.httpd.shutdown()
        self.httpd.server_close()
        self.store.close()
        shutil.rmtree(self.tmp)

    def _run(self, worker_id, operator):
        env = dict(
            os.environ,
            COORD_URL=self.base,
            WORKER_ID=worker_id,
            WORKER_OPERATOR=operator,
            WORKER_TRACKS="openevolve",
            WORKER_ONCE="1",
            WORKER_ALLOW_HOST_EVALUATOR="1",
        )
        env.pop("WORKER_DRY_RUN", None)
        env.pop("AUTORESEARCH_REPO", None)
        return subprocess.run(
            [sys.executable, os.path.join(ROOT, "worker", "worker.py")],
            env=env, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=60,
        )

    def test_openevolve_real_evaluator_verified(self):
        b = self.base
        _, c = call(b, "POST", "/api/v1/campaigns", {
            "name": "oe-e2e",
            "track": "openevolve",
            "metric_name": "score",
            "metric_direction": "maximize",
            "fixed_steps": 1,
            "seed": 7,
            "dataset_hash": "oe",
            "baseline_val_bpb": 50.0,
            "audit_rate": 0.0,
            "eps": 1e-9,
            "track_config": {
                "target_file": "program.py",
                "evaluator": OE_EVAL,
                "raw_file": True,
                "timeout": 30,
            },
        })
        self.assertEqual(c["track"], "openevolve")
        # Closed-form is preferred by the fixture evaluator
        prog = "def solve(n):\n    return n*(n-1)//2\n"
        _, j = call(b, "POST", "/api/v1/jobs", {"campaign_id": c["id"], "diff": prog})

        p = self._run("oe-train", "oe-a")
        self.assertEqual(p.returncode, 0, p.stderr + p.stdout)
        self.assertIn("VERIFYING", p.stdout)

        p = self._run("oe-verify", "oe-v")
        self.assertEqual(p.returncode, 0, p.stderr + p.stdout)
        self.assertIn("VERIFIED", p.stdout)

        _, lb = call(b, "GET", f"/api/v1/leaderboard/{c['id']}")
        self.assertEqual(lb["entries"][0]["status"], "VERIFIED")
        self.assertGreater(lb["sota_verified_metric_value"], 50.0)
        self.assertEqual(lb["metric_name"], "score")

        # Also exercise adapter directly to prove evaluator ran (not dry-run)
        adapter = get_adapter("openevolve")
        job = {
            "id": 999,
            "kind": "TRAIN",
            "diff": prog,
            "diff_sha256": sha_diff(prog),
            "fixed_steps": 1,
            "seed": 7,
            "track": "openevolve",
            "metric_name": "score",
            "metric_direction": "maximize",
            "track_config": {
                "target_file": "program.py",
                "evaluator": OE_EVAL,
                "raw_file": True,
                "timeout": 30,
            },
        }
        receipt = adapter.run(job, {
            "timeout": 30, "dry_run": False, "python": sys.executable,
            "allow_host_evaluator": True,
        })
        self.assertEqual(receipt["status"], "ok", receipt)
        self.assertFalse(receipt.get("dry_run"))
        self.assertIn("content_hash", receipt)
        self.assertGreater(receipt["metric_value"], 80.0)

    def test_openevolve_mismatch(self):
        b = self.base
        _, c = call(b, "POST", "/api/v1/campaigns", {
            "name": "oe-mm",
            "track": "openevolve",
            "fixed_steps": 1,
            "seed": 7,
            "dataset_hash": "oe",
            "baseline_val_bpb": 1.0,
            "audit_rate": 0.0,
            "eps": 1e-9,
            "track_config": {
                "target_file": "program.py",
                "evaluator": OE_EVAL,
                "raw_file": True,
            },
        })
        prog = "def solve(n):\n    return sum(range(n))\n"
        call(b, "POST", "/api/v1/jobs", {"campaign_id": c["id"], "diff": prog})
        _, l = call(b, "POST", "/api/v1/workers/lease", {
            "worker_id": "oe1", "operator": "a", "tracks": ["openevolve"],
        })
        call(b, "POST", f"/api/v1/jobs/{l['job']['id']}/result", {
            "worker_id": "oe1",
            "receipt": {"metric_value": 999.0, "steps_completed": 1, "status": "ok",
                        "diff_sha256": sha_diff(prog)},
        })
        p = self._run("oe-v", "b")
        self.assertEqual(p.returncode, 0, p.stderr + p.stdout)
        self.assertIn("MISMATCH", p.stdout)


class RegistryTests(unittest.TestCase):
    def test_all_tracks_registered(self):
        self.assertEqual(
            set(ALL_TRACKS),
            {"autoresearch", "autoresearch-mlx", "kernelbench", "openevolve"},
        )
        for name in ALL_TRACKS:
            ad = get_adapter(name)
            self.assertEqual(ad.name, name)


if __name__ == "__main__":
    unittest.main()
