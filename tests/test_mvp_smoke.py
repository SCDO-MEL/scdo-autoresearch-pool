"""Local smoke test for the SCDO x autoresearch MVP. Stdlib only.

Run: python3 -m unittest discover -s /workspace/scdo-autoresearch-mvp/tests -v
"""
import json
import os
import random
import shutil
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
import run_fixed_step as rfs  # noqa: E402

# Real upstream train.py anchors (karpathy/autoresearch, fetched 2026-12-17).
UPSTREAM_TRAIN_SNIPPET = '''from prepare import MAX_SEQ_LEN, TIME_BUDGET, Tokenizer, make_dataloader, evaluate_bpb
torch.manual_seed(42)
torch.cuda.manual_seed(42)
step = 0
while True:
    progress = min(total_training_time / TIME_BUDGET, 1.0)
    step += 1
    # Time's up — but only stop after warmup steps so we don't count compilation
    if step > 10 and total_training_time >= TIME_BUDGET:
        break
'''

# Real upstream output format, copied from program.md "Output format".
UPSTREAM_OUTPUT = """
---
val_bpb:          0.997900
training_seconds: 300.1
total_seconds:    325.9
peak_vram_mb:     45060.2
mfu_percent:      39.80
total_tokens_M:   499.6
num_steps:        953
num_params_M:     50.3
depth:            8
"""


def call(base, method, path, body=None):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(base + path, data=data, method=method,
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


class ParserTests(unittest.TestCase):
    def test_parse_real_upstream_format(self):
        s = rfs.parse_summary(UPSTREAM_OUTPUT)
        self.assertEqual(s["val_bpb"], 0.997900)
        self.assertEqual(s["num_steps"], 953)
        self.assertEqual(s["training_seconds"], 300.1)

    def test_patch_fixed_steps(self):
        p = rfs.patch_train_source(UPSTREAM_TRAIN_SNIPPET, 200, 1234)
        self.assertIn("if step >= 200:", p)
        self.assertNotIn("total_training_time >= TIME_BUDGET", p)
        self.assertIn("progress = min(step / max(200 - 1, 1), 1.0)", p)
        self.assertIn("torch.manual_seed(1234)", p)
        self.assertIn("torch.cuda.manual_seed(1234)", p)
        compile(p, "train.py", "exec")

    def test_patch_refuses_unknown_loop(self):
        with self.assertRaises(rfs.PatchError):
            rfs.patch_train_source("while True:\n    break\n", 10, 42)

    def test_runner_dry_run_receipt(self):
        tmp = tempfile.mkdtemp()
        try:
            with open(os.path.join(tmp, "train.py"), "w", encoding="utf-8") as f:
                f.write(UPSTREAM_TRAIN_SNIPPET)
            diff = os.path.join(tmp, "c.diff")
            with open(diff, "w", encoding="utf-8") as f:
                f.write("")
            env = dict(os.environ, AUTORESEARCH_DIR=tmp, FIXED_STEPS="120", SEED="42", DIFF_FILE=diff,
                       AUTORESEARCH_DRY_RUN="1")
            p = subprocess.run([sys.executable, os.path.join(ROOT, "worker", "run_fixed_step.py")],
                               env=env, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=60)
            self.assertEqual(p.returncode, 0, p.stderr)
            line = [l for l in p.stdout.splitlines() if l.startswith("SCDO_RECEIPT: ")][0]
            rec = json.loads(line[len("SCDO_RECEIPT: "):])
            for k in ("val_bpb", "steps_completed", "diff_sha256", "metrics_sha256", "gpu_name"):
                self.assertIn(k, rec)
            self.assertEqual(rec["steps_completed"], 120)
            self.assertAlmostEqual(rec["val_bpb"], 0.997900)
        finally:
            shutil.rmtree(tmp)

    def test_patch_real_upstream_train_py(self):
        path = os.path.join(ROOT, ".upstream", "train.py")
        if not os.path.exists(path):
            self.skipTest("upstream snapshot not present")
        with open(path, encoding="utf-8") as f:
            src = f.read()
        p = rfs.patch_train_source(src, 300, 42)
        self.assertIn("    if step >= 300:", p)
        self.assertNotIn(rfs.STOP_ANCHOR, p)
        self.assertNotIn(rfs.PROGRESS_ANCHOR, p)
        compile(p, "train.py", "exec")

    def test_fixed_step_loop_semantics(self):
        # Simulate the upstream loop skeleton: step starts at 0 and is incremented before the check.
        for fixed in (1, 5, 11, 300):
            p = rfs.patch_train_source(UPSTREAM_TRAIN_SNIPPET, fixed, 42)
            body = "total_training_time = 0\n" + p[p.index("step = 0"):]
            ns = {}
            exec(body, ns)
            self.assertEqual(ns["step"], fixed)


class CoordinatorFlowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp()
        store = coord.Store(os.path.join(cls.tmp, "t.sqlite3"), rng=random.Random(1))
        cls.httpd = coord.serve("127.0.0.1", 0, None, store=store)
        cls.thread = threading.Thread(target=cls.httpd.serve_forever, daemon=True)
        cls.thread.start()
        cls.base = f"http://127.0.0.1:{cls.httpd.server_address[1]}"

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()
        cls.httpd.store.close()
        shutil.rmtree(cls.tmp)

    def receipt(self, val, steps, diff):
        import hashlib
        return {"val_bpb": val, "steps_completed": steps, "status": "ok",
                "diff_sha256": hashlib.sha256(diff.encode()).hexdigest(), "gpu_name": "NVIDIA GeForce RTX 3060"}

    def test_full_flow(self):
        b = self.base
        st, c = call(b, "POST", "/api/v1/campaigns", {
            "name": "mvp-smoke", "fixed_steps": 300, "seed": 42, "dataset_hash": "ds-abc",
            "baseline_val_bpb": 0.9979, "audit_rate": 0.0, "eps": 0.002})
        self.assertEqual(st, 201, c)
        cid = c["id"]
        self.assertEqual((c["fixed_steps"], c["seed"]), (300, 42))

        # baseline job (empty diff) by worker A
        st, j1 = call(b, "POST", "/api/v1/jobs", {"campaign_id": cid, "diff": "", "submitter": "alice"})
        self.assertEqual(st, 201)
        st, l = call(b, "POST", "/api/v1/workers/lease", {"worker_id": "asus-3060", "operator": "ying"})
        self.assertEqual(l["job"]["id"], j1["id"])
        self.assertEqual(l["job"]["kind"], "TRAIN")
        st, r1 = call(b, "POST", f"/api/v1/jobs/{j1['id']}/result",
                      {"worker_id": "asus-3060", "receipt": self.receipt(0.9979, 300, "")})
        self.assertEqual(st, 200, r1)
        self.assertEqual(r1["status"], "ACCEPTED")  # equals baseline, not better, audit_rate 0

        # SOTA job by worker A: beats baseline -> VERIFY enqueued automatically
        sota_diff = "--- a/train.py\n+++ b/train.py\n@@ -1 +1 @@\n-DEPTH = 8\n+DEPTH = 10\n"
        st, j2 = call(b, "POST", "/api/v1/jobs", {"campaign_id": cid, "diff": sota_diff, "submitter": "alice"})
        st, l = call(b, "POST", "/api/v1/workers/lease", {"worker_id": "asus-3060", "operator": "ying"})
        self.assertEqual(l["job"]["id"], j2["id"])
        st, r2 = call(b, "POST", f"/api/v1/jobs/{j2['id']}/result",
                      {"worker_id": "asus-3060", "receipt": self.receipt(0.9901, 300, sota_diff)})
        self.assertEqual(r2["status"], "VERIFYING", r2)
        self.assertEqual(r2["verify_reason"], "sota")

        st, pend = call(b, "GET", "/api/v1/verifications/pending")
        self.assertEqual(len(pend["pending"]), 1)
        self.assertEqual(pend["pending"][0]["submission_id"], r2["submission_id"])

        # original worker (and same operator) must NOT get the VERIFY job
        st, l = call(b, "POST", "/api/v1/workers/lease", {"worker_id": "asus-3060", "operator": "ying"})
        self.assertIsNone(l["job"])
        st, l = call(b, "POST", "/api/v1/workers/lease", {"worker_id": "ying-laptop", "operator": "ying"})
        self.assertIsNone(l["job"])

        # second, independent worker leases VERIFY with identical inputs
        st, l = call(b, "POST", "/api/v1/workers/lease", {"worker_id": "verifier-1", "operator": "ceo"})
        vj = l["job"]
        self.assertEqual(vj["kind"], "VERIFY")
        self.assertEqual(vj["diff"], sota_diff)
        self.assertEqual(vj["diff_sha256"], j2["diff_sha256"])
        self.assertEqual((vj["fixed_steps"], vj["seed"], vj["dataset_hash"]), (300, 42, "ds-abc"))

        # within eps -> VERIFIED
        st, rv = call(b, "POST", f"/api/v1/jobs/{vj['id']}/result",
                      {"worker_id": "verifier-1", "receipt": self.receipt(0.9904, 300, sota_diff)})
        self.assertEqual(rv["status"], "VERIFIED", rv)

        st, lb = call(b, "GET", f"/api/v1/leaderboard/{cid}")
        self.assertEqual(lb["entries"][0]["submission_id"], r2["submission_id"])
        self.assertEqual(lb["entries"][0]["status"], "VERIFIED")
        self.assertAlmostEqual(lb["sota_verified_val_bpb"], 0.9901)
        st, pend = call(b, "GET", "/api/v1/verifications/pending")
        self.assertEqual(pend["pending"], [])

    def test_mismatch_and_wrong_steps(self):
        b = self.base
        st, c = call(b, "POST", "/api/v1/campaigns", {
            "name": "mismatch", "fixed_steps": 50, "dataset_hash": "ds", "baseline_val_bpb": 1.0, "audit_rate": 0.0})
        cid = c["id"]
        _, j = call(b, "POST", "/api/v1/jobs", {"campaign_id": cid, "diff": "x"})
        call(b, "POST", "/api/v1/workers/lease", {"worker_id": "cheater"})
        _, r = call(b, "POST", f"/api/v1/jobs/{j['id']}/result",
                    {"worker_id": "cheater", "receipt": self.receipt(0.5, 50, "x")})
        self.assertEqual(r["status"], "VERIFYING")
        _, l = call(b, "POST", "/api/v1/workers/lease", {"worker_id": "honest"})
        _, rv = call(b, "POST", f"/api/v1/jobs/{l['job']['id']}/result",
                     {"worker_id": "honest", "receipt": self.receipt(0.95, 50, "x")})
        self.assertEqual(rv["status"], "MISMATCH")

        _, j = call(b, "POST", "/api/v1/jobs", {"campaign_id": cid, "diff": "y"})
        call(b, "POST", "/api/v1/workers/lease", {"worker_id": "short"})
        _, r = call(b, "POST", f"/api/v1/jobs/{j['id']}/result",
                    {"worker_id": "short", "receipt": self.receipt(0.4, 20, "y")})
        self.assertEqual(r["status"], "INVALID")

        # result posted by a worker that does not hold the lease is rejected
        _, j = call(b, "POST", "/api/v1/jobs", {"campaign_id": cid, "diff": "z"})
        call(b, "POST", "/api/v1/workers/lease", {"worker_id": "owner-w"})
        st, r = call(b, "POST", f"/api/v1/jobs/{j['id']}/result",
                     {"worker_id": "intruder", "receipt": self.receipt(0.4, 50, "z")})
        self.assertEqual(st, 409)

    def test_random_audit_triggers_verify(self):
        b = self.base
        _, c = call(b, "POST", "/api/v1/campaigns", {
            "name": "audit-all", "fixed_steps": 10, "dataset_hash": "ds", "baseline_val_bpb": 0.1, "audit_rate": 1.0})
        _, j = call(b, "POST", "/api/v1/jobs", {"campaign_id": c["id"], "diff": ""})
        call(b, "POST", "/api/v1/workers/lease", {"worker_id": "w-a", "campaign_id": c["id"]})
        _, r = call(b, "POST", f"/api/v1/jobs/{j['id']}/result",
                    {"worker_id": "w-a", "receipt": self.receipt(0.9, 10, "")})
        self.assertEqual(r["status"], "VERIFYING")
        self.assertEqual(r["verify_reason"], "random_audit")


class WorkerDryRunTests(unittest.TestCase):
    def test_worker_leases_runs_and_posts(self):
        tmp = tempfile.mkdtemp()
        httpd = coord.serve("127.0.0.1", 0, None, store=coord.Store(os.path.join(tmp, "w.sqlite3")))
        th = threading.Thread(target=httpd.serve_forever, daemon=True)
        th.start()
        base = f"http://127.0.0.1:{httpd.server_address[1]}"
        try:
            repo = os.path.join(tmp, "repo")
            os.makedirs(repo)
            with open(os.path.join(repo, "train.py"), "w", encoding="utf-8") as f:
                f.write(UPSTREAM_TRAIN_SNIPPET)
            _, c = call(base, "POST", "/api/v1/campaigns", {"name": "w", "fixed_steps": 64, "dataset_hash": "d"})
            call(base, "POST", "/api/v1/jobs", {"campaign_id": c["id"], "diff": ""})
            env = dict(os.environ, COORD_URL=base, WORKER_ID="dry-worker", AUTORESEARCH_REPO=repo,
                       WORKER_DRY_RUN="1", WORKER_ONCE="1")
            p = subprocess.run([sys.executable, os.path.join(ROOT, "worker", "worker.py")],
                               env=env, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=60)
            self.assertEqual(p.returncode, 0, p.stderr + p.stdout)
            _, lb = call(base, "GET", f"/api/v1/leaderboard/{c['id']}")
            self.assertEqual(len(lb["entries"]), 1)
            self.assertAlmostEqual(lb["entries"][0]["val_bpb"], 0.9979)
        finally:
            httpd.shutdown()
            httpd.server_close()
            httpd.store.close()
            shutil.rmtree(tmp)


if __name__ == "__main__":
    unittest.main()
