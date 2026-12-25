"""GPU pool registration, contribution accounting, and simulated SCDO settlement."""
from __future__ import annotations

import hashlib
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
from pool import (  # noqa: E402
    parse_payout_address,
    parse_tracks,
    parse_vram_gb,
    scale_val_bpb,
    settlement_report,
)
from pool import PoolError  # noqa: E402

UPSTREAM_TRAIN_SNIPPET = """from prepare import MAX_SEQ_LEN, TIME_BUDGET, Tokenizer, make_dataloader, evaluate_bpb
torch.manual_seed(42)
torch.cuda.manual_seed(42)
step = 0
while True:
    progress = min(total_training_time / TIME_BUDGET, 1.0)
    step += 1
    if step > 10 and total_training_time >= TIME_BUDGET:
        break
"""


def call(base, method, path, body=None, token=None):
    data = json.dumps(body).encode() if body is not None else None
    headers = {"Content-Type": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(base + path, data=data, method=method, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            return resp.status, json.loads(resp.read())
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read())


class PoolHelperTests(unittest.TestCase):
    def test_parse_tracks_and_payout(self):
        self.assertEqual(parse_tracks("autoresearch,kernelbench", coord.ALLOWED_TRACKS), ["autoresearch", "kernelbench"])
        self.assertEqual(parse_tracks('["autoresearch-mlx"]', coord.ALLOWED_TRACKS), ["autoresearch-mlx"])
        with self.assertRaises(PoolError):
            parse_tracks(["not-a-track"], coord.ALLOWED_TRACKS)
        self.assertEqual(
            parse_payout_address("0x1DA8052a78d2fA5b7f9c9227267BD58232A54f5a"),
            "0x1da8052a78d2fa5b7f9c9227267bd58232a54f5a",
        )
        self.assertIsNone(parse_payout_address(None))
        self.assertIsNone(parse_payout_address(""))
        self.assertIsNone(parse_payout_address("   "))
        with self.assertRaises(PoolError):
            parse_payout_address("not-an-address")
        with self.assertRaises(PoolError):
            parse_payout_address("0xabc")
        self.assertEqual(parse_vram_gb("12"), 12.0)
        with self.assertRaises(PoolError):
            parse_vram_gb(0)
        self.assertEqual(scale_val_bpb(0.997900), 997900)

    def test_settlement_report_never_broadcasts(self):
        report = settlement_report(
            campaign={
                "id": 1,
                "name": "t",
                "track": "autoresearch",
                "fixed_steps": 10,
                "seed": 42,
                "dataset_hash": "ds",
                "metric_direction": "minimize",
                "baseline_val_bpb": 1.0,
            },
            submissions=[],
            contributions=[],
            workers={},
        )
        self.assertEqual(report["mode"], "simulated")
        self.assertFalse(report["broadcast"])
        self.assertEqual(report["network_calls"], 0)
        self.assertEqual(report["chain_id"], 5680)
        dumped = json.dumps(report)
        self.assertNotIn("private", dumped.lower())
        self.assertNotIn("DEPLOYER_PRIVATE_KEY", dumped)


class GpuPoolCoordinatorTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        store = coord.Store(os.path.join(self.tmp, "t.sqlite3"), rng=random.Random(1))
        self.httpd = coord.serve("127.0.0.1", 0, None, store=store)
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"

    def tearDown(self):
        self.httpd.shutdown()
        self.httpd.server_close()
        self.httpd.store.close()
        shutil.rmtree(self.tmp)

    def receipt(self, val, steps, diff, gpu="NVIDIA GeForce RTX 3060"):
        return {
            "val_bpb": val,
            "steps_completed": steps,
            "status": "ok",
            "diff_sha256": hashlib.sha256(diff.encode()).hexdigest(),
            "gpu_name": gpu,
        }

    def test_register_pool_and_reject_bad_payout(self):
        st, body = call(
            self.base,
            "POST",
            "/api/v1/workers/register",
            {
                "worker_id": "asus-3060",
                "operator": "ying",
                "gpu_name": "NVIDIA GeForce RTX 3060",
                "vram_gb": 12,
                "tracks": ["autoresearch", "kernelbench"],
                "payout_address": "0x1111111111111111111111111111111111111111",
            },
        )
        self.assertEqual(st, 200, body)
        self.assertEqual(body["worker_id"], "asus-3060")
        self.assertEqual(body["tracks"], ["autoresearch", "kernelbench"])
        self.assertEqual(body["payout_address"], "0x1111111111111111111111111111111111111111")

        st, mixed = call(
            self.base,
            "POST",
            "/api/v1/workers/register",
            {
                "worker_id": "mixed-case",
                "payout_address": "0xAAaaaAAaAaAaAaaAaAAAAAAAAaaaAaAaAaaAaaAa",
            },
        )
        self.assertEqual(st, 200, mixed)
        self.assertEqual(mixed["payout_address"], "0xaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa")

        st, omitted = call(
            self.base,
            "POST",
            "/api/v1/workers/register",
            {"worker_id": "no-payout", "operator": "ying"},
        )
        self.assertEqual(st, 200, omitted)
        self.assertIsNone(omitted["payout_address"])

        st, bad = call(
            self.base,
            "POST",
            "/api/v1/workers/register",
            {"worker_id": "bad", "payout_address": "wallet.json"},
        )
        self.assertEqual(st, 400, bad)

        st, pool = call(self.base, "GET", "/api/v1/pool")
        self.assertEqual(st, 200, pool)
        ids = [w["worker_id"] for w in pool["workers"]]
        self.assertIn("asus-3060", ids)

    def test_lease_does_not_wipe_registered_gpu_name(self):
        call(
            self.base,
            "POST",
            "/api/v1/workers/register",
            {
                "worker_id": "asus-3060",
                "operator": "ying",
                "gpu_name": "NVIDIA GeForce RTX 3060",
                "vram_gb": 12,
                "tracks": ["autoresearch"],
            },
        )
        _, camp = call(
            self.base,
            "POST",
            "/api/v1/campaigns",
            {"name": "keep", "fixed_steps": 8, "dataset_hash": "ds", "baseline_val_bpb": 1.0, "audit_rate": 0.0},
        )
        call(self.base, "POST", "/api/v1/jobs", {"campaign_id": camp["id"], "diff": ""})
        st, leased = call(self.base, "POST", "/api/v1/workers/lease", {"worker_id": "asus-3060", "operator": "ying"})
        self.assertEqual(st, 200, leased)
        self.assertIsNotNone(leased["job"])
        _, pool = call(self.base, "GET", "/api/v1/pool")
        worker = [w for w in pool["workers"] if w["worker_id"] == "asus-3060"][0]
        self.assertEqual(worker["gpu_name"], "NVIDIA GeForce RTX 3060")
        self.assertEqual(worker["vram_gb"], 12)

    def test_contribution_credits_verified_and_voids_mismatch(self):
        _, camp = call(
            self.base,
            "POST",
            "/api/v1/campaigns",
            {
                "name": "credits",
                "fixed_steps": 20,
                "dataset_hash": "ds",
                "baseline_val_bpb": 1.0,
                "audit_rate": 0.0,
                "eps": 0.002,
            },
        )
        cid = camp["id"]
        for worker in (
            {"worker_id": "trainer", "operator": "op-a", "gpu_name": "RTX 3060", "tracks": ["autoresearch"]},
            {"worker_id": "verifier", "operator": "op-b", "gpu_name": "RTX 4090", "tracks": ["autoresearch"]},
        ):
            call(self.base, "POST", "/api/v1/workers/register", worker)

        # SOTA train -> VERIFY -> VERIFIED: trainer VERIFIED credits, verifier CREDITED.
        diff = "improve"
        _, job = call(self.base, "POST", "/api/v1/jobs", {"campaign_id": cid, "diff": diff})
        call(self.base, "POST", "/api/v1/workers/lease", {"worker_id": "trainer", "operator": "op-a"})
        _, trained = call(
            self.base,
            "POST",
            f"/api/v1/jobs/{job['id']}/result",
            {"worker_id": "trainer", "receipt": self.receipt(0.99, 20, diff)},
        )
        self.assertEqual(trained["status"], "VERIFYING", trained)
        _, contrib = call(self.base, "GET", f"/api/v1/contributions/{cid}")
        train_row = [e for e in contrib["entries"] if e["kind"] == "TRAIN"][0]
        self.assertEqual(train_row["status"], "PENDING")
        self.assertEqual(train_row["credit_units"], 20)

        call(self.base, "POST", "/api/v1/workers/lease", {"worker_id": "verifier", "operator": "op-b"})
        _, verified = call(
            self.base,
            "POST",
            f"/api/v1/jobs/{trained['verify_job_id']}/result",
            {"worker_id": "verifier", "receipt": self.receipt(0.9905, 20, diff, gpu="RTX 4090")},
        )
        self.assertEqual(verified["status"], "VERIFIED", verified)

        # Cheating train -> MISMATCH voids trainer credits; honest verifier still credited.
        cheat = "cheat"
        _, job = call(self.base, "POST", "/api/v1/jobs", {"campaign_id": cid, "diff": cheat})
        call(self.base, "POST", "/api/v1/workers/lease", {"worker_id": "trainer", "operator": "op-a"})
        _, cheated = call(
            self.base,
            "POST",
            f"/api/v1/jobs/{job['id']}/result",
            {"worker_id": "trainer", "receipt": self.receipt(0.90, 20, cheat)},
        )
        self.assertEqual(cheated["status"], "VERIFYING", cheated)
        call(self.base, "POST", "/api/v1/workers/lease", {"worker_id": "verifier", "operator": "op-b"})
        _, mismatch = call(
            self.base,
            "POST",
            f"/api/v1/jobs/{cheated['verify_job_id']}/result",
            {"worker_id": "verifier", "receipt": self.receipt(0.98, 20, cheat, gpu="RTX 4090")},
        )
        self.assertEqual(mismatch["status"], "MISMATCH", mismatch)

        _, contrib = call(self.base, "GET", f"/api/v1/contributions/{cid}")
        by_status = {(e["worker_id"], e["kind"], e["status"]) for e in contrib["entries"]}
        self.assertIn(("trainer", "TRAIN", "VERIFIED"), by_status)
        self.assertIn(("trainer", "TRAIN", "VOID"), by_status)
        self.assertIn(("verifier", "VERIFY", "CREDITED"), by_status)
        summary = {w["worker_id"]: w for w in contrib["summary"]["workers"]}
        self.assertEqual(summary["trainer"]["credited_units"], 20)
        self.assertEqual(summary["trainer"]["void_units"], 20)
        self.assertEqual(summary["verifier"]["credited_units"], 40)

        _, settlement = call(self.base, "GET", f"/api/v1/settlement/{cid}")
        self.assertEqual(settlement["mode"], "simulated")
        self.assertFalse(settlement["broadcast"])
        self.assertEqual(settlement["best_verified"]["worker_id"], "trainer")
        self.assertEqual(settlement["best_verified"]["val_bpb_scaled"], 990000)
        actions = [i["action"] for i in settlement["intents"]]
        self.assertIn("submitResult", actions)
        self.assertIn("verifySubmission", actions)
        self.assertIn("challengeResult", actions)
        self.assertIn("claimReward", actions)
        self.assertTrue(all(i["broadcast"] is False for i in settlement["intents"]))

    def test_invalid_train_earns_no_credits(self):
        _, camp = call(
            self.base,
            "POST",
            "/api/v1/campaigns",
            {"name": "invalid", "fixed_steps": 10, "dataset_hash": "ds", "audit_rate": 0.0},
        )
        _, job = call(self.base, "POST", "/api/v1/jobs", {"campaign_id": camp["id"], "diff": "x"})
        call(self.base, "POST", "/api/v1/workers/lease", {"worker_id": "short"})
        _, result = call(
            self.base,
            "POST",
            f"/api/v1/jobs/{job['id']}/result",
            {"worker_id": "short", "receipt": self.receipt(0.5, 3, "x")},
        )
        self.assertEqual(result["status"], "INVALID")
        _, contrib = call(self.base, "GET", f"/api/v1/contributions/{camp['id']}")
        self.assertEqual(contrib["entries"], [])

    def test_accepted_train_credits_without_verify(self):
        _, camp = call(
            self.base,
            "POST",
            "/api/v1/campaigns",
            {
                "name": "accepted",
                "fixed_steps": 12,
                "dataset_hash": "ds",
                "baseline_val_bpb": 0.9,
                "audit_rate": 0.0,
            },
        )
        _, job = call(self.base, "POST", "/api/v1/jobs", {"campaign_id": camp["id"], "diff": ""})
        call(self.base, "POST", "/api/v1/workers/lease", {"worker_id": "slow-gpu", "operator": "ying"})
        _, result = call(
            self.base,
            "POST",
            f"/api/v1/jobs/{job['id']}/result",
            {"worker_id": "slow-gpu", "receipt": self.receipt(0.95, 12, "")},
        )
        self.assertEqual(result["status"], "ACCEPTED")
        _, contrib = call(self.base, "GET", f"/api/v1/contributions/{camp['id']}")
        self.assertEqual(contrib["entries"][0]["status"], "ACCEPTED")
        self.assertEqual(contrib["entries"][0]["credit_units"], 12)


class GpuPoolAuthTests(unittest.TestCase):
    def test_register_requires_worker_token_when_auth_on(self):
        from auth import AuthConfig

        tmp = tempfile.mkdtemp()
        admin = "admin-token-value-32bytes-ok"
        worker = "worker-token-value-32bytes-ok"
        auth = AuthConfig(
            admin_token=admin,
            worker_tokens={worker: {"worker_id": "asus-3060", "operator": "ying"}},
        )
        store = coord.Store(os.path.join(tmp, "t.sqlite3"), rng=random.Random(1))
        httpd = coord.serve("127.0.0.1", 0, None, store=store, auth=auth)
        thread = threading.Thread(target=httpd.serve_forever, daemon=True)
        thread.start()
        base = f"http://127.0.0.1:{httpd.server_address[1]}"
        try:
            st, body = call(base, "POST", "/api/v1/workers/register", {"worker_id": "asus-3060"})
            self.assertEqual(st, 401, body)
            st, body = call(
                base,
                "POST",
                "/api/v1/workers/register",
                {"worker_id": "other-gpu", "operator": "ying"},
                token=worker,
            )
            self.assertEqual(st, 403, body)
            st, body = call(
                base,
                "POST",
                "/api/v1/workers/register",
                {"gpu_name": "NVIDIA GeForce RTX 3060", "tracks": ["autoresearch"]},
                token=worker,
            )
            self.assertEqual(st, 200, body)
            self.assertEqual(body["worker_id"], "asus-3060")
            self.assertEqual(body["operator"], "ying")
        finally:
            httpd.shutdown()
            httpd.server_close()
            store.close()
            shutil.rmtree(tmp)


class GpuPoolDemoTests(unittest.TestCase):
    def test_demo_json_end_to_end(self):
        proc = subprocess.run(
            [sys.executable, os.path.join(ROOT, "examples", "gpu_pool_demo.py"), "--json"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=30,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr + proc.stdout)
        report = json.loads(proc.stdout)
        self.assertEqual(report["settlement"]["mode"], "simulated")
        self.assertFalse(report["settlement"]["broadcast"])
        statuses = {step["name"]: (step.get("result") or {}).get("status") for step in report["steps"]}
        self.assertEqual(statuses["baseline_train"], "ACCEPTED")
        self.assertEqual(statuses["sota_verify"], "VERIFIED")
        self.assertEqual(statuses["cheat_verify"], "MISMATCH")
        self.assertIsNone(report["steps"][2]["job"])
        workers = {w["worker_id"]: w for w in report["contributions"]["summary"]["workers"]}
        self.assertGreater(workers["asus-3060"]["credited_units"], 0)
        self.assertGreater(workers["lab-3080"]["void_units"], 0)

    def test_worker_registers_then_dry_runs(self):
        tmp = tempfile.mkdtemp()
        httpd = coord.serve("127.0.0.1", 0, None, store=coord.Store(os.path.join(tmp, "w.sqlite3")))
        thread = threading.Thread(target=httpd.serve_forever, daemon=True)
        thread.start()
        base = f"http://127.0.0.1:{httpd.server_address[1]}"
        try:
            repo = os.path.join(tmp, "repo")
            os.makedirs(repo)
            with open(os.path.join(repo, "train.py"), "w", encoding="utf-8") as fh:
                fh.write(UPSTREAM_TRAIN_SNIPPET)
            _, camp = call(base, "POST", "/api/v1/campaigns", {"name": "w", "fixed_steps": 16, "dataset_hash": "d"})
            call(base, "POST", "/api/v1/jobs", {"campaign_id": camp["id"], "diff": ""})
            env = dict(
                os.environ,
                COORD_URL=base,
                WORKER_ID="dry-3060",
                WORKER_OPERATOR="ying",
                WORKER_GPU_NAME="NVIDIA GeForce RTX 3060",
                WORKER_VRAM_GB="12",
                AUTORESEARCH_REPO=repo,
                WORKER_DRY_RUN="1",
                WORKER_ONCE="1",
            )
            proc = subprocess.run(
                [sys.executable, os.path.join(ROOT, "worker", "worker.py")],
                env=env,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=60,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr + proc.stdout)
            self.assertIn("registered worker dry-3060", proc.stdout)
            _, pool = call(base, "GET", "/api/v1/pool")
            worker = [w for w in pool["workers"] if w["worker_id"] == "dry-3060"][0]
            self.assertEqual(worker["gpu_name"], "NVIDIA GeForce RTX 3060")
            self.assertEqual(worker["vram_gb"], 12)
            _, contrib = call(base, "GET", f"/api/v1/contributions/{camp['id']}")
            self.assertEqual(len(contrib["entries"]), 1)
            self.assertEqual(contrib["entries"][0]["credit_units"], 16)
        finally:
            httpd.shutdown()
            httpd.server_close()
            httpd.store.close()
            shutil.rmtree(tmp)


if __name__ == "__main__":
    unittest.main()
