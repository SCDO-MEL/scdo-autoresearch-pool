"""Coordinator ↔ Nosana bridge: lease, dry-run/live execute, retry, budget, independence."""
from __future__ import annotations

import json
import os
import random
import stat
import subprocess
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "coordinator"))
sys.path.insert(0, os.path.join(ROOT, "worker"))

import app as coord  # noqa: E402
from nosana.bridge import BridgeConfig, NosanaBridge, bridge_config_from_env  # noqa: E402
from nosana.budget import BudgetExceeded, BudgetLedger, budget_from_env  # noqa: E402
from nosana.cli import main  # noqa: E402
from nosana.config import NosanaConfig  # noqa: E402
from nosana.errors import NosanaError  # noqa: E402
from nosana.independence import evaluate_independence, require_independent_or_retry  # noqa: E402
from nosana.jobdef import build_job_definition  # noqa: E402
from nosana.mock import MockNosanaMarket  # noqa: E402
from nosana.retry import RetryPolicy, failed_receipt, run_with_retries  # noqa: E402
from nosana.status import (  # noqa: E402
    CliJobClient,
    normalize_state,
    parse_job_logs,
    receipt_from_parsed,
)
from tracks import ALL_TRACKS  # noqa: E402

FAKE_CLI = os.path.join(ROOT, "tests", "fixtures", "nosana", "fake_cli.py")
DEMO = os.path.join(ROOT, "examples", "nosana_bridge_dry_run_demo.py")
_DIFFS = {
    "autoresearch": "--- a/train.py\n+++ b/train.py\n@@ -1 +1 @@\n-old\n+new\n",
    "autoresearch-mlx": "--- a/train.py\n+++ b/train.py\n@@ -1 +1 @@\n-old\n+mlx\n",
    "kernelbench": "def kernel(x):\n    return [v * v for v in x]\n",
    "openevolve": "def solve(n):\n    return n * (n - 1) // 2\n",
}


def _chmod_cli():
    mode = os.stat(FAKE_CLI).st_mode
    os.chmod(FAKE_CLI, mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)


class StatusAndRetryTests(unittest.TestCase):
    def test_normalize_states(self):
        self.assertEqual(normalize_state("queued"), "QUEUED")
        self.assertEqual(normalize_state("RUNNING"), "RUNNING")
        self.assertEqual(normalize_state("success"), "COMPLETED")
        self.assertEqual(normalize_state("error"), "FAILED")
        self.assertEqual(normalize_state("timed_out"), "TIMEOUT")
        with self.assertRaises(NosanaError):
            normalize_state("mystery")

    def test_parse_logs_and_reject_partial(self):
        job = {
            "id": 1, "campaign_id": 1, "kind": "TRAIN", "track": "kernelbench",
            "diff": "x", "fixed_steps": 1, "seed": 1, "dataset_hash": "d",
        }
        definition = build_job_definition(job)
        result = MockNosanaMarket("n1").run(definition)
        parsed = parse_job_logs(result.logs, definition["ops"][0]["results"])
        receipt = receipt_from_parsed(parsed, result.logs)
        self.assertEqual(receipt["status"], "ok")
        with self.assertRaises(NosanaError):
            parse_job_logs("SCDO_METRIC: 1.0\n", definition["ops"][0]["results"])
        bad = dict(receipt)
        bad["status"] = "failed"
        logs = result.logs.replace('"status":"ok"', '"status":"failed"')
        parsed_bad = parse_job_logs(logs, definition["ops"][0]["results"])
        with self.assertRaises(NosanaError) as ctx:
            receipt_from_parsed(parsed_bad, logs)
        self.assertIn("partial", str(ctx.exception))

    def test_retries_then_failed_receipt(self):
        calls = {"n": 0}

        def boom(attempt):
            calls["n"] += 1
            raise NosanaError("timeout waiting for job")

        with self.assertRaises(NosanaError):
            run_with_retries(boom, RetryPolicy(max_retries=2, backoff_seconds=0), sleeper=lambda _d: None)
        self.assertEqual(calls["n"], 3)
        receipt = failed_receipt(error="exhausted", job={"diff_sha256": "a" * 64, "kind": "VERIFY"})
        self.assertEqual(receipt["status"], "failed")
        self.assertIsNone(receipt["metric_value"])

    def test_cli_status_poll_and_redact(self):
        _chmod_cli()
        definition = build_job_definition({
            "id": 1, "campaign_id": 1, "kind": "TRAIN", "track": "openevolve",
            "diff": "def solve(n):\n    return n\n", "fixed_steps": 1, "seed": 1, "dataset_hash": "d",
        })
        logs = MockNosanaMarket("cli-node").run(definition).logs
        with tempfile.TemporaryDirectory() as tmp:
            state = os.path.join(tmp, "state.json")
            with open(state, "w", encoding="utf-8") as handle:
                json.dump({"status": "COMPLETED", "node_id": "cli-node", "logs": logs, "job": "job-9", "gets": 0}, handle)
            env = {
                "NOSANA_FAKE_STATE": state,
                "NOSANA_FAKE_STATUS_SEQ": "QUEUED,RUNNING,COMPLETED",
            }
            cfg = NosanaConfig(dry_run=False, market="nvidia-3060", wallet=os.path.join("wallets", "k.json"), cli=FAKE_CLI)

            def runner(argv, **kwargs):
                merged = dict(os.environ)
                merged.update(env)
                return subprocess.run(argv, env=merged, capture_output=True, text=True, timeout=kwargs.get("timeout", 30))

            client = CliJobClient(cfg, runner=runner, sleeper=lambda _d: None, poll_seconds=0)
            status = client.wait("job-9", timeout_seconds=5, poll_seconds=0)
            self.assertEqual(status.state, "COMPLETED")
            self.assertEqual(status.node_id, "cli-node")
            collected = client.logs("job-9")
            self.assertIn("SCDO_RECEIPT", collected)

            def leak(argv, **_kwargs):
                err = "-----BEGIN PRIVATE KEY-----\nSECRETDATA\n-----END PRIVATE KEY-----\nBearer tok_live_secret"
                return subprocess.CompletedProcess(argv, 1, stdout="", stderr=err)

            leaky = CliJobClient(cfg, runner=leak)
            with self.assertRaises(NosanaError) as ctx:
                leaky.get("job-9")
            text = str(ctx.exception)
            self.assertNotIn("SECRETDATA", text)
            self.assertNotIn("tok_live_secret", text)


class BudgetAndIndependenceTests(unittest.TestCase):
    def test_caps_refuse_and_usage_export(self):
        with tempfile.TemporaryDirectory() as tmp:
            ledger = BudgetLedger(os.path.join(tmp, "l.sqlite3"))
            try:
                budget = budget_from_env({
                    "NOSANA_MAX_JOBS": "1",
                    "NOSANA_MAX_CONCURRENT": "1",
                    "NOSANA_MAX_SPEND": "1.5",
                    "NOSANA_ESTIMATED_NOS_PER_JOB": "1",
                }, campaign_id=3)
                post = ledger.begin_post(3, budget, job_id=1, kind="TRAIN", dry_run=True)
                ledger.mark(post, state="COMPLETED", nosana_job_id="d1", node_id="n", finished=True)
                with self.assertRaises(BudgetExceeded):
                    ledger.check(3, budget)
                path = ledger.export_usage(3, budget, tmp)
                self.assertTrue(path.endswith("nosana-usage-3.json"))
                with open(path, encoding="utf-8") as handle:
                    payload = json.load(handle)
                self.assertEqual(payload["jobs"], 1)
                self.assertEqual(payload["caps"]["max_jobs"], 1)
            finally:
                ledger.close()

    def test_budget_file_campaign_override(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "budget.json")
            with open(path, "w", encoding="utf-8") as handle:
                json.dump({"default": {"max_jobs": 9}, "campaigns": {"4": {"max_jobs": 2}}}, handle)
            budget = budget_from_env({"NOSANA_BUDGET_FILE": path}, campaign_id=4)
            self.assertEqual(budget.max_jobs, 2)
            other = budget_from_env({"NOSANA_BUDGET_FILE": path}, campaign_id=5)
            self.assertEqual(other.max_jobs, 9)

    def test_same_host_retries_then_marks_false(self):
        ledger = BudgetLedger(":memory:")
        try:
            train = {"kind": "TRAIN", "campaign_id": 1, "diff_sha256": "b" * 64, "seed": 7, "id": 1}
            evaluate_independence(train, "node-a", ledger)
            verify = {"kind": "VERIFY", "campaign_id": 1, "diff_sha256": "b" * 64, "seed": 7, "id": 2}
            with self.assertRaises(NosanaError):
                require_independent_or_retry(verify, "node-a", ledger, attempt=0, max_retries=2)
            fields = evaluate_independence(verify, "node-a", ledger)
            self.assertFalse(fields["independent_host"])
            other = evaluate_independence(verify, "node-b", ledger)
            self.assertTrue(other["independent_host"])
        finally:
            ledger.close()


class BridgeCoordinatorTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.store = coord.Store(os.path.join(self.tmp, "c.sqlite3"), rng=random.Random(0))
        self.httpd = coord.serve("127.0.0.1", 0, None, store=self.store)
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        self.ledger = BudgetLedger(os.path.join(self.tmp, "ledger.sqlite3"))
        self.usage = os.path.join(self.tmp, "usage")
        os.makedirs(self.usage, exist_ok=True)

    def tearDown(self):
        self.ledger.close()
        self.httpd.shutdown()
        self.httpd.server_close()
        self.store.close()

    def _bridge(self, worker_id, operator, campaign_id, **kwargs):
        cfg = BridgeConfig(
            coord_url=self.base,
            worker_id=worker_id,
            operator=operator,
            tracks=list(ALL_TRACKS),
            once=True,
            usage_dir=self.usage,
            campaign_id=campaign_id,
            poll_seconds=0,
        )
        return NosanaBridge(NosanaConfig(dry_run=True), cfg, ledger=self.ledger, **kwargs)

    def test_train_verify_verified_across_tracks(self):
        for track in ALL_TRACKS:
            with self.subTest(track=track):
                steps = 16 if track.startswith("autoresearch") else 1
                baseline = 0.9979 if track.startswith("autoresearch") else 0.0
                campaign = self.store.create_campaign({
                    "name": f"br-{track}",
                    "track": track,
                    "fixed_steps": steps,
                    "seed": 42,
                    "dataset_hash": f"ds-{track}",
                    "baseline_val_bpb": baseline,
                    "audit_rate": 0.0,
                    "eps": 1e-6,
                })
                self.store.create_job({"campaign_id": campaign["id"], "diff": _DIFFS[track]})
                train = self._bridge(f"{track}-t", f"op-{track}-a", campaign["id"])
                train_out = train.run_once()
                self.assertEqual(train_out["receipt"]["backend"], "nosana")
                self.assertTrue(train_out["receipt"]["dry_run"])
                self.assertIn("nosana_job_id", train_out["receipt"])
                self.assertIn("definition_sha256", train_out["receipt"])
                self.assertEqual(train_out["coordinator"]["status"], "VERIFYING")
                verify = self._bridge(f"{track}-v", f"op-{track}-b", campaign["id"])
                verify_out = verify.run_once()
                self.assertEqual(verify_out["coordinator"]["status"], "VERIFIED")
                self.assertNotEqual(train_out["receipt"]["node_id"], verify_out["receipt"]["node_id"])
                self.assertTrue(verify_out["receipt"]["independent_host"])
                self.assertEqual(train.network_calls, 0)

    def test_timeout_retry_then_success(self):
        campaign = self.store.create_campaign({
            "name": "retry", "track": "kernelbench", "fixed_steps": 1, "seed": 42,
            "dataset_hash": "kb", "baseline_val_bpb": 0.0, "audit_rate": 0.0, "eps": 1e-6,
        })
        self.store.create_job({"campaign_id": campaign["id"], "diff": _DIFFS["kernelbench"]})
        calls = {"n": 0}

        def flaky(job, definition, attempt):
            calls["n"] += 1
            if calls["n"] == 1:
                raise NosanaError("timeout waiting for job")
            result = MockNosanaMarket(f"retry-{attempt}").run(definition)
            parsed = parse_job_logs(result.logs, definition["ops"][0]["results"])
            receipt = receipt_from_parsed(parsed, result.logs)
            return {
                "receipt": receipt,
                "logs": result.logs,
                "nosana_job_id": result.nosana_job_id,
                "definition_sha256": result.definition_sha256,
                "node_id": result.receipt["node_id"],
                "state": "COMPLETED",
                "dry_run": True,
            }

        with patch.dict(os.environ, {"NOSANA_MAX_RETRIES": "2"}):
            bridge = self._bridge("retry-w", "op-r", campaign["id"], executor=flaky, sleeper=lambda _d: None)
            out = bridge.run_once()
        self.assertEqual(calls["n"], 2)
        self.assertEqual(out["receipt"]["status"], "ok")

    def test_exhausted_retries_submit_failed(self):
        campaign = self.store.create_campaign({
            "name": "fail", "track": "openevolve", "fixed_steps": 1, "seed": 1,
            "dataset_hash": "oe", "baseline_val_bpb": 0.0, "audit_rate": 1.0,
        })
        self.store.create_job({"campaign_id": campaign["id"], "diff": _DIFFS["openevolve"]})

        def always_timeout(job, definition, attempt):
            raise NosanaError("unparseable logs: results regex did not match")

        with patch.dict(os.environ, {"NOSANA_MAX_RETRIES": "1"}):
            bridge = self._bridge("fail-w", "op-f", campaign["id"], executor=always_timeout, sleeper=lambda _d: None)
            out = bridge.run_once()
        self.assertEqual(out["receipt"]["status"], "failed")
        self.assertEqual(out["coordinator"]["status"], "FAILED")

    def test_budget_cap_refuses_before_second_post(self):
        campaign = self.store.create_campaign({
            "name": "cap", "track": "kernelbench", "fixed_steps": 1, "seed": 1,
            "dataset_hash": "kb", "baseline_val_bpb": 0.0, "audit_rate": 0.0,
        })
        self.store.create_job({"campaign_id": campaign["id"], "diff": "a"})
        self.store.create_job({"campaign_id": campaign["id"], "diff": "b"})
        with patch.dict(os.environ, {"NOSANA_MAX_JOBS": "1", "NOSANA_MAX_SPEND": "10"}):
            first = self._bridge("cap-a", "op-ca", campaign["id"]).run_once()
            second = self._bridge("cap-b", "op-cb", campaign["id"]).run_once()
        self.assertEqual(first["receipt"]["status"], "ok")
        self.assertTrue(second.get("refused"))
        self.assertIn("max_jobs", second.get("error", ""))

    def test_bearer_token_header_is_optional(self):
        seen = {}

        class FakeResp:
            def __init__(self, payload):
                self._payload = json.dumps(payload).encode()
            def read(self):
                return self._payload
            def __enter__(self):
                return self
            def __exit__(self, *args):
                return False

        def opener(req, timeout=30):
            seen["auth"] = req.headers.get("Authorization")
            return FakeResp({"job": None})

        from nosana.coord import CoordinatorClient
        client = CoordinatorClient(self.base, worker_token="worker-secret", opener=opener)
        client.lease({"worker_id": "w"})
        self.assertEqual(seen["auth"], "Bearer worker-secret")

    def test_live_bridge_requires_market_and_wallet(self):
        campaign = self.store.create_campaign({
            "name": "live", "track": "kernelbench", "fixed_steps": 1, "dataset_hash": "kb",
            "baseline_val_bpb": 0.0, "audit_rate": 0.0,
        })
        self.store.create_job({"campaign_id": campaign["id"], "diff": "k"})
        cfg = BridgeConfig(
            coord_url=self.base, worker_id="live-w", operator="op-l",
            tracks=["kernelbench"], once=True, campaign_id=campaign["id"], usage_dir=self.usage,
        )
        bridge = NosanaBridge(NosanaConfig(dry_run=False, market=None, wallet=None), cfg, ledger=self.ledger)
        out = bridge.run_once()
        self.assertEqual(out["receipt"]["status"], "failed")
        self.assertIn("NOSANA_MARKET", out.get("error", "") + json.dumps(out["receipt"]))

    def test_cli_bridge_once_and_usage(self):
        campaign = self.store.create_campaign({
            "name": "cli", "track": "openevolve", "fixed_steps": 1, "dataset_hash": "oe",
            "baseline_val_bpb": 0.0, "audit_rate": 0.0,
        })
        self.store.create_job({"campaign_id": campaign["id"], "diff": _DIFFS["openevolve"]})
        env = {
            "COORD_URL": self.base,
            "NOSANA_WORKER_ID": "cli-bridge",
            "WORKER_OPERATOR": "op-cli",
            "NOSANA_CAMPAIGN_ID": str(campaign["id"]),
            "NOSANA_LEDGER": os.path.join(self.tmp, "cli-ledger.sqlite3"),
            "NOSANA_USAGE_DIR": self.usage,
            "NOSANA_DRY_RUN": "1",
            "BRIDGE_ONCE": "1",
        }
        with patch.dict(os.environ, env, clear=False):
            code = main(["bridge", "--once", "--campaign-id", str(campaign["id"])])
        self.assertEqual(code, 0)
        with patch.dict(os.environ, env, clear=False):
            usage_code = main(["usage", "--campaign", str(campaign["id"]), "--ledger", env["NOSANA_LEDGER"], "--out-dir", self.usage])
        self.assertEqual(usage_code, 0)
        self.assertTrue(os.path.isfile(os.path.join(self.usage, f"nosana-usage-{campaign['id']}.json")))

    def test_bridge_once_env_helper(self):
        cfg = bridge_config_from_env({"BRIDGE_ONCE": "1", "COORD_WORKER_TOKEN": "abc", "WORKER_ID": "w1"})
        self.assertTrue(cfg.once)
        self.assertEqual(cfg.worker_token, "abc")
        self.assertEqual(cfg.worker_id, "w1")


class DemoTests(unittest.TestCase):
    def test_bridge_demo_offline(self):
        proc = subprocess.run(
            [sys.executable, DEMO, "--json"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            timeout=90,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr + proc.stdout)
        report = json.loads(proc.stdout)
        self.assertEqual(report["network_calls"], 0)
        self.assertEqual({row["track"] for row in report["tracks"]}, set(ALL_TRACKS))
        self.assertTrue(all(row["leaderboard_status"] == "VERIFIED" for row in report["tracks"]))
        self.assertEqual(report["mismatch"]["status"], "MISMATCH")
        self.assertTrue(report["retry"]["retried"])
        self.assertTrue(report["budget"]["refused"])


if __name__ == "__main__":
    unittest.main()
