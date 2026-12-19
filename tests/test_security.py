"""P0 security controls: coordinator auth, request hardening, execution isolation."""
from __future__ import annotations

import hashlib
import json
import os
import random
import secrets
import shutil
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from unittest.mock import patch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "coordinator"))
sys.path.insert(0, os.path.join(ROOT, "worker"))

import app as coord  # noqa: E402
from auth import AuthConfig, assert_bind_allowed, hash_token, parse_worker_tokens  # noqa: E402
from isolation import IsolationError, resolve_evaluator_path, sanitize_env_overrides  # noqa: E402
from tracks.base import TrackError  # noqa: E402
from tracks.isolation import resolve_evaluator, sanitize_env_overrides as worker_sanitize_env  # noqa: E402
from tracks.kernelbench import KernelBenchAdapter  # noqa: E402
from tracks.openevolve import OpenEvolveAdapter  # noqa: E402
from tracks.autoresearch import AutoresearchAdapter  # noqa: E402

FIX = os.path.join(ROOT, "tests", "fixtures")
KB_EVAL = os.path.join(FIX, "kernelbench_eval.py")


def call(base, method, path, body=None, token=None, headers=None, raw=None, content_length=None):
    data = raw if raw is not None else (json.dumps(body).encode() if body is not None else None)
    hdrs = {"Content-Type": "application/json"}
    if token:
        hdrs["Authorization"] = f"Bearer {token}"
    if headers:
        hdrs.update(headers)
    if content_length is not None:
        hdrs["Content-Length"] = str(content_length)
    req = urllib.request.Request(base + path, data=data, method=method, headers=hdrs)
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        payload = e.read()
        try:
            parsed = json.loads(payload)
        except json.JSONDecodeError:
            parsed = {"error": payload.decode("utf-8", "replace")}
        return e.code, parsed


class CoordinatorAuthTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.admin = secrets.token_hex(16)
        self.worker_a = secrets.token_hex(16)
        self.worker_b = secrets.token_hex(16)
        self.worker_same_op = secrets.token_hex(16)
        self.auth = AuthConfig(
            admin_token=self.admin,
            worker_tokens={
                self.worker_a: {"worker_id": "train-w", "operator": "op-a"},
                self.worker_b: {"worker_id": "verify-w", "operator": "op-b"},
                self.worker_same_op: {"worker_id": "same-op-w", "operator": "op-a"},
            },
            max_body_bytes=2048,
            max_diff_bytes=512,
        )
        store = coord.Store(os.path.join(self.tmp, "t.sqlite3"), rng=random.Random(1))
        self.httpd = coord.serve("127.0.0.1", 0, None, store=store, auth=self.auth)
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"

    def tearDown(self):
        self.httpd.shutdown()
        self.httpd.server_close()
        self.httpd.store.close()
        shutil.rmtree(self.tmp)

    def _campaign(self):
        st, c = call(self.base, "POST", "/api/v1/campaigns", {
            "name": "sec", "fixed_steps": 10, "dataset_hash": "ds",
            "baseline_val_bpb": 1.0, "audit_rate": 0.0,
        }, token=self.admin)
        self.assertEqual(st, 201, c)
        return c

    def test_mutating_endpoints_reject_missing_and_wrong_tokens(self):
        st, body = call(self.base, "POST", "/api/v1/campaigns", {
            "name": "x", "fixed_steps": 1, "dataset_hash": "d",
        })
        self.assertEqual(st, 401, body)
        st, body = call(self.base, "POST", "/api/v1/campaigns", {
            "name": "x", "fixed_steps": 1, "dataset_hash": "d",
        }, token="wrong-admin")
        self.assertEqual(st, 401, body)
        st, body = call(self.base, "POST", "/api/v1/jobs", {"campaign_id": 1, "diff": ""}, token=self.worker_a)
        self.assertEqual(st, 401, body)
        st, body = call(self.base, "POST", "/api/v1/workers/lease", {"worker_id": "train-w"})
        self.assertEqual(st, 401, body)
        st, body = call(self.base, "GET", "/api/v1/verifications/pending")
        self.assertEqual(st, 401, body)
        st, health = call(self.base, "GET", "/healthz")
        self.assertEqual(st, 200, health)

    def test_api_key_header_accepted_for_admin(self):
        st, c = call(
            self.base, "POST", "/api/v1/campaigns",
            {"name": "k", "fixed_steps": 2, "dataset_hash": "d"},
            headers={"X-API-Key": self.admin},
        )
        self.assertEqual(st, 201, c)

    def test_spoofed_worker_id_and_operator_are_rejected(self):
        c = self._campaign()
        st, job = call(self.base, "POST", "/api/v1/jobs", {"campaign_id": c["id"], "diff": "cand"}, token=self.admin)
        self.assertEqual(st, 201, job)

        st, body = call(self.base, "POST", "/api/v1/workers/lease", {
            "worker_id": "verify-w", "operator": "op-a",
        }, token=self.worker_a)
        self.assertEqual(st, 403, body)
        self.assertIn("worker_id", body["error"])

        st, body = call(self.base, "POST", "/api/v1/workers/lease", {
            "worker_id": "train-w", "operator": "op-b",
        }, token=self.worker_a)
        self.assertEqual(st, 403, body)
        self.assertIn("operator", body["error"])

        st, leased = call(self.base, "POST", "/api/v1/workers/lease", {
            "worker_id": "train-w",
        }, token=self.worker_a)
        self.assertEqual(st, 200, leased)
        self.assertEqual(leased["job"]["id"], job["id"])

        receipt = {
            "val_bpb": 0.5, "steps_completed": 10, "status": "ok",
            "diff_sha256": hashlib.sha256(b"cand").hexdigest(),
        }
        st, body = call(self.base, "POST", f"/api/v1/jobs/{job['id']}/result", {
            "worker_id": "verify-w", "receipt": receipt,
        }, token=self.worker_a)
        self.assertEqual(st, 403, body)

        st, submitted = call(self.base, "POST", f"/api/v1/jobs/{job['id']}/result", {
            "receipt": receipt,
        }, token=self.worker_a)
        self.assertEqual(st, 200, submitted)
        self.assertEqual(submitted["status"], "VERIFYING")

        # Same operator, different worker_id: anti-collusion still holds because
        # operator is bound server-side from the token, not from the request.
        st, blocked = call(self.base, "POST", "/api/v1/workers/lease", {}, token=self.worker_same_op)
        self.assertEqual(st, 200, blocked)
        self.assertIsNone(blocked["job"])

        st, verify = call(self.base, "POST", "/api/v1/workers/lease", {}, token=self.worker_b)
        self.assertEqual(st, 200, verify)
        self.assertEqual(verify["job"]["kind"], "VERIFY")

    def test_oversized_request_body_is_rejected(self):
        huge = b'{"name":"' + (b"a" * 3000) + b'","fixed_steps":1,"dataset_hash":"d"}'
        st, body = call(
            self.base, "POST", "/api/v1/campaigns",
            token=self.admin, raw=huge, content_length=len(huge),
        )
        self.assertEqual(st, 413, body)
        self.assertIn("too large", body["error"])

    def test_oversized_diff_is_rejected(self):
        c = self._campaign()
        st, body = call(self.base, "POST", "/api/v1/jobs", {
            "campaign_id": c["id"], "diff": "x" * 600,
        }, token=self.admin)
        self.assertEqual(st, 413, body)

    def test_internal_errors_are_sanitized(self):
        secret = "sqlite traceback SECRET_PATH_/var/lib/coord.db"
        with patch.object(self.httpd.store, "leaderboard", side_effect=RuntimeError(secret)):
            st, body = call(self.base, "GET", "/api/v1/leaderboard/1")
        self.assertEqual(st, 500, body)
        self.assertEqual(body, {"error": "internal error"})
        self.assertNotIn(secret, json.dumps(body))
        self.assertNotIn("RuntimeError", json.dumps(body))
        self.assertNotIn("traceback", json.dumps(body).lower())

    def test_campaign_rejects_evaluator_path_traversal(self):
        st, body = call(self.base, "POST", "/api/v1/campaigns", {
            "name": "bad-eval", "track": "kernelbench", "fixed_steps": 1, "dataset_hash": "d",
            "track_config": {"evaluator": "/etc/passwd"},
        }, token=self.admin)
        self.assertEqual(st, 400, body)
        st, body = call(self.base, "POST", "/api/v1/campaigns", {
            "name": "trav", "track": "openevolve", "fixed_steps": 1, "dataset_hash": "d",
            "track_config": {"evaluator": "../coordinator/app.py"},
        }, token=self.admin)
        self.assertEqual(st, 400, body)
        st, ok = call(self.base, "POST", "/api/v1/campaigns", {
            "name": "good-eval", "track": "kernelbench", "fixed_steps": 1, "dataset_hash": "d",
            "track_config": {"evaluator": "tests/fixtures/kernelbench_eval.py"},
        }, token=self.admin)
        self.assertEqual(st, 201, ok)
        self.assertEqual(ok["track_config"]["evaluator"], "tests/fixtures/kernelbench_eval.py")

    def test_campaign_rejects_dangerous_env_overrides(self):
        for env in (
            {"LD_PRELOAD": "/tmp/x.so"},
            {"PYTHONPATH": "/tmp"},
            {"PATH": "/tmp"},
            {"NEBIUS_API_KEY": "should-not-be-here"},
            {"SCDO_SIMULATE": "1"},
        ):
            st, body = call(self.base, "POST", "/api/v1/campaigns", {
                "name": "bad-env", "track": "kernelbench", "fixed_steps": 1, "dataset_hash": "d",
                "track_config": {
                    "evaluator": "tests/fixtures/kernelbench_eval.py",
                    "env": env,
                },
            }, token=self.admin)
            self.assertEqual(st, 400, f"{env}: {body}")


class IsolationUnitTests(unittest.TestCase):
    def test_resolve_allows_in_repo_evaluators(self):
        path = resolve_evaluator_path("tests/fixtures/kernelbench_eval.py")
        self.assertTrue(path.endswith("kernelbench_eval.py"))
        self.assertEqual(resolve_evaluator(KB_EVAL), os.path.realpath(KB_EVAL))
        self.assertTrue(resolve_evaluator("campaigns/squares_in_squares/evaluator.py").endswith("evaluator.py"))

    def test_resolve_rejects_traversal_and_absolute_escape(self):
        for bad in (
            "/etc/passwd",
            "/tmp/evil.py",
            "../coordinator/app.py",
            "campaigns/../../etc/passwd",
            os.path.join(ROOT, "worker", "worker.py"),
            "tests/fixtures/kernelbench/gpumode/problems/pmpp_v3/grayscale_py/task.yml",
        ):
            with self.assertRaises((IsolationError, TrackError)):
                resolve_evaluator_path(bad)
            with self.assertRaises(TrackError):
                resolve_evaluator(bad)

    def test_env_allowlist_blocks_dangerous_overrides(self):
        allowed = sanitize_env_overrides({"SCDO_KB_MOCK": "1", "GPUMODE_REPO_DIR": "/data/gpumode"})
        self.assertEqual(allowed["SCDO_KB_MOCK"], "1")
        self.assertEqual(worker_sanitize_env({"SCDO_N_MAX": 30})["SCDO_N_MAX"], "30")
        for env in (
            {"LD_PRELOAD": "x"},
            {"PYTHONPATH": "/tmp"},
            {"PATH": "/bin"},
            {"HOME": "/tmp"},
            {"AWS_SECRET_ACCESS_KEY": "x"},
            {"SCDO_SIMULATE": "1"},
        ):
            with self.assertRaises(IsolationError):
                sanitize_env_overrides(env)
            with self.assertRaises(TrackError):
                worker_sanitize_env(env)

    def test_kernelbench_adapter_rejects_escaped_evaluator(self):
        adapter = KernelBenchAdapter()
        receipt = adapter.run({
            "id": 1, "kind": "TRAIN", "diff": "def kernel(x):\n    return x\n",
            "diff_sha256": "00", "fixed_steps": 1, "seed": 42, "track": "kernelbench",
            "track_config": {
                "target_file": "kernel.py",
                "evaluator": "/tmp/not-allowed.py",
                "raw_file": True,
            },
        }, {"dry_run": False, "allow_host_evaluator": True, "python": sys.executable})
        self.assertEqual(receipt["status"], "failed")
        self.assertIn("evaluator", receipt["error"])

    def test_host_evaluator_requires_opt_in(self):
        adapter = OpenEvolveAdapter()
        env_backup = os.environ.pop("WORKER_ALLOW_HOST_EVALUATOR", None)
        try:
            receipt = adapter.run({
                "id": 2, "kind": "TRAIN", "diff": "def solve(n):\n    return n\n",
                "diff_sha256": "00", "fixed_steps": 1, "seed": 7, "track": "openevolve",
                "track_config": {
                    "target_file": "program.py",
                    "evaluator": "tests/fixtures/openevolve_eval.py",
                    "raw_file": True,
                },
            }, {"dry_run": False, "python": sys.executable})
        finally:
            if env_backup is not None:
                os.environ["WORKER_ALLOW_HOST_EVALUATOR"] = env_backup
        self.assertEqual(receipt["status"], "failed")
        self.assertIn("WORKER_ALLOW_HOST_EVALUATOR", receipt["error"])

    def test_native_mode_requires_unsandboxed_opt_in(self):
        adapter = AutoresearchAdapter()
        tmp = tempfile.mkdtemp()
        try:
            with open(os.path.join(tmp, "train.py"), "w", encoding="utf-8") as f:
                f.write("print('no')\n")
            receipt = adapter.run({
                "id": 3, "kind": "TRAIN", "diff": "", "diff_sha256": hashlib.sha256(b"").hexdigest(),
                "fixed_steps": 1, "seed": 42, "track": "autoresearch",
            }, {"repo": tmp, "native": True, "timeout": 5, "dataset_cache": tmp})
        finally:
            shutil.rmtree(tmp)
        self.assertEqual(receipt["status"], "failed")
        self.assertIn("WORKER_ALLOW_UNSANDBOXED", receipt["error"])

    def test_kernelbench_adapter_blocks_env_injection(self):
        adapter = KernelBenchAdapter()
        receipt = adapter.run({
            "id": 4, "kind": "TRAIN",
            "diff": "def kernel(x):\n    return [v * v for v in x]\n",
            "diff_sha256": "00", "fixed_steps": 1, "seed": 42, "track": "kernelbench",
            "track_config": {
                "target_file": "kernel.py",
                "evaluator": "tests/fixtures/kernelbench_eval.py",
                "raw_file": True,
                "env": {"LD_PRELOAD": "/tmp/evil.so"},
            },
        }, {"dry_run": False, "allow_host_evaluator": True, "python": sys.executable})
        self.assertEqual(receipt["status"], "failed")
        self.assertIn("LD_PRELOAD", receipt["error"])


class AuthConfigTests(unittest.TestCase):
    def test_non_loopback_bind_requires_auth(self):
        with self.assertRaises(SystemExit):
            assert_bind_allowed("0.0.0.0", AuthConfig.disabled())
        assert_bind_allowed("127.0.0.1", AuthConfig.disabled())
        auth = AuthConfig(
            admin_token="admin",
            worker_tokens={"w": {"worker_id": "w1", "operator": "op"}},
        )
        assert_bind_allowed("0.0.0.0", auth)

    def test_worker_token_json_is_hashed(self):
        raw = json.dumps({"tok-1": {"worker_id": "asus", "operator": "ying"}})
        parsed = parse_worker_tokens(raw)
        self.assertEqual(len(parsed), 1)
        self.assertNotIn("tok-1", parsed)
        ident = next(iter(parsed.values()))
        self.assertEqual(ident["worker_id"], "asus")
        self.assertEqual(ident["operator"], "ying")
        digest = next(iter(parsed))
        self.assertEqual(digest, hash_token("tok-1"))
        self.assertNotEqual(digest, hashlib.sha256(b"tok-1").hexdigest())


if __name__ == "__main__":
    unittest.main()
