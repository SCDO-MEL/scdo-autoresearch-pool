"""M1 wallet inference: policy hashes, coordinator flow, and gpu-agent IPC."""
from __future__ import annotations

import hashlib
import json
import os
import random
import secrets
import shutil
import socket
import sys
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest.mock import patch
from urllib.parse import urlparse
import http.client

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "coordinator"))
sys.path.insert(0, ROOT)

import app as coord  # noqa: E402
from auth import AuthConfig  # noqa: E402
from ethsig import private_key_to_address, sign_personal_message, to_checksum_address  # noqa: E402
from inference import canonical_policy_json, canonical_policy_sha256  # noqa: E402
from wallet_reg import hash_wallet_token  # noqa: E402
from agent.scdo_gpu_agent import (  # noqa: E402
    ERROR_CODES,
    GpuAgent,
    GpuProbe,
    UnixSocketServer,
    _normalize_windows_pipe_name,
    _sid_from_whoami_csv,
    canonical_policy_sha256 as agent_policy_sha256,
    default_pipe_name,
    windows_user_sid,
)

VECTOR_1 = {
    "idle_return_sec": 60,
    "max_batch_size": 8,
    "max_temp_c": 82,
    "max_vram_mb": 6144,
    "mode": "manual",
    "schedule": {
        "days": [1, 2, 3, 4, 5, 6, 7],
        "end_hhmm": "23:59",
        "start_hhmm": "00:00",
        "tz": "UTC",
    },
}
VECTOR_1_JSON = (
    '{"idle_return_sec":60,"max_batch_size":8,"max_temp_c":82,"max_vram_mb":6144,'
    '"mode":"manual","schedule":{"days":[1,2,3,4,5,6,7],"end_hhmm":"23:59",'
    '"start_hhmm":"00:00","tz":"UTC"}}'
)
VECTOR_1_SHA = "59be3dc6f4c974cfa877fc7e2355c94dca1836338612e797c29bdc38f99ea87e"
VECTOR_2 = {
    "idle_return_sec": 120,
    "max_batch_size": 2,
    "max_temp_c": 78,
    "max_vram_mb": 4096,
    "mode": "idle_auto",
    "schedule": {
        "days": [1, 2, 3, 4, 5],
        "end_hhmm": "08:00",
        "start_hhmm": "22:00",
        "tz": "Australia/Sydney",
    },
}
VECTOR_2_JSON = (
    '{"idle_return_sec":120,"max_batch_size":2,"max_temp_c":78,"max_vram_mb":4096,'
    '"mode":"idle_auto","schedule":{"days":[1,2,3,4,5],"end_hhmm":"08:00",'
    '"start_hhmm":"22:00","tz":"Australia/Sydney"}}'
)
VECTOR_2_SHA = "b6144682f2409a658bfb2bee92e447cc959d1a925cf6bedc4fcb5188989634a1"

_N = 0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFEBAAEDCE6AF48A03BBFD25E8CD0364141


def call(base, method, path, body=None, token=None):
    parsed = urlparse(base)
    conn = http.client.HTTPConnection(parsed.hostname, parsed.port, timeout=15)
    headers = {"Content-Type": "application/json", "Accept": "application/json"}
    if token:
        headers["Authorization"] = "Bearer " + token
    payload = None if body is None else json.dumps(body)
    try:
        conn.request(method, path, body=payload, headers=headers)
        resp = conn.getresponse()
        raw = resp.read()
        try:
            decoded = json.loads(raw.decode() or "{}")
        except json.JSONDecodeError:
            decoded = {"error": raw.decode("utf-8", "replace")}
        return resp.status, decoded
    finally:
        conn.close()


def fresh_key():
    while True:
        raw = secrets.token_bytes(32)
        value = int.from_bytes(raw, "big")
        if 1 <= value < _N:
            return raw


def consent_message(device_id, device_address, policy_sha256, expires_at):
    return (
        "SCDO Inference Device Consent\n"
        f"Device ID: {device_id}\n"
        f"Device Address: {device_address}\n"
        f"Policy SHA-256: {policy_sha256}\n"
        f"Expires: {expires_at}"
    )


class MockW4A16Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        return

    def do_POST(self):
        length = int(self.headers.get("Content-Length") or "0")
        raw = self.rfile.read(length) if length else b"{}"
        auth = self.headers.get("Authorization") or ""
        expected = getattr(self.server, "expected_bearer", None)
        if expected and auth != "Bearer " + expected:
            self.send_response(401)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(b'{"error":"unauthorized"}')
            return
        try:
            payload = json.loads(raw.decode() or "{}")
        except json.JSONDecodeError:
            payload = {}
        prompt = ""
        messages = payload.get("messages") or []
        if messages and isinstance(messages[0], dict):
            prompt = str(messages[0].get("content") or "")
        text = "mock:" + (prompt or "ok")
        body = {
            "id": "chatcmpl-mock",
            "choices": [{"message": {"role": "assistant", "content": text}}],
            "usage": {"prompt_tokens": 3, "completion_tokens": 2},
        }
        data = json.dumps(body).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


class PolicyHashTests(unittest.TestCase):
    def test_golden_vector_1_exact_bytes_and_sha256(self):
        encoded = canonical_policy_json(VECTOR_1)
        self.assertEqual(encoded, VECTOR_1_JSON)
        self.assertEqual(encoded.encode("utf-8"), VECTOR_1_JSON.encode("utf-8"))
        self.assertEqual(canonical_policy_sha256(VECTOR_1), VECTOR_1_SHA)
        self.assertEqual(hashlib.sha256(encoded.encode("utf-8")).hexdigest(), VECTOR_1_SHA)
        self.assertEqual(agent_policy_sha256(VECTOR_1), VECTOR_1_SHA)

    def test_golden_vector_2_exact_bytes_and_sha256(self):
        encoded = canonical_policy_json(VECTOR_2)
        self.assertEqual(encoded, VECTOR_2_JSON)
        self.assertEqual(canonical_policy_sha256(VECTOR_2), VECTOR_2_SHA)

    def test_policy_rejects_floats(self):
        bad = dict(VECTOR_1)
        bad["max_temp_c"] = 82.5
        with self.assertRaises(Exception):
            canonical_policy_sha256(bad)


class InferenceCoordinatorTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="scdo-inf-")
        self.admin = secrets.token_hex(16)
        self.static_worker = secrets.token_hex(16)
        self.auth = AuthConfig(
            admin_token=self.admin,
            worker_tokens={
                self.static_worker: {"worker_id": "static-gpu", "operator": "ops"},
            },
            required=True,
        )
        store = coord.Store(os.path.join(self.tmp, "t.sqlite3"), rng=random.Random(1))
        self.httpd = coord.serve("127.0.0.1", 0, None, store=store, auth=self.auth)
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        self.priv = fresh_key()
        self.address = private_key_to_address(self.priv)
        self.checksum = to_checksum_address(self.address)
        self.device_priv = fresh_key()
        self.device_address = private_key_to_address(self.device_priv)
        self.device_id = "dev-m1-test"

    def tearDown(self):
        self.httpd.shutdown()
        self.httpd.server_close()
        self.httpd.store.close()
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _enroll(self, worker_id="inf-gpu", operator="inf-op"):
        st, challenge = call(
            self.base,
            "POST",
            "/api/v1/auth/challenge",
            {
                "payout_address": self.checksum,
                "worker_id": worker_id,
                "operator": operator,
            },
        )
        self.assertEqual(st, 200, challenge)
        sig = sign_personal_message(self.priv, challenge["message"])
        st, enrolled = call(
            self.base,
            "POST",
            "/api/v1/auth/enroll",
            {
                "challenge_id": challenge["challenge_id"],
                "payout_address": self.address,
                "worker_id": worker_id,
                "operator": operator,
                "signature": sig,
            },
        )
        self.assertEqual(st, 200, enrolled)
        return enrolled

    def _wallet_register(self):
        st, challenge = call(
            self.base, "POST", "/api/v1/wallet/challenge", {"payout_address": self.address}
        )
        self.assertEqual(st, 200, challenge)
        sig = sign_personal_message(self.priv, challenge["message"])
        st, registered = call(
            self.base,
            "POST",
            "/api/v1/wallet/register",
            {
                "payout_address": self.address,
                "challenge_id": challenge["challenge_id"],
                "signature": sig,
            },
        )
        self.assertEqual(st, 200, registered)
        return challenge, registered

    def _consent(self, policy=None):
        policy = policy or VECTOR_1
        digest = canonical_policy_sha256(policy)
        expires = int(time.time()) + 600
        message = consent_message(self.device_id, self.device_address, digest, expires)
        return {
            "wallet_address": self.address,
            "message": message,
            "signature": sign_personal_message(self.priv, message),
            "policy_sha256": digest,
            "issued_at": int(time.time()),
            "expires_at": expires,
        }

    def _device_body(self, policy=None):
        policy = policy or VECTOR_1
        return {
            "device_address": self.device_address,
            "gpu_uuid": "GPU-TEST-1",
            "gpu_model": "NVIDIA GeForce RTX 3060",
            "vram_mb": 4096,
            "sm_arch": "8.6",
            "driver_version": "550.54",
            "w4a16_version": "0.1.0",
            "supported_kv_dtypes": ["fp16"],
            "whitelisted_models": ["mock-w4a16", "scdo-tiny-chat"],
            "availability_policy": policy,
            "consent": self._consent(policy),
        }

    def test_wallet_challenge_has_active_token_flag(self):
        st, before = call(
            self.base, "POST", "/api/v1/wallet/challenge", {"payout_address": self.address}
        )
        self.assertEqual(st, 200, before)
        self.assertIs(before["has_active_token"], False)
        _challenge, registered = self._wallet_register()
        st, after = call(
            self.base, "POST", "/api/v1/wallet/challenge", {"payout_address": self.address}
        )
        self.assertEqual(st, 200, after)
        self.assertIs(after["has_active_token"], True)
        st, revoked = call(
            self.base,
            "POST",
            "/api/v1/admin/tokens/revoke",
            {"payout_address": self.address},
            token=self.admin,
        )
        self.assertEqual(st, 200, revoked)
        self.assertGreaterEqual(revoked["revoked"], 1)
        st, cleared = call(
            self.base, "POST", "/api/v1/wallet/challenge", {"payout_address": self.address}
        )
        self.assertEqual(st, 200, cleared)
        self.assertIs(cleared["has_active_token"], False)
        self.assertTrue(registered["token"].startswith("scdo_w_"))

    def test_admin_revoke_clears_enrolled_and_wallet_tokens(self):
        enrolled = self._enroll(worker_id="dual-gpu")
        _challenge, wallet = self._wallet_register()
        wallet_worker = wallet["worker_id"]
        st, body = call(
            self.base, "POST", "/api/v1/workers/register", {}, token=enrolled["token"]
        )
        self.assertEqual(st, 200, body)
        st, body = call(
            self.base, "POST", "/api/v1/workers/register", {}, token=wallet["token"]
        )
        self.assertEqual(st, 200, body)
        st, revoked = call(
            self.base,
            "POST",
            "/api/v1/admin/tokens/revoke",
            {"payout_address": self.checksum},
            token=self.admin,
        )
        self.assertEqual(st, 200, revoked)
        self.assertGreaterEqual(revoked["revoked"], 2)
        st, body = call(
            self.base, "POST", "/api/v1/workers/lease", {}, token=enrolled["token"]
        )
        self.assertEqual(st, 401, body)
        st, body = call(
            self.base, "POST", "/api/v1/workers/lease", {}, token=wallet["token"]
        )
        self.assertEqual(st, 401, body)
        enrolled_rows = self.httpd.store.db.execute(
            "SELECT revoked_at FROM enrolled_worker_tokens WHERE worker_id=?",
            ("dual-gpu",),
        ).fetchall()
        self.assertTrue(enrolled_rows)
        self.assertIsNotNone(enrolled_rows[0]["revoked_at"])
        wallet_rows = self.httpd.store.db.execute(
            "SELECT revoked FROM wallet_worker_tokens WHERE worker_id=?",
            (wallet_worker,),
        ).fetchall()
        self.assertTrue(wallet_rows)
        self.assertEqual(int(wallet_rows[0]["revoked"]), 1)
        digest = hash_wallet_token(wallet["token"])
        st, by_hash = call(
            self.base,
            "POST",
            "/api/v1/admin/tokens/revoke",
            {"token_sha256": digest},
            token=self.admin,
        )
        self.assertEqual(st, 200, by_hash)

    def test_full_m1_coordinator_flow(self):
        enrolled = self._enroll()
        token = enrolled["token"]
        st, device = call(
            self.base,
            "PUT",
            f"/api/v1/inference/devices/{self.device_id}",
            self._device_body(),
            token=token,
        )
        self.assertEqual(st, 200, device)
        self.assertEqual(device["device_id"], self.device_id)
        self.assertEqual(device["state"], "READY_INFERENCE")
        self.assertEqual(device["policy_sha256"], VECTOR_1_SHA)
        st, beat = call(
            self.base,
            "POST",
            "/api/v1/inference/heartbeat",
            {
                "device_id": self.device_id,
                "state": "READY_INFERENCE",
                "gpu_temp_c": 55,
                "vram_used_mb": 1024,
                "vram_total_mb": 12288,
                "active_requests": 0,
                "active_model": None,
                "w4a16_version": "0.1.0",
            },
            token=token,
        )
        self.assertEqual(st, 200, beat)
        self.assertTrue(beat["ok"])
        self.assertIn("server_time", beat)
        self.assertIs(beat["disabled"], False)
        st, queued = call(
            self.base,
            "POST",
            "/api/v1/inference/jobs",
            {
                "model_id": "mock-w4a16",
                "lora_id": None,
                "openai_payload": {
                    "model": "mock-w4a16",
                    "messages": [{"role": "user", "content": "hello"}],
                },
                "max_tokens": 256,
                "lease_ttl_sec": 60,
                "is_canary": False,
                "expected_output_sha256": None,
            },
            token=self.admin,
        )
        self.assertEqual(st, 201, queued)
        self.assertEqual(queued["status"], "queued")
        job_id = queued["job_id"]
        st, leased = call(
            self.base,
            "POST",
            "/api/v1/inference/lease",
            {
                "device_id": self.device_id,
                "supported_models": ["mock-w4a16"],
                "max_jobs": 1,
            },
            token=token,
        )
        self.assertEqual(st, 200, leased)
        self.assertEqual(leased["job"]["job_id"], job_id)
        self.assertEqual(leased["job"]["model_id"], "mock-w4a16")
        output = "hello from m1"
        digest = hashlib.sha256(output.encode("utf-8")).hexdigest()
        st, done = call(
            self.base,
            "POST",
            "/api/v1/inference/complete",
            {
                "job_id": job_id,
                "device_id": self.device_id,
                "status": "completed",
                "output_text": output,
                "output_sha256": digest,
                "prompt_tokens": 4,
                "completion_tokens": 3,
                "ttft_ms": 12,
                "total_ms": 40,
                "error": None,
            },
            token=token,
        )
        self.assertEqual(st, 200, done)
        self.assertEqual(done["status"], "completed")
        self.assertEqual(done["credit_units"], 4 + 4 * 3)
        st, account = call(
            self.base, "GET", "/api/v1/inference/account", token=token
        )
        self.assertEqual(st, 200, account)
        self.assertEqual(account["worker_id"], "inf-gpu")
        self.assertEqual(account["wallet_address"], self.address)
        self.assertEqual(account["total_credits"], 16)
        self.assertEqual(account["total_prompt_tokens"], 4)
        self.assertEqual(account["total_completion_tokens"], 3)
        self.assertEqual(account["completed_jobs"], 1)
        self.assertEqual(account["settlements"], [])
        self.assertEqual(len(account["devices"]), 1)
        st, disabled = call(
            self.base,
            "POST",
            "/api/v1/inference/disable",
            {"reason": "user_disabled"},
            token=token,
        )
        self.assertEqual(st, 200, disabled)
        self.assertTrue(disabled["disabled"])
        self.assertEqual(disabled["worker_id"], "inf-gpu")
        self.assertIn("released_leases", disabled)
        st, denied = call(
            self.base, "GET", "/api/v1/inference/account", token=token
        )
        self.assertEqual(st, 401, denied)
        st, denied = call(
            self.base,
            "POST",
            "/api/v1/inference/heartbeat",
            {"device_id": self.device_id, "state": "OFFLINE"},
            token=token,
        )
        self.assertEqual(st, 401, denied)

    def test_failed_job_requeues_and_canary_match_is_recorded(self):
        enrolled = self._enroll()
        token = enrolled["token"]
        st, device = call(
            self.base,
            "PUT",
            f"/api/v1/inference/devices/{self.device_id}",
            self._device_body(),
            token=token,
        )
        self.assertEqual(st, 200, device)
        st, queued = call(
            self.base,
            "POST",
            "/api/v1/inference/jobs",
            {
                "model_id": "mock-w4a16",
                "openai_payload": {"messages": [{"role": "user", "content": "x"}]},
                "max_tokens": 16,
                "lease_ttl_sec": 30,
            },
            token=self.admin,
        )
        self.assertEqual(st, 201, queued)
        st, leased = call(
            self.base,
            "POST",
            "/api/v1/inference/lease",
            {"device_id": self.device_id, "supported_models": ["mock-w4a16"], "max_jobs": 1},
            token=token,
        )
        self.assertEqual(st, 200, leased)
        st, failed = call(
            self.base,
            "POST",
            "/api/v1/inference/complete",
            {
                "job_id": queued["job_id"],
                "device_id": self.device_id,
                "status": "failed",
                "error": "mock failure",
            },
            token=token,
        )
        self.assertEqual(st, 200, failed)
        self.assertEqual(failed["status"], "queued")
        output = "canary-ok"
        digest = hashlib.sha256(output.encode()).hexdigest()
        st, canary = call(
            self.base,
            "POST",
            "/api/v1/inference/jobs",
            {
                "model_id": "mock-w4a16",
                "openai_payload": {"messages": [{"role": "user", "content": "canary"}]},
                "is_canary": True,
                "expected_output_sha256": digest,
            },
            token=self.admin,
        )
        self.assertEqual(st, 201, canary)
        st, leased = call(
            self.base,
            "POST",
            "/api/v1/inference/lease",
            {"device_id": self.device_id, "supported_models": ["mock-w4a16"], "max_jobs": 1},
            token=token,
        )
        self.assertEqual(leased["job"]["job_id"], queued["job_id"])
        output_retry = "retry-ok"
        st, done = call(
            self.base,
            "POST",
            "/api/v1/inference/complete",
            {
                "job_id": queued["job_id"],
                "device_id": self.device_id,
                "status": "completed",
                "output_text": output_retry,
                "output_sha256": hashlib.sha256(output_retry.encode()).hexdigest(),
                "prompt_tokens": 1,
                "completion_tokens": 1,
                "ttft_ms": 1,
                "total_ms": 2,
                "error": None,
            },
            token=token,
        )
        self.assertEqual(st, 200, done)
        st, leased = call(
            self.base,
            "POST",
            "/api/v1/inference/lease",
            {"device_id": self.device_id, "supported_models": ["mock-w4a16"], "max_jobs": 1},
            token=token,
        )
        self.assertEqual(leased["job"]["job_id"], canary["job_id"])
        st, done = call(
            self.base,
            "POST",
            "/api/v1/inference/complete",
            {
                "job_id": canary["job_id"],
                "device_id": self.device_id,
                "status": "completed",
                "output_text": output,
                "output_sha256": digest,
                "prompt_tokens": 1,
                "completion_tokens": 1,
                "ttft_ms": 1,
                "total_ms": 2,
                "error": None,
            },
            token=token,
        )
        self.assertEqual(st, 200, done)
        self.assertTrue(done["canary_match"])

    def test_device_register_rejects_bad_consent_and_expired(self):
        enrolled = self._enroll()
        body = self._device_body()
        body["consent"]["policy_sha256"] = "00" * 32
        st, resp = call(
            self.base,
            "PUT",
            f"/api/v1/inference/devices/{self.device_id}",
            body,
            token=enrolled["token"],
        )
        self.assertEqual(st, 400, resp)
        body = self._device_body()
        body["consent"]["expires_at"] = int(time.time()) - 5
        st, resp = call(
            self.base,
            "PUT",
            f"/api/v1/inference/devices/{self.device_id}",
            body,
            token=enrolled["token"],
        )
        self.assertEqual(st, 401, resp)


class GpuAgentIpcTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="scdo-agent-")
        self.sock_path = os.path.join(self.tmp, "agent.sock")
        self.data_dir = os.path.join(self.tmp, "data")
        os.environ["SCDO_GPU_AGENT_MOCK_GPU"] = "1"
        os.environ["SCDO_GPU_AGENT_MOCK_RUNTIME"] = "1"
        os.environ["SCDO_GPU_AGENT_SKIP_PIP"] = "1"
        os.environ["SCDO_GPU_AGENT_HOME"] = self.data_dir
        self.mock_gpu = {
            "gpu_uuid": "GPU-MOCK-0001",
            "gpu_model": "NVIDIA GeForce RTX 3060",
            "vram_mb": 4096,
            "sm_arch": "8.6",
            "driver_version": "550.54",
            "gpu_temp_c": 42.0,
            "vram_used_mb": 256,
        }
        self.agent = GpuAgent(
            data_dir=self.data_dir,
            probe=GpuProbe(hook=lambda: dict(self.mock_gpu)),
        )
        self.shutdown = threading.Event()
        self.server = UnixSocketServer(self.sock_path, self.agent, self.shutdown)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        deadline = time.time() + 3
        while time.time() < deadline and not os.path.exists(self.sock_path):
            time.sleep(0.02)
        self.assertTrue(os.path.exists(self.sock_path))
        mode = os.stat(self.sock_path).st_mode & 0o777
        self.assertEqual(mode, 0o600)

    def tearDown(self):
        self.shutdown.set()
        sock = None
        try:
            sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            sock.settimeout(0.5)
            sock.connect(self.sock_path)
        except OSError:
            pass
        finally:
            if sock is not None:
                sock.close()
        self.thread.join(timeout=2)
        for key in (
            "SCDO_GPU_AGENT_MOCK_GPU",
            "SCDO_GPU_AGENT_MOCK_RUNTIME",
            "SCDO_GPU_AGENT_SKIP_PIP",
            "SCDO_GPU_AGENT_HOME",
        ):
            os.environ.pop(key, None)
        shutil.rmtree(self.tmp, ignore_errors=True)

    def ipc(self, method, params=None, req_id="1"):
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        sock.settimeout(10)
        sock.connect(self.sock_path)
        payload = json.dumps({"id": req_id, "method": method, "params": params or {}}) + "\n"
        sock.sendall(payload.encode("utf-8"))
        buf = b""
        while b"\n" not in buf:
            chunk = sock.recv(4096)
            if not chunk:
                break
            buf += chunk
        sock.close()
        return json.loads(buf.decode("utf-8"))

    def _consent(self, policy, wallet_priv, wallet_addr):
        digest = canonical_policy_sha256(policy)
        expires = int(time.time()) + 600
        message = consent_message(self.agent.device_id, self.agent.device_address, digest, expires)
        return {
            "wallet_address": wallet_addr,
            "message": message,
            "signature": sign_personal_message(wallet_priv, message),
            "policy_sha256": digest,
            "issued_at": int(time.time()),
            "expires_at": expires,
        }

    def test_all_nine_methods_error_codes_and_offline_kill_switch(self):
        probed = self.ipc("probe")
        self.assertTrue(probed["ok"], probed)
        for key in (
            "gpu_uuid",
            "gpu_model",
            "vram_mb",
            "sm_arch",
            "driver_version",
            "w4a16_version",
            "runtime_ready",
            "device_id",
            "device_address",
        ):
            self.assertIn(key, probed["result"])
        installed = self.ipc("install_runtime", {"target_version": "0.1.0-m1"})
        self.assertTrue(installed["ok"], installed)
        self.assertTrue(installed["result"]["runtime_ready"])
        status = self.ipc("status")
        self.assertTrue(status["ok"], status)
        self.assertIn(status["result"]["state"], ("OFFLINE", "READY_INFERENCE", "IDLE_MINING"))
        policy = dict(VECTOR_1)
        wallet_priv = fresh_key()
        wallet_addr = private_key_to_address(wallet_priv)
        consent = self._consent(policy, wallet_priv, wallet_addr)
        applied = self.ipc("set_policy", {"availability_policy": policy, "consent": consent})
        self.assertTrue(applied["ok"], applied)
        self.assertEqual(applied["result"]["policy_sha256"], VECTOR_1_SHA)
        switched = self.ipc("switch_mode", {"target_mode": "mining"})
        self.assertTrue(switched["ok"], switched)
        self.assertEqual(switched["result"]["state"], "IDLE_MINING")
        switched = self.ipc("switch_mode", {"target_mode": "standby"})
        self.assertTrue(switched["ok"], switched)
        logs = self.ipc("logs_tail", {"lines": 20})
        self.assertTrue(logs["ok"], logs)
        self.assertIsInstance(logs["result"]["lines"], list)
        joined = "\n".join(logs["result"]["lines"]).lower()
        self.assertNotIn("bearer ", joined)
        stopped = self.ipc("stop", {"reason": "user", "force": True})
        self.assertTrue(stopped["ok"], stopped)
        self.assertEqual(stopped["result"]["state"], "OFFLINE")
        self.assertIn("aborted_jobs", stopped["result"])
        self.assertIn("released_leases", stopped["result"])

        no_gpu_agent = GpuAgent(
            data_dir=os.path.join(self.tmp, "nogpu"),
            probe=GpuProbe(hook=lambda: None),
        )
        with self.assertRaises(Exception) as ctx:
            no_gpu_agent.probe({})
        self.assertEqual(ctx.exception.code, "ERR_NO_GPU")

        bare = GpuAgent(
            data_dir=os.path.join(self.tmp, "noruntime"),
            probe=GpuProbe(hook=lambda: dict(self.mock_gpu)),
        )
        os.environ.pop("SCDO_GPU_AGENT_MOCK_RUNTIME", None)
        bare_consent = self._consent_for(bare, policy, wallet_priv, wallet_addr)
        with self.assertRaises(Exception) as ctx:
            bare.start(
                {
                    "worker_id": "w",
                    "worker_token": "t",
                    "consent": bare_consent,
                    "availability_policy": policy,
                    "coordinator_url": "http://127.0.0.1:9",
                }
            )
        self.assertEqual(ctx.exception.code, "ERR_RUNTIME_MISSING")
        os.environ["SCDO_GPU_AGENT_MOCK_RUNTIME"] = "1"

        bad = self.ipc(
            "set_policy",
            {"availability_policy": policy, "consent": {"wallet_address": wallet_addr}},
        )
        self.assertFalse(bad["ok"])
        self.assertEqual(bad["error"]["code"], "ERR_INVALID_CONSENT")

        hot = dict(self.mock_gpu)
        hot["gpu_temp_c"] = 90
        thermal_agent = GpuAgent(
            data_dir=os.path.join(self.tmp, "hot"),
            probe=GpuProbe(hook=lambda: dict(hot)),
        )
        thermal_agent.install_runtime({"target_version": "0.1.0"})
        consent_hot = {
            "wallet_address": wallet_addr,
            "message": consent_message(
                thermal_agent.device_id,
                thermal_agent.device_address,
                VECTOR_1_SHA,
                int(time.time()) + 600,
            ),
            "signature": "0x" + "11" * 65,
            "policy_sha256": VECTOR_1_SHA,
            "issued_at": int(time.time()),
            "expires_at": int(time.time()) + 600,
        }
        consent_hot["signature"] = sign_personal_message(wallet_priv, consent_hot["message"])
        with self.assertRaises(Exception) as ctx:
            thermal_agent.start(
                {
                    "worker_id": "w",
                    "worker_token": "t",
                    "consent": consent_hot,
                    "availability_policy": policy,
                    "coordinator_url": "http://127.0.0.1:9",
                }
            )
        self.assertEqual(ctx.exception.code, "ERR_THERMAL_LIMIT")

        tiny = dict(self.mock_gpu)
        tiny["vram_mb"] = 256
        vram_agent = GpuAgent(
            data_dir=os.path.join(self.tmp, "vram"),
            probe=GpuProbe(hook=lambda: dict(tiny)),
        )
        vram_agent.install_runtime({"target_version": "0.1.0"})
        consent_vram = {
            "wallet_address": wallet_addr,
            "message": consent_message(
                vram_agent.device_id,
                vram_agent.device_address,
                VECTOR_1_SHA,
                int(time.time()) + 600,
            ),
            "policy_sha256": VECTOR_1_SHA,
            "issued_at": int(time.time()),
            "expires_at": int(time.time()) + 600,
        }
        consent_vram["signature"] = sign_personal_message(wallet_priv, consent_vram["message"])
        with self.assertRaises(Exception) as ctx:
            vram_agent.start(
                {
                    "worker_id": "w",
                    "worker_token": "t",
                    "consent": consent_vram,
                    "availability_policy": policy,
                    "coordinator_url": "http://127.0.0.1:9",
                }
            )
        self.assertEqual(ctx.exception.code, "ERR_VRAM_INSUFFICIENT")

        unknown = self.ipc("not_a_method")
        self.assertFalse(unknown["ok"])
        self.assertEqual(unknown["error"]["code"], "ERR_INTERNAL")
        for code in ERROR_CODES:
            self.assertTrue(code.startswith("ERR_"))

        shutting = self.ipc("shutdown")
        self.assertTrue(shutting["ok"], shutting)
        self.assertTrue(shutting["result"]["shutting_down"])

    def test_end_to_end_agent_coordinator_and_mock_w4a16(self):
        tmp = tempfile.mkdtemp(prefix="scdo-e2e-")
        admin = secrets.token_hex(16)
        static_worker = secrets.token_hex(16)
        auth = AuthConfig(
            admin_token=admin,
            worker_tokens={static_worker: {"worker_id": "static-gpu", "operator": "ops"}},
            required=True,
        )
        store = coord.Store(os.path.join(tmp, "t.sqlite3"), rng=random.Random(2))
        httpd = coord.serve("127.0.0.1", 0, None, store=store, auth=auth)
        coord_thread = threading.Thread(target=httpd.serve_forever, daemon=True)
        coord_thread.start()
        base = f"http://127.0.0.1:{httpd.server_address[1]}"

        serve = ThreadingHTTPServer(("127.0.0.1", 0), MockW4A16Handler)
        serve_thread = threading.Thread(target=serve.serve_forever, daemon=True)
        serve_thread.start()
        w4a16_url = f"http://127.0.0.1:{serve.server_address[1]}"

        wallet_priv = fresh_key()
        wallet_addr = private_key_to_address(wallet_priv)
        checksum = to_checksum_address(wallet_addr)
        st, challenge = call(
            base,
            "POST",
            "/api/v1/auth/challenge",
            {"payout_address": checksum, "worker_id": "agent-gpu", "operator": "agent-op"},
        )
        self.assertEqual(st, 200, challenge)
        sig = sign_personal_message(wallet_priv, challenge["message"])
        st, enrolled = call(
            base,
            "POST",
            "/api/v1/auth/enroll",
            {
                "challenge_id": challenge["challenge_id"],
                "payout_address": wallet_addr,
                "worker_id": "agent-gpu",
                "operator": "agent-op",
                "signature": sig,
            },
        )
        self.assertEqual(st, 200, enrolled)

        agent = GpuAgent(
            data_dir=os.path.join(tmp, "agent"),
            probe=GpuProbe(hook=lambda: dict(self.mock_gpu)),
            w4a16_url=w4a16_url,
        )
        agent.install_runtime({"target_version": "0.1.0-m1"})
        serve.expected_bearer = None  # set after start generates token
        policy = dict(VECTOR_1)
        consent = self._consent_for(agent, policy, wallet_priv, wallet_addr)
        started = agent.start(
            {
                "worker_id": enrolled["worker_id"],
                "worker_token": enrolled["token"],
                "consent": consent,
                "availability_policy": policy,
                "coordinator_url": base,
            }
        )
        self.assertEqual(started["state"], "READY_INFERENCE")
        serve.expected_bearer = agent.serve_token

        st, queued = call(
            base,
            "POST",
            "/api/v1/inference/jobs",
            {
                "model_id": "mock-w4a16",
                "lora_id": None,
                "openai_payload": {
                    "model": "mock-w4a16",
                    "messages": [{"role": "user", "content": "ping"}],
                },
                "max_tokens": 32,
                "lease_ttl_sec": 60,
                "is_canary": False,
                "expected_output_sha256": None,
            },
            token=admin,
        )
        self.assertEqual(st, 201, queued)

        deadline = time.time() + 12
        account = None
        while time.time() < deadline:
            st, account = call(base, "GET", "/api/v1/inference/account", token=enrolled["token"])
            if st == 200 and account.get("completed_jobs") == 1:
                break
            time.sleep(0.2)
        self.assertIsNotNone(account)
        self.assertEqual(account["completed_jobs"], 1, account)
        self.assertGreater(account["total_credits"], 0)

        auth_fail = GpuAgent(
            data_dir=os.path.join(tmp, "authfail"),
            probe=GpuProbe(hook=lambda: dict(self.mock_gpu)),
            w4a16_url=w4a16_url,
        )
        auth_fail.install_runtime({"target_version": "0.1.0-m1"})
        bad_consent = self._consent_for(auth_fail, policy, wallet_priv, wallet_addr)
        with self.assertRaises(Exception) as ctx:
            auth_fail.start(
                {
                    "worker_id": enrolled["worker_id"],
                    "worker_token": "not-a-real-token",
                    "consent": bad_consent,
                    "availability_policy": policy,
                    "coordinator_url": base,
                }
            )
        self.assertEqual(ctx.exception.code, "ERR_AUTH_401")

        agent.start  # keep referenced
        busy = agent.ipc_busy = True
        del busy
        agent.state = "READY_INFERENCE"
        stopped = agent.stop({"reason": "kill", "force": True})
        self.assertEqual(stopped["state"], "OFFLINE")

        httpd.shutdown()
        httpd.server_close()
        store.close()
        serve.shutdown()
        serve.server_close()
        shutil.rmtree(tmp, ignore_errors=True)

    def _consent_for(self, agent, policy, wallet_priv, wallet_addr):
        digest = canonical_policy_sha256(policy)
        expires = int(time.time()) + 600
        message = consent_message(agent.device_id, agent.device_address, digest, expires)
        return {
            "wallet_address": wallet_addr,
            "message": message,
            "signature": sign_personal_message(wallet_priv, message),
            "policy_sha256": digest,
            "issued_at": int(time.time()),
            "expires_at": expires,
        }

    def test_busy_error_when_start_twice(self):
        self.ipc("install_runtime", {"target_version": "0.1.0"})
        self.agent.state = "READY_INFERENCE"
        self.agent._loop_thread = threading.Thread(target=lambda: time.sleep(2), daemon=True)
        self.agent._loop_thread.start()
        wallet_priv = fresh_key()
        wallet_addr = private_key_to_address(wallet_priv)
        consent = self._consent(VECTOR_1, wallet_priv, wallet_addr)
        resp = self.ipc(
            "start",
            {
                "worker_id": "w",
                "worker_token": "t",
                "consent": consent,
                "availability_policy": VECTOR_1,
                "coordinator_url": "http://127.0.0.1:9",
            },
        )
        self.assertFalse(resp["ok"], resp)
        self.assertEqual(resp["error"]["code"], "ERR_BUSY")


class WindowsNamedPipeTests(unittest.TestCase):
    SAMPLE_SID = "S-1-5-21-1938902806-3970791919-178131098-1000"
    WHOAMI_CSV = '"desktop-user","S-1-5-21-1938902806-3970791919-178131098-1000"\r\n'

    def test_normalize_bare_pipe_name(self):
        self.assertEqual(
            _normalize_windows_pipe_name("scdo-gpu-agent-S-1-5-21-123"),
            r"\\.\pipe\scdo-gpu-agent-S-1-5-21-123",
        )

    def test_normalize_full_pipe_path_does_not_double_prefix(self):
        full = r"\\.\pipe\scdo-gpu-agent-S-1-5-21-123"
        self.assertEqual(_normalize_windows_pipe_name(full), full)
        self.assertEqual(
            _normalize_windows_pipe_name(r"\\.\PIPE\scdo-gpu-agent-S-1-5-21-123"),
            full,
        )
        self.assertEqual(
            _normalize_windows_pipe_name(r"\\.\pipe\\scdo-gpu-agent-S-1-5-21-123"),
            full,
        )

    def test_whoami_csv_sid_parser_and_default_pipe_name(self):
        self.assertEqual(_sid_from_whoami_csv(self.WHOAMI_CSV), self.SAMPLE_SID)
        self.assertIsNone(_sid_from_whoami_csv('"desktop-user","not-a-sid"'))
        env = os.environ.pop("SCDO_GPU_AGENT_PIPE", None)
        try:
            with patch("agent.scdo_gpu_agent.os.name", "nt"), patch(
                "agent.scdo_gpu_agent.windows_user_sid", return_value=self.SAMPLE_SID
            ):
                pipe = default_pipe_name()
        finally:
            if env is not None:
                os.environ["SCDO_GPU_AGENT_PIPE"] = env
        self.assertEqual(pipe, r"\\.\pipe\scdo-gpu-agent-" + self.SAMPLE_SID)
        self.assertTrue(pipe.startswith(r"\\.\pipe\scdo-gpu-agent-S-1-5-21-"))

    def test_windows_sid_falls_back_to_whoami_then_sanitized_user(self):
        whoami_stdout = self.WHOAMI_CSV

        class _Proc:
            returncode = 0
            stdout = whoami_stdout

        with patch("agent.scdo_gpu_agent.os.name", "nt"), patch(
            "agent.scdo_gpu_agent._windows_user_sid_from_token", return_value=None
        ), patch("agent.scdo_gpu_agent.subprocess.run", return_value=_Proc()) as run:
            self.assertEqual(windows_user_sid(), self.SAMPLE_SID)
        run.assert_called_once()
        args, kwargs = run.call_args
        self.assertEqual(args[0], ["whoami", "/user", "/fo", "csv", "/nh"])
        self.assertFalse(kwargs.get("shell", False))

        with patch("agent.scdo_gpu_agent.os.name", "nt"), patch(
            "agent.scdo_gpu_agent._windows_user_sid_from_token", return_value=None
        ), patch(
            "agent.scdo_gpu_agent._windows_user_sid_from_whoami", return_value=None
        ), patch("agent.scdo_gpu_agent.getpass.getuser", return_value="Desktop User"):
            self.assertEqual(windows_user_sid(), "Desktop-User")


if __name__ == "__main__":
    unittest.main()
