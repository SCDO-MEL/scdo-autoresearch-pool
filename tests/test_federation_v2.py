"""v2 federation, A→B→C invoke, vouchers, and live-hardware agent fixes."""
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
from ethsig import private_key_to_address, sign_personal_message  # noqa: E402
from federation import canonical_peer_message, validate_peer_url  # noqa: E402
from inference import canonical_policy_sha256  # noqa: E402
from vouchers import (  # noqa: E402
    sign_voucher,
    voucher_eip191_digest,
    voucher_struct_hash,
)
from agent.scdo_gpu_agent import (  # noqa: E402
    GpuAgent,
    GpuProbe,
    UnixSocketServer,
    wake_named_pipe,
)

POLICY = {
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
PAYER_KEY = (1).to_bytes(32, "big")
PAYEE_KEY = (2).to_bytes(32, "big")
DUMMY_ESCROW = "0x0000000000000000000000000000000000005680"
GOLDEN_VECTOR_1 = {
    "chain_id": 5680,
    "escrow_contract": DUMMY_ESCROW,
    "channel_id": "0x" + "11" * 32,
    "payer": "0x7e5f4552091a69125d5dfcb7b8c2659029395bdf",
    "payee": "0x2b5ad5c4795c026514f8317c7a215e218dccd6cf",
    "nonce": 1,
    "cumulative_amount_wei": 1000,
    "expires_at": 2000000000,
    "struct_hash": "0x44dda5e7a322bdca56f1251dd188ad5a7ebff4e930eddfbbe37daefb076c669d",
    "digest": "0x93819d0492b292f1cb87dbc174ec885514334f179f924b0f852c3da80ccf1665",
    "signature": (
        "0x546bc0591eff9515b3a70eb25b6267f5fa43909c3e5e574665891019407eeed4"
        "409a83f152689660a0d652608b8e2922a9d50d26dfe919106f755af2dded3f1b1c"
    ),
}
GOLDEN_VECTOR_2 = {
    "chain_id": 5680,
    "escrow_contract": DUMMY_ESCROW,
    "channel_id": "0x" + "22" * 32,
    "payer": "0x7e5f4552091a69125d5dfcb7b8c2659029395bdf",
    "payee": "0x2b5ad5c4795c026514f8317c7a215e218dccd6cf",
    "nonce": 2,
    "cumulative_amount_wei": 2500,
    "expires_at": 2000003600,
    "struct_hash": "0x423fe4c02e1b14c31bfd23628defb6fa3e24378fc8c9552f8be0addd1010b510",
    "digest": "0xcc163041429ab301ab7ffe386ce86b84a2d23fac6057709cb4f9f3e3e204eb19",
    "signature": (
        "0xaaf1f628e632eb5ec9ab41bdae61314d4e8455af0d2cbffcd90ba9607acd0ca8"
        "0edb8001eba4155aee906704c05efc3e1b7d80fff4e907e66617221d3208e2b11c"
    ),
}
_N = 0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFEBAAEDCE6AF48A03BBFD25E8CD0364141


def call(base, method, path, body=None, token=None):
    parsed = urlparse(base)
    conn = http.client.HTTPConnection(parsed.hostname, parsed.port, timeout=20)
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


class FailHandler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        return

    def do_POST(self):
        length = int(self.headers.get("Content-Length") or "0")
        if length:
            self.rfile.read(length)
        body = b'{"error":"peer unavailable"}'
        self.send_response(503)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


class CoordinatorNode:
    def __init__(self, router_id, tmp, model_id="mock-w4a16"):
        self.router_id = router_id
        self.tmp = tmp
        self.priv = fresh_key()
        self.address = private_key_to_address(self.priv)
        self.store = coord.Store(os.path.join(tmp, router_id + ".sqlite3"), rng=random.Random(1))
        self.store.federation.router_id = router_id
        self.store.federation.router_address = self.address
        self.httpd = coord.serve(
            "127.0.0.1", 0, None, store=self.store, auth=AuthConfig(required=False)
        )
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        self.worker_stop = threading.Event()
        self.worker_thread = None
        self.device_id = "dev-" + router_id
        self.wallet_priv = fresh_key()
        self.wallet = private_key_to_address(self.wallet_priv)
        self.device_priv = fresh_key()
        self.device_address = private_key_to_address(self.device_priv)
        self.model_id = model_id

    def close(self):
        self.worker_stop.set()
        if self.worker_thread:
            self.worker_thread.join(timeout=2)
        self.httpd.shutdown()
        self.httpd.server_close()
        self.store.close()

    def descriptor(self, kind="Register", models=None, workers=1, price=10, latency=5):
        body = {
            "router_id": self.router_id,
            "base_url": self.base,
            "router_address": self.address,
            "models": models or [self.model_id],
            "price_per_1k_wei": price,
            "online_workers": workers,
            "avg_latency_ms": latency,
            "timestamp": int(time.time()),
        }
        body["signature"] = sign_personal_message(
            self.priv, canonical_peer_message(body, kind=kind)
        )
        return body

    def serve_model(self):
        digest = canonical_policy_sha256(POLICY)
        expires = int(time.time()) + 600
        message = consent_message(self.device_id, self.device_address, digest, expires)
        body = {
            "device_address": self.device_address,
            "gpu_uuid": "GPU-" + self.router_id,
            "gpu_model": "NVIDIA GeForce RTX 4060",
            "vram_mb": 8188,
            "sm_arch": "8.9",
            "driver_version": "550.54",
            "w4a16_version": "0.1.0",
            "supported_kv_dtypes": ["fp16"],
            "whitelisted_models": [self.model_id],
            "availability_policy": POLICY,
            "consent": {
                "wallet_address": self.wallet,
                "message": message,
                "signature": sign_personal_message(self.wallet_priv, message),
                "policy_sha256": digest,
                "issued_at": int(time.time()),
                "expires_at": expires,
            },
            "worker_id": "w-" + self.router_id,
        }
        status, registered = call(
            self.base, "PUT", f"/api/v1/inference/devices/{self.device_id}", body
        )
        if status != 200:
            raise AssertionError(registered)
        status, beat = call(
            self.base,
            "POST",
            "/api/v1/inference/heartbeat",
            {
                "device_id": self.device_id,
                "state": "READY_INFERENCE",
                "gpu_temp_c": 50,
                "vram_used_mb": 1024,
                "vram_total_mb": 8188,
                "active_requests": 0,
                "worker_id": "w-" + self.router_id,
            },
        )
        if status != 200:
            raise AssertionError(beat)
        self.worker_thread = threading.Thread(target=self._worker_loop, daemon=True)
        self.worker_thread.start()

    def _worker_loop(self):
        worker_id = "w-" + self.router_id
        while not self.worker_stop.is_set():
            status, leased = call(
                self.base,
                "POST",
                "/api/v1/inference/lease",
                {
                    "device_id": self.device_id,
                    "supported_models": [self.model_id],
                    "worker_id": worker_id,
                },
            )
            job = (leased or {}).get("job") if status == 200 else None
            if not job:
                time.sleep(0.05)
                continue
            text = "ok:" + self.router_id
            digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
            call(
                self.base,
                "POST",
                "/api/v1/inference/complete",
                {
                    "job_id": job["job_id"],
                    "device_id": self.device_id,
                    "status": "completed",
                    "output_text": text,
                    "output_sha256": digest,
                    "prompt_tokens": 2,
                    "completion_tokens": 1,
                    "worker_id": worker_id,
                },
            )


class GoldenVectorTests(unittest.TestCase):
    def test_golden_vectors_match_python(self):
        self.assertEqual(private_key_to_address(PAYER_KEY), GOLDEN_VECTOR_1["payer"])
        for vector in (GOLDEN_VECTOR_1, GOLDEN_VECTOR_2):
            struct_hash = voucher_struct_hash(
                chain_id=vector["chain_id"],
                escrow_contract=vector["escrow_contract"],
                channel_id=vector["channel_id"],
                payer=vector["payer"],
                payee=vector["payee"],
                nonce=vector["nonce"],
                cumulative_amount_wei=vector["cumulative_amount_wei"],
                expires_at=vector["expires_at"],
            )
            digest = voucher_eip191_digest(struct_hash)
            self.assertEqual("0x" + struct_hash.hex(), vector["struct_hash"])
            self.assertEqual("0x" + digest.hex(), vector["digest"])
            self.assertEqual(sign_voucher(PAYER_KEY, vector), vector["signature"])


class FederationV2Tests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="scdo-v2-")
        os.environ["COORD_FEDERATION_ALLOW_LOOPBACK"] = "1"
        os.environ["COORD_INVOKE_WAIT_SEC"] = "6"
        os.environ["COORD_FEDERATION_FORWARD_TIMEOUT"] = "15"
        os.environ["COORD_ESCROW_CONTRACT"] = DUMMY_ESCROW
        self.nodes = []

    def tearDown(self):
        for node in self.nodes:
            node.close()
        for key in (
            "COORD_FEDERATION_ALLOW_LOOPBACK",
            "COORD_INVOKE_WAIT_SEC",
            "COORD_FEDERATION_FORWARD_TIMEOUT",
            "COORD_ESCROW_CONTRACT",
        ):
            os.environ.pop(key, None)
        shutil.rmtree(self.tmp, ignore_errors=True)

    def node(self, router_id):
        item = CoordinatorNode(router_id, self.tmp)
        self.nodes.append(item)
        return item

    def test_peer_register_list_gossip_and_ssrf(self):
        local = self.node("router-a")
        peer = self.node("router-b")
        status, registered = call(
            local.base, "POST", "/api/v1/federation/peers/register", peer.descriptor()
        )
        self.assertEqual(status, 200, registered)
        status, listed = call(local.base, "GET", "/api/v1/federation/peers")
        self.assertEqual(status, 200, listed)
        self.assertEqual(listed["peers"][0]["router_id"], "router-b")
        gossip = peer.descriptor(kind="Gossip", workers=3, price=7)
        status, beat = call(local.base, "POST", "/api/v1/federation/gossip", gossip)
        self.assertEqual(status, 200, beat)
        self.assertEqual(beat["peer"]["online_workers"], 3)
        with self.assertRaises(Exception):
            validate_peer_url("file:///etc/passwd", allow_loopback=False)
        status, denied = call(
            local.base,
            "POST",
            "/api/v1/federation/peers/register",
            {
                **peer.descriptor(),
                "base_url": "file:///tmp/peer",
            },
        )
        self.assertEqual(status, 400, denied)

    def test_two_router_invoke_and_loop_guards(self):
        router_a = self.node("router-a")
        router_b = self.node("router-b")
        router_b.serve_model()
        status, registered = call(
            router_a.base,
            "POST",
            "/api/v1/federation/peers/register",
            router_b.descriptor(),
        )
        self.assertEqual(status, 200, registered)
        status, invoked = call(
            router_a.base,
            "POST",
            "/api/v1/inference/invoke",
            {
                "model_id": "mock-w4a16",
                "lora_id": None,
                "openai_payload": {"messages": [{"role": "user", "content": "hi"}]},
                "max_tokens": 32,
                "trace_id": "tr-ab",
                "hop_count": 0,
                "max_hops": 3,
                "visited_routers": [],
                "budget_cap_wei": 0,
                "voucher": None,
                "worker_id": "wallet-a",
            },
        )
        self.assertEqual(status, 200, invoked)
        self.assertEqual(invoked["trace_id"], "tr-ab")
        self.assertEqual(invoked["status"], "completed")
        self.assertEqual(invoked["result"]["output_text"], "ok:router-b")
        status, looped = call(
            router_a.base,
            "POST",
            "/api/v1/inference/invoke",
            {
                "model_id": "mock-w4a16",
                "openai_payload": {"messages": []},
                "trace_id": "tr-loop",
                "hop_count": 0,
                "max_hops": 3,
                "visited_routers": ["router-a"],
                "worker_id": "wallet-a",
            },
        )
        self.assertEqual(status, 400, looped)
        status, deep = call(
            router_a.base,
            "POST",
            "/api/v1/inference/invoke",
            {
                "model_id": "mock-w4a16",
                "openai_payload": {"messages": []},
                "trace_id": "tr-hops",
                "hop_count": 3,
                "max_hops": 3,
                "visited_routers": [],
                "worker_id": "wallet-a",
            },
        )
        self.assertEqual(status, 400, deep)

    def test_three_router_a_b_c_invoke(self):
        router_a = self.node("router-a")
        router_b = self.node("router-b")
        router_c = self.node("router-c")
        router_c.serve_model()
        status, _ = call(
            router_b.base,
            "POST",
            "/api/v1/federation/peers/register",
            router_c.descriptor(),
        )
        self.assertEqual(status, 200)
        status, _ = call(
            router_a.base,
            "POST",
            "/api/v1/federation/peers/register",
            router_b.descriptor(models=["other-model"], workers=0),
        )
        self.assertEqual(status, 200)
        # B does not serve the model locally, but must advertise it to A after
        # learning C. Re-register B on A with the forwarded model list.
        status, _ = call(
            router_a.base,
            "POST",
            "/api/v1/federation/gossip",
            router_b.descriptor(kind="Gossip", models=["mock-w4a16"], workers=1),
        )
        self.assertEqual(status, 200)
        status, invoked = call(
            router_a.base,
            "POST",
            "/api/v1/inference/invoke",
            {
                "model_id": "mock-w4a16",
                "openai_payload": {"messages": [{"role": "user", "content": "abc"}]},
                "trace_id": "tr-abc",
                "hop_count": 0,
                "max_hops": 3,
                "visited_routers": [],
                "worker_id": "wallet-a",
            },
        )
        self.assertEqual(status, 200, invoked)
        self.assertEqual(invoked["status"], "completed")
        self.assertEqual(invoked["result"]["output_text"], "ok:router-c")
        self.assertGreaterEqual(invoked["hop_count"], 2)

    def test_failover_to_next_peer(self):
        router_a = self.node("router-a")
        router_b = self.node("router-b")
        router_b.serve_model()
        fail = ThreadingHTTPServer(("127.0.0.1", 0), FailHandler)
        thread = threading.Thread(target=fail.serve_forever, daemon=True)
        thread.start()
        try:
            bad = {
                "router_id": "router-bad",
                "base_url": f"http://127.0.0.1:{fail.server_address[1]}",
                "router_address": router_b.address,
                "models": ["mock-w4a16"],
                "price_per_1k_wei": 1,
                "online_workers": 1,
                "avg_latency_ms": 1,
                "timestamp": int(time.time()),
            }
            bad["signature"] = sign_personal_message(
                router_b.priv, canonical_peer_message(bad, kind="Register")
            )
            status, registered = call(
                router_a.base, "POST", "/api/v1/federation/peers/register", bad
            )
            self.assertEqual(status, 200, registered)
            status, registered = call(
                router_a.base,
                "POST",
                "/api/v1/federation/peers/register",
                router_b.descriptor(price=9),
            )
            self.assertEqual(status, 200, registered)
            status, invoked = call(
                router_a.base,
                "POST",
                "/api/v1/inference/invoke",
                {
                    "model_id": "mock-w4a16",
                    "openai_payload": {"messages": [{"role": "user", "content": "fo"}]},
                    "trace_id": "tr-fail",
                    "worker_id": "wallet-a",
                },
            )
            self.assertEqual(status, 200, invoked)
            self.assertEqual(invoked["result"]["output_text"], "ok:router-b")
        finally:
            fail.shutdown()
            fail.server_close()

    def test_vouchers_monotonic_and_net_settlement(self):
        node = self.node("router-pay")
        payer = private_key_to_address(PAYER_KEY)
        payee = private_key_to_address(PAYEE_KEY)
        third_key = (3).to_bytes(32, "big")
        third = private_key_to_address(third_key)
        status, recorded = call(
            node.base,
            "POST",
            "/api/v1/admin/escrow/balances",
            {"payer": payer, "balance_wei": 1000},
        )
        self.assertEqual(status, 200, recorded)
        first = {
            "channel_id": "0x" + "aa" * 32,
            "payer": payer,
            "payee": payee,
            "nonce": 1,
            "cumulative_amount_wei": 100,
            "expires_at": int(time.time()) + 600,
            "chain_id": 5680,
            "escrow_contract": DUMMY_ESCROW,
        }
        first["signature"] = sign_voucher(PAYER_KEY, first)
        status, accepted = call(node.base, "POST", "/api/v1/vouchers/submit", first)
        self.assertEqual(status, 200, accepted)
        self.assertEqual(accepted["delta_wei"], 100)
        status, replay = call(node.base, "POST", "/api/v1/vouchers/submit", first)
        self.assertEqual(status, 409, replay)
        second = dict(first)
        second["nonce"] = 2
        second["cumulative_amount_wei"] = 100
        second["signature"] = sign_voucher(PAYER_KEY, second)
        status, rolled = call(node.base, "POST", "/api/v1/vouchers/submit", second)
        self.assertEqual(status, 409, rolled)
        over = dict(first)
        over["nonce"] = 2
        over["cumulative_amount_wei"] = 5000
        over["signature"] = sign_voucher(PAYER_KEY, over)
        status, capped = call(node.base, "POST", "/api/v1/vouchers/submit", over)
        self.assertEqual(status, 402, capped)
        bc = {
            "channel_id": "0x" + "bb" * 32,
            "payer": payee,
            "payee": third,
            "nonce": 1,
            "cumulative_amount_wei": 60,
            "expires_at": int(time.time()) + 600,
            "chain_id": 5680,
            "escrow_contract": DUMMY_ESCROW,
        }
        bc["signature"] = sign_voucher(PAYEE_KEY, bc)
        status, accepted_bc = call(node.base, "POST", "/api/v1/vouchers/submit", bc)
        self.assertEqual(status, 200, accepted_bc)
        status, balance = call(
            node.base, "GET", f"/api/v1/vouchers/balance?address={payee}"
        )
        self.assertEqual(status, 200, balance)
        self.assertEqual(balance["total_receivable_wei"], 100)
        self.assertEqual(balance["total_payable_wei"], 60)
        status, net = call(node.base, "POST", "/api/v1/vouchers/net-settlement", {})
        self.assertEqual(status, 200, net)
        positions = {item["address"]: item["net_wei"] for item in net["positions"]}
        self.assertEqual(positions[payer], -100)
        self.assertEqual(positions[payee], 40)
        self.assertEqual(positions[third], 60)
        self.assertTrue(net["transfers"])
        self.assertTrue(net["claim_ready"])

    def test_disabled_device_rebind_to_new_worker(self):
        node = self.node("router-rebind")
        first_priv = fresh_key()
        first_addr = private_key_to_address(first_priv)
        second_priv = fresh_key()
        second_addr = private_key_to_address(second_priv)
        device_priv = fresh_key()
        device_addr = private_key_to_address(device_priv)
        device_id = "dev-shared"

        def body_for(wallet_priv, wallet_addr, worker_id):
            digest = canonical_policy_sha256(POLICY)
            expires = int(time.time()) + 600
            message = consent_message(device_id, device_addr, digest, expires)
            return {
                "device_address": device_addr,
                "gpu_uuid": "GPU-SHARED",
                "gpu_model": "NVIDIA GeForce RTX 4060",
                "vram_mb": 8188,
                "sm_arch": "8.9",
                "driver_version": "550.54",
                "w4a16_version": "0.1.0",
                "supported_kv_dtypes": ["fp16"],
                "whitelisted_models": ["mock-w4a16"],
                "availability_policy": POLICY,
                "consent": {
                    "wallet_address": wallet_addr,
                    "message": message,
                    "signature": sign_personal_message(wallet_priv, message),
                    "policy_sha256": digest,
                    "issued_at": int(time.time()),
                    "expires_at": expires,
                },
                "worker_id": worker_id,
            }

        status, registered = call(
            node.base,
            "PUT",
            f"/api/v1/inference/devices/{device_id}",
            body_for(first_priv, first_addr, "worker-a"),
        )
        self.assertEqual(status, 200, registered)
        status, denied = call(
            node.base,
            "PUT",
            f"/api/v1/inference/devices/{device_id}",
            body_for(second_priv, second_addr, "worker-b"),
        )
        self.assertEqual(status, 403, denied)
        status, disabled = call(
            node.base,
            "POST",
            "/api/v1/inference/disable",
            {"reason": "switch", "worker_id": "worker-a"},
        )
        self.assertEqual(status, 200, disabled)
        status, rebound = call(
            node.base,
            "PUT",
            f"/api/v1/inference/devices/{device_id}",
            body_for(second_priv, second_addr, "worker-b"),
        )
        self.assertEqual(status, 200, rebound)
        self.assertEqual(rebound["worker_id"], "worker-b")
        self.assertIs(rebound["disabled"], False)


class AgentFixTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="scdo-v2-agent-")
        os.environ["SCDO_GPU_AGENT_MOCK_GPU"] = "1"
        os.environ["SCDO_GPU_AGENT_MOCK_RUNTIME"] = "1"
        os.environ["SCDO_GPU_AGENT_SKIP_PIP"] = "1"
        os.environ["SCDO_GPU_AGENT_HOME"] = os.path.join(self.tmp, "data")

    def tearDown(self):
        for key in (
            "SCDO_GPU_AGENT_MOCK_GPU",
            "SCDO_GPU_AGENT_MOCK_RUNTIME",
            "SCDO_GPU_AGENT_SKIP_PIP",
            "SCDO_GPU_AGENT_HOME",
        ):
            os.environ.pop(key, None)
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_8188_mib_gpu_allows_6144_cap(self):
        gpu = {
            "gpu_uuid": "GPU-4060",
            "gpu_model": "NVIDIA GeForce RTX 4060",
            "vram_mb": 8188,
            "sm_arch": "8.9",
            "driver_version": "550.54",
            "gpu_temp_c": 42.0,
            "vram_used_mb": 512,
        }
        agent = GpuAgent(
            data_dir=os.path.join(self.tmp, "vram-ok"),
            probe=GpuProbe(hook=lambda: dict(gpu)),
        )
        agent.install_runtime({"target_version": "0.1.0"})
        agent._check_policy_limits(gpu, POLICY)

    def test_install_runtime_missing_ensurepip(self):
        os.environ.pop("SCDO_GPU_AGENT_MOCK_RUNTIME", None)
        agent = GpuAgent(
            data_dir=os.path.join(self.tmp, "nopip"),
            probe=GpuProbe(hook=lambda: {"vram_mb": 8188, "gpu_temp_c": 40}),
        )

        def fake_run(argv, **kwargs):
            class Result:
                returncode = 1
                stdout = ""
                stderr = "ensurepip is not available"

            if argv[:3] == [sys.executable, "-m", "venv"] and "--without-pip" not in argv:
                return Result()
            Result.returncode = 1
            Result.stderr = "venv failed"
            return Result()

        with patch("agent.scdo_gpu_agent.shutil.which", return_value=None), patch(
            "agent.scdo_gpu_agent.subprocess.run", side_effect=fake_run
        ):
            with self.assertRaises(Exception) as ctx:
                agent.install_runtime({"target_version": "0.1.0"})
        self.assertEqual(ctx.exception.code, "ERR_RUNTIME_MISSING")
        self.assertIn("ensurepip", ctx.exception.message)

    def test_invoke_ipc_and_shutdown(self):
        os.environ["COORD_FEDERATION_ALLOW_LOOPBACK"] = "1"
        os.environ["COORD_INVOKE_WAIT_SEC"] = "8"
        tmp = tempfile.mkdtemp(prefix="scdo-v2-invoke-")
        node = CoordinatorNode("router-local", tmp)
        node.serve_model()
        sock_path = os.path.join(self.tmp, "agent.sock")
        agent = GpuAgent(
            data_dir=os.path.join(self.tmp, "ipc"),
            probe=GpuProbe(
                hook=lambda: {
                    "gpu_uuid": "GPU-MOCK",
                    "gpu_model": "RTX",
                    "vram_mb": 8188,
                    "sm_arch": "8.9",
                    "driver_version": "550",
                    "gpu_temp_c": 40,
                    "vram_used_mb": 100,
                }
            ),
        )
        shutdown = threading.Event()
        server = UnixSocketServer(sock_path, agent, shutdown)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        deadline = time.time() + 3
        while time.time() < deadline and not os.path.exists(sock_path):
            time.sleep(0.02)
        try:
            sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            sock.settimeout(15)
            sock.connect(sock_path)
            payload = {
                "id": "1",
                "method": "invoke",
                "params": {
                    "model_id": "mock-w4a16",
                    "messages": [{"role": "user", "content": "wallet-a"}],
                    "max_tokens": 16,
                    "max_hops": 3,
                    "budget_cap_wei": 0,
                    "coordinator_url": node.base,
                },
            }
            sock.sendall((json.dumps(payload) + "\n").encode("utf-8"))
            buf = b""
            while b"\n" not in buf:
                chunk = sock.recv(4096)
                if not chunk:
                    break
                buf += chunk
            sock.close()
            reply = json.loads(buf.decode("utf-8"))
            self.assertTrue(reply["ok"], reply)
            self.assertEqual(reply["result"]["status"], "completed")
            sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            sock.settimeout(5)
            sock.connect(sock_path)
            sock.sendall(b'{"id":"2","method":"shutdown","params":{}}\n')
            buf = b""
            while b"\n" not in buf:
                chunk = sock.recv(4096)
                if not chunk:
                    break
                buf += chunk
            sock.close()
            down = json.loads(buf.decode("utf-8"))
            self.assertTrue(down["ok"], down)
            self.assertTrue(down["result"]["shutting_down"])
            thread.join(timeout=2)
            self.assertFalse(thread.is_alive())
        finally:
            shutdown.set()
            node.close()
            os.environ.pop("COORD_FEDERATION_ALLOW_LOOPBACK", None)
            os.environ.pop("COORD_INVOKE_WAIT_SEC", None)
            shutil.rmtree(tmp, ignore_errors=True)

    def test_windows_named_pipe_wakeup_is_noop_off_windows(self):
        self.assertFalse(wake_named_pipe(r"\\.\pipe\scdo-gpu-agent-test"))
        agent = GpuAgent(
            data_dir=os.path.join(self.tmp, "halt"),
            probe=GpuProbe(hook=lambda: {"vram_mb": 8188, "gpu_temp_c": 40}),
        )
        with patch("agent.scdo_gpu_agent.os.name", "nt"), patch(
            "agent.scdo_gpu_agent.wake_named_pipe", return_value=True
        ) as wake:
            result = agent.shutdown({})
        self.assertTrue(result["shutting_down"])
        wake.assert_called()


if __name__ == "__main__":
    unittest.main()
