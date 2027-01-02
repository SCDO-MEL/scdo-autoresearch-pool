"""v2.1 escrow readout, claim calldata, federation bootstrap, dashboard, and LoRA."""
from __future__ import annotations

import json
import os
import sys
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "coordinator"))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))

import app as coord  # noqa: E402
from coord_harness import LiveCoordinator, json_exchange  # noqa: E402
from dashboard import DASHBOARD_HTML  # noqa: E402
from escrow_settle import (  # noqa: E402
    CLAIM_VOUCHER_SIGNATURE,
    encode_claim_voucher_calldata,
    read_escrow_summary,
    selector,
)
from ethsig import private_key_to_address  # noqa: E402
from federation import announce_to_bootstrap_peers  # noqa: E402
from keccak import keccak256  # noqa: E402
from vouchers import sign_voucher  # noqa: E402
from agent.scdo_gpu_agent import GpuAgent, GpuProbe  # noqa: E402

GOLDEN = json.loads(
    open(os.path.join(ROOT, "tests", "fixtures", "voucher_golden_vectors.json"), encoding="utf-8").read()
)
VECTOR = GOLDEN["vectors"][0]
PAYER_KEY = int(GOLDEN["payer_scalar"]).to_bytes(32, "big")
DEPLOYMENT = os.path.join(ROOT, "contracts", "deployments", "shard0-5680-compute-escrow.json")
FORBIDDEN_DOM = ("innerHTML", "insertAdjacentHTML", "eval(", "new Function")
MOCK_GPU = {
    "gpu_uuid": "GPU-v21",
    "gpu_model": "NVIDIA GeForce RTX 4060",
    "vram_mb": 8188,
    "sm_arch": "8.9",
    "driver_version": "550.54",
    "gpu_temp_c": 50,
    "vram_used_mb": 1024,
}


class MockRpcHandler(BaseHTTPRequestHandler):
    tvl_wei = 123456
    block_number = 654592
    withdraw_delay = 3600
    chain_id = 5680

    def log_message(self, fmt, *args):
        return

    def do_POST(self):
        length = int(self.headers.get("Content-Length") or "0")
        raw = self.rfile.read(length) if length else b"{}"
        payload = json.loads(raw.decode("utf-8") or "{}")
        method = payload.get("method")
        if method == "eth_getBalance":
            result = hex(self.tvl_wei)
        elif method == "eth_blockNumber":
            result = hex(self.block_number)
        elif method == "eth_call":
            data = ((payload.get("params") or [{}])[0] or {}).get("data") or ""
            if data.startswith("0x0288a39c"):
                result = hex(self.withdraw_delay)
            elif data.startswith("0x5541a1c0"):
                result = hex(self.chain_id)
            else:
                result = "0x" + ("00" * 32)
        else:
            result = "0x0"
        body = json.dumps({"jsonrpc": "2.0", "id": 1, "result": result}).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


class RecordingW4A16Handler(BaseHTTPRequestHandler):
    last_payload = None

    def log_message(self, fmt, *args):
        return

    def do_POST(self):
        length = int(self.headers.get("Content-Length") or "0")
        raw = self.rfile.read(length) if length else b"{}"
        payload = json.loads(raw.decode("utf-8") or "{}")
        type(self).last_payload = payload
        body = {
            "id": "chatcmpl-v21",
            "choices": [{"message": {"role": "assistant", "content": "lora-ok"}}],
            "usage": {"prompt_tokens": 11, "completion_tokens": 5, "total_tokens": 16},
        }
        data = json.dumps(body).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


def _serve(handler):
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    return httpd


class DeploymentRecordTests(unittest.TestCase):
    def test_compute_escrow_deployment_record(self):
        with open(DEPLOYMENT, encoding="utf-8") as handle:
            record = json.load(handle)
        self.assertEqual(record["contract"], "SCDOComputeEscrow")
        self.assertEqual(record["network"], "scdo-shard0")
        self.assertEqual(record["chain_id"], 5680)
        self.assertEqual(record["rpc_url"], "https://scdo.com.au/rpc/0")
        self.assertEqual(record["address"], "0x5eEAACF0Fe11aB50343dCC5EEAf1C8cF9eD44123")
        self.assertEqual(
            record["tx_hash"],
            "0x5ef4c40451fa1a8ef8b06b3590b6bd131c8d68bd494f722e263e549c5bd64552",
        )
        self.assertEqual(record["block_number"], 654592)
        self.assertEqual(record["withdraw_delay_sec"], 3600)
        self.assertEqual(record["bytecode_sha256"], "2201c62618672443beee7b3cd4d0adcc884066682b7841f2b0c5e4155048a558")


class CalldataTests(unittest.TestCase):
    def test_claim_voucher_selector_and_abi_encoding(self):
        expected = keccak256(CLAIM_VOUCHER_SIGNATURE.encode("ascii"))[:4]
        self.assertEqual(selector(CLAIM_VOUCHER_SIGNATURE), expected)
        payload = dict(VECTOR)
        data = encode_claim_voucher_calldata(payload)
        self.assertTrue(data.startswith("0x" + expected.hex()))
        blob = bytes.fromhex(data[2:])
        self.assertEqual(blob[:4], expected)
        self.assertEqual(blob[4:36].hex(), VECTOR["channel_id"][2:])
        self.assertEqual(blob[36:68][-20:].hex(), VECTOR["payer"][2:])
        self.assertEqual(blob[68:100][-20:].hex(), VECTOR["payee"][2:])
        self.assertEqual(int.from_bytes(blob[100:132], "big"), VECTOR["nonce"])
        self.assertEqual(int.from_bytes(blob[132:164], "big"), VECTOR["cumulative_amount_wei"])
        self.assertEqual(int.from_bytes(blob[164:196], "big"), VECTOR["expires_at"])
        self.assertEqual(int.from_bytes(blob[196:228], "big"), 224)
        self.assertEqual(int.from_bytes(blob[228:260], "big"), 65)
        self.assertEqual(blob[260:325].hex(), VECTOR["signature"][2:])

    def test_offline_rpc_degrades_without_raising(self):
        summary = read_escrow_summary(
            "https://127.0.0.1:1",
            VECTOR["escrow_contract"],
            timeout=0.3,
        )
        self.assertFalse(summary["rpc_ok"])
        self.assertIsNone(summary["tvl_wei"])


class EscrowHttpTests(unittest.TestCase):
    def setUp(self):
        self.rpc = _serve(MockRpcHandler)
        os.environ["COORD_TEST_MODE"] = "1"
        os.environ["COORD_ESCROW_CONTRACT"] = VECTOR["escrow_contract"]
        os.environ["COORD_ESCROW_RPC_URL"] = f"http://127.0.0.1:{self.rpc.server_address[1]}"
        os.environ["COORD_ESCROW_RPC_TIMEOUT"] = "2"
        self.live = LiveCoordinator(coord, prefix="v21-escrow-").start()

    def tearDown(self):
        self.live.stop()
        self.rpc.shutdown()
        self.rpc.server_close()
        for key in (
            "COORD_TEST_MODE",
            "COORD_ESCROW_CONTRACT",
            "COORD_ESCROW_RPC_URL",
            "COORD_ESCROW_RPC_TIMEOUT",
        ):
            os.environ.pop(key, None)

    def test_escrow_status_and_prepare_claim(self):
        status, payload = json_exchange(self.live.base, "GET", "/api/v1/escrow/status")
        self.assertEqual(status, 200, payload)
        self.assertEqual(payload["chain_id"], 5680)
        self.assertEqual(payload["escrow_contract"], VECTOR["escrow_contract"])
        self.assertEqual(payload["rpc_url"], "redacted")
        self.assertTrue(payload["rpc_ok"])
        self.assertEqual(payload["tvl_wei"], MockRpcHandler.tvl_wei)
        self.assertEqual(payload["withdraw_delay_sec"], 3600)
        self.assertEqual(payload["block_number"], MockRpcHandler.block_number)
        self.assertEqual(payload["tracked_channels"], 0)

        voucher = {
            "channel_id": VECTOR["channel_id"],
            "payer": VECTOR["payer"],
            "payee": VECTOR["payee"],
            "nonce": 1,
            "cumulative_amount_wei": 1000,
            "expires_at": int(time.time()) + 600,
            "chain_id": 5680,
            "escrow_contract": VECTOR["escrow_contract"],
        }
        voucher["signature"] = sign_voucher(PAYER_KEY, voucher)
        status, accepted = json_exchange(self.live.base, "POST", "/api/v1/vouchers/submit", voucher)
        self.assertEqual(status, 200, accepted)

        status, prepared = json_exchange(
            self.live.base,
            "POST",
            "/api/v1/vouchers/prepare-claim",
            {"channel_id": VECTOR["channel_id"]},
        )
        self.assertEqual(status, 200, prepared)
        self.assertEqual(prepared["to"], VECTOR["escrow_contract"])
        self.assertEqual(prepared["chain_id"], 5680)
        self.assertEqual(prepared["data"], encode_claim_voucher_calldata(voucher))
        self.assertEqual(prepared["voucher"]["nonce"], 1)

        status, summary = json_exchange(self.live.base, "GET", "/api/v1/escrow/status")
        self.assertEqual(status, 200, summary)
        self.assertEqual(summary["tracked_channels"], 1)
        self.assertEqual(summary["pending_vouchers"], 1)
        self.assertEqual(summary["total_cumulative_wei"], 1000)


class EscrowAuthTests(unittest.TestCase):
    def setUp(self):
        from auth import AuthConfig

        os.environ["COORD_ESCROW_CONTRACT"] = VECTOR["escrow_contract"]
        auth = AuthConfig(
            admin_token="admin-token-v21",
            worker_tokens={"worker-token-v21": {"worker_id": "gpu-a", "operator": "ops"}},
            required=True,
        )
        self.live = LiveCoordinator(coord, auth=auth, prefix="v21-auth-").start()

    def tearDown(self):
        self.live.stop()
        os.environ.pop("COORD_ESCROW_CONTRACT", None)

    def test_prepare_claim_requires_worker_bearer_when_auth_on(self):
        status, denied = json_exchange(
            self.live.base,
            "POST",
            "/api/v1/vouchers/prepare-claim",
            {"channel_id": VECTOR["channel_id"]},
        )
        self.assertEqual(status, 401, denied)
        status, missing = json_exchange(
            self.live.base,
            "POST",
            "/api/v1/vouchers/prepare-claim",
            {"channel_id": VECTOR["channel_id"]},
            token="worker-token-v21",
        )
        self.assertEqual(status, 404, missing)


class DashboardFederationTests(unittest.TestCase):
    def test_dashboard_contains_v2_panel_and_escapes_via_textcontent(self):
        html = DASHBOARD_HTML
        self.assertIn("v2.0 Compute Pool &amp; Federation", html)
        self.assertIn("Federated Peer Routers", html)
        self.assertIn("On-Chain Escrow", html)
        self.assertIn("/api/v1/inference/status", html)
        self.assertIn("/api/v1/escrow/status", html)
        self.assertIn("textContent", html)
        self.assertIn("createElement", html)
        for needle in FORBIDDEN_DOM:
            self.assertNotIn(needle, html)
        os.environ["COORD_ESCROW_RPC_TIMEOUT"] = "0.4"
        os.environ["COORD_ESCROW_RPC_URL"] = "https://127.0.0.1:1"
        live = LiveCoordinator(coord, prefix="v21-dash-").start()
        try:
            status, payload = json_exchange(live.base, "GET", "/api/v1/inference/status")
            self.assertEqual(status, 200, payload)
            self.assertIn("online_gpus", payload)
            self.assertIn("federation", payload)
            status, escrow = json_exchange(live.base, "GET", "/api/v1/escrow/status")
            self.assertEqual(status, 200, escrow)
            self.assertIn("escrow_contract", escrow)
            self.assertIn("tracked_channels", escrow)
        finally:
            live.stop()
            os.environ.pop("COORD_ESCROW_RPC_TIMEOUT", None)
            os.environ.pop("COORD_ESCROW_RPC_URL", None)


class FederationBootstrapTests(unittest.TestCase):
    def setUp(self):
        os.environ["COORD_FEDERATION_ALLOW_LOOPBACK"] = "1"
        os.environ["COORD_TEST_MODE"] = "1"
        self.local = LiveCoordinator(coord, prefix="v21-boot-a-").start()
        self.peer = LiveCoordinator(coord, prefix="v21-boot-b-").start()
        self.key_dir = tempfile.mkdtemp(prefix="v21-key-")
        self.key_path = os.path.join(self.key_dir, "router.key")
        self.priv = (7).to_bytes(32, "big")
        with open(self.key_path, "w", encoding="utf-8") as handle:
            handle.write(self.priv.hex())
        os.environ["COORD_ROUTER_KEY_FILE"] = self.key_path
        os.environ["COORD_ROUTER_PUBLIC_URL"] = self.local.base
        self.local.httpd.store.federation.router_id = "router-local"
        self.peer.httpd.store.federation.router_id = "router-peer"

    def tearDown(self):
        self.local.stop()
        self.peer.stop()
        for key in (
            "COORD_FEDERATION_ALLOW_LOOPBACK",
            "COORD_TEST_MODE",
            "COORD_ROUTER_KEY_FILE",
            "COORD_ROUTER_PUBLIC_URL",
        ):
            os.environ.pop(key, None)
        try:
            os.remove(self.key_path)
        except OSError:
            pass
        os.rmdir(self.key_dir)

    def test_announce_to_bootstrap_peers_registers_signed_descriptor(self):
        results = announce_to_bootstrap_peers(
            self.local.httpd.store,
            peers=[self.peer.base],
            private_key=self.priv,
            public_url=self.local.base,
            kind="Register",
        )
        self.assertEqual(len(results), 1)
        self.assertTrue(results[0]["ok"], results)
        status, listed = json_exchange(self.peer.base, "GET", "/api/v1/federation/peers")
        self.assertEqual(status, 200, listed)
        self.assertEqual(listed["peers"][0]["router_id"], "router-local")
        self.assertEqual(
            listed["peers"][0]["router_address"],
            private_key_to_address(self.priv),
        )
        gossip = announce_to_bootstrap_peers(
            self.local.httpd.store,
            peers=[self.peer.base],
            private_key=self.priv,
            public_url=self.local.base,
            kind="Gossip",
        )
        self.assertTrue(gossip[0]["ok"], gossip)


class GpuAgentLoraTests(unittest.TestCase):
    def setUp(self):
        RecordingW4A16Handler.last_payload = None
        self.httpd = _serve(RecordingW4A16Handler)
        self.tmp = tempfile.mkdtemp(prefix="v21-agent-")
        self.agent = GpuAgent(
            data_dir=self.tmp,
            probe=GpuProbe(hook=lambda: dict(MOCK_GPU)),
            w4a16_url=f"http://127.0.0.1:{self.httpd.server_address[1]}",
        )

    def tearDown(self):
        self.httpd.shutdown()
        self.httpd.server_close()

    def test_lora_id_passthrough_and_usage_accounting(self):
        result = self.agent._forward_job(
            {
                "job_id": "inf_lora",
                "model_id": "mock-w4a16",
                "lora_id": "chat-v2",
                "max_tokens": 32,
                "openai_payload": {
                    "messages": [{"role": "user", "content": "hello lora"}],
                },
            }
        )
        payload = RecordingW4A16Handler.last_payload
        self.assertEqual(payload["lora_id"], "chat-v2")
        self.assertEqual(payload["model"], "mock-w4a16:chat-v2")
        self.assertEqual(result["prompt_tokens"], 11)
        self.assertEqual(result["completion_tokens"], 5)
        self.assertEqual(result["total_tokens"], 16)
        self.assertGreaterEqual(result["elapsed_ms"], 0)
        self.assertGreaterEqual(result["tok_per_sec"], 0)
        self.assertEqual(result["output_text"], "lora-ok")

    def test_usage_falls_back_when_openai_usage_is_absent(self):
        class BareHandler(RecordingW4A16Handler):
            def do_POST(self):
                length = int(self.headers.get("Content-Length") or "0")
                raw = self.rfile.read(length) if length else b"{}"
                type(self).last_payload = json.loads(raw.decode("utf-8") or "{}")
                body = {
                    "choices": [{"message": {"role": "assistant", "content": "two words"}}],
                }
                data = json.dumps(body).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        self.httpd.shutdown()
        self.httpd.server_close()
        self.httpd = _serve(BareHandler)
        self.agent.w4a16_url = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        result = self.agent._forward_job(
            {
                "model_id": "mock-w4a16",
                "openai_payload": {"messages": [{"role": "user", "content": "hello there"}]},
            }
        )
        self.assertEqual(result["prompt_tokens"], 2)
        self.assertEqual(result["completion_tokens"], 2)
        self.assertEqual(result["total_tokens"], 4)
        self.assertNotIn("lora_id", BareHandler.last_payload)


if __name__ == "__main__":
    unittest.main()
