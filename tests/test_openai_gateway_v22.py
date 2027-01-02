"""v2.2 OpenAI-compatible models list, chat completions, and SSE streaming."""
from __future__ import annotations

import hashlib
import json
import os
import secrets
import sys
import threading
import time
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "coordinator"))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))

import app as coord  # noqa: E402
from auth import AuthConfig  # noqa: E402
from coord_harness import LiveCoordinator, exchange, json_exchange  # noqa: E402
from dashboard import DASHBOARD_HTML  # noqa: E402
from ethsig import private_key_to_address, sign_personal_message  # noqa: E402
from federation import canonical_peer_message  # noqa: E402
from inference import canonical_policy_sha256  # noqa: E402

POLICY = {
    "idle_return_sec": 45,
    "max_batch_size": 4,
    "max_temp_c": 80,
    "max_vram_mb": 6144,
    "mode": "manual",
    "schedule": {
        "days": [1, 2, 3, 4, 5, 6, 7],
        "end_hhmm": "23:59",
        "start_hhmm": "00:00",
        "tz": "UTC",
    },
}
_N = 0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFEBAAEDCE6AF48A03BBFD25E8CD0364141


def _secp_key():
    raw = secrets.token_bytes(32)
    scalar = int.from_bytes(raw, "big")
    while scalar < 1 or scalar >= _N:
        raw = secrets.token_bytes(32)
        scalar = int.from_bytes(raw, "big")
    return raw


def _header(headers, name):
    for key, value in (headers or {}).items():
        if key.lower() == name.lower():
            return value
    return None


def _sse_frames(raw):
    text = raw.decode("utf-8") if isinstance(raw, (bytes, bytearray)) else str(raw)
    frames = []
    saw_done = False
    for block in text.split("\n\n"):
        line = block.strip()
        if not line:
            continue
        if not line.startswith("data:"):
            raise AssertionError("SSE frame missing data prefix: " + line)
        payload = line[5:].strip()
        if payload == "[DONE]":
            saw_done = True
            continue
        frames.append(json.loads(payload))
    return frames, saw_done


class InferenceNode:
    """Loopback coordinator plus an optional pull worker for one model."""

    def __init__(self, router_id, model_id="mock-w4a16", auth=None):
        self.router_id = router_id
        self.model_id = model_id
        self.live = LiveCoordinator(coord, auth=auth, prefix="oai-" + router_id + "-")
        self.stop = threading.Event()
        self.thread = None
        self.last_job = None
        self.wallet_key = _secp_key()
        self.device_key = _secp_key()
        self.router_key = _secp_key()
        self.wallet = private_key_to_address(self.wallet_key)
        self.device_address = private_key_to_address(self.device_key)
        self.router_address = private_key_to_address(self.router_key)
        self.device_id = "gpu-" + router_id
        self.worker_id = "worker-" + router_id
        self.reply = "ok:" + router_id

    def start(self):
        self.live.start()
        store = self.live.httpd.store
        store.federation.router_id = self.router_id
        store.federation.router_address = self.router_address
        store.federation.allow_loopback = True
        return self

    def close(self):
        self.stop.set()
        if self.thread is not None:
            self.thread.join(timeout=2)
        self.live.stop()

    @property
    def base(self):
        return self.live.base

    def descriptor(self, models=None, workers=1, price=11):
        body = {
            "router_id": self.router_id,
            "base_url": self.base,
            "router_address": self.router_address,
            "models": list(models or [self.model_id]),
            "price_per_1k_wei": price,
            "online_workers": workers,
            "avg_latency_ms": 4,
            "timestamp": int(time.time()),
        }
        body["signature"] = sign_personal_message(
            self.router_key, canonical_peer_message(body, kind="Register")
        )
        return body

    def advertise(self, models=None):
        advertised = list(models or [self.model_id])
        digest = canonical_policy_sha256(POLICY)
        expires = int(time.time()) + 600
        message = "\n".join(
            [
                "SCDO Inference Device Consent",
                "Device ID: " + self.device_id,
                "Device Address: " + self.device_address,
                "Policy SHA-256: " + digest,
                "Expires: " + str(expires),
            ]
        )
        status, registered = json_exchange(
            self.base,
            "PUT",
            "/api/v1/inference/devices/" + self.device_id,
            {
                "device_address": self.device_address,
                "gpu_uuid": "GPU-" + self.router_id,
                "gpu_model": "NVIDIA GeForce RTX 4060",
                "vram_mb": 8188,
                "sm_arch": "8.9",
                "driver_version": "550.54",
                "w4a16_version": "0.1.0",
                "supported_kv_dtypes": ["fp16"],
                "whitelisted_models": advertised,
                "availability_policy": POLICY,
                "worker_id": self.worker_id,
                "consent": {
                    "wallet_address": self.wallet,
                    "policy_sha256": digest,
                    "issued_at": int(time.time()),
                    "expires_at": expires,
                    "message": message,
                    "signature": sign_personal_message(self.wallet_key, message),
                },
            },
        )
        if status != 200:
            raise AssertionError(registered)
        status, beat = json_exchange(
            self.base,
            "POST",
            "/api/v1/inference/heartbeat",
            {
                "device_id": self.device_id,
                "state": "READY_INFERENCE",
                "gpu_temp_c": 48,
                "vram_used_mb": 900,
                "vram_total_mb": 8188,
                "active_requests": 0,
                "worker_id": self.worker_id,
            },
        )
        if status != 200:
            raise AssertionError(beat)
        self.thread = threading.Thread(target=self._pull_loop, args=(advertised,), daemon=True)
        self.thread.start()

    def _pull_loop(self, advertised):
        while not self.stop.is_set():
            status, leased = json_exchange(
                self.base,
                "POST",
                "/api/v1/inference/lease",
                {
                    "device_id": self.device_id,
                    "supported_models": advertised,
                    "worker_id": self.worker_id,
                },
            )
            job = (leased or {}).get("job") if status == 200 else None
            if not job:
                time.sleep(0.04)
                continue
            self.last_job = job
            digest = hashlib.sha256(self.reply.encode("utf-8")).hexdigest()
            json_exchange(
                self.base,
                "POST",
                "/api/v1/inference/complete",
                {
                    "job_id": job["job_id"],
                    "device_id": self.device_id,
                    "status": "completed",
                    "output_text": self.reply,
                    "output_sha256": digest,
                    "prompt_tokens": 3,
                    "completion_tokens": 2,
                    "worker_id": self.worker_id,
                },
            )


class OpenAIGatewayV22Tests(unittest.TestCase):
    def setUp(self):
        os.environ["COORD_FEDERATION_ALLOW_LOOPBACK"] = "1"
        os.environ["COORD_INVOKE_WAIT_SEC"] = "6"
        os.environ["COORD_FEDERATION_FORWARD_TIMEOUT"] = "15"
        os.environ["COORD_PRICE_PER_1K_WEI"] = "9"
        self.nodes = []

    def tearDown(self):
        for node in self.nodes:
            node.close()
        for key in (
            "COORD_FEDERATION_ALLOW_LOOPBACK",
            "COORD_INVOKE_WAIT_SEC",
            "COORD_FEDERATION_FORWARD_TIMEOUT",
            "COORD_PRICE_PER_1K_WEI",
        ):
            os.environ.pop(key, None)

    def node(self, router_id, **kwargs):
        item = InferenceNode(router_id, **kwargs).start()
        self.nodes.append(item)
        return item

    def test_dashboard_shows_openai_endpoint_badges(self):
        self.assertIn("GET /v1/models", DASHBOARD_HTML)
        self.assertIn("POST /v1/chat/completions", DASHBOARD_HTML)

    def test_models_aggregates_local_and_federated_peers(self):
        local = self.node("router-a")
        peer = self.node("router-b", model_id="scdo-tiny-chat")
        local.advertise(["mock-w4a16"])
        status, registered = json_exchange(
            local.base, "POST", "/api/v1/federation/peers/register", peer.descriptor(price=5, workers=2)
        )
        self.assertEqual(status, 200, registered)
        status, listed = json_exchange(local.base, "GET", "/v1/models")
        self.assertEqual(status, 200, listed)
        self.assertEqual(listed["object"], "list")
        by_id = {item["id"]: item for item in listed["data"]}
        self.assertIn("mock-w4a16", by_id)
        self.assertIn("scdo-tiny-chat", by_id)
        local_model = by_id["mock-w4a16"]
        self.assertEqual(local_model["object"], "model")
        self.assertEqual(local_model["owned_by"], "scdo-compute-pool")
        self.assertIn("router-a", local_model["scdo_meta"]["routers"])
        self.assertEqual(local_model["scdo_meta"]["min_price_per_1k_wei"], 9)
        self.assertGreaterEqual(local_model["scdo_meta"]["online_workers"], 1)
        peer_model = by_id["scdo-tiny-chat"]
        self.assertIn("router-b", peer_model["scdo_meta"]["routers"])
        self.assertEqual(peer_model["scdo_meta"]["min_price_per_1k_wei"], 5)
        self.assertEqual(peer_model["scdo_meta"]["online_workers"], 2)

    def test_chat_completions_local_and_federated_lora(self):
        local = self.node("router-local")
        local.advertise()
        status, completion = json_exchange(
            local.base,
            "POST",
            "/v1/chat/completions",
            {
                "model": "mock-w4a16:demo-lora",
                "messages": [{"role": "user", "content": "hello pool"}],
                "max_tokens": 32,
                "temperature": 0.2,
            },
        )
        self.assertEqual(status, 200, completion)
        self.assertTrue(str(completion["id"]).startswith("chatcmpl-"))
        self.assertEqual(completion["object"], "chat.completion")
        self.assertEqual(completion["choices"][0]["message"]["role"], "assistant")
        self.assertEqual(completion["choices"][0]["message"]["content"], "ok:router-local")
        self.assertEqual(completion["choices"][0]["finish_reason"], "stop")
        self.assertEqual(completion["usage"]["prompt_tokens"], 3)
        self.assertEqual(completion["usage"]["completion_tokens"], 2)
        self.assertEqual(completion["usage"]["total_tokens"], 5)
        self.assertEqual(completion["scdo_routing"]["routed_via"], "router-local")
        self.assertEqual(completion["scdo_routing"]["hop_count"], 0)
        self.assertTrue(completion["scdo_routing"]["trace_id"])
        self.assertEqual((local.last_job or {}).get("lora_id"), "demo-lora")

        router_a = self.node("router-a")
        router_b = self.node("router-b")
        router_b.advertise()
        status, registered = json_exchange(
            router_a.base, "POST", "/api/v1/federation/peers/register", router_b.descriptor()
        )
        self.assertEqual(status, 200, registered)
        status, hopped = json_exchange(
            router_a.base,
            "POST",
            "/v1/chat/completions",
            {
                "model": "mock-w4a16",
                "messages": [{"role": "user", "content": "hop please"}],
            },
        )
        self.assertEqual(status, 200, hopped)
        self.assertEqual(hopped["choices"][0]["message"]["content"], "ok:router-b")
        self.assertEqual(hopped["scdo_routing"]["routed_via"], "router-b")
        self.assertEqual(hopped["scdo_routing"]["hop_count"], 1)
        self.assertTrue(str(hopped["id"]).startswith("chatcmpl-"))
        self.assertIn("usage", hopped)

    def test_chat_completions_sse_stream(self):
        local = self.node("router-sse")
        local.advertise()
        status, headers, raw = exchange(
            local.base,
            "POST",
            "/v1/chat/completions",
            json_body={
                "model": "mock-w4a16",
                "messages": [{"role": "user", "content": "stream"}],
                "stream": True,
                "stream_options": {"include_usage": True},
            },
            parse_json=False,
            timeout=20,
        )
        self.assertEqual(status, 200, raw)
        content_type = (_header(headers, "Content-Type") or "").lower()
        self.assertIn("text/event-stream", content_type)
        self.assertIn("no-cache", (_header(headers, "Cache-Control") or "").lower())
        frames, saw_done = _sse_frames(raw)
        self.assertTrue(saw_done)
        self.assertGreaterEqual(len(frames), 3)
        self.assertEqual(frames[0]["object"], "chat.completion.chunk")
        self.assertEqual(frames[0]["choices"][0]["delta"].get("role"), "assistant")
        assembled = "".join(
            (frame.get("choices") or [{}])[0].get("delta", {}).get("content") or ""
            for frame in frames
        )
        self.assertEqual(assembled, "ok:router-sse")
        self.assertEqual(frames[-1]["choices"][0]["finish_reason"], "stop")
        self.assertEqual(frames[-1]["usage"]["completion_tokens"], 2)
        self.assertTrue(raw.decode("utf-8").rstrip().endswith("data: [DONE]"))

    def test_openai_error_envelopes(self):
        token = secrets.token_hex(16)
        auth = AuthConfig(
            admin_token=secrets.token_hex(16),
            worker_tokens={token: {"worker_id": "wallet-client", "operator": "wallet-client"}},
        )
        secured = self.node("router-auth", auth=auth)
        status, denied = json_exchange(
            secured.base,
            "POST",
            "/v1/chat/completions",
            {"model": "mock-w4a16", "messages": [{"role": "user", "content": "nope"}]},
        )
        self.assertEqual(status, 401, denied)
        self.assertEqual(denied["error"]["type"], "authentication_error")
        self.assertIn("message", denied["error"])
        self.assertIn("code", denied["error"])

        open_node = self.node("router-open")
        status, bad = json_exchange(
            open_node.base,
            "POST",
            "/v1/chat/completions",
            {"messages": [{"role": "user", "content": "missing model"}]},
        )
        self.assertEqual(status, 400, bad)
        self.assertEqual(bad["error"]["type"], "invalid_request_error")
        self.assertIn("code", bad["error"])

        status, unavailable = json_exchange(
            open_node.base,
            "POST",
            "/v1/chat/completions",
            {
                "model": "mock-w4a16",
                "messages": [{"role": "user", "content": "anyone home?"}],
            },
        )
        self.assertEqual(status, 503, unavailable)
        self.assertEqual(unavailable["error"]["type"], "server_error")
        self.assertEqual(unavailable["error"]["code"], "service_unavailable")


if __name__ == "__main__":
    unittest.main()
