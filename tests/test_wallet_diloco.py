"""Wallet one-click DiLoCo registration, EIP-191 vectors, and worker --watch."""
from __future__ import annotations

import hashlib
import io
import json
import math
import os
import random
import secrets
import shutil
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
from contextlib import redirect_stdout
from unittest import mock
from urllib.parse import urlparse
import http.client

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "coordinator"))
sys.path.insert(0, os.path.join(ROOT, "worker"))

import app as coord  # noqa: E402
from auth import AuthConfig  # noqa: E402
from enroll import SlidingWindowLimiter  # noqa: E402
from ethsig import SignatureError, recover_personal_signer, sign_personal_message  # noqa: E402
from keccak import keccak256  # noqa: E402
from wallet_reg import hash_wallet_token, wallet_worker_id  # noqa: E402
import diloco_worker  # noqa: E402

# Hardhat / Foundry account #0. Signatures were produced with eth_account
# personal_sign and match this coordinator's RFC 6979 helper.
HARDHAT_KEY = bytes.fromhex(
    "ac0974bec39a17e36ba4a6b4d238ff944bacb478cbed5efcae784d7bf4f2ff80"
)
HARDHAT_ADDR = "0xf39fd6e51aad88f6f4ce6ab8827279cfffb92266"
HELLO_WORLD_SIG = (
    "0x65e72b1cf8e189569963750e10ccb88fe89389daeeb8b735277d59cd6885ee82"
    "3eb5a6982b540f185703492dab77b863a88ce01f27e21ade8b2879c10fc9e6531c"
)
HELLO_WORLD_SIG_V1 = (
    "0x65e72b1cf8e189569963750e10ccb88fe89389daeeb8b735277d59cd6885ee82"
    "3eb5a6982b540f185703492dab77b863a88ce01f27e21ade8b2879c10fc9e65301"
)
WALLET_MSG = (
    "SCDO Autoresearch Pool Worker Registration\n"
    "Address: 0xf39fd6e51aad88f6f4ce6ab8827279cfffb92266\n"
    "Nonce: 00112233445566778899aabbccddeeff\n"
    "Expires: 2026-12-28T00:00:00Z"
)
WALLET_MSG_SIG = (
    "0x5fba904faab10d26ff0753aa2012367fefc5e42c5b4cba4ff42f8e62769a2bfa"
    "69fcaf2989817f82242e68f5d4fcd1eab56cbed21def97b0ba91401f906620b81b"
)
WALLET_MSG_SIG_V0 = (
    "0x5fba904faab10d26ff0753aa2012367fefc5e42c5b4cba4ff42f8e62769a2bfa"
    "69fcaf2989817f82242e68f5d4fcd1eab56cbed21def97b0ba91401f906620b800"
)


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


def scdo_lines(text):
    out = []
    for line in text.splitlines():
        if line.startswith(diloco_worker.SCDO_PREFIX):
            out.append(json.loads(line[len(diloco_worker.SCDO_PREFIX):]))
    return out


class CryptoVectorTests(unittest.TestCase):
    def test_keccak_and_eip191_known_vectors(self):
        self.assertEqual(
            keccak256(b"").hex(),
            "c5d2460186f7233c927e7db2dcc703c0e500b653ca82273b7bfad8045d85a470",
        )
        self.assertEqual(recover_personal_signer("Hello World", HELLO_WORLD_SIG), HARDHAT_ADDR)
        self.assertEqual(recover_personal_signer("Hello World", HELLO_WORLD_SIG_V1), HARDHAT_ADDR)
        self.assertEqual(recover_personal_signer(WALLET_MSG, WALLET_MSG_SIG), HARDHAT_ADDR)
        self.assertEqual(recover_personal_signer(WALLET_MSG, WALLET_MSG_SIG_V0), HARDHAT_ADDR)
        self.assertEqual(sign_personal_message(HARDHAT_KEY, "Hello World"), HELLO_WORLD_SIG)

    def test_recover_rejects_wrong_address_and_tampered_message(self):
        recovered = recover_personal_signer("Hello World", HELLO_WORLD_SIG)
        self.assertNotEqual(recovered, "0x0000000000000000000000000000000000000001")
        try:
            tampered = recover_personal_signer("Hello World!", HELLO_WORLD_SIG)
        except SignatureError:
            tampered = None
        if tampered is not None:
            self.assertNotEqual(tampered, HARDHAT_ADDR)
        try:
            other = recover_personal_signer("Hello World.", HELLO_WORLD_SIG)
        except SignatureError:
            other = None
        if other is not None:
            self.assertNotEqual(other, HARDHAT_ADDR)


class DilocoWorkerCliTests(unittest.TestCase):
    def test_device_auto_falls_back_to_cpu_without_cuda(self):
        fake_torch = mock.Mock()
        fake_torch.cuda.is_available.return_value = False
        with mock.patch.object(diloco_worker, "torch", fake_torch):
            self.assertEqual(diloco_worker.detect_device("auto"), "cpu")
        with mock.patch.object(diloco_worker, "torch", None):
            self.assertEqual(diloco_worker.detect_device("auto"), "cpu")
        self.assertEqual(diloco_worker.detect_device("cpu"), "cpu")

    def test_payout_address_flag_and_env(self):
        mixed = "0xf39Fd6e51aad88F6F4ce6aB8827279cffFb92266"
        self.assertEqual(diloco_worker.resolve_payout_address(mixed), HARDHAT_ADDR)
        with mock.patch.dict(os.environ, {"WORKER_PAYOUT_ADDRESS": mixed}, clear=False):
            self.assertEqual(diloco_worker.resolve_payout_address(None), HARDHAT_ADDR)
        with self.assertRaises(RuntimeError):
            diloco_worker.resolve_payout_address("not-an-address")

    def test_poll_interval_minimum_and_max_rounds(self):
        self.assertTrue(math.isclose(diloco_worker.parse_poll_interval(10.0), 10.0))
        self.assertTrue(math.isclose(diloco_worker.parse_poll_interval("1.0"), 1.0))
        with self.assertRaises(RuntimeError):
            diloco_worker.parse_poll_interval(0.5)
        self.assertEqual(diloco_worker.parse_max_rounds(0), 0)
        with self.assertRaises(RuntimeError):
            diloco_worker.parse_max_rounds(-1)
        self.assertEqual(diloco_worker.parse_max_round_retries(3), 3)
        with self.assertRaises(RuntimeError):
            diloco_worker.parse_max_round_retries(-1)

    def test_scdo_json_line_is_single_line_and_sorted(self):
        buf = io.StringIO()
        with redirect_stdout(buf):
            diloco_worker.emit_scdo({
                "event": "completed",
                "round_id": 3,
                "status": "submitted",
                "device": "cpu",
                "elapsed_s": 1.25,
                "tokens_per_sec": None,
                "local_val_loss": 2.5,
                "peak_vram_mb": 0.0,
                "submit_status": 200,
            })
        text = buf.getvalue()
        self.assertTrue(text.endswith("\n"))
        self.assertEqual(text.count("\n"), 1)
        payload = scdo_lines(text)[0]
        for key in (
            "event", "round_id", "status", "device", "elapsed_s",
            "tokens_per_sec", "local_val_loss", "peak_vram_mb", "submit_status",
        ):
            self.assertIn(key, payload)
        self.assertTrue(math.isclose(payload["elapsed_s"], 1.25))
        self.assertTrue(math.isclose(payload["local_val_loss"], 2.5))

    def test_open_round_ids_requires_open_status(self):
        payload = {
            "active_rounds": [
                {"round_id": 1, "status": "OPEN"},
                {"round_id": 2, "status": "COMPLETED"},
                {"round_id": "x", "status": "OPEN"},
            ]
        }
        self.assertEqual(diloco_worker.open_round_ids(payload), [1])


class WatchLoopTests(unittest.TestCase):
    def _watch(self, **kwargs):
        defaults = dict(
            coord_url="http://127.0.0.1:9",
            token="tok",
            worker_id="miner-a",
            operator="op-a",
            device="cpu",
            poll_interval=1.0,
            max_rounds=1,
        )
        defaults.update(kwargs)
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = diloco_worker.watch_rounds(**defaults)
        return rc, scdo_lines(buf.getvalue())

    def test_watch_idles_then_runs_new_open_round_and_skips_repeat(self):
        calls = {"n": 0}

        def fake_call(base, method, path, body=None, token=None):
            del base, method, body, token
            self.assertEqual(path, "/api/v1/diloco/status")
            calls["n"] += 1
            if calls["n"] == 1:
                return 200, {"active_rounds": []}
            return 200, {"active_rounds": [{"round_id": 7, "status": "OPEN"}]}

        ran = []

        def fake_run_round(**kwargs):
            ran.append(kwargs["round_id"])
            return {"round_id": kwargs["round_id"], "submit_status": 200}

        with mock.patch.object(diloco_worker, "call", side_effect=fake_call), mock.patch.object(
            diloco_worker, "run_round", side_effect=fake_run_round
        ):
            rc, events = self._watch(max_rounds=1)
        self.assertEqual(rc, 0)
        self.assertEqual(ran, [7])
        kinds = [item["event"] for item in events]
        self.assertEqual(kinds[0], "watching")
        self.assertIn("idle", kinds)

    def test_watch_skips_already_attempted_round_until_max_rounds(self):
        seen = []

        def fake_call(base, method, path, body=None, token=None):
            del base, method, path, body, token
            return 200, {
                "active_rounds": [
                    {"round_id": 1, "status": "OPEN"},
                    {"round_id": 2, "status": "OPEN"},
                ]
            }

        def fake_run_round(**kwargs):
            seen.append(kwargs["round_id"])
            return {"round_id": kwargs["round_id"]}

        with mock.patch.object(diloco_worker, "call", side_effect=fake_call), mock.patch.object(
            diloco_worker, "run_round", side_effect=fake_run_round
        ):
            rc, _events = self._watch(max_rounds=2)
        self.assertEqual(rc, 0)
        self.assertEqual(seen, [1, 2])

    def test_watch_emits_error_json_on_transient_failure_then_stops(self):
        stop = threading.Event()

        def fake_call(*_args, **_kwargs):
            stop.set()
            raise urllib.error.URLError("temporary failure")

        with mock.patch.object(diloco_worker, "call", side_effect=fake_call):
            rc, events = self._watch(max_rounds=0, stop_event=stop)
        self.assertEqual(rc, 0)
        self.assertEqual(events[0]["event"], "watching")
        self.assertEqual(events[1]["event"], "error")
        self.assertIn("temporary failure", events[1]["error"])

    def test_watch_stops_when_stop_event_is_set(self):
        stop = threading.Event()
        stop.set()
        rc, events = self._watch(max_rounds=0, stop_event=stop)
        self.assertEqual(rc, 0)
        self.assertEqual(events[0]["event"], "watching")


class WalletRegisterHttpTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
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
        self.priv = HARDHAT_KEY
        self.address = HARDHAT_ADDR

    def tearDown(self):
        self.httpd.shutdown()
        self.httpd.server_close()
        self.httpd.store.close()
        shutil.rmtree(self.tmp)

    def _challenge(self, address=None):
        return call(
            self.base,
            "POST",
            "/api/v1/wallet/challenge",
            {"payout_address": address or self.address},
        )

    def _register(self, challenge, priv=None, address=None, signature=None):
        priv = priv or self.priv
        address = address or self.address
        sig = signature or sign_personal_message(priv, challenge["message"])
        return call(
            self.base,
            "POST",
            "/api/v1/wallet/register",
            {
                "payout_address": address,
                "challenge_id": challenge["challenge_id"],
                "signature": sig,
                "label": "wallet-ui",
                "device_name": "laptop",
            },
        )

    def test_challenge_normalizes_address_and_returns_signing_message(self):
        mixed = "0xf39Fd6e51aad88F6F4ce6aB8827279cffFb92266"
        st, body = self._challenge(mixed)
        self.assertEqual(st, 200, body)
        self.assertEqual(body["payout_address"], HARDHAT_ADDR)
        self.assertIn("challenge_id", body)
        self.assertTrue(body["message"].startswith("SCDO Autoresearch Pool Worker Registration\n"))
        self.assertIn("Address: " + HARDHAT_ADDR, body["message"])
        self.assertIn("Nonce: ", body["message"])
        self.assertIn("Expires: ", body["message"])
        self.assertIn("T", body["expires_at"])

    def test_challenge_rejects_bad_address(self):
        st, body = call(
            self.base, "POST", "/api/v1/wallet/challenge", {"payout_address": "0x1234"}
        )
        self.assertEqual(st, 400, body)

    def test_register_mints_hashed_token_and_is_single_use(self):
        st, challenge = self._challenge()
        self.assertEqual(st, 200, challenge)
        st, registered = self._register(challenge)
        self.assertEqual(st, 200, registered)
        token = registered["token"]
        self.assertTrue(token.startswith("scdo_w_"))
        self.assertEqual(registered["worker_id"], wallet_worker_id(HARDHAT_ADDR))
        self.assertEqual(registered["operator"], registered["worker_id"])
        self.assertEqual(registered["payout_address"], HARDHAT_ADDR)
        self.assertTrue(registered["coord_url"])
        rows = self.httpd.store.db.execute("SELECT * FROM wallet_worker_tokens").fetchall()
        self.assertEqual(len(rows), 1)
        dumped = json.dumps([{k: row[k] for k in row.keys()} for row in rows])
        self.assertNotIn(token, dumped)
        self.assertEqual(rows[0]["token_hash"], hash_wallet_token(token))
        self.assertEqual(rows[0]["token_hash"], hashlib.sha256(token.encode()).hexdigest())
        self.assertEqual(int(rows[0]["revoked"]), 0)
        st, replay = self._register(challenge)
        self.assertEqual(st, 401, replay)

    def test_register_rejects_wrong_signer_tampered_message_and_expiry(self):
        st, challenge = self._challenge()
        other = secrets.token_bytes(32)
        st, body = self._register(challenge, priv=other, address=self.address)
        self.assertEqual(st, 401, body)

        st, challenge = self._challenge()
        bad_sig = sign_personal_message(self.priv, challenge["message"] + "\nextra")
        st, body = self._register(challenge, signature=bad_sig)
        self.assertEqual(st, 401, body)

        st, challenge = self._challenge()
        self.httpd.store.db.execute(
            "UPDATE wallet_challenges SET expires_at=? WHERE challenge_id=?",
            (time.time() - 5, challenge["challenge_id"]),
        )
        self.httpd.store.db.commit()
        st, body = self._register(challenge)
        self.assertEqual(st, 401, body)

    def test_rate_limit_returns_429(self):
        self.httpd.store.wallet_reg.ip_limit = 2
        self.httpd.store.wallet_reg.address_limit = 2
        self.httpd.store.wallet_reg.limiter = SlidingWindowLimiter(window_seconds=60, max_keys=32)
        payload = {"payout_address": self.address}
        self.assertEqual(call(self.base, "POST", "/api/v1/wallet/challenge", payload)[0], 200)
        self.assertEqual(call(self.base, "POST", "/api/v1/wallet/challenge", payload)[0], 200)
        st, body = call(self.base, "POST", "/api/v1/wallet/challenge", payload)
        self.assertEqual(st, 429, body)

    def test_wallet_token_claims_and_submits_diloco_round(self):
        st, challenge = self._challenge()
        st, registered = self._register(challenge)
        self.assertEqual(st, 200, registered)
        token = registered["token"]
        worker_id = registered["worker_id"]
        st, camp = call(self.base, "POST", "/api/v1/campaigns", {
            "name": "wallet-diloco", "fixed_steps": 10, "dataset_hash": "ds-wallet", "seed": 3,
        }, token=self.admin)
        self.assertEqual(st, 201, camp)
        st, rnd = call(self.base, "POST", "/api/v1/admin/diloco/rounds", {
            "campaign_id": camp["id"],
            "model_id": "diloco-char-lm-v1",
            "inner_steps": 8,
            "min_participants": 2,
        }, token=self.admin)
        self.assertEqual(st, 201, rnd)
        spoof = call(
            self.base,
            "POST",
            f"/api/v1/diloco/rounds/{rnd['round_id']}/join",
            {"worker_id": "someone-else", "operator": worker_id, "payout_address": self.address},
            token=token,
        )
        self.assertEqual(spoof[0], 403, spoof[1])
        other = "0x0000000000000000000000000000000000000001"
        spoof_pay = call(
            self.base,
            "POST",
            f"/api/v1/diloco/rounds/{rnd['round_id']}/join",
            {"worker_id": worker_id, "operator": worker_id, "payout_address": other},
            token=token,
        )
        self.assertEqual(spoof_pay[0], 403, spoof_pay[1])
        telemetry = diloco_worker.run_round(
            coord_url=self.base,
            token=token,
            worker_id=worker_id,
            operator=registered["operator"],
            round_id=rnd["round_id"],
            device="cpu",
            payout_address=self.address,
        )
        self.assertEqual(telemetry["submit_status"], 200)
        self.assertEqual(telemetry["worker_id"], worker_id)

    def test_static_worker_token_still_works(self):
        st, body = call(
            self.base,
            "POST",
            "/api/v1/workers/register",
            {"worker_id": "static-gpu", "operator": "ops"},
            token=self.static_worker,
        )
        self.assertEqual(st, 200, body)


class WatchHttpTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.admin = secrets.token_hex(16)
        self.token = secrets.token_hex(16)
        self.auth = AuthConfig(
            admin_token=self.admin,
            worker_tokens={self.token: {"worker_id": "miner-a", "operator": "op-a"}},
        )
        store = coord.Store(os.path.join(self.tmp, "t.sqlite3"), rng=random.Random(2))
        self.httpd = coord.serve("127.0.0.1", 0, None, store=store, auth=self.auth)
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        st, camp = call(self.base, "POST", "/api/v1/campaigns", {
            "name": "watch", "fixed_steps": 10, "dataset_hash": "ds-watch", "seed": 9,
        }, token=self.admin)
        self.assertEqual(st, 201, camp)
        self.campaign_id = camp["id"]

    def tearDown(self):
        self.httpd.shutdown()
        self.httpd.server_close()
        self.httpd.store.close()
        shutil.rmtree(self.tmp)

    def test_watch_picks_up_open_round_and_stops_at_max_rounds(self):
        result = {}

        def runner():
            buf = io.StringIO()
            with redirect_stdout(buf):
                result["rc"] = diloco_worker.watch_rounds(
                    coord_url=self.base,
                    token=self.token,
                    worker_id="miner-a",
                    operator="op-a",
                    device="cpu",
                    payout_address=HARDHAT_ADDR,
                    poll_interval=1.0,
                    max_rounds=1,
                )
            result["events"] = scdo_lines(buf.getvalue())

        thread = threading.Thread(target=runner)
        thread.start()
        time.sleep(0.3)
        st, rnd = call(self.base, "POST", "/api/v1/admin/diloco/rounds", {
            "campaign_id": self.campaign_id,
            "model_id": "diloco-char-lm-v1",
            "inner_steps": 8,
            "min_participants": 2,
        }, token=self.admin)
        self.assertEqual(st, 201, rnd)
        thread.join(timeout=60)
        self.assertFalse(thread.is_alive())
        self.assertEqual(result.get("rc"), 0)
        events = result.get("events") or []
        kinds = [item["event"] for item in events]
        self.assertIn("watching", kinds)
        completed = [item for item in events if item.get("event") == "completed"]
        self.assertEqual(len(completed), 1)
        self.assertEqual(completed[0]["round_id"], rnd["round_id"])
        self.assertEqual(completed[0]["submit_status"], 200)
        self.assertEqual(completed[0]["payout_address"], HARDHAT_ADDR)
        st, detail = call(self.base, "GET", f"/api/v1/diloco/rounds/{rnd['round_id']}")
        self.assertEqual(st, 200, detail)
        workers = [p["worker_id"] for p in detail.get("participants") or []]
        self.assertIn("miner-a", workers)


if __name__ == "__main__":
    unittest.main()
