"""Wallet-signed worker enrollment: challenge, EIP-191 recover, hashed tokens."""
from __future__ import annotations

import hashlib
import http.client
import json
import os
import random
import secrets
import shutil
import sys
import tempfile
import threading
import time
import unittest
from urllib.parse import urlparse

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "coordinator"))

import app as coord  # noqa: E402
from auth import AuthConfig  # noqa: E402
from enroll import SlidingWindowLimiter, hash_enrolled_token  # noqa: E402
from ethsig import (  # noqa: E402
    parse_enrollment_address,
    private_key_to_address,
    recover_personal_signer,
    sign_personal_message,
    to_checksum_address,
)
from keccak import keccak256  # noqa: E402

_N = 0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFEBAAEDCE6AF48A03BBFD25E8CD0364141


def call(base, method, path, body=None, token=None):
    parsed = urlparse(base)
    conn = http.client.HTTPConnection(parsed.hostname, parsed.port, timeout=10)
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


class CryptoPrimitiveTests(unittest.TestCase):
    def test_keccak_known_vectors(self):
        self.assertEqual(
            keccak256(b"").hex(),
            "c5d2460186f7233c927e7db2dcc703c0e500b653ca82273b7bfad8045d85a470",
        )
        self.assertEqual(
            keccak256(b"abc").hex(),
            "4e03657aea45a94fc7d47ba826c8d667c0d1e6e33a64a036ec44f58fa12d6c45",
        )

    def test_eip55_and_personal_sign_roundtrip(self):
        self.assertEqual(
            to_checksum_address("0x5aaeb6053f3e94c9b9a09f33669435e7ef1beaed"),
            "0x5aAeb6053F3E94C9b9A09f33669435E7Ef1BeAed",
        )
        self.assertEqual(
            parse_enrollment_address("0x5aAeb6053F3E94C9b9A09f33669435E7Ef1BeAed"),
            "0x5aaeb6053f3e94c9b9a09f33669435e7ef1beaed",
        )
        with self.assertRaises(Exception):
            parse_enrollment_address("0x5aAeb6053F3E94C9b9A09f33669435E7Ef1BeAeD")
        priv = fresh_key()
        addr = private_key_to_address(priv)
        message = "scdo-autoresearch-pool enroll"
        sig = sign_personal_message(priv, message)
        self.assertEqual(recover_personal_signer(message, sig), addr)

    def test_rate_limiter_is_bounded(self):
        limiter = SlidingWindowLimiter(window_seconds=60, max_keys=3)
        self.assertTrue(limiter.allow("a", 2))
        self.assertTrue(limiter.allow("b", 2))
        self.assertTrue(limiter.allow("c", 2))
        self.assertTrue(limiter.allow("d", 2))
        self.assertEqual(limiter.tracked_keys(), 3)
        self.assertFalse(limiter.allow("d", 1))


class WalletEnrollmentHttpTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.admin = secrets.token_hex(16)
        self.static_worker = secrets.token_hex(16)
        self.auth = AuthConfig(
            admin_token=self.admin,
            worker_tokens={
                self.static_worker: {"worker_id": "static-gpu", "operator": "ops"},
            },
        )
        store = coord.Store(os.path.join(self.tmp, "t.sqlite3"), rng=random.Random(1))
        self.httpd = coord.serve("127.0.0.1", 0, None, store=store, auth=self.auth)
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        self.priv = fresh_key()
        self.address = private_key_to_address(self.priv)
        self.checksum = to_checksum_address(self.address)

    def tearDown(self):
        self.httpd.shutdown()
        self.httpd.server_close()
        self.httpd.store.close()
        shutil.rmtree(self.tmp)

    def _challenge(self, worker_id="wallet-gpu", operator="wallet-op", address=None):
        st, body = call(
            self.base,
            "POST",
            "/api/v1/auth/challenge",
            {
                "payout_address": address or self.checksum,
                "worker_id": worker_id,
                "operator": operator,
            },
        )
        return st, body

    def _enroll(self, challenge, worker_id="wallet-gpu", operator="wallet-op", priv=None, address=None):
        priv = priv or self.priv
        address = address or self.address
        sig = sign_personal_message(priv, challenge["message"])
        return call(
            self.base,
            "POST",
            "/api/v1/auth/enroll",
            {
                "challenge_id": challenge["challenge_id"],
                "payout_address": address,
                "worker_id": worker_id,
                "operator": operator,
                "signature": sig,
            },
        )

    def test_static_worker_token_still_registers(self):
        st, body = call(
            self.base,
            "POST",
            "/api/v1/workers/register",
            {"worker_id": "static-gpu", "operator": "ops"},
            token=self.static_worker,
        )
        self.assertEqual(st, 200, body)
        self.assertEqual(body["worker_id"], "static-gpu")

    def test_challenge_message_contains_required_fields(self):
        st, body = self._challenge()
        self.assertEqual(st, 200, body)
        self.assertIn("challenge_id", body)
        self.assertIn("nonce", body)
        self.assertIn("expires_at", body)
        msg = body["message"]
        self.assertIn("scdo-autoresearch-pool", msg)
        self.assertIn("Chain ID: 5680", msg)
        self.assertIn(self.checksum, msg)
        self.assertIn("wallet-gpu", msg)
        self.assertIn("wallet-op", msg)
        self.assertIn(body["nonce"], msg)
        self.assertGreater(body["expires_at"], time.time())
        self.assertLessEqual(body["expires_at"], time.time() + 301)

    def test_challenge_rejects_bad_address_and_labels(self):
        st, body = call(
            self.base,
            "POST",
            "/api/v1/auth/challenge",
            {"payout_address": "not-an-address", "worker_id": "wallet-gpu", "operator": "op"},
        )
        self.assertEqual(st, 400, body)
        st, body = call(
            self.base,
            "POST",
            "/api/v1/auth/challenge",
            {
                "payout_address": self.address,
                "worker_id": "bad id",
                "operator": "op",
            },
        )
        self.assertEqual(st, 400, body)

    def test_enroll_mints_token_once_and_stores_only_hash(self):
        st, challenge = self._challenge()
        self.assertEqual(st, 200, challenge)
        st, enrolled = self._enroll(challenge)
        self.assertEqual(st, 200, enrolled)
        token = enrolled["token"]
        self.assertTrue(token)
        self.assertEqual(enrolled["worker_id"], "wallet-gpu")
        self.assertEqual(enrolled["payout_address"], self.address)
        rows = self.httpd.store.db.execute("SELECT * FROM enrolled_worker_tokens").fetchall()
        self.assertEqual(len(rows), 1)
        dumped = json.dumps([{k: row[k] for k in row.keys()} for row in rows])
        self.assertNotIn(token, dumped)
        self.assertEqual(rows[0]["token_hash"], hash_enrolled_token(token))
        self.assertEqual(rows[0]["token_hash"], hashlib.sha256(token.encode()).hexdigest())

        st, replay = self._enroll(challenge)
        self.assertEqual(st, 401, replay)

        st, registered = call(
            self.base,
            "POST",
            "/api/v1/workers/register",
            {"gpu_name": "RTX 3060"},
            token=token,
        )
        self.assertEqual(st, 200, registered)
        self.assertEqual(registered["worker_id"], "wallet-gpu")
        self.assertEqual(registered["operator"], "wallet-op")
        self.assertEqual(registered["payout_address"], self.address)

    def test_enroll_rejects_wrong_signer_and_expired_challenge(self):
        st, challenge = self._challenge()
        self.assertEqual(st, 200, challenge)
        other = fresh_key()
        st, body = self._enroll(challenge, priv=other, address=self.address)
        self.assertEqual(st, 401, body)

        st, challenge = self._challenge()
        self.httpd.store.db.execute(
            "UPDATE auth_challenges SET expires_at=? WHERE challenge_id=?",
            (time.time() - 5, challenge["challenge_id"]),
        )
        self.httpd.store.db.commit()
        st, body = self._enroll(challenge)
        self.assertEqual(st, 401, body)

    def test_register_rejects_mismatched_payout_address(self):
        st, challenge = self._challenge()
        st, enrolled = self._enroll(challenge)
        self.assertEqual(st, 200, enrolled)
        other = to_checksum_address(private_key_to_address(fresh_key()))
        st, body = call(
            self.base,
            "POST",
            "/api/v1/workers/register",
            {"payout_address": other},
            token=enrolled["token"],
        )
        self.assertEqual(st, 403, body)
        self.assertIn("payout_address", body["error"])

    def test_rotation_revokes_previous_token_for_same_worker(self):
        st, challenge = self._challenge()
        st, first = self._enroll(challenge)
        self.assertEqual(st, 200, first)
        st, challenge = self._challenge()
        st, second = self._enroll(challenge)
        self.assertEqual(st, 200, second)
        self.assertNotEqual(first["token"], second["token"])
        st, body = call(
            self.base,
            "POST",
            "/api/v1/workers/register",
            {},
            token=first["token"],
        )
        self.assertEqual(st, 401, body)
        st, body = call(
            self.base,
            "POST",
            "/api/v1/workers/register",
            {},
            token=second["token"],
        )
        self.assertEqual(st, 200, body)

    def test_admin_revoke_by_worker_or_payout(self):
        st, challenge = self._challenge()
        st, enrolled = self._enroll(challenge)
        self.assertEqual(st, 200, enrolled)
        st, denied = call(
            self.base,
            "POST",
            "/api/v1/admin/tokens/revoke",
            {"worker_id": "wallet-gpu"},
        )
        self.assertEqual(st, 401, denied)
        st, revoked = call(
            self.base,
            "POST",
            "/api/v1/admin/tokens/revoke",
            {"worker_id": "wallet-gpu"},
            token=self.admin,
        )
        self.assertEqual(st, 200, revoked)
        self.assertEqual(revoked["revoked"], 1)
        st, body = call(
            self.base,
            "POST",
            "/api/v1/workers/lease",
            {},
            token=enrolled["token"],
        )
        self.assertEqual(st, 401, body)

        st, challenge = self._challenge(worker_id="wallet-gpu-2")
        st, enrolled = self._enroll(challenge, worker_id="wallet-gpu-2")
        self.assertEqual(st, 200, enrolled)
        st, revoked = call(
            self.base,
            "POST",
            "/api/v1/admin/tokens/revoke",
            {"payout_address": self.checksum},
            token=self.admin,
        )
        self.assertEqual(st, 200, revoked)
        self.assertGreaterEqual(revoked["revoked"], 1)

    def test_cannot_enroll_static_worker_id(self):
        st, challenge = self._challenge(worker_id="static-gpu", operator="ops")
        self.assertEqual(st, 200, challenge)
        st, body = self._enroll(challenge, worker_id="static-gpu", operator="ops")
        self.assertEqual(st, 403, body)

    def test_rate_limit_returns_429(self):
        self.httpd.store.enrollment.ip_limit = 2
        self.httpd.store.enrollment.address_limit = 2
        self.httpd.store.enrollment.limiter = SlidingWindowLimiter(window_seconds=60, max_keys=32)
        payload = {
            "payout_address": self.address,
            "worker_id": "wallet-gpu",
            "operator": "wallet-op",
        }
        self.assertEqual(call(self.base, "POST", "/api/v1/auth/challenge", payload)[0], 200)
        self.assertEqual(call(self.base, "POST", "/api/v1/auth/challenge", payload)[0], 200)
        st, body = call(self.base, "POST", "/api/v1/auth/challenge", payload)
        self.assertEqual(st, 429, body)

    def test_enrollment_disabled_flag(self):
        self.httpd.auth.wallet_enrollment = False
        st, body = self._challenge()
        self.assertEqual(st, 403, body)


if __name__ == "__main__":
    unittest.main()
