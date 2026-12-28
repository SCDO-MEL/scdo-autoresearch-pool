"""DiLoCo round engine, worker inner loops, and HTTP contract tests."""
from __future__ import annotations

import json
import math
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

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "coordinator"))
sys.path.insert(0, os.path.join(ROOT, "worker"))

import app as coord  # noqa: E402
from auth import AuthConfig  # noqa: E402
from diloco_math import (  # noqa: E402
    PARAM_COUNT,
    assign_shard,
    compress_params,
    decompress_params,
    init_params,
    l2_norm,
    nesterov_outer_step,
)
import diloco_worker  # noqa: E402

NGINX = os.path.join(ROOT, "deploy", "nginx", "scdo-coordinator.conf")


def call(base, method, path, body=None, token=None):
    data = json.dumps(body).encode() if body is not None else None
    headers = {"Content-Type": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(base + path, data=data, method=method, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            return resp.status, json.loads(resp.read())
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read())


class DilocoMathTests(unittest.TestCase):
    def test_nesterov_and_compression_roundtrip(self):
        theta = [0.2, -0.1, 0.4]
        delta = [0.05, 0.01, -0.02]
        momentum = [0.0, 0.0, 0.0]
        new_theta, new_m = nesterov_outer_step(
            theta, delta, momentum, outer_lr=0.7, outer_momentum=0.9
        )
        self.assertEqual(len(new_theta), 3)
        self.assertTrue(all(math.isfinite(x) for x in new_theta + new_m))
        packed = compress_params(init_params(1)[:32])
        decoded = decompress_params(packed, expected_n=32)
        self.assertEqual(len(decoded), 32)
        self.assertGreater(l2_norm(decoded), 0.0)

    def test_coord_url_rejects_non_http_schemes_and_credentials(self):
        self.assertEqual(
            diloco_worker.validate_coord_url("https://scdo.com.au/autoresearch-pool", "/api/v1/diloco/status"),
            "https://scdo.com.au/autoresearch-pool/api/v1/diloco/status",
        )
        with self.assertRaises(RuntimeError):
            diloco_worker.validate_coord_url("file:///etc/passwd", "/api/v1/diloco/status")
        with self.assertRaises(RuntimeError):
            diloco_worker.validate_coord_url("https://user:pass@coord.example", "/healthz")
        with self.assertRaises(RuntimeError):
            diloco_worker.validate_coord_url("https://coord.example", "//evil.example/api")

    def test_shard_assignment_is_deterministic_and_distinct(self):
        a1 = assign_shard(7, "miner-a")
        a2 = assign_shard(7, "miner-a")
        b1 = assign_shard(7, "miner-b")
        self.assertEqual(a1, a2)
        self.assertNotEqual(a1["seed"], b1["seed"])
        self.assertNotEqual(a1["seed_start"], b1["seed_start"])


class DilocoHttpTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.admin = secrets.token_hex(16)
        self.token_a = secrets.token_hex(16)
        self.token_b = secrets.token_hex(16)
        self.auth = AuthConfig(
            admin_token=self.admin,
            worker_tokens={
                self.token_a: {"worker_id": "miner-a", "operator": "op-a"},
                self.token_b: {"worker_id": "miner-b", "operator": "op-b"},
            },
        )
        store = coord.Store(os.path.join(self.tmp, "t.sqlite3"), rng=random.Random(1))
        self.httpd = coord.serve("127.0.0.1", 0, None, store=store, auth=self.auth)
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        st, camp = call(self.base, "POST", "/api/v1/campaigns", {
            "name": "diloco", "fixed_steps": 10, "dataset_hash": "ds-diloco", "seed": 42,
        }, token=self.admin)
        self.assertEqual(st, 201, camp)
        self.campaign_id = camp["id"]
        for token, wid, op in (
            (self.token_a, "miner-a", "op-a"),
            (self.token_b, "miner-b", "op-b"),
        ):
            st, body = call(self.base, "POST", "/api/v1/workers/register", {
                "worker_id": wid, "operator": op, "gpu_name": "NVIDIA GeForce RTX 3060", "vram_gb": 12,
            }, token=token)
            self.assertEqual(st, 200, body)

    def tearDown(self):
        self.httpd.shutdown()
        self.httpd.server_close()
        self.httpd.store.close()
        shutil.rmtree(self.tmp)

    def _create_round(self, **overrides):
        body = {
            "campaign_id": self.campaign_id,
            "model_id": "diloco-char-lm-v1",
            "inner_steps": 80,
            "min_participants": 2,
            "outer_lr": 0.7,
            "outer_momentum": 0.9,
            "max_delta_norm": 25.0,
            "inner_lr": 0.02,
            "optimizer": "adamw",
        }
        body.update(overrides)
        return call(self.base, "POST", "/api/v1/admin/diloco/rounds", body, token=self.admin)

    def _assert_outer_hparams(self, rnd, outer_lr, outer_momentum):
        self.assertTrue(math.isclose(float(rnd["outer_lr"]), outer_lr))
        self.assertTrue(math.isclose(float(rnd["outer_momentum"]), outer_momentum))

    def test_char_lm_round_defaults_outer_hparams_and_accepts_overrides(self):
        st, created = call(self.base, "POST", "/api/v1/admin/diloco/rounds", {
            "campaign_id": self.campaign_id,
            "model_id": "diloco-char-lm-v1",
            "inner_steps": 8,
        }, token=self.admin)
        self.assertEqual(st, 201, created)
        self._assert_outer_hparams(created, 0.7, 0.9)
        st, detail = call(self.base, "GET", f"/api/v1/diloco/rounds/{created['round_id']}")
        self.assertEqual(st, 200, detail)
        self._assert_outer_hparams(detail, 0.7, 0.9)

        st, camp = call(self.base, "POST", "/api/v1/campaigns", {
            "name": "diloco-char-override", "fixed_steps": 10, "dataset_hash": "ds-char-ov", "seed": 7,
        }, token=self.admin)
        self.assertEqual(st, 201, camp)
        st, overridden = self._create_round(
            campaign_id=camp["id"], inner_steps=8, outer_lr=0.4, outer_momentum=0.2,
        )
        self.assertEqual(st, 201, overridden)
        self._assert_outer_hparams(overridden, 0.4, 0.2)

    def test_round_creation_requires_admin_token(self):
        st, body = call(self.base, "POST", "/api/v1/admin/diloco/rounds", {
            "campaign_id": self.campaign_id, "inner_steps": 8,
        })
        self.assertEqual(st, 401, body)
        st, body = call(self.base, "POST", "/api/v1/admin/diloco/rounds", {
            "campaign_id": self.campaign_id, "inner_steps": 8,
        }, token=self.token_a)
        self.assertEqual(st, 401, body)
        st, body = call(self.base, "POST", "/api/v1/admin/diloco/rounds", {
            "campaign_id": self.campaign_id, "inner_steps": 8,
        }, token="wrong-admin")
        self.assertEqual(st, 401, body)
        st, created = self._create_round(inner_steps=8)
        self.assertEqual(st, 201, created)
        self.assertEqual(created["status"], "OPEN")
        self.assertTrue(created["base_checkpoint_sha256"])

    def test_multi_worker_join_assigns_distinct_shards(self):
        st, rnd = self._create_round(inner_steps=8)
        self.assertEqual(st, 201, rnd)
        st, join_a = call(self.base, "POST", f"/api/v1/diloco/rounds/{rnd['round_id']}/join", {
            "worker_id": "miner-a", "operator": "op-a",
        }, token=self.token_a)
        st_b, join_b = call(self.base, "POST", f"/api/v1/diloco/rounds/{rnd['round_id']}/join", {
            "worker_id": "miner-b", "operator": "op-b",
        }, token=self.token_b)
        self.assertEqual(st, 200, join_a)
        self.assertEqual(st_b, 200, join_b)
        self.assertNotEqual(join_a["shard_id"], join_b["shard_id"])
        self.assertEqual(join_a["base_checkpoint_sha256"], rnd["base_checkpoint_sha256"])
        st, again = call(self.base, "POST", f"/api/v1/diloco/rounds/{rnd['round_id']}/join", {
            "worker_id": "miner-a",
        }, token=self.token_a)
        self.assertEqual(st, 200, again)
        self.assertEqual(again["shard_id"], join_a["shard_id"])
        st, spoof = call(self.base, "POST", f"/api/v1/diloco/rounds/{rnd['round_id']}/join", {
            "worker_id": "miner-b", "operator": "op-a",
        }, token=self.token_a)
        self.assertEqual(st, 403, spoof)

    def _run_worker(self, token, worker_id, operator, round_id):
        return diloco_worker.run_round(
            coord_url=self.base,
            token=token,
            worker_id=worker_id,
            operator=operator,
            round_id=round_id,
        )

    def test_two_workers_two_rounds_reduce_val_loss_and_credit_ledger(self):
        losses = []
        for _ in range(2):
            st, rnd = self._create_round()
            self.assertEqual(st, 201, rnd)
            self._run_worker(self.token_a, "miner-a", "op-a", rnd["round_id"])
            self._run_worker(self.token_b, "miner-b", "op-b", rnd["round_id"])
            st, detail = call(self.base, "GET", f"/api/v1/diloco/rounds/{rnd['round_id']}")
            self.assertEqual(st, 200, detail)
            self.assertEqual(detail["status"], "COMPLETED")
            self.assertIsNotNone(detail["global_val_loss"])
            self.assertTrue(detail["next_checkpoint_sha256"])
            losses.append(detail["global_val_loss"])
        self.assertLess(losses[0], 3.13)
        self.assertLess(losses[1], losses[0])
        st, status = call(self.base, "GET", "/api/v1/diloco/status")
        self.assertEqual(st, 200, status)
        self.assertGreaterEqual(status["total_diloco_credits"], 80 * 2 * 2)
        self.assertGreaterEqual(len(status["global_val_loss_progression"]), 2)
        st, ledger = call(self.base, "GET", f"/api/v1/contributions/{self.campaign_id}")
        self.assertEqual(st, 200, ledger)
        diloco_rows = [e for e in ledger["entries"] if e["kind"] == "DILOCO"]
        self.assertEqual(len(diloco_rows), 4)
        workers = {e["worker_id"] for e in diloco_rows}
        self.assertEqual(workers, {"miner-a", "miner-b"})
        for entry in diloco_rows:
            self.assertEqual(entry["status"], "VERIFIED")
            self.assertEqual(entry["credit_units"], 80)
        credited = {w["worker_id"]: w["credited_units"] for w in ledger["summary"]["workers"]}
        self.assertEqual(credited["miner-a"], 160)
        self.assertEqual(credited["miner-b"], 160)

    def _join_and_payload(self, round_id, token, worker_id, operator):
        st, joined = call(self.base, "POST", f"/api/v1/diloco/rounds/{round_id}/join", {
            "worker_id": worker_id, "operator": operator,
        }, token=token)
        self.assertEqual(st, 200, joined)
        theta = decompress_params(joined["checkpoint"], expected_n=PARAM_COUNT)
        delta = [0.01] * PARAM_COUNT
        packed = compress_params(delta)
        decoded = decompress_params(packed, expected_n=PARAM_COUNT)
        return joined, {
            "worker_id": worker_id,
            "operator": operator,
            "steps_completed": joined["inner_steps"],
            "local_val_loss": 2.5,
            "delta_l2_norm": l2_norm(decoded),
            "delta": packed,
        }, theta

    def _open_reject_round(self):
        st, camp = call(self.base, "POST", "/api/v1/campaigns", {
            "name": "diloco-reject", "fixed_steps": 10, "dataset_hash": "ds-reject", "seed": 42,
        }, token=self.admin)
        self.assertEqual(st, 201, camp)
        st, rnd = self._create_round(campaign_id=camp["id"], inner_steps=8, max_delta_norm=1.0)
        self.assertEqual(st, 201, rnd)
        _, good, _ = self._join_and_payload(rnd["round_id"], self.token_a, "miner-a", "op-a")
        return rnd["round_id"], good

    def test_rejects_nan_oversized_corrupt_and_duplicate_deltas(self):
        rid, good = self._open_reject_round()
        nan_packed = compress_params([float("nan")] + [0.0] * (PARAM_COUNT - 1))
        st, body = call(self.base, "POST", f"/api/v1/diloco/rounds/{rid}/delta", {
            **good, "delta": nan_packed, "delta_l2_norm": 1.0,
        }, token=self.token_a)
        self.assertEqual(st, 400, body)

        rid, good = self._open_reject_round()
        huge = compress_params([50.0] * PARAM_COUNT)
        decoded = decompress_params(huge, expected_n=PARAM_COUNT)
        st, body = call(self.base, "POST", f"/api/v1/diloco/rounds/{rid}/delta", {
            **good, "delta": huge, "delta_l2_norm": l2_norm(decoded),
        }, token=self.token_a)
        self.assertEqual(st, 400, body)
        self.assertIn("max_delta_norm", body["error"])
        st, detail = call(self.base, "GET", f"/api/v1/diloco/rounds/{rid}")
        self.assertEqual(st, 200, detail)
        self.assertEqual(detail["deltas"][0]["status"], "REJECTED")

        rid, good = self._open_reject_round()
        bad_hash = dict(good["delta"])
        bad_hash["payload_sha256"] = "00" * 32
        st, body = call(self.base, "POST", f"/api/v1/diloco/rounds/{rid}/delta", {
            **good, "delta": bad_hash,
        }, token=self.token_a)
        self.assertEqual(st, 400, body)

        rid, good = self._open_reject_round()
        oversized = dict(good["delta"])
        oversized["payload_b64"] = "A" * (400 * 1024)
        oversized["payload_sha256"] = "ab" * 32
        st, body = call(self.base, "POST", f"/api/v1/diloco/rounds/{rid}/delta", {
            **good, "delta": oversized,
        }, token=self.token_a)
        self.assertIn(st, (400, 413), body)

        rid, good = self._open_reject_round()
        st, body = call(self.base, "POST", f"/api/v1/diloco/rounds/{rid}/delta", good, token=self.token_a)
        self.assertEqual(st, 200, body)
        st, dup = call(self.base, "POST", f"/api/v1/diloco/rounds/{rid}/delta", good, token=self.token_a)
        self.assertEqual(st, 409, dup)

        st, admin = call(self.base, "POST", f"/api/v1/admin/diloco/rounds/{rid}/aggregate")
        self.assertEqual(st, 401, admin)

    def test_nginx_blocks_admin_diloco_and_exposes_public_reads(self):
        with open(NGINX, encoding="utf-8") as fh:
            text = fh.read()
        self.assertIn("location ^~ /api/v1/admin/", text)
        self.assertIn("return 404;", text)
        self.assertIn("location = /api/v1/diloco/status", text)
        self.assertIn("/api/v1/diloco/rounds/[0-9]+/join", text)
        self.assertIn("/api/v1/diloco/rounds/[0-9]+/delta", text)
        self.assertIn("checkpoint\\.bin", text)
        self.assertIn("delta\\.bin", text)
        self.assertIn("location = /api/v1/wallet/challenge", text)
        self.assertIn("location = /api/v1/wallet/register", text)


if __name__ == "__main__":
    unittest.main()
