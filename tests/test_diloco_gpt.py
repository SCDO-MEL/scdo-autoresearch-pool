"""GPT mini DiLoCo blobs, sharding defaults, and optional PyTorch checks."""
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
from diloco_blob import (  # noqa: E402
    BlobStore,
    DilocoBlobError,
    compress_f16_zlib,
    decompress_f16_zlib,
    l2_norm_vec,
    nesterov_outer_step_vec,
    sha256_hex,
    validate_sha256_hex,
)
from diloco_torch import (  # noqa: E402
    MODEL_ID as GPT_MODEL_ID,
    PARAM_COUNT as GPT_PARAM_COUNT,
    default_n_shards,
    init_params as init_gpt_params,
    shard_bytes,
    try_import_torch,
)
import diloco_worker  # noqa: E402

NGINX = os.path.join(ROOT, "deploy", "nginx", "scdo-coordinator.conf")
TORCH, _NN, _F = try_import_torch()


def json_call(base, method, path, body=None, token=None):
    data = json.dumps(body).encode() if body is not None else None
    headers = {"Content-Type": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(base + path, data=data, method=method, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            return resp.status, json.loads(resp.read())
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read())


def bytes_call(base, method, path, data=None, token=None, headers=None):
    req_headers = dict(headers or {})
    if token:
        req_headers["Authorization"] = f"Bearer {token}"
    if data is not None and "Content-Type" not in req_headers:
        req_headers["Content-Type"] = "application/octet-stream"
    req = urllib.request.Request(base + path, data=data, method=method, headers=req_headers)
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            payload = resp.read()
            headers = dict(resp.headers)
            ctype = headers.get("Content-Type") or headers.get("Content-type") or ""
            if "json" in ctype:
                return resp.status, json.loads(payload), headers
            return resp.status, payload, headers
    except urllib.error.HTTPError as exc:
        payload = exc.read()
        try:
            parsed = json.loads(payload)
        except json.JSONDecodeError:
            parsed = payload
        return exc.code, parsed, dict(exc.headers or {})


class DilocoGptMathTests(unittest.TestCase):
    def test_n_shards_default_is_at_least_four(self):
        self.assertEqual(default_n_shards(2), 4)
        self.assertEqual(default_n_shards(4), 4)
        self.assertEqual(default_n_shards(6), 6)

    def test_corpus_shards_are_deterministic_and_distinct(self):
        shards = [shard_bytes(i, 4) for i in range(4)]
        self.assertEqual(shard_bytes(0, 4), shards[0])
        self.assertEqual(len(set(shards)), 4)
        for shard in shards:
            self.assertGreater(len(shard), 256)

    def test_nesterov_vector_step_matches_scalar_formula(self):
        theta = [0.2, -0.1, 0.4]
        delta = [0.05, 0.01, -0.02]
        momentum = [0.0, 0.0, 0.0]
        new_theta, new_m = nesterov_outer_step_vec(
            theta, delta, momentum, outer_lr=0.7, outer_momentum=0.9
        )
        self.assertEqual(len(new_theta), 3)
        self.assertTrue(all(math.isfinite(float(x)) for x in list(new_theta) + list(new_m)))
        expected_m = [0.05, 0.01, -0.02]
        expected_t = [
            0.2 - 0.7 * (0.05 + 0.9 * 0.05),
            -0.1 - 0.7 * (0.01 + 0.9 * 0.01),
            0.4 - 0.7 * (-0.02 + 0.9 * -0.02),
        ]
        for got, want in zip(new_theta, expected_t):
            self.assertAlmostEqual(float(got), want, places=5)

    def test_blob_store_rejects_path_traversal_and_roundtrips(self):
        tmp = tempfile.mkdtemp()
        try:
            store = BlobStore(os.path.join(tmp, "diloco_blobs"))
            digest = store.write(b"hello-diloco")
            self.assertEqual(store.read(digest), b"hello-diloco")
            for bad in ("../" + "a" * 61, "abcd", "g" * 64, "0" * 63 + "/", "..%2f" + "b" * 59):
                with self.assertRaises(DilocoBlobError):
                    store.path_for(bad)
            with self.assertRaises(DilocoBlobError):
                validate_sha256_hex("../" + "c" * 61)
        finally:
            shutil.rmtree(tmp)

    def test_f16_zlib_roundtrip_and_nan_rejected_on_unpack(self):
        values = [0.25, -1.5, 0.0, 3.5]
        packed = compress_f16_zlib(values, max_compressed_bytes=1024)
        decoded = decompress_f16_zlib(packed, expected_n=4, max_compressed_bytes=1024)
        self.assertEqual(len(decoded), 4)
        self.assertGreater(l2_norm_vec(decoded), 0.0)
        nan_packed = compress_f16_zlib([float("nan"), 0.0], max_compressed_bytes=1024)
        with self.assertRaises(DilocoBlobError):
            decompress_f16_zlib(nan_packed, expected_n=2, max_compressed_bytes=1024)


@unittest.skipIf(TORCH is None, "PyTorch is not installed")
class DilocoGptTorchTests(unittest.TestCase):
    def test_forward_backward_and_delta(self):
        from diloco_torch import _build_module, dump_params, load_params

        theta = init_gpt_params(7)
        self.assertEqual(len(theta), GPT_PARAM_COUNT)
        model = _build_module()
        load_params(model, theta)
        idx = TORCH.randint(0, 256, (2, 32))
        logits = model(idx)
        self.assertEqual(tuple(logits.shape), (2, 32, 256))
        loss = TORCH.nn.functional.cross_entropy(logits.reshape(-1, 256), idx.reshape(-1))
        self.assertTrue(math.isfinite(float(loss.detach())))
        loss.backward()
        grads = [p.grad for p in model.parameters() if p.grad is not None]
        self.assertTrue(grads)
        dumped = dump_params(model)
        self.assertEqual(len(dumped), GPT_PARAM_COUNT)
        delta = [float(a) - float(b) for a, b in zip(theta[:16], dumped[:16])]
        self.assertEqual(len(delta), 16)

    def test_inner_train_cpu_returns_finite_delta(self):
        from diloco_torch import inner_train

        theta = init_gpt_params(3)
        theta_h, loss, info = inner_train(
            theta, shard_id=1, seed=11, steps=1, lr=3e-4, optimizer="adamw",
            n_shards=4, device="cpu", batch_size=2,
        )
        self.assertEqual(len(theta_h), GPT_PARAM_COUNT)
        self.assertTrue(math.isfinite(loss))
        self.assertEqual(info["device"], "cpu")
        delta = [float(a) - float(b) for a, b in zip(theta, theta_h)]
        self.assertTrue(any(abs(x) > 0.0 for x in delta[:64]))


class DilocoGptHttpTests(unittest.TestCase):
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
        st, camp = json_call(self.base, "POST", "/api/v1/campaigns", {
            "name": "diloco-gpt", "fixed_steps": 10, "dataset_hash": "ds-gpt", "seed": 42,
        }, token=self.admin)
        self.assertEqual(st, 201, camp)
        self.campaign_id = camp["id"]

    def tearDown(self):
        self.httpd.shutdown()
        self.httpd.server_close()
        self.httpd.store.close()
        shutil.rmtree(self.tmp)

    def _create_round(self, **overrides):
        body = {
            "campaign_id": self.campaign_id,
            "model_id": GPT_MODEL_ID,
            "inner_steps": 2,
            "min_participants": 2,
        }
        body.update(overrides)
        return json_call(self.base, "POST", "/api/v1/admin/diloco/rounds", body, token=self.admin)

    def _join(self, round_id, token, worker_id, operator):
        return json_call(self.base, "POST", f"/api/v1/diloco/rounds/{round_id}/join", {
            "worker_id": worker_id, "operator": operator,
        }, token=token)

    def _small_delta_blob(self, scale=1e-4):
        delta = [scale] * GPT_PARAM_COUNT
        packed = compress_f16_zlib(delta, max_compressed_bytes=32 * 1024 * 1024)
        decoded = decompress_f16_zlib(packed, expected_n=GPT_PARAM_COUNT, max_compressed_bytes=32 * 1024 * 1024)
        return packed, decoded

    def _post_delta(self, round_id, token, packed, steps=2, extra=None):
        headers = {
            "X-Steps-Completed": str(steps),
            "X-Local-Val-Loss": "2.5",
            "X-Delta-Sha256": sha256_hex(packed),
            "X-Device": "cpu",
            "X-Gpu-Name": "cpu",
            "X-Peak-Vram-Mb": "0",
            "X-Tokens-Per-Sec": "10",
        }
        if extra:
            headers.update(extra)
        return bytes_call(
            self.base, "POST", f"/api/v1/diloco/rounds/{round_id}/delta.bin",
            data=packed, token=token, headers=headers,
        )

    def _assert_outer_hparams(self, rnd, outer_lr, outer_momentum):
        self.assertTrue(math.isclose(float(rnd["outer_lr"]), outer_lr))
        self.assertTrue(math.isclose(float(rnd["outer_momentum"]), outer_momentum))

    def test_gpt_round_defaults_n_shards_and_keeps_char_lm_default(self):
        st, rnd = self._create_round()
        self.assertEqual(st, 201, rnd)
        self.assertEqual(rnd["n_shards"], 4)
        self.assertEqual(rnd["model_id"], GPT_MODEL_ID)
        st, camp = json_call(self.base, "POST", "/api/v1/campaigns", {
            "name": "char", "fixed_steps": 10, "dataset_hash": "ds-char", "seed": 7,
        }, token=self.admin)
        self.assertEqual(st, 201, camp)
        st, char_rnd = json_call(self.base, "POST", "/api/v1/admin/diloco/rounds", {
            "campaign_id": camp["id"], "model_id": "diloco-char-lm-v1", "inner_steps": 8,
        }, token=self.admin)
        self.assertEqual(st, 201, char_rnd)
        self.assertEqual(char_rnd["n_shards"], 2)

    def test_gpt_round_defaults_outer_hparams_and_accepts_overrides(self):
        st, created = self._create_round()
        self.assertEqual(st, 201, created)
        self._assert_outer_hparams(created, 0.3, 0.5)
        st, detail = json_call(self.base, "GET", f"/api/v1/diloco/rounds/{created['round_id']}")
        self.assertEqual(st, 200, detail)
        self._assert_outer_hparams(detail, 0.3, 0.5)

        st, overridden = self._create_round(
            campaign_id=self._fresh_campaign(), outer_lr=0.7, outer_momentum=0.9,
        )
        self.assertEqual(st, 201, overridden)
        self._assert_outer_hparams(overridden, 0.7, 0.9)

        st, camp = json_call(self.base, "POST", "/api/v1/campaigns", {
            "name": "char-outer", "fixed_steps": 10, "dataset_hash": "ds-char-outer", "seed": 7,
        }, token=self.admin)
        self.assertEqual(st, 201, camp)
        st, char_rnd = json_call(self.base, "POST", "/api/v1/admin/diloco/rounds", {
            "campaign_id": camp["id"], "model_id": "diloco-char-lm-v1", "inner_steps": 8,
        }, token=self.admin)
        self.assertEqual(st, 201, char_rnd)
        self._assert_outer_hparams(char_rnd, 0.7, 0.9)
        st, char_override = json_call(self.base, "POST", "/api/v1/admin/diloco/rounds", {
            "campaign_id": self._fresh_char_campaign(),
            "model_id": "diloco-char-lm-v1",
            "inner_steps": 8,
            "outer_lr": 0.25,
            "outer_momentum": 0.1,
        }, token=self.admin)
        self.assertEqual(st, 201, char_override)
        self._assert_outer_hparams(char_override, 0.25, 0.1)

    def test_binary_checkpoint_and_delta_roundtrip_aggregates(self):
        st, rnd = self._create_round()
        self.assertEqual(st, 201, rnd)
        rid = rnd["round_id"]
        st, join_a = self._join(rid, self.token_a, "miner-a", "op-a")
        st_b, join_b = self._join(rid, self.token_b, "miner-b", "op-b")
        self.assertEqual(st, 200, join_a)
        self.assertEqual(st_b, 200, join_b)
        self.assertNotEqual(join_a["shard_id"], join_b["shard_id"])
        self.assertEqual(join_a["transport"], "blob")
        self.assertNotIn("payload_b64", join_a["checkpoint"])
        st, blob, headers = bytes_call(self.base, "GET", f"/api/v1/diloco/rounds/{rid}/checkpoint.bin")
        self.assertEqual(st, 200)
        self.assertEqual(headers.get("X-Checkpoint-Sha256"), rnd["base_checkpoint_sha256"])
        self.assertEqual(int(headers.get("X-Param-Count")), GPT_PARAM_COUNT)
        decoded = decompress_f16_zlib(blob, expected_n=GPT_PARAM_COUNT, max_compressed_bytes=32 * 1024 * 1024)
        self.assertEqual(len(decoded), GPT_PARAM_COUNT)
        packed, _decoded_delta = self._small_delta_blob()
        st, body, _ = self._post_delta(rid, self.token_a, packed)
        self.assertEqual(st, 200, body)
        self.assertFalse(body["aggregated"])
        st, body, _ = self._post_delta(rid, self.token_b, packed)
        self.assertEqual(st, 200, body)
        self.assertTrue(body["aggregated"])
        st, detail = json_call(self.base, "GET", f"/api/v1/diloco/rounds/{rid}")
        self.assertEqual(st, 200, detail)
        self.assertEqual(detail["status"], "COMPLETED")
        self.assertTrue(detail["next_checkpoint_sha256"])
        self.assertIn("loss_source", detail)
        self.assertIn("verify_verdict", detail)
        self.assertIn("base_val_loss", detail)
        self.assertIn("round_confidence", detail)
        for delta in detail["deltas"]:
            self.assertIn("peer_cosine", delta)
            self.assertIn("verify_flags", delta)
            self.assertIn("verify_verdict", delta)
        if TORCH is None:
            self.assertEqual(detail["loss_source"], "unavailable")
            self.assertIsNone(detail["global_val_loss"])
        else:
            self.assertEqual(detail["loss_source"], "coordinator_eval")
            self.assertIsNotNone(detail["global_val_loss"])
        blob_dir = os.path.join(self.tmp, "diloco_blobs")
        self.assertTrue(os.path.isdir(blob_dir))
        for name in os.listdir(blob_dir):
            self.assertRegex(name, r"^[0-9a-f]{64}\.bin$")
        db_path = os.path.join(self.tmp, "t.sqlite3")
        self.assertLess(os.path.getsize(db_path), 2 * 1024 * 1024)

    def test_binary_rejects_sha_mismatch_oversize_nan_and_duplicate(self):
        st, rnd = self._create_round(max_delta_norm=1.0)
        self.assertEqual(st, 201, rnd)
        rid = rnd["round_id"]
        self._join(rid, self.token_a, "miner-a", "op-a")
        packed, _ = self._small_delta_blob()
        st, body, _ = self._post_delta(rid, self.token_a, packed, extra={"X-Delta-Sha256": "00" * 32})
        self.assertEqual(st, 400, body)

        st, rnd = self._create_round(campaign_id=self._fresh_campaign(), max_delta_norm=1.0)
        rid = rnd["round_id"]
        self._join(rid, self.token_a, "miner-a", "op-a")
        nan_packed = compress_f16_zlib([float("nan")] + [0.0] * (GPT_PARAM_COUNT - 1), max_compressed_bytes=32 * 1024 * 1024)
        st, body, _ = self._post_delta(rid, self.token_a, nan_packed)
        self.assertEqual(st, 400, body)

        st, rnd = self._create_round(campaign_id=self._fresh_campaign(), max_delta_norm=1.0)
        rid = rnd["round_id"]
        self._join(rid, self.token_a, "miner-a", "op-a")
        huge, decoded = self._small_delta_blob(scale=1.0)
        self.assertGreater(l2_norm_vec(decoded), 1.0)
        st, body, _ = self._post_delta(rid, self.token_a, huge)
        self.assertEqual(st, 400, body)
        self.assertIn("max_delta_norm", body["error"])

        self.httpd.store.diloco.max_blob_bytes = 64
        st, rnd = self._create_round(campaign_id=self._fresh_campaign())
        rid = rnd["round_id"]
        self._join(rid, self.token_a, "miner-a", "op-a")
        packed, _ = self._small_delta_blob()
        st, body, _ = self._post_delta(rid, self.token_a, packed)
        self.assertEqual(st, 413, body)
        self.httpd.store.diloco.max_blob_bytes = 32 * 1024 * 1024

        st, rnd = self._create_round(campaign_id=self._fresh_campaign())
        rid = rnd["round_id"]
        self._join(rid, self.token_a, "miner-a", "op-a")
        packed, _ = self._small_delta_blob()
        st, body, _ = self._post_delta(rid, self.token_a, packed)
        self.assertEqual(st, 200, body)
        st, dup, _ = self._post_delta(rid, self.token_a, packed)
        self.assertEqual(st, 409, dup)

        st, body = json_call(self.base, "POST", f"/api/v1/diloco/rounds/{rid}/delta", {
            "worker_id": "miner-a", "operator": "op-a", "steps_completed": 2,
            "local_val_loss": 1.0, "delta_l2_norm": 1.0, "delta": {},
        }, token=self.token_a)
        self.assertEqual(st, 400, body)
        self.assertIn("delta.bin", body["error"])

    def test_json_delta_rejected_for_gpt_and_worker_requires_torch_message(self):
        st, rnd = self._create_round()
        rid = rnd["round_id"]
        self._join(rid, self.token_a, "miner-a", "op-a")
        st, body = json_call(self.base, "POST", f"/api/v1/diloco/rounds/{rid}/delta", {
            "worker_id": "miner-a", "operator": "op-a", "steps_completed": 2,
            "local_val_loss": 1.0, "delta_l2_norm": 1.0, "delta": {},
        }, token=self.token_a)
        self.assertEqual(st, 400, body)
        self.assertIn("delta.bin", body["error"])
        original = diloco_worker._torch_available
        diloco_worker._torch_available = lambda: False
        try:
            with self.assertRaises(RuntimeError) as ctx:
                diloco_worker.run_round(
                    coord_url=self.base, token=self.token_b, worker_id="miner-b",
                    operator="op-b", round_id=rid, device="cpu",
                )
            self.assertIn("PyTorch", str(ctx.exception))
        finally:
            diloco_worker._torch_available = original

    def test_nginx_exposes_binary_blob_routes(self):
        with open(NGINX, encoding="utf-8") as fh:
            text = fh.read()
        self.assertIn("checkpoint\\.bin", text)
        self.assertIn("delta\\.bin", text)
        self.assertIn("client_max_body_size 32m;", text)
        self.assertIn("client_max_body_size 1m;", text)

    def _fresh_campaign(self):
        st, camp = json_call(self.base, "POST", "/api/v1/campaigns", {
            "name": "diloco-gpt-extra", "fixed_steps": 10, "dataset_hash": "ds-gpt-x", "seed": 42,
        }, token=self.admin)
        self.assertEqual(st, 201, camp)
        return camp["id"]

    def _fresh_char_campaign(self):
        st, camp = json_call(self.base, "POST", "/api/v1/campaigns", {
            "name": "diloco-char-extra", "fixed_steps": 10, "dataset_hash": "ds-char-x", "seed": 11,
        }, token=self.admin)
        self.assertEqual(st, 201, camp)
        return camp["id"]


if __name__ == "__main__":
    unittest.main()
