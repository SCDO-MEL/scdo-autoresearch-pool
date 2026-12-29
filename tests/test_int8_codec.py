"""int8-zlib blockwise deltas, mixed-round aggregation, and worker opt-in."""
from __future__ import annotations

import json
import math
import os
import random
import secrets
import shutil
import struct
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
import zlib

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "coordinator"))
sys.path.insert(0, os.path.join(ROOT, "worker"))

import app as coord  # noqa: E402
from auth import AuthConfig  # noqa: E402
from diloco_blob import (  # noqa: E402
    DilocoBlobError,
    compress_f16_zlib,
    compress_int8_zlib,
    decompress_delta_zlib,
    decompress_f16_zlib,
    decompress_int8_zlib,
    pack_int8_blockwise,
)
from diloco_torch import MODEL_ID as GPT_MODEL_ID  # noqa: E402
from diloco_torch import PARAM_COUNT as GPT_PARAM_COUNT  # noqa: E402
import diloco_worker  # noqa: E402

MAX_BLOB = 32 * 1024 * 1024


def cosine(a, b):
    dot = 0.0
    na = 0.0
    nb = 0.0
    for x, y in zip(a, b):
        fx = float(x)
        fy = float(y)
        dot += fx * fy
        na += fx * fx
        nb += fy * fy
    denom = math.sqrt(na) * math.sqrt(nb)
    if denom <= 0.0:
        return 0.0
    return dot / denom


def realistic_delta(n, seed=7):
    rng = random.Random(seed)
    values = []
    acc = 0.0
    for _ in range(n):
        acc = 0.92 * acc + rng.uniform(-0.02, 0.02)
        values.append(acc)
    return values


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
    hdrs = dict(headers or {})
    if token:
        hdrs["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(base + path, data=data, method=method, headers=hdrs)
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            raw = resp.read()
            parsed = json.loads(raw) if raw[:1] in (b"{", b"[") else raw
            return resp.status, parsed, dict(resp.headers)
    except urllib.error.HTTPError as exc:
        raw = exc.read()
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            parsed = {"error": raw.decode("utf-8", "replace")}
        return exc.code, parsed, dict(exc.headers)


class Int8CodecTests(unittest.TestCase):
    def test_roundtrip_cosine_and_smaller_wire_size(self):
        values = realistic_delta(8192)
        packed_i8 = compress_int8_zlib(values, max_compressed_bytes=MAX_BLOB)
        packed_f16 = compress_f16_zlib(values, max_compressed_bytes=MAX_BLOB)
        decoded = decompress_int8_zlib(packed_i8, expected_n=len(values), max_compressed_bytes=MAX_BLOB)
        mixed = decompress_delta_zlib(packed_i8, expected_n=len(values), max_compressed_bytes=MAX_BLOB)
        f16_decoded = decompress_delta_zlib(packed_f16, expected_n=len(values), max_compressed_bytes=MAX_BLOB)
        self.assertEqual(len(decoded), len(values))
        self.assertGreater(cosine(values, decoded), 0.999)
        self.assertGreater(cosine(values, mixed), 0.999)
        self.assertEqual(len(f16_decoded), len(values))
        self.assertLess(len(packed_i8), len(packed_f16))

    def test_malformed_payloads_are_rejected(self):
        values = realistic_delta(64)
        packed = compress_int8_zlib(values, max_compressed_bytes=MAX_BLOB)
        with self.assertRaises(DilocoBlobError):
            decompress_int8_zlib(b"not-zlib", expected_n=64, max_compressed_bytes=MAX_BLOB)
        with self.assertRaises(DilocoBlobError):
            decompress_int8_zlib(packed, expected_n=32, max_compressed_bytes=MAX_BLOB)
        with self.assertRaises(DilocoBlobError):
            decompress_int8_zlib(packed + b"xxxx", expected_n=64, max_compressed_bytes=MAX_BLOB)
        truncated = zlib.compress(pack_int8_blockwise(values)[:-3], level=6)
        with self.assertRaises(DilocoBlobError):
            decompress_int8_zlib(truncated, expected_n=64, max_compressed_bytes=MAX_BLOB)
        bad_magic = bytearray(pack_int8_blockwise(values))
        bad_magic[0:4] = b"XXXX"
        with self.assertRaises(DilocoBlobError):
            decompress_int8_zlib(zlib.compress(bytes(bad_magic), level=6), expected_n=64, max_compressed_bytes=MAX_BLOB)
        bad_block = bytearray(pack_int8_blockwise(values))
        struct.pack_into("<H", bad_block, 8, 8)
        with self.assertRaises(DilocoBlobError):
            decompress_int8_zlib(zlib.compress(bytes(bad_block), level=6), expected_n=64, max_compressed_bytes=MAX_BLOB)
        nan_scale = bytearray(pack_int8_blockwise(values))
        nan_scale[14:16] = struct.pack("<e", float("nan"))
        with self.assertRaises(DilocoBlobError):
            decompress_int8_zlib(zlib.compress(bytes(nan_scale), level=6), expected_n=64, max_compressed_bytes=MAX_BLOB)
        with self.assertRaises(DilocoBlobError):
            decompress_delta_zlib(zlib.compress(b"nope", level=6), expected_n=4, max_compressed_bytes=MAX_BLOB)

    def test_worker_encoding_defaults_to_f16_and_opt_in_int8(self):
        self.assertEqual(diloco_worker.resolve_delta_encoding(""), "f16-zlib")
        self.assertEqual(diloco_worker.resolve_delta_encoding("int8-zlib"), "int8-zlib")
        with self.assertRaises(RuntimeError):
            diloco_worker.resolve_delta_encoding("fp8")
        delta = [1e-4] * GPT_PARAM_COUNT
        packed, decoded = diloco_worker.compress_gpt_delta(delta, encoding="f16-zlib")
        self.assertEqual(len(decoded), GPT_PARAM_COUNT)
        roundtrip = decompress_f16_zlib(packed, expected_n=GPT_PARAM_COUNT, max_compressed_bytes=MAX_BLOB)
        self.assertEqual(len(roundtrip), GPT_PARAM_COUNT)
        packed_i8, decoded_i8 = diloco_worker.compress_gpt_delta(delta, encoding="int8-zlib")
        self.assertEqual(len(decoded_i8), GPT_PARAM_COUNT)
        self.assertLess(len(packed_i8), len(packed))


class MixedEncodingRoundTests(unittest.TestCase):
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
            "name": "int8-mix", "fixed_steps": 10, "dataset_hash": "ds-int8", "seed": 3,
        }, token=self.admin)
        self.assertEqual(st, 201, camp)
        self.campaign_id = camp["id"]

    def tearDown(self):
        self.httpd.shutdown()
        self.httpd.server_close()
        self.httpd.store.close()
        shutil.rmtree(self.tmp)

    def _post_delta(self, round_id, token, packed):
        headers = {
            "X-Steps-Completed": "2",
            "X-Local-Val-Loss": "2.5",
            "X-Delta-Sha256": __import__("hashlib").sha256(packed).hexdigest(),
            "X-Device": "cpu",
            "X-Gpu-Name": "cpu",
        }
        return bytes_call(
            self.base, "POST", f"/api/v1/diloco/rounds/{round_id}/delta.bin",
            data=packed, token=token, headers=headers,
        )

    def test_mixed_f16_and_int8_round_aggregates(self):
        st, rnd = json_call(self.base, "POST", "/api/v1/admin/diloco/rounds", {
            "campaign_id": self.campaign_id,
            "model_id": GPT_MODEL_ID,
            "inner_steps": 2,
            "min_participants": 2,
        }, token=self.admin)
        self.assertEqual(st, 201, rnd)
        rid = rnd["round_id"]
        st, join_a = json_call(self.base, "POST", f"/api/v1/diloco/rounds/{rid}/join", {
            "worker_id": "miner-a", "operator": "op-a",
        }, token=self.token_a)
        st_b, join_b = json_call(self.base, "POST", f"/api/v1/diloco/rounds/{rid}/join", {
            "worker_id": "miner-b", "operator": "op-b",
        }, token=self.token_b)
        self.assertEqual(st, 200, join_a)
        self.assertEqual(st_b, 200, join_b)
        delta = [1e-4] * GPT_PARAM_COUNT
        packed_f16 = compress_f16_zlib(delta, max_compressed_bytes=MAX_BLOB)
        packed_i8 = compress_int8_zlib(delta, max_compressed_bytes=MAX_BLOB)
        st, body, _ = self._post_delta(rid, self.token_a, packed_f16)
        self.assertEqual(st, 200, body)
        self.assertFalse(body["aggregated"])
        st, body, _ = self._post_delta(rid, self.token_b, packed_i8)
        self.assertEqual(st, 200, body)
        self.assertTrue(body["aggregated"])
        st, detail = json_call(self.base, "GET", f"/api/v1/diloco/rounds/{rid}")
        self.assertEqual(st, 200, detail)
        self.assertEqual(detail["status"], "COMPLETED")
        self.assertTrue(detail["next_checkpoint_sha256"])

    def test_malformed_int8_delta_is_rejected(self):
        st, rnd = json_call(self.base, "POST", "/api/v1/admin/diloco/rounds", {
            "campaign_id": self.campaign_id,
            "model_id": GPT_MODEL_ID,
            "inner_steps": 2,
            "min_participants": 2,
        }, token=self.admin)
        self.assertEqual(st, 201, rnd)
        rid = rnd["round_id"]
        json_call(self.base, "POST", f"/api/v1/diloco/rounds/{rid}/join", {
            "worker_id": "miner-a", "operator": "op-a",
        }, token=self.token_a)
        blob = zlib.compress(b"I8Z1-truncated", level=6)
        st, body, _ = self._post_delta(rid, self.token_a, blob)
        self.assertEqual(st, 400, body)


if __name__ == "__main__":
    unittest.main()
