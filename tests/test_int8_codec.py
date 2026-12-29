"""int8-zlib blockwise deltas, mixed-round aggregation, and worker opt-in."""
from __future__ import annotations

import hashlib
import math
import os
import random
import secrets
import struct
import sys
import unittest
import zlib

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "coordinator"))
sys.path.insert(0, os.path.join(ROOT, "worker"))
sys.path.insert(0, os.path.join(ROOT, "tests"))

import app as coord  # noqa: E402
from auth import AuthConfig  # noqa: E402
from coord_harness import LiveCoordinator, bytes_exchange, json_exchange  # noqa: E402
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
        cases = [
            (b"not-zlib", 64),
            (packed, 32),
            (packed + b"xxxx", 64),
            (zlib.compress(pack_int8_blockwise(values)[:-3], level=6), 64),
        ]
        for blob, expected_n in cases:
            with self.assertRaises(DilocoBlobError):
                decompress_int8_zlib(blob, expected_n=expected_n, max_compressed_bytes=MAX_BLOB)
        bad_magic = bytearray(pack_int8_blockwise(values))
        bad_magic[0:4] = b"XXXX"
        bad_block = bytearray(pack_int8_blockwise(values))
        struct.pack_into("<H", bad_block, 8, 8)
        nan_scale = bytearray(pack_int8_blockwise(values))
        nan_scale[14:16] = struct.pack("<e", float("nan"))
        for mutated in (bad_magic, bad_block, nan_scale):
            with self.assertRaises(DilocoBlobError):
                decompress_int8_zlib(
                    zlib.compress(bytes(mutated), level=6),
                    expected_n=64,
                    max_compressed_bytes=MAX_BLOB,
                )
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
        self.admin = secrets.token_hex(16)
        self.token_a = secrets.token_hex(16)
        self.token_b = secrets.token_hex(16)
        auth = AuthConfig(
            admin_token=self.admin,
            worker_tokens={
                self.token_a: {"worker_id": "miner-a", "operator": "op-a"},
                self.token_b: {"worker_id": "miner-b", "operator": "op-b"},
            },
        )
        self.live = LiveCoordinator(coord, auth=auth, prefix="int8-mix-").start()
        st, camp = json_exchange(self.live.base, "POST", "/api/v1/campaigns", {
            "name": "int8-mix", "fixed_steps": 10, "dataset_hash": "ds-int8", "seed": 3,
        }, token=self.admin)
        self.assertEqual(st, 201, camp)
        self.campaign_id = camp["id"]

    def tearDown(self):
        self.live.stop()

    def _open_round(self):
        st, rnd = json_exchange(self.live.base, "POST", "/api/v1/admin/diloco/rounds", {
            "campaign_id": self.campaign_id,
            "model_id": GPT_MODEL_ID,
            "inner_steps": 2,
            "min_participants": 2,
        }, token=self.admin)
        self.assertEqual(st, 201, rnd)
        return int(rnd["round_id"])

    def _join(self, round_id, token, worker_id, operator):
        return json_exchange(self.live.base, "POST", f"/api/v1/diloco/rounds/{round_id}/join", {
            "worker_id": worker_id, "operator": operator,
        }, token=token)

    def _post_delta(self, round_id, token, packed):
        headers = {
            "X-Steps-Completed": "2",
            "X-Local-Val-Loss": "2.5",
            "X-Delta-Sha256": hashlib.sha256(packed).hexdigest(),
            "X-Device": "cpu",
            "X-Gpu-Name": "cpu",
        }
        return bytes_exchange(
            self.live.base, "POST", f"/api/v1/diloco/rounds/{round_id}/delta.bin",
            data=packed, token=token, headers=headers,
        )

    def test_mixed_f16_and_int8_round_aggregates(self):
        rid = self._open_round()
        st, join_a = self._join(rid, self.token_a, "miner-a", "op-a")
        st_b, join_b = self._join(rid, self.token_b, "miner-b", "op-b")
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
        st, detail = json_exchange(self.live.base, "GET", f"/api/v1/diloco/rounds/{rid}")
        self.assertEqual(st, 200, detail)
        self.assertEqual(detail["status"], "COMPLETED")
        self.assertTrue(detail["next_checkpoint_sha256"])

    def test_malformed_int8_delta_is_rejected(self):
        rid = self._open_round()
        self._join(rid, self.token_a, "miner-a", "op-a")
        blob = zlib.compress(b"I8Z1-truncated", level=6)
        st, body, _ = self._post_delta(rid, self.token_a, blob)
        self.assertEqual(st, 400, body)


if __name__ == "__main__":
    unittest.main()
