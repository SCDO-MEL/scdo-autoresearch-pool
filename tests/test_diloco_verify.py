"""Coordinator-side DiLoCo verification, MAD confidence, and schema migration."""
from __future__ import annotations

import math
import os
import random
import shutil
import sqlite3
import sys
import tempfile
import unittest
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "coordinator"))
sys.path.insert(0, os.path.join(ROOT, "tests"))

import app as coord  # noqa: E402
from diloco_blob import compress_f16_zlib  # noqa: E402
from test_diloco_gpt import DilocoGptHttpTests, json_call  # noqa: E402
from diloco_math import (  # noqa: E402
    PARAM_COUNT,
    compress_params,
    decompress_params,
    l2_norm,
)
from diloco_torch import (  # noqa: E402
    PARAM_COUNT as GPT_PARAM_COUNT,
    try_evaluate_loss,
    try_import_torch,
)
from diloco_verify import (  # noqa: E402
    FLAG_DUPLICATE_PAYLOAD,
    FLAG_NORM_OUTLIER,
    FLAG_PEER_COSINE,
    cosine_similarity,
    duplicate_payload_indexes,
    is_regression,
    leave_one_out_indexes,
    mad,
    median,
    median_nonzero_adjacent_step,
    noise_floor,
    norm_outlier_indexes,
    peer_cosine_scores,
    round_confidence,
    select_aggregation_indexes,
    verify_accepted_deltas,
)

TORCH, _NN, _F = try_import_torch()

OLD_DILOCO_SCHEMA = """
CREATE TABLE IF NOT EXISTS diloco_rounds (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  campaign_id INTEGER NOT NULL,
  round_index INTEGER NOT NULL,
  model_id TEXT NOT NULL,
  inner_steps INTEGER NOT NULL,
  min_participants INTEGER NOT NULL,
  outer_lr REAL NOT NULL,
  outer_momentum REAL NOT NULL,
  max_delta_norm REAL NOT NULL,
  inner_lr REAL NOT NULL,
  optimizer TEXT NOT NULL,
  n_shards INTEGER NOT NULL,
  base_checkpoint_sha256 TEXT NOT NULL,
  next_checkpoint_sha256 TEXT,
  global_val_loss REAL,
  status TEXT NOT NULL,
  theta_json TEXT NOT NULL,
  momentum_json TEXT NOT NULL,
  created_at REAL NOT NULL,
  aggregated_at REAL,
  UNIQUE(campaign_id, round_index)
);
CREATE TABLE IF NOT EXISTS diloco_participants (
  round_id INTEGER NOT NULL,
  worker_id TEXT NOT NULL,
  operator TEXT,
  shard_id INTEGER NOT NULL,
  seed INTEGER NOT NULL,
  seed_start INTEGER NOT NULL,
  seed_end INTEGER NOT NULL,
  joined_at REAL NOT NULL,
  PRIMARY KEY (round_id, worker_id)
);
CREATE TABLE IF NOT EXISTS diloco_deltas (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  round_id INTEGER NOT NULL,
  worker_id TEXT NOT NULL,
  operator TEXT,
  payload_sha256 TEXT NOT NULL,
  delta_json TEXT NOT NULL,
  steps_completed INTEGER NOT NULL,
  local_val_loss REAL NOT NULL,
  delta_l2_norm REAL NOT NULL,
  status TEXT NOT NULL,
  reason TEXT,
  created_at REAL NOT NULL,
  UNIQUE(round_id, worker_id)
);
"""

ROUND_PUBLIC_KEYS = {
    "round_id", "campaign_id", "round_index", "model_id", "inner_steps",
    "min_participants", "outer_lr", "outer_momentum", "max_delta_norm",
    "inner_lr", "optimizer", "n_shards", "base_checkpoint_sha256", "status",
    "next_checkpoint_sha256", "global_val_loss", "created_at", "aggregated_at",
    "participants", "participant_count", "deltas", "accepted_participants",
    "checkpoint",
}
DELTA_PUBLIC_KEYS = {
    "worker_id", "operator", "payload_sha256", "steps_completed",
    "local_val_loss", "delta_l2_norm", "status", "reason", "created_at",
}
STATUS_ROUND_KEYS = {
    "round_id", "campaign_id", "round_index", "status", "model_id",
    "inner_steps", "participant_count", "accepted_participants",
    "min_participants", "global_val_loss", "base_checkpoint_sha256",
    "next_checkpoint_sha256",
}
PROGRESSION_KEYS = {"round_id", "campaign_id", "round_index", "global_val_loss"}
QUALITY_KEYS = {
    "loss_source", "base_val_loss", "noise_floor", "round_confidence",
    "regression", "verify_verdict",
}


class DilocoVerifyMathTests(unittest.TestCase):
    def test_median_odd_even_and_empty(self):
        self.assertEqual(median([]), 0.0)
        self.assertEqual(median([3.0]), 3.0)
        self.assertEqual(median([3.0, 1.0, 2.0]), 2.0)
        self.assertEqual(median([4.0, 1.0, 3.0, 2.0]), 2.5)

    def test_mad_matches_median_absolute_deviation(self):
        values = [1.0, 1.0, 2.0, 2.0, 4.0]
        self.assertEqual(median(values), 2.0)
        self.assertEqual(mad(values), 1.0)
        self.assertEqual(mad([]), 0.0)
        self.assertEqual(mad([5.0, 5.0, 5.0]), 0.0)

    def test_noise_floor_min_of_mad_and_adjacent_step(self):
        values = [1.0, 1.2, 1.1, 3.0]
        mad_value = mad(values)
        step = median_nonzero_adjacent_step(values)
        self.assertGreater(mad_value, 0.0)
        self.assertGreater(step, 0.0)
        self.assertEqual(noise_floor(values), min(mad_value, step))

    def test_noise_floor_uses_whichever_estimator_is_positive(self):
        identical = [2.0, 2.0, 2.0]
        self.assertEqual(mad(identical), 0.0)
        self.assertEqual(median_nonzero_adjacent_step(identical), 0.0)
        self.assertIsNone(noise_floor(identical))
        two_step = [1.0, 1.0, 2.0]
        self.assertEqual(mad(two_step), 0.0)
        self.assertGreater(median_nonzero_adjacent_step(two_step), 0.0)
        self.assertEqual(noise_floor(two_step), median_nonzero_adjacent_step(two_step))

    def test_round_confidence_requires_three_points(self):
        self.assertIsNone(round_confidence([1.0, 0.9], 1.0, 0.9))
        history = [1.0, 0.8, 0.7]
        floor = noise_floor(history)
        self.assertIsNotNone(floor)
        conf = round_confidence(history, 0.8, 0.7)
        self.assertAlmostEqual(conf, (0.8 - 0.7) / floor)

    def test_regression_is_informational_and_respects_margin(self):
        self.assertEqual(is_regression(1.0, 1.05, 0.1, abs_margin=0.0), 0)
        self.assertEqual(is_regression(1.0, 1.2, 0.1, abs_margin=0.0), 1)
        self.assertEqual(is_regression(None, 1.2, 0.1), 0)

    def test_peer_cosine_aligned_negated_and_n2_skip(self):
        aligned = [[1.0, 0.0, 0.0], [0.9, 0.1, 0.0], [1.1, -0.05, 0.0]]
        scores = peer_cosine_scores(aligned)
        self.assertEqual(len(scores), 3)
        for score in scores:
            self.assertIsNotNone(score)
            self.assertGreater(score, 0.9)
        negated = [[1.0, 0.0], [1.0, 0.0], [-1.0, 0.0]]
        neg_scores = peer_cosine_scores(negated)
        self.assertLess(neg_scores[2], 0.0)
        skipped = peer_cosine_scores([[1.0, 0.0], [0.0, 1.0]])
        self.assertEqual(skipped, [None, None])
        self.assertAlmostEqual(cosine_similarity([1.0, 0.0], [1.0, 0.0]), 1.0)
        self.assertAlmostEqual(cosine_similarity([1.0, 0.0], [-1.0, 0.0]), -1.0)

    def test_norm_outlier_and_duplicate_payload(self):
        self.assertEqual(norm_outlier_indexes([1.0, 1.1, 1.2], ratio=5.0), [])
        self.assertEqual(norm_outlier_indexes([1.0, 1.0, 6.0], ratio=5.0), [2])
        self.assertEqual(norm_outlier_indexes([0.0, 0.0, 0.0], ratio=5.0), [])
        self.assertEqual(duplicate_payload_indexes(["aa", "bb", "cc"]), [])
        self.assertEqual(duplicate_payload_indexes(["aa", "bb", "aa"]), [0, 2])

    def test_verify_accepted_flags_negated_outlier_and_duplicate(self):
        deltas = [[1.0, 0.0], [1.0, 0.0], [-1.0, 0.0]]
        results = verify_accepted_deltas(
            deltas,
            norms=[1.0, 1.0, 1.0],
            payload_sha256s=["a", "b", "c"],
            cosine_threshold=0.0,
        )
        self.assertEqual(results[2]["verify_verdict"], "SUSPECT")
        self.assertIn(FLAG_PEER_COSINE, results[2]["verify_flags"])
        outlier = verify_accepted_deltas(
            [[1.0, 0.0], [1.0, 0.0], [1.0, 0.0]],
            norms=[1.0, 1.0, 8.0],
            payload_sha256s=["a", "b", "c"],
            outlier_ratio=5.0,
        )
        self.assertIn(FLAG_NORM_OUTLIER, outlier[2]["verify_flags"])
        dup = verify_accepted_deltas(
            [[1.0, 0.0], [1.0, 0.0], [1.0, 0.0]],
            norms=[1.0, 1.0, 1.0],
            payload_sha256s=["same", "other", "same"],
        )
        self.assertIn(FLAG_DUPLICATE_PAYLOAD, dup[0]["verify_flags"])
        self.assertIn(FLAG_DUPLICATE_PAYLOAD, dup[2]["verify_flags"])

    def test_leave_one_out_flags_harmful_delta(self):
        def mean_fn(vectors):
            n = len(vectors[0])
            acc = [0.0] * n
            for vec in vectors:
                for i, value in enumerate(vec):
                    acc[i] += float(value)
            return [x / float(len(vectors)) for x in acc]

        def outer_step(theta, delta, momentum, outer_lr, outer_momentum):
            new_theta = [float(t) - float(outer_lr) * float(g) for t, g in zip(theta, delta)]
            return new_theta, list(momentum)

        def eval_fn(theta):
            return float(theta[0])

        flags = leave_one_out_indexes(
            [[0.0], [0.0], [-5.0]],
            theta=[1.0],
            momentum=[0.0],
            outer_lr=1.0,
            outer_momentum=0.0,
            eval_fn=eval_fn,
            outer_step_fn=outer_step,
            mean_fn=mean_fn,
            margin=0.0,
        )
        self.assertEqual(flags, [2])

    def test_select_aggregation_shadow_enforce_and_inconclusive(self):
        keep, verdict = select_aggregation_indexes(["OK", "SUSPECT", "OK"], 2, mode="shadow")
        self.assertEqual(keep, [0, 1, 2])
        self.assertEqual(verdict, "SUSPECT")
        keep, verdict = select_aggregation_indexes(["OK", "SUSPECT", "OK"], 2, mode="enforce")
        self.assertEqual(keep, [0, 2])
        self.assertEqual(verdict, "SUSPECT")
        keep, verdict = select_aggregation_indexes(["OK", "SUSPECT"], 2, mode="enforce")
        self.assertEqual(keep, [0, 1])
        self.assertEqual(verdict, "inconclusive")
        keep, verdict = select_aggregation_indexes(["OK", "OK"], 2, mode="enforce")
        self.assertEqual(keep, [0, 1])
        self.assertEqual(verdict, "OK")


class DilocoVerifyEngineTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.store = coord.Store(os.path.join(self.tmp, "t.sqlite3"), rng=random.Random(1))
        self.campaign = self.store.create_campaign({
            "name": "verify", "fixed_steps": 10, "dataset_hash": "ds-verify", "seed": 42,
        })
        self.campaign_id = self.campaign["id"]

    def tearDown(self):
        self.store.close()
        shutil.rmtree(self.tmp)

    def _create_char_round(self, **overrides):
        body = {
            "campaign_id": self.campaign_id,
            "model_id": "diloco-char-lm-v1",
            "inner_steps": 4,
            "min_participants": 2,
            "max_delta_norm": 25.0,
        }
        body.update(overrides)
        return self.store.diloco.create_round(body)

    def _submit_char(self, round_id, worker_id, delta):
        self.store.diloco.join_round(round_id, {"worker_id": worker_id, "operator": worker_id})
        packed = compress_params(delta)
        decoded = decompress_params(packed, expected_n=PARAM_COUNT)
        return self.store.diloco.submit_delta(round_id, {
            "worker_id": worker_id,
            "operator": worker_id,
            "steps_completed": 4,
            "local_val_loss": 2.5,
            "delta_l2_norm": l2_norm(decoded),
            "delta": packed,
        })

    def _submit_char_without_auto_aggregate(self, round_id, worker_id, delta):
        rnd = self.store.diloco._round(round_id)
        original_min = int(rnd["min_participants"])
        self.store.db.execute(
            "UPDATE diloco_rounds SET min_participants=? WHERE id=?",
            (99, int(round_id)),
        )
        self.store.db.commit()
        try:
            return self._submit_char(round_id, worker_id, delta)
        finally:
            self.store.db.execute(
                "UPDATE diloco_rounds SET min_participants=? WHERE id=?",
                (original_min, int(round_id)),
            )
            self.store.db.commit()

    def _credits(self):
        return self.store.db.execute(
            "SELECT worker_id, status, reason FROM contributions WHERE kind='DILOCO' ORDER BY id"
        ).fetchall()

    def test_sqlite_migration_from_old_schema(self):
        self.store.close()
        path = os.path.join(self.tmp, "old.sqlite3")
        conn = sqlite3.connect(path)
        conn.executescript(OLD_DILOCO_SCHEMA)
        conn.commit()
        conn.close()
        store = coord.Store(path, rng=random.Random(2))
        try:
            round_cols = {r[1] for r in store.db.execute("PRAGMA table_info(diloco_rounds)").fetchall()}
            delta_cols = {r[1] for r in store.db.execute("PRAGMA table_info(diloco_deltas)").fetchall()}
            for name in (
                "theta_blob_sha256", "momentum_blob_sha256", "loss_source", "base_val_loss",
                "noise_floor", "round_confidence", "regression", "verify_verdict",
            ):
                self.assertIn(name, round_cols)
            for name in (
                "delta_blob_sha256", "device", "gpu_name", "peak_vram_mb", "tokens_per_sec",
                "peer_cosine", "verify_flags", "verify_verdict",
            ):
                self.assertIn(name, delta_cols)
        finally:
            store.close()
        self.store = coord.Store(os.path.join(self.tmp, "t.sqlite3"), rng=random.Random(1))

    def test_shadow_mode_keeps_suspect_delta_in_mean(self):
        rnd = self._create_char_round(min_participants=3)
        honest = [0.01] * PARAM_COUNT
        self._submit_char(rnd["round_id"], "miner-a", honest)
        self._submit_char(rnd["round_id"], "miner-b", [0.011] * PARAM_COUNT)
        submitted = self._submit_char(rnd["round_id"], "miner-c", [-0.01] * PARAM_COUNT)
        self.assertTrue(submitted["aggregated"])
        detail = self.store.diloco.round_public(rnd["round_id"])
        self.assertEqual(detail["status"], "COMPLETED")
        self.assertEqual(detail["accepted_participants"], 3)
        verdicts = {d["worker_id"]: d["verify_verdict"] for d in detail["deltas"]}
        self.assertEqual(verdicts["miner-c"], "SUSPECT")
        flags = {d["worker_id"]: d["verify_flags"] for d in detail["deltas"]}
        self.assertIn(FLAG_PEER_COSINE, flags["miner-c"])
        for delta in detail["deltas"]:
            self.assertIsNotNone(delta["peer_cosine"])
        for row in self._credits():
            self.assertEqual(row["status"], "VERIFIED")
        self.assertEqual(detail["loss_source"], "coordinator_eval")
        self.assertIsNotNone(detail["base_val_loss"])
        self.assertIsNotNone(detail["global_val_loss"])

    def test_enforce_mode_excludes_suspect_when_quorum_remains(self):
        with mock.patch.dict(os.environ, {"DILOCO_VERIFY_MODE": "enforce"}):
            rnd = self._create_char_round(min_participants=2)
            self._submit_char_without_auto_aggregate(rnd["round_id"], "miner-a", [0.010] * PARAM_COUNT)
            self._submit_char_without_auto_aggregate(rnd["round_id"], "miner-b", [0.011] * PARAM_COUNT)
            self._submit_char_without_auto_aggregate(rnd["round_id"], "miner-c", [0.012] * PARAM_COUNT)
            submitted = self._submit_char_without_auto_aggregate(
                rnd["round_id"], "miner-d", [-0.02] * PARAM_COUNT
            )
            self.assertFalse(submitted["aggregated"])
            aggregated = self.store.diloco.aggregate(rnd["round_id"])
            self.assertEqual(aggregated["status"], "COMPLETED")
            detail = self.store.diloco.round_public(rnd["round_id"])
            self.assertEqual(detail["verify_verdict"], "SUSPECT")
            credits = {row["worker_id"]: row for row in self._credits()}
            self.assertEqual(credits["miner-a"]["status"], "VERIFIED")
            self.assertEqual(credits["miner-b"]["status"], "VERIFIED")
            self.assertEqual(credits["miner-c"]["status"], "VERIFIED")
            self.assertEqual(credits["miner-d"]["status"], "PENDING")
            self.assertTrue(credits["miner-d"]["reason"])
            self.assertTrue(detail["next_checkpoint_sha256"])

    def test_enforce_mode_inconclusive_keeps_all_deltas(self):
        with mock.patch.dict(os.environ, {"DILOCO_VERIFY_MODE": "enforce"}):
            rnd = self._create_char_round(min_participants=2)
            delta = [0.01] * PARAM_COUNT
            self._submit_char(rnd["round_id"], "miner-a", delta)
            submitted = self._submit_char(rnd["round_id"], "miner-b", delta)
            self.assertTrue(submitted["aggregated"])
            detail = self.store.diloco.round_public(rnd["round_id"])
            self.assertEqual(detail["status"], "COMPLETED")
            self.assertEqual(detail["verify_verdict"], "inconclusive")
            self.assertTrue(detail["next_checkpoint_sha256"])
            credits = {row["worker_id"]: row["status"] for row in self._credits()}
            self.assertEqual(credits["miner-a"], "PENDING")
            self.assertEqual(credits["miner-b"], "PENDING")

    def test_n2_skips_peer_cosine_and_preserves_round_public_keys(self):
        rnd = self._create_char_round()
        self._submit_char(rnd["round_id"], "miner-a", [0.01] * PARAM_COUNT)
        self._submit_char(rnd["round_id"], "miner-b", [0.012] * PARAM_COUNT)
        detail = self.store.diloco.round_public(rnd["round_id"])
        self.assertTrue(ROUND_PUBLIC_KEYS.issubset(detail.keys()))
        self.assertTrue(QUALITY_KEYS.issubset(detail.keys()))
        for delta in detail["deltas"]:
            self.assertTrue(DELTA_PUBLIC_KEYS.issubset(delta.keys()))
            self.assertIsNone(delta["peer_cosine"])
        status = self.store.diloco.status()
        self.assertTrue(STATUS_ROUND_KEYS.issubset(status["recent_rounds"][0].keys()))
        self.assertTrue(QUALITY_KEYS.issubset(status["recent_rounds"][0].keys()))
        self.assertGreaterEqual(len(status["global_val_loss_progression"]), 1)
        self.assertTrue(PROGRESSION_KEYS.issubset(status["global_val_loss_progression"][0].keys()))
        self.assertTrue(QUALITY_KEYS.issubset(status["global_val_loss_progression"][0].keys()))

    def test_char_lm_confidence_after_three_coordinator_eval_rounds(self):
        losses = []
        for _ in range(3):
            rnd = self._create_char_round()
            self._submit_char(rnd["round_id"], "miner-a", [0.01] * PARAM_COUNT)
            self._submit_char(rnd["round_id"], "miner-b", [0.01] * PARAM_COUNT)
            detail = self.store.diloco.round_public(rnd["round_id"])
            losses.append(detail["global_val_loss"])
            if len(losses) < 3:
                self.assertIsNone(detail["round_confidence"])
            else:
                self.assertEqual(detail["loss_source"], "coordinator_eval")
                self.assertIsNotNone(detail["noise_floor"])
                self.assertIsNotNone(detail["round_confidence"])
                self.assertIn(detail["regression"], (0, 1))

    def test_duplicate_payload_flags_both_workers_without_rejecting_submit(self):
        rnd = self._create_char_round(min_participants=2)
        delta = [0.01] * PARAM_COUNT
        first = self._submit_char(rnd["round_id"], "miner-a", delta)
        self.assertEqual(first["status"], "ACCEPTED")
        second = self._submit_char(rnd["round_id"], "miner-b", delta)
        self.assertEqual(second["status"], "ACCEPTED")
        detail = self.store.diloco.round_public(rnd["round_id"])
        for item in detail["deltas"]:
            self.assertEqual(item["status"], "ACCEPTED")
            self.assertIn(FLAG_DUPLICATE_PAYLOAD, item["verify_flags"])
            self.assertEqual(item["verify_verdict"], "SUSPECT")


class DilocoVerifyHttpTests(unittest.TestCase):
    setUp = DilocoGptHttpTests.setUp
    tearDown = DilocoGptHttpTests.tearDown
    _create_round = DilocoGptHttpTests._create_round
    _join = DilocoGptHttpTests._join
    _post_delta = DilocoGptHttpTests._post_delta

    def _pack_delta(self, scale):
        return compress_f16_zlib([scale] * GPT_PARAM_COUNT, max_compressed_bytes=32 * 1024 * 1024)

    def test_http_200_delta_bin_roundtrip_and_round_public_keys(self):
        st, rnd = self._create_round()
        self.assertEqual(st, 201, rnd)
        rid = rnd["round_id"]
        self.assertTrue(ROUND_PUBLIC_KEYS.issubset(rnd.keys()))
        st, join_a = self._join(rid, self.token_a, "miner-a", "op-a")
        st_b, join_b = self._join(rid, self.token_b, "miner-b", "op-b")
        self.assertEqual(st, 200, join_a)
        self.assertEqual(st_b, 200, join_b)
        packed_a = self._pack_delta(1e-4)
        packed_b = self._pack_delta(1.1e-4)
        st, body, _ = self._post_delta(rid, self.token_a, packed_a)
        self.assertEqual(st, 200, body)
        self.assertEqual(body["status"], "ACCEPTED")
        self.assertFalse(body["aggregated"])
        st, body, _ = self._post_delta(rid, self.token_b, packed_b)
        self.assertEqual(st, 200, body)
        self.assertTrue(body["aggregated"])
        st, detail = json_call(self.base, "GET", f"/api/v1/diloco/rounds/{rid}")
        self.assertEqual(st, 200, detail)
        self.assertTrue(ROUND_PUBLIC_KEYS.issubset(detail.keys()))
        self.assertTrue(QUALITY_KEYS.issubset(detail.keys()))
        self.assertEqual(detail["status"], "COMPLETED")
        for delta in detail["deltas"]:
            self.assertTrue(DELTA_PUBLIC_KEYS.issubset(delta.keys()))
            self.assertEqual(delta["status"], "ACCEPTED")
        st, status = json_call(self.base, "GET", "/api/v1/diloco/status")
        self.assertEqual(st, 200, status)
        self.assertIn("global_val_loss_progression", status)
        self.assertIn("total_diloco_credits", status)

    def test_torch_absent_blob_round_is_unavailable_and_pending(self):
        if TORCH is not None:
            self.skipTest("PyTorch is installed")
        st, rnd = self._create_round()
        rid = rnd["round_id"]
        self._join(rid, self.token_a, "miner-a", "op-a")
        self._join(rid, self.token_b, "miner-b", "op-b")
        packed_a = self._pack_delta(1e-4)
        packed_b = self._pack_delta(1.2e-4)
        st, body, _ = self._post_delta(rid, self.token_a, packed_a)
        self.assertEqual(st, 200, body)
        st, body, _ = self._post_delta(rid, self.token_b, packed_b)
        self.assertEqual(st, 200, body)
        st, detail = json_call(self.base, "GET", f"/api/v1/diloco/rounds/{rid}")
        self.assertEqual(detail["loss_source"], "unavailable")
        self.assertIsNone(detail["global_val_loss"])
        self.assertIsNone(detail["base_val_loss"])
        self.assertTrue(detail["next_checkpoint_sha256"])
        st, ledger = json_call(self.base, "GET", f"/api/v1/contributions/{self.campaign_id}")
        self.assertEqual(st, 200, ledger)
        diloco_rows = [e for e in ledger["entries"] if e["kind"] == "DILOCO"]
        self.assertEqual(len(diloco_rows), 2)
        for entry in diloco_rows:
            self.assertEqual(entry["status"], "PENDING")
            self.assertEqual(entry["reason"], "coordinator eval unavailable")

    @unittest.skipIf(TORCH is None, "PyTorch is not installed")
    def test_torch_present_blob_round_uses_coordinator_eval(self):
        st, rnd = self._create_round()
        rid = rnd["round_id"]
        self._join(rid, self.token_a, "miner-a", "op-a")
        self._join(rid, self.token_b, "miner-b", "op-b")
        packed_a = self._pack_delta(1e-4)
        packed_b = self._pack_delta(1.2e-4)
        self._post_delta(rid, self.token_a, packed_a)
        self._post_delta(rid, self.token_b, packed_b)
        st, detail = json_call(self.base, "GET", f"/api/v1/diloco/rounds/{rid}")
        self.assertEqual(st, 200, detail)
        self.assertEqual(detail["loss_source"], "coordinator_eval")
        self.assertIsNotNone(detail["global_val_loss"])
        self.assertTrue(math.isfinite(float(detail["global_val_loss"])))
        self.assertIsNotNone(detail["base_val_loss"])
        evaluated = try_evaluate_loss
        self.assertTrue(callable(evaluated))
        st, ledger = json_call(self.base, "GET", f"/api/v1/contributions/{self.campaign_id}")
        for entry in ledger["entries"]:
            if entry["kind"] == "DILOCO":
                self.assertEqual(entry["status"], "VERIFIED")


if __name__ == "__main__":
    unittest.main()
