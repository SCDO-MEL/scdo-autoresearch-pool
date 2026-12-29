"""Async eval-bounty consensus, anti-cheat, credits, and auth."""
from __future__ import annotations

import json
import math
import os
import secrets
import sys
import unittest
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "coordinator"))
sys.path.insert(0, os.path.join(ROOT, "worker"))
sys.path.insert(0, os.path.join(ROOT, "tests"))

import app as coord  # noqa: E402
from auth import AuthConfig  # noqa: E402
from coord_harness import LiveCoordinator, exchange, json_exchange  # noqa: E402
from eval_bounty import (  # noqa: E402
    canonical_eval_hash,
    scores_agree,
)
import eval_worker  # noqa: E402

NGINX = os.path.join(ROOT, "deploy", "nginx", "scdo-coordinator.conf")
HASH_A = "a" * 64
HASH_B = "b" * 64
HASH_C = "c" * 64
HASH_D = "d" * 64
EVIDENCE_A = "1" * 64
EVIDENCE_B = "2" * 64
EVIDENCE_C = "3" * 64
EVIDENCE_D = "4" * 64


def _create_body(task_id, rubric="exact_hash", **extra):
    body = {
        "task_id": task_id,
        "track": "eval",
        "rubric_kind": rubric,
        "manifest": {"prompt": "eval-demo", "seed": 7},
        "credit_reward": 10,
    }
    body.update(extra)
    return body


class CanonicalHashTests(unittest.TestCase):
    def test_canonical_eval_hash_is_stable_across_key_order(self):
        left = canonical_eval_hash({"b": 2, "a": 1, "nested": {"z": 0, "y": 9}})
        right = canonical_eval_hash({"nested": {"y": 9, "z": 0}, "a": 1, "b": 2})
        self.assertEqual(left, right)
        self.assertEqual(len(left), 64)
        replay = canonical_eval_hash({"b": 2, "a": 1, "nested": {"z": 0, "y": 9}})
        self.assertEqual(left, replay)

    def test_scores_agree_uses_tolerance_never_identity(self):
        self.assertTrue(scores_agree(0.5, 0.5 + 1e-7, 1e-6))
        self.assertFalse(scores_agree(0.5, 0.6, 1e-6))
        self.assertTrue(math.isclose(0.25, 0.25, rel_tol=0.0, abs_tol=1e-6))

    def test_demo_rubric_is_deterministic(self):
        manifest = {"prompt": "eval-demo", "seed": 7}
        first = eval_worker.demo_rubric(manifest, "exact_hash")
        second = eval_worker.demo_rubric(manifest, "exact_hash")
        self.assertEqual(first["result_hash"], second["result_hash"])
        self.assertTrue(scores_agree(first["score"], second["score"], 0.0))


class EvalBountyHttpTests(unittest.TestCase):
    def setUp(self):
        self.live = LiveCoordinator(coord, prefix="eval-").start()

    def tearDown(self):
        self.live.stop()

    def _create(self, task_id, rubric="exact_hash", **extra):
        status, body = json_exchange(
            self.live.base, "POST", "/api/v1/admin/eval/tasks", _create_body(task_id, rubric, **extra)
        )
        self.assertEqual(status, 201, body)
        return body

    def _submit(self, task, worker_id, operator, **fields):
        payload = {
            "task_id": task["task_id"],
            "worker_id": worker_id,
            "operator": operator,
            "manifest_sha256": task["manifest_sha256"],
            "result_status": "VALID",
        }
        payload.update(fields)
        return json_exchange(self.live.base, "POST", "/api/v1/eval/submit", payload)

    def _contrib_eval_rows(self):
        rows = self.live.httpd.store.db.execute(
            "SELECT * FROM contributions WHERE kind='EVAL'"
        ).fetchall()
        return [dict(row) for row in rows]

    def test_schema_is_additive(self):
        db = self.live.httpd.store.db
        tables = {row[0] for row in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        self.assertIn("eval_tasks", tables)
        self.assertIn("eval_submissions", tables)
        self.assertIn("contributions", tables)
        self.assertIn("diloco_rounds", tables)
        task_cols = {row[1] for row in db.execute("PRAGMA table_info(eval_tasks)")}
        for name in (
            "task_id", "track", "rubric_kind", "manifest_json", "manifest_sha256",
            "quorum_k", "quorum_m", "max_replicas", "tol_eps", "credit_reward",
            "status", "verdict", "canonical_result_hash", "canonical_score",
            "created_at", "settled_at",
        ):
            self.assertIn(name, task_cols)
        sub_cols = {row[1] for row in db.execute("PRAGMA table_info(eval_submissions)")}
        for name in (
            "submission_id", "task_id", "worker_id", "operator", "manifest_sha256",
            "result_status", "result_hash", "score", "metrics_json", "evidence_sha256",
            "verdict", "verify_flags", "created_at",
        ):
            self.assertIn(name, sub_cols)

    def test_exact_hash_two_of_three_consensus(self):
        task = self._create("exact-1")
        st, first = self._submit(task, "w1", "op-1", result_hash=HASH_A, evidence_sha256=EVIDENCE_A)
        self.assertEqual(st, 200, first)
        self.assertEqual(first["status"], "OPEN")
        st, second = self._submit(task, "w2", "op-2", result_hash=HASH_A, evidence_sha256=EVIDENCE_B)
        self.assertEqual(st, 200, second)
        self.assertEqual(second["status"], "CONSENSUS_OK")
        self.assertEqual(second["verdict"], "OK")
        self.assertEqual(second["canonical_result_hash"], HASH_A)

    def test_float_tol_two_of_three_consensus_stores_median(self):
        task = self._create("float-1", rubric="float_tol")
        self._submit(task, "w1", "op-1", score=0.50, result_hash=HASH_A, evidence_sha256=EVIDENCE_A)
        st, second = self._submit(
            task, "w2", "op-2", score=0.50 + 5e-7, result_hash=HASH_B, evidence_sha256=EVIDENCE_B
        )
        self.assertEqual(st, 200, second)
        self.assertEqual(second["status"], "CONSENSUS_OK")
        self.assertTrue(scores_agree(second["canonical_score"], 0.50 + 2.5e-7, 1e-6))
        st, third = self._submit(
            task, "w3", "op-3", score=0.91, result_hash=HASH_C, evidence_sha256=EVIDENCE_C
        )
        self.assertEqual(st, 409, third)

    def test_disagreement_opens_extra_replica_then_inconclusive(self):
        task = self._create("split-1")
        self._submit(task, "w1", "op-1", result_hash=HASH_A, evidence_sha256=EVIDENCE_A)
        self._submit(task, "w2", "op-2", result_hash=HASH_B, evidence_sha256=EVIDENCE_B)
        st, third = self._submit(task, "w3", "op-3", result_hash=HASH_C, evidence_sha256=EVIDENCE_C)
        self.assertEqual(st, 200, third)
        self.assertEqual(third["status"], "OPEN")
        listed = json_exchange(self.live.base, "GET", "/api/v1/eval/tasks?worker_id=w4")[1]
        self.assertEqual([item["task_id"] for item in listed["tasks"]], ["split-1"])
        st, fourth = self._submit(task, "w4", "op-4", result_hash=HASH_D, evidence_sha256=EVIDENCE_D)
        self.assertEqual(st, 200, fourth)
        self.assertEqual(fourth["status"], "INCONCLUSIVE")
        self.assertEqual(fourth["verdict"], "inconclusive")
        self.assertEqual(self._contrib_eval_rows(), [])
        status = json_exchange(self.live.base, "GET", "/api/v1/eval/status")[1]
        self.assertEqual(status["eval_credits"], 0)
        self.assertEqual(status["shadow_credits_pending"], 0)

    def test_invalid_infra_error_is_never_score_zero(self):
        task = self._create("invalid-1", rubric="float_tol")
        st, invalid = self._submit(
            task, "w-oom", "op-oom", result_status="INVALID", score=0.0, metrics={"error": "OOM"}
        )
        self.assertEqual(st, 200, invalid)
        stored = [row for row in invalid["submissions"] if row["worker_id"] == "w-oom"][0]
        self.assertEqual(stored["result_status"], "INVALID")
        self.assertIsNone(stored["score"])
        self.assertEqual(invalid["status"], "OPEN")
        self._submit(task, "w1", "op-1", score=0.42, evidence_sha256=EVIDENCE_A)
        st, second = self._submit(task, "w2", "op-2", score=0.42, evidence_sha256=EVIDENCE_B)
        self.assertEqual(st, 200, second)
        self.assertEqual(second["status"], "CONSENSUS_OK")
        self.assertTrue(scores_agree(second["canonical_score"], 0.42, 1e-6))

    def test_manifest_sha256_mismatch_is_rejected(self):
        task = self._create("manifest-1")
        st, body = json_exchange(
            self.live.base,
            "POST",
            "/api/v1/eval/submit",
            {
                "task_id": task["task_id"],
                "worker_id": "w1",
                "operator": "op-1",
                "manifest_sha256": HASH_A,
                "result_status": "VALID",
                "result_hash": HASH_B,
            },
        )
        self.assertEqual(st, 400, body)
        self.assertIn("manifest_sha256", body.get("error", ""))

    def test_same_operator_and_duplicate_evidence_are_suspect(self):
        task = self._create("sybil-1")
        self._submit(task, "w1", "shared-op", result_hash=HASH_A, evidence_sha256=EVIDENCE_A)
        st, second = self._submit(
            task, "w2", "shared-op", result_hash=HASH_A, evidence_sha256=EVIDENCE_A
        )
        self.assertEqual(st, 200, second)
        flags = []
        for row in second["submissions"]:
            flags.extend(row["verify_flags"])
            self.assertEqual(row["verdict"], "SUSPECT")
        self.assertIn("same_operator_cluster", flags)
        self.assertIn("duplicate_evidence", flags)
        self.assertEqual(second["status"], "CONSENSUS_OK")
        self.assertEqual(second["verdict"], "SUSPECT")

    def test_shadow_mode_does_not_mutate_contributions(self):
        with mock.patch.dict(os.environ, {"EVAL_BOUNTY_MODE": "shadow"}):
            task = self._create("shadow-1")
            self._submit(task, "w1", "op-1", result_hash=HASH_A, evidence_sha256=EVIDENCE_A)
            st, settled = self._submit(
                task, "w2", "op-2", result_hash=HASH_A, evidence_sha256=EVIDENCE_B
            )
        self.assertEqual(st, 200, settled)
        self.assertEqual(settled["status"], "CONSENSUS_OK")
        self.assertEqual(self._contrib_eval_rows(), [])
        self.assertGreater(settled["shadow_credits_pending"], 0)
        status = json_exchange(self.live.base, "GET", "/api/v1/eval/status")[1]
        self.assertEqual(status["eval_bounty_mode"], "shadow")
        self.assertEqual(status["eval_credits"], 0)
        self.assertGreater(status["shadow_credits_pending"], 0)

    def test_enforce_mode_writes_eval_credits(self):
        with mock.patch.dict(os.environ, {"EVAL_BOUNTY_MODE": "enforce"}):
            task = self._create("enforce-1")
            self._submit(task, "w1", "op-1", result_hash=HASH_A, evidence_sha256=EVIDENCE_A)
            st, settled = self._submit(
                task, "w2", "op-2", result_hash=HASH_A, evidence_sha256=EVIDENCE_B
            )
            status = json_exchange(self.live.base, "GET", "/api/v1/eval/status")[1]
        self.assertEqual(st, 200, settled)
        rows = self._contrib_eval_rows()
        self.assertEqual(len(rows), 2)
        self.assertEqual({row["kind"] for row in rows}, {"EVAL"})
        self.assertEqual({row["status"] for row in rows}, {"CREDITED"})
        self.assertEqual(status["eval_credits"], 20)
        pool = json_exchange(self.live.base, "GET", "/api/v1/pool")[1]
        credited = {item["worker_id"]: item["credited_units"] for item in pool["workers"]}
        self.assertEqual(credited.get("w1"), 10)
        self.assertEqual(credited.get("w2"), 10)

    def test_eval_status_is_public_and_secret_free(self):
        self._create("status-1")
        status, headers, raw = exchange(
            self.live.base, "GET", "/api/v1/eval/status", parse_json=False, timeout=10
        )
        self.assertEqual(status, 200)
        csp = None
        for key, value in headers.items():
            if key.lower() == "content-security-policy":
                csp = value
        self.assertEqual(csp, "default-src 'none'; frame-ancestors 'none'")
        payload = json.loads(raw.decode("utf-8"))
        blob = json.dumps(payload)
        self.assertNotIn("COORD_ADMIN_TOKEN", blob)
        self.assertNotIn("Bearer ", blob)
        self.assertIn("eval_bounty_mode", payload)
        self.assertIn("recent_tasks", payload)

    def test_demo_worker_leases_and_submits(self):
        task = self._create("demo-lease")
        result = eval_worker.lease_and_submit(
            self.live.base, "demo-w", "demo-op", None
        )
        self.assertEqual(result["leased"]["task_id"], task["task_id"])
        self.assertEqual(result["submitted"]["result_status"], "VALID")

    def test_nginx_exposes_eval_status_and_hides_admin(self):
        with open(NGINX, encoding="utf-8") as fh:
            text = fh.read()
        self.assertIn("location = /api/v1/eval/status", text)
        self.assertIn("location = /api/v1/eval/tasks", text)
        self.assertIn("location = /api/v1/eval/submit", text)
        self.assertIn("location ^~ /api/v1/admin/", text)


class EvalBountyAuthTests(unittest.TestCase):
    def setUp(self):
        self.admin = secrets.token_hex(16)
        self.worker = secrets.token_hex(16)
        self.auth = AuthConfig(
            admin_token=self.admin,
            worker_tokens={self.worker: {"worker_id": "auth-w", "operator": "auth-op"}},
        )
        self.live = LiveCoordinator(coord, auth=self.auth, prefix="eval-auth-").start()

    def tearDown(self):
        self.live.stop()

    def test_auth_required_blocks_unauthenticated_eval_routes(self):
        st, body = json_exchange(
            self.live.base, "POST", "/api/v1/admin/eval/tasks", _create_body("auth-1")
        )
        self.assertEqual(st, 401, body)
        st, created = json_exchange(
            self.live.base,
            "POST",
            "/api/v1/admin/eval/tasks",
            _create_body("auth-1"),
            token=self.admin,
        )
        self.assertEqual(st, 201, created)
        st, denied = json_exchange(self.live.base, "GET", "/api/v1/eval/tasks")
        self.assertEqual(st, 401, denied)
        st, listed = json_exchange(
            self.live.base, "GET", "/api/v1/eval/tasks?worker_id=auth-w", token=self.worker
        )
        self.assertEqual(st, 200, listed)
        st, submit_denied = json_exchange(
            self.live.base,
            "POST",
            "/api/v1/eval/submit",
            {
                "task_id": "auth-1",
                "worker_id": "auth-w",
                "manifest_sha256": created["manifest_sha256"],
                "result_hash": HASH_A,
            },
        )
        self.assertEqual(st, 401, submit_denied)
        st, submitted = json_exchange(
            self.live.base,
            "POST",
            "/api/v1/eval/submit",
            {
                "task_id": "auth-1",
                "worker_id": "auth-w",
                "manifest_sha256": created["manifest_sha256"],
                "result_hash": HASH_A,
                "evidence_sha256": EVIDENCE_A,
            },
            token=self.worker,
        )
        self.assertEqual(st, 200, submitted)
        st, public = json_exchange(self.live.base, "GET", "/api/v1/eval/status")
        self.assertEqual(st, 200, public)


if __name__ == "__main__":
    unittest.main()
