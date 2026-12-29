"""Async verifiable eval-bounty track with 2-of-3 consensus.

Stdlib-only. Tables are additive: existing ``rounds`` / ``diloco_*`` /
``contributions`` schemas stay unchanged. ``EVAL_BOUNTY_MODE=shadow``
(default) records consensus without writing ledger credits; ``enforce``
writes ``kind='EVAL'`` rows for agreeing workers.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import time
import uuid
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

DEFAULT_EVAL_BOUNTY_MODE = "shadow"
DEFAULT_QUORUM_K = 3
DEFAULT_QUORUM_M = 2
DEFAULT_MAX_REPLICAS = 4
DEFAULT_TOL_EPS = 1e-6
DEFAULT_CREDIT_REWARD = 1
RUBRIC_EXACT_HASH = "exact_hash"
RUBRIC_FLOAT_TOL = "float_tol"
ALLOWED_RUBRICS = (RUBRIC_EXACT_HASH, RUBRIC_FLOAT_TOL)
STATUS_OPEN = "OPEN"
STATUS_CONSENSUS_OK = "CONSENSUS_OK"
STATUS_INCONCLUSIVE = "INCONCLUSIVE"
STATUS_CANCELED = "CANCELED"
RESULT_VALID = "VALID"
RESULT_INVALID = "INVALID"
VERDICT_OK = "OK"
VERDICT_SUSPECT = "SUSPECT"
VERDICT_INCONCLUSIVE = "inconclusive"
VERDICT_INVALID = "INVALID"
FLAG_SAME_OPERATOR = "same_operator_cluster"
FLAG_DUPLICATE_EVIDENCE = "duplicate_evidence"
TASK_ID_MAX = 128
TRACK_MAX = 64
SHA256_HEX_LEN = 64

EVAL_BOUNTY_SCHEMA = """
CREATE TABLE IF NOT EXISTS eval_tasks (
  task_id TEXT PRIMARY KEY,
  track TEXT NOT NULL,
  rubric_kind TEXT NOT NULL,
  manifest_json TEXT NOT NULL,
  manifest_sha256 TEXT NOT NULL,
  quorum_k INTEGER NOT NULL DEFAULT 3,
  quorum_m INTEGER NOT NULL DEFAULT 2,
  max_replicas INTEGER NOT NULL DEFAULT 4,
  tol_eps REAL NOT NULL DEFAULT 1e-6,
  credit_reward REAL NOT NULL DEFAULT 1,
  status TEXT NOT NULL,
  verdict TEXT,
  canonical_result_hash TEXT,
  canonical_score REAL,
  created_at REAL NOT NULL,
  settled_at REAL,
  campaign_id INTEGER NOT NULL DEFAULT 0,
  shadow_credits_pending INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS eval_submissions (
  submission_id INTEGER PRIMARY KEY AUTOINCREMENT,
  task_id TEXT NOT NULL,
  worker_id TEXT NOT NULL,
  operator TEXT,
  manifest_sha256 TEXT NOT NULL,
  result_status TEXT NOT NULL,
  result_hash TEXT,
  score REAL,
  metrics_json TEXT,
  evidence_sha256 TEXT,
  verdict TEXT,
  verify_flags TEXT,
  created_at REAL NOT NULL,
  UNIQUE(task_id, worker_id)
);
CREATE INDEX IF NOT EXISTS idx_eval_submissions_task ON eval_submissions(task_id);
CREATE INDEX IF NOT EXISTS idx_eval_tasks_status ON eval_tasks(status);
"""


class EvalBountyError(Exception):
    def __init__(self, code: int, msg: str):
        super().__init__(msg)
        self.code = code
        self.msg = msg


def eval_bounty_mode() -> str:
    raw = (os.getenv("EVAL_BOUNTY_MODE") or DEFAULT_EVAL_BOUNTY_MODE).strip().lower()
    if raw in ("shadow", "enforce"):
        return raw
    return DEFAULT_EVAL_BOUNTY_MODE


def canonical_json(payload: Any) -> str:
    """Return canonical JSON: sorted keys, compact separators, UTF-8 safe."""
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def canonical_eval_hash(payload: Any) -> str:
    """Stable SHA-256 over canonical JSON of ``payload``."""
    return hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()


def scores_agree(left: float, right: float, tol_eps: float) -> bool:
    """True when two finite scores match within ``tol_eps``. Never uses ``==``."""
    a = float(left)
    b = float(right)
    eps = float(tol_eps)
    if not (math.isfinite(a) and math.isfinite(b) and math.isfinite(eps)):
        return False
    if math.isclose(a, b, rel_tol=0.0, abs_tol=eps):
        return True
    return abs(a - b) <= eps


def median_score(values: Sequence[float]) -> float:
    nums = sorted(float(v) for v in values)
    if not nums:
        raise EvalBountyError(500, "median of empty score list")
    mid = len(nums) // 2
    if len(nums) % 2 == 1:
        return nums[mid]
    return (nums[mid - 1] + nums[mid]) / 2.0


def _require_text(value: Any, name: str, max_len: int) -> str:
    text = str(value or "").strip()
    if not text:
        raise EvalBountyError(400, f"missing field {name}")
    if len(text) > max_len:
        raise EvalBountyError(400, f"{name} too long")
    return text


def _parse_sha256(value: Any, name: str, *, required: bool = True) -> Optional[str]:
    if value in (None, ""):
        if required:
            raise EvalBountyError(400, f"missing field {name}")
        return None
    text = str(value).strip().lower()
    if len(text) != SHA256_HEX_LEN or any(ch not in "0123456789abcdef" for ch in text):
        raise EvalBountyError(400, f"{name} must be a 64-character hex SHA-256")
    return text


def _parse_positive_int(value: Any, name: str, default: int) -> int:
    if value in (None, ""):
        return int(default)
    try:
        parsed = int(value)
    except (TypeError, ValueError) as exc:
        raise EvalBountyError(400, f"{name} must be an integer") from exc
    if parsed <= 0:
        raise EvalBountyError(400, f"{name} must be > 0")
    return parsed


def _parse_finite_float(value: Any, name: str) -> float:
    try:
        parsed = float(value)
    except (TypeError, ValueError) as exc:
        raise EvalBountyError(400, f"{name} must be a number") from exc
    if not math.isfinite(parsed):
        raise EvalBountyError(400, f"{name} must be finite")
    return parsed


def _credit_units(reward: Any) -> int:
    amount = float(reward or 0)
    if not math.isfinite(amount) or amount <= 0.0:
        return 0
    return int(round(amount))


def _dumps_flags(flags: Iterable[str]) -> str:
    return json.dumps(sorted(set(flags)))


def _loads_flags(raw: Any) -> List[str]:
    if raw in (None, ""):
        return []
    if isinstance(raw, list):
        return [str(item) for item in raw]
    try:
        parsed = json.loads(raw)
    except (TypeError, ValueError, json.JSONDecodeError):
        return []
    if not isinstance(parsed, list):
        return []
    return [str(item) for item in parsed]


def _parse_quorum(body: Mapping[str, Any]) -> Tuple[int, int, int]:
    quorum_k = _parse_positive_int(body.get("quorum_k"), "quorum_k", DEFAULT_QUORUM_K)
    quorum_m = _parse_positive_int(body.get("quorum_m"), "quorum_m", DEFAULT_QUORUM_M)
    if quorum_m > quorum_k:
        raise EvalBountyError(400, "quorum_m cannot exceed quorum_k")
    default_replicas = DEFAULT_MAX_REPLICAS if quorum_k <= DEFAULT_MAX_REPLICAS else quorum_k + 1
    max_replicas = _parse_positive_int(body.get("max_replicas"), "max_replicas", default_replicas)
    if max_replicas < quorum_k:
        raise EvalBountyError(400, "max_replicas must be >= quorum_k")
    return quorum_k, quorum_m, max_replicas


def _parse_nonneg_float(body: Mapping[str, Any], name: str, default: float) -> float:
    if body.get(name) in (None, ""):
        return float(default)
    value = _parse_finite_float(body.get(name), name)
    if value < 0.0:
        raise EvalBountyError(400, f"{name} must be >= 0")
    return value


def parse_create_fields(body: Mapping[str, Any]) -> Dict[str, Any]:
    """Validate admin create-task input and return normalized column values."""
    track = _require_text(body.get("track") or "eval", "track", TRACK_MAX)
    rubric = str(body.get("rubric_kind") or RUBRIC_EXACT_HASH).strip()
    if rubric not in ALLOWED_RUBRICS:
        raise EvalBountyError(400, f"rubric_kind must be one of {ALLOWED_RUBRICS}")
    _parsed, manifest_json, manifest_sha = _manifest_payload(
        body.get("manifest", body.get("manifest_json"))
    )
    claimed = body.get("manifest_sha256")
    if claimed not in (None, "") and _parse_sha256(claimed, "manifest_sha256") != manifest_sha:
        raise EvalBountyError(400, "manifest_sha256 does not match manifest")
    quorum_k, quorum_m, max_replicas = _parse_quorum(body)
    campaign_id = 0
    if body.get("campaign_id") not in (None, ""):
        campaign_id = _parse_positive_int(body.get("campaign_id"), "campaign_id", 0)
    task_id = str(body.get("task_id") or "").strip() or ("eval_" + uuid.uuid4().hex[:16])
    return {
        "task_id": _require_text(task_id, "task_id", TASK_ID_MAX),
        "track": track,
        "rubric_kind": rubric,
        "manifest_json": manifest_json,
        "manifest_sha256": manifest_sha,
        "quorum_k": quorum_k,
        "quorum_m": quorum_m,
        "max_replicas": max_replicas,
        "tol_eps": _parse_nonneg_float(body, "tol_eps", DEFAULT_TOL_EPS),
        "credit_reward": _parse_nonneg_float(body, "credit_reward", float(DEFAULT_CREDIT_REWARD)),
        "campaign_id": campaign_id,
    }


def _manifest_payload(raw: Any) -> Tuple[Any, str, str]:
    if raw in (None, ""):
        raise EvalBountyError(400, "missing field manifest")
    if isinstance(raw, str):
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise EvalBountyError(400, "manifest must be JSON") from exc
    else:
        parsed = raw
    if not isinstance(parsed, (dict, list)):
        raise EvalBountyError(400, "manifest must be a JSON object or array")
    encoded = canonical_json(parsed)
    digest = hashlib.sha256(encoded.encode("utf-8")).hexdigest()
    return parsed, encoded, digest


def _collusion_sets(rows: Sequence[Mapping[str, Any]]) -> Tuple[set, set]:
    operators: Dict[str, List[str]] = {}
    evidence_map: Dict[str, List[str]] = {}
    for row in rows:
        operator = str(row["operator"] or row["worker_id"])
        operators.setdefault(operator, []).append(row["worker_id"])
        digest = row["evidence_sha256"]
        if digest:
            evidence_map.setdefault(str(digest), []).append(row["worker_id"])
    colluding = {op for op, workers in operators.items() if len(set(workers)) > 1}
    duplicated = {digest for digest, workers in evidence_map.items() if len(set(workers)) > 1}
    return colluding, duplicated


def _submission_flags(row: Mapping[str, Any], colluding: set, duplicated: set) -> List[str]:
    flags: List[str] = []
    operator = str(row["operator"] or row["worker_id"])
    if operator in colluding:
        flags.append(FLAG_SAME_OPERATOR)
    digest = row["evidence_sha256"]
    if digest and str(digest) in duplicated:
        flags.append(FLAG_DUPLICATE_EVIDENCE)
    return flags


def _submission_verdict(result_status: str, flags: Sequence[str]) -> str:
    if result_status == RESULT_INVALID:
        return VERDICT_INVALID
    if flags:
        return VERDICT_SUSPECT
    return VERDICT_OK


def _valid_rows(rows: Sequence[Mapping[str, Any]]) -> List[Mapping[str, Any]]:
    return [row for row in rows if row["result_status"] == RESULT_VALID]


def _largest_hash_cluster(rows: Sequence[Mapping[str, Any]]) -> Tuple[Optional[str], List[Mapping[str, Any]]]:
    groups: Dict[str, List[Mapping[str, Any]]] = {}
    for row in rows:
        digest = row["result_hash"]
        if not digest:
            continue
        groups.setdefault(str(digest), []).append(row)
    if not groups:
        return None, []
    ranked = sorted(groups.items(), key=lambda item: (-len(item[1]), item[0]))
    best_hash, best_rows = ranked[0]
    if len(ranked) > 1 and len(ranked[1][1]) == len(best_rows):
        return None, []
    return best_hash, best_rows


def _float_clusters(rows: Sequence[Mapping[str, Any]], tol_eps: float) -> List[List[Mapping[str, Any]]]:
    scored = [row for row in rows if row["score"] is not None]
    unused = list(scored)
    clusters: List[List[Mapping[str, Any]]] = []
    while unused:
        seed = unused[0]
        cluster = [seed]
        rest = []
        for row in unused[1:]:
            if scores_agree(float(seed["score"]), float(row["score"]), tol_eps):
                cluster.append(row)
            else:
                rest.append(row)
        # Grow by median so a chain of near-equals still groups together.
        changed = True
        while changed and rest:
            changed = False
            center = median_score([float(item["score"]) for item in cluster])
            kept = []
            for row in rest:
                if scores_agree(center, float(row["score"]), tol_eps):
                    cluster.append(row)
                    changed = True
                else:
                    kept.append(row)
            rest = kept
        clusters.append(cluster)
        unused = rest
    clusters.sort(key=lambda group: (-len(group), median_score([float(r["score"]) for r in group])))
    return clusters


class EvalBountyEngine:
    """SQLite-backed eval task store, consensus, anti-cheat, and credits."""

    def __init__(self, store):
        self.store = store
        self.db = store.db
        self.lock = store.lock

    def create_task(self, body: Mapping[str, Any]) -> Dict[str, Any]:
        fields = parse_create_fields(body)
        now = time.time()
        with self.lock:
            existing = self.db.execute(
                "SELECT task_id FROM eval_tasks WHERE task_id=?", (fields["task_id"],)
            ).fetchone()
            if existing:
                raise EvalBountyError(409, f"task {fields['task_id']} already exists")
            self.db.execute(
                "INSERT INTO eval_tasks(task_id,track,rubric_kind,manifest_json,manifest_sha256,"
                "quorum_k,quorum_m,max_replicas,tol_eps,credit_reward,status,verdict,"
                "canonical_result_hash,canonical_score,created_at,settled_at,campaign_id,"
                "shadow_credits_pending) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    fields["task_id"], fields["track"], fields["rubric_kind"],
                    fields["manifest_json"], fields["manifest_sha256"],
                    fields["quorum_k"], fields["quorum_m"], fields["max_replicas"],
                    fields["tol_eps"], fields["credit_reward"],
                    STATUS_OPEN, None, None, None, now, None, fields["campaign_id"], 0,
                ),
            )
            self.db.commit()
            return self.task_public(fields["task_id"])

    def list_tasks(self, worker_id: Optional[str] = None) -> Dict[str, Any]:
        with self.lock:
            rows = self.db.execute(
                "SELECT * FROM eval_tasks WHERE status=? ORDER BY created_at ASC",
                (STATUS_OPEN,),
            ).fetchall()
            tasks = []
            for row in rows:
                if not self._eligible(row, worker_id):
                    continue
                tasks.append(self._task_lease_public(row))
            return {"tasks": tasks, "eval_bounty_mode": eval_bounty_mode()}

    def submit(self, body: Mapping[str, Any]) -> Dict[str, Any]:
        task_id = _require_text(body.get("task_id"), "task_id", TASK_ID_MAX)
        worker_id = _require_text(body.get("worker_id"), "worker_id", TASK_ID_MAX)
        operator = str(body.get("operator") or worker_id).strip() or worker_id
        claimed_manifest = _parse_sha256(body.get("manifest_sha256"), "manifest_sha256")
        result_status = str(body.get("result_status") or RESULT_VALID).strip().upper()
        if result_status not in (RESULT_VALID, RESULT_INVALID):
            raise EvalBountyError(400, "result_status must be VALID or INVALID")
        with self.lock:
            task = self._task(task_id)
            if task["status"] != STATUS_OPEN:
                raise EvalBountyError(409, f"task {task_id} is {task['status']}")
            if claimed_manifest != task["manifest_sha256"]:
                raise EvalBountyError(400, "manifest_sha256 mismatch")
            prior = self.db.execute(
                "SELECT submission_id FROM eval_submissions WHERE task_id=? AND worker_id=?",
                (task_id, worker_id),
            ).fetchone()
            if prior:
                raise EvalBountyError(409, "worker already submitted for this task")
            valid_count = self._valid_count(task_id)
            if result_status == RESULT_VALID and valid_count >= int(task["max_replicas"]):
                raise EvalBountyError(409, "task already has max_replicas valid submissions")
            result_hash, score, metrics_json, evidence = self._parse_result(task, body, result_status)
            now = time.time()
            self.store._touch_worker(worker_id, operator, body)
            cur = self.db.execute(
                "INSERT INTO eval_submissions(task_id,worker_id,operator,manifest_sha256,"
                "result_status,result_hash,score,metrics_json,evidence_sha256,verdict,"
                "verify_flags,created_at) VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    task_id, worker_id, operator, claimed_manifest, result_status,
                    result_hash, score, metrics_json, evidence, None, "[]", now,
                ),
            )
            self._refresh_flags(task_id)
            self._evaluate_consensus(task_id)
            self.db.commit()
            out = self.task_public(task_id)
            out["submission_id"] = int(cur.lastrowid)
            out["result_status"] = result_status
            return out

    def status(self) -> Dict[str, Any]:
        with self.lock:
            counts = {STATUS_OPEN: 0, STATUS_CONSENSUS_OK: 0, STATUS_INCONCLUSIVE: 0, STATUS_CANCELED: 0}
            for row in self.db.execute(
                "SELECT status, COUNT(*) AS n FROM eval_tasks GROUP BY status"
            ).fetchall():
                counts[str(row["status"])] = int(row["n"])
            recent = [
                self._task_status_public(row)
                for row in self.db.execute(
                    "SELECT * FROM eval_tasks ORDER BY created_at DESC LIMIT 50"
                ).fetchall()
            ]
            credit_row = self.db.execute(
                "SELECT COALESCE(SUM(credit_units), 0) AS units FROM contributions "
                "WHERE kind='EVAL' AND status!='VOID'"
            ).fetchone()
            shadow_row = self.db.execute(
                "SELECT COALESCE(SUM(shadow_credits_pending), 0) AS units FROM eval_tasks"
            ).fetchone()
            return {
                "eval_bounty_mode": eval_bounty_mode(),
                "counts": counts,
                "open_tasks": counts.get(STATUS_OPEN, 0),
                "consensus_ok": counts.get(STATUS_CONSENSUS_OK, 0),
                "inconclusive": counts.get(STATUS_INCONCLUSIVE, 0),
                "recent_tasks": recent,
                "eval_credits": int(credit_row["units"] or 0),
                "shadow_credits_pending": int(shadow_row["units"] or 0),
            }

    def task_public(self, task_id: str) -> Dict[str, Any]:
        task = self._task(task_id)
        payload = self._task_status_public(task)
        payload["manifest"] = json.loads(task["manifest_json"])
        payload["manifest_sha256"] = task["manifest_sha256"]
        payload["submissions"] = [
            self._submission_public(row) for row in self._submissions(task_id)
        ]
        payload["eval_bounty_mode"] = eval_bounty_mode()
        payload["shadow_credits_pending"] = int(task["shadow_credits_pending"] or 0)
        return payload

    def _task(self, task_id: str):
        row = self.db.execute("SELECT * FROM eval_tasks WHERE task_id=?", (task_id,)).fetchone()
        if not row:
            raise EvalBountyError(404, f"task {task_id} not found")
        return row

    def _submissions(self, task_id: str):
        return self.db.execute(
            "SELECT * FROM eval_submissions WHERE task_id=? ORDER BY submission_id ASC",
            (task_id,),
        ).fetchall()

    def _valid_count(self, task_id: str) -> int:
        row = self.db.execute(
            "SELECT COUNT(*) AS n FROM eval_submissions WHERE task_id=? AND result_status=?",
            (task_id, RESULT_VALID),
        ).fetchone()
        return int(row["n"] if row else 0)

    def _eligible(self, task, worker_id: Optional[str]) -> bool:
        if self._valid_count(task["task_id"]) >= int(task["max_replicas"]):
            return False
        if not worker_id:
            return True
        prior = self.db.execute(
            "SELECT submission_id FROM eval_submissions WHERE task_id=? AND worker_id=?",
            (task["task_id"], worker_id),
        ).fetchone()
        return prior is None

    def _parse_result(self, task, body: Mapping[str, Any], result_status: str):
        metrics = body.get("metrics") if isinstance(body.get("metrics"), dict) else {}
        metrics_json = canonical_json(metrics)
        evidence = _parse_sha256(body.get("evidence_sha256"), "evidence_sha256", required=False)
        if result_status == RESULT_INVALID:
            # Infra / OOM / timeout: never coerce a missing score to 0.0.
            return None, None, metrics_json, evidence
        rubric = task["rubric_kind"]
        score = None
        if body.get("score") not in (None, ""):
            score = _parse_finite_float(body.get("score"), "score")
        result_hash = body.get("result_hash")
        if result_hash not in (None, ""):
            result_hash = _parse_sha256(result_hash, "result_hash")
        elif rubric == RUBRIC_EXACT_HASH:
            result_hash = canonical_eval_hash({"metrics": metrics, "score": score})
        else:
            result_hash = canonical_eval_hash({"score": score, "metrics": metrics})
        if rubric == RUBRIC_FLOAT_TOL and score is None:
            raise EvalBountyError(400, "float_tol submissions require a finite score")
        if rubric == RUBRIC_EXACT_HASH and not result_hash:
            raise EvalBountyError(400, "exact_hash submissions require result_hash")
        if evidence is None:
            evidence = canonical_eval_hash(
                {"result_hash": result_hash, "score": score, "metrics": metrics}
            )
        return result_hash, score, metrics_json, evidence

    def _refresh_flags(self, task_id: str) -> None:
        rows = self._submissions(task_id)
        colluding, duplicated = _collusion_sets(rows)
        for row in rows:
            flags = _submission_flags(row, colluding, duplicated)
            verdict = _submission_verdict(row["result_status"], flags)
            self.db.execute(
                "UPDATE eval_submissions SET verdict=?, verify_flags=? WHERE submission_id=?",
                (verdict, _dumps_flags(flags), row["submission_id"]),
            )

    def _evaluate_consensus(self, task_id: str) -> None:
        task = self._task(task_id)
        if task["status"] != STATUS_OPEN:
            return
        valid = _valid_rows(self._submissions(task_id))
        cluster, canon_hash, canon_score = self._winning_cluster(task, valid)
        quorum_m = int(task["quorum_m"])
        if cluster and len(cluster) >= quorum_m:
            self._settle_consensus(task, cluster, canon_hash, canon_score)
            return
        if len(valid) >= int(task["max_replicas"]):
            self._settle_inconclusive(task)

    def _winning_cluster(self, task, valid: Sequence[Mapping[str, Any]]):
        if task["rubric_kind"] == RUBRIC_EXACT_HASH:
            digest, cluster = _largest_hash_cluster(valid)
            if not cluster:
                return [], None, None
            scores = [float(row["score"]) for row in cluster if row["score"] is not None]
            canon_score = median_score(scores) if scores else None
            return cluster, digest, canon_score
        clusters = _float_clusters(valid, float(task["tol_eps"]))
        if not clusters:
            return [], None, None
        best = clusters[0]
        if len(clusters) > 1 and len(clusters[1]) == len(best):
            return [], None, None
        canon_score = median_score([float(row["score"]) for row in best])
        canon_hash = canonical_eval_hash(
            {"rubric_kind": RUBRIC_FLOAT_TOL, "canonical_score": canon_score, "task_id": task["task_id"]}
        )
        return best, canon_hash, canon_score

    def _settle_consensus(self, task, cluster, canon_hash, canon_score) -> None:
        agreeing_ok = [row for row in cluster if row["verdict"] == VERDICT_OK]
        task_verdict = VERDICT_OK if len(agreeing_ok) >= int(task["quorum_m"]) else VERDICT_SUSPECT
        units = _credit_units(task["credit_reward"])
        pending = units * len(agreeing_ok)
        mode = eval_bounty_mode()
        shadow_pending = pending if mode != "enforce" else 0
        now = time.time()
        self.db.execute(
            "UPDATE eval_tasks SET status=?, verdict=?, canonical_result_hash=?, canonical_score=?,"
            " settled_at=?, shadow_credits_pending=? WHERE task_id=?",
            (
                STATUS_CONSENSUS_OK, task_verdict, canon_hash, canon_score,
                now, shadow_pending, task["task_id"],
            ),
        )
        if mode != "enforce" or task_verdict != VERDICT_OK:
            return
        job_id = self._task_job_id(task["task_id"])
        for row in agreeing_ok:
            self.store.db.execute(
                "INSERT INTO contributions(campaign_id,job_id,submission_id,worker_id,operator,kind,"
                "steps,credit_units,status,reason,created_at) VALUES(?,?,?,?,?,?,?,?,?,?,?)",
                (
                    int(task["campaign_id"] or 0), job_id, int(row["submission_id"]),
                    row["worker_id"], row["operator"], "EVAL", 1, units, "CREDITED",
                    "eval consensus", now,
                ),
            )

    def _settle_inconclusive(self, task) -> None:
        now = time.time()
        self.db.execute(
            "UPDATE eval_tasks SET status=?, verdict=?, canonical_result_hash=NULL,"
            " canonical_score=NULL, settled_at=?, shadow_credits_pending=0 WHERE task_id=?",
            (STATUS_INCONCLUSIVE, VERDICT_INCONCLUSIVE, now, task["task_id"]),
        )

    def _task_job_id(self, task_id: str) -> int:
        row = self.db.execute("SELECT rowid AS rid FROM eval_tasks WHERE task_id=?", (task_id,)).fetchone()
        return int(row["rid"])

    def _task_lease_public(self, row) -> Dict[str, Any]:
        return {
            "task_id": row["task_id"],
            "track": row["track"],
            "rubric_kind": row["rubric_kind"],
            "manifest": json.loads(row["manifest_json"]),
            "manifest_sha256": row["manifest_sha256"],
            "quorum_k": int(row["quorum_k"]),
            "quorum_m": int(row["quorum_m"]),
            "max_replicas": int(row["max_replicas"]),
            "tol_eps": float(row["tol_eps"]),
            "credit_reward": float(row["credit_reward"]),
            "status": row["status"],
        }

    def _task_status_public(self, row) -> Dict[str, Any]:
        return {
            "task_id": row["task_id"],
            "track": row["track"],
            "rubric_kind": row["rubric_kind"],
            "status": row["status"],
            "verdict": row["verdict"],
            "canonical_result_hash": row["canonical_result_hash"],
            "canonical_score": row["canonical_score"],
            "quorum_k": int(row["quorum_k"]),
            "quorum_m": int(row["quorum_m"]),
            "max_replicas": int(row["max_replicas"]),
            "credit_reward": float(row["credit_reward"]),
            "created_at": row["created_at"],
            "settled_at": row["settled_at"],
            "valid_submissions": self._valid_count(row["task_id"]),
        }

    def _submission_public(self, row) -> Dict[str, Any]:
        return {
            "submission_id": int(row["submission_id"]),
            "worker_id": row["worker_id"],
            "operator": row["operator"],
            "result_status": row["result_status"],
            "result_hash": row["result_hash"],
            "score": row["score"],
            "evidence_sha256": row["evidence_sha256"],
            "verdict": row["verdict"],
            "verify_flags": _loads_flags(row["verify_flags"]),
        }
