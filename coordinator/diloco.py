"""DiLoCo round store, aggregation, and contribution credits (stdlib only).

Tables are additive. Existing campaign / job / contribution routes stay
unchanged. Accepted DiLoCo inner-step credits are written to the same
``contributions`` ledger that ``PoolContributionRegistry`` snapshots.
"""
from __future__ import annotations

import json
import math
import time
from typing import Any, Dict, List, Mapping, Optional

from diloco_math import (
    MODEL_ID,
    PARAM_COUNT,
    DilocoMathError,
    all_finite,
    assign_shard,
    checkpoint_sha256,
    clip_by_norm,
    compress_checkpoint,
    decompress_params,
    evaluate_loss,
    init_params,
    l2_norm,
    mean_vectors,
    nesterov_outer_step,
)
from pool import credit_units_for_steps

DILOCO_SCHEMA = """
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
CREATE INDEX IF NOT EXISTS idx_diloco_rounds_campaign ON diloco_rounds(campaign_id);
CREATE INDEX IF NOT EXISTS idx_diloco_deltas_round ON diloco_deltas(round_id);
"""

DEFAULT_INNER_STEPS = 80
DEFAULT_MIN_PARTICIPANTS = 2
DEFAULT_OUTER_LR = 0.7
DEFAULT_OUTER_MOMENTUM = 0.9
DEFAULT_MAX_DELTA_NORM = 25.0
DEFAULT_INNER_LR = 0.02
DEFAULT_N_SHARDS = 2
MAX_INNER_STEPS = 10_000


class DilocoError(Exception):
    def __init__(self, code: int, msg: str):
        super().__init__(msg)
        self.code = code
        self.msg = msg


def _row(row) -> Optional[Dict[str, Any]]:
    return {k: row[k] for k in row.keys()} if row else None


def _finite_float(raw: Any, name: str) -> float:
    try:
        value = float(raw)
    except (TypeError, ValueError) as exc:
        raise DilocoError(400, f"{name} must be a number") from exc
    if not math.isfinite(value):
        raise DilocoError(400, f"{name} must be finite")
    return value


def _positive_int(raw: Any, name: str, *, maximum: Optional[int] = None) -> int:
    try:
        value = int(raw)
    except (TypeError, ValueError) as exc:
        raise DilocoError(400, f"{name} must be an integer") from exc
    if value <= 0:
        raise DilocoError(400, f"{name} must be > 0")
    if maximum is not None and value > maximum:
        raise DilocoError(400, f"{name} must be <= {maximum}")
    return value


class DilocoEngine:
    """SQLite-backed DiLoCo coordinator helper."""

    def __init__(self, store):
        self.store = store

    @property
    def db(self):
        return self.store.db

    @property
    def lock(self):
        return self.store.lock

    def _campaign(self, campaign_id: int):
        return self.store._campaign(campaign_id)

    def _round(self, round_id: int):
        row = self.db.execute("SELECT * FROM diloco_rounds WHERE id=?", (int(round_id),)).fetchone()
        if not row:
            raise DilocoError(404, f"diloco round {round_id} not found")
        return row

    def _latest_checkpoint(self, campaign_id: int) -> Dict[str, Any]:
        row = self.db.execute(
            "SELECT * FROM diloco_rounds WHERE campaign_id=? AND status='COMPLETED' "
            "ORDER BY round_index DESC, id DESC LIMIT 1",
            (int(campaign_id),),
        ).fetchone()
        if row and row["next_checkpoint_sha256"]:
            theta = json.loads(row["theta_json"])
            # After aggregation, theta_json holds the updated global weights.
            momentum = json.loads(row["momentum_json"])
            return {
                "theta": theta,
                "momentum": momentum,
                "sha256": row["next_checkpoint_sha256"],
                "val_loss": row["global_val_loss"],
            }
        campaign = self._campaign(campaign_id)
        seed = int(campaign["seed"] if "seed" in campaign.keys() else 42)
        theta = init_params(seed)
        return {
            "theta": theta,
            "momentum": [0.0] * len(theta),
            "sha256": checkpoint_sha256(theta),
            "val_loss": evaluate_loss(theta),
        }

    def create_round(self, body: Mapping[str, Any]) -> Dict[str, Any]:
        campaign_id = _positive_int(body.get("campaign_id"), "campaign_id")
        with self.lock:
            self._campaign(campaign_id)
            open_row = self.db.execute(
                "SELECT id FROM diloco_rounds WHERE campaign_id=? AND status='OPEN'",
                (campaign_id,),
            ).fetchone()
            if open_row:
                raise DilocoError(409, f"campaign {campaign_id} already has open round {open_row['id']}")
            latest = self.db.execute(
                "SELECT MAX(round_index) AS m FROM diloco_rounds WHERE campaign_id=?",
                (campaign_id,),
            ).fetchone()
            next_index = 0 if latest["m"] is None else int(latest["m"]) + 1
            round_index = next_index if body.get("round_index") is None else int(body.get("round_index"))
            if round_index != next_index:
                raise DilocoError(400, f"round_index must be {next_index}")
            model_id = str(body.get("model_id") or MODEL_ID).strip() or MODEL_ID
            if model_id != MODEL_ID:
                raise DilocoError(400, f"model_id must be {MODEL_ID}")
            inner_steps = _positive_int(body.get("inner_steps", DEFAULT_INNER_STEPS), "inner_steps", maximum=MAX_INNER_STEPS)
            min_participants = _positive_int(body.get("min_participants", DEFAULT_MIN_PARTICIPANTS), "min_participants")
            if min_participants < 2:
                raise DilocoError(400, "min_participants must be >= 2")
            outer_lr = _finite_float(body.get("outer_lr", DEFAULT_OUTER_LR), "outer_lr")
            if outer_lr <= 0:
                raise DilocoError(400, "outer_lr must be > 0")
            outer_momentum = _finite_float(body.get("outer_momentum", DEFAULT_OUTER_MOMENTUM), "outer_momentum")
            if not 0.0 <= outer_momentum < 1.0:
                raise DilocoError(400, "outer_momentum must be in [0, 1)")
            max_delta_norm = _finite_float(body.get("max_delta_norm", DEFAULT_MAX_DELTA_NORM), "max_delta_norm")
            if max_delta_norm <= 0:
                raise DilocoError(400, "max_delta_norm must be > 0")
            inner_lr = _finite_float(body.get("inner_lr", DEFAULT_INNER_LR), "inner_lr")
            if inner_lr <= 0:
                raise DilocoError(400, "inner_lr must be > 0")
            optimizer = str(body.get("optimizer") or "adamw").strip().lower()
            if optimizer not in ("adamw", "sgd"):
                raise DilocoError(400, "optimizer must be adamw or sgd")
            n_shards = _positive_int(body.get("n_shards", DEFAULT_N_SHARDS), "n_shards")
            ckpt = self._latest_checkpoint(campaign_id)
            claimed = str(body.get("base_checkpoint_sha256") or "").strip().lower()
            if claimed and claimed != ckpt["sha256"]:
                raise DilocoError(409, "base_checkpoint_sha256 does not match the current global checkpoint")
            now = time.time()
            cur = self.db.execute(
                "INSERT INTO diloco_rounds(campaign_id,round_index,model_id,inner_steps,min_participants,"
                "outer_lr,outer_momentum,max_delta_norm,inner_lr,optimizer,n_shards,base_checkpoint_sha256,"
                "status,theta_json,momentum_json,created_at) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    campaign_id, round_index, model_id, inner_steps, min_participants,
                    outer_lr, outer_momentum, max_delta_norm, inner_lr, optimizer, n_shards,
                    ckpt["sha256"], "OPEN", json.dumps(ckpt["theta"]), json.dumps(ckpt["momentum"]), now,
                ),
            )
            self.db.commit()
            return self.round_public(cur.lastrowid, include_checkpoint=False)

    def join_round(self, round_id: int, body: Mapping[str, Any]) -> Dict[str, Any]:
        worker_id = str(body.get("worker_id") or "").strip()
        if not worker_id:
            raise DilocoError(400, "missing worker_id")
        operator = str(body.get("operator") or worker_id).strip() or worker_id
        with self.lock:
            rnd = self._round(round_id)
            if rnd["status"] != "OPEN":
                raise DilocoError(409, "round is not open")
            existing = self.db.execute(
                "SELECT * FROM diloco_participants WHERE round_id=? AND worker_id=?",
                (rnd["id"], worker_id),
            ).fetchone()
            assignment = assign_shard(rnd["id"], worker_id, n_shards=rnd["n_shards"])
            now = time.time()
            if existing:
                if existing["operator"] and existing["operator"] != operator:
                    raise DilocoError(403, "operator does not match the joined participant")
                assignment["shard_id"] = existing["shard_id"]
                assignment["seed"] = existing["seed"]
                assignment["seed_start"] = existing["seed_start"]
                assignment["seed_end"] = existing["seed_end"]
            else:
                taken = {
                    int(row["shard_id"])
                    for row in self.db.execute(
                        "SELECT shard_id FROM diloco_participants WHERE round_id=?",
                        (rnd["id"],),
                    ).fetchall()
                }
                shard_id = int(assignment["shard_id"])
                n_shards = int(rnd["n_shards"])
                if len(taken) < n_shards:
                    for _ in range(n_shards):
                        if shard_id not in taken:
                            break
                        shard_id = (shard_id + 1) % n_shards
                assignment["shard_id"] = shard_id
                self.db.execute(
                    "INSERT INTO diloco_participants(round_id,worker_id,operator,shard_id,seed,seed_start,seed_end,joined_at)"
                    " VALUES(?,?,?,?,?,?,?,?)",
                    (
                        rnd["id"], worker_id, operator, assignment["shard_id"], assignment["seed"],
                        assignment["seed_start"], assignment["seed_end"], now,
                    ),
                )
            self.store._touch_worker(worker_id, operator, body)
            self.db.commit()
            stored = self.db.execute(
                "SELECT worker_id, operator, shard_id, seed, seed_start, seed_end "
                "FROM diloco_participants WHERE round_id=? AND worker_id=?",
                (rnd["id"], worker_id),
            ).fetchone()
            theta = json.loads(rnd["theta_json"])
            out = self._round_config(rnd)
            out.update({
                "worker_id": stored["worker_id"],
                "operator": stored["operator"],
                "shard_id": stored["shard_id"],
                "seed": stored["seed"],
                "seed_start": stored["seed_start"],
                "seed_end": stored["seed_end"],
                "n_shards": int(rnd["n_shards"]),
                "param_count": PARAM_COUNT,
                "checkpoint": compress_checkpoint(theta),
            })
            return out

    def submit_delta(self, round_id: int, body: Mapping[str, Any]) -> Dict[str, Any]:
        worker_id = str(body.get("worker_id") or "").strip()
        if not worker_id:
            raise DilocoError(400, "missing worker_id")
        operator = str(body.get("operator") or worker_id).strip() or worker_id
        with self.lock:
            rnd = self._round(round_id)
            if rnd["status"] != "OPEN":
                raise DilocoError(409, "round is not open")
            part = self.db.execute(
                "SELECT * FROM diloco_participants WHERE round_id=? AND worker_id=?",
                (rnd["id"], worker_id),
            ).fetchone()
            if not part:
                raise DilocoError(409, "worker has not joined this round")
            if part["operator"] and part["operator"] != operator:
                raise DilocoError(403, "operator does not match the joined participant")
            dup = self.db.execute(
                "SELECT id, status FROM diloco_deltas WHERE round_id=? AND worker_id=?",
                (rnd["id"], worker_id),
            ).fetchone()
            if dup:
                raise DilocoError(409, "delta already submitted for this worker and round")
            steps = _positive_int(body.get("steps_completed"), "steps_completed")
            if steps != int(rnd["inner_steps"]):
                raise DilocoError(400, f"steps_completed {steps} != inner_steps {rnd['inner_steps']}")
            local_val_loss = _finite_float(body.get("local_val_loss"), "local_val_loss")
            claimed_norm = _finite_float(body.get("delta_l2_norm"), "delta_l2_norm")
            payload = body.get("delta") if isinstance(body.get("delta"), dict) else body
            try:
                delta = decompress_params(payload, expected_n=PARAM_COUNT)
            except DilocoMathError as exc:
                raise DilocoError(400, str(exc)) from exc
            if not all_finite(delta):
                self._store_delta(rnd, worker_id, operator, payload, delta, steps, local_val_loss, claimed_norm,
                                  "REJECTED", "delta contains NaN or Inf")
                self.db.commit()
                raise DilocoError(400, "delta contains NaN or Inf")
            actual_norm = l2_norm(delta)
            if abs(actual_norm - claimed_norm) > 1e-3 * max(1.0, actual_norm):
                self._store_delta(rnd, worker_id, operator, payload, delta, steps, local_val_loss, actual_norm,
                                  "REJECTED", "delta_l2_norm mismatch")
                self.db.commit()
                raise DilocoError(400, "delta_l2_norm mismatch")
            if actual_norm > float(rnd["max_delta_norm"]):
                self._store_delta(rnd, worker_id, operator, payload, delta, steps, local_val_loss, actual_norm,
                                  "REJECTED", "delta_l2_norm exceeds max_delta_norm")
                self.db.commit()
                raise DilocoError(400, "delta_l2_norm exceeds max_delta_norm")
            self._store_delta(rnd, worker_id, operator, payload, delta, steps, local_val_loss, actual_norm,
                              "ACCEPTED", "accepted")
            accepted = self._accepted_count(rnd["id"])
            stored = self.db.execute(
                "SELECT worker_id, payload_sha256, delta_l2_norm, status FROM diloco_deltas "
                "WHERE round_id=? AND worker_id=?",
                (rnd["id"], worker_id),
            ).fetchone()
            result = {
                "round_id": int(rnd["id"]),
                "worker_id": stored["worker_id"],
                "status": stored["status"],
                "delta_l2_norm": stored["delta_l2_norm"],
                "payload_sha256": stored["payload_sha256"],
                "accepted_participants": accepted,
                "min_participants": int(rnd["min_participants"]),
            }
            self.db.commit()
            if accepted >= int(rnd["min_participants"]):
                aggregated = self.aggregate(rnd["id"], auto=True)
                result["aggregated"] = True
                result["aggregation"] = aggregated
            else:
                result["aggregated"] = False
            return result

    def _store_delta(self, rnd, worker_id, operator, payload, delta, steps, local_val_loss, norm, status, reason):
        sha = str((payload or {}).get("payload_sha256") or "")
        self.db.execute(
            "INSERT INTO diloco_deltas(round_id,worker_id,operator,payload_sha256,delta_json,steps_completed,"
            "local_val_loss,delta_l2_norm,status,reason,created_at) VALUES(?,?,?,?,?,?,?,?,?,?,?)",
            (
                rnd["id"], worker_id, operator, sha, json.dumps(delta), int(steps),
                float(local_val_loss), float(norm), status, reason, time.time(),
            ),
        )

    def _accepted_count(self, round_id: int) -> int:
        row = self.db.execute(
            "SELECT COUNT(*) AS n FROM diloco_deltas WHERE round_id=? AND status='ACCEPTED'",
            (int(round_id),),
        ).fetchone()
        return int(row["n"])

    def aggregate(self, round_id: int, auto: bool = False) -> Dict[str, Any]:
        with self.lock:
            rnd = self._round(round_id)
            if rnd["status"] == "COMPLETED":
                return self.round_public(rnd["id"], include_checkpoint=False)
            if rnd["status"] != "OPEN":
                raise DilocoError(409, "round is not open")
            rows = self.db.execute(
                "SELECT * FROM diloco_deltas WHERE round_id=? AND status='ACCEPTED' ORDER BY id ASC",
                (rnd["id"],),
            ).fetchall()
            if len(rows) < int(rnd["min_participants"]):
                raise DilocoError(409, "not enough accepted deltas to aggregate")
            clipped = []
            for row in rows:
                delta = json.loads(row["delta_json"])
                clipped.append(clip_by_norm(delta, float(rnd["max_delta_norm"])))
            try:
                averaged = mean_vectors(clipped)
                theta = json.loads(rnd["theta_json"])
                momentum = json.loads(rnd["momentum_json"])
                new_theta, new_momentum = nesterov_outer_step(
                    theta, averaged, momentum,
                    outer_lr=float(rnd["outer_lr"]),
                    outer_momentum=float(rnd["outer_momentum"]),
                )
                val_loss = evaluate_loss(new_theta)
            except DilocoMathError as exc:
                raise DilocoError(400, str(exc)) from exc
            next_sha = checkpoint_sha256(new_theta)
            now = time.time()
            self.db.execute(
                "UPDATE diloco_rounds SET status='COMPLETED', next_checkpoint_sha256=?, global_val_loss=?,"
                " theta_json=?, momentum_json=?, aggregated_at=? WHERE id=?",
                (next_sha, val_loss, json.dumps(new_theta), json.dumps(new_momentum), now, rnd["id"]),
            )
            credits = []
            for row in rows:
                self.store._record_contribution(
                    campaign_id=rnd["campaign_id"],
                    job_id=rnd["id"],
                    submission_id=row["id"],
                    worker_id=row["worker_id"],
                    kind="DILOCO",
                    steps=rnd["inner_steps"],
                    status="VERIFIED",
                    reason=f"diloco round {rnd['id']} accepted",
                )
                credits.append({
                    "worker_id": row["worker_id"],
                    "credit_units": credit_units_for_steps(rnd["inner_steps"]),
                    "kind": "DILOCO",
                    "status": "VERIFIED",
                })
            self.db.commit()
            public = self.round_public(rnd["id"], include_checkpoint=False)
            public["auto"] = bool(auto)
            public["credits"] = credits
            public["mean_delta_l2_norm"] = l2_norm(averaged)
            public["next_checkpoint"] = {
                "sha256": next_sha,
                "param_count": PARAM_COUNT,
                "model_id": rnd["model_id"],
                "global_val_loss": val_loss,
            }
            return public

    def _round_config(self, rnd) -> Dict[str, Any]:
        return {
            "round_id": rnd["id"],
            "campaign_id": rnd["campaign_id"],
            "round_index": rnd["round_index"],
            "model_id": rnd["model_id"],
            "inner_steps": rnd["inner_steps"],
            "min_participants": rnd["min_participants"],
            "outer_lr": rnd["outer_lr"],
            "outer_momentum": rnd["outer_momentum"],
            "max_delta_norm": rnd["max_delta_norm"],
            "inner_lr": rnd["inner_lr"],
            "optimizer": rnd["optimizer"],
            "n_shards": rnd["n_shards"],
            "base_checkpoint_sha256": rnd["base_checkpoint_sha256"],
            "status": rnd["status"],
        }

    def round_public(self, round_id: int, include_checkpoint: bool = False) -> Dict[str, Any]:
        with self.lock:
            rnd = self._round(round_id)
            parts = self.db.execute(
                "SELECT worker_id, operator, shard_id, seed, seed_start, seed_end, joined_at "
                "FROM diloco_participants WHERE round_id=? ORDER BY worker_id",
                (rnd["id"],),
            ).fetchall()
            deltas = self.db.execute(
                "SELECT worker_id, operator, payload_sha256, steps_completed, local_val_loss, "
                "delta_l2_norm, status, reason, created_at FROM diloco_deltas WHERE round_id=? ORDER BY id",
                (rnd["id"],),
            ).fetchall()
            out = self._round_config(rnd)
            out.update({
                "next_checkpoint_sha256": rnd["next_checkpoint_sha256"],
                "global_val_loss": rnd["global_val_loss"],
                "created_at": rnd["created_at"],
                "aggregated_at": rnd["aggregated_at"],
                "participants": [_row(p) for p in parts],
                "participant_count": len(parts),
                "deltas": [_row(d) for d in deltas],
                "accepted_participants": sum(1 for d in deltas if d["status"] == "ACCEPTED"),
                "checkpoint": {
                    "base_checkpoint_sha256": rnd["base_checkpoint_sha256"],
                    "next_checkpoint_sha256": rnd["next_checkpoint_sha256"],
                    "param_count": PARAM_COUNT,
                    "model_id": rnd["model_id"],
                    "global_val_loss": rnd["global_val_loss"],
                },
            })
            if include_checkpoint:
                out["checkpoint_payload"] = compress_checkpoint(json.loads(rnd["theta_json"]))
            return out

    def status(self) -> Dict[str, Any]:
        with self.lock:
            rounds = self.db.execute(
                "SELECT * FROM diloco_rounds ORDER BY id DESC LIMIT 50"
            ).fetchall()
            credit_row = self.db.execute(
                "SELECT COALESCE(SUM(credit_units), 0) AS units FROM contributions "
                "WHERE kind='DILOCO' AND status!='VOID'"
            ).fetchone()
            items = []
            progression = []
            for rnd in rounds:
                accepted = self._accepted_count(rnd["id"])
                parts = self.db.execute(
                    "SELECT COUNT(*) AS n FROM diloco_participants WHERE round_id=?",
                    (rnd["id"],),
                ).fetchone()
                item = {
                    "round_id": rnd["id"],
                    "campaign_id": rnd["campaign_id"],
                    "round_index": rnd["round_index"],
                    "status": rnd["status"],
                    "model_id": rnd["model_id"],
                    "inner_steps": rnd["inner_steps"],
                    "participant_count": int(parts["n"]),
                    "accepted_participants": accepted,
                    "min_participants": rnd["min_participants"],
                    "global_val_loss": rnd["global_val_loss"],
                    "base_checkpoint_sha256": rnd["base_checkpoint_sha256"],
                    "next_checkpoint_sha256": rnd["next_checkpoint_sha256"],
                }
                items.append(item)
                if rnd["global_val_loss"] is not None:
                    progression.append({
                        "round_id": rnd["id"],
                        "campaign_id": rnd["campaign_id"],
                        "round_index": rnd["round_index"],
                        "global_val_loss": rnd["global_val_loss"],
                    })
            active = [r for r in items if r["status"] == "OPEN"]
            return {
                "active_rounds": active,
                "recent_rounds": items,
                "global_val_loss_progression": list(reversed(progression)),
                "total_diloco_credits": int(credit_row["units"] or 0),
                "model_id": MODEL_ID,
                "public_base_url": "https://scdo.com.au/autoresearch-pool",
            }
