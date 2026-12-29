"""DiLoCo round store, aggregation, and contribution credits (stdlib only).

Tables are additive. Existing campaign / job / contribution routes stay
unchanged. Accepted DiLoCo inner-step credits are written to the same
``contributions`` ledger that ``PoolContributionRegistry`` snapshots.

``diloco-char-lm-v1`` keeps JSON float16 payloads. ``diloco-gpt-mini-v1``
stores multi-megabyte tensors as SHA-256 addressed files on disk.
"""
from __future__ import annotations

import json
import math
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from diloco_blob import (
    BlobStore,
    DilocoBlobError,
    all_finite_vec,
    blob_root_for_db,
    checkpoint_sha256_vec,
    clip_by_norm_vec,
    compress_f16_zlib,
    decompress_delta_zlib,
    decompress_f16_zlib,
    f32_bytes,
    l2_norm_vec,
    load_f32_bytes,
    mean_vectors_vec,
    nesterov_outer_step_vec,
    parse_max_blob_bytes,
    sha256_hex,
    validate_sha256_hex,
)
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
from diloco_torch import (
    MODEL_ID as GPT_MODEL_ID,
    PARAM_COUNT as GPT_PARAM_COUNT,
    default_n_shards,
    init_params as init_gpt_params,
    try_evaluate_loss,
    try_import_torch,
)
from diloco_verify import (
    VERDICT_SUSPECT,
    dumps_flags,
    finite_or_none,
    flags_reason,
    is_regression,
    loads_flags,
    noise_floor,
    round_confidence,
    select_aggregation_indexes,
    verify_accepted_deltas,
    verify_mode,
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
GPT_DEFAULT_INNER_LR = 3e-4
GPT_DEFAULT_MAX_DELTA_NORM = 10_000.0
GPT_DEFAULT_OUTER_LR = 0.3
GPT_DEFAULT_OUTER_MOMENTUM = 0.5
BLOB_PLACEHOLDER = '{"storage":"blob"}'
SUPPORTED_MODELS = (MODEL_ID, GPT_MODEL_ID)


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


def is_blob_model(model_id: str) -> bool:
    return str(model_id) == GPT_MODEL_ID


def param_count_for(model_id: str) -> int:
    return GPT_PARAM_COUNT if is_blob_model(model_id) else PARAM_COUNT


class DilocoEngine:
    """SQLite-backed DiLoCo coordinator helper."""

    def __init__(self, store):
        self.store = store
        self.blobs = BlobStore(blob_root_for_db(getattr(store, "path", ":memory:")))
        self.max_blob_bytes = parse_max_blob_bytes()
        self._migrate_blob_columns()

    @property
    def db(self):
        return self.store.db

    @property
    def lock(self):
        return self.store.lock

    def _migrate_blob_columns(self) -> None:
        round_cols = {r[1] for r in self.db.execute("PRAGMA table_info(diloco_rounds)").fetchall()}
        delta_cols = {r[1] for r in self.db.execute("PRAGMA table_info(diloco_deltas)").fetchall()}
        alters = []
        if "theta_blob_sha256" not in round_cols:
            alters.append("ALTER TABLE diloco_rounds ADD COLUMN theta_blob_sha256 TEXT")
        if "momentum_blob_sha256" not in round_cols:
            alters.append("ALTER TABLE diloco_rounds ADD COLUMN momentum_blob_sha256 TEXT")
        if "delta_blob_sha256" not in delta_cols:
            alters.append("ALTER TABLE diloco_deltas ADD COLUMN delta_blob_sha256 TEXT")
        if "device" not in delta_cols:
            alters.append("ALTER TABLE diloco_deltas ADD COLUMN device TEXT")
        if "gpu_name" not in delta_cols:
            alters.append("ALTER TABLE diloco_deltas ADD COLUMN gpu_name TEXT")
        if "peak_vram_mb" not in delta_cols:
            alters.append("ALTER TABLE diloco_deltas ADD COLUMN peak_vram_mb REAL")
        if "tokens_per_sec" not in delta_cols:
            alters.append("ALTER TABLE diloco_deltas ADD COLUMN tokens_per_sec REAL")
        if "loss_source" not in round_cols:
            alters.append("ALTER TABLE diloco_rounds ADD COLUMN loss_source TEXT")
        if "base_val_loss" not in round_cols:
            alters.append("ALTER TABLE diloco_rounds ADD COLUMN base_val_loss REAL")
        if "noise_floor" not in round_cols:
            alters.append("ALTER TABLE diloco_rounds ADD COLUMN noise_floor REAL")
        if "round_confidence" not in round_cols:
            alters.append("ALTER TABLE diloco_rounds ADD COLUMN round_confidence REAL")
        if "regression" not in round_cols:
            alters.append("ALTER TABLE diloco_rounds ADD COLUMN regression INTEGER")
        if "verify_verdict" not in round_cols:
            alters.append("ALTER TABLE diloco_rounds ADD COLUMN verify_verdict TEXT")
        if "peer_cosine" not in delta_cols:
            alters.append("ALTER TABLE diloco_deltas ADD COLUMN peer_cosine REAL")
        if "verify_flags" not in delta_cols:
            alters.append("ALTER TABLE diloco_deltas ADD COLUMN verify_flags TEXT")
        if "verify_verdict" not in delta_cols:
            alters.append("ALTER TABLE diloco_deltas ADD COLUMN verify_verdict TEXT")
        for sql in alters:
            self.db.execute(sql)
        if alters:
            self.db.commit()

    def _campaign(self, campaign_id: int):
        return self.store._campaign(campaign_id)

    def _round(self, round_id: int):
        row = self.db.execute("SELECT * FROM diloco_rounds WHERE id=?", (int(round_id),)).fetchone()
        if not row:
            raise DilocoError(404, f"diloco round {round_id} not found")
        return row

    def _row_get(self, row, key: str, default=None):
        if key in row.keys():
            value = row[key]
            return default if value is None else value
        return default

    def _nullable(self, row, key: str):
        if key not in row.keys():
            return None
        return row[key]

    def _write_f32_blob(self, values) -> str:
        return self.blobs.write(f32_bytes(values))

    def _read_f32_blob(self, digest: str, count: int):
        try:
            return load_f32_bytes(self.blobs.read(digest), count)
        except (DilocoBlobError, DilocoMathError) as exc:
            raise DilocoError(500, str(exc)) from exc

    def _campaign_model(self, campaign_id: int) -> Optional[str]:
        row = self.db.execute(
            "SELECT model_id FROM diloco_rounds WHERE campaign_id=? ORDER BY id DESC LIMIT 1",
            (int(campaign_id),),
        ).fetchone()
        return None if row is None else str(row["model_id"])

    def _latest_checkpoint(self, campaign_id: int, model_id: str) -> Dict[str, Any]:
        row = self.db.execute(
            "SELECT * FROM diloco_rounds WHERE campaign_id=? AND status='COMPLETED' "
            "ORDER BY round_index DESC, id DESC LIMIT 1",
            (int(campaign_id),),
        ).fetchone()
        if row and row["next_checkpoint_sha256"]:
            if str(row["model_id"]) != model_id:
                raise DilocoError(409, "campaign already has rounds for a different model_id")
            return self._checkpoint_from_round(row, updated=True)
        campaign = self._campaign(campaign_id)
        seed = int(campaign["seed"] if "seed" in campaign.keys() else 42)
        if is_blob_model(model_id):
            theta = init_gpt_params(seed)
            momentum = [0.0] * GPT_PARAM_COUNT
            return {
                "theta": theta,
                "momentum": momentum,
                "sha256": checkpoint_sha256_vec(theta),
                "val_loss": try_evaluate_loss(theta),
            }
        theta = init_params(seed)
        return {
            "theta": theta,
            "momentum": [0.0] * len(theta),
            "sha256": checkpoint_sha256(theta),
            "val_loss": evaluate_loss(theta),
        }

    def _checkpoint_from_round(self, row, *, updated: bool) -> Dict[str, Any]:
        sha = row["next_checkpoint_sha256"] if updated else row["base_checkpoint_sha256"]
        if is_blob_model(row["model_id"]):
            theta_sha = self._row_get(row, "theta_blob_sha256")
            mom_sha = self._row_get(row, "momentum_blob_sha256")
            if not theta_sha or not mom_sha:
                raise DilocoError(500, "gpt checkpoint blob is missing")
            theta = self._read_f32_blob(theta_sha, GPT_PARAM_COUNT)
            momentum = self._read_f32_blob(mom_sha, GPT_PARAM_COUNT)
            return {
                "theta": theta,
                "momentum": momentum,
                "sha256": sha,
                "val_loss": row["global_val_loss"],
            }
        theta = json.loads(row["theta_json"])
        momentum = json.loads(row["momentum_json"])
        return {
            "theta": theta,
            "momentum": momentum,
            "sha256": sha,
            "val_loss": row["global_val_loss"],
        }

    def _parse_model_id(self, body: Mapping[str, Any]) -> str:
        model_id = str(body.get("model_id") or MODEL_ID).strip() or MODEL_ID
        if model_id not in SUPPORTED_MODELS:
            raise DilocoError(400, f"model_id must be {MODEL_ID} or {GPT_MODEL_ID}")
        return model_id

    def _default_n_shards(self, body: Mapping[str, Any], model_id: str, min_participants: int) -> int:
        if body.get("n_shards") is not None:
            return _positive_int(body.get("n_shards"), "n_shards")
        if is_blob_model(model_id):
            return default_n_shards(min_participants)
        return DEFAULT_N_SHARDS

    def _round_hparams(self, body: Mapping[str, Any], model_id: str) -> Dict[str, Any]:
        inner_steps = _positive_int(body.get("inner_steps", DEFAULT_INNER_STEPS), "inner_steps", maximum=MAX_INNER_STEPS)
        min_participants = _positive_int(body.get("min_participants", DEFAULT_MIN_PARTICIPANTS), "min_participants")
        if min_participants < 2:
            raise DilocoError(400, "min_participants must be >= 2")
        default_outer_lr = GPT_DEFAULT_OUTER_LR if is_blob_model(model_id) else DEFAULT_OUTER_LR
        outer_lr = _finite_float(body.get("outer_lr", default_outer_lr), "outer_lr")
        if outer_lr <= 0:
            raise DilocoError(400, "outer_lr must be > 0")
        default_outer_momentum = (
            GPT_DEFAULT_OUTER_MOMENTUM if is_blob_model(model_id) else DEFAULT_OUTER_MOMENTUM
        )
        outer_momentum = _finite_float(body.get("outer_momentum", default_outer_momentum), "outer_momentum")
        if not 0.0 <= outer_momentum < 1.0:
            raise DilocoError(400, "outer_momentum must be in [0, 1)")
        default_norm = GPT_DEFAULT_MAX_DELTA_NORM if is_blob_model(model_id) else DEFAULT_MAX_DELTA_NORM
        max_delta_norm = _finite_float(body.get("max_delta_norm", default_norm), "max_delta_norm")
        if max_delta_norm <= 0:
            raise DilocoError(400, "max_delta_norm must be > 0")
        default_lr = GPT_DEFAULT_INNER_LR if is_blob_model(model_id) else DEFAULT_INNER_LR
        inner_lr = _finite_float(body.get("inner_lr", default_lr), "inner_lr")
        if inner_lr <= 0:
            raise DilocoError(400, "inner_lr must be > 0")
        optimizer = str(body.get("optimizer") or "adamw").strip().lower()
        if optimizer not in ("adamw", "sgd"):
            raise DilocoError(400, "optimizer must be adamw or sgd")
        return {
            "inner_steps": inner_steps,
            "min_participants": min_participants,
            "outer_lr": outer_lr,
            "outer_momentum": outer_momentum,
            "max_delta_norm": max_delta_norm,
            "inner_lr": inner_lr,
            "optimizer": optimizer,
            "n_shards": self._default_n_shards(body, model_id, min_participants),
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
            model_id = self._parse_model_id(body)
            previous = self._campaign_model(campaign_id)
            if previous and previous != model_id:
                raise DilocoError(409, "campaign already has rounds for a different model_id")
            hparams = self._round_hparams(body, model_id)
            inner_steps = hparams["inner_steps"]
            min_participants = hparams["min_participants"]
            outer_lr = hparams["outer_lr"]
            outer_momentum = hparams["outer_momentum"]
            max_delta_norm = hparams["max_delta_norm"]
            inner_lr = hparams["inner_lr"]
            optimizer = hparams["optimizer"]
            n_shards = hparams["n_shards"]
            ckpt = self._latest_checkpoint(campaign_id, model_id)
            claimed = str(body.get("base_checkpoint_sha256") or "").strip().lower()
            if claimed and claimed != ckpt["sha256"]:
                raise DilocoError(409, "base_checkpoint_sha256 does not match the current global checkpoint")
            now = time.time()
            theta_json = json.dumps(ckpt["theta"]) if not is_blob_model(model_id) else BLOB_PLACEHOLDER
            momentum_json = json.dumps(ckpt["momentum"]) if not is_blob_model(model_id) else BLOB_PLACEHOLDER
            theta_blob = self._write_f32_blob(ckpt["theta"]) if is_blob_model(model_id) else None
            momentum_blob = self._write_f32_blob(ckpt["momentum"]) if is_blob_model(model_id) else None
            cur = self.db.execute(
                "INSERT INTO diloco_rounds(campaign_id,round_index,model_id,inner_steps,min_participants,"
                "outer_lr,outer_momentum,max_delta_norm,inner_lr,optimizer,n_shards,base_checkpoint_sha256,"
                "status,theta_json,momentum_json,created_at,theta_blob_sha256,momentum_blob_sha256)"
                " VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    campaign_id, round_index, model_id, inner_steps, min_participants,
                    outer_lr, outer_momentum, max_delta_norm, inner_lr, optimizer, n_shards,
                    ckpt["sha256"], "OPEN", theta_json, momentum_json, now, theta_blob, momentum_blob,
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
            out = self._round_config(rnd)
            out.update({
                "worker_id": stored["worker_id"],
                "operator": stored["operator"],
                "shard_id": stored["shard_id"],
                "seed": stored["seed"],
                "seed_start": stored["seed_start"],
                "seed_end": stored["seed_end"],
                "n_shards": int(rnd["n_shards"]),
                "param_count": param_count_for(rnd["model_id"]),
            })
            if is_blob_model(rnd["model_id"]):
                payload, headers = self._checkpoint_blob(rnd)
                out["transport"] = "blob"
                out["checkpoint"] = {
                    "encoding": "f16-zlib",
                    "n": GPT_PARAM_COUNT,
                    "param_count": GPT_PARAM_COUNT,
                    "model_id": GPT_MODEL_ID,
                    "checkpoint_sha256": rnd["base_checkpoint_sha256"],
                    "payload_sha256": headers["X-Payload-Sha256"],
                    "nbytes": len(payload),
                    "url": f"/api/v1/diloco/rounds/{int(rnd['id'])}/checkpoint.bin",
                }
            else:
                theta = json.loads(rnd["theta_json"])
                out["checkpoint"] = compress_checkpoint(theta)
            return out

    def _round_theta(self, rnd):
        if is_blob_model(rnd["model_id"]):
            digest = self._row_get(rnd, "theta_blob_sha256")
            if not digest:
                raise DilocoError(500, "gpt checkpoint blob is missing")
            return self._read_f32_blob(digest, GPT_PARAM_COUNT)
        return json.loads(rnd["theta_json"])

    def _checkpoint_blob(self, rnd) -> Tuple[bytes, Dict[str, str]]:
        theta = self._round_theta(rnd)
        try:
            payload = compress_f16_zlib(theta, max_compressed_bytes=self.max_blob_bytes)
        except (DilocoBlobError, DilocoMathError) as exc:
            raise DilocoError(500, str(exc)) from exc
        sha = checkpoint_sha256_vec(theta) if is_blob_model(rnd["model_id"]) else checkpoint_sha256(theta)
        headers = {
            "X-Checkpoint-Sha256": sha,
            "X-Payload-Sha256": sha256_hex(payload),
            "X-Param-Count": str(param_count_for(rnd["model_id"])),
            "X-Model-Id": str(rnd["model_id"]),
        }
        return payload, headers

    def checkpoint_bin(self, round_id: int) -> Tuple[bytes, Dict[str, str]]:
        with self.lock:
            rnd = self._round(round_id)
            return self._checkpoint_blob(rnd)

    def submit_delta(self, round_id: int, body: Mapping[str, Any]) -> Dict[str, Any]:
        worker_id = str(body.get("worker_id") or "").strip()
        if not worker_id:
            raise DilocoError(400, "missing worker_id")
        operator = str(body.get("operator") or worker_id).strip() or worker_id
        with self.lock:
            rnd = self._round(round_id)
            if is_blob_model(rnd["model_id"]):
                raise DilocoError(400, "diloco-gpt-mini-v1 deltas must use POST .../delta.bin")
            return self._submit_json_delta(rnd, worker_id, operator, body)

    def _submit_json_delta(self, rnd, worker_id, operator, body):
        if rnd["status"] != "OPEN":
            raise DilocoError(409, "round is not open")
        part = self._require_participant(rnd, worker_id, operator)
        self._reject_duplicate(rnd, worker_id)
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
        return self._after_accept(rnd, worker_id)

    def submit_delta_bin(self, round_id: int, body: Mapping[str, Any], blob: bytes) -> Dict[str, Any]:
        worker_id = str(body.get("worker_id") or "").strip()
        if not worker_id:
            raise DilocoError(400, "missing worker_id")
        operator = str(body.get("operator") or worker_id).strip() or worker_id
        with self.lock:
            rnd = self._round(round_id)
            if not is_blob_model(rnd["model_id"]):
                raise DilocoError(400, "delta.bin is only valid for diloco-gpt-mini-v1")
            if rnd["status"] != "OPEN":
                raise DilocoError(409, "round is not open")
            self._require_participant(rnd, worker_id, operator)
            self._reject_duplicate(rnd, worker_id)
            if len(blob) > int(self.max_blob_bytes):
                raise DilocoError(413, "compressed payload exceeds size limit")
            claimed = str(body.get("delta_sha256") or "").strip().lower()
            actual_sha = sha256_hex(blob)
            if not claimed or claimed != actual_sha:
                raise DilocoError(400, "payload_sha256 mismatch")
            try:
                validate_sha256_hex(claimed)
            except DilocoBlobError as exc:
                raise DilocoError(400, str(exc)) from exc
            steps = _positive_int(body.get("steps_completed"), "steps_completed")
            if steps != int(rnd["inner_steps"]):
                raise DilocoError(400, f"steps_completed {steps} != inner_steps {rnd['inner_steps']}")
            local_val_loss = _finite_float(body.get("local_val_loss"), "local_val_loss")
            try:
                delta = decompress_delta_zlib(
                    blob, expected_n=GPT_PARAM_COUNT, max_compressed_bytes=self.max_blob_bytes
                )
            except (DilocoBlobError, DilocoMathError) as exc:
                raise DilocoError(400, str(exc)) from exc
            if len(delta) != GPT_PARAM_COUNT:
                raise DilocoError(400, "payload n does not match the round model")
            telemetry = self._telemetry(body)
            if not all_finite_vec(delta):
                self._store_blob_delta(
                    rnd, worker_id, operator, actual_sha, blob, delta, steps, local_val_loss,
                    0.0, "REJECTED", "delta contains NaN or Inf", telemetry,
                )
                self.db.commit()
                raise DilocoError(400, "delta contains NaN or Inf")
            actual_norm = l2_norm_vec(delta)
            claimed_norm = body.get("delta_l2_norm")
            if claimed_norm is not None:
                claimed_norm = _finite_float(claimed_norm, "delta_l2_norm")
                if abs(actual_norm - claimed_norm) > 1e-3 * max(1.0, actual_norm):
                    self._store_blob_delta(
                        rnd, worker_id, operator, actual_sha, blob, delta, steps, local_val_loss,
                        actual_norm, "REJECTED", "delta_l2_norm mismatch", telemetry,
                    )
                    self.db.commit()
                    raise DilocoError(400, "delta_l2_norm mismatch")
            if actual_norm > float(rnd["max_delta_norm"]):
                self._store_blob_delta(
                    rnd, worker_id, operator, actual_sha, blob, delta, steps, local_val_loss,
                    actual_norm, "REJECTED", "delta_l2_norm exceeds max_delta_norm", telemetry,
                )
                self.db.commit()
                raise DilocoError(400, "delta_l2_norm exceeds max_delta_norm")
            self._store_blob_delta(
                rnd, worker_id, operator, actual_sha, blob, delta, steps, local_val_loss,
                actual_norm, "ACCEPTED", "accepted", telemetry,
            )
            return self._after_accept(rnd, worker_id)

    def _require_participant(self, rnd, worker_id, operator):
        part = self.db.execute(
            "SELECT * FROM diloco_participants WHERE round_id=? AND worker_id=?",
            (rnd["id"], worker_id),
        ).fetchone()
        if not part:
            raise DilocoError(409, "worker has not joined this round")
        if part["operator"] and part["operator"] != operator:
            raise DilocoError(403, "operator does not match the joined participant")
        return part

    def _reject_duplicate(self, rnd, worker_id) -> None:
        dup = self.db.execute(
            "SELECT id, status FROM diloco_deltas WHERE round_id=? AND worker_id=?",
            (rnd["id"], worker_id),
        ).fetchone()
        if dup:
            raise DilocoError(409, "delta already submitted for this worker and round")

    def _telemetry(self, body: Mapping[str, Any]) -> Dict[str, Any]:
        device = str(body.get("device") or "").strip() or None
        gpu_name = str(body.get("gpu_name") or "").strip() or None
        peak = body.get("peak_vram_mb")
        tps = body.get("tokens_per_sec")
        return {
            "device": device,
            "gpu_name": gpu_name,
            "peak_vram_mb": None if peak in (None, "") else _finite_float(peak, "peak_vram_mb"),
            "tokens_per_sec": None if tps in (None, "") else _finite_float(tps, "tokens_per_sec"),
        }

    def _after_accept(self, rnd, worker_id) -> Dict[str, Any]:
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

    def _store_blob_delta(
        self, rnd, worker_id, operator, sha, blob, delta, steps, local_val_loss, norm, status, reason, telemetry
    ):
        digest = self.blobs.write(blob)
        if digest != sha:
            raise DilocoError(400, "payload_sha256 mismatch")
        self.db.execute(
            "INSERT INTO diloco_deltas(round_id,worker_id,operator,payload_sha256,delta_json,steps_completed,"
            "local_val_loss,delta_l2_norm,status,reason,created_at,delta_blob_sha256,device,gpu_name,"
            "peak_vram_mb,tokens_per_sec) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (
                rnd["id"], worker_id, operator, sha, "[]", int(steps),
                float(local_val_loss), float(norm), status, reason, time.time(), digest,
                telemetry.get("device"), telemetry.get("gpu_name"),
                telemetry.get("peak_vram_mb"), telemetry.get("tokens_per_sec"),
            ),
        )

    def _accepted_count(self, round_id: int) -> int:
        row = self.db.execute(
            "SELECT COUNT(*) AS n FROM diloco_deltas WHERE round_id=? AND status='ACCEPTED'",
            (int(round_id),),
        ).fetchone()
        return int(row["n"])

    def _load_accepted_deltas(self, rnd) -> List[Any]:
        rows = self.db.execute(
            "SELECT * FROM diloco_deltas WHERE round_id=? AND status='ACCEPTED' ORDER BY id ASC",
            (rnd["id"],),
        ).fetchall()
        clipped = []
        blob_model = is_blob_model(rnd["model_id"])
        for row in rows:
            if blob_model:
                digest = self._row_get(row, "delta_blob_sha256") or row["payload_sha256"]
                raw = self.blobs.read(digest)
                delta = decompress_delta_zlib(
                    raw, expected_n=GPT_PARAM_COUNT, max_compressed_bytes=self.max_blob_bytes
                )
                clipped.append(clip_by_norm_vec(delta, float(rnd["max_delta_norm"])))
            else:
                delta = json.loads(row["delta_json"])
                clipped.append(clip_by_norm(delta, float(rnd["max_delta_norm"])))
        return rows, clipped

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
            try:
                rows, clipped = self._load_accepted_deltas(rnd)
                theta, momentum = self._round_theta_momentum(rnd)
                history = self._coordinator_eval_history(rnd["campaign_id"])
                loo_margin = noise_floor(history)
                base_val_loss = self._eval_exact_loss(rnd["model_id"], theta)
                verdicts = self._verify_round(
                    rnd, rows, clipped, theta, momentum, loo_margin, base_val_loss is not None
                )
                keep_idx, round_verdict = select_aggregation_indexes(
                    [item["verify_verdict"] for item in verdicts],
                    int(rnd["min_participants"]),
                    mode=verify_mode(),
                )
                kept_rows = [rows[i] for i in keep_idx]
                kept_clipped = [clipped[i] for i in keep_idx]
                applied = self._apply_outer_step(rnd, theta, momentum, kept_clipped)
                quality = self._score_round(rnd, applied, history, base_val_loss)
            except (DilocoMathError, DilocoBlobError) as exc:
                raise DilocoError(400, str(exc)) from exc
            now = time.time()
            self.db.execute(
                "UPDATE diloco_rounds SET status='COMPLETED', next_checkpoint_sha256=?, global_val_loss=?,"
                " theta_json=?, momentum_json=?, aggregated_at=?, theta_blob_sha256=?, momentum_blob_sha256=?,"
                " loss_source=?, base_val_loss=?, noise_floor=?, round_confidence=?, regression=?,"
                " verify_verdict=? WHERE id=?",
                (
                    applied["next_sha"], quality["global_val_loss"], applied["theta_json"],
                    applied["momentum_json"], now, applied["theta_blob"], applied["momentum_blob"],
                    quality["loss_source"], quality["base_val_loss"], quality["noise_floor"],
                    quality["round_confidence"], quality["regression"], round_verdict, rnd["id"],
                ),
            )
            credits = self._record_round_credits(rnd, rows, verdicts, quality["loss_source"])
            self.db.commit()
            public = self.round_public(rnd["id"], include_checkpoint=False)
            public["auto"] = bool(auto)
            public["credits"] = credits
            public["mean_delta_l2_norm"] = applied["mean_norm"]
            public["next_checkpoint"] = {
                "sha256": applied["next_sha"],
                "param_count": applied["param_count"],
                "model_id": rnd["model_id"],
                "global_val_loss": quality["global_val_loss"],
            }
            public["aggregated_participants"] = len(kept_rows)
            return public

    def _mean_local_loss(self, rows) -> float:
        total = sum(float(row["local_val_loss"]) for row in rows)
        return total / float(len(rows))

    def _round_theta_momentum(self, rnd):
        if is_blob_model(rnd["model_id"]):
            theta = self._round_theta(rnd)
            momentum = self._read_f32_blob(self._row_get(rnd, "momentum_blob_sha256"), GPT_PARAM_COUNT)
            return theta, momentum
        return json.loads(rnd["theta_json"]), json.loads(rnd["momentum_json"])

    def _eval_exact_loss(self, model_id: str, theta) -> Optional[float]:
        if is_blob_model(model_id):
            torch, _nn, _f = try_import_torch()
            if torch is None:
                return None
            try:
                return finite_or_none(try_evaluate_loss(theta))
            except (DilocoMathError, DilocoBlobError, RuntimeError, ValueError, TypeError):
                return None
        try:
            return finite_or_none(evaluate_loss(theta))
        except (DilocoMathError, RuntimeError, ValueError, TypeError):
            return None

    def _coordinator_eval_history(self, campaign_id: int) -> List[float]:
        rows = self.db.execute(
            "SELECT global_val_loss FROM diloco_rounds WHERE campaign_id=? AND status='COMPLETED' "
            "AND loss_source='coordinator_eval' AND global_val_loss IS NOT NULL "
            "ORDER BY round_index ASC, id ASC",
            (int(campaign_id),),
        ).fetchall()
        history = []
        for row in rows:
            value = finite_or_none(row["global_val_loss"])
            if value is not None:
                history.append(value)
        return history

    def _model_eval_fn(self, model_id: str):
        def _eval(params):
            return self._eval_exact_loss(model_id, params)
        return _eval

    def _verify_round(self, rnd, rows, clipped, theta, momentum, loo_margin, can_eval: bool):
        blob_model = is_blob_model(rnd["model_id"])
        eval_fn = None
        outer_step_fn = None
        mean_fn = None
        # Leave-one-out needs a Priority 3 noise margin; skip it until history exists.
        run_loo = bool(can_eval and loo_margin is not None)
        if run_loo and blob_model:
            torch, _nn, _f = try_import_torch()
            if torch is not None:
                eval_fn = self._model_eval_fn(rnd["model_id"])
                outer_step_fn = nesterov_outer_step_vec
                mean_fn = mean_vectors_vec
        elif run_loo:
            eval_fn = self._model_eval_fn(rnd["model_id"])
            outer_step_fn = nesterov_outer_step
            mean_fn = mean_vectors
        verdicts = verify_accepted_deltas(
            clipped,
            norms=[float(row["delta_l2_norm"]) for row in rows],
            payload_sha256s=[str(row["payload_sha256"] or "") for row in rows],
            theta=theta,
            momentum=momentum,
            outer_lr=float(rnd["outer_lr"]),
            outer_momentum=float(rnd["outer_momentum"]),
            eval_fn=eval_fn,
            outer_step_fn=outer_step_fn,
            mean_fn=mean_fn,
            loo_margin=float(loo_margin or 0.0),
        )
        for row, item in zip(rows, verdicts):
            self.db.execute(
                "UPDATE diloco_deltas SET peer_cosine=?, verify_flags=?, verify_verdict=? WHERE id=?",
                (item["peer_cosine"], dumps_flags(item["verify_flags"]), item["verify_verdict"], row["id"]),
            )
        return verdicts

    def _apply_outer_step(self, rnd, theta, momentum, clipped) -> Dict[str, Any]:
        if is_blob_model(rnd["model_id"]):
            averaged = mean_vectors_vec(clipped)
            new_theta, new_momentum = nesterov_outer_step_vec(
                theta, averaged, momentum,
                outer_lr=float(rnd["outer_lr"]),
                outer_momentum=float(rnd["outer_momentum"]),
            )
            return {
                "theta": theta,
                "new_theta": new_theta,
                "next_sha": checkpoint_sha256_vec(new_theta),
                "theta_json": BLOB_PLACEHOLDER,
                "momentum_json": BLOB_PLACEHOLDER,
                "theta_blob": self._write_f32_blob(new_theta),
                "momentum_blob": self._write_f32_blob(new_momentum),
                "mean_norm": l2_norm_vec(averaged),
                "param_count": GPT_PARAM_COUNT,
            }
        averaged = mean_vectors(clipped)
        new_theta, new_momentum = nesterov_outer_step(
            theta, averaged, momentum,
            outer_lr=float(rnd["outer_lr"]),
            outer_momentum=float(rnd["outer_momentum"]),
        )
        return {
            "theta": theta,
            "new_theta": new_theta,
            "next_sha": checkpoint_sha256(new_theta),
            "theta_json": json.dumps(new_theta),
            "momentum_json": json.dumps(new_momentum),
            "theta_blob": None,
            "momentum_blob": None,
            "mean_norm": l2_norm(averaged),
            "param_count": PARAM_COUNT,
        }

    def _score_round(self, rnd, applied, history: Sequence[float], base_val_loss) -> Dict[str, Any]:
        blob_model = is_blob_model(rnd["model_id"])
        exact_loss = self._eval_exact_loss(rnd["model_id"], applied["new_theta"])
        if blob_model:
            if exact_loss is None:
                loss_source = "unavailable"
                global_val_loss = None
            else:
                loss_source = "coordinator_eval"
                global_val_loss = exact_loss
        elif exact_loss is None:
            global_val_loss = self._mean_local_loss(
                self.db.execute(
                    "SELECT local_val_loss FROM diloco_deltas WHERE round_id=? AND status='ACCEPTED'",
                    (rnd["id"],),
                ).fetchall()
            )
            loss_source = "local_mean"
        else:
            loss_source = "coordinator_eval"
            global_val_loss = exact_loss
        scored_history = list(history)
        prev_exact = scored_history[-1] if scored_history else None
        floor = None
        confidence = None
        regression = 0
        if loss_source == "coordinator_eval" and global_val_loss is not None:
            scored_history.append(float(global_val_loss))
            floor = noise_floor(scored_history)
            confidence = round_confidence(scored_history, prev_exact, global_val_loss)
            regression = is_regression(prev_exact, global_val_loss, floor)
        return {
            "loss_source": loss_source,
            "base_val_loss": base_val_loss,
            "global_val_loss": global_val_loss,
            "noise_floor": floor,
            "round_confidence": confidence,
            "regression": regression,
        }

    def _record_round_credits(self, rnd, rows, verdicts, loss_source: str) -> List[Dict[str, Any]]:
        credits = []
        mode = verify_mode()
        blob_unavailable = is_blob_model(rnd["model_id"]) and loss_source == "unavailable"
        for row, item in zip(rows, verdicts):
            status = "VERIFIED"
            reason = f"diloco round {rnd['id']} accepted"
            if blob_unavailable:
                status = "PENDING"
                reason = "coordinator eval unavailable"
            elif mode == "enforce" and item["verify_verdict"] == VERDICT_SUSPECT:
                status = "PENDING"
                reason = flags_reason(item["verify_flags"]) or VERDICT_SUSPECT
            self.store._record_contribution(
                campaign_id=rnd["campaign_id"],
                job_id=rnd["id"],
                submission_id=row["id"],
                worker_id=row["worker_id"],
                kind="DILOCO",
                steps=rnd["inner_steps"],
                status=status,
                reason=reason,
            )
            credits.append({
                "worker_id": row["worker_id"],
                "credit_units": credit_units_for_steps(rnd["inner_steps"]),
                "kind": "DILOCO",
                "status": status,
            })
        return credits

    def _delta_public(self, row) -> Dict[str, Any]:
        item = {
            "worker_id": row["worker_id"],
            "operator": row["operator"],
            "payload_sha256": row["payload_sha256"],
            "steps_completed": row["steps_completed"],
            "local_val_loss": row["local_val_loss"],
            "delta_l2_norm": row["delta_l2_norm"],
            "status": row["status"],
            "reason": row["reason"],
            "created_at": row["created_at"],
            "peer_cosine": self._nullable(row, "peer_cosine"),
            "verify_flags": loads_flags(self._nullable(row, "verify_flags")),
            "verify_verdict": self._nullable(row, "verify_verdict"),
        }
        return item

    def _round_quality_public(self, rnd) -> Dict[str, Any]:
        regression = self._nullable(rnd, "regression")
        return {
            "loss_source": self._nullable(rnd, "loss_source"),
            "base_val_loss": self._nullable(rnd, "base_val_loss"),
            "noise_floor": self._nullable(rnd, "noise_floor"),
            "round_confidence": self._nullable(rnd, "round_confidence"),
            "regression": None if regression is None else int(regression),
            "verify_verdict": self._nullable(rnd, "verify_verdict"),
        }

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
                "SELECT * FROM diloco_deltas WHERE round_id=? ORDER BY id",
                (rnd["id"],),
            ).fetchall()
            out = self._round_config(rnd)
            count = param_count_for(rnd["model_id"])
            out.update({
                "next_checkpoint_sha256": rnd["next_checkpoint_sha256"],
                "global_val_loss": rnd["global_val_loss"],
                "created_at": rnd["created_at"],
                "aggregated_at": rnd["aggregated_at"],
                "participants": [_row(p) for p in parts],
                "participant_count": len(parts),
                "deltas": [self._delta_public(d) for d in deltas],
                "accepted_participants": sum(1 for d in deltas if d["status"] == "ACCEPTED"),
                "checkpoint": {
                    "base_checkpoint_sha256": rnd["base_checkpoint_sha256"],
                    "next_checkpoint_sha256": rnd["next_checkpoint_sha256"],
                    "param_count": count,
                    "model_id": rnd["model_id"],
                    "global_val_loss": rnd["global_val_loss"],
                },
            })
            out.update(self._round_quality_public(rnd))
            if include_checkpoint:
                if is_blob_model(rnd["model_id"]):
                    out["checkpoint_url"] = f"/api/v1/diloco/rounds/{int(rnd['id'])}/checkpoint.bin"
                else:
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
                item.update(self._round_quality_public(rnd))
                items.append(item)
                if rnd["global_val_loss"] is not None:
                    point = {
                        "round_id": rnd["id"],
                        "campaign_id": rnd["campaign_id"],
                        "round_index": rnd["round_index"],
                        "global_val_loss": rnd["global_val_loss"],
                    }
                    point.update(self._round_quality_public(rnd))
                    progression.append(point)
            active = [r for r in items if r["status"] == "OPEN"]
            return {
                "active_rounds": active,
                "recent_rounds": items,
                "global_val_loss_progression": list(reversed(progression)),
                "total_diloco_credits": int(credit_row["units"] or 0),
                "model_id": MODEL_ID,
                "model_ids": list(SUPPORTED_MODELS),
                "public_base_url": "https://scdo.com.au/autoresearch-pool",
            }
