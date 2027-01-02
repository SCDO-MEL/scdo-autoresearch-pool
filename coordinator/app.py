#!/usr/bin/env python3
"""SCDO x autoresearch MVP coordinator (stdlib only: http.server + sqlite3).

Endpoints
  POST /api/v1/campaigns
  POST /api/v1/jobs
  POST /api/v1/workers/register
  POST /api/v1/workers/lease
  POST /api/v1/jobs/{job_id}/result
  POST /api/v1/auth/challenge
  POST /api/v1/auth/enroll
  POST /api/v1/wallet/challenge
  POST /api/v1/wallet/register
  POST /api/v1/admin/tokens/revoke
  PUT  /api/v1/inference/devices/{device_id}
  POST /api/v1/inference/heartbeat
  POST /api/v1/inference/jobs
  POST /api/v1/inference/lease
  POST /api/v1/inference/complete
  GET  /api/v1/inference/account
  POST /api/v1/inference/disable
  POST /api/v1/inference/invoke
  POST /api/v1/federation/peers/register
  GET  /api/v1/federation/peers
  POST /api/v1/federation/gossip
  POST /api/v1/vouchers/submit
  GET  /api/v1/vouchers/balance
  POST /api/v1/vouchers/net-settlement
  GET  /api/v1/escrow/status
  POST /api/v1/vouchers/prepare-claim
  GET  /api/v1/inference/status
  GET  /v1/models
  POST /v1/chat/completions
  GET  /api/v1/pool
  GET  /api/v1/leaderboard/{campaign_id}
  GET  /api/v1/export/{campaign_id}
  GET  /api/v1/contributions/{campaign_id}
  GET  /api/v1/settlement/{campaign_id}
  GET  /api/v1/verifications/pending
  POST /api/v1/admin/diloco/rounds
  POST /api/v1/admin/diloco/rounds/{round_id}/aggregate
  GET  /api/v1/diloco/status
  GET  /api/v1/diloco/rounds/{round_id}
  POST /api/v1/diloco/rounds/{round_id}/join
  POST /api/v1/diloco/rounds/{round_id}/delta
  GET  /api/v1/diloco/rounds/{round_id}/checkpoint.bin
  POST /api/v1/diloco/rounds/{round_id}/delta.bin
  POST /api/v1/admin/eval/tasks
  GET  /api/v1/eval/tasks
  POST /api/v1/eval/submit
  GET  /api/v1/eval/status
  GET  /healthz
  GET  /dashboard
  GET  /

Verification policy (optimistic + random audit):
  * Every submitted TRAIN result is recorded as PENDING.
  * If its val_bpb beats the current SOTA (best VERIFIED val_bpb, or the campaign
    baseline if nothing is verified yet) OR a random draw hits audit_rate
    (default 0.10), a VERIFY job is enqueued with the exact same diff,
    diff_sha256, fixed_steps, seed and dataset_hash.
  * A VERIFY job is never leased to the worker that produced the original result,
    and never to a worker with the same operator tag (anti-collusion).
  * If |verify_val_bpb - original_val_bpb| <= eps  -> VERIFIED, else MISMATCH.
  * Results that were neither SOTA nor audited are auto-ACCEPTED (they can never
    win a reward without being verified, see contract section in ARCHITECTURE.md).

Authentication (optional on loopback, required otherwise):
  COORD_ADMIN_TOKEN     Bearer / X-API-Key for campaign, job, and pending-verify APIs
  COORD_WORKER_TOKENS   JSON map of worker token -> {worker_id, operator}
  COORD_WALLET_ENROLLMENT  1/0; default on whenever coordinator auth is active
  COORD_MAX_BODY_BYTES  request body cap (default 1 MiB)
  COORD_MAX_DIFF_BYTES  candidate diff/payload cap (default 512 KiB)
  COORD_DILOCO_MAX_BLOB_BYTES  DiLoCo binary blob cap (default 32 MiB)
  DILOCO_VERIFY_MODE    shadow (default) or enforce coordinator witness checks
  DILOCO_MIN_PEER_COSINE  peer-cosine flag threshold (default 0.0)
  DILOCO_NORM_OUTLIER_RATIO  norm outlier multiple of median (default 5.0)
  DILOCO_REGRESSION_ABS  extra absolute regression margin (default 0.0)
  EVAL_BOUNTY_MODE      shadow (default) or enforce eval-bounty credits
"""
import argparse
import hashlib
import json
import logging
import os
import random
import sqlite3
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

from auth import (
    AuthConfig,
    AuthError,
    assert_bind_allowed,
    check_content_length,
    is_loopback_host,
)
from dashboard import DASHBOARD_CSP, DASHBOARD_HTML
from diloco import DILOCO_SCHEMA, DilocoEngine, DilocoError
from enroll import ENROLL_SCHEMA, EnrollError, EnrollmentService
from eval_bounty import EVAL_BOUNTY_SCHEMA, EvalBountyEngine, EvalBountyError
from escrow_settle import EscrowError, EscrowStatusCache
from federation import FEDERATION_SCHEMA, FederationEngine, FederationError, start_federation_bootstrap
from server import route_v2
from inference import (
    INFERENCE_SCHEMA,
    InferenceEngine,
    InferenceError,
    default_model_whitelist,
)
from openai_gateway import route_openai
from vouchers import VOUCHER_SCHEMA, VoucherEngine, VoucherError
from isolation import IsolationError, validate_track_config
from wallet_reg import WALLET_SCHEMA, WalletRegError, WalletRegistrationService
from pool import (
    POOL_SCHEMA,
    PoolError,
    contribution_public,
    credit_units_for_steps,
    parse_payout_address,
    parse_tracks,
    parse_vram_gb,
    settlement_report,
    summarize_contributions,
    worker_public,
)

LOG = logging.getLogger("scdo.coordinator")

DEFAULT_AUDIT_RATE = 0.10
DEFAULT_EPS = 0.002          # cross-GPU nondeterminism tolerance for val_bpb
DEFAULT_LEASE_SECONDS = 3600

ALLOWED_TRACKS = ("autoresearch", "autoresearch-mlx", "kernelbench", "openevolve")
ALLOWED_DIRECTIONS = ("minimize", "maximize")
TRACK_METRIC_DEFAULTS = {
    "autoresearch": ("val_bpb", "minimize"),
    "autoresearch-mlx": ("val_bpb", "minimize"),
    "kernelbench": ("speedup", "maximize"),
    "openevolve": ("score", "maximize"),
}


def is_better(a, b, direction):
    """Return True if metric value a beats b under the campaign direction."""
    if b is None:
        return True
    if direction == "maximize":
        return a > b
    return a < b


def parse_track_config(raw):
    if raw is None or raw == "":
        return {}
    if isinstance(raw, dict):
        return raw
    return json.loads(raw)


def parse_receipt_json(raw):
    if not raw:
        return {}
    if isinstance(raw, dict):
        return raw
    try:
        parsed = json.loads(raw)
    except (TypeError, json.JSONDecodeError):
        return {}
    return parsed if isinstance(parsed, dict) else {}


def public_verdict(status):
    if status == "VERIFIED":
        return "VERIFIED"
    if status == "MISMATCH":
        return "MISMATCH"
    return "PENDING"


def provenance_from_receipts(train_raw, verify_raw=None):
    """Public provenance fields extracted from stored TRAIN/VERIFY receipts."""
    train = parse_receipt_json(train_raw)
    verify = parse_receipt_json(verify_raw)
    dry_run = bool(train.get("dry_run") or verify.get("dry_run"))
    hardware = train.get("hardware_verified")
    if hardware is None:
        hardware = verify.get("hardware_verified")
    if dry_run:
        hardware = False
    train_node = train.get("train_node_id") or train.get("node_id")
    verify_node = verify.get("node_id") or verify.get("verify_node_id") or train.get("verify_node_id")
    independent = verify.get("independent_host")
    if independent is None:
        independent = train.get("independent_host")
    return {
        "backend": train.get("backend") or verify.get("backend"),
        "nosana_job_id": train.get("nosana_job_id"),
        "verify_nosana_job_id": verify.get("nosana_job_id"),
        "train_node_id": train_node,
        "verify_node_id": verify_node,
        "independent_host": independent,
        "hardware_verified": bool(hardware) if hardware is not None else False,
        "dry_run": dry_run,
        "definition_sha256": train.get("definition_sha256") or verify.get("definition_sha256"),
    }


def campaign_public(row):
    d = {k: row[k] for k in row.keys()}
    d["track_config"] = parse_track_config(d.get("track_config"))
    # Alias for clients that prefer metric_* names
    d["metric_value_baseline"] = d.get("baseline_val_bpb")
    d["metric_value_target"] = d.get("target_val_bpb")
    return d

SCHEMA = """
CREATE TABLE IF NOT EXISTS campaigns (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  name TEXT NOT NULL,
  baseline_hash TEXT,
  baseline_val_bpb REAL,
  target_val_bpb REAL,
  fixed_steps INTEGER NOT NULL,
  seed INTEGER NOT NULL,
  dataset_hash TEXT NOT NULL,
  audit_rate REAL NOT NULL,
  eps REAL NOT NULL,
  created_at REAL NOT NULL,
  track TEXT NOT NULL DEFAULT 'autoresearch',
  metric_name TEXT NOT NULL DEFAULT 'val_bpb',
  metric_direction TEXT NOT NULL DEFAULT 'minimize',
  track_config TEXT NOT NULL DEFAULT '{}'
);
CREATE TABLE IF NOT EXISTS workers (
  worker_id TEXT PRIMARY KEY,
  operator TEXT,
  gpu_name TEXT,
  last_seen REAL,
  vram_gb REAL,
  tracks TEXT,
  payout_address TEXT,
  registered_at REAL
);
CREATE TABLE IF NOT EXISTS jobs (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  campaign_id INTEGER NOT NULL,
  kind TEXT NOT NULL,                 -- TRAIN | VERIFY
  diff TEXT NOT NULL,
  diff_sha256 TEXT NOT NULL,
  fixed_steps INTEGER NOT NULL,
  seed INTEGER NOT NULL,
  dataset_hash TEXT NOT NULL,
  status TEXT NOT NULL,               -- QUEUED | LEASED | DONE | FAILED
  submitter TEXT,
  leased_by TEXT,
  lease_expires REAL,
  verify_of INTEGER,                  -- submission id being verified
  created_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS submissions (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  job_id INTEGER NOT NULL,
  campaign_id INTEGER NOT NULL,
  worker_id TEXT NOT NULL,
  val_bpb REAL NOT NULL,
  steps_completed INTEGER,
  diff_sha256 TEXT NOT NULL,
  receipt_json TEXT NOT NULL,
  receipt_sha256 TEXT NOT NULL,
  status TEXT NOT NULL,               -- PENDING | VERIFYING | VERIFIED | ACCEPTED | MISMATCH | INVALID
  verify_reason TEXT,
  verify_job_id INTEGER,
  verify_val_bpb REAL,
  verify_worker_id TEXT,
  created_at REAL NOT NULL
);
""" + POOL_SCHEMA + ENROLL_SCHEMA + WALLET_SCHEMA + DILOCO_SCHEMA + EVAL_BOUNTY_SCHEMA + INFERENCE_SCHEMA + FEDERATION_SCHEMA + VOUCHER_SCHEMA


def sha256_text(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


class ApiError(Exception):
    def __init__(self, code, msg):
        super().__init__(msg)
        self.code, self.msg = code, msg


class Store:
    def __init__(self, path=":memory:", rng=None):
        self.path = path
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.db.executescript(SCHEMA)
        self._migrate()
        self.lock = threading.RLock()
        self.rng = rng or random.SystemRandom()
        self.max_diff_bytes = 512 * 1024
        self.enrollment = EnrollmentService(self)
        self.wallet_reg = WalletRegistrationService(
            self, coord_url=os.environ.get("COORD_PUBLIC_URL") or None
        )
        self.diloco = DilocoEngine(self)
        self.eval_bounty = EvalBountyEngine(self)
        self.inference = InferenceEngine(
            self,
            model_whitelist=default_model_whitelist(os.environ.get("COORD_INFERENCE_MODELS")),
        )
        self.federation = FederationEngine(self)
        chain_raw = (os.environ.get("COORD_CHAIN_ID") or "5680").strip()
        try:
            chain_id = int(chain_raw)
        except ValueError:
            chain_id = 5680
        self.vouchers = VoucherEngine(
            self,
            chain_id=chain_id,
            escrow_contract=os.environ.get("COORD_ESCROW_CONTRACT") or None,
        )
        self.escrow_status = EscrowStatusCache()

    def lookup_worker_token(self, token):
        """Return identity for an enrolled or wallet-registered worker token."""
        ident = self.enrollment.lookup_token(token)
        if ident:
            return ident
        return self.wallet_reg.lookup_token(token)

    def close(self):
        """Close the SQLite connection (needed on Windows before deleting the DB file)."""
        with self.lock:
            self.db.close()

    def _migrate(self):
        """Add multi-track columns to existing Melbourne DBs without downtime."""
        cols = {r[1] for r in self.db.execute("PRAGMA table_info(campaigns)").fetchall()}
        alters = []
        if "track" not in cols:
            alters.append("ALTER TABLE campaigns ADD COLUMN track TEXT NOT NULL DEFAULT 'autoresearch'")
        if "metric_name" not in cols:
            alters.append("ALTER TABLE campaigns ADD COLUMN metric_name TEXT NOT NULL DEFAULT 'val_bpb'")
        if "metric_direction" not in cols:
            alters.append(
                "ALTER TABLE campaigns ADD COLUMN metric_direction TEXT NOT NULL DEFAULT 'minimize'"
            )
        if "track_config" not in cols:
            alters.append("ALTER TABLE campaigns ADD COLUMN track_config TEXT NOT NULL DEFAULT '{}'")
        for sql in alters:
            self.db.execute(sql)
        sub_cols = {r[1] for r in self.db.execute("PRAGMA table_info(submissions)").fetchall()}
        if "verify_receipt_json" not in sub_cols:
            self.db.execute("ALTER TABLE submissions ADD COLUMN verify_receipt_json TEXT")
            alters.append("verify_receipt_json")
        worker_cols = {r[1] for r in self.db.execute("PRAGMA table_info(workers)").fetchall()}
        worker_alters = []
        if "vram_gb" not in worker_cols:
            worker_alters.append("ALTER TABLE workers ADD COLUMN vram_gb REAL")
        if "tracks" not in worker_cols:
            worker_alters.append("ALTER TABLE workers ADD COLUMN tracks TEXT")
        if "payout_address" not in worker_cols:
            worker_alters.append("ALTER TABLE workers ADD COLUMN payout_address TEXT")
        if "registered_at" not in worker_cols:
            worker_alters.append("ALTER TABLE workers ADD COLUMN registered_at REAL")
        for sql in worker_alters:
            self.db.execute(sql)
            alters.append(sql)
        self.db.executescript(POOL_SCHEMA)
        self.db.executescript(ENROLL_SCHEMA)
        self.db.executescript(WALLET_SCHEMA)
        self.db.executescript(DILOCO_SCHEMA)
        self.db.executescript(EVAL_BOUNTY_SCHEMA)
        self.db.executescript(INFERENCE_SCHEMA)
        self.db.executescript(FEDERATION_SCHEMA)
        self.db.executescript(VOUCHER_SCHEMA)
        job_cols = {r[1] for r in self.db.execute("PRAGMA table_info(inference_jobs)").fetchall()}
        job_alters = []
        if "trace_id" not in job_cols:
            job_alters.append("ALTER TABLE inference_jobs ADD COLUMN trace_id TEXT")
        if "caller_wallet" not in job_cols:
            job_alters.append("ALTER TABLE inference_jobs ADD COLUMN caller_wallet TEXT")
        if "hop_count" not in job_cols:
            job_alters.append(
                "ALTER TABLE inference_jobs ADD COLUMN hop_count INTEGER NOT NULL DEFAULT 0"
            )
        if "routed_via" not in job_cols:
            job_alters.append("ALTER TABLE inference_jobs ADD COLUMN routed_via TEXT")
        for sql in job_alters:
            self.db.execute(sql)
            alters.append(sql)
        if alters:
            self.db.commit()

    # ---------- helpers ----------
    def _campaign(self, cid):
        row = self.db.execute("SELECT * FROM campaigns WHERE id=?", (cid,)).fetchone()
        if not row:
            raise ApiError(404, f"campaign {cid} not found")
        return row

    def current_sota(self, cid):
        c = self._campaign(cid)
        direction = c["metric_direction"] if "metric_direction" in c.keys() else "minimize"
        if direction == "maximize":
            sql = "SELECT MAX(val_bpb) AS v FROM submissions WHERE campaign_id=? AND status='VERIFIED'"
        else:
            sql = "SELECT MIN(val_bpb) AS v FROM submissions WHERE campaign_id=? AND status='VERIFIED'"
        row = self.db.execute(sql, (cid,)).fetchone()
        if row and row["v"] is not None:
            return row["v"]
        return c["baseline_val_bpb"]

    def _direction(self, c):
        return c["metric_direction"] if "metric_direction" in c.keys() else "minimize"

    def _enrich_job(self, j):
        """Attach campaign track metadata to a leased job payload."""
        c = self._campaign(j["campaign_id"])
        j["track"] = c["track"] if "track" in c.keys() else "autoresearch"
        j["metric_name"] = c["metric_name"] if "metric_name" in c.keys() else "val_bpb"
        j["metric_direction"] = self._direction(c)
        j["track_config"] = parse_track_config(c["track_config"] if "track_config" in c.keys() else "{}")
        # Keep baseline/target aliases for adapters
        j["baseline_val_bpb"] = c["baseline_val_bpb"]
        j["target_val_bpb"] = c["target_val_bpb"]
        return j

    @staticmethod
    def _d(row):
        return {k: row[k] for k in row.keys()} if row else None

    # ---------- API ----------
    def create_campaign(self, b):
        for k in ("name", "fixed_steps", "dataset_hash"):
            if k not in b:
                raise ApiError(400, f"missing field {k}")
        fixed_steps = int(b["fixed_steps"])
        if fixed_steps <= 0:
            raise ApiError(400, "fixed_steps must be > 0")
        audit = float(b.get("audit_rate", DEFAULT_AUDIT_RATE))
        if not 0.0 <= audit <= 1.0:
            raise ApiError(400, "audit_rate must be in [0,1]")
        track = b.get("track", "autoresearch") or "autoresearch"
        if track not in ALLOWED_TRACKS:
            raise ApiError(400, f"track must be one of {ALLOWED_TRACKS}")
        default_metric, default_dir = TRACK_METRIC_DEFAULTS[track]
        metric_name = b.get("metric_name") or default_metric
        metric_direction = b.get("metric_direction") or default_dir
        if metric_direction not in ALLOWED_DIRECTIONS:
            raise ApiError(400, f"metric_direction must be one of {ALLOWED_DIRECTIONS}")
        track_config = b.get("track_config") or {}
        if not isinstance(track_config, dict):
            raise ApiError(400, "track_config must be a JSON object")
        try:
            track_config = validate_track_config(track_config)
        except IsolationError as exc:
            raise ApiError(400, str(exc)) from exc
        # Accept metric_value aliases for baseline/target
        baseline = b.get("baseline_val_bpb", b.get("baseline_metric_value"))
        target = b.get("target_val_bpb", b.get("target_metric_value"))
        with self.lock:
            cur = self.db.execute(
                "INSERT INTO campaigns(name,baseline_hash,baseline_val_bpb,target_val_bpb,fixed_steps,seed,"
                "dataset_hash,audit_rate,eps,created_at,track,metric_name,metric_direction,track_config)"
                " VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (b["name"], b.get("baseline_hash"), baseline, target,
                 fixed_steps, int(b.get("seed", 42)), b["dataset_hash"], audit,
                 float(b.get("eps", DEFAULT_EPS)), time.time(),
                 track, metric_name, metric_direction, json.dumps(track_config)))
            self.db.commit()
            return campaign_public(self._campaign(cur.lastrowid))

    def create_job(self, b, max_diff_bytes=None):
        with self.lock:
            c = self._campaign(int(b.get("campaign_id", 0)))
            diff = b.get("diff", "")
            if not isinstance(diff, str):
                raise ApiError(400, "diff must be a unified-diff string ('' = unmodified baseline train.py)")
            limit = int(max_diff_bytes or getattr(self, "max_diff_bytes", 512 * 1024))
            if len(diff.encode("utf-8")) > limit:
                raise ApiError(413, "diff too large")
            cur = self.db.execute(
                "INSERT INTO jobs(campaign_id,kind,diff,diff_sha256,fixed_steps,seed,dataset_hash,status,submitter,created_at)"
                " VALUES(?,?,?,?,?,?,?,?,?,?)",
                (c["id"], "TRAIN", diff, sha256_text(diff), c["fixed_steps"], c["seed"],
                 c["dataset_hash"], "QUEUED", b.get("submitter"), time.time()))
            self.db.commit()
            return self._d(self.db.execute("SELECT * FROM jobs WHERE id=?", (cur.lastrowid,)).fetchone())

    def _requeue_expired(self):
        self.db.execute("UPDATE jobs SET status='QUEUED', leased_by=NULL, lease_expires=NULL "
                        "WHERE status='LEASED' AND lease_expires < ?", (time.time(),))

    def lease(self, b):
        wid = b.get("worker_id")
        if not wid:
            raise ApiError(400, "missing worker_id")
        operator = b.get("operator") or wid
        # Workers advertise supported tracks; default to classic autoresearch for back-compat.
        tracks = b.get("tracks")
        advertised = tracks is not None
        if tracks is None:
            tracks = ["autoresearch"]
        elif isinstance(tracks, str):
            tracks = [t.strip() for t in tracks.split(",") if t.strip()]
        elif not isinstance(tracks, list) or not tracks:
            raise ApiError(400, "tracks must be a non-empty list or comma-separated string")
        tracks = [str(t) for t in tracks]
        with self.lock:
            self._requeue_expired()
            if not advertised:
                registered = self.db.execute(
                    "SELECT tracks FROM workers WHERE worker_id=?", (wid,)
                ).fetchone()
                if registered and registered["tracks"]:
                    try:
                        tracks = parse_tracks(registered["tracks"], ALLOWED_TRACKS)
                    except PoolError:
                        tracks = ["autoresearch"]
            self._touch_worker(wid, operator, b)
            # VERIFY jobs first (settlement latency), then TRAIN. FIFO inside a kind.
            rows = self.db.execute(
                "SELECT * FROM jobs WHERE status='QUEUED' ORDER BY (kind='VERIFY') DESC, id ASC").fetchall()
            chosen = None
            for j in rows:
                if b.get("campaign_id") and j["campaign_id"] != int(b["campaign_id"]):
                    continue
                c = self._campaign(j["campaign_id"])
                camp_track = c["track"] if "track" in c.keys() else "autoresearch"
                if camp_track not in tracks:
                    continue  # worker cannot run this track
                if j["kind"] == "VERIFY":
                    orig = self.db.execute("SELECT worker_id FROM submissions WHERE id=?", (j["verify_of"],)).fetchone()
                    if orig:
                        ow = self.db.execute("SELECT operator FROM workers WHERE worker_id=?",
                                             (orig["worker_id"],)).fetchone()
                        orig_op = ow["operator"] if ow else orig["worker_id"]
                        if orig["worker_id"] == wid or orig_op == operator:
                            continue  # must be a DIFFERENT worker / operator
                chosen = j
                break
            if not chosen:
                self.db.commit()
                return {"job": None}
            exp = time.time() + float(b.get("lease_seconds", DEFAULT_LEASE_SECONDS))
            self.db.execute("UPDATE jobs SET status='LEASED', leased_by=?, lease_expires=? WHERE id=?",
                            (wid, exp, chosen["id"]))
            self.db.commit()
            j = self._d(self.db.execute("SELECT * FROM jobs WHERE id=?", (chosen["id"],)).fetchone())
            j["job_id"] = j["id"]
            j = self._enrich_job(j)
            return {"job": j}

    def submit_result(self, job_id, b):
        wid = b.get("worker_id")
        receipt = b.get("receipt") or {}
        with self.lock:
            j = self.db.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone()
            if not j:
                raise ApiError(404, f"job {job_id} not found")
            if j["status"] != "LEASED" or j["leased_by"] != wid:
                raise ApiError(409, "job is not leased by this worker")
            if b.get("status") == "failed" or receipt.get("status") == "failed":
                self.db.execute("UPDATE jobs SET status='FAILED' WHERE id=?", (job_id,))
                if j["kind"] == "VERIFY":
                    # verification run crashed: put the original back to PENDING and re-enqueue
                    self.db.execute("UPDATE submissions SET status='PENDING', verify_job_id=NULL WHERE id=?",
                                    (j["verify_of"],))
                    self._enqueue_verify(j, j["verify_of"], "retry_after_verify_failure")
                self.db.commit()
                return {"job_id": job_id, "status": "FAILED"}
            # Accept val_bpb (legacy) or metric_value (multi-track); store in val_bpb column.
            raw_metric = receipt.get("val_bpb", receipt.get("metric_value"))
            try:
                val = float(raw_metric)
            except (TypeError, ValueError):
                raise ApiError(400, "receipt.val_bpb or receipt.metric_value missing or not a number")
            # Keep both keys on the stored receipt for clients
            receipt = dict(receipt)
            receipt["val_bpb"] = val
            receipt["metric_value"] = val
            steps = receipt.get("steps_completed")
            self.db.execute("UPDATE jobs SET status='DONE' WHERE id=?", (job_id,))

            # integrity checks shared by TRAIN and VERIFY
            invalid = None
            if receipt.get("diff_sha256") and receipt["diff_sha256"] != j["diff_sha256"]:
                invalid = "diff_sha256 mismatch"
            elif steps is not None and int(steps) != int(j["fixed_steps"]):
                invalid = f"steps_completed {steps} != fixed_steps {j['fixed_steps']}"

            if j["kind"] == "VERIFY":
                return self._finish_verify(j, wid, val, invalid, receipt)

            rjson = json.dumps(receipt, sort_keys=True)
            cur = self.db.execute(
                "INSERT INTO submissions(job_id,campaign_id,worker_id,val_bpb,steps_completed,diff_sha256,"
                "receipt_json,receipt_sha256,status,created_at) VALUES(?,?,?,?,?,?,?,?,?,?)",
                (job_id, j["campaign_id"], wid, val, steps, j["diff_sha256"], rjson, sha256_text(rjson),
                 "INVALID" if invalid else "PENDING", time.time()))
            sid = cur.lastrowid
            out = {"submission_id": sid, "job_id": job_id, "val_bpb": val, "metric_value": val}
            if invalid:
                self.db.execute("UPDATE submissions SET verify_reason=? WHERE id=?", (invalid, sid))
                out["status"] = "INVALID"
                out["reason"] = invalid
                self.db.commit()
                return out

            credit_status = "PENDING"

            c = self._campaign(j["campaign_id"])
            sota = self.current_sota(c["id"])
            direction = self._direction(c)
            beats = is_better(val, sota, direction)
            # Optional target check (informational + forces verify when target newly met)
            target = c["target_val_bpb"]
            hits_target = False
            if target is not None:
                if direction == "maximize":
                    hits_target = val >= float(target)
                else:
                    hits_target = val <= float(target)
            audited = self.rng.random() < c["audit_rate"]
            if beats or audited or hits_target:
                if beats:
                    reason = "sota"
                elif hits_target:
                    reason = "target"
                else:
                    reason = "random_audit"
                vjid = self._enqueue_verify(j, sid, reason)
                out.update(status="VERIFYING", verify_job_id=vjid, verify_reason=reason)
                credit_status = "PENDING"
            else:
                self.db.execute("UPDATE submissions SET status='ACCEPTED', verify_reason='not_selected' WHERE id=?", (sid,))
                out.update(status="ACCEPTED")
                credit_status = "ACCEPTED"
            self._record_contribution(
                campaign_id=j["campaign_id"],
                job_id=job_id,
                submission_id=sid,
                worker_id=wid,
                kind="TRAIN",
                steps=j["fixed_steps"],
                status=credit_status,
                reason=out.get("verify_reason") or out["status"],
            )
            out["sota_before"] = sota
            out["metric_name"] = c["metric_name"] if "metric_name" in c.keys() else "val_bpb"
            out["metric_direction"] = direction
            out["metric_value"] = val
            out["track"] = c["track"] if "track" in c.keys() else "autoresearch"
            self.db.commit()
            return out

    def _enqueue_verify(self, train_job, sid, reason):
        cur = self.db.execute(
            "INSERT INTO jobs(campaign_id,kind,diff,diff_sha256,fixed_steps,seed,dataset_hash,status,verify_of,created_at)"
            " VALUES(?,?,?,?,?,?,?,?,?,?)",
            (train_job["campaign_id"], "VERIFY", train_job["diff"], train_job["diff_sha256"],
             train_job["fixed_steps"], train_job["seed"], train_job["dataset_hash"], "QUEUED", sid, time.time()))
        self.db.execute("UPDATE submissions SET status='VERIFYING', verify_job_id=?, verify_reason=? WHERE id=?",
                        (cur.lastrowid, reason, sid))
        return cur.lastrowid

    def _finish_verify(self, vj, wid, val, invalid, receipt=None):
        s = self.db.execute("SELECT * FROM submissions WHERE id=?", (vj["verify_of"],)).fetchone()
        c = self._campaign(vj["campaign_id"])
        if invalid:
            status = "MISMATCH"
            reason = "verify run invalid: " + invalid
        elif abs(val - s["val_bpb"]) <= c["eps"]:
            status, reason = "VERIFIED", f"|{val:.6f}-{s['val_bpb']:.6f}| <= eps {c['eps']}"
        else:
            status, reason = "MISMATCH", f"|{val:.6f}-{s['val_bpb']:.6f}| > eps {c['eps']}"
        verify_json = json.dumps(receipt, sort_keys=True) if isinstance(receipt, dict) else None
        self.db.execute(
            "UPDATE submissions SET status=?, verify_val_bpb=?, verify_worker_id=?, verify_reason=?, "
            "verify_receipt_json=? WHERE id=?",
            (status, val, wid, reason, verify_json, s["id"]),
        )
        if invalid:
            # Verifier produced an invalid receipt: no compute credit.
            pass
        else:
            self._record_contribution(
                campaign_id=vj["campaign_id"],
                job_id=vj["id"],
                submission_id=s["id"],
                worker_id=wid,
                kind="VERIFY",
                steps=vj["fixed_steps"],
                status="CREDITED",
                reason=status,
            )
        if status == "VERIFIED":
            self._set_train_contribution_status(s["id"], "VERIFIED", "independent verify agreed")
        elif status == "MISMATCH":
            self._set_train_contribution_status(s["id"], "VOID", "independent verify disagreed")
        self.db.commit()
        return {"submission_id": s["id"], "verify_job_id": vj["id"], "status": status,
                "original_val_bpb": s["val_bpb"], "verify_val_bpb": val,
                "original_metric_value": s["val_bpb"], "verify_metric_value": val,
                "reason": reason}

    def leaderboard(self, cid):
        with self.lock:
            c = self._campaign(cid)
            direction = self._direction(c)
            if direction == "maximize":
                sql = (
                    "SELECT id AS submission_id, job_id, worker_id, val_bpb, diff_sha256, status, verify_reason, "
                    "receipt_json, verify_receipt_json, verify_worker_id "
                    "FROM submissions WHERE campaign_id=? AND status IN ('VERIFIED','ACCEPTED','VERIFYING') "
                    "ORDER BY (status='VERIFIED') DESC, val_bpb DESC, id ASC"
                )
            else:
                sql = (
                    "SELECT id AS submission_id, job_id, worker_id, val_bpb, diff_sha256, status, verify_reason, "
                    "receipt_json, verify_receipt_json, verify_worker_id "
                    "FROM submissions WHERE campaign_id=? AND status IN ('VERIFIED','ACCEPTED','VERIFYING') "
                    "ORDER BY (status='VERIFIED') DESC, val_bpb ASC, id ASC"
                )
            rows = self.db.execute(sql, (cid,)).fetchall()
            entries = []
            track = c["track"] if "track" in c.keys() else "autoresearch"
            for r in rows:
                e = self._d(r)
                e["metric_value"] = e["val_bpb"]
                e["metric_name"] = c["metric_name"] if "metric_name" in c.keys() else "val_bpb"
                e["track"] = track
                e.update(provenance_from_receipts(e.pop("receipt_json", None), e.pop("verify_receipt_json", None)))
                e["verdict"] = public_verdict(e.get("status"))
                entries.append(e)
            camp = campaign_public(c)
            sota = self.current_sota(cid)
            return {
                "campaign": camp,
                "sota_verified_val_bpb": sota,
                "sota_verified_metric_value": sota,
                "metric_name": camp.get("metric_name", "val_bpb"),
                "metric_direction": direction,
                "track": camp.get("track", "autoresearch"),
                "entries": entries,
            }

    def export_campaign(self, cid):
        """All submissions for public transparency export, including MISMATCH/PENDING."""
        with self.lock:
            c = self._campaign(cid)
            direction = self._direction(c)
            track = c["track"] if "track" in c.keys() else "autoresearch"
            rows = self.db.execute(
                "SELECT id AS submission_id, job_id, worker_id, val_bpb, diff_sha256, status, verify_reason, "
                "receipt_json, verify_receipt_json, verify_worker_id, verify_val_bpb "
                "FROM submissions WHERE campaign_id=? ORDER BY id ASC",
                (cid,),
            ).fetchall()
            entries = []
            for r in rows:
                e = self._d(r)
                e["metric_value"] = e["val_bpb"]
                e["metric_name"] = c["metric_name"] if "metric_name" in c.keys() else "val_bpb"
                e["track"] = track
                e.update(provenance_from_receipts(e.pop("receipt_json", None), e.pop("verify_receipt_json", None)))
                e["verdict"] = public_verdict(e.get("status"))
                entries.append(e)
            camp = campaign_public(c)
            return {
                "campaign": camp,
                "sota_verified_val_bpb": self.current_sota(cid),
                "sota_verified_metric_value": self.current_sota(cid),
                "metric_name": camp.get("metric_name", "val_bpb"),
                "metric_direction": direction,
                "track": camp.get("track", "autoresearch"),
                "entries": entries,
            }

    def _touch_worker(self, wid, operator, body):
        """Insert or refresh a worker row without wiping registered capacity fields."""
        now = time.time()
        gpu_name = body.get("gpu_name")
        self.db.execute(
            "INSERT INTO workers(worker_id,operator,gpu_name,last_seen) VALUES(?,?,?,?) "
            "ON CONFLICT(worker_id) DO UPDATE SET operator=excluded.operator, "
            "gpu_name=COALESCE(excluded.gpu_name, workers.gpu_name), last_seen=excluded.last_seen",
            (wid, operator, gpu_name, now),
        )

    def _worker_operator(self, worker_id):
        row = self.db.execute("SELECT operator FROM workers WHERE worker_id=?", (worker_id,)).fetchone()
        if row and row["operator"]:
            return row["operator"]
        return worker_id

    def _record_contribution(self, *, campaign_id, job_id, submission_id, worker_id, kind, steps, status, reason):
        units = credit_units_for_steps(steps)
        self.db.execute(
            "INSERT INTO contributions(campaign_id,job_id,submission_id,worker_id,operator,kind,steps,"
            "credit_units,status,reason,created_at) VALUES(?,?,?,?,?,?,?,?,?,?,?)",
            (campaign_id, job_id, submission_id, worker_id, self._worker_operator(worker_id), kind,
             int(steps), units, status, reason, time.time()),
        )

    def _set_train_contribution_status(self, submission_id, status, reason):
        self.db.execute(
            "UPDATE contributions SET status=?, reason=? WHERE submission_id=? AND kind='TRAIN'",
            (status, reason, submission_id),
        )

    def register_worker(self, b):
        wid = b.get("worker_id")
        if not wid:
            raise ApiError(400, "missing worker_id")
        operator = b.get("operator") or wid
        try:
            tracks = parse_tracks(b.get("tracks"), ALLOWED_TRACKS)
            vram = parse_vram_gb(b.get("vram_gb"))
            payout = parse_payout_address(b.get("payout_address"))
        except PoolError as exc:
            raise ApiError(exc.code, exc.msg) from exc
        gpu_name = b.get("gpu_name")
        if gpu_name is not None:
            gpu_name = str(gpu_name).strip() or None
        now = time.time()
        with self.lock:
            existing = self.db.execute("SELECT registered_at FROM workers WHERE worker_id=?", (wid,)).fetchone()
            registered_at = existing["registered_at"] if existing and existing["registered_at"] else now
            self.db.execute(
                "INSERT INTO workers(worker_id,operator,gpu_name,last_seen,vram_gb,tracks,payout_address,registered_at) "
                "VALUES(?,?,?,?,?,?,?,?) "
                "ON CONFLICT(worker_id) DO UPDATE SET operator=excluded.operator, "
                "gpu_name=COALESCE(excluded.gpu_name, workers.gpu_name), last_seen=excluded.last_seen, "
                "vram_gb=COALESCE(excluded.vram_gb, workers.vram_gb), tracks=excluded.tracks, "
                "payout_address=COALESCE(excluded.payout_address, workers.payout_address), "
                "registered_at=COALESCE(workers.registered_at, excluded.registered_at)",
                (wid, operator, gpu_name, now, vram, json.dumps(tracks), payout, registered_at),
            )
            self.db.commit()
            row = self.db.execute("SELECT * FROM workers WHERE worker_id=?", (wid,)).fetchone()
            return worker_public(row)

    def pool_status(self, campaign_id=None):
        with self.lock:
            workers = self.db.execute("SELECT * FROM workers ORDER BY worker_id").fetchall()
            if campaign_id is None:
                contrib_rows = self.db.execute("SELECT * FROM contributions").fetchall()
            else:
                self._campaign(int(campaign_id))
                contrib_rows = self.db.execute(
                    "SELECT * FROM contributions WHERE campaign_id=?", (int(campaign_id),)
                ).fetchall()
            summary = summarize_contributions(contrib_rows)
            credits_by_worker = {e["worker_id"]: e for e in summary["workers"]}
            members = []
            for row in workers:
                credits = credits_by_worker.get(row["worker_id"], {
                    "credited_units": 0, "void_units": 0, "pending_units": 0,
                    "train_jobs": 0, "verify_jobs": 0,
                })
                members.append(worker_public(row, {
                    "credited_units": credits["credited_units"],
                    "void_units": credits["void_units"],
                    "pending_units": credits["pending_units"],
                    "train_jobs": credits["train_jobs"],
                    "verify_jobs": credits["verify_jobs"],
                }))
            return {
                "campaign_id": int(campaign_id) if campaign_id is not None else None,
                "workers": members,
                "contributions": summary,
                "fairness": {
                    "budget": "fixed_steps",
                    "credit_unit": "one credit per completed step",
                },
            }

    def contributions(self, cid):
        with self.lock:
            self._campaign(cid)
            rows = self.db.execute(
                "SELECT * FROM contributions WHERE campaign_id=? ORDER BY id ASC", (cid,)
            ).fetchall()
            entries = [contribution_public(r) for r in rows]
            payouts = {
                row["worker_id"]: row["payout_address"] if "payout_address" in row.keys() else None
                for row in self.db.execute("SELECT worker_id, payout_address FROM workers").fetchall()
            }
            for entry in entries:
                entry["payout_address"] = payouts.get(entry["worker_id"])
            summary = summarize_contributions(rows)
            for worker in summary["workers"]:
                worker["payout_address"] = payouts.get(worker["worker_id"])
            return {
                "campaign_id": cid,
                "entries": entries,
                "summary": summary,
            }

    def settlement(self, cid):
        with self.lock:
            c = campaign_public(self._campaign(cid))
            sub_rows = self.db.execute(
                "SELECT id AS submission_id, job_id, worker_id, val_bpb, diff_sha256, receipt_sha256, "
                "status, verify_worker_id FROM submissions WHERE campaign_id=? ORDER BY id ASC",
                (cid,),
            ).fetchall()
            contrib_rows = self.db.execute(
                "SELECT * FROM contributions WHERE campaign_id=? ORDER BY id ASC", (cid,)
            ).fetchall()
            worker_rows = self.db.execute("SELECT * FROM workers").fetchall()
            workers = {r["worker_id"]: worker_public(r) for r in worker_rows}
            return settlement_report(
                campaign=c,
                submissions=[self._d(r) for r in sub_rows],
                contributions=contrib_rows,
                workers=workers,
            )

    def pending_verifications(self):
        with self.lock:
            self._requeue_expired()
            self.db.commit()
            rows = self.db.execute(
                "SELECT j.id AS verify_job_id, j.status AS job_status, j.leased_by, j.campaign_id, j.verify_of AS submission_id,"
                " s.worker_id AS original_worker, s.val_bpb AS claimed_val_bpb, s.verify_reason, j.diff_sha256, j.fixed_steps,"
                " j.seed, j.dataset_hash FROM jobs j JOIN submissions s ON s.id=j.verify_of "
                "WHERE j.kind='VERIFY' AND j.status IN ('QUEUED','LEASED') ORDER BY j.id").fetchall()
            return {"pending": [self._d(r) for r in rows]}


def make_handler(store: Store, auth: AuthConfig):
    class H(BaseHTTPRequestHandler):
        server_version = "SCDOAutoresearchCoordinator/0.1"

        def log_message(self, fmt, *args):
            if os.environ.get("COORD_VERBOSE"):
                super().log_message(fmt, *args)

        def _write(self, code, data, content_type, csp, extra_headers=None):
            self.send_response(code)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Content-Security-Policy", csp)
            self.send_header("X-Frame-Options", "DENY")
            for key, value in (extra_headers or {}).items():
                self.send_header(key, str(value))
            self.end_headers()
            self.wfile.write(data)
            return True

        def _json_bytes(self, obj, *, indent=2):
            encoded = json.dumps(obj, indent=indent, ensure_ascii=True, default=str)
            # Keep JSON responses from being interpreted as HTML if a client ignores Content-Type.
            encoded = encoded.replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")
            return encoded.encode("utf-8")

        def _send(self, code, obj):
            # JSON-only responses: never reflect request bytes as HTML.
            return self._write(
                code, self._json_bytes(obj), "application/json; charset=utf-8",
                "default-src 'none'; frame-ancestors 'none'",
            )

        def _send_html(self, code, html, csp):
            return self._write(
                code, html.encode("utf-8"), "text/html; charset=utf-8", csp,
                extra_headers={"Cache-Control": "no-store"},
            )

        def _send_bytes(self, code, data, headers):
            return self._write(
                code, data, "application/octet-stream",
                "default-src 'none'; frame-ancestors 'none'",
                extra_headers=headers,
            )

        def _send_event_stream(self, data):
            payload = data if isinstance(data, (bytes, bytearray)) else str(data).encode("utf-8")
            text = payload.decode("utf-8")
            text = text.replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")
            return self._write(
                200,
                text.encode("utf-8"),
                "text/event-stream; charset=utf-8",
                "default-src 'none'; frame-ancestors 'none'",
                extra_headers={
                    "Cache-Control": "no-cache",
                    "X-Accel-Buffering": "no",
                },
            )

        def _query(self):
            return parse_qs(urlparse(self.path).query)

        def _header_or_query(self, header, query_key):
            raw = self.headers.get(header)
            if raw not in (None, ""):
                return raw
            values = self._query().get(query_key) or []
            return values[0] if values else None

        def _blob_body(self):
            try:
                n = check_content_length(self.headers, store.diloco.max_blob_bytes)
            except AuthError as exc:
                if exc.code == 413:
                    self.close_connection = True
                raise ApiError(exc.code, exc.msg) from exc
            raw = self.rfile.read(n) if n else b""
            if len(raw) > store.diloco.max_blob_bytes:
                self.close_connection = True
                raise ApiError(413, "request body too large")
            return raw

        def _route_wallet(self, method, rest):
            if method != "POST" or rest not in (["wallet", "challenge"], ["wallet", "register"]):
                return None
            if not auth.wallet_enrollment:
                raise ApiError(403, "wallet enrollment is disabled")
            body = self._body()
            client_ip = self.client_address[0]
            if rest[1] == "challenge":
                self._send(200, store.wallet_reg.create_challenge(body, client_ip))
            else:
                self._send(
                    200,
                    store.wallet_reg.register(
                        body,
                        client_ip,
                        reserved_worker_ids=auth.static_worker_ids(),
                    ),
                )
            return True

        def _route_diloco(self, method, rest):
            if method == "POST" and rest == ["admin", "diloco", "rounds"]:
                body = self._body()
                auth.authenticate_admin(self.headers)
                return self._send(201, store.diloco.create_round(body))
            if (
                method == "POST"
                and len(rest) == 5
                and rest[:3] == ["admin", "diloco", "rounds"]
                and rest[4] == "aggregate"
            ):
                self._body()
                auth.authenticate_admin(self.headers)
                return self._send(200, store.diloco.aggregate(int(rest[3])))
            if method == "GET" and rest == ["diloco", "status"]:
                return self._send(200, store.diloco.status())
            if method == "GET" and len(rest) == 3 and rest[:2] == ["diloco", "rounds"]:
                return self._send(200, store.diloco.round_public(int(rest[2])))
            if (
                method == "GET"
                and len(rest) == 4
                and rest[:2] == ["diloco", "rounds"]
                and rest[3] == "checkpoint.bin"
            ):
                payload, headers = store.diloco.checkpoint_bin(int(rest[2]))
                return self._send_bytes(200, payload, headers)
            if (
                method == "POST"
                and len(rest) == 4
                and rest[:2] == ["diloco", "rounds"]
                and rest[3] == "delta.bin"
            ):
                blob = self._blob_body()
                body = auth.bind_worker_identity(
                    self.headers,
                    self._delta_bin_meta(),
                    enrolled_lookup=store.lookup_worker_token,
                )
                return self._send(200, store.diloco.submit_delta_bin(int(rest[2]), body, blob))
            if (
                method == "POST"
                and len(rest) == 4
                and rest[:2] == ["diloco", "rounds"]
                and rest[3] in ("join", "delta")
            ):
                body = self._body()
                body = auth.bind_worker_identity(
                    self.headers, body, enrolled_lookup=store.lookup_worker_token
                )
                round_id = int(rest[2])
                if rest[3] == "join":
                    return self._send(200, store.diloco.join_round(round_id, body))
                return self._send(200, store.diloco.submit_delta(round_id, body))
            return None

        def _worker_identity(self, body=None):
            payload = dict(body or {})
            ident = auth.authenticate_worker(
                self.headers, enrolled_lookup=store.lookup_worker_token
            )
            if ident:
                claimed = payload.get("worker_id")
                if claimed not in (None, "", ident["worker_id"]):
                    raise AuthError(403, "worker_id does not match authenticated principal")
                payload["worker_id"] = ident["worker_id"]
                payload["operator"] = ident.get("operator") or ident["worker_id"]
                if ident.get("payout_address"):
                    payload["payout_address"] = ident["payout_address"]
                return ident, payload
            worker_id = payload.get("worker_id")
            if not worker_id:
                values = self._query().get("worker_id") or []
                worker_id = values[0] if values else None
            if not worker_id:
                raise ApiError(400, "missing worker_id")
            return {"worker_id": worker_id, "operator": worker_id}, payload

        def _route_inference(self, method, rest):
            if not rest or rest[0] != "inference":
                return None
            if method == "POST" and rest == ["inference", "invoke"]:
                return None
            if method == "GET" and rest == ["inference", "status"]:
                return None
            if (
                method == "PUT"
                and len(rest) == 3
                and rest[1] == "devices"
            ):
                body = self._body()
                ident, body = self._worker_identity(body)
                return self._send(
                    200,
                    store.inference.register_device(
                        rest[2],
                        body,
                        worker_id=ident["worker_id"],
                        wallet_address=ident.get("payout_address"),
                    ),
                )
            if method == "POST" and rest == ["inference", "heartbeat"]:
                body = self._body()
                ident, body = self._worker_identity(body)
                return self._send(
                    200, store.inference.heartbeat(body, worker_id=ident["worker_id"])
                )
            if method == "POST" and rest == ["inference", "jobs"]:
                body = self._body()
                auth.authenticate_admin(self.headers)
                return self._send(201, store.inference.enqueue_job(body))
            if method == "POST" and rest == ["inference", "lease"]:
                body = self._body()
                ident, body = self._worker_identity(body)
                return self._send(
                    200, store.inference.lease(body, worker_id=ident["worker_id"])
                )
            if method == "POST" and rest == ["inference", "complete"]:
                body = self._body()
                ident, body = self._worker_identity(body)
                return self._send(
                    200, store.inference.complete(body, worker_id=ident["worker_id"])
                )
            if method == "GET" and rest == ["inference", "account"]:
                ident, _payload = self._worker_identity({})
                return self._send(200, store.inference.account(worker_id=ident["worker_id"]))
            if method == "POST" and rest == ["inference", "disable"]:
                body = self._body()
                ident, body = self._worker_identity(body)
                return self._send(
                    200, store.inference.disable(body, worker_id=ident["worker_id"])
                )
            raise ApiError(404, "not found")

        def _route_eval(self, method, rest):
            if method == "POST" and rest == ["admin", "eval", "tasks"]:
                body = self._body()
                auth.authenticate_admin(self.headers)
                return self._send(201, store.eval_bounty.create_task(body))
            if method == "GET" and rest == ["eval", "status"]:
                return self._send(200, store.eval_bounty.status())
            if method == "GET" and rest == ["eval", "tasks"]:
                ident = auth.authenticate_worker(
                    self.headers, enrolled_lookup=store.lookup_worker_token
                )
                values = self._query().get("worker_id") or []
                worker_id = values[0] if values else None
                if ident:
                    claimed = worker_id
                    if claimed not in (None, "", ident["worker_id"]):
                        raise AuthError(403, "worker_id does not match authenticated principal")
                    worker_id = ident["worker_id"]
                return self._send(200, store.eval_bounty.list_tasks(worker_id))
            if method == "POST" and rest == ["eval", "submit"]:
                body = self._body()
                body = auth.bind_worker_identity(
                    self.headers, body, enrolled_lookup=store.lookup_worker_token
                )
                return self._send(200, store.eval_bounty.submit(body))
            return None

        def _delta_bin_meta(self):
            body = {
                "worker_id": self._header_or_query("X-Worker-Id", "worker_id"),
                "operator": self._header_or_query("X-Operator", "operator"),
                "steps_completed": self._header_or_query("X-Steps-Completed", "steps_completed"),
                "local_val_loss": self._header_or_query("X-Local-Val-Loss", "local_val_loss"),
                "delta_sha256": self._header_or_query("X-Delta-Sha256", "delta_sha256"),
                "delta_l2_norm": self._header_or_query("X-Delta-L2-Norm", "delta_l2_norm"),
                "payout_address": self._header_or_query("X-Payout-Address", "payout_address"),
                "device": self._header_or_query("X-Device", "device"),
                "gpu_name": self._header_or_query("X-Gpu-Name", "gpu_name"),
                "peak_vram_mb": self._header_or_query("X-Peak-Vram-Mb", "peak_vram_mb"),
                "tokens_per_sec": self._header_or_query("X-Tokens-Per-Sec", "tokens_per_sec"),
            }
            return {k: v for k, v in body.items() if v not in (None, "")}

        def _body(self):
            try:
                n = check_content_length(self.headers, auth.max_body_bytes)
            except AuthError as exc:
                if exc.code == 413:
                    self.close_connection = True
                raise ApiError(exc.code, exc.msg) from exc
            if n == 0:
                return {}
            raw = self.rfile.read(n)
            if len(raw) > auth.max_body_bytes:
                self.close_connection = True
                raise ApiError(413, "request body too large")
            try:
                parsed = json.loads(raw.decode())
            except (UnicodeDecodeError, json.JSONDecodeError):
                raise ApiError(400, "invalid JSON body")
            if not isinstance(parsed, dict):
                raise ApiError(400, "JSON body must be an object")
            return parsed

        def _route(self, method):
            raw_path = urlparse(self.path).path
            path = raw_path.rstrip("/")
            parts = [p for p in path.split("/") if p]
            try:
                if method == "GET" and raw_path.rstrip("/") in ("", "/dashboard"):
                    return self._send_html(200, DASHBOARD_HTML, DASHBOARD_CSP)
                if method == "GET" and path == "/healthz":
                    return self._send(200, {"ok": True})
                routed_openai = route_openai(
                    self,
                    store,
                    auth,
                    method,
                    path,
                    worker_identity=self._worker_identity,
                )
                if routed_openai is not None:
                    return routed_openai
                if parts[:2] != ["api", "v1"]:
                    raise ApiError(404, "not found")
                rest = parts[2:]
                if method == "POST" and rest == ["campaigns"]:
                    body = self._body()
                    auth.authenticate_admin(self.headers)
                    return self._send(201, store.create_campaign(body))
                if method == "POST" and rest == ["jobs"]:
                    body = self._body()
                    auth.authenticate_admin(self.headers)
                    return self._send(201, store.create_job(body, max_diff_bytes=auth.max_diff_bytes))
                if method == "POST" and rest == ["auth", "challenge"]:
                    if not auth.wallet_enrollment:
                        raise ApiError(403, "wallet enrollment is disabled")
                    body = self._body()
                    return self._send(200, store.enrollment.create_challenge(body, self.client_address[0]))
                if method == "POST" and rest == ["auth", "enroll"]:
                    if not auth.wallet_enrollment:
                        raise ApiError(403, "wallet enrollment is disabled")
                    body = self._body()
                    return self._send(
                        200,
                        store.enrollment.enroll(
                            body,
                            self.client_address[0],
                            reserved_worker_ids=auth.static_worker_ids(),
                        ),
                    )
                routed_wallet = self._route_wallet(method, rest)
                if routed_wallet is not None:
                    return routed_wallet
                if method == "POST" and rest == ["admin", "tokens", "revoke"]:
                    body = self._body()
                    auth.authenticate_admin(self.headers)
                    return self._send(200, store.enrollment.revoke(body))
                if method == "POST" and rest == ["workers", "register"]:
                    body = self._body()
                    body = auth.bind_worker_identity(
                        self.headers, body, enrolled_lookup=store.lookup_worker_token
                    )
                    return self._send(200, store.register_worker(body))
                if method == "POST" and rest == ["workers", "lease"]:
                    body = self._body()
                    body = auth.bind_worker_identity(
                        self.headers, body, enrolled_lookup=store.lookup_worker_token
                    )
                    return self._send(200, store.lease(body))
                if method == "POST" and len(rest) == 3 and rest[0] == "jobs" and rest[2] == "result":
                    body = self._body()
                    body = auth.bind_worker_identity(
                        self.headers, body, enrolled_lookup=store.lookup_worker_token
                    )
                    return self._send(200, store.submit_result(int(rest[1]), body))
                if method == "GET" and rest == ["pool"]:
                    return self._send(200, store.pool_status())
                if method == "GET" and len(rest) == 2 and rest[0] == "pool":
                    return self._send(200, store.pool_status(int(rest[1])))
                if method == "GET" and len(rest) == 2 and rest[0] == "leaderboard":
                    return self._send(200, store.leaderboard(int(rest[1])))
                if method == "GET" and len(rest) == 2 and rest[0] == "export":
                    return self._send(200, store.export_campaign(int(rest[1])))
                if method == "GET" and len(rest) == 2 and rest[0] == "contributions":
                    return self._send(200, store.contributions(int(rest[1])))
                if method == "GET" and len(rest) == 2 and rest[0] == "settlement":
                    return self._send(200, store.settlement(int(rest[1])))
                if method == "GET" and rest == ["verifications", "pending"]:
                    auth.authenticate_admin(self.headers)
                    return self._send(200, store.pending_verifications())
                routed = self._route_diloco(method, rest)
                if routed is not None:
                    return routed
                routed_eval = self._route_eval(method, rest)
                if routed_eval is not None:
                    return routed_eval
                routed_inference = self._route_inference(method, rest)
                if routed_inference is not None:
                    return routed_inference
                routed_v2 = route_v2(
                    self,
                    store,
                    auth,
                    method,
                    rest,
                    worker_identity=self._worker_identity,
                )
                if routed_v2 is not None:
                    return routed_v2
                raise ApiError(404, "not found")
            except AuthError as e:
                self._send(e.code, {"error": e.msg})
            except EnrollError as e:
                self._send(e.code, {"error": e.msg})
            except WalletRegError as e:
                self._send(e.code, {"error": e.msg})
            except PoolError as e:
                self._send(e.code, {"error": e.msg})
            except DilocoError as e:
                self._send(e.code, {"error": e.msg})
            except EvalBountyError as e:
                self._send(e.code, {"error": e.msg})
            except InferenceError as e:
                self._send(e.code, {"error": e.msg})
            except FederationError as e:
                self._send(e.code, {"error": e.msg})
            except VoucherError as e:
                self._send(e.code, {"error": e.msg})
            except EscrowError as e:
                self._send(e.code, {"error": e.msg})
            except ApiError as e:
                self._send(e.code, {"error": e.msg})
            except ValueError:
                self._send(400, {"error": "bad id"})
            except Exception:
                LOG.exception("coordinator internal error on %s %s", method, path)
                self._send(500, {"error": "internal error"})

        def do_GET(self):
            self._route("GET")

        def do_POST(self):
            self._route("POST")

        def do_PUT(self):
            self._route("PUT")

    return H


def serve(host, port, db, store=None, auth=None):
    store = store or Store(db)
    auth = auth if auth is not None else AuthConfig.from_env()
    store.max_diff_bytes = auth.max_diff_bytes
    httpd = ThreadingHTTPServer((host, port), make_handler(store, auth))
    httpd.store = store
    httpd.auth = auth
    start_federation_bootstrap(store)
    return httpd


def main():
    ap = argparse.ArgumentParser(description="SCDO autoresearch coordinator")
    ap.add_argument("--host", default=os.environ.get("COORD_HOST", "127.0.0.1"))
    ap.add_argument("--port", type=int, default=int(os.environ.get("COORD_PORT", "8787")))
    ap.add_argument("--db", default=os.environ.get("COORD_DB", "coordinator.sqlite3"))
    a = ap.parse_args()
    try:
        auth = AuthConfig.from_env()
    except ValueError as exc:
        sys.exit(f"invalid coordinator auth configuration: {exc}")
    try:
        assert_bind_allowed(a.host, auth)
    except SystemExit as exc:
        sys.exit(str(exc))
    if not auth.required:
        if is_loopback_host(a.host):
            print(
                "WARNING: coordinator auth is disabled (localhost development mode). "
                "Set COORD_ADMIN_TOKEN and COORD_WORKER_TOKENS before exposing this process.",
                flush=True,
            )
    httpd = serve(a.host, a.port, a.db, auth=auth)
    print(f"coordinator listening on http://{a.host}:{a.port} db={a.db}", flush=True)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
