#!/usr/bin/env python3
"""SCDO x autoresearch MVP coordinator (stdlib only: http.server + sqlite3).

Endpoints
  POST /api/v1/campaigns
  POST /api/v1/jobs
  POST /api/v1/workers/lease
  POST /api/v1/jobs/{job_id}/result
  GET  /api/v1/leaderboard/{campaign_id}
  GET  /api/v1/export/{campaign_id}
  GET  /api/v1/verifications/pending
  GET  /healthz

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
  COORD_MAX_BODY_BYTES  request body cap (default 1 MiB)
  COORD_MAX_DIFF_BYTES  candidate diff/payload cap (default 512 KiB)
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
from urllib.parse import urlparse

from auth import (
    AuthConfig,
    AuthError,
    assert_bind_allowed,
    check_content_length,
    is_loopback_host,
)
from isolation import IsolationError, validate_track_config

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
  last_seen REAL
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
"""


def sha256_text(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


class ApiError(Exception):
    def __init__(self, code, msg):
        super().__init__(msg)
        self.code, self.msg = code, msg


class Store:
    def __init__(self, path=":memory:", rng=None):
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.db.executescript(SCHEMA)
        self._migrate()
        self.lock = threading.RLock()
        self.rng = rng or random.SystemRandom()
        self.max_diff_bytes = 512 * 1024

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
        if tracks is None:
            tracks = ["autoresearch"]
        elif isinstance(tracks, str):
            tracks = [t.strip() for t in tracks.split(",") if t.strip()]
        elif not isinstance(tracks, list) or not tracks:
            raise ApiError(400, "tracks must be a non-empty list or comma-separated string")
        tracks = [str(t) for t in tracks]
        with self.lock:
            self._requeue_expired()
            self.db.execute("INSERT INTO workers(worker_id,operator,gpu_name,last_seen) VALUES(?,?,?,?) "
                            "ON CONFLICT(worker_id) DO UPDATE SET operator=excluded.operator, "
                            "gpu_name=excluded.gpu_name, last_seen=excluded.last_seen",
                            (wid, operator, b.get("gpu_name"), time.time()))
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
            else:
                self.db.execute("UPDATE submissions SET status='ACCEPTED', verify_reason='not_selected' WHERE id=?", (sid,))
                out.update(status="ACCEPTED")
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

        def _send(self, code, obj):
            data = json.dumps(obj, indent=2).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(data)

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
            path = urlparse(self.path).path.rstrip("/")
            parts = [p for p in path.split("/") if p]
            try:
                if method == "GET" and path == "/healthz":
                    return self._send(200, {"ok": True})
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
                if method == "POST" and rest == ["workers", "lease"]:
                    body = self._body()
                    body = auth.bind_worker_identity(self.headers, body)
                    return self._send(200, store.lease(body))
                if method == "POST" and len(rest) == 3 and rest[0] == "jobs" and rest[2] == "result":
                    body = self._body()
                    body = auth.bind_worker_identity(self.headers, body)
                    return self._send(200, store.submit_result(int(rest[1]), body))
                if method == "GET" and len(rest) == 2 and rest[0] == "leaderboard":
                    return self._send(200, store.leaderboard(int(rest[1])))
                if method == "GET" and len(rest) == 2 and rest[0] == "export":
                    return self._send(200, store.export_campaign(int(rest[1])))
                if method == "GET" and rest == ["verifications", "pending"]:
                    auth.authenticate_admin(self.headers)
                    return self._send(200, store.pending_verifications())
                raise ApiError(404, "not found")
            except AuthError as e:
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

    return H


def serve(host, port, db, store=None, auth=None):
    store = store or Store(db)
    auth = auth if auth is not None else AuthConfig.from_env()
    store.max_diff_bytes = auth.max_diff_bytes
    httpd = ThreadingHTTPServer((host, port), make_handler(store, auth))
    httpd.store = store
    httpd.auth = auth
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
