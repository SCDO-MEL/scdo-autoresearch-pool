#!/usr/bin/env python3
"""SCDO x autoresearch MVP coordinator (stdlib only: http.server + sqlite3).

Endpoints
  POST /api/v1/campaigns
  POST /api/v1/jobs
  POST /api/v1/workers/lease
  POST /api/v1/jobs/{job_id}/result
  GET  /api/v1/leaderboard/{campaign_id}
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
"""
import argparse
import hashlib
import json
import os
import random
import sqlite3
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse

DEFAULT_AUDIT_RATE = 0.10
DEFAULT_EPS = 0.002          # cross-GPU nondeterminism tolerance for val_bpb
DEFAULT_LEASE_SECONDS = 3600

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
  created_at REAL NOT NULL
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
        self.lock = threading.RLock()
        self.rng = rng or random.SystemRandom()

    # ---------- helpers ----------
    def _campaign(self, cid):
        row = self.db.execute("SELECT * FROM campaigns WHERE id=?", (cid,)).fetchone()
        if not row:
            raise ApiError(404, f"campaign {cid} not found")
        return row

    def current_sota(self, cid):
        c = self._campaign(cid)
        row = self.db.execute(
            "SELECT MIN(val_bpb) AS v FROM submissions WHERE campaign_id=? AND status='VERIFIED'",
            (cid,)).fetchone()
        if row and row["v"] is not None:
            return row["v"]
        return c["baseline_val_bpb"]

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
        with self.lock:
            cur = self.db.execute(
                "INSERT INTO campaigns(name,baseline_hash,baseline_val_bpb,target_val_bpb,fixed_steps,seed,"
                "dataset_hash,audit_rate,eps,created_at) VALUES(?,?,?,?,?,?,?,?,?,?)",
                (b["name"], b.get("baseline_hash"), b.get("baseline_val_bpb"), b.get("target_val_bpb"),
                 fixed_steps, int(b.get("seed", 42)), b["dataset_hash"], audit,
                 float(b.get("eps", DEFAULT_EPS)), time.time()))
            self.db.commit()
            return self._d(self._campaign(cur.lastrowid))

    def create_job(self, b):
        with self.lock:
            c = self._campaign(int(b.get("campaign_id", 0)))
            diff = b.get("diff", "")
            if not isinstance(diff, str):
                raise ApiError(400, "diff must be a unified-diff string ('' = unmodified baseline train.py)")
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
            try:
                val = float(receipt["val_bpb"])
            except (KeyError, TypeError, ValueError):
                raise ApiError(400, "receipt.val_bpb missing or not a number")
            steps = receipt.get("steps_completed")
            self.db.execute("UPDATE jobs SET status='DONE' WHERE id=?", (job_id,))

            # integrity checks shared by TRAIN and VERIFY
            invalid = None
            if receipt.get("diff_sha256") and receipt["diff_sha256"] != j["diff_sha256"]:
                invalid = "diff_sha256 mismatch"
            elif steps is not None and int(steps) != int(j["fixed_steps"]):
                invalid = f"steps_completed {steps} != fixed_steps {j['fixed_steps']}"

            if j["kind"] == "VERIFY":
                return self._finish_verify(j, wid, val, invalid)

            rjson = json.dumps(receipt, sort_keys=True)
            cur = self.db.execute(
                "INSERT INTO submissions(job_id,campaign_id,worker_id,val_bpb,steps_completed,diff_sha256,"
                "receipt_json,receipt_sha256,status,created_at) VALUES(?,?,?,?,?,?,?,?,?,?)",
                (job_id, j["campaign_id"], wid, val, steps, j["diff_sha256"], rjson, sha256_text(rjson),
                 "INVALID" if invalid else "PENDING", time.time()))
            sid = cur.lastrowid
            out = {"submission_id": sid, "job_id": job_id, "val_bpb": val}
            if invalid:
                self.db.execute("UPDATE submissions SET verify_reason=? WHERE id=?", (invalid, sid))
                out["status"] = "INVALID"
                out["reason"] = invalid
                self.db.commit()
                return out

            c = self._campaign(j["campaign_id"])
            sota = self.current_sota(c["id"])
            beats = sota is None or val < sota
            audited = self.rng.random() < c["audit_rate"]
            if beats or audited:
                reason = "sota" if beats else "random_audit"
                vjid = self._enqueue_verify(j, sid, reason)
                out.update(status="VERIFYING", verify_job_id=vjid, verify_reason=reason)
            else:
                self.db.execute("UPDATE submissions SET status='ACCEPTED', verify_reason='not_selected' WHERE id=?", (sid,))
                out.update(status="ACCEPTED")
            out["sota_before"] = sota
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

    def _finish_verify(self, vj, wid, val, invalid):
        s = self.db.execute("SELECT * FROM submissions WHERE id=?", (vj["verify_of"],)).fetchone()
        c = self._campaign(vj["campaign_id"])
        if invalid:
            status = "MISMATCH"
            reason = "verify run invalid: " + invalid
        elif abs(val - s["val_bpb"]) <= c["eps"]:
            status, reason = "VERIFIED", f"|{val:.6f}-{s['val_bpb']:.6f}| <= eps {c['eps']}"
        else:
            status, reason = "MISMATCH", f"|{val:.6f}-{s['val_bpb']:.6f}| > eps {c['eps']}"
        self.db.execute("UPDATE submissions SET status=?, verify_val_bpb=?, verify_worker_id=?, verify_reason=? WHERE id=?",
                        (status, val, wid, reason, s["id"]))
        self.db.commit()
        return {"submission_id": s["id"], "verify_job_id": vj["id"], "status": status,
                "original_val_bpb": s["val_bpb"], "verify_val_bpb": val, "reason": reason}

    def leaderboard(self, cid):
        with self.lock:
            c = self._campaign(cid)
            rows = self.db.execute(
                "SELECT id AS submission_id, job_id, worker_id, val_bpb, diff_sha256, status, verify_reason "
                "FROM submissions WHERE campaign_id=? AND status IN ('VERIFIED','ACCEPTED','VERIFYING') "
                "ORDER BY (status='VERIFIED') DESC, val_bpb ASC, id ASC", (cid,)).fetchall()
            return {"campaign": self._d(c), "sota_verified_val_bpb": self.current_sota(cid),
                    "entries": [self._d(r) for r in rows]}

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


def make_handler(store: Store):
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
            self.end_headers()
            self.wfile.write(data)

        def _body(self):
            n = int(self.headers.get("Content-Length") or 0)
            if n == 0:
                return {}
            try:
                return json.loads(self.rfile.read(n).decode())
            except json.JSONDecodeError:
                raise ApiError(400, "invalid JSON body")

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
                    return self._send(201, store.create_campaign(self._body()))
                if method == "POST" and rest == ["jobs"]:
                    return self._send(201, store.create_job(self._body()))
                if method == "POST" and rest == ["workers", "lease"]:
                    return self._send(200, store.lease(self._body()))
                if method == "POST" and len(rest) == 3 and rest[0] == "jobs" and rest[2] == "result":
                    return self._send(200, store.submit_result(int(rest[1]), self._body()))
                if method == "GET" and len(rest) == 2 and rest[0] == "leaderboard":
                    return self._send(200, store.leaderboard(int(rest[1])))
                if method == "GET" and rest == ["verifications", "pending"]:
                    return self._send(200, store.pending_verifications())
                raise ApiError(404, "not found")
            except ApiError as e:
                self._send(e.code, {"error": e.msg})
            except ValueError:
                self._send(400, {"error": "bad id"})
            except Exception as e:  # pragma: no cover
                self._send(500, {"error": f"internal error: {e}"})

        def do_GET(self):
            self._route("GET")

        def do_POST(self):
            self._route("POST")

    return H


def serve(host, port, db, store=None):
    store = store or Store(db)
    httpd = ThreadingHTTPServer((host, port), make_handler(store))
    httpd.store = store
    return httpd


def main():
    ap = argparse.ArgumentParser(description="SCDO autoresearch coordinator")
    ap.add_argument("--host", default=os.environ.get("COORD_HOST", "127.0.0.1"))
    ap.add_argument("--port", type=int, default=int(os.environ.get("COORD_PORT", "8787")))
    ap.add_argument("--db", default=os.environ.get("COORD_DB", "coordinator.sqlite3"))
    a = ap.parse_args()
    httpd = serve(a.host, a.port, a.db)
    print(f"coordinator listening on http://{a.host}:{a.port} db={a.db}", flush=True)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
