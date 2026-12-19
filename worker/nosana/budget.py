"""Per-campaign Nosana job, concurrency, spend, and retry caps.

Caps come from the environment or a JSON file. A local SQLite ledger records
every post so a second bridge process sharing the file sees the same usage.
When a cap is reached the next post is refused cleanly; nothing is sent.
"""
from __future__ import annotations

import json
import os
import sqlite3
import threading
import time
from dataclasses import dataclass
from typing import Any, Dict, Mapping, Optional

from .errors import NosanaError

LEDGER_SCHEMA = """
CREATE TABLE IF NOT EXISTS posts (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  campaign_id TEXT NOT NULL,
  job_id INTEGER,
  nosana_job_id TEXT,
  kind TEXT,
  estimated_spend REAL NOT NULL,
  state TEXT NOT NULL,
  node_id TEXT,
  dry_run INTEGER NOT NULL,
  created_at REAL NOT NULL,
  finished_at REAL
);
CREATE TABLE IF NOT EXISTS train_nodes (
  campaign_id TEXT NOT NULL,
  diff_sha256 TEXT NOT NULL,
  seed INTEGER NOT NULL,
  node_id TEXT NOT NULL,
  job_id INTEGER,
  updated_at REAL NOT NULL,
  PRIMARY KEY (campaign_id, diff_sha256, seed)
);
"""


class BudgetExceeded(NosanaError):
    """A campaign cap refused a new post."""


@dataclass(frozen=True)
class CampaignBudget:
    max_jobs: int = 100
    max_concurrent: int = 2
    max_spend: float = 50.0
    max_retries: int = 3
    estimated_nos_per_job: float = 1.0

    def __post_init__(self) -> None:
        if self.max_jobs < 0:
            raise NosanaError("max_jobs must be >= 0")
        if self.max_concurrent < 1:
            raise NosanaError("max_concurrent must be >= 1")
        if self.max_spend < 0:
            raise NosanaError("max_spend must be >= 0")
        if self.max_retries < 0:
            raise NosanaError("max_retries must be >= 0")
        if self.estimated_nos_per_job < 0:
            raise NosanaError("estimated_nos_per_job must be >= 0")


def _nonneg_int(raw: Any, name: str, default: int) -> int:
    if raw is None or raw == "":
        return default
    try:
        value = int(raw)
    except (TypeError, ValueError):
        raise NosanaError(f"{name} must be an integer") from None
    if value < 0:
        raise NosanaError(f"{name} must be >= 0")
    return value


def _positive_int(raw: Any, name: str, default: int) -> int:
    value = _nonneg_int(raw, name, default)
    if value < 1:
        raise NosanaError(f"{name} must be >= 1")
    return value


def _nonneg_float(raw: Any, name: str, default: float) -> float:
    if raw is None or raw == "":
        return default
    try:
        value = float(raw)
    except (TypeError, ValueError):
        raise NosanaError(f"{name} must be a number") from None
    if value < 0:
        raise NosanaError(f"{name} must be >= 0")
    return value


def _campaign_key(campaign_id: Any) -> str:
    return str(int(campaign_id) if campaign_id is not None else 0)


def load_budget_file(path: str) -> Dict[str, Any]:
    try:
        with open(path, "r", encoding="utf-8") as handle:
            payload = json.load(handle)
    except FileNotFoundError as exc:
        raise NosanaError(f"budget file not found: {path}") from exc
    except json.JSONDecodeError as exc:
        raise NosanaError(f"budget file is not JSON: {exc}") from exc
    if not isinstance(payload, dict):
        raise NosanaError("budget file must contain a JSON object")
    return payload


def budget_from_mapping(
    raw: Optional[Mapping[str, Any]] = None,
    *,
    defaults: Optional[CampaignBudget] = None,
) -> CampaignBudget:
    base = defaults or CampaignBudget()
    data = dict(raw or {})
    return CampaignBudget(
        max_jobs=_nonneg_int(data.get("max_jobs"), "max_jobs", base.max_jobs),
        max_concurrent=_positive_int(
            data.get("max_concurrent"), "max_concurrent", base.max_concurrent
        ),
        max_spend=_nonneg_float(data.get("max_spend"), "max_spend", base.max_spend),
        max_retries=_nonneg_int(data.get("max_retries"), "max_retries", base.max_retries),
        estimated_nos_per_job=_nonneg_float(
            data.get("estimated_nos_per_job"),
            "estimated_nos_per_job",
            base.estimated_nos_per_job,
        ),
    )


def budget_from_env(
    environ: Optional[Mapping[str, str]] = None,
    *,
    campaign_id: Any = 0,
) -> CampaignBudget:
    env = os.environ if environ is None else environ
    file_defaults = CampaignBudget()
    campaign_overrides: Dict[str, Any] = {}
    path = env.get("NOSANA_BUDGET_FILE") or None
    if path:
        payload = load_budget_file(path)
        default_block = payload.get("default") if isinstance(payload.get("default"), dict) else payload
        file_defaults = budget_from_mapping(default_block, defaults=file_defaults)
        campaigns = payload.get("campaigns") or {}
        if campaigns and not isinstance(campaigns, dict):
            raise NosanaError("budget file campaigns must be an object")
        key = _campaign_key(campaign_id)
        if key in campaigns:
            if not isinstance(campaigns[key], dict):
                raise NosanaError(f"budget for campaign {key} must be an object")
            campaign_overrides = dict(campaigns[key])
        elif str(campaign_id) in campaigns and isinstance(campaigns[str(campaign_id)], dict):
            campaign_overrides = dict(campaigns[str(campaign_id)])
    merged = budget_from_mapping(campaign_overrides, defaults=file_defaults)
    return CampaignBudget(
        max_jobs=_nonneg_int(env.get("NOSANA_MAX_JOBS"), "NOSANA_MAX_JOBS", merged.max_jobs),
        max_concurrent=_positive_int(
            env.get("NOSANA_MAX_CONCURRENT"), "NOSANA_MAX_CONCURRENT", merged.max_concurrent
        ),
        max_spend=_nonneg_float(env.get("NOSANA_MAX_SPEND"), "NOSANA_MAX_SPEND", merged.max_spend),
        max_retries=_nonneg_int(
            env.get("NOSANA_MAX_RETRIES"), "NOSANA_MAX_RETRIES", merged.max_retries
        ),
        estimated_nos_per_job=_nonneg_float(
            env.get("NOSANA_ESTIMATED_NOS_PER_JOB"),
            "NOSANA_ESTIMATED_NOS_PER_JOB",
            merged.estimated_nos_per_job,
        ),
    )


class BudgetLedger:
    """SQLite usage ledger shared by bridge processes on one host."""

    def __init__(self, path: str = ":memory:") -> None:
        self.path = path
        self._lock = threading.RLock()
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.db.executescript(LEDGER_SCHEMA)
        self.db.commit()

    def close(self) -> None:
        with self._lock:
            self.db.close()

    def usage(self, campaign_id: Any) -> Dict[str, Any]:
        key = _campaign_key(campaign_id)
        with self._lock:
            jobs = self.db.execute(
                "SELECT COUNT(*) AS n FROM posts WHERE campaign_id=?", (key,)
            ).fetchone()["n"]
            inflight = self.db.execute(
                "SELECT COUNT(*) AS n FROM posts WHERE campaign_id=? AND state IN ('QUEUED','RUNNING','POSTING')",
                (key,),
            ).fetchone()["n"]
            spend = self.db.execute(
                "SELECT COALESCE(SUM(estimated_spend), 0) AS s FROM posts WHERE campaign_id=?",
                (key,),
            ).fetchone()["s"]
            rows = self.db.execute(
                "SELECT job_id, nosana_job_id, kind, estimated_spend, state, node_id, dry_run, created_at "
                "FROM posts WHERE campaign_id=? ORDER BY id",
                (key,),
            ).fetchall()
        return {
            "campaign_id": int(key),
            "jobs": int(jobs),
            "concurrent": int(inflight),
            "estimated_spend": float(spend),
            "posts": [
                {
                    "job_id": row["job_id"],
                    "nosana_job_id": row["nosana_job_id"],
                    "kind": row["kind"],
                    "estimated_spend": row["estimated_spend"],
                    "state": row["state"],
                    "node_id": row["node_id"],
                    "dry_run": bool(row["dry_run"]),
                    "created_at": row["created_at"],
                }
                for row in rows
            ],
        }

    def check(self, campaign_id: Any, budget: CampaignBudget, *, estimated_spend: Optional[float] = None) -> None:
        snap = self.usage(campaign_id)
        spend = budget.estimated_nos_per_job if estimated_spend is None else float(estimated_spend)
        if snap["jobs"] >= budget.max_jobs:
            raise BudgetExceeded(
                f"campaign {snap['campaign_id']} reached max_jobs {budget.max_jobs}"
            )
        if snap["concurrent"] >= budget.max_concurrent:
            raise BudgetExceeded(
                f"campaign {snap['campaign_id']} reached max_concurrent {budget.max_concurrent}"
            )
        if snap["estimated_spend"] + spend > budget.max_spend + 1e-12:
            raise BudgetExceeded(
                f"campaign {snap['campaign_id']} would exceed max_spend {budget.max_spend}"
            )

    def begin_post(
        self,
        campaign_id: Any,
        budget: CampaignBudget,
        *,
        job_id: Optional[int] = None,
        kind: Optional[str] = None,
        dry_run: bool = True,
        estimated_spend: Optional[float] = None,
    ) -> int:
        spend = budget.estimated_nos_per_job if estimated_spend is None else float(estimated_spend)
        with self._lock:
            self.check(campaign_id, budget, estimated_spend=spend)
            cur = self.db.execute(
                "INSERT INTO posts(campaign_id,job_id,nosana_job_id,kind,estimated_spend,state,node_id,dry_run,created_at)"
                " VALUES(?,?,?,?,?,?,?,?,?)",
                (
                    _campaign_key(campaign_id),
                    job_id,
                    None,
                    kind,
                    spend,
                    "POSTING",
                    None,
                    1 if dry_run else 0,
                    time.time(),
                ),
            )
            self.db.commit()
            return int(cur.lastrowid)

    def mark(
        self,
        post_id: int,
        *,
        state: str,
        nosana_job_id: Optional[str] = None,
        node_id: Optional[str] = None,
        finished: bool = False,
    ) -> None:
        with self._lock:
            self.db.execute(
                "UPDATE posts SET state=?, nosana_job_id=COALESCE(?, nosana_job_id), "
                "node_id=COALESCE(?, node_id), finished_at=CASE WHEN ? THEN ? ELSE finished_at END "
                "WHERE id=?",
                (state, nosana_job_id, node_id, 1 if finished else 0, time.time(), post_id),
            )
            self.db.commit()

    def record_train_node(
        self,
        campaign_id: Any,
        diff_sha256: str,
        seed: int,
        node_id: str,
        job_id: Optional[int] = None,
    ) -> None:
        with self._lock:
            self.db.execute(
                "INSERT INTO train_nodes(campaign_id,diff_sha256,seed,node_id,job_id,updated_at) "
                "VALUES(?,?,?,?,?,?) ON CONFLICT(campaign_id,diff_sha256,seed) DO UPDATE SET "
                "node_id=excluded.node_id, job_id=excluded.job_id, updated_at=excluded.updated_at",
                (_campaign_key(campaign_id), diff_sha256, int(seed), node_id, job_id, time.time()),
            )
            self.db.commit()

    def train_node(self, campaign_id: Any, diff_sha256: str, seed: int) -> Optional[str]:
        with self._lock:
            row = self.db.execute(
                "SELECT node_id FROM train_nodes WHERE campaign_id=? AND diff_sha256=? AND seed=?",
                (_campaign_key(campaign_id), diff_sha256, int(seed)),
            ).fetchone()
        return None if row is None else str(row["node_id"])

    def export_usage(
        self,
        campaign_id: Any,
        budget: CampaignBudget,
        directory: str,
    ) -> str:
        snap = self.usage(campaign_id)
        payload = {
            "campaign_id": snap["campaign_id"],
            "jobs": snap["jobs"],
            "concurrent": snap["concurrent"],
            "estimated_spend": snap["estimated_spend"],
            "caps": {
                "max_jobs": budget.max_jobs,
                "max_concurrent": budget.max_concurrent,
                "max_spend": budget.max_spend,
                "max_retries": budget.max_retries,
                "estimated_nos_per_job": budget.estimated_nos_per_job,
            },
            "posts": snap["posts"],
        }
        os.makedirs(directory, exist_ok=True)
        path = os.path.join(directory, f"nosana-usage-{snap['campaign_id']}.json")
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2)
            handle.write("\n")
        return path


def default_ledger_path(environ: Optional[Mapping[str, str]] = None) -> str:
    env = os.environ if environ is None else environ
    return env.get("NOSANA_LEDGER") or os.path.join(os.getcwd(), "nosana-ledger.sqlite3")


def default_usage_dir(environ: Optional[Mapping[str, str]] = None) -> str:
    env = os.environ if environ is None else environ
    return env.get("NOSANA_USAGE_DIR") or os.getcwd()
