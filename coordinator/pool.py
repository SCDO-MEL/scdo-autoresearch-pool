"""GPU pool membership, contribution accounting, and simulated SCDO settlement.

This module is stdlib-only. It never talks to a chain, never reads private keys,
and never broadcasts a transaction. Settlement reports are local accounting
intents that an operator can later honour on SCDO Shard0.
"""
from __future__ import annotations

import json
import os
import re
from typing import Any, Dict, Iterable, List, Mapping, Optional

# AutoresearchBounty stores val_bpb scaled by 1e6 (lower is better).
VAL_BPB_SCALE = 1_000_000
SCDO_SHARD0_CHAIN_ID = 5680
DEFAULT_CONTRACT_ADDRESS = "0x1DA8052a78d2fA5b7f9c9227267BD58232A54f5a"

# Contribution credits are comparable work units: one credit per optimizer step
# (or per campaign `fixed_steps` unit on non-training tracks). Slow and fast
# GPUs earn the same credits for the same step budget.
CREDIT_PER_STEP = 1

_PAYOUT_RE = re.compile(r"^0x[0-9a-fA-F]{40}$")
_DEPLOYMENT_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "contracts",
    "deployments",
    "shard0-5680.json",
)

POOL_SCHEMA = """
CREATE TABLE IF NOT EXISTS contributions (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  campaign_id INTEGER NOT NULL,
  job_id INTEGER NOT NULL,
  submission_id INTEGER,
  worker_id TEXT NOT NULL,
  operator TEXT,
  kind TEXT NOT NULL,
  steps INTEGER NOT NULL,
  credit_units INTEGER NOT NULL,
  status TEXT NOT NULL,
  reason TEXT,
  created_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_contributions_campaign ON contributions(campaign_id);
CREATE INDEX IF NOT EXISTS idx_contributions_worker ON contributions(worker_id);
"""


class PoolError(Exception):
    def __init__(self, code: int, msg: str):
        super().__init__(msg)
        self.code = code
        self.msg = msg


def parse_tracks(raw: Any, allowed: Iterable[str]) -> List[str]:
    allowed_set = tuple(allowed)
    if raw is None:
        return ["autoresearch"]
    if isinstance(raw, str):
        text = raw.strip()
        if text.startswith("["):
            try:
                parsed = json.loads(text)
            except json.JSONDecodeError as exc:
                raise PoolError(400, "tracks must be a non-empty list or comma-separated string") from exc
            return parse_tracks(parsed, allowed_set)
        tracks = [t.strip() for t in text.split(",") if t.strip()]
    elif isinstance(raw, list):
        tracks = [str(t).strip() for t in raw if str(t).strip()]
    else:
        raise PoolError(400, "tracks must be a non-empty list or comma-separated string")
    if not tracks:
        raise PoolError(400, "tracks must be a non-empty list or comma-separated string")
    unknown = [t for t in tracks if t not in allowed_set]
    if unknown:
        raise PoolError(400, f"unknown tracks {unknown}; known={list(allowed_set)}")
    # Preserve order, drop duplicates.
    seen = set()
    out = []
    for t in tracks:
        if t not in seen:
            seen.add(t)
            out.append(t)
    return out


def parse_payout_address(raw: Any) -> Optional[str]:
    if raw is None or raw == "":
        return None
    if not isinstance(raw, str):
        raise PoolError(400, "payout_address must be a 0x-prefixed 20-byte hex address")
    value = raw.strip()
    if value == "":
        return None
    if not _PAYOUT_RE.match(value):
        raise PoolError(400, "payout_address must be a 0x-prefixed 20-byte hex address")
    return "0x" + value[2:].lower()


def parse_vram_gb(raw: Any) -> Optional[float]:
    if raw is None or raw == "":
        return None
    try:
        value = float(raw)
    except (TypeError, ValueError) as exc:
        raise PoolError(400, "vram_gb must be a positive number") from exc
    if value <= 0 or value > 1024:
        raise PoolError(400, "vram_gb must be a positive number")
    return value


def credit_units_for_steps(steps: int) -> int:
    steps = int(steps)
    if steps <= 0:
        return 0
    return steps * CREDIT_PER_STEP


def scale_val_bpb(value: Optional[float]) -> Optional[int]:
    if value is None:
        return None
    return int(round(float(value) * VAL_BPB_SCALE))


def hex_hash(sha256_hex: Optional[str]) -> Optional[str]:
    if not sha256_hex:
        return None
    text = str(sha256_hex).strip().lower()
    if text.startswith("0x"):
        text = text[2:]
    if len(text) != 64 or any(c not in "0123456789abcdef" for c in text):
        return None
    return "0x" + text


def load_deployment_record() -> Dict[str, Any]:
    record = {
        "network": "SCDO Shard0",
        "chainId": SCDO_SHARD0_CHAIN_ID,
        "contractName": "AutoresearchBounty",
        "contractAddress": DEFAULT_CONTRACT_ADDRESS,
    }
    try:
        with open(_DEPLOYMENT_PATH, encoding="utf-8") as fh:
            loaded = json.load(fh)
        if isinstance(loaded, dict):
            for key in ("network", "chainId", "contractName", "contractAddress", "rpc"):
                if key in loaded:
                    record[key] = loaded[key]
    except (OSError, json.JSONDecodeError):
        pass
    return record


def worker_public(row: Mapping[str, Any], credits: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    tracks_raw = row["tracks"] if "tracks" in row.keys() else None
    tracks = []
    if tracks_raw:
        try:
            parsed = json.loads(tracks_raw) if isinstance(tracks_raw, str) else tracks_raw
            if isinstance(parsed, list):
                tracks = [str(t) for t in parsed]
        except (TypeError, json.JSONDecodeError):
            tracks = [t.strip() for t in str(tracks_raw).split(",") if t.strip()]
    out = {
        "worker_id": row["worker_id"],
        "operator": row["operator"],
        "gpu_name": row["gpu_name"],
        "vram_gb": row["vram_gb"] if "vram_gb" in row.keys() else None,
        "tracks": tracks,
        "payout_address": row["payout_address"] if "payout_address" in row.keys() else None,
        "registered_at": row["registered_at"] if "registered_at" in row.keys() else None,
        "last_seen": row["last_seen"],
    }
    if credits:
        out.update(credits)
    return out


def contribution_public(row: Mapping[str, Any]) -> Dict[str, Any]:
    return {k: row[k] for k in row.keys()}


def summarize_contributions(rows: Iterable[Mapping[str, Any]]) -> Dict[str, Any]:
    by_worker: Dict[str, Dict[str, Any]] = {}
    totals = {
        "credited_units": 0,
        "void_units": 0,
        "pending_units": 0,
        "train_jobs": 0,
        "verify_jobs": 0,
    }
    for row in rows:
        wid = row["worker_id"]
        entry = by_worker.setdefault(
            wid,
            {
                "worker_id": wid,
                "operator": row["operator"],
                "credited_units": 0,
                "void_units": 0,
                "pending_units": 0,
                "train_jobs": 0,
                "verify_jobs": 0,
            },
        )
        units = int(row["credit_units"] or 0)
        status = row["status"]
        if row["kind"] == "TRAIN":
            entry["train_jobs"] += 1
            totals["train_jobs"] += 1
        elif row["kind"] == "VERIFY":
            entry["verify_jobs"] += 1
            totals["verify_jobs"] += 1
        if status == "VOID":
            entry["void_units"] += units
            totals["void_units"] += units
        elif status == "PENDING":
            entry["pending_units"] += units
            totals["pending_units"] += units
        else:
            entry["credited_units"] += units
            totals["credited_units"] += units
    workers = sorted(by_worker.values(), key=lambda e: (-e["credited_units"], e["worker_id"]))
    return {"totals": totals, "workers": workers}


def settlement_report(
    *,
    campaign: Mapping[str, Any],
    submissions: Iterable[Mapping[str, Any]],
    contributions: Iterable[Mapping[str, Any]],
    workers: Mapping[str, Mapping[str, Any]],
) -> Dict[str, Any]:
    """Build a simulated SCDO settlement snapshot. Never broadcasts."""
    deployment = load_deployment_record()
    direction = campaign.get("metric_direction") or "minimize"
    track = campaign.get("track") or "autoresearch"
    bounty_applicable = track in ("autoresearch", "autoresearch-mlx") and direction == "minimize"

    intents: List[Dict[str, Any]] = []
    verified = []
    for sub in submissions:
        status = sub.get("status")
        scaled = scale_val_bpb(sub.get("val_bpb"))
        item = {
            "submission_id": sub.get("submission_id") or sub.get("id"),
            "worker_id": sub.get("worker_id"),
            "status": status,
            "val_bpb": sub.get("val_bpb"),
            "val_bpb_scaled": scaled,
            "diff_hash": hex_hash(sub.get("diff_sha256")),
            "receipt_hash": hex_hash(sub.get("receipt_sha256")),
            "verify_worker_id": sub.get("verify_worker_id"),
        }
        worker = workers.get(sub.get("worker_id") or "")
        if worker:
            item["payout_address"] = worker.get("payout_address")
            item["operator"] = worker.get("operator")
        if status in ("PENDING", "VERIFYING", "ACCEPTED", "VERIFIED", "MISMATCH"):
            intents.append(
                {
                    "action": "submitResult",
                    "broadcast": False,
                    "campaign_id": campaign.get("id"),
                    "submission_id": item["submission_id"],
                    "valBpbScaled": scaled,
                    "diffHash": item["diff_hash"],
                    "receiptHash": item["receipt_hash"],
                    "note": "local intent only; this process does not send a transaction",
                }
            )
        if status == "VERIFIED":
            verified.append(item)
            intents.append(
                {
                    "action": "verifySubmission",
                    "broadcast": False,
                    "submission_id": item["submission_id"],
                    "note": "resolver would attest after the challenge window; not broadcast here",
                }
            )
        elif status == "MISMATCH":
            intents.append(
                {
                    "action": "challengeResult",
                    "broadcast": False,
                    "submission_id": item["submission_id"],
                    "valid": False,
                    "note": "independent VERIFY disagreed; stake slash is an on-chain resolver action",
                }
            )

    best = None
    if verified and bounty_applicable:
        best = min(verified, key=lambda e: (e["val_bpb"] if e["val_bpb"] is not None else 1e9, e["submission_id"]))
        target = campaign.get("target_val_bpb")
        target_met = target is None or (best["val_bpb"] is not None and best["val_bpb"] <= float(target))
        if target_met:
            intents.append(
                {
                    "action": "claimReward",
                    "broadcast": False,
                    "submission_id": best["submission_id"],
                    "worker_id": best["worker_id"],
                    "note": "winner-take-all research bounty on AutoresearchBounty; not broadcast here",
                }
            )

    contrib_rows = list(contributions)
    summary = summarize_contributions(contrib_rows)
    payouts = []
    for worker_summary in summary["workers"]:
        worker = workers.get(worker_summary["worker_id"]) or {}
        payouts.append(
            {
                "worker_id": worker_summary["worker_id"],
                "operator": worker_summary.get("operator") or worker.get("operator"),
                "payout_address": worker.get("payout_address"),
                "credited_units": worker_summary["credited_units"],
                "void_units": worker_summary["void_units"],
                "pending_units": worker_summary["pending_units"],
                "action": "creditContribution",
                "broadcast": False,
                "note": "compute credits for completed TRAIN/VERIFY work; paid off-chain in v1",
            }
        )

    return {
        "mode": "simulated",
        "broadcast": False,
        "network_calls": 0,
        "chain_id": deployment.get("chainId", SCDO_SHARD0_CHAIN_ID),
        "contract": {
            "name": deployment.get("contractName", "AutoresearchBounty"),
            "address": deployment.get("contractAddress", DEFAULT_CONTRACT_ADDRESS),
            "network": deployment.get("network", "SCDO Shard0"),
        },
        "campaign": {
            "id": campaign.get("id"),
            "name": campaign.get("name"),
            "track": track,
            "fixed_steps": campaign.get("fixed_steps"),
            "seed": campaign.get("seed"),
            "dataset_hash": campaign.get("dataset_hash"),
            "metric_name": campaign.get("metric_name") or "val_bpb",
            "metric_direction": direction,
            "baseline_val_bpb": campaign.get("baseline_val_bpb"),
            "target_val_bpb": campaign.get("target_val_bpb"),
            "bounty_applicable": bounty_applicable,
        },
        "fairness": {
            "budget": "fixed_steps",
            "comparable_unit": "optimizer steps (TOTAL_BATCH_SIZE tokens per step on classic autoresearch)",
            "reward_basis": "verified quality and completed step credits, not wall-clock speed",
        },
        "best_verified": best,
        "research_bounty": {
            "contract": "AutoresearchBounty",
            "rule": "best VERIFIED minimize val_bpb that meets the optional target",
            "winner": best,
        },
        "contributions": summary,
        "contribution_payouts": payouts,
        "intents": intents,
        "disclaimer": (
            "Simulated SCDO accounting only. No transaction was signed or broadcast. "
            "Live settlement remains operator-driven against AutoresearchBounty on Shard0."
        ),
    }
