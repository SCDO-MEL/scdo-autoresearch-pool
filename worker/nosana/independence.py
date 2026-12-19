"""Independent-host VERIFY: refuse to treat the TRAIN node as a verifier.

The coordinator already refuses the same worker_id / operator. This module
adds the Nosana node check: if VERIFY lands on the TRAIN ``node_id``, the
bridge retries up to N times and otherwise marks ``independent_host: false``.
"""
from __future__ import annotations

import os
from typing import Any, Dict, Mapping, Optional

from .budget import BudgetLedger
from .errors import NosanaError
from .retry import RetryableNosanaError


class SameHostError(RetryableNosanaError):
    """VERIFY was scheduled on the same Nosana node as TRAIN."""


def independence_retries_from_env(environ: Optional[Mapping[str, str]] = None) -> int:
    env = os.environ if environ is None else environ
    raw = env.get("NOSANA_INDEPENDENCE_RETRIES")
    if raw is None or raw == "":
        return 3
    try:
        value = int(raw)
    except (TypeError, ValueError):
        raise NosanaError("NOSANA_INDEPENDENCE_RETRIES must be an integer") from None
    if value < 0:
        raise NosanaError("NOSANA_INDEPENDENCE_RETRIES must be >= 0")
    return value


def train_node_for(job: Mapping[str, Any], ledger: BudgetLedger) -> Optional[str]:
    diff_sha = job.get("diff_sha256")
    if not isinstance(diff_sha, str) or not diff_sha:
        return None
    seed = job.get("seed")
    if seed is None:
        return None
    return ledger.train_node(job.get("campaign_id", 0), diff_sha, int(seed))


def record_train_host(job: Mapping[str, Any], node_id: Optional[str], ledger: BudgetLedger) -> None:
    if job.get("kind") != "TRAIN" or not node_id:
        return
    diff_sha = job.get("diff_sha256")
    if not isinstance(diff_sha, str) or not diff_sha:
        return
    ledger.record_train_node(
        job.get("campaign_id", 0),
        diff_sha,
        int(job.get("seed") or 0),
        node_id,
        job_id=job.get("id") or job.get("job_id"),
    )


def evaluate_independence(
    job: Mapping[str, Any],
    node_id: Optional[str],
    ledger: BudgetLedger,
) -> Dict[str, Any]:
    """Return independence fields for a receipt.

    TRAIN receipts record the host. VERIFY receipts compare against it.
    """
    kind = job.get("kind")
    if kind == "TRAIN":
        record_train_host(job, node_id, ledger)
        return {
            "node_id": node_id,
            "independent_host": True,
            "train_node_id": node_id,
        }
    train_node = train_node_for(job, ledger)
    independent = True
    if train_node and node_id and train_node == node_id:
        independent = False
    return {
        "node_id": node_id,
        "independent_host": independent,
        "train_node_id": train_node,
    }


def require_independent_or_retry(
    job: Mapping[str, Any],
    node_id: Optional[str],
    ledger: BudgetLedger,
    *,
    attempt: int,
    max_retries: int,
) -> None:
    """Raise ``SameHostError`` while retries remain; otherwise the caller marks false."""
    if job.get("kind") != "VERIFY":
        return
    train_node = train_node_for(job, ledger)
    if train_node and node_id and train_node == node_id and attempt < max_retries:
        raise SameHostError(
            f"VERIFY landed on TRAIN node {node_id}; retrying for an independent host"
        )
