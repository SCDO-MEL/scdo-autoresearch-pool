"""Bounded retries for Nosana post, poll, dropout, timeout, and log parse.

A partial or unparseable run is never treated as a valid result. After the
retry budget is exhausted the bridge reports ``status: "failed"`` so the
coordinator can re-enqueue VERIFY through its existing failure path.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Callable, Optional, TypeVar

from .errors import NosanaError

T = TypeVar("T")

RETRYABLE_MARKERS = (
    "timed out",
    "timeout",
    "dropout",
    "dropped",
    "offline",
    "unparseable",
    "did not match",
    "not JSON",
    "empty output",
    "exited",
    "not found",
    "post failed",
    "partial",
    "node",
)


class RetryableNosanaError(NosanaError):
    """A failure the retry loop may attempt again."""


class DropoutError(RetryableNosanaError):
    """The assigned Nosana node disappeared before a complete receipt."""


class UnparseableLogsError(RetryableNosanaError):
    """Logs were collected but did not satisfy the results contract."""


def is_retryable(exc: BaseException) -> bool:
    if isinstance(exc, RetryableNosanaError):
        return True
    if isinstance(exc, NosanaError):
        text = str(exc).lower()
        return any(marker.lower() in text for marker in RETRYABLE_MARKERS)
    return False


@dataclass(frozen=True)
class RetryPolicy:
    max_retries: int = 3
    backoff_seconds: float = 0.5
    backoff_cap_seconds: float = 8.0

    def __post_init__(self) -> None:
        if self.max_retries < 0:
            raise NosanaError("max_retries must be >= 0")
        if self.backoff_seconds < 0 or self.backoff_cap_seconds < 0:
            raise NosanaError("backoff must be >= 0")

    @property
    def attempts(self) -> int:
        return self.max_retries + 1

    def delay_for(self, retry_index: int) -> float:
        """Delay before retry ``retry_index`` (0 = first retry)."""
        if retry_index < 0:
            raise NosanaError("retry_index must be >= 0")
        delay = self.backoff_seconds * (2 ** retry_index)
        return min(delay, self.backoff_cap_seconds)


def run_with_retries(
    fn: Callable[[int], T],
    policy: RetryPolicy,
    *,
    sleeper: Optional[Callable[[float], None]] = None,
    retry_on: Optional[Callable[[BaseException], bool]] = None,
) -> T:
    """Call ``fn(attempt)`` until it succeeds or retries are exhausted.

    ``attempt`` is 0-based. The last exception is re-raised.
    """
    sleep = sleeper or time.sleep
    decide = retry_on or is_retryable
    last: Optional[BaseException] = None
    for attempt in range(policy.attempts):
        try:
            return fn(attempt)
        except Exception as exc:  # noqa: BLE001 — classified below
            last = exc
            if attempt >= policy.max_retries or not decide(exc):
                raise
            sleep(policy.delay_for(attempt))
    assert last is not None
    raise last


def failed_receipt(
    *,
    error: str,
    job: Optional[dict] = None,
    extra: Optional[dict] = None,
) -> dict:
    """Coordinator-shaped failure receipt. Never includes a claimed metric."""
    receipt = {
        "status": "failed",
        "error": error,
        "backend": "nosana",
        "metric_value": None,
        "val_bpb": None,
    }
    if job:
        receipt["diff_sha256"] = job.get("diff_sha256")
        receipt["job_kind"] = job.get("kind")
        receipt["track"] = job.get("track")
        receipt["seed"] = job.get("seed")
    if extra:
        receipt.update(extra)
    return receipt
