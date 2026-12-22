"""Credit caps for the Nebius hackathon harness.

Prices are conservative public-list estimates from December 2026, used only
to refuse work that would exceed a ceiling. They are not a bill, and a
dry-run never spends credits even though it still honours the same caps.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional

from .errors import BudgetExceeded, KernelEvolveError


@dataclass(frozen=True)
class PriceBook:
    """Upper-bound rates used to reserve budget before a call or a job."""

    input_usd_per_million: float = 0.30
    output_usd_per_million: float = 0.90
    gpu_usd_per_hour: float = 1.82
    reserve_prompt_tokens: int = 4000
    reserve_completion_tokens: int = 1500


def estimate_inference_usd(
    prompt_tokens: int,
    completion_tokens: int,
    prices: Optional[PriceBook] = None,
) -> float:
    book = prices or PriceBook()
    prompt = max(0, int(prompt_tokens))
    completion = max(0, int(completion_tokens))
    return (
        (prompt / 1_000_000) * book.input_usd_per_million
        + (completion / 1_000_000) * book.output_usd_per_million
    )


def estimate_job_usd(timeout_seconds: int, prices: Optional[PriceBook] = None) -> float:
    """Reserve the full timeout. A shorter job bills less; the cap does not."""
    book = prices or PriceBook()
    seconds = max(1, int(timeout_seconds))
    return (seconds / 3600.0) * book.gpu_usd_per_hour


@dataclass
class BudgetGuard:
    """Hard stop for rounds, Token Factory calls, cloud jobs, and dollars.

    ``reserve_*`` raises before the paid action. ``commit_*`` records the
    action after it returns. Dry-run uses the same counters so a tight cap
    can be tested without credentials.
    """

    max_rounds: int = 2
    max_inference_calls: int = 8
    max_cloud_jobs: int = 4
    budget_usd: float = 5.0
    job_timeout_seconds: int = 600
    prices: PriceBook = None  # type: ignore[assignment]
    inference_calls: int = 0
    cloud_jobs: int = 0
    spent_usd: float = 0.0

    def __post_init__(self) -> None:
        if self.prices is None:
            self.prices = PriceBook()
        if self.max_rounds < 0 or self.max_inference_calls < 0 or self.max_cloud_jobs < 0:
            raise KernelEvolveError("budget caps must be >= 0")
        if self.budget_usd < 0:
            raise KernelEvolveError("budget_usd must be >= 0")
        if self.job_timeout_seconds <= 0:
            raise KernelEvolveError("job_timeout_seconds must be > 0")
        if self.prices.gpu_usd_per_hour < 0:
            raise KernelEvolveError("gpu price must be >= 0")

    def snapshot(self) -> Dict[str, Any]:
        return {
            "max_rounds": self.max_rounds,
            "max_inference_calls": self.max_inference_calls,
            "max_cloud_jobs": self.max_cloud_jobs,
            "budget_usd": self.budget_usd,
            "job_timeout_seconds": self.job_timeout_seconds,
            "inference_calls": self.inference_calls,
            "cloud_jobs": self.cloud_jobs,
            "spent_usd": round(self.spent_usd, 6),
            "gpu_usd_per_hour": self.prices.gpu_usd_per_hour,
            "estimate_note": (
                "Reservations use December 2026 public list ceilings "
                "(Nemotron 3.5 Super VL $0.30/1M input, $0.90/1M output; "
                "L40S $1.82/GPU-hour) and the full job timeout. Not a bill."
            ),
        }

    def note_round(self, index: int) -> None:
        if index > self.max_rounds:
            raise BudgetExceeded(
                f"round cap exhausted ({index} > {self.max_rounds})"
            )

    def reserve_inference(self) -> float:
        if self.inference_calls + 1 > self.max_inference_calls:
            raise BudgetExceeded(
                "inference call cap exhausted "
                f"({self.inference_calls}/{self.max_inference_calls})"
            )
        cost = estimate_inference_usd(
            self.prices.reserve_prompt_tokens,
            self.prices.reserve_completion_tokens,
            self.prices,
        )
        self._reserve_usd(cost, "an inference call")
        return cost

    def commit_inference(
        self,
        prompt_tokens: int,
        completion_tokens: int,
        *,
        calls: int = 1,
    ) -> None:
        if calls <= 0:
            return
        self.inference_calls += int(calls)
        self.spent_usd += estimate_inference_usd(
            prompt_tokens, completion_tokens, self.prices
        )
        self._check_spent("inference call")

    def reserve_cloud_job(self, timeout_seconds: Optional[int] = None) -> float:
        if self.cloud_jobs + 1 > self.max_cloud_jobs:
            raise BudgetExceeded(
                "cloud job cap exhausted "
                f"({self.cloud_jobs}/{self.max_cloud_jobs})"
            )
        seconds = self.job_timeout_seconds if timeout_seconds is None else timeout_seconds
        cost = estimate_job_usd(seconds, self.prices)
        self._reserve_usd(cost, "a cloud job")
        return cost

    def commit_cloud_job(self, timeout_seconds: Optional[int] = None) -> None:
        seconds = self.job_timeout_seconds if timeout_seconds is None else timeout_seconds
        self.cloud_jobs += 1
        self.spent_usd += estimate_job_usd(seconds, self.prices)
        self._check_spent("cloud job")

    def _reserve_usd(self, cost: float, what: str) -> None:
        if self.spent_usd + cost > self.budget_usd + 1e-9:
            raise BudgetExceeded(
                f"USD budget exhausted before {what}: "
                f"spent ${self.spent_usd:.4f} + estimated ${cost:.4f} "
                f"> budget ${self.budget_usd:.4f}"
            )

    def _check_spent(self, what: str) -> None:
        if self.spent_usd > self.budget_usd + 1e-6:
            raise BudgetExceeded(
                f"USD budget exhausted after {what}: "
                f"spent ${self.spent_usd:.4f} > budget ${self.budget_usd:.4f}"
            )
