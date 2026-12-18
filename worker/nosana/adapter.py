"""Nosana backend adapter: build a job definition, then dry-run or post it.

The adapter consumes the same job object the coordinator leases to a worker
(``kind``, ``track``, ``diff``, ``seed``, ``fixed_steps``, ``dataset_hash``,
``track_config``). Dry-run is the default and stays inside this process.
"""
from __future__ import annotations

from typing import Any, Dict, Mapping, Optional

from .cli_dispatch import CliNosanaDispatcher
from .config import NosanaConfig
from .errors import NosanaError
from .jobdef import assert_independent, build_job_definition
from .mock import DispatchResult, MockNosanaMarket


def compare_receipts(
    train: Optional[Mapping[str, Any]],
    verify: Optional[Mapping[str, Any]],
    eps: float,
) -> str:
    """Return VERIFIED, MISMATCH, or FAILED for a TRAIN/VERIFY receipt pair."""
    if not train or not verify:
        return "FAILED"
    if train.get("status") != "ok" or verify.get("status") != "ok":
        return "FAILED"
    if train.get("diff_sha256") != verify.get("diff_sha256"):
        return "MISMATCH"
    if int(train["seed"]) != int(verify["seed"]):
        return "MISMATCH"
    if int(train["steps_completed"]) != int(verify["steps_completed"]):
        return "MISMATCH"
    delta = abs(float(train["metric_value"]) - float(verify["metric_value"]))
    if delta <= float(eps):
        return "VERIFIED"
    return "MISMATCH"


class NosanaBackend:
    """Client for one coordinator job at a time."""

    def __init__(
        self,
        config: Optional[NosanaConfig] = None,
        dispatcher: Optional[CliNosanaDispatcher] = None,
    ) -> None:
        self.config = config or NosanaConfig()
        self.dispatcher = dispatcher or CliNosanaDispatcher()

    def build(self, job: Mapping[str, Any]) -> Dict[str, Any]:
        return build_job_definition(job, self.config)

    def dispatch(self, job: Mapping[str, Any], *, node_id: str = "node") -> DispatchResult:
        definition = self.build(job)
        if self.config.dry_run:
            return MockNosanaMarket(node_id).run(definition)
        return self.dispatcher.post(definition, self.config)

    def run_round_trip(
        self,
        train_job: Mapping[str, Any],
        verify_job: Mapping[str, Any],
        *,
        train_node: str = "train-node",
        verify_node: str = "verify-node",
        eps: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Dry-run a TRAIN definition and an independent VERIFY definition."""
        if not self.config.dry_run:
            raise NosanaError("TRAIN/VERIFY round-trip runs in dry-run mode only")
        train_def = self.build(train_job)
        verify_def = self.build(verify_job)
        assert_independent(train_def, verify_def)
        train = MockNosanaMarket(train_node).run(train_def)
        verify = MockNosanaMarket(verify_node).run(verify_def)
        if eps is None:
            raw = train_job.get("eps", 0.0)
            eps = 0.0 if raw is None else float(raw)
        verdict = compare_receipts(train.receipt, verify.receipt, eps)
        return {
            "verdict": verdict,
            "independent": True,
            "network_calls": 0,
            "train": train,
            "verify": verify,
        }
