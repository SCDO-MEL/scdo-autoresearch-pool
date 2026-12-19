"""Nebius backend adapter: build a job spec, then dry-run or post it.

The adapter consumes the same job object the coordinator leases to a worker
(``kind``, ``track``, ``diff``, ``seed``, ``fixed_steps``, ``dataset_hash``,
``track_config``). Dry-run is the default and stays inside this process.
Receipt comparison reuses the Nosana helper so VERIFIED / MISMATCH / FAILED
keep the same meaning.
"""
from __future__ import annotations

from typing import Any, Dict, Mapping, Optional

from nosana.adapter import compare_receipts

from .cli_dispatch import CliNebiusDispatcher
from .config import NebiusConfig
from .errors import NebiusError
from .jobdef import assert_independent, build_job_spec
from .mock import DispatchResult, MockNebiusCloud

__all__ = ["NebiusBackend", "compare_receipts"]


class NebiusBackend:
    """Client for one coordinator job at a time."""

    def __init__(
        self,
        config: Optional[NebiusConfig] = None,
        dispatcher: Optional[CliNebiusDispatcher] = None,
    ) -> None:
        self.config = config or NebiusConfig()
        self.dispatcher = dispatcher or CliNebiusDispatcher()

    def build(self, job: Mapping[str, Any]) -> Dict[str, Any]:
        return build_job_spec(job, self.config)

    def dispatch(self, job: Mapping[str, Any], *, node_id: str = "node") -> DispatchResult:
        spec = self.build(job)
        if self.config.dry_run:
            return MockNebiusCloud(node_id).run(spec)
        return self.dispatcher.post(spec, self.config)

    def run_round_trip(
        self,
        train_job: Mapping[str, Any],
        verify_job: Mapping[str, Any],
        *,
        train_node: str = "train-node",
        verify_node: str = "verify-node",
        eps: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Dry-run a TRAIN spec and an independent VERIFY spec."""
        if not self.config.dry_run:
            raise NebiusError("TRAIN/VERIFY round-trip runs in dry-run mode only")
        train_spec = self.build(train_job)
        verify_spec = self.build(verify_job)
        assert_independent(train_spec, verify_spec)
        train = MockNebiusCloud(train_node).run(train_spec)
        verify = MockNebiusCloud(verify_node).run(verify_spec)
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
