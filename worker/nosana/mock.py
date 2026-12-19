"""In-process Nosana market used by dry-run mode.

The market validates the job definition, evaluates the same receipt the
container entry would print, and extracts ``results`` with the definition's
own regexes. It does not spawn a process or open a socket.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Mapping, Optional

from .errors import NosanaError
from .jobdef import definition_sha256
from .schema import validate_job_definition
from .simulate import extract_results, receipt_from_env, render_logs


@dataclass
class DispatchResult:
    """Outcome of a dry-run evaluation or a CLI post."""

    mode: str
    network: bool
    state: str
    nosana_job_id: Optional[str]
    definition: Dict[str, Any]
    definition_sha256: str
    receipt: Optional[Dict[str, Any]]
    results: Dict[str, str]
    logs: str
    argv: Optional[list]


class MockNosanaMarket:
    """A stand-in for one Nosana GPU node."""

    def __init__(self, node_id: str = "node") -> None:
        self.node_id = node_id

    def run(self, definition: Mapping[str, Any]) -> DispatchResult:
        validate_job_definition(definition)
        op = definition["ops"][0]
        env = op["args"]["env"]
        if env.get("SCDO_SIMULATE"):
            raise NosanaError("refusing to run a job definition that sets SCDO_SIMULATE")
        if env.get("SCDO_LIVE"):
            raise NosanaError("refusing to run a job definition that sets SCDO_LIVE")
        receipt = receipt_from_env(env, node_id=self.node_id, dry_run=True)
        logs = render_logs(receipt)
        results = extract_results(logs, op["results"])
        if f"{float(receipt['metric_value']):.6f}" != results["metric_value"]:
            raise NosanaError("extracted metric_value does not match the receipt")
        if results["diff_sha256"] != receipt["diff_sha256"]:
            raise NosanaError("extracted diff_sha256 does not match the receipt")
        if int(results["steps_completed"]) != int(receipt["steps_completed"]):
            raise NosanaError("extracted steps_completed does not match the receipt")
        digest = definition_sha256(definition)
        return DispatchResult(
            mode="dry-run",
            network=False,
            state="COMPLETED",
            nosana_job_id="dryrun-" + digest[:16],
            definition=dict(definition),
            definition_sha256=digest,
            receipt=receipt,
            results=results,
            logs=logs,
            argv=None,
        )
