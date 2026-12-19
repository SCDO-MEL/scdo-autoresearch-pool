"""In-process Nebius cloud used by dry-run mode.

The mock validates the job spec, evaluates the same receipt the container
entry would print, and extracts ``SCDO_RECEIPT`` from the rendered logs. It
does not spawn a process or open a socket.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Mapping, Optional

from .errors import NebiusError
from .jobdef import spec_sha256
from .schema import validate_job_spec
from .simulate import extract_receipt, receipt_from_env, render_logs


@dataclass
class DispatchResult:
    """Outcome of a dry-run evaluation or a CLI post."""

    mode: str
    network: bool
    state: str
    nebius_job_id: Optional[str]
    spec: Dict[str, Any]
    spec_sha256: str
    receipt: Optional[Dict[str, Any]]
    logs: str
    argv: Optional[list]


class MockNebiusCloud:
    """A stand-in for one Nebius AI Cloud GPU node."""

    def __init__(self, node_id: str = "node") -> None:
        self.node_id = node_id

    def run(self, spec: Mapping[str, Any]) -> DispatchResult:
        validate_job_spec(spec)
        env = spec["env"]
        if env.get("SCDO_SIMULATE"):
            raise NebiusError("refusing to run a job spec that sets SCDO_SIMULATE")
        receipt = receipt_from_env(env, node_id=self.node_id, dry_run=True)
        logs = render_logs(receipt)
        extracted = extract_receipt(logs)
        if extracted["diff_sha256"] != receipt["diff_sha256"]:
            raise NebiusError("extracted diff_sha256 does not match the receipt")
        if int(extracted["steps_completed"]) != int(receipt["steps_completed"]):
            raise NebiusError("extracted steps_completed does not match the receipt")
        digest = spec_sha256(spec)
        return DispatchResult(
            mode="dry-run",
            network=False,
            state="COMPLETED",
            nebius_job_id="dryrun-" + digest[:16],
            spec=dict(spec),
            spec_sha256=digest,
            receipt=receipt,
            logs=logs,
            argv=None,
        )
