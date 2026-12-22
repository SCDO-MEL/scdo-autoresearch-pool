"""CPU evaluation worker backed by the synthetic RMSNorm SOL-ExecBench fixture.

This path executes candidate ``run()`` on CPU through
``campaigns.kernelbench.solexec_eval.evaluate(..., mock=True)``. Broken
kernels produce real correctness or runtime failures instead of a hash-derived
dry-run metric. Receipts stay ``hardware_verified: false``.
"""
from __future__ import annotations

import hashlib
import os
import sys
import tempfile
from typing import Any, Dict, Mapping, Optional

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_WORKER = os.path.join(_ROOT, "worker")
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)
if _WORKER not in sys.path:
    sys.path.insert(0, _WORKER)

from nebius.mock import DispatchResult  # noqa: E402

DEFAULT_PROBLEM_DIR = os.path.join(
    _ROOT, "tests", "fixtures", "kernelbench", "solexec", "synthetic_rmsnorm"
)
DEFAULT_PROBLEM = "synthetic_rmsnorm"


def _sha256_text(text: str) -> str:
    return hashlib.sha256((text or "").encode("utf-8")).hexdigest()


def map_cpu_receipt(
    receipt: Mapping[str, Any],
    *,
    source: str,
    job: Mapping[str, Any],
    node_id: str,
) -> Dict[str, Any]:
    """Add the TRAIN/VERIFY fields ``compare_receipts`` expects."""
    mapped = dict(receipt)
    digest = _sha256_text(source)
    mapped["diff_sha256"] = digest
    mapped["candidate_sha256"] = mapped.get("candidate_sha256") or digest
    mapped["seed"] = int(job.get("seed") or mapped.get("seed") or 42)
    mapped["steps_completed"] = int(job.get("fixed_steps") or 1)
    mapped["fixed_steps"] = int(job.get("fixed_steps") or 1)
    mapped["job_kind"] = job.get("kind") or "TRAIN"
    mapped["node_id"] = node_id
    mapped["metric_name"] = job.get("metric_name") or "speedup"
    mapped["metric_direction"] = job.get("metric_direction") or "maximize"
    mapped["hardware_verified"] = False
    mapped["dry_run"] = False
    mapped["cpu_eval"] = True
    mapped["result_class"] = "cpu-measured"
    if mapped.get("status") not in ("ok", "failed"):
        mapped["status"] = "ok" if mapped.get("correct") else "failed"
    if mapped.get("metric_value") is None:
        mapped["metric_value"] = float(mapped.get("speedup") or 0.0)
    return mapped


class CpuEvalKernelWorker:
    """Execute kernel candidates on CPU against the synthetic RMSNorm fixture."""

    def __init__(
        self,
        *,
        problem_dir: Optional[str] = None,
        problem: str = DEFAULT_PROBLEM,
        warmup: int = 2,
        iterations: int = 6,
        seed: int = 42,
    ) -> None:
        self.problem_dir = problem_dir or DEFAULT_PROBLEM_DIR
        self.problem = problem
        self.warmup = int(warmup)
        self.iterations = int(iterations)
        self.seed = int(seed)
        self.backend = None
        self.network_calls = 0
        if not os.path.isfile(os.path.join(self.problem_dir, "definition.json")):
            raise FileNotFoundError(
                f"CPU eval fixture is missing definition.json under {self.problem_dir}"
            )

    def run(self, job: Mapping[str, Any], *, node_id: str) -> DispatchResult:
        from campaigns.kernelbench.solexec_eval import evaluate

        source = str(job.get("diff") or "")
        with tempfile.TemporaryDirectory(prefix="scdo-cpu-eval-") as tmp:
            path = os.path.join(tmp, "candidate.py")
            with open(path, "w", encoding="utf-8") as handle:
                handle.write(source if source.endswith("\n") else source + "\n")
            receipt = evaluate(
                path,
                problem=self.problem,
                problem_dir=self.problem_dir,
                mock=True,
                warmup=self.warmup,
                iterations=self.iterations,
                seed=int(job.get("seed") or self.seed),
            )
        mapped = map_cpu_receipt(receipt, source=source, job=job, node_id=node_id)
        status_ok = mapped.get("status") == "ok"
        return DispatchResult(
            mode="cpu-eval",
            network=False,
            state="COMPLETED" if status_ok else "FAILED",
            nebius_job_id=None,
            spec={"kind": job.get("kind"), "cpu_eval": True, "node_id": node_id},
            spec_sha256=_sha256_text(f"{job.get('kind')}:{mapped['diff_sha256']}:{node_id}"),
            receipt=mapped,
            logs=str(mapped.get("error") or ""),
            argv=None,
        )
