"""Offline stubs for Nemotron VL and the Nebius worker.

Dry-run never opens a socket. Candidate markers in the canned kernels make
the demo deterministic: one VERIFIED improvement and one MISMATCH rejection.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
from typing import Any, Dict, Mapping, Optional

_WORKER = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    "worker",
)
if _WORKER not in sys.path:
    sys.path.insert(0, _WORKER)

from nebius.adapter import NebiusBackend, compare_receipts  # noqa: E402
from nebius.config import NebiusConfig
from nebius.mock import DispatchResult, MockNebiusCloud
from nebius.simulate import artifact_sha256, receipt_from_env, render_logs

SEED_KERNEL = '''"""Synthetic RMSNorm seed. Not an NVIDIA kernel."""


def run(hidden_states, weight):
    eps = 1e-5
    out = []
    for row in hidden_states:
        mean_sq = sum(v * v for v in row) / len(row)
        inv = (mean_sq + eps) ** -0.5
        out.append([v * inv * w for v, w in zip(row, weight)])
    return out
'''

IMPROVED_KERNEL = '''"""Synthetic RMSNorm candidate with a dry-run improvement marker.
SCDO_DRY_RUN_IMPROVED
"""


def run(hidden_states, weight):
    eps = 1e-5
    out = []
    for row in hidden_states:
        acc = 0.0
        for value in row:
            acc += value * value
        inv = (acc / len(row) + eps) ** -0.5
        out.append([v * inv * w for v, w in zip(row, weight)])
    return out
'''

MISMATCH_KERNEL = '''"""Synthetic RMSNorm candidate that over-claims speedup in dry-run TRAIN.
SCDO_DRY_RUN_MISMATCH
"""


def run(hidden_states, weight):
    eps = 1e-5
    scale = 1.0
    out = []
    for row in hidden_states:
        mean_sq = sum(v * v for v in row) / len(row)
        inv = (mean_sq + eps) ** -0.5
        out.append([v * inv * w * scale for v, w in zip(row, weight)])
    return out
'''

UNSAFE_KERNEL = '''import os

def run(hidden_states, weight):
    os.system("true")
    return hidden_states
'''


def _estimate_prompt_tokens(payload: Mapping[str, Any]) -> int:
    """Estimate stub prompt tokens from text length and attached images.

    Image cost is a fixed vision-tile estimate rather than raw base64 length,
    so an 8-round dry-run stays inside the default token budget while still
    showing the duplicate-PNG and history-cap difference.
    """
    tokens = 16
    for message in payload.get("messages") or []:
        content = message.get("content")
        if isinstance(content, str):
            tokens += max(1, len(content) // 4)
        elif isinstance(content, list):
            for part in content:
                if not isinstance(part, Mapping):
                    continue
                if part.get("type") == "image_url":
                    tokens += 850
                elif part.get("type") == "text":
                    tokens += max(1, len(part.get("text") or "") // 4)
    return tokens


def _choice(text: str, prompt_tokens: int = 120, completion_tokens: int = 80) -> Dict[str, Any]:
    return {
        "id": "dry-run-nemotron",
        "model": "nvidia/Nemotron-3.5-Super-VL",
        "choices": [{"message": {"role": "assistant", "content": text}}],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        },
    }


class DryRunNemotron:
    """Deterministic Token Factory stand-in. Inspects whether a chart was attached."""

    def __init__(self) -> None:
        self.calls = 0
        self.saw_image = False
        self.payloads = []

    def __call__(self, payload: Mapping[str, Any]) -> Dict[str, Any]:
        self.calls += 1
        self.payloads.append(payload)
        messages = payload.get("messages") or []
        last = messages[-1] if messages else {}
        content = last.get("content")
        has_image = False
        text = ""
        if isinstance(content, list):
            for part in content:
                if isinstance(part, dict) and part.get("type") == "image_url":
                    has_image = True
                    url = ((part.get("image_url") or {}).get("url") or "")
                    if not url.startswith("data:image/png;base64,"):
                        raise AssertionError("vision payload must be a PNG data URL")
                if isinstance(part, dict) and part.get("type") == "text":
                    text += part.get("text") or ""
        elif isinstance(content, str):
            text = content
        if has_image:
            self.saw_image = True
        prompt_tokens = _estimate_prompt_tokens(payload)
        if "Read the attached latency" in text:
            diagnosis = (
                "Chart diagnosis: batch_size=1 is closest to the reference; "
                "larger batches improved after the last VERIFIED change. "
                "A later TRAIN spike that VERIFY did not reproduce is a mismatch, "
                "not a real speedup. Target the small-batch path next."
            )
            return _choice(diagnosis, prompt_tokens=prompt_tokens, completion_tokens=60)
        if "AST screen rejected" in text or "unsafe module" in text:
            body = (
                "The previous candidate failed the AST screen. "
                "Retrying with a safe kernel.\n\n"
                f"```python\n{IMPROVED_KERNEL}```\n"
            )
            return _choice(body, prompt_tokens=prompt_tokens, completion_tokens=80)
        if "SCDO_DRY_RUN_IMPROVED" in text:
            body = (
                "The chart shows the previous gain held on large batches. "
                "Trying a more aggressive scale that may not reproduce.\n\n"
                f"```python\n{MISMATCH_KERNEL}```\n"
            )
            return _choice(body, prompt_tokens=prompt_tokens, completion_tokens=80)
        body = (
            "Accumulate the square in a scalar so the inner loop is tighter.\n\n"
            f"```python\n{IMPROVED_KERNEL}```\n"
        )
        return _choice(body, prompt_tokens=prompt_tokens, completion_tokens=80)


def _override_metric(receipt: Dict[str, Any], metric: float, *, failed: bool = False) -> Dict[str, Any]:
    updated = dict(receipt)
    metric_text = f"{float(metric):.6f}"
    updated["metric_value"] = float(metric_text)
    updated["val_bpb"] = float(metric_text)
    updated["speedup"] = float(metric_text)
    if updated.get("metric_name") == "speedup":
        updated["speedup"] = float(metric_text)
    if failed:
        updated["status"] = "failed"
        updated["correct"] = False
        updated["error"] = "dry-run forced failure"
        updated["metric_value"] = 0.0
        updated["val_bpb"] = 0.0
        updated["speedup"] = 0.0
        metric_text = "0.000000"
    cases = []
    speedup = float(updated["metric_value"] or 1.0) or 1.0
    for case in updated.get("cases") or []:
        row = dict(case)
        ref = float(row.get("reference_median_ms") or 0.04)
        row["candidate_median_ms"] = float(f"{(ref / max(speedup, 1e-9)):.6f}")
        row["speedup"] = float(f"{speedup:.6f}")
        row["correct"] = not failed
        cases.append(row)
    if cases:
        updated["cases"] = cases
    updated["artifact_sha256"] = artifact_sha256({
        "diff_sha256": updated["diff_sha256"],
        "fixed_steps": updated["fixed_steps"],
        "metric_value": metric_text,
        "seed": updated["seed"],
        "track": updated["track"],
    })
    updated["hardware_verified"] = False
    updated["timing_backend"] = "dry-run"
    updated["dry_run"] = True
    updated["result_class"] = "simulated"
    return updated


def metric_for_candidate(source: str, kind: str) -> Optional[float]:
    text = source or ""
    if "SCDO_DRY_RUN_FAIL" in text:
        return 0.0
    if "SCDO_DRY_RUN_MISMATCH" in text:
        return 2.40 if kind == "TRAIN" else 1.05
    if "SCDO_DRY_RUN_IMPROVED" in text:
        return 1.35
    if text.strip() == SEED_KERNEL.strip():
        return 1.0
    return None


class DryRunKernelWorker:
    """Nebius dry-run worker with deterministic kernel-evolve metrics."""

    def __init__(self) -> None:
        self.backend = NebiusBackend(NebiusConfig(dry_run=True))
        self.network_calls = 0

    def run(self, job: Mapping[str, Any], *, node_id: str) -> DispatchResult:
        spec = self.backend.build(job)
        result = MockNebiusCloud(node_id).run(spec)
        source = job.get("diff") or ""
        kind = job.get("kind") or "TRAIN"
        forced = metric_for_candidate(source, kind)
        receipt = dict(result.receipt or {})
        if forced is not None:
            receipt = _override_metric(receipt, forced, failed="SCDO_DRY_RUN_FAIL" in source)
        logs = render_logs(receipt)
        return DispatchResult(
            mode=result.mode,
            network=False,
            state="COMPLETED" if receipt.get("status") == "ok" else "FAILED",
            nebius_job_id=result.nebius_job_id,
            spec=result.spec,
            spec_sha256=result.spec_sha256,
            receipt=receipt,
            logs=logs,
            argv=None,
        )

    def round_trip(
        self,
        train_job: Mapping[str, Any],
        verify_job: Mapping[str, Any],
        *,
        eps: float,
        train_node: str,
        verify_node: str,
    ) -> Dict[str, Any]:
        from nebius.jobdef import assert_independent

        train_spec = self.backend.build(train_job)
        verify_spec = self.backend.build(verify_job)
        assert_independent(train_spec, verify_spec)
        train = self.run(train_job, node_id=train_node)
        verify = self.run(verify_job, node_id=verify_node)
        verdict = compare_receipts(train.receipt, verify.receipt, eps)
        return {
            "verdict": verdict,
            "independent": True,
            "network_calls": 0,
            "train": train,
            "verify": verify,
        }


def candidate_sha256(source: str) -> str:
    return hashlib.sha256(source.encode("utf-8")).hexdigest()


def dumps_fixture() -> str:
    return json.dumps({
        "seed_sha256": candidate_sha256(SEED_KERNEL),
        "improved_sha256": candidate_sha256(IMPROVED_KERNEL),
        "mismatch_sha256": candidate_sha256(MISMATCH_KERNEL),
    }, indent=2)
