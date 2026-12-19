"""Deterministic local execution of a Nebius job spec.

The mock cloud and ``nebius_entry.py`` share this so a dry-run receipt and
the container log contract cannot drift. Nothing here opens a socket.
Dry-run receipts are labelled so they cannot be quoted as hardware results.
"""
from __future__ import annotations

import base64
import hashlib
import json
import os
import re
import sys
from typing import Any, Dict, Mapping

from .errors import NebiusError
from .schema import RECEIPT_SCHEMA

_ARTIFACT_FIELDS = ("diff_sha256", "fixed_steps", "metric_value", "seed", "track")
_RECEIPT_LINE = re.compile(r"SCDO_RECEIPT:\s*(\{.*\})")


def deterministic_metric(track: str, seed: int, diff_sha256: str, fixed_steps: int) -> str:
    """Stable 6-decimal metric. Same inputs always return the same text."""
    raw = f"{track}\n{int(seed)}\n{diff_sha256}\n{int(fixed_steps)}".encode("utf-8")
    unit = int.from_bytes(hashlib.sha256(raw).digest()[:8], "big") / float(2**64)
    if track in ("autoresearch", "autoresearch-mlx"):
        value = 0.9979 - 0.0001 - unit * 0.01
    elif track == "kernelbench":
        value = 1.0 + unit * 3.0
    elif track == "openevolve":
        value = 50.0 + unit * 40.0
    else:
        raise NebiusError(f"no dry-run metric for track {track!r}")
    return f"{value:.6f}"


def artifact_sha256(payload: Mapping[str, Any]) -> str:
    body = {key: payload[key] for key in _ARTIFACT_FIELDS}
    blob = json.dumps(body, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def _kernelbench_cases(speedup: float) -> list:
    cases = []
    shapes = (
        ("batch_size=1,hidden_size=4096", 0.042000),
        ("batch_size=8,hidden_size=4096", 0.081000),
        ("batch_size=32,hidden_size=4096", 0.210000),
    )
    for spec, reference_ms in shapes:
        candidate_ms = reference_ms / max(speedup, 1e-9)
        cases.append({
            "spec": spec,
            "correct": True,
            "speedup": float(f"{(reference_ms / candidate_ms):.6f}"),
            "reference_median_ms": reference_ms,
            "candidate_median_ms": float(f"{candidate_ms:.6f}"),
        })
    return cases


def receipt_from_env(
    env: Mapping[str, str],
    *,
    node_id: str,
    dry_run: bool,
) -> Dict[str, Any]:
    """Build a coordinator-compatible receipt from the job's environment."""
    required = (
        "SCDO_TRACK",
        "SEED",
        "FIXED_STEPS",
        "SCDO_DIFF_SHA256",
        "SCDO_KIND",
        "SCDO_DIFF_B64",
    )
    missing = [key for key in required if key not in env]
    if missing:
        raise NebiusError(f"job env missing {', '.join(missing)}")
    try:
        diff = base64.b64decode(env["SCDO_DIFF_B64"], validate=True).decode("utf-8")
    except (ValueError, UnicodeDecodeError) as exc:
        raise NebiusError(f"SCDO_DIFF_B64 is not valid: {exc}") from exc
    actual = hashlib.sha256(diff.encode("utf-8")).hexdigest()
    if actual != env["SCDO_DIFF_SHA256"]:
        raise NebiusError("SCDO_DIFF_B64 does not match SCDO_DIFF_SHA256")
    track = env["SCDO_TRACK"]
    seed = int(env["SEED"])
    steps = int(env["FIXED_STEPS"])
    metric_text = deterministic_metric(track, seed, env["SCDO_DIFF_SHA256"], steps)
    metric = float(metric_text)
    artifact = artifact_sha256({
        "diff_sha256": env["SCDO_DIFF_SHA256"],
        "fixed_steps": steps,
        "metric_value": metric_text,
        "seed": seed,
        "track": track,
    })
    metric_name = env.get("SCDO_METRIC_NAME") or "val_bpb"
    receipt: Dict[str, Any] = {
        "schema": RECEIPT_SCHEMA,
        "status": "ok",
        "error": None,
        "val_bpb": metric,
        "metric_value": metric,
        "metric_name": metric_name,
        "metric_direction": env.get("SCDO_METRIC_DIRECTION"),
        "steps_completed": steps,
        "fixed_steps": steps,
        "seed": seed,
        "diff_sha256": env["SCDO_DIFF_SHA256"],
        "artifact_sha256": artifact,
        "dataset_hash": env.get("SCDO_DATASET_HASH"),
        "track": track,
        "job_kind": env["SCDO_KIND"],
        "gpu_name": f"nebius-dry-run:{node_id}",
        "backend": "nebius",
        "dry_run": bool(dry_run),
        "result_class": "simulated",
        "hardware_verified": False,
        "timing_backend": "dry-run",
        "node_id": node_id,
    }
    if metric_name not in ("val_bpb", "metric_value"):
        receipt[metric_name] = metric
    if track == "kernelbench":
        receipt["speedup"] = metric
        receipt["correct"] = True
        receipt["cases"] = _kernelbench_cases(metric)
        receipt["sol_score"] = None
    return receipt


def render_logs(receipt: Mapping[str, Any]) -> str:
    """Stdout lines a live container is expected to print."""
    metric_text = f"{float(receipt['metric_value']):.6f}"
    line = json.dumps(receipt, sort_keys=True, separators=(",", ":"))
    return (
        f"SCDO_METRIC: {metric_text}\n"
        f"SCDO_STEPS: {int(receipt['steps_completed'])}\n"
        f"SCDO_DIFF_SHA256: {receipt['diff_sha256']}\n"
        f"SCDO_ARTIFACT_SHA256: {receipt['artifact_sha256']}\n"
        f"SCDO_RECEIPT: {line}\n"
    )


def extract_receipt(logs: str) -> Dict[str, Any]:
    match = _RECEIPT_LINE.search(logs or "")
    if not match:
        raise NebiusError("container logs did not include an SCDO_RECEIPT line")
    try:
        payload = json.loads(match.group(1))
    except json.JSONDecodeError as exc:
        raise NebiusError(f"SCDO_RECEIPT JSON is invalid: {exc}") from exc
    if not isinstance(payload, dict):
        raise NebiusError("SCDO_RECEIPT must be a JSON object")
    return payload


def main_from_environ(env: Mapping[str, str] | None = None) -> int:
    """Container entry: print the receipt, or refuse to invent one.

    ``SCDO_SIMULATE=1`` is injected by the local dry-run runner only. A posted
    job spec does not set it, so a live container cannot report a fabricated
    metric from this milestone's entrypoint.
    """
    environ = os.environ if env is None else env
    if environ.get("SCDO_SIMULATE") != "1":
        print(
            "nebius_entry: SCDO_SIMULATE is not set; refusing to emit a fabricated metric. "
            "Mount the track runtime to execute a live GPU job.",
            file=sys.stderr,
        )
        return 2
    try:
        receipt = receipt_from_env(
            environ,
            node_id=environ.get("SCDO_NODE_ID", "container"),
            dry_run=True,
        )
    except NebiusError as exc:
        print(f"nebius_entry: {exc}", file=sys.stderr)
        return 1
    sys.stdout.write(render_logs(receipt))
    return 0
