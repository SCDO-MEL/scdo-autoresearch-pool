"""Deterministic local execution of a Nosana job definition.

The mock market and ``nosana_entry.py`` share this so a dry-run receipt and
the container log contract cannot drift. Nothing here opens a socket.
"""
from __future__ import annotations

import base64
import hashlib
import json
import os
import re
import sys
from typing import Any, Dict, Mapping

from .errors import NosanaError
from .schema import RECEIPT_SCHEMA

_ARTIFACT_FIELDS = ("diff_sha256", "fixed_steps", "metric_value", "seed", "track")


def deterministic_metric(track: str, seed: int, diff_sha256: str, fixed_steps: int) -> str:
    """Stable 6-decimal metric. Same inputs always return the same text."""
    raw = f"{track}\n{int(seed)}\n{diff_sha256}\n{int(fixed_steps)}".encode("utf-8")
    unit = int.from_bytes(hashlib.sha256(raw).digest()[:8], "big") / float(2**64)
    if track in ("autoresearch", "autoresearch-mlx"):
        # Just under the usual ~0.9979 val_bpb baseline so a dry-run TRAIN
        # beats an unset SOTA when the coordinator audits it.
        value = 0.9979 - 0.0001 - unit * 0.01
    elif track == "kernelbench":
        value = 1.0 + unit * 3.0
    elif track == "openevolve":
        value = 50.0 + unit * 40.0
    else:
        raise NosanaError(f"no dry-run metric for track {track!r}")
    return f"{value:.6f}"


def artifact_sha256(payload: Mapping[str, Any]) -> str:
    body = {key: payload[key] for key in _ARTIFACT_FIELDS}
    blob = json.dumps(body, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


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
        raise NosanaError(f"job env missing {', '.join(missing)}")
    try:
        diff = base64.b64decode(env["SCDO_DIFF_B64"], validate=True).decode("utf-8")
    except (ValueError, UnicodeDecodeError) as exc:
        raise NosanaError(f"SCDO_DIFF_B64 is not valid: {exc}") from exc
    actual = hashlib.sha256(diff.encode("utf-8")).hexdigest()
    if actual != env["SCDO_DIFF_SHA256"]:
        raise NosanaError("SCDO_DIFF_B64 does not match SCDO_DIFF_SHA256")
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
        "gpu_name": f"nosana-dry-run:{node_id}",
        "backend": "nosana",
        "dry_run": bool(dry_run),
        "node_id": node_id,
    }
    if metric_name not in ("val_bpb", "metric_value"):
        receipt[metric_name] = metric
    return receipt


def render_logs(receipt: Mapping[str, Any]) -> str:
    """Stdout lines the job definition's ``results`` regexes extract."""
    metric_text = f"{float(receipt['metric_value']):.6f}"
    line = json.dumps(receipt, sort_keys=True, separators=(",", ":"))
    return (
        f"SCDO_METRIC: {metric_text}\n"
        f"SCDO_STEPS: {int(receipt['steps_completed'])}\n"
        f"SCDO_DIFF_SHA256: {receipt['diff_sha256']}\n"
        f"SCDO_ARTIFACT_SHA256: {receipt['artifact_sha256']}\n"
        f"SCDO_RECEIPT: {line}\n"
    )


def extract_results(logs: str, results_spec: Mapping[str, Any]) -> Dict[str, str]:
    """Apply a Nosana ``results`` block to container logs."""
    found: Dict[str, str] = {}
    for key, spec in results_spec.items():
        pattern = spec if isinstance(spec, str) else spec.get("regex")
        if not isinstance(pattern, str):
            raise NosanaError(f"results.{key} has no regex")
        match = re.search(pattern, logs)
        if not match:
            raise NosanaError(f"results regex {key!r} did not match container logs")
        found[key] = match.group(1) if match.groups() else match.group(0)
    return found


def main_from_environ(env: Mapping[str, str] | None = None) -> int:
    """Container entry: simulate, run live, or refuse to invent a metric.

    ``SCDO_SIMULATE=1`` is injected by the local dry-run runner only.
    ``SCDO_LIVE=1`` is baked into the worker image and is never placed in a
    posted job definition. With neither flag the entry exits 2.
    """
    environ = os.environ if env is None else env
    if environ.get("SCDO_SIMULATE") == "1":
        try:
            receipt = receipt_from_env(
                environ,
                node_id=environ.get("SCDO_NODE_ID", "container"),
                dry_run=True,
            )
        except NosanaError as exc:
            print(f"nosana_entry: {exc}", file=sys.stderr)
            return 1
        sys.stdout.write(render_logs(receipt))
        return 0
    if environ.get("SCDO_LIVE") == "1":
        from .live import main_from_environ as live_main
        return live_main(environ)
    print(
        "nosana_entry: SCDO_SIMULATE is not set and SCDO_LIVE is not set; "
        "refusing to emit a fabricated metric. "
        "Set SCDO_LIVE=1 in the worker image to execute a live GPU job.",
        file=sys.stderr,
    )
    return 2
