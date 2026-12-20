"""Live container execution for a posted Nosana job.

``SCDO_LIVE=1`` is baked into the worker image. It is never written into a
posted job definition. The entry decodes ``SCDO_DIFF_B64``, checks
``SCDO_DIFF_SHA256``, runs the existing track adapter, and prints the same
regex-parseable receipt lines the dry-run market uses — with ``dry_run: false``.
"""
from __future__ import annotations

import base64
import hashlib
import json
import os
import socket
import sys
from typing import Any, Dict, Mapping, Optional

from .errors import NosanaError
from .schema import RECEIPT_SCHEMA
from .simulate import artifact_sha256, render_logs

_WORKER = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _WORKER not in sys.path:
    sys.path.insert(0, _WORKER)

from tracks import get_adapter  # noqa: E402
from tracks.base import TrackError  # noqa: E402


def decode_and_verify_diff(env: Mapping[str, str]) -> str:
    required = ("SCDO_DIFF_B64", "SCDO_DIFF_SHA256")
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
    return diff


def _track_config(env: Mapping[str, str]) -> Dict[str, Any]:
    """Decode track config from base64 first, then raw JSON.

    Nosana's container env serializer can strip or mangle quotes in
    ``SCDO_TRACK_CONFIG``. ``SCDO_TRACK_CONFIG_B64`` is the safe transport.
    Raw JSON remains accepted so older job definitions still run.
    """
    raw_b64 = env.get("SCDO_TRACK_CONFIG_B64")
    if raw_b64:
        try:
            raw = base64.b64decode(raw_b64, validate=True).decode("utf-8")
        except (ValueError, UnicodeDecodeError) as exc:
            raise NosanaError(f"SCDO_TRACK_CONFIG_B64 is not valid: {exc}") from exc
        source = "SCDO_TRACK_CONFIG_B64"
    else:
        raw = env.get("SCDO_TRACK_CONFIG") or "{}"
        source = "SCDO_TRACK_CONFIG"
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise NosanaError(f"{source} is not JSON: {exc}") from exc
    if not isinstance(parsed, dict):
        raise NosanaError(f"{source} must be a JSON object")
    return parsed


def job_from_env(env: Mapping[str, str], diff: str) -> Dict[str, Any]:
    required = (
        "SCDO_TRACK",
        "SEED",
        "FIXED_STEPS",
        "SCDO_KIND",
        "SCDO_DIFF_SHA256",
    )
    missing = [key for key in required if key not in env]
    if missing:
        raise NosanaError(f"job env missing {', '.join(missing)}")
    job_id = int(env.get("SCDO_JOB_ID") or 0)
    return {
        "id": job_id,
        "job_id": job_id,
        "campaign_id": int(env.get("SCDO_CAMPAIGN_ID") or 0),
        "kind": env["SCDO_KIND"],
        "track": env["SCDO_TRACK"],
        "diff": diff,
        "diff_sha256": env["SCDO_DIFF_SHA256"],
        "fixed_steps": int(env["FIXED_STEPS"]),
        "seed": int(env["SEED"]),
        "dataset_hash": env.get("SCDO_DATASET_HASH"),
        "metric_name": env.get("SCDO_METRIC_NAME"),
        "metric_direction": env.get("SCDO_METRIC_DIRECTION"),
        "timeout_seconds": int(env.get("SCDO_TIMEOUT_SECONDS") or 3600),
        "track_config": _track_config(env),
    }


def adapter_cfg(env: Mapping[str, str], job: Mapping[str, Any]) -> Dict[str, Any]:
    """Config for the in-container track adapter. Already inside the image."""
    timeout = int(job.get("timeout_seconds") or env.get("SCDO_TIMEOUT_SECONDS") or 3600)
    # Honour explicit test/dry switches, but a live GPU image does not set them.
    dry = env.get("WORKER_DRY_RUN") == "1" or env.get("AUTORESEARCH_DRY_RUN") == "1"
    repo = (
        env.get("AUTORESEARCH_REPO")
        or env.get("SCDO_AUTORESEARCH_REPO")
        or "/opt/autoresearch"
    )
    return {
        "repo": repo,
        "mlx_repo": env.get("AUTORESEARCH_MLX_REPO") or repo,
        "dataset_cache": env.get("DATASET_CACHE") or os.path.expanduser("~/.cache/autoresearch"),
        "dataset_hash": env.get("DATASET_HASH") or env.get("SCDO_DATASET_HASH"),
        "image": env.get("IMAGE") or "",
        "gpus": env.get("GPUS") or "device=0",
        "memory": env.get("MEMORY_LIMIT") or "24g",
        "pids": env.get("PIDS_LIMIT") or "4096",
        "timeout": timeout,
        "dry_run": dry,
        "native": True,
        "python": env.get("WORKER_PYTHON") or sys.executable,
        "kernelbench_repo": env.get("KERNELBENCH_REPO") or "",
        "openevolve_repo": env.get("OPENEVOLVE_REPO") or "",
        # Host-side isolation flags stay opt-in. The published Nosana images
        # bake them because the container is the sandbox; a host process
        # running this entry still needs the operator to set them.
        "allow_host_evaluator": env.get("WORKER_ALLOW_HOST_EVALUATOR") == "1",
        "allow_unsandboxed": env.get("WORKER_ALLOW_UNSANDBOXED") == "1",
    }


def _node_id(env: Mapping[str, str]) -> str:
    return (
        env.get("SCDO_NODE_ID")
        or env.get("NOSANA_NODE_ID")
        or env.get("HOSTNAME")
        or socket.gethostname()
        or "container"
    )


def normalize_live_receipt(
    receipt: Mapping[str, Any],
    job: Mapping[str, Any],
    env: Mapping[str, str],
) -> Dict[str, Any]:
    out = dict(receipt)
    metric = out.get("metric_value", out.get("val_bpb"))
    if metric is None:
        raise NosanaError("live adapter receipt missing metric_value")
    metric = float(metric)
    steps = int(out.get("steps_completed") or job["fixed_steps"])
    metric_text = f"{metric:.6f}"
    artifact = out.get("artifact_sha256") or out.get("content_hash")
    if not artifact:
        artifact = artifact_sha256({
            "diff_sha256": job["diff_sha256"],
            "fixed_steps": steps,
            "metric_value": metric_text,
            "seed": int(job["seed"]),
            "track": job["track"],
        })
    out.update({
        "schema": out.get("schema") or RECEIPT_SCHEMA,
        "status": out.get("status") or "ok",
        "val_bpb": metric,
        "metric_value": metric,
        "metric_name": job.get("metric_name") or out.get("metric_name"),
        "metric_direction": job.get("metric_direction") or out.get("metric_direction"),
        "steps_completed": steps,
        "fixed_steps": int(job["fixed_steps"]),
        "seed": int(job["seed"]),
        "diff_sha256": job["diff_sha256"],
        "artifact_sha256": artifact,
        "dataset_hash": job.get("dataset_hash"),
        "track": job["track"],
        "job_kind": job["kind"],
        "backend": "nosana",
        "dry_run": False,
        "node_id": _node_id(env),
        "gpu_name": out.get("gpu_name") or f"nosana-live:{_node_id(env)}",
    })
    return out


def run_live(env: Optional[Mapping[str, str]] = None) -> Dict[str, Any]:
    environ = os.environ if env is None else env
    diff = decode_and_verify_diff(environ)
    job = job_from_env(environ, diff)
    try:
        adapter = get_adapter(str(job["track"]))
    except TrackError as exc:
        raise NosanaError(str(exc)) from exc
    receipt = adapter.run(dict(job), adapter_cfg(environ, job))
    if not isinstance(receipt, dict):
        raise NosanaError("track adapter returned a non-object receipt")
    if receipt.get("status") == "failed":
        raise NosanaError(receipt.get("error") or "track adapter failed")
    return normalize_live_receipt(receipt, job, environ)


def main_from_environ(env: Optional[Mapping[str, str]] = None) -> int:
    environ = os.environ if env is None else env
    try:
        receipt = run_live(environ)
    except NosanaError as exc:
        print(f"nosana_entry: {exc}", file=sys.stderr)
        return 1
    sys.stdout.write(render_logs(receipt))
    return 0
