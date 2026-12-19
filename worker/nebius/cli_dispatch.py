"""Live dispatch through the Nebius AI Cloud CLI.

The command line is assembled from documented ``nebius ai job create`` flags
(CLI reference 2026-12-17): ``--name``, ``--image``, ``--container-command``,
``--args``, ``--env``, ``--gpu`` / ``--cpu``, ``--timeout``, ``--working-dir``,
``--shm-size``, ``--disk-size``, ``--restart-policy``, ``--async``, and
``--format json``. This module never reads a credential file and never puts
a key or token into source. ``post`` runs only when dry-run is explicitly off.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
from typing import Any, Dict, List, Mapping, Optional

from .config import NebiusConfig, validate_config_path
from .errors import NebiusError
from .jobdef import spec_sha256, timeout_duration
from .mock import DispatchResult
from .schema import validate_job_spec
from .simulate import extract_receipt

_PEM = re.compile(
    r"-----BEGIN [A-Z ]*PRIVATE KEY-----.*?-----END [A-Z ]*PRIVATE KEY-----",
    re.IGNORECASE | re.DOTALL,
)
_BEARER = re.compile(r"(Bearer\s+)[A-Za-z0-9._\-+=/]+", re.IGNORECASE)
_JOB_ID_KEYS = ("resource_id", "id", "job_id", "job")


def redact(text: str) -> str:
    """Drop PEM blocks and bearer tokens before an error string can be printed."""
    cleaned = _PEM.sub("[redacted-key]", text or "")
    cleaned = _BEARER.sub(r"\1[redacted]", cleaned)
    if len(cleaned) > 2000:
        return cleaned[-2000:]
    return cleaned


def build_create_argv(spec: Mapping[str, Any], config: NebiusConfig) -> List[str]:
    """Argv for ``nebius ai job create``. Does not execute anything."""
    validate_job_spec(spec)
    if config.config_path:
        validate_config_path(config.config_path)
    argv = [
        config.cli or "nebius",
        "ai",
        "job",
        "create",
        "--name",
        spec["name"],
        "--image",
        spec["image"],
        "--container-command",
        spec["container_command"],
        "--args",
        spec["args"],
        "--timeout",
        spec.get("timeout") or timeout_duration(int(spec["timeout_seconds"])),
        "--working-dir",
        spec["working_dir"],
        "--shm-size",
        spec["shm_size"],
        "--disk-size",
        spec["disk_size"],
        "--restart-policy",
        "never",
        "--async",
        "--format",
        "json",
    ]
    if spec.get("gpu"):
        argv.extend(["--gpu", spec["gpu"]])
    elif spec.get("cpu"):
        argv.extend(["--cpu", spec["cpu"]])
    else:
        raise NebiusError("job spec must set gpu or cpu")
    # --platform is mutually exclusive with --gpu/--cpu. Prefer the documented
    # hardware selector; only pass --platform when neither selector is set.
    if (spec.get("platform") or config.platform) and not spec.get("gpu") and not spec.get("cpu"):
        argv.extend(["--platform", str(spec.get("platform") or config.platform)])
    if config.project_id:
        argv.extend(["--parent-id", config.project_id])
    if config.config_path:
        argv.extend(["--config", config.config_path])
    for key in sorted(spec["env"]):
        argv.extend(["--env", f"{key}={spec['env'][key]}"])
    return argv


def build_get_argv(job_id: str, config: NebiusConfig) -> List[str]:
    argv = [config.cli or "nebius", "ai", "job", "get", job_id, "--format", "json"]
    if config.config_path:
        argv.extend(["--config", config.config_path])
    return argv


def build_logs_argv(job_id: str, config: NebiusConfig) -> List[str]:
    argv = [config.cli or "nebius", "ai", "job", "logs", job_id]
    if config.config_path:
        argv.extend(["--config", config.config_path])
    return argv


def _parse_cli_stdout(stdout: str) -> Dict[str, Any]:
    text = (stdout or "").strip()
    if not text:
        raise NebiusError("Nebius CLI returned empty output")
    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        start = text.rfind("{")
        end = text.rfind("}")
        if start < 0 or end <= start:
            raise NebiusError(
                "Nebius CLI output was not JSON; install a CLI that supports --format json"
            ) from None
        try:
            payload = json.loads(text[start:end + 1])
        except json.JSONDecodeError as exc:
            raise NebiusError(f"Nebius CLI output was not JSON: {exc}") from exc
    if not isinstance(payload, dict):
        raise NebiusError("Nebius CLI JSON output must be an object")
    return payload


def _job_id(payload: Mapping[str, Any]) -> str:
    for key in _JOB_ID_KEYS:
        value = payload.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    resource = payload.get("resource")
    if isinstance(resource, dict):
        for key in _JOB_ID_KEYS:
            value = resource.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()
        metadata = resource.get("metadata")
        if isinstance(metadata, dict):
            value = metadata.get("id")
            if isinstance(value, str) and value.strip():
                return value.strip()
    metadata = payload.get("metadata")
    if isinstance(metadata, dict):
        value = metadata.get("id")
        if isinstance(value, str) and value.strip():
            return value.strip()
    raise NebiusError("Nebius CLI JSON did not include a job id")


def _run_cli(argv: List[str], runner: Any, timeout: int) -> subprocess.CompletedProcess:
    run = runner or subprocess.run
    try:
        return run(argv, capture_output=True, text=True, timeout=timeout)
    except FileNotFoundError as exc:
        raise NebiusError(
            f"Nebius CLI not found at {argv[0]!r}; install the Nebius CLI or set NEBIUS_CLI"
        ) from exc
    except subprocess.TimeoutExpired as exc:
        raise NebiusError("Nebius CLI timed out") from exc


class CliNebiusDispatcher:
    """Create a Serverless AI job by shelling out to the Nebius CLI."""

    def post(
        self,
        spec: Mapping[str, Any],
        config: NebiusConfig,
        *,
        runner: Any = None,
        wait: bool = False,
        poll_seconds: int = 5,
        max_polls: int = 120,
    ) -> DispatchResult:
        if config.dry_run:
            raise NebiusError(
                "refusing live Nebius dispatch while NEBIUS_DRY_RUN is not 0"
            )
        validate_job_spec(spec)
        argv = build_create_argv(spec, config)
        completed = _run_cli(argv, runner, timeout=120)
        if completed.returncode != 0:
            detail = redact((completed.stderr or "") + (completed.stdout or ""))
            raise NebiusError(f"Nebius CLI exited {completed.returncode}: {detail}")
        payload = _parse_cli_stdout(completed.stdout or "")
        job_id = _job_id(payload)
        digest = spec_sha256(spec)
        receipt = None
        logs = redact(completed.stdout or "")
        state = str(payload.get("status") or payload.get("state") or "QUEUED")
        if wait:
            receipt, logs, state = self._wait_for_receipt(
                job_id, config, runner=runner, poll_seconds=poll_seconds, max_polls=max_polls
            )
        return DispatchResult(
            mode="cli",
            network=True,
            state=state,
            nebius_job_id=job_id,
            spec=dict(spec),
            spec_sha256=digest,
            receipt=receipt,
            logs=logs,
            argv=list(argv),
        )

    def _wait_for_receipt(
        self,
        job_id: str,
        config: NebiusConfig,
        *,
        runner: Any,
        poll_seconds: int,
        max_polls: int,
    ) -> tuple:
        import time

        last_state = "QUEUED"
        for _ in range(max(1, max_polls)):
            got = _run_cli(build_get_argv(job_id, config), runner, timeout=60)
            if got.returncode != 0:
                detail = redact((got.stderr or "") + (got.stdout or ""))
                raise NebiusError(f"Nebius CLI job get exited {got.returncode}: {detail}")
            payload = _parse_cli_stdout(got.stdout or "")
            last_state = str(
                payload.get("status")
                or payload.get("state")
                or (payload.get("status") if isinstance(payload.get("status"), str) else None)
                or "RUNNING"
            )
            status_obj = payload.get("status")
            if isinstance(status_obj, dict):
                last_state = str(status_obj.get("state") or status_obj.get("status") or last_state)
            if last_state.upper() in {"COMPLETED", "SUCCEEDED", "DONE", "FAILED", "ERROR", "CANCELLED"}:
                logs_run = _run_cli(build_logs_argv(job_id, config), runner, timeout=60)
                logs = redact((logs_run.stdout or "") + (logs_run.stderr or ""))
                if last_state.upper() in {"FAILED", "ERROR", "CANCELLED"}:
                    return (
                        {"status": "failed", "error": last_state, "metric_value": None},
                        logs,
                        last_state,
                    )
                receipt = extract_receipt(logs_run.stdout or "")
                return receipt, logs, last_state
            time.sleep(max(0, poll_seconds))
        raise NebiusError(f"Nebius job {job_id} did not finish after polling")
