"""Poll Nosana job status and collect container logs.

Live mode shells out to the Nosana CLI (``job get``, then ``job logs`` /
``job download`` when those subcommands exist). ``@nosana/cli`` 1.0.133 has
no ``job logs``, and ``job download`` takes an IPFS CID and rejects
``--wallet``, so this client falls back to the Nosana jobs API and public
IPFS gateways. Dry-run never constructs this client.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Mapping, Optional

from .cli_dispatch import redact
from .cli_json import parse_cli_json
from .config import NosanaConfig
from .errors import NosanaError
from .results import logs_from_job_api, logs_from_result
from .simulate import extract_results

STATES = ("QUEUED", "RUNNING", "COMPLETED", "FAILED", "TIMEOUT")
TERMINAL = frozenset({"COMPLETED", "FAILED", "TIMEOUT"})

_STATE_MAP = {
    "queued": "QUEUED",
    "queue": "QUEUED",
    "pending": "QUEUED",
    "posted": "QUEUED",
    "accepted": "QUEUED",
    "running": "RUNNING",
    "started": "RUNNING",
    "in_progress": "RUNNING",
    "in-progress": "RUNNING",
    "processing": "RUNNING",
    "completed": "COMPLETED",
    "complete": "COMPLETED",
    "success": "COMPLETED",
    "succeeded": "COMPLETED",
    "done": "COMPLETED",
    "failed": "FAILED",
    "fail": "FAILED",
    "error": "FAILED",
    "crashed": "FAILED",
    "dropout": "FAILED",
    "dropped": "FAILED",
    "offline": "FAILED",
    "timeout": "TIMEOUT",
    "timed_out": "TIMEOUT",
    "timedout": "TIMEOUT",
    "expired": "TIMEOUT",
}

_NODE_KEYS = ("node_id", "nodeId", "node", "host", "host_id", "worker")
_LOG_KEYS = ("logs", "log", "stdout", "output", "result")
_DROPOUT = re.compile(r"\b(dropout|dropped|node.?offline|host.?lost|disconnected)\b", re.I)

Runner = Callable[..., Any]
Sleeper = Callable[[float], None]
Clock = Callable[[], float]


def normalize_state(raw: Any) -> str:
    """Map a CLI/status string onto the five bridge states."""
    if raw is None:
        raise NosanaError("job status is missing")
    text = str(raw).strip()
    if not text:
        raise NosanaError("job status is missing")
    key = text.lower().replace(" ", "_")
    if text.upper() in STATES:
        return text.upper()
    mapped = _STATE_MAP.get(key)
    if mapped:
        return mapped
    raise NosanaError(f"unrecognized Nosana job state {text!r}")


def extract_node_id(payload: Mapping[str, Any]) -> Optional[str]:
    for key in _NODE_KEYS:
        value = payload.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
        if isinstance(value, Mapping):
            nested = extract_node_id(value)
            if nested:
                return nested
    return None


def _parse_json_object(text: str) -> Optional[Dict[str, Any]]:
    return parse_cli_json(text or "", required=False)


def logs_from_cli_output(stdout: str) -> str:
    """Accept raw log text or a JSON wrapper from ``nosana job logs``."""
    text = stdout or ""
    payload = _parse_json_object(text)
    if payload is None:
        return text
    for key in _LOG_KEYS:
        value = payload.get(key)
        if isinstance(value, str):
            return value
        if isinstance(value, list) and all(isinstance(item, str) for item in value):
            return "\n".join(value)
    return text


@dataclass
class JobStatus:
    nosana_job_id: str
    state: str
    node_id: Optional[str] = None
    raw: Dict[str, Any] = field(default_factory=dict)
    dropout: bool = False

    @property
    def terminal(self) -> bool:
        return self.state in TERMINAL


def status_from_payload(nosana_job_id: str, payload: Mapping[str, Any]) -> JobStatus:
    raw_state = payload.get("status", payload.get("state"))
    state = normalize_state(raw_state)
    node_id = extract_node_id(payload)
    blob = json.dumps(payload, default=str)
    dropout = bool(_DROPOUT.search(blob)) or str(raw_state).lower() in {
        "dropout", "dropped", "offline",
    }
    if dropout and state not in TERMINAL:
        state = "FAILED"
    return JobStatus(
        nosana_job_id=nosana_job_id,
        state=state,
        node_id=node_id,
        raw=dict(payload),
        dropout=dropout,
    )


class CliJobClient:
    """``nosana job get`` / ``logs`` / ``download`` with an injectable runner."""

    def __init__(
        self,
        config: NosanaConfig,
        *,
        runner: Optional[Runner] = None,
        sleeper: Optional[Sleeper] = None,
        clock: Optional[Clock] = None,
        poll_seconds: float = 5.0,
        api_logs: Optional[Callable[[str], str]] = None,
    ) -> None:
        self.config = config
        self.runner = runner or subprocess.run
        self.sleeper = sleeper or time.sleep
        self.clock = clock or time.monotonic
        self.api_logs = api_logs or logs_from_job_api
        if poll_seconds < 0:
            raise NosanaError("poll interval must be >= 0")
        self.poll_seconds = float(poll_seconds)

    def _argv(self, *parts: str, wallet: bool = True) -> List[str]:
        argv = [self.config.cli or "nosana", "job", *parts]
        if self.config.network:
            argv.extend(["--network", self.config.network])
        if wallet and self.config.wallet:
            argv.extend(["--wallet", self.config.wallet])
        if self.config.rpc_url:
            argv.extend(["--rpc", self.config.rpc_url])
        return argv

    def _run(self, argv: List[str], timeout: float = 60.0) -> str:
        try:
            completed = self.runner(
                argv,
                capture_output=True,
                text=True,
                timeout=timeout,
            )
        except FileNotFoundError as exc:
            raise NosanaError(
                f"Nosana CLI not found at {self.config.cli!r}; install @nosana/cli or set NOSANA_CLI"
            ) from exc
        except subprocess.TimeoutExpired as exc:
            raise NosanaError(f"Nosana CLI timed out: {' '.join(argv[:4])}") from exc
        stdout = redact(completed.stdout or "")
        stderr = redact(completed.stderr or "")
        if completed.returncode != 0:
            detail = (stderr + stdout).strip() or f"exit {completed.returncode}"
            raise NosanaError(f"Nosana CLI exited {completed.returncode}: {detail}")
        return stdout

    def get(self, nosana_job_id: str) -> JobStatus:
        if not nosana_job_id:
            raise NosanaError("nosana job id is required")
        argv = self._argv("get", nosana_job_id, "--format", "json")
        stdout = self._run(argv)
        payload = _parse_json_object(stdout)
        if payload is None:
            raise NosanaError("Nosana job get output was not JSON")
        return status_from_payload(nosana_job_id, payload)

    def logs(self, nosana_job_id: str) -> str:
        if not nosana_job_id:
            raise NosanaError("nosana job id is required")
        try:
            stdout = self._run(self._argv("logs", nosana_job_id))
            text = logs_from_cli_output(stdout)
            if text.strip():
                return redact(text)
        except NosanaError:
            pass
        ipfs_cid = None
        try:
            status = self.get(nosana_job_id)
            raw = status.raw or {}
            ipfs_cid = raw.get("ipfsResult") or raw.get("ipfs_result") or raw.get("ipfs")
        except NosanaError:
            ipfs_cid = None
        if isinstance(ipfs_cid, str) and ipfs_cid.strip():
            try:
                # 1.0.133: ``job download <ipfs> [path]`` and no ``--wallet``.
                stdout = self._run(self._argv("download", ipfs_cid.strip(), wallet=False))
                text = logs_from_cli_output(stdout)
                if text.strip() and ("SCDO_RECEIPT" in text or text.strip().startswith("{")):
                    parsed = _parse_json_object(text)
                    if parsed is not None:
                        extracted = logs_from_result(parsed)
                        if extracted.strip():
                            return redact(extracted)
                    if "SCDO_RECEIPT" in text:
                        return redact(text)
            except NosanaError:
                pass
        try:
            stdout = self._run(self._argv("download", nosana_job_id, wallet=False))
            text = logs_from_cli_output(stdout)
            if text.strip():
                return redact(text)
        except NosanaError:
            pass
        return redact(self.api_logs(nosana_job_id))

    def wait(
        self,
        nosana_job_id: str,
        *,
        timeout_seconds: float,
        poll_seconds: Optional[float] = None,
    ) -> JobStatus:
        """Poll until a terminal state or the walltime deadline."""
        if timeout_seconds <= 0:
            raise NosanaError("timeout must be > 0")
        interval = self.poll_seconds if poll_seconds is None else float(poll_seconds)
        if interval < 0:
            raise NosanaError("poll interval must be >= 0")
        deadline = self.clock() + float(timeout_seconds)
        last: Optional[JobStatus] = None
        while True:
            last = self.get(nosana_job_id)
            if last.terminal:
                return last
            remaining = deadline - self.clock()
            if remaining <= 0:
                return JobStatus(
                    nosana_job_id=nosana_job_id,
                    state="TIMEOUT",
                    node_id=last.node_id,
                    raw=last.raw,
                    dropout=last.dropout,
                )
            self.sleeper(min(interval, remaining) if interval else 0.0)


def parse_job_logs(logs: str, results_spec: Mapping[str, Any]) -> Dict[str, str]:
    """Apply the job definition's ``results`` regexes to collected logs."""
    return extract_results(redact(logs or ""), results_spec)


def receipt_from_parsed(parsed: Mapping[str, str], logs: str) -> Dict[str, Any]:
    """Build a coordinator receipt from regex extracts. Partial logs are invalid."""
    try:
        receipt = json.loads(parsed["scdo_receipt"])
    except (KeyError, json.JSONDecodeError) as exc:
        raise NosanaError(f"SCDO_RECEIPT is not JSON: {exc}") from exc
    if not isinstance(receipt, dict):
        raise NosanaError("SCDO_RECEIPT must be a JSON object")
    if receipt.get("status") != "ok":
        raise NosanaError("partial or failed run is not a valid result")
    try:
        metric = float(parsed["metric_value"])
        steps = int(parsed["steps_completed"])
    except (KeyError, TypeError, ValueError) as exc:
        raise NosanaError(f"parsed logs missing metric or steps: {exc}") from exc
    if receipt.get("metric_value") is not None and abs(float(receipt["metric_value"]) - metric) > 1e-9:
        raise NosanaError("parsed metric_value does not match SCDO_RECEIPT")
    if receipt.get("steps_completed") is not None and int(receipt["steps_completed"]) != steps:
        raise NosanaError("parsed steps_completed does not match SCDO_RECEIPT")
    if parsed.get("diff_sha256") and receipt.get("diff_sha256") not in (None, parsed["diff_sha256"]):
        raise NosanaError("parsed diff_sha256 does not match SCDO_RECEIPT")
    receipt["metric_value"] = metric
    receipt["val_bpb"] = metric
    receipt["steps_completed"] = steps
    receipt["diff_sha256"] = parsed.get("diff_sha256") or receipt.get("diff_sha256")
    receipt["artifact_sha256"] = parsed.get("artifact_sha256") or receipt.get("artifact_sha256")
    if not receipt.get("diff_sha256") or not receipt.get("artifact_sha256"):
        raise NosanaError("parsed logs missing diff or artifact hash")
    _ = logs  # logs are already regex-checked; kept for future artifact stores
    return receipt


def poll_seconds_from_env(environ: Optional[Mapping[str, str]] = None) -> float:
    env = os.environ if environ is None else environ
    raw = env.get("NOSANA_POLL_SECONDS")
    if raw is None or raw == "":
        return 5.0
    try:
        value = float(raw)
    except (TypeError, ValueError):
        raise NosanaError("NOSANA_POLL_SECONDS must be a number") from None
    if value < 0:
        raise NosanaError("NOSANA_POLL_SECONDS must be >= 0")
    return value
