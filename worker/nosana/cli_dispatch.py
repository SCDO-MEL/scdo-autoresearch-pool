"""Live dispatch through the Nosana CLI.

The command line is assembled from environment configuration. This module
never reads a wallet file and never puts a key, token, or market secret into
source. ``post`` runs only when dry-run is explicitly off.
"""
from __future__ import annotations

import json
import math
import os
import re
import subprocess
import tempfile
from typing import Any, Dict, List, Mapping, Optional

from .config import NosanaConfig, validate_wallet_path
from .errors import NosanaError
from .jobdef import definition_sha256, dumps
from .mock import DispatchResult
from .schema import validate_job_definition

_PEM = re.compile(
    r"-----BEGIN [A-Z ]*PRIVATE KEY-----.*?-----END [A-Z ]*PRIVATE KEY-----",
    re.IGNORECASE | re.DOTALL,
)
_BEARER = re.compile(r"(Bearer\s+)[A-Za-z0-9._\-+=/]+", re.IGNORECASE)
_JSON_SECRET = re.compile(
    r'("(?:private[_-]?key|secret|password|api[_-]?key|token)"\s*:\s*")[^"]+(")',
    re.IGNORECASE,
)
_JOB_ID_KEYS = ("job", "job_id", "id", "address")


def redact(text: str) -> str:
    """Drop PEM blocks, bearer tokens, and secret JSON fields before printing."""
    cleaned = _PEM.sub("[redacted-key]", text or "")
    cleaned = _BEARER.sub(r"\1[redacted]", cleaned)
    cleaned = _JSON_SECRET.sub(r"\1[redacted]\2", cleaned)
    if len(cleaned) > 4000:
        return cleaned[-4000:]
    return cleaned


def timeout_minutes(timeout_seconds: int) -> int:
    if timeout_seconds <= 0:
        raise NosanaError("timeout must be > 0")
    return max(1, int(math.ceil(timeout_seconds / 60.0)))


def build_post_argv(
    definition_path: str,
    config: NosanaConfig,
    timeout_seconds: int,
) -> List[str]:
    """Argv for ``nosana job post``. Does not execute anything."""
    if not config.market:
        raise NosanaError(
            "NOSANA_MARKET is required for live dispatch (market slug or address from `nosana market list`)"
        )
    if config.wallet:
        validate_wallet_path(config.wallet)
    argv = [
        config.cli or "nosana",
        "job",
        "post",
        "--file",
        definition_path,
        "--market",
        config.market,
        "--timeout",
        str(timeout_minutes(timeout_seconds)),
        "--format",
        "json",
    ]
    if config.network:
        argv.extend(["--network", config.network])
    if config.wallet:
        argv.extend(["--wallet", config.wallet])
    return argv


def _parse_cli_stdout(stdout: str) -> Dict[str, Any]:
    text = (stdout or "").strip()
    if not text:
        raise NosanaError("Nosana CLI returned empty output")
    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        start = text.rfind("{")
        end = text.rfind("}")
        if start < 0 or end <= start:
            raise NosanaError(
                "Nosana CLI output was not JSON; install a CLI that supports --format json"
            ) from None
        try:
            payload = json.loads(text[start:end + 1])
        except json.JSONDecodeError as exc:
            raise NosanaError(f"Nosana CLI output was not JSON: {exc}") from exc
    if not isinstance(payload, dict):
        raise NosanaError("Nosana CLI JSON output must be an object")
    return payload


def _job_id(payload: Mapping[str, Any]) -> str:
    for key in _JOB_ID_KEYS:
        value = payload.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    raise NosanaError("Nosana CLI JSON did not include a job id")


class CliNosanaDispatcher:
    """Post a job definition by shelling out to the Nosana CLI."""

    def post(
        self,
        definition: Mapping[str, Any],
        config: NosanaConfig,
        *,
        runner: Any = None,
    ) -> DispatchResult:
        if config.dry_run:
            raise NosanaError(
                "refusing live Nosana dispatch while NOSANA_DRY_RUN is not 0"
            )
        if not config.wallet:
            raise NosanaError("NOSANA_WALLET path is required for live dispatch")
        validate_job_definition(definition)
        scdo = definition.get("meta", {}).get("scdo")
        if isinstance(scdo, dict) and "timeout_seconds" in scdo:
            timeout_seconds = int(scdo["timeout_seconds"])
        else:
            timeout_seconds = int(config.timeout_seconds)
        tmp = tempfile.TemporaryDirectory(prefix="scdo-nosana-")
        try:
            path = os.path.join(tmp.name, "job-definition.json")
            with open(path, "w", encoding="utf-8") as handle:
                handle.write(dumps(definition))
            argv = build_post_argv(path, config, timeout_seconds)
            run = runner or subprocess.run
            try:
                completed = run(
                    argv,
                    capture_output=True,
                    text=True,
                    timeout=120,
                )
            except FileNotFoundError as exc:
                raise NosanaError(
                    f"Nosana CLI not found at {config.cli!r}; install @nosana/cli or set NOSANA_CLI"
                ) from exc
            except subprocess.TimeoutExpired as exc:
                raise NosanaError("Nosana CLI timed out posting the job definition") from exc
            if completed.returncode != 0:
                detail = redact((completed.stderr or "") + (completed.stdout or ""))
                raise NosanaError(f"Nosana CLI exited {completed.returncode}: {detail}")
            payload = _parse_cli_stdout(completed.stdout or "")
            digest = definition_sha256(definition)
            return DispatchResult(
                mode="cli",
                network=True,
                state=str(payload.get("status") or "QUEUED"),
                nosana_job_id=_job_id(payload),
                definition=dict(definition),
                definition_sha256=digest,
                receipt=None,
                results={},
                logs=redact(completed.stdout or ""),
                argv=list(argv),
            )
        finally:
            tmp.cleanup()
