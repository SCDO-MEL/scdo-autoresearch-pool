"""Live dispatch through the Nosana CLI.

The command line is assembled from environment configuration. This module
never reads a wallet file and never puts a key, token, or market secret into
source. ``post`` runs only when dry-run is explicitly off.
"""
from __future__ import annotations

import math
import os
import re
import subprocess
import tempfile
from typing import Any, Dict, List, Mapping, Optional

from .cli_json import first_string, parse_cli_json
from .config import NosanaConfig, validate_wallet_path
from .errors import NosanaError
from .jobdef import definition_sha256, dumps
from .mock import DispatchResult
from .schema import validate_job_definition
from .solana import default_rpc_url, resolve_job_from_signature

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
_TX_KEYS = ("transaction_id", "transaction", "tx", "signature", "txid")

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
    if config.rpc_url:
        argv.extend(["--rpc", config.rpc_url])
    return argv


def _parse_cli_stdout(stdout: str) -> Dict[str, Any]:
    text = (stdout or "").strip()
    if not text:
        raise NosanaError("Nosana CLI returned empty output")
    payload = parse_cli_json(text, required=True)
    if not isinstance(payload, dict):
        raise NosanaError("Nosana CLI JSON output must be an object")
    return payload


def _job_id(payload: Mapping[str, Any]) -> Optional[str]:
    return first_string(dict(payload), _JOB_ID_KEYS)


def _transaction_id(payload: Optional[Mapping[str, Any]], blob: str = "") -> Optional[str]:
    if payload:
        found = first_string(dict(payload), _TX_KEYS)
        if found:
            return found
    match = re.search(
        r"(?:transaction(?:_id)?|signature|txid)\s*[:=]\s*([1-9A-HJ-NP-Za-km-z]{64,88})",
        blob or "",
        re.IGNORECASE,
    )
    if match:
        return match.group(1)
    return None


class CliNosanaDispatcher:
    """Post a job definition by shelling out to the Nosana CLI."""

    def post(
        self,
        definition: Mapping[str, Any],
        config: NosanaConfig,
        *,
        runner: Any = None,
        rpc_resolver: Any = None,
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
            stdout = completed.stdout or ""
            stderr = completed.stderr or ""
            combined = stdout + "\n" + stderr
            payload: Optional[Dict[str, Any]] = None
            try:
                payload = parse_cli_json(stdout, required=False) or parse_cli_json(stderr, required=False)
            except NosanaError:
                payload = None
            job_id = _job_id(payload) if payload else None
            tx_id = _transaction_id(payload, combined)
            crashed = completed.returncode != 0
            if not job_id and tx_id:
                resolver = rpc_resolver or resolve_job_from_signature
                rpc_url = default_rpc_url(config.network, config.rpc_url)
                job_id = resolver(tx_id, rpc_url)
            if not job_id:
                if crashed:
                    detail = redact(stderr + stdout)
                    raise NosanaError(f"Nosana CLI exited {completed.returncode}: {detail}")
                raise NosanaError("Nosana CLI JSON did not include a job id")
            if crashed and not tx_id and payload is None:
                detail = redact(stderr + stdout)
                raise NosanaError(f"Nosana CLI exited {completed.returncode}: {detail}")
            digest = definition_sha256(definition)
            state = "QUEUED"
            if payload:
                state = str(payload.get("status") or payload.get("state") or "QUEUED")
            return DispatchResult(
                mode="cli",
                network=True,
                state=state,
                nosana_job_id=job_id,
                definition=dict(definition),
                definition_sha256=digest,
                receipt=None,
                results={},
                logs=redact(stdout),
                argv=list(argv),
            )
        finally:
            tmp.cleanup()
