"""Parse Nosana CLI stdout that mixes status lines with a JSON payload.

``@nosana/cli`` 1.0.133 ``--format json`` still prints human lines such as
``Using default solana RPC`` and ``retrieving job...`` around the JSON
object. Callers must not ``json.loads`` the raw stdout.
"""
from __future__ import annotations

import json
import re
from typing import Any, Dict, Iterable, List, Optional

from .errors import NosanaError

_ANSI = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]|\x1b\].*?(?:\x07|\x1b\\)")
_PREFERRED_KEYS = (
    "job",
    "job_id",
    "id",
    "address",
    "transaction_id",
    "transaction",
    "tx",
    "signature",
    "status",
    "state",
    "ipfsResult",
    "ipfs_result",
    "logs",
)


def strip_cli_noise(text: str) -> str:
    """Drop ANSI cursor/spinner sequences the CLI emits on a TTY or pipe."""
    return _ANSI.sub("", text or "")


def _scan_json_values(text: str) -> List[Any]:
    decoder = json.JSONDecoder()
    found: List[Any] = []
    idx = 0
    length = len(text)
    while idx < length:
        char = text[idx]
        if char not in "{[":
            idx += 1
            continue
        try:
            value, end = decoder.raw_decode(text, idx)
        except json.JSONDecodeError:
            idx += 1
            continue
        found.append(value)
        idx = max(end, idx + 1)
    return found


def extract_json_objects(text: str) -> List[Dict[str, Any]]:
    """Return every JSON object found in ``text``, ignoring surrounding noise."""
    cleaned = strip_cli_noise(text)
    objects: List[Dict[str, Any]] = []
    stripped = cleaned.strip()
    if stripped:
        try:
            payload = json.loads(stripped)
        except json.JSONDecodeError:
            payload = None
        if isinstance(payload, dict):
            return [payload]
        if isinstance(payload, list):
            objects.extend(item for item in payload if isinstance(item, dict))
            if objects:
                return objects
    for value in _scan_json_values(cleaned):
        if isinstance(value, dict):
            objects.append(value)
        elif isinstance(value, list):
            objects.extend(item for item in value if isinstance(item, dict))
    if objects:
        return objects
    # Pretty-printed JSON may be split across lines with status text around it.
    lines = [line.strip() for line in cleaned.splitlines() if line.strip()]
    blob_lines: List[str] = []
    collecting = False
    for line in lines:
        if not collecting and (line.startswith("{") or line.startswith("[")):
            collecting = True
            blob_lines = [line]
        elif collecting:
            blob_lines.append(line)
        if collecting:
            candidate = "\n".join(blob_lines)
            try:
                payload = json.loads(candidate)
            except json.JSONDecodeError:
                continue
            collecting = False
            blob_lines = []
            if isinstance(payload, dict):
                objects.append(payload)
            elif isinstance(payload, list):
                objects.extend(item for item in payload if isinstance(item, dict))
    return objects


def _score(payload: Dict[str, Any]) -> int:
    return sum(1 for key in _PREFERRED_KEYS if key in payload)


def parse_cli_json(stdout: str, *, required: bool = True) -> Optional[Dict[str, Any]]:
    """Return the CLI JSON object, preferring payloads with job/status keys."""
    objects = extract_json_objects(stdout or "")
    if not objects:
        if required:
            raise NosanaError(
                "Nosana CLI output was not JSON; install a CLI that supports --format json"
            )
        return None
    ranked = sorted(enumerate(objects), key=lambda item: (_score(item[1]), item[0]))
    return ranked[-1][1]


def first_string(payload: Dict[str, Any], keys: Iterable[str]) -> Optional[str]:
    for key in keys:
        value = payload.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return None
