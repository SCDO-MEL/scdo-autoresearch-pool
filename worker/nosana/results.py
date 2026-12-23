"""Fetch Nosana job results when ``@nosana/cli`` 1.0.133 cannot.

That CLI has no ``job logs`` subcommand, and ``job download <ipfs>`` rejects
``--wallet``. Fall back to ``https://api.nosana.com/jobs/<job>`` for
``ipfsResult``, then download the result JSON from public IPFS gateways and
join ``opStates[].logs[].log`` so ``SCDO_RECEIPT`` parsing still works.
"""
from __future__ import annotations

import json
import urllib.error
import urllib.request
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional

from .errors import NosanaError

NOSANA_JOBS_API = "https://api.nosana.com/jobs"
IPFS_GATEWAYS = (
    "https://nosana.mypinata.cloud/ipfs/",
    "https://ipfs.nosana.io/ipfs/",
    "https://gateway.pinata.cloud/ipfs/",
)

HttpGet = Callable[[str], bytes]


def http_get(url: str, *, opener: Optional[Callable[..., Any]] = None, timeout: float = 30.0) -> bytes:
    request = urllib.request.Request(url, headers={"Accept": "application/json, */*"})
    open_url = opener or urllib.request.urlopen
    try:
        with open_url(request, timeout=timeout) as response:
            return response.read()
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise NosanaError(f"GET {url} failed: {exc}") from exc


def fetch_job_record(
    nosana_job_id: str,
    *,
    getter: Optional[HttpGet] = None,
    api_base: str = NOSANA_JOBS_API,
) -> Dict[str, Any]:
    if not nosana_job_id:
        raise NosanaError("nosana job id is required")
    url = f"{api_base.rstrip('/')}/{nosana_job_id}"
    raw = (getter or http_get)(url)
    try:
        payload = json.loads(raw.decode("utf-8") if isinstance(raw, (bytes, bytearray)) else raw)
    except (UnicodeDecodeError, json.JSONDecodeError, AttributeError) as exc:
        raise NosanaError(f"Nosana API job record is not JSON: {exc}") from exc
    if not isinstance(payload, dict):
        raise NosanaError("Nosana API job record must be an object")
    return payload


def ipfs_cid(payload: Mapping[str, Any]) -> Optional[str]:
    for key in ("ipfsResult", "ipfs_result", "ipfs"):
        value = payload.get(key)
        if isinstance(value, str) and value.strip():
            cid = value.strip()
            if cid.startswith("ipfs://"):
                cid = cid[len("ipfs://"):]
            return cid.lstrip("/")
    return None


def download_ipfs_json(
    cid: str,
    *,
    getter: Optional[HttpGet] = None,
    gateways: Iterable[str] = IPFS_GATEWAYS,
) -> Dict[str, Any]:
    if not cid:
        raise NosanaError("IPFS CID is required")
    fetch = getter or http_get
    errors: List[str] = []
    for gateway in gateways:
        url = gateway.rstrip("/") + "/" + cid.lstrip("/")
        try:
            raw = fetch(url)
            payload = json.loads(raw.decode("utf-8") if isinstance(raw, (bytes, bytearray)) else raw)
        except (NosanaError, UnicodeDecodeError, json.JSONDecodeError, AttributeError) as exc:
            errors.append(f"{url}: {exc}")
            continue
        if isinstance(payload, dict):
            return payload
        errors.append(f"{url}: result is not a JSON object")
    detail = "; ".join(errors) if errors else "no gateways configured"
    raise NosanaError(f"could not download IPFS result {cid}: {detail}")


def logs_from_result(payload: Mapping[str, Any]) -> str:
    """Join container log lines from a Nosana job result document."""
    chunks: List[str] = []
    op_states = payload.get("opStates") or payload.get("op_states") or []
    if isinstance(op_states, list):
        for op in op_states:
            if not isinstance(op, Mapping):
                continue
            for item in op.get("logs") or []:
                if isinstance(item, str) and item:
                    chunks.append(item if item.endswith("\n") else item + "\n")
                elif isinstance(item, Mapping):
                    line = item.get("log") or item.get("message") or item.get("text")
                    if isinstance(line, str) and line:
                        chunks.append(line if line.endswith("\n") else line + "\n")
            results = op.get("results") or {}
            if isinstance(results, Mapping) and not (op.get("logs") or []):
                for value in results.values():
                    if isinstance(value, list) and value and isinstance(value[0], str):
                        line = value[0]
                        if line.startswith("SCDO_"):
                            chunks.append(line if line.endswith("\n") else line + "\n")
                    elif isinstance(value, str) and value.startswith("SCDO_"):
                        chunks.append(value if value.endswith("\n") else value + "\n")
    if chunks:
        return "".join(chunks)
    nested = payload.get("jobResult") or payload.get("result")
    if isinstance(nested, Mapping) and nested is not payload:
        return logs_from_result(nested)
    return ""


def logs_from_job_api(
    nosana_job_id: str,
    *,
    getter: Optional[HttpGet] = None,
    api_base: str = NOSANA_JOBS_API,
    gateways: Iterable[str] = IPFS_GATEWAYS,
) -> str:
    """Return parseable container logs for ``nosana_job_id``."""
    record = fetch_job_record(nosana_job_id, getter=getter, api_base=api_base)
    text = logs_from_result(record)
    if text.strip() and "SCDO_RECEIPT" in text:
        return text
    cid = ipfs_cid(record)
    if not cid:
        if text.strip():
            return text
        raise NosanaError(f"Nosana API job {nosana_job_id} has no ipfsResult")
    result = download_ipfs_json(cid, getter=getter, gateways=gateways)
    ipfs_logs = logs_from_result(result)
    if ipfs_logs.strip():
        return ipfs_logs
    if text.strip():
        return text
    raise NosanaError(f"IPFS result {cid} did not contain container logs")
