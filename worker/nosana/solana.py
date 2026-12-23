"""Resolve a posted Nosana job account from a Solana transaction signature.

``@nosana/cli`` 1.0.133 ``job post --format json`` sometimes returns only a
``transaction_id``, and a non-TTY crash (``moveCursor`` / ``clearLine``) can
hide the job address even after the transaction landed. The jobs program id
starts with ``nosJ``; the first account of that instruction is the job.
"""
from __future__ import annotations

import json
import urllib.error
import urllib.request
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional

from .errors import NosanaError

NOSANA_JOBS_PROGRAM_PREFIX = "nosJ"
DEFAULT_MAINNET_RPC = "https://api.mainnet-beta.solana.com"
DEFAULT_DEVNET_RPC = "https://api.devnet.solana.com"

RpcCall = Callable[[str, Mapping[str, Any]], Mapping[str, Any]]
Sleeper = Callable[[float], None]


def default_rpc_url(network: Optional[str] = None, configured: Optional[str] = None) -> str:
    if configured and configured.strip():
        return configured.strip()
    if (network or "").strip().lower() == "devnet":
        return DEFAULT_DEVNET_RPC
    return DEFAULT_MAINNET_RPC


def json_rpc(
    rpc_url: str,
    method: str,
    params: list,
    *,
    opener: Optional[Callable[..., Any]] = None,
    timeout: float = 30.0,
) -> Any:
    payload = json.dumps({
        "jsonrpc": "2.0",
        "id": 1,
        "method": method,
        "params": params,
    }).encode("utf-8")
    request = urllib.request.Request(
        rpc_url,
        data=payload,
        headers={"Content-Type": "application/json", "Accept": "application/json"},
        method="POST",
    )
    open_url = opener or urllib.request.urlopen
    try:
        with open_url(request, timeout=timeout) as response:
            body = json.loads(response.read().decode("utf-8"))
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError) as exc:
        raise NosanaError(f"Solana RPC {method} failed: {exc}") from exc
    if not isinstance(body, dict):
        raise NosanaError(f"Solana RPC {method} returned a non-object")
    if body.get("error"):
        raise NosanaError(f"Solana RPC {method} error: {body['error']}")
    return body.get("result")


def _account_key(entry: Any) -> Optional[str]:
    if isinstance(entry, str) and entry.strip():
        return entry.strip()
    if isinstance(entry, Mapping):
        for key in ("pubkey", "pubKey", "address"):
            value = entry.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()
    return None


def _program_id(instruction: Mapping[str, Any], account_keys: List[str]) -> Optional[str]:
    program = instruction.get("programId") or instruction.get("program_id")
    if isinstance(program, str) and program.strip():
        return program.strip()
    index = instruction.get("programIdIndex")
    if isinstance(index, int) and 0 <= index < len(account_keys):
        return account_keys[index]
    return None


def _instruction_accounts(instruction: Mapping[str, Any], account_keys: List[str]) -> List[str]:
    raw = instruction.get("accounts") or []
    resolved: List[str] = []
    if not isinstance(raw, list):
        return resolved
    for item in raw:
        if isinstance(item, int) and 0 <= item < len(account_keys):
            resolved.append(account_keys[item])
            continue
        key = _account_key(item)
        if key:
            resolved.append(key)
    return resolved


def _account_keys(message: Mapping[str, Any]) -> List[str]:
    keys: List[str] = []
    for entry in message.get("accountKeys") or message.get("account_keys") or []:
        key = _account_key(entry)
        if key:
            keys.append(key)
    return keys


def _iter_instructions(result: Mapping[str, Any]) -> Iterable[Mapping[str, Any]]:
    tx = result.get("transaction") or {}
    message = {}
    if isinstance(tx, Mapping):
        message = tx.get("message") or {}
    if isinstance(message, Mapping):
        for instruction in message.get("instructions") or []:
            if isinstance(instruction, Mapping):
                yield instruction
    meta = result.get("meta") or {}
    if isinstance(meta, Mapping):
        for group in meta.get("innerInstructions") or meta.get("inner_instructions") or []:
            if not isinstance(group, Mapping):
                continue
            for instruction in group.get("instructions") or []:
                if isinstance(instruction, Mapping):
                    yield instruction


def job_address_from_transaction(result: Mapping[str, Any]) -> str:
    """Return the first account of the ``nosJ…`` jobs-program instruction."""
    if not isinstance(result, Mapping):
        raise NosanaError("getTransaction result must be an object")
    tx = result.get("transaction") or {}
    message = tx.get("message") if isinstance(tx, Mapping) else {}
    account_keys = _account_keys(message if isinstance(message, Mapping) else {})
    for instruction in _iter_instructions(result):
        program = _program_id(instruction, account_keys)
        if not program or not program.startswith(NOSANA_JOBS_PROGRAM_PREFIX):
            continue
        accounts = _instruction_accounts(instruction, account_keys)
        if accounts:
            return accounts[0]
    raise NosanaError("transaction has no nosJ jobs-program instruction with a job account")


def resolve_job_from_signature(
    signature: str,
    rpc_url: str,
    *,
    rpc_call: Optional[RpcCall] = None,
    sleeper: Optional[Sleeper] = None,
    attempts: int = 8,
    delay_seconds: float = 1.0,
) -> str:
    """Look up ``signature`` until the jobs-program instruction is visible."""
    if not isinstance(signature, str) or not signature.strip():
        raise NosanaError("transaction signature is required")
    signature = signature.strip()
    last_error: Optional[Exception] = None
    pause = sleeper or (lambda _delay: None)

    def _call(method: str, params: list) -> Any:
        if rpc_call is not None:
            return rpc_call(method, {"params": params})
        return json_rpc(rpc_url, method, params)

    for attempt in range(max(1, attempts)):
        try:
            result = _call(
                "getTransaction",
                [
                    signature,
                    {
                        "encoding": "jsonParsed",
                        "commitment": "confirmed",
                        "maxSupportedTransactionVersion": 0,
                    },
                ],
            )
            if result:
                return job_address_from_transaction(result)
            last_error = NosanaError("transaction is not confirmed yet")
        except NosanaError as exc:
            last_error = exc
        if attempt + 1 < attempts:
            pause(delay_seconds)
    raise NosanaError(
        f"could not resolve Nosana job account from transaction {signature}: {last_error}"
    )
