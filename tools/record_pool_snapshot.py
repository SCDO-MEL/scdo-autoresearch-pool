#!/usr/bin/env python3
"""Prepare (and optionally broadcast) PoolContributionRegistry snapshot calldata.

Safety defaults:
  * Dry-run is the DEFAULT. No transaction is signed or broadcast unless you
    pass both --broadcast and --key-file.
  * Refuses to record or broadcast when totalCredits == 0.
  * Never prints private keys. The key file is read only for --broadcast.
  * Broadcast refuses unless the RPC chain id is exactly 5680 (SCDO Shard0).

Canonical ledgerHash is SHA-256 of a stable JSON encoding of the contribution
ledger (sorted keys, no created_at timestamps). See docs/GPU_SHARING.md.

Examples:
  python3 tools/record_pool_snapshot.py --campaign-id 1 --ledger ledger.json
  python3 tools/record_pool_snapshot.py --campaign-id 1 --coord-url http://127.0.0.1:8787
  python3 tools/record_pool_snapshot.py --campaign-id 1 --ledger ledger.json --record-credits --pool pool.json
  python3 tools/record_pool_snapshot.py --campaign-id 1 --ledger ledger.json --broadcast --key-file /path/to/resolver.key
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import tempfile
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DEPLOYMENT_PATH = ROOT / "contracts" / "deployments" / "shard0-5680-pool-contribution-registry.json"
CHAIN_ID = 5680
DEFAULT_RPC = "https://scdo.com.au/rpc/0"
DEFAULT_CONTRACT = "0x976f49FC6BEFc4ceEFEF501c8eBBD72C93e1f87B"
DEFAULT_COORD_URL = "http://127.0.0.1:8787"

# Selectors from the deployed ABI (keccak256 of the canonical signature).
RECORD_SNAPSHOT_SELECTOR = "e0aa10d5"  # recordSnapshot(uint256,bytes32,uint256,uint256)
RECORD_CREDITS_SELECTOR = "82cad0e8"  # recordCredits(uint256,address[],uint256[])

ENTRY_FIELDS = (
    "id",
    "campaign_id",
    "job_id",
    "submission_id",
    "worker_id",
    "operator",
    "kind",
    "steps",
    "credit_units",
    "status",
    "reason",
)
WORKER_SUMMARY_FIELDS = (
    "worker_id",
    "operator",
    "credited_units",
    "void_units",
    "pending_units",
    "train_jobs",
    "verify_jobs",
)
TOTAL_FIELDS = (
    "credited_units",
    "void_units",
    "pending_units",
    "train_jobs",
    "verify_jobs",
)
PAYOUT_RE_HEX = set("0123456789abcdefABCDEF")
_SAFE_PART = re.compile(r"[A-Za-z0-9._-]+\Z")


class SnapshotError(Exception):
    """User-facing CLI error. Message must never contain key material."""


def _as_int(value: Any, default: int = 0) -> int:
    if value is None or value == "":
        return default
    return int(value)


def _as_optional_int(value: Any) -> Optional[int]:
    if value is None or value == "":
        return None
    return int(value)


def normalize_address(value: Any) -> Optional[str]:
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    if text.startswith("0x") or text.startswith("0X"):
        text = text[2:]
    if len(text) != 40 or any(c not in PAYOUT_RE_HEX for c in text):
        raise SnapshotError("payout address must be a 0x-prefixed 20-byte hex address")
    return "0x" + text.lower()


def checksum_address(value: str) -> str:
    addr = normalize_address(value)
    if addr is None:
        raise SnapshotError("missing contract or payout address")
    return addr


def _is_within(path: str, root: str) -> bool:
    return path == root or path.startswith(root + os.sep)


def allowed_file_roots() -> tuple:
    roots = []
    for raw in (os.getcwd(), str(ROOT), tempfile.gettempdir(), str(Path.home())):
        try:
            resolved = os.path.realpath(raw)
        except OSError:
            continue
        if resolved not in roots:
            roots.append(resolved)
    return tuple(roots)


def _rebuild_under_root(resolved: str, root: str, *, label: str) -> str:
    relative = os.path.relpath(resolved, root)
    if relative == ".":
        raise SnapshotError(f"{label} must be a file inside a trusted root")
    current = root
    for part in relative.split(os.sep):
        if part in (".", "..") or _SAFE_PART.fullmatch(part) is None:
            raise SnapshotError(f"{label} contains an illegal path component")
        current = os.path.join(current, part)
    rebuilt = os.path.realpath(current)
    if not _is_within(rebuilt, root):
        raise SnapshotError(f"{label} escaped its trusted root")
    return rebuilt


def confine_input_file(raw: str, *, label: str) -> str:
    """Return a rebuilt file path that stays inside a trusted root.

    CLI paths are untrusted. Resolve them, reject NUL bytes, and re-select the
    file from the parent directory listing so the opened path is not the raw
    argument string.
    """
    if raw is None or not str(raw).strip():
        raise SnapshotError(f"{label} is required")
    text = os.fspath(raw).strip()
    if "\x00" in text:
        raise SnapshotError(f"{label} contains an illegal NUL byte")
    resolved = os.path.realpath(os.path.abspath(os.path.expanduser(text)))
    if resolved == os.path.realpath(os.sep):
        raise SnapshotError(f"refusing to use the filesystem root as {label}")
    for root in allowed_file_roots():
        if _is_within(resolved, root):
            rebuilt = _rebuild_under_root(resolved, root, label=label)
            directory = os.path.dirname(rebuilt)
            name = os.path.basename(rebuilt)
            if os.path.basename(name) != name or _SAFE_PART.fullmatch(name) is None:
                raise SnapshotError(f"refusing unexpected {label} name")
            try:
                with os.scandir(directory) as entries:
                    for entry in entries:
                        if entry.name == name and entry.is_file():
                            return os.path.join(directory, entry.name)
            except OSError as exc:
                raise SnapshotError(f"cannot read {label}") from exc
            raise SnapshotError(f"cannot read {label}")
    raise SnapshotError(
        f"{label} must stay under the working directory, the repository, "
        "the user home directory, or the system temp directory"
    )


def load_json_file(path: str) -> Any:
    confined = confine_input_file(path, label="JSON file")
    try:
        with open(confined, encoding="utf-8") as fh:
            return json.load(fh)
    except OSError as exc:
        raise SnapshotError("cannot read JSON file") from exc
    except json.JSONDecodeError as exc:
        raise SnapshotError("invalid JSON file") from exc


def load_deployment_record(path: Optional[str] = None) -> Dict[str, Any]:
    record_path = confine_input_file(
        str(path) if path else str(DEFAULT_DEPLOYMENT_PATH),
        label="deployment metadata",
    )
    record = {
        "network": "SCDO Shard0",
        "chainId": CHAIN_ID,
        "rpc": DEFAULT_RPC,
        "contractName": "PoolContributionRegistry",
        "contractAddress": DEFAULT_CONTRACT,
    }
    try:
        with open(record_path, encoding="utf-8") as fh:
            loaded = json.load(fh)
    except (OSError, json.JSONDecodeError) as exc:
        raise SnapshotError("cannot load deployment metadata") from exc
    if not isinstance(loaded, dict):
        raise SnapshotError("deployment metadata must be a JSON object")
    record.update(loaded)
    if int(record.get("chainId", 0)) != CHAIN_ID:
        raise SnapshotError("deployment metadata chainId must be 5680")
    addr = normalize_address(record.get("contractAddress"))
    if not addr:
        raise SnapshotError("deployment metadata missing contractAddress")
    record["contractAddress"] = addr
    return record


def _canonical_entry(row: Mapping[str, Any], campaign_id: int) -> Dict[str, Any]:
    entry = {}
    for field in ENTRY_FIELDS:
        if field in ("id", "campaign_id", "job_id", "submission_id", "steps", "credit_units"):
            if field == "campaign_id":
                entry[field] = _as_int(row.get(field), campaign_id)
            elif field in ("id", "job_id", "submission_id"):
                entry[field] = _as_optional_int(row.get(field))
            else:
                entry[field] = _as_int(row.get(field), 0)
        else:
            value = row.get(field)
            entry[field] = None if value is None else value
    if entry["worker_id"] is not None:
        entry["worker_id"] = str(entry["worker_id"])
    if entry["operator"] is not None:
        entry["operator"] = str(entry["operator"])
    if entry["kind"] is not None:
        entry["kind"] = str(entry["kind"])
    if entry["status"] is not None:
        entry["status"] = str(entry["status"])
    return entry


def _entry_sort_key(entry: Mapping[str, Any]) -> Tuple:
    return (
        entry.get("id") is None,
        entry.get("id") or 0,
        entry.get("job_id") or 0,
        str(entry.get("worker_id") or ""),
        str(entry.get("kind") or ""),
    )


def summarize_entries(entries: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    by_worker: Dict[str, Dict[str, Any]] = {}
    totals = {field: 0 for field in TOTAL_FIELDS}
    for row in entries:
        wid = str(row.get("worker_id") or "")
        worker = by_worker.setdefault(
            wid,
            {
                "worker_id": wid,
                "operator": row.get("operator"),
                "credited_units": 0,
                "void_units": 0,
                "pending_units": 0,
                "train_jobs": 0,
                "verify_jobs": 0,
            },
        )
        units = _as_int(row.get("credit_units"), 0)
        status = str(row.get("status") or "")
        kind = str(row.get("kind") or "")
        if kind == "TRAIN":
            worker["train_jobs"] += 1
            totals["train_jobs"] += 1
        elif kind == "VERIFY":
            worker["verify_jobs"] += 1
            totals["verify_jobs"] += 1
        if status == "VOID":
            worker["void_units"] += units
            totals["void_units"] += units
        elif status == "PENDING":
            worker["pending_units"] += units
            totals["pending_units"] += units
        else:
            worker["credited_units"] += units
            totals["credited_units"] += units
    workers = sorted(by_worker.values(), key=lambda item: item["worker_id"])
    return {"totals": totals, "workers": workers}


def extract_ledger(payload: Any, campaign_id: Optional[int] = None) -> Dict[str, Any]:
    if isinstance(payload, list):
        entries_raw = payload
        summary = None
        cid = campaign_id
    elif isinstance(payload, dict):
        if "entries" in payload:
            entries_raw = payload.get("entries") or []
            summary = payload.get("summary")
            cid = payload.get("campaign_id", campaign_id)
        elif "contributions" in payload and isinstance(payload["contributions"], dict):
            inner = payload["contributions"]
            entries_raw = inner.get("entries") or payload.get("entries") or []
            summary = inner.get("summary") or payload.get("summary")
            cid = payload.get("campaign_id", campaign_id)
        else:
            raise SnapshotError("ledger JSON must contain entries or be a list of contribution rows")
    else:
        raise SnapshotError("ledger JSON must be an object or a list")
    if cid is None:
        raise SnapshotError("campaign_id is required")
    cid = int(cid)
    if campaign_id is not None and cid != int(campaign_id):
        raise SnapshotError(f"ledger campaign_id {cid} does not match --campaign-id {campaign_id}")
    if not isinstance(entries_raw, list):
        raise SnapshotError("ledger entries must be a list")
    entries = [_canonical_entry(row if isinstance(row, dict) else {}, cid) for row in entries_raw]
    entries.sort(key=_entry_sort_key)
    if isinstance(summary, dict) and isinstance(summary.get("totals"), dict):
        totals = {field: _as_int(summary["totals"].get(field), 0) for field in TOTAL_FIELDS}
        workers_raw = summary.get("workers") or []
        workers = []
        for row in workers_raw:
            if not isinstance(row, dict):
                continue
            workers.append(
                {
                    "worker_id": str(row.get("worker_id") or ""),
                    "operator": row.get("operator"),
                    "credited_units": _as_int(row.get("credited_units"), 0),
                    "void_units": _as_int(row.get("void_units"), 0),
                    "pending_units": _as_int(row.get("pending_units"), 0),
                    "train_jobs": _as_int(row.get("train_jobs"), 0),
                    "verify_jobs": _as_int(row.get("verify_jobs"), 0),
                }
            )
        workers.sort(key=lambda item: item["worker_id"])
        summary_out = {"totals": totals, "workers": workers}
    else:
        summary_out = summarize_entries(entries)
    return {"campaign_id": cid, "entries": entries, "summary": summary_out}


def canonical_ledger_bytes(ledger: Mapping[str, Any]) -> bytes:
    return json.dumps(ledger, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")


def ledger_hash(ledger: Mapping[str, Any]) -> str:
    return "0x" + hashlib.sha256(canonical_ledger_bytes(ledger)).hexdigest()


def credited_worker_count(ledger: Mapping[str, Any]) -> int:
    workers = (ledger.get("summary") or {}).get("workers") or []
    return sum(1 for worker in workers if _as_int(worker.get("credited_units"), 0) > 0)


def total_credits(ledger: Mapping[str, Any]) -> int:
    totals = (ledger.get("summary") or {}).get("totals") or {}
    return _as_int(totals.get("credited_units"), 0)


def _u256(value: int) -> bytes:
    if value < 0 or value >= 2**256:
        raise SnapshotError("integer out of uint256 range")
    return int(value).to_bytes(32, "big")


def _bytes32(hex_hash: str) -> bytes:
    text = hex_hash[2:] if hex_hash.startswith("0x") else hex_hash
    if len(text) != 64:
        raise SnapshotError("ledgerHash must be 32 bytes")
    return bytes.fromhex(text)


def encode_record_snapshot(campaign_id: int, ledger_hash_hex: str, credits: int, workers: int) -> str:
    payload = (
        bytes.fromhex(RECORD_SNAPSHOT_SELECTOR)
        + _u256(campaign_id)
        + _bytes32(ledger_hash_hex)
        + _u256(credits)
        + _u256(workers)
    )
    return "0x" + payload.hex()


def encode_record_credits(campaign_id: int, payouts: Sequence[str], units: Sequence[int]) -> str:
    if len(payouts) != len(units):
        raise SnapshotError("payouts and units length mismatch")
    n = len(payouts)
    head = bytes.fromhex(RECORD_CREDITS_SELECTOR) + _u256(campaign_id)
    # offsets: campaignId already written; two dynamic arrays follow
    offset_payouts = 32 * 3
    offset_units = offset_payouts + 32 + 32 * n
    body = _u256(offset_payouts) + _u256(offset_units)
    body += _u256(n)
    for payout in payouts:
        addr = normalize_address(payout)
        if not addr:
            raise SnapshotError("missing payout address")
        body += bytes.fromhex(addr[2:]).rjust(32, b"\x00")
    body += _u256(n)
    for unit in units:
        body += _u256(int(unit))
    return "0x" + (head + body).hex()


def payout_map_from_ledger_payload(payload: Any) -> Dict[str, str]:
    """Read optional payout_address values from a contributions ledger payload.

    These labels are not part of the canonical ledgerHash. Snapshot `#0` stays
    stable when a coordinator starts returning payout addresses.
    """
    mapping: Dict[str, str] = {}
    if not isinstance(payload, dict):
        return mapping
    workers = []
    summary = payload.get("summary")
    if isinstance(summary, dict):
        workers.extend(summary.get("workers") or [])
    workers.extend(payload.get("workers") or [])
    for row in payload.get("entries") or []:
        if isinstance(row, dict):
            workers.append(row)
    for row in workers:
        if not isinstance(row, dict):
            continue
        wid = row.get("worker_id")
        addr = normalize_address(row.get("payout_address"))
        if wid and addr:
            mapping[str(wid)] = addr
    extra = payload.get("payouts") or payload.get("payout_addresses") or {}
    if isinstance(extra, dict):
        for wid, addr in extra.items():
            normalized = normalize_address(addr)
            if normalized:
                mapping[str(wid)] = normalized
    return mapping


def _pool_payout_map(pool: Any) -> Dict[str, str]:
    mapping: Dict[str, str] = {}
    workers: Iterable[Any]
    if isinstance(pool, dict):
        workers = pool.get("workers") or []
        extra = pool.get("payouts") or pool.get("payout_addresses") or {}
        if isinstance(extra, dict):
            for wid, addr in extra.items():
                normalized = normalize_address(addr)
                if normalized:
                    mapping[str(wid)] = normalized
    elif isinstance(pool, list):
        workers = pool
    else:
        workers = []
    for row in workers:
        if not isinstance(row, dict):
            continue
        wid = row.get("worker_id")
        addr = normalize_address(row.get("payout_address"))
        if wid and addr:
            mapping[str(wid)] = addr
    return mapping


def credit_rows(ledger: Mapping[str, Any], payout_map: Mapping[str, str]) -> List[Dict[str, Any]]:
    rows = []
    missing = []
    for worker in (ledger.get("summary") or {}).get("workers") or []:
        units = _as_int(worker.get("credited_units"), 0)
        if units <= 0:
            continue
        wid = str(worker.get("worker_id") or "")
        payout = payout_map.get(wid)
        if not payout:
            missing.append(wid)
            continue
        rows.append({"worker_id": wid, "payout": payout, "credit_units": units})
    if missing:
        raise SnapshotError(
            "recordCredits requires a payout_address for every credited worker; missing: "
            + ", ".join(missing)
        )
    rows.sort(key=lambda item: item["payout"])
    return rows


def fetch_json(url: str, token: Optional[str] = None) -> Any:
    if not (url.startswith("http://") or url.startswith("https://")):
        raise SnapshotError("coordinator URL must be http or https")
    headers = {"Accept": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(url, headers=headers, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:  # nosec B310
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        raise SnapshotError(f"coordinator HTTP {exc.code} for {url}") from exc
    except urllib.error.URLError as exc:
        raise SnapshotError(f"cannot reach coordinator at {url}") from exc
    except json.JSONDecodeError as exc:
        raise SnapshotError(f"coordinator returned invalid JSON for {url}") from exc


def load_ledger_payload(
    *,
    campaign_id: int,
    ledger_path: Optional[str],
    coord_url: Optional[str],
    token: Optional[str],
) -> Any:
    if ledger_path:
        return load_json_file(ledger_path)
    base = (coord_url or DEFAULT_COORD_URL).rstrip("/")
    return fetch_json(f"{base}/api/v1/contributions/{int(campaign_id)}", token=token)


def load_ledger(
    *,
    campaign_id: int,
    ledger_path: Optional[str],
    coord_url: Optional[str],
    token: Optional[str],
) -> Dict[str, Any]:
    payload = load_ledger_payload(
        campaign_id=campaign_id,
        ledger_path=ledger_path,
        coord_url=coord_url,
        token=token,
    )
    return extract_ledger(payload, campaign_id=campaign_id)


def load_payout_map(
    *,
    campaign_id: int,
    pool_path: Optional[str],
    coord_url: Optional[str],
    token: Optional[str],
    ledger_from_coord: bool,
) -> Dict[str, str]:
    mapping: Dict[str, str] = {}
    if pool_path:
        mapping.update(_pool_payout_map(load_json_file(pool_path)))
        return mapping
    if ledger_from_coord:
        base = (coord_url or DEFAULT_COORD_URL).rstrip("/")
        pool = fetch_json(f"{base}/api/v1/pool/{int(campaign_id)}", token=token)
        mapping.update(_pool_payout_map(pool))
    return mapping


def refuse_empty_credits(credits: int) -> None:
    if int(credits) == 0:
        raise SnapshotError("refusing to record snapshot: totalCredits == 0")


def build_plan(
    *,
    ledger: Mapping[str, Any],
    deployment: Mapping[str, Any],
    record_credits: bool = False,
    payout_map: Optional[Mapping[str, str]] = None,
) -> Dict[str, Any]:
    credits = total_credits(ledger)
    refuse_empty_credits(credits)
    workers = credited_worker_count(ledger)
    digest = ledger_hash(ledger)
    campaign_id = int(ledger["campaign_id"])
    snapshot_calldata = encode_record_snapshot(campaign_id, digest, credits, workers)
    credits_plan = None
    if record_credits:
        rows = credit_rows(ledger, payout_map or {})
        credits_plan = {
            "method": "recordCredits",
            "selector": "0x" + RECORD_CREDITS_SELECTOR,
            "payouts": [row["payout"] for row in rows],
            "units": [row["credit_units"] for row in rows],
            "workers": rows,
            "calldata": encode_record_credits(
                campaign_id,
                [row["payout"] for row in rows],
                [row["credit_units"] for row in rows],
            ),
        }
    return {
        "mode": "dry-run",
        "broadcast": False,
        "chainId": int(deployment.get("chainId", CHAIN_ID)),
        "network": deployment.get("network", "SCDO Shard0"),
        "rpc": deployment.get("rpc", DEFAULT_RPC),
        "contract": {
            "name": deployment.get("contractName", "PoolContributionRegistry"),
            "address": deployment.get("contractAddress", DEFAULT_CONTRACT),
        },
        "campaignId": campaign_id,
        "ledgerHash": digest,
        "totalCredits": credits,
        "workerCount": workers,
        "canonicalLedger": ledger,
        "recordSnapshot": {
            "method": "recordSnapshot",
            "selector": "0x" + RECORD_SNAPSHOT_SELECTOR,
            "calldata": snapshot_calldata,
        },
        "recordCredits": credits_plan,
        "note": (
            "Dry-run only. No transaction was signed or broadcast. "
            "Pass --broadcast and --key-file to send from the resolver."
        ),
    }


def read_key_file(path: str) -> str:
    confined = confine_input_file(path, label="key file")
    try:
        with open(confined, encoding="utf-8") as fh:
            raw = fh.read().strip()
    except OSError as exc:
        raise SnapshotError("cannot read key file") from exc
    if not raw:
        raise SnapshotError("key file is empty")
    if raw.startswith("{"):
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise SnapshotError("key file JSON is invalid") from exc
        raw = str(parsed.get("private_key") or parsed.get("privateKey") or "").strip()
    if raw.startswith("0x") or raw.startswith("0X"):
        raw = raw[2:]
    if len(raw) != 64 or any(c not in PAYOUT_RE_HEX for c in raw):
        raise SnapshotError("key file must contain a 32-byte hex private key")
    return "0x" + raw


def _send_call(w3, acct, contract: str, calldata: str, chain_id: int) -> str:
    gas_price = w3.eth.gas_price
    tx = {
        "from": acct.address,
        "to": w3.to_checksum_address(contract),
        "data": calldata,
        "nonce": w3.eth.get_transaction_count(acct.address),
        "chainId": chain_id,
        "gasPrice": gas_price,
        "value": 0,
    }
    try:
        estimated = w3.eth.estimate_gas(tx)
    except Exception as exc:  # noqa: BLE001
        raise SnapshotError(f"eth_estimateGas failed, not broadcasting: {exc}") from exc
    tx["gas"] = int(estimated * 1.25)
    signed = acct.sign_transaction(tx)
    tx_hash = w3.eth.send_raw_transaction(signed.raw_transaction)
    receipt = w3.eth.wait_for_transaction_receipt(tx_hash)
    if receipt.status != 1:
        raise SnapshotError(f"transaction failed: {tx_hash.hex()}")
    return tx_hash.hex()


def broadcast_plan(plan: Dict[str, Any], *, rpc: str, key_file: str, contract: str) -> Dict[str, Any]:
    refuse_empty_credits(plan["totalCredits"])
    key = read_key_file(key_file)
    try:
        from eth_account import Account
        from web3 import Web3
    except ImportError as exc:
        raise SnapshotError("broadcast requires web3 and eth-account; pip install web3") from exc

    try:
        acct = Account.from_key(key)
    except Exception as exc:  # noqa: BLE001
        raise SnapshotError("invalid key file") from exc
    finally:
        key = "0x" + ("0" * 64)

    w3 = Web3(Web3.HTTPProvider(rpc))
    if not w3.is_connected():
        raise SnapshotError(f"cannot connect to RPC {rpc}")
    chain_id = int(w3.eth.chain_id)
    if chain_id != CHAIN_ID:
        raise SnapshotError(f"refusing to broadcast: connected chain_id={chain_id}, expected {CHAIN_ID}")

    snapshot_tx = _send_call(w3, acct, contract, plan["recordSnapshot"]["calldata"], CHAIN_ID)
    credits_tx = None
    if plan.get("recordCredits"):
        credits_tx = _send_call(w3, acct, contract, plan["recordCredits"]["calldata"], CHAIN_ID)
    out = dict(plan)
    out["mode"] = "broadcast"
    out["broadcast"] = True
    out["from"] = acct.address
    out["recordSnapshotTx"] = snapshot_tx
    out["recordCreditsTx"] = credits_tx
    out["note"] = "Broadcast submitted to SCDO Shard0."
    return out


def render_human(plan: Mapping[str, Any]) -> str:
    lines = [
        f"mode          : {plan['mode']}",
        f"broadcast     : {plan['broadcast']}",
        f"chainId       : {plan['chainId']}",
        f"contract      : {plan['contract']['address']}",
        f"campaignId    : {plan['campaignId']}",
        f"ledgerHash    : {plan['ledgerHash']}",
        f"totalCredits  : {plan['totalCredits']}",
        f"workerCount   : {plan['workerCount']}",
        f"recordSnapshot: {plan['recordSnapshot']['calldata']}",
    ]
    credits = plan.get("recordCredits")
    if credits:
        lines.append(f"recordCredits : {credits['calldata']}")
        for row in credits.get("workers") or []:
            lines.append(f"  payout {row['payout']} worker={row['worker_id']} units={row['credit_units']}")
    if plan.get("recordSnapshotTx"):
        lines.append(f"snapshotTx    : {plan['recordSnapshotTx']}")
    if plan.get("recordCreditsTx"):
        lines.append(f"creditsTx     : {plan['recordCreditsTx']}")
    lines.append(plan.get("note") or "")
    return "\n".join(lines)


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prepare PoolContributionRegistry snapshot/credits calldata (dry-run by default)"
    )
    parser.add_argument("--campaign-id", type=int, required=True, help="Coordinator campaign id")
    parser.add_argument("--ledger", help="Local contribution ledger JSON (API shape or entries list)")
    parser.add_argument("--coord-url", default=os.environ.get("COORD_URL", DEFAULT_COORD_URL))
    parser.add_argument("--pool", help="Local pool JSON with worker payout_address values")
    parser.add_argument("--record-credits", action="store_true", help="Also prepare recordCredits calldata")
    parser.add_argument("--deployment", default=str(DEFAULT_DEPLOYMENT_PATH), help="Deployment metadata JSON")
    parser.add_argument("--contract", default="", help="Override registry address")
    parser.add_argument("--rpc", default="", help="Shard0 JSON-RPC URL (broadcast / override)")
    parser.add_argument(
        "--broadcast",
        action="store_true",
        help="Actually send transactions. Requires --key-file. Default is dry-run.",
    )
    parser.add_argument("--key-file", default="", help="Path to resolver private key file (broadcast only)")
    parser.add_argument("--json", action="store_true", help="Print the plan as JSON")
    parser.add_argument(
        "--token",
        default=os.environ.get("COORD_ADMIN_TOKEN", ""),
        help="Optional coordinator token; contributions reads are public",
    )
    return parser.parse_args(argv)


def run(argv: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    args = parse_args(argv)
    deployment = load_deployment_record(args.deployment)
    if args.contract:
        deployment["contractAddress"] = checksum_address(args.contract)
    if args.rpc:
        deployment["rpc"] = args.rpc
    payload = load_ledger_payload(
        campaign_id=args.campaign_id,
        ledger_path=args.ledger,
        coord_url=args.coord_url,
        token=args.token or None,
    )
    ledger = extract_ledger(payload, campaign_id=args.campaign_id)
    payout_map: Dict[str, str] = {}
    if args.record_credits:
        payout_map = payout_map_from_ledger_payload(payload)
        payout_map.update(
            load_payout_map(
                campaign_id=args.campaign_id,
                pool_path=args.pool,
                coord_url=args.coord_url,
                token=args.token or None,
                ledger_from_coord=not bool(args.ledger),
            )
        )
    plan = build_plan(
        ledger=ledger,
        deployment=deployment,
        record_credits=args.record_credits,
        payout_map=payout_map,
    )
    if args.broadcast:
        if not args.key_file:
            raise SnapshotError("--broadcast requires --key-file")
        plan = broadcast_plan(
            plan,
            rpc=deployment.get("rpc") or DEFAULT_RPC,
            key_file=args.key_file,
            contract=deployment["contractAddress"],
        )
    if args.json:
        printable = dict(plan)
        printable.pop("canonicalLedger", None)
        print(json.dumps(printable, indent=2, sort_keys=True))
    else:
        print(render_human(plan))
    return plan


def main(argv: Optional[Sequence[str]] = None) -> int:
    try:
        run(argv)
    except SnapshotError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
