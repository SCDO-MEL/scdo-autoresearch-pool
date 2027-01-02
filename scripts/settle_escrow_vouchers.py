#!/usr/bin/env python3
"""Dry-run (default) or broadcast SCDOComputeEscrow claimVoucher settlements.

Safety defaults:
  * Dry-run is the DEFAULT. No transaction is signed or broadcast unless
    --broadcast is set.
  * --broadcast reads the settler key from the file path in
    COORD_SETTLER_KEY_FILE. The private key is never printed.
  * RPC URLs must be https, or http://127.0.0.1 in test mode.

Examples:
  python3 scripts/settle_escrow_vouchers.py --coord-url http://127.0.0.1:8788
  python3 scripts/settle_escrow_vouchers.py --broadcast --coord-url http://127.0.0.1:8788
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.error
import urllib.request
from typing import Any, Dict, List, Optional
from urllib.parse import urlparse

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "coordinator"))

from escrow_settle import (  # noqa: E402
    DEFAULT_CHAIN_ID,
    DEFAULT_RPC_URL,
    EscrowError,
    broadcast_claim,
    configured_escrow_contract,
    configured_rpc_url,
    encode_claim_voucher_calldata,
    read_hex_key_file,
    validate_rpc_url,
)

DEFAULT_COORD_URL = "http://127.0.0.1:8788"


class RelayerError(Exception):
    """User-facing CLI error. Message must never contain key material."""


def _http_json(
    url: str,
    *,
    method: str = "GET",
    body: Optional[Dict[str, Any]] = None,
    token: Optional[str] = None,
    timeout: float = 15.0,
) -> Dict[str, Any]:
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise RelayerError("coordinator URL must be http or https with a hostname")
    payload = None if body is None else json.dumps(body).encode("utf-8")
    headers = {"Accept": "application/json"}
    if payload is not None:
        headers["Content-Type"] = "application/json"
    if token:
        headers["Authorization"] = "Bearer " + token
    request = urllib.request.Request(url, data=payload, method=method, headers=headers)
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:  # nosec B310
            raw = response.read()
    except urllib.error.HTTPError as exc:
        raw = exc.read()
        try:
            decoded = json.loads(raw.decode("utf-8") or "{}")
        except json.JSONDecodeError:
            decoded = {"error": raw.decode("utf-8", "replace")}
        raise RelayerError(decoded.get("error") or f"coordinator HTTP {exc.code}") from exc
    except urllib.error.URLError as exc:
        raise RelayerError(f"cannot reach coordinator: {exc}") from exc
    try:
        decoded = json.loads(raw.decode("utf-8") or "{}")
    except json.JSONDecodeError as exc:
        raise RelayerError("coordinator returned invalid JSON") from exc
    if not isinstance(decoded, dict):
        raise RelayerError("coordinator returned a non-object payload")
    return decoded


def collect_claims(coord_url: str, token: Optional[str]) -> List[Dict[str, Any]]:
    base = coord_url.rstrip("/")
    settlement = _http_json(base + "/api/v1/vouchers/net-settlement", method="POST", body={}, token=token)
    claims = []
    for voucher in settlement.get("vouchers") or []:
        prepared = None
        if token:
            try:
                prepared = _http_json(
                    base + "/api/v1/vouchers/prepare-claim",
                    method="POST",
                    body={"channel_id": voucher["channel_id"]},
                    token=token,
                )
            except RelayerError:
                prepared = None
        data = (prepared or {}).get("data") or encode_claim_voucher_calldata(voucher)
        claims.append(
            {
                "channel_id": voucher["channel_id"],
                "payer": voucher["payer"],
                "payee": voucher["payee"],
                "nonce": voucher["nonce"],
                "cumulative_amount_wei": voucher["cumulative_amount_wei"],
                "to": (prepared or {}).get("to") or configured_escrow_contract(),
                "chain_id": (prepared or {}).get("chain_id") or DEFAULT_CHAIN_ID,
                "data": data,
                "voucher": voucher,
            }
        )
    return claims


def build_plan(*, coord_url: str, token: Optional[str], rpc_url: str) -> Dict[str, Any]:
    claims = collect_claims(coord_url, token)
    return {
        "mode": "dry-run",
        "broadcast": False,
        "coord_url": coord_url,
        "rpc_url": rpc_url if rpc_url.rstrip("/") == DEFAULT_RPC_URL.rstrip("/") else "redacted",
        "escrow_contract": configured_escrow_contract(),
        "chain_id": DEFAULT_CHAIN_ID,
        "claimable_channels": len(claims),
        "claims": claims,
        "note": (
            "Dry-run only. No transaction was signed or broadcast. "
            "Pass --broadcast to send claimVoucher from COORD_SETTLER_KEY_FILE."
        ),
    }


def run_broadcast(plan: Dict[str, Any], *, rpc_url: str) -> Dict[str, Any]:
    key_path = (os.environ.get("COORD_SETTLER_KEY_FILE") or "").strip()
    if not key_path:
        raise RelayerError("COORD_SETTLER_KEY_FILE must point at the settler key file")
    key = read_hex_key_file(key_path)
    submitted = []
    try:
        for claim in plan["claims"]:
            result = broadcast_claim(
                rpc_url=rpc_url,
                private_key=key,
                to=claim["to"],
                data=claim["data"],
                chain_id=int(claim["chain_id"]),
            )
            submitted.append(
                {
                    "channel_id": claim["channel_id"],
                    "tx_hash": result["tx_hash"],
                    "from": result["from"],
                }
            )
    finally:
        key = b"\x00" * 32
    out = dict(plan)
    out["mode"] = "broadcast"
    out["broadcast"] = True
    out["submitted"] = submitted
    out["note"] = "Broadcast submitted to SCDO Shard0."
    return out


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Settle SCDOComputeEscrow vouchers")
    parser.add_argument("--coord-url", default=os.environ.get("COORD_URL") or DEFAULT_COORD_URL)
    parser.add_argument("--rpc-url", default=configured_rpc_url())
    parser.add_argument("--token", default=os.environ.get("COORD_WORKER_TOKEN") or "")
    parser.add_argument("--json", action="store_true", help="Print the plan as JSON")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        default=True,
        help="Print claimable channels and calldata without broadcasting (default)",
    )
    parser.add_argument(
        "--broadcast",
        action="store_true",
        help="Sign and send claimVoucher. Reads COORD_SETTLER_KEY_FILE.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    try:
        rpc_url = validate_rpc_url(args.rpc_url)
        plan = build_plan(
            coord_url=args.coord_url,
            token=(args.token or "").strip() or None,
            rpc_url=rpc_url,
        )
        if args.broadcast:
            plan = run_broadcast(plan, rpc_url=rpc_url)
        if args.json or args.broadcast:
            print(json.dumps(plan, indent=2, sort_keys=True))
        else:
            print(f"mode               : {plan['mode']}")
            print(f"escrow_contract    : {plan['escrow_contract']}")
            print(f"claimable_channels : {plan['claimable_channels']}")
            for claim in plan["claims"]:
                print(f"channel_id         : {claim['channel_id']}")
                print(f"to                 : {claim['to']}")
                print(f"data               : {claim['data']}")
            print(plan["note"])
        return 0
    except (RelayerError, EscrowError) as exc:
        message = getattr(exc, "msg", None) or str(exc)
        print(message, file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
