#!/usr/bin/env python3
"""Prepare PoolRewardDistributor finalizePool / claim calldata from a verified ledger.

Safety defaults:
  * Dry-run is the DEFAULT. This CLI never signs or broadcasts a transaction.
  * Refuses empty credits, missing payout addresses, and malformed addresses.
  * Ledger, pool, and deployment paths stay inside a trusted root.
  * Never reads or writes private keys.

Examples:
  python3 tools/prepare_pool_payout.py --campaign-id 1 --snapshot-index 0 --ledger ledger.json --pool pool.json
  python3 tools/prepare_pool_payout.py --campaign-id 1 --snapshot-index 0 --coord-url http://127.0.0.1:8787 --json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import record_pool_snapshot as snap  # noqa: E402

CHAIN_ID = 5680
DEFAULT_RPC = "https://scdo.com.au/rpc/0"
# Selectors from keccak256 of the canonical signatures.
FINALIZE_POOL_SELECTOR = "0854d320"  # finalizePool(uint256,uint256,address[],uint256[])
CLAIM_SELECTOR = "379607f5"  # claim(uint256)
CREATE_POOL_SELECTOR = "87bb19e9"  # createPool(uint256,uint64)
RECLAIM_SELECTOR = "246efbee"  # reclaimUnclaimed(uint256,address)


class PayoutError(snap.SnapshotError):
    """User-facing CLI error. Message must never contain key material."""


def encode_finalize_pool(
    campaign_id: int,
    snapshot_index: int,
    workers: Sequence[str],
    credits: Sequence[int],
) -> str:
    if len(workers) != len(credits):
        raise PayoutError("workers and credits length mismatch")
    n = len(workers)
    if n == 0:
        raise PayoutError("finalizePool requires at least one credited worker")
    head = snap._u256(campaign_id) + snap._u256(snapshot_index)
    offset_workers = 32 * 4
    offset_credits = offset_workers + 32 + 32 * n
    body = snap._u256(offset_workers) + snap._u256(offset_credits)
    body += snap._u256(n)
    seen = set()
    for worker in workers:
        addr = snap.normalize_address(worker)
        if not addr:
            raise PayoutError("missing payout address")
        if addr in seen:
            raise PayoutError(f"duplicate payout address {addr}")
        seen.add(addr)
        body += bytes.fromhex(addr[2:]).rjust(32, b"\x00")
    body += snap._u256(n)
    for units in credits:
        value = int(units)
        if value <= 0:
            raise PayoutError("credit units must be > 0")
        body += snap._u256(value)
    return "0x" + FINALIZE_POOL_SELECTOR + (head + body).hex()


def encode_claim(campaign_id: int) -> str:
    return "0x" + CLAIM_SELECTOR + snap._u256(campaign_id).hex()


def encode_create_pool(campaign_id: int, claim_deadline: int) -> str:
    if int(claim_deadline) <= 0:
        raise PayoutError("claimDeadline must be a unix timestamp")
    return "0x" + CREATE_POOL_SELECTOR + snap._u256(campaign_id).hex() + snap._u256(int(claim_deadline)).hex()


def credit_rows(ledger: Mapping[str, Any], payout_map: Mapping[str, str]) -> List[Dict[str, Any]]:
    rows = snap.credit_rows(ledger, payout_map)
    if not rows:
        raise PayoutError("no credited workers with payout addresses")
    return rows


def build_plan(
    *,
    ledger: Mapping[str, Any],
    payout_map: Mapping[str, str],
    snapshot_index: int,
    claim_deadline: Optional[int] = None,
    distributor: str = "",
) -> Dict[str, Any]:
    credits_total = snap.total_credits(ledger)
    snap.refuse_empty_credits(credits_total)
    rows = credit_rows(ledger, payout_map)
    units_sum = sum(int(row["credit_units"]) for row in rows)
    if units_sum != credits_total:
        raise PayoutError(
            f"credited payout rows sum to {units_sum}, ledger totalCredits is {credits_total}"
        )
    campaign_id = int(ledger["campaign_id"])
    workers = [row["payout"] for row in rows]
    units = [int(row["credit_units"]) for row in rows]
    plan = {
        "mode": "dry-run",
        "broadcast": False,
        "chainId": CHAIN_ID,
        "network": "SCDO Shard0",
        "rpc": DEFAULT_RPC,
        "contract": {
            "name": "PoolRewardDistributor",
            "address": snap.normalize_address(distributor) if distributor else None,
        },
        "campaignId": campaign_id,
        "snapshotIndex": int(snapshot_index),
        "ledgerHash": snap.ledger_hash(ledger),
        "totalCredits": credits_total,
        "workerCount": len(rows),
        "workers": rows,
        "finalizePool": {
            "method": "finalizePool",
            "selector": "0x" + FINALIZE_POOL_SELECTOR,
            "calldata": encode_finalize_pool(campaign_id, int(snapshot_index), workers, units),
        },
        "claim": {
            "method": "claim",
            "selector": "0x" + CLAIM_SELECTOR,
            "calldata": encode_claim(campaign_id),
            "note": "Each credited payout address submits this claim; the CLI does not send it.",
        },
        "note": (
            "Dry-run only. No transaction was signed or broadcast. "
            "Fund createPool / topUpPool and submit finalizePool / claim from an operator wallet."
        ),
    }
    if claim_deadline is not None:
        plan["createPool"] = {
            "method": "createPool",
            "selector": "0x" + CREATE_POOL_SELECTOR,
            "claimDeadline": int(claim_deadline),
            "calldata": encode_create_pool(campaign_id, int(claim_deadline)),
            "note": "Send native SCDO as msg.value; this CLI does not fund the pool.",
        }
    return plan


def render_human(plan: Mapping[str, Any]) -> str:
    lines = [
        f"mode          : {plan['mode']}",
        f"broadcast     : {plan['broadcast']}",
        f"chainId       : {plan['chainId']}",
        f"campaignId    : {plan['campaignId']}",
        f"snapshotIndex : {plan['snapshotIndex']}",
        f"ledgerHash    : {plan['ledgerHash']}",
        f"totalCredits  : {plan['totalCredits']}",
        f"workerCount   : {plan['workerCount']}",
        f"finalizePool  : {plan['finalizePool']['calldata']}",
        f"claim         : {plan['claim']['calldata']}",
    ]
    created = plan.get("createPool")
    if created:
        lines.append(f"createPool    : {created['calldata']}")
    for row in plan.get("workers") or []:
        lines.append(
            f"  payout {row['payout']} worker={row['worker_id']} units={row['credit_units']}"
        )
    lines.append(plan.get("note") or "")
    return "\n".join(lines)


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prepare PoolRewardDistributor finalize/claim calldata (dry-run only)"
    )
    parser.add_argument("--campaign-id", type=int, required=True)
    parser.add_argument("--snapshot-index", type=int, required=True)
    parser.add_argument("--ledger", help="Local contribution ledger JSON")
    parser.add_argument("--coord-url", default=os.environ.get("COORD_URL", snap.DEFAULT_COORD_URL))
    parser.add_argument("--pool", help="Local pool JSON with worker payout_address values")
    parser.add_argument("--claim-deadline", type=int, default=0, help="Optional unix deadline for createPool calldata")
    parser.add_argument("--distributor", default="", help="Optional deployed distributor address")
    parser.add_argument("--json", action="store_true")
    parser.add_argument(
        "--token",
        default=os.environ.get("COORD_ADMIN_TOKEN", ""),
        help="Optional coordinator token; contributions reads are public",
    )
    parser.add_argument(
        "--broadcast",
        action="store_true",
        help=argparse.SUPPRESS,
    )
    return parser.parse_args(argv)


def run(argv: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    args = parse_args(argv)
    if args.broadcast:
        raise PayoutError("this helper is dry-run only and refuses --broadcast")
    if args.snapshot_index < 0:
        raise PayoutError("snapshotIndex must be >= 0")
    payload = snap.load_ledger_payload(
        campaign_id=args.campaign_id,
        ledger_path=args.ledger,
        coord_url=args.coord_url,
        token=args.token or None,
    )
    ledger = snap.extract_ledger(payload, campaign_id=args.campaign_id)
    payout_map = snap.payout_map_from_ledger_payload(payload)
    payout_map.update(
        snap.load_payout_map(
            campaign_id=args.campaign_id,
            pool_path=args.pool,
            coord_url=args.coord_url,
            token=args.token or None,
            ledger_from_coord=not bool(args.ledger),
        )
    )
    plan = build_plan(
        ledger=ledger,
        payout_map=payout_map,
        snapshot_index=args.snapshot_index,
        claim_deadline=args.claim_deadline or None,
        distributor=args.distributor,
    )
    if args.json:
        print(json.dumps(plan, indent=2, sort_keys=True))
    else:
        print(render_human(plan))
    return plan


def main(argv: Optional[Sequence[str]] = None) -> int:
    try:
        run(argv)
    except snap.SnapshotError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
