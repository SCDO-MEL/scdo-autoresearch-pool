"""Off-chain EIP-191 cumulative micropayment vouchers and multilateral netting.

The signing digest is byte-identical to `SCDOComputeEscrow.sol`:

    keccak256(abi.encodePacked(
        "SCDO_COMPUTE_VOUCHER_V2",
        chainId,
        escrowContract,
        channelId,
        payer,
        payee,
        nonce,
        cumulativeAmountWei,
        expiresAt
    ))

wrapped with the standard EIP-191 prefix `"\\x19Ethereum Signed Message:\\n32"`.
"""
from __future__ import annotations

import re
import time
from typing import Any, Dict, List, Mapping, Optional

from ethsig import (
    SignatureError,
    addresses_equal,
    parse_enrollment_address,
    recover_personal_signer_bytes,
)
from keccak import keccak256

VOUCHER_SCHEMA = """
CREATE TABLE IF NOT EXISTS escrow_balances (
  payer TEXT PRIMARY KEY,
  balance_wei TEXT NOT NULL,
  updated_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS payment_vouchers (
  channel_id TEXT PRIMARY KEY,
  payer TEXT NOT NULL,
  payee TEXT NOT NULL,
  nonce INTEGER NOT NULL,
  cumulative_amount_wei TEXT NOT NULL,
  expires_at INTEGER NOT NULL,
  signature TEXT NOT NULL,
  verified_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_payment_vouchers_payer ON payment_vouchers(payer);
CREATE INDEX IF NOT EXISTS idx_payment_vouchers_payee ON payment_vouchers(payee);
"""

VOUCHER_DOMAIN = b"SCDO_COMPUTE_VOUCHER_V2"
DEFAULT_CHAIN_ID = 5680
_CHANNEL_RE = re.compile(r"^0x[0-9a-fA-F]{64}$")
_WEI_RE = re.compile(r"^(0|[1-9][0-9]{0,77})$")


class VoucherError(Exception):
    def __init__(self, code: int, msg: str):
        super().__init__(msg)
        self.code = code
        self.msg = msg


def _parse_address(raw: Any, field: str) -> str:
    try:
        return parse_enrollment_address(raw)
    except SignatureError as exc:
        raise VoucherError(400, f"{field} must be a 0x-prefixed 20-byte hex address") from exc


def parse_channel_id(raw: Any) -> str:
    if not isinstance(raw, str) or not _CHANNEL_RE.match(raw.strip()):
        raise VoucherError(400, "channel_id must be a 0x-prefixed 32-byte hex value")
    return "0x" + raw.strip()[2:].lower()


def parse_wei(raw: Any, field: str) -> int:
    if isinstance(raw, bool) or raw is None:
        raise VoucherError(400, f"{field} must be a non-negative integer")
    if isinstance(raw, int):
        if raw < 0:
            raise VoucherError(400, f"{field} must be a non-negative integer")
        return raw
    if isinstance(raw, str) and _WEI_RE.match(raw.strip()):
        return int(raw.strip())
    raise VoucherError(400, f"{field} must be a non-negative integer")


def parse_uint(raw: Any, field: str, *, bits: int) -> int:
    value = parse_wei(raw, field)
    if value >= (1 << bits):
        raise VoucherError(400, f"{field} exceeds uint{bits}")
    return value


def _addr_bytes(address: str) -> bytes:
    return bytes.fromhex(address[2:])


def voucher_struct_hash(
    *,
    chain_id: int,
    escrow_contract: str,
    channel_id: str,
    payer: str,
    payee: str,
    nonce: int,
    cumulative_amount_wei: int,
    expires_at: int,
) -> bytes:
    packed = (
        VOUCHER_DOMAIN
        + int(chain_id).to_bytes(32, "big")
        + _addr_bytes(escrow_contract)
        + bytes.fromhex(channel_id[2:])
        + _addr_bytes(payer)
        + _addr_bytes(payee)
        + int(nonce).to_bytes(8, "big")
        + int(cumulative_amount_wei).to_bytes(32, "big")
        + int(expires_at).to_bytes(8, "big")
    )
    return keccak256(packed)


def voucher_eip191_digest(struct_hash: bytes) -> bytes:
    prefix = b"\x19Ethereum Signed Message:\n32"
    return keccak256(prefix + struct_hash)


def recover_voucher_payer(fields: Mapping[str, Any], signature: str) -> str:
    struct_hash = voucher_struct_hash(
        chain_id=int(fields["chain_id"]),
        escrow_contract=str(fields["escrow_contract"]),
        channel_id=str(fields["channel_id"]),
        payer=str(fields["payer"]),
        payee=str(fields["payee"]),
        nonce=int(fields["nonce"]),
        cumulative_amount_wei=int(fields["cumulative_amount_wei"]),
        expires_at=int(fields["expires_at"]),
    )
    try:
        return recover_personal_signer_bytes(struct_hash, signature)
    except SignatureError as exc:
        raise VoucherError(401, "invalid voucher signature") from exc


def normalize_voucher(body: Mapping[str, Any], *, chain_id: int, escrow_contract: str) -> Dict[str, Any]:
    channel_id = parse_channel_id(body.get("channel_id") or body.get("channelId"))
    payer = _parse_address(body.get("payer"), "payer")
    payee = _parse_address(body.get("payee"), "payee")
    nonce = parse_uint(body.get("nonce"), "nonce", bits=64)
    amount = parse_wei(
        body.get("cumulative_amount_wei", body.get("cumulativeAmountWei")),
        "cumulative_amount_wei",
    )
    expires_at = parse_uint(body.get("expires_at", body.get("expiresAt")), "expires_at", bits=64)
    signature = body.get("signature")
    if not isinstance(signature, str) or not signature.strip():
        raise VoucherError(400, "signature is required")
    escrow = _parse_address(
        body.get("escrow_contract") or body.get("escrowContract") or escrow_contract,
        "escrow_contract",
    )
    chain = body.get("chain_id", body.get("chainId", chain_id))
    chain_value = parse_uint(chain, "chain_id", bits=256)
    return {
        "channel_id": channel_id,
        "payer": payer,
        "payee": payee,
        "nonce": nonce,
        "cumulative_amount_wei": amount,
        "expires_at": expires_at,
        "signature": signature.strip(),
        "escrow_contract": escrow,
        "chain_id": chain_value,
    }


def _row_voucher(row) -> Dict[str, Any]:
    return {
        "channel_id": row["channel_id"],
        "payer": row["payer"],
        "payee": row["payee"],
        "nonce": int(row["nonce"]),
        "cumulative_amount_wei": int(row["cumulative_amount_wei"]),
        "expires_at": int(row["expires_at"]),
        "signature": row["signature"],
        "verified_at": float(row["verified_at"]),
    }


class VoucherEngine:
    def __init__(self, store, *, chain_id: int = DEFAULT_CHAIN_ID, escrow_contract: Optional[str] = None):
        self.store = store
        self.chain_id = int(chain_id)
        self.escrow_contract = (escrow_contract or "0x" + "00" * 20).lower()
        if not self.escrow_contract.startswith("0x"):
            self.escrow_contract = "0x" + self.escrow_contract

    def record_escrow(self, body: Mapping[str, Any]) -> Dict[str, Any]:
        payer = _parse_address(body.get("payer"), "payer")
        balance = parse_wei(body.get("balance_wei", body.get("amount_wei")), "balance_wei")
        now = time.time()
        with self.store.lock:
            self.store.db.execute(
                "INSERT INTO escrow_balances(payer, balance_wei, updated_at) VALUES(?,?,?) "
                "ON CONFLICT(payer) DO UPDATE SET balance_wei=excluded.balance_wei, "
                "updated_at=excluded.updated_at",
                (payer, str(balance), now),
            )
            self.store.db.commit()
        return {"payer": payer, "balance_wei": balance, "updated_at": now}

    def _escrow_limit_locked(self, payer: str) -> Optional[int]:
        row = self.store.db.execute(
            "SELECT balance_wei FROM escrow_balances WHERE payer=?", (payer,)
        ).fetchone()
        if not row:
            return None
        return int(row["balance_wei"])

    def submit(self, body: Mapping[str, Any]) -> Dict[str, Any]:
        voucher = normalize_voucher(
            body, chain_id=self.chain_id, escrow_contract=self.escrow_contract
        )
        now = time.time()
        if voucher["expires_at"] <= int(now):
            raise VoucherError(400, "voucher has expired")
        recovered = recover_voucher_payer(voucher, voucher["signature"])
        if not addresses_equal(recovered, voucher["payer"]):
            raise VoucherError(401, "voucher signature does not recover payer")
        with self.store.lock:
            prev = self.store.db.execute(
                "SELECT * FROM payment_vouchers WHERE channel_id=?",
                (voucher["channel_id"],),
            ).fetchone()
            prev_nonce = int(prev["nonce"]) if prev else 0
            prev_amount = int(prev["cumulative_amount_wei"]) if prev else 0
            if voucher["nonce"] <= prev_nonce:
                raise VoucherError(409, "voucher nonce must strictly increase")
            if voucher["cumulative_amount_wei"] <= prev_amount:
                raise VoucherError(409, "cumulative_amount_wei must strictly increase")
            if prev and (
                prev["payer"] != voucher["payer"] or prev["payee"] != voucher["payee"]
            ):
                raise VoucherError(409, "channel_id is bound to a different payer/payee pair")
            limit = self._escrow_limit_locked(voucher["payer"])
            if limit is not None and voucher["cumulative_amount_wei"] > limit:
                raise VoucherError(402, "cumulative_amount_wei exceeds payer escrow limit")
            self.store.db.execute(
                "INSERT INTO payment_vouchers("
                "channel_id,payer,payee,nonce,cumulative_amount_wei,expires_at,signature,verified_at"
                ") VALUES(?,?,?,?,?,?,?,?) "
                "ON CONFLICT(channel_id) DO UPDATE SET "
                "nonce=excluded.nonce, cumulative_amount_wei=excluded.cumulative_amount_wei, "
                "expires_at=excluded.expires_at, signature=excluded.signature, "
                "verified_at=excluded.verified_at",
                (
                    voucher["channel_id"],
                    voucher["payer"],
                    voucher["payee"],
                    voucher["nonce"],
                    str(voucher["cumulative_amount_wei"]),
                    voucher["expires_at"],
                    voucher["signature"],
                    now,
                ),
            )
            self.store.db.commit()
        delta = voucher["cumulative_amount_wei"] - prev_amount
        return {
            "accepted": True,
            "channel_id": voucher["channel_id"],
            "delta_wei": delta,
            "cumulative_amount_wei": voucher["cumulative_amount_wei"],
            "nonce": voucher["nonce"],
        }

    def balance(self, address: str) -> Dict[str, Any]:
        wallet = _parse_address(address, "address")
        with self.store.lock:
            rows = self.store.db.execute(
                "SELECT * FROM payment_vouchers WHERE payer=? OR payee=? ORDER BY channel_id",
                (wallet, wallet),
            ).fetchall()
            channels = [_row_voucher(row) for row in rows]
        receivable = 0
        payable = 0
        for item in channels:
            if item["payee"] == wallet:
                receivable += item["cumulative_amount_wei"]
            if item["payer"] == wallet:
                payable += item["cumulative_amount_wei"]
        return {
            "address": wallet,
            "channels": channels,
            "total_receivable_wei": receivable,
            "total_payable_wei": payable,
        }

    def net_settlement(self, body: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
        now = int(time.time())
        with self.store.lock:
            rows = self.store.db.execute(
                "SELECT * FROM payment_vouchers WHERE expires_at > ? ORDER BY channel_id",
                (now,),
            ).fetchall()
            vouchers = [_row_voucher(row) for row in rows]
        nets: Dict[str, int] = {}
        for item in vouchers:
            amount = int(item["cumulative_amount_wei"])
            nets[item["payer"]] = nets.get(item["payer"], 0) - amount
            nets[item["payee"]] = nets.get(item["payee"], 0) + amount
        debtors = sorted(
            ((addr, -value) for addr, value in nets.items() if value < 0),
            key=lambda pair: pair[0],
        )
        creditors = sorted(
            ((addr, value) for addr, value in nets.items() if value > 0),
            key=lambda pair: pair[0],
        )
        transfers: List[Dict[str, Any]] = []
        i = 0
        j = 0
        debtors_mut = [[addr, amount] for addr, amount in debtors]
        creditors_mut = [[addr, amount] for addr, amount in creditors]
        while i < len(debtors_mut) and j < len(creditors_mut):
            pay = min(debtors_mut[i][1], creditors_mut[j][1])
            if pay > 0:
                transfers.append(
                    {
                        "from": debtors_mut[i][0],
                        "to": creditors_mut[j][0],
                        "amount_wei": pay,
                    }
                )
            debtors_mut[i][1] -= pay
            creditors_mut[j][1] -= pay
            if debtors_mut[i][1] == 0:
                i += 1
            if creditors_mut[j][1] == 0:
                j += 1
        positions = [
            {"address": addr, "net_wei": nets[addr]}
            for addr in sorted(nets)
        ]
        return {
            "positions": positions,
            "transfers": transfers,
            "vouchers": vouchers,
            "claim_ready": True,
        }


def sign_voucher(private_key: bytes, fields: Mapping[str, Any]) -> str:
    """Test helper: EIP-191 sign the canonical voucher struct hash."""
    from ethsig import sign_personal_bytes

    struct_hash = voucher_struct_hash(
        chain_id=int(fields["chain_id"]),
        escrow_contract=str(fields["escrow_contract"]),
        channel_id=str(fields["channel_id"]),
        payer=str(fields["payer"]),
        payee=str(fields["payee"]),
        nonce=int(fields["nonce"]),
        cumulative_amount_wei=int(fields["cumulative_amount_wei"]),
        expires_at=int(fields["expires_at"]),
    )
    return sign_personal_bytes(private_key, struct_hash)


def golden_vector_payload(vector: Mapping[str, Any]) -> Dict[str, Any]:
    return {
        "chain_id": int(vector["chain_id"]),
        "escrow_contract": str(vector["escrow_contract"]).lower(),
        "channel_id": str(vector["channel_id"]).lower(),
        "payer": str(vector["payer"]).lower(),
        "payee": str(vector["payee"]).lower(),
        "nonce": int(vector["nonce"]),
        "cumulative_amount_wei": int(vector["cumulative_amount_wei"]),
        "expires_at": int(vector["expires_at"]),
    }
