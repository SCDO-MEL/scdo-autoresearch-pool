"""Stdlib on-chain SCDOComputeEscrow readout and claimVoucher calldata builder.

JSON-RPC is read-only except for the optional CLI relayer. Outbound RPC URLs
must be `https://`, or `http://127.0.0.1` when coordinator test mode is on.
Unreachable RPCs degrade to `rpc_ok: false` instead of raising.
"""
from __future__ import annotations

import json
import os
import re
import socket
import threading
import time
import urllib.error
import urllib.request
from typing import Any, Dict, Mapping, Optional
from urllib.parse import urlparse

from ethsig import SignatureError, parse_enrollment_address
from keccak import keccak256
from vouchers import (
    VoucherError,
    addresses_equal,
    normalize_voucher,
    parse_channel_id,
    recover_voucher_payer,
)

DEFAULT_CHAIN_ID = 5680
DEFAULT_RPC_URL = "https://scdo.com.au/rpc/0"
DEFAULT_ESCROW_CONTRACT = "0x5eeaacf0fe11ab50343dcc5eeaf1c8cf9ed44123"
DEFAULT_WITHDRAW_DELAY_SEC = 3600
ESCROW_CACHE_TTL_SEC = 15.0
CLAIM_VOUCHER_SIGNATURE = "claimVoucher(bytes32,address,address,uint64,uint256,uint64,bytes)"
# Public mappings on SCDOComputeEscrow.sol generate these getters.
BALANCE_GETTER = "balances(address)"
CLAIMED_GETTER = "claimedAmount(bytes32)"
WITHDRAW_DELAY_GETTER = "withdrawDelay()"
CHAIN_ID_GETTER = "SCDO_SHARD0_CHAIN_ID()"
_HEX_RE = re.compile(r"^0x[0-9a-fA-F]*$")
_ZERO_ADDRESS = "0x" + "00" * 20


class EscrowError(Exception):
    def __init__(self, code: int, msg: str):
        super().__init__(msg)
        self.code = code
        self.msg = msg


def _env_flag(name: str) -> bool:
    return (os.environ.get(name) or "").strip().lower() in ("1", "true", "yes")


def rpc_test_mode() -> bool:
    return _env_flag("COORD_TEST_MODE") or _env_flag("COORD_FEDERATION_ALLOW_LOOPBACK")


def selector(signature: str) -> bytes:
    return keccak256(signature.encode("ascii"))[:4]


def _u256(value: int) -> bytes:
    if value < 0 or value >= 2**256:
        raise EscrowError(400, "integer out of uint256 range")
    return int(value).to_bytes(32, "big")


def _addr_word(address: str) -> bytes:
    return bytes.fromhex(address[2:]).rjust(32, b"\x00")


def _bytes32(hex_value: str) -> bytes:
    text = hex_value[2:] if hex_value.startswith("0x") else hex_value
    if len(text) != 64:
        raise EscrowError(400, "bytes32 value must be 32 bytes")
    return bytes.fromhex(text)


def _pad_bytes(blob: bytes) -> bytes:
    pad = (32 - (len(blob) % 32)) % 32
    return blob + (b"\x00" * pad)


def parse_escrow_address(raw: Any) -> str:
    try:
        return parse_enrollment_address(raw)
    except SignatureError as exc:
        raise EscrowError(400, "escrow contract must be a 0x-prefixed 20-byte hex address") from exc


def configured_escrow_contract(explicit: Optional[str] = None) -> str:
    raw = (explicit or os.environ.get("COORD_ESCROW_CONTRACT") or DEFAULT_ESCROW_CONTRACT).strip()
    if not raw.startswith("0x"):
        raw = "0x" + raw
    address = parse_escrow_address(raw)
    if address == _ZERO_ADDRESS:
        return parse_escrow_address(DEFAULT_ESCROW_CONTRACT)
    return address


def configured_rpc_url(explicit: Optional[str] = None) -> str:
    return (explicit or os.environ.get("COORD_ESCROW_RPC_URL") or DEFAULT_RPC_URL).strip()


def configured_chain_id() -> int:
    raw = (os.environ.get("COORD_CHAIN_ID") or str(DEFAULT_CHAIN_ID)).strip()
    try:
        return int(raw)
    except ValueError:
        return DEFAULT_CHAIN_ID


def validate_rpc_url(raw: Any, *, allow_loopback: Optional[bool] = None) -> str:
    if not isinstance(raw, str) or not raw.strip():
        raise EscrowError(400, "rpc_url must be a non-empty https URL")
    text = raw.strip()
    parsed = urlparse(text)
    hostname = (parsed.hostname or "").lower()
    if not hostname:
        raise EscrowError(400, "rpc_url must include a hostname")
    if parsed.username or parsed.password:
        raise EscrowError(400, "rpc_url must not include credentials")
    allowed_loopback = rpc_test_mode() if allow_loopback is None else bool(allow_loopback)
    if parsed.scheme == "https":
        return text
    if parsed.scheme == "http" and hostname == "127.0.0.1" and allowed_loopback:
        return text
    raise EscrowError(400, "rpc_url must use https, or http://127.0.0.1 in test mode")


def redact_rpc_url(rpc_url: str) -> str:
    if rpc_url.rstrip("/") == DEFAULT_RPC_URL.rstrip("/"):
        return DEFAULT_RPC_URL
    return "redacted"


def _rpc_timeout(explicit: Optional[float] = None) -> float:
    if explicit is not None:
        return max(0.2, float(explicit))
    raw = (os.environ.get("COORD_ESCROW_RPC_TIMEOUT") or "").strip()
    if not raw:
        return 5.0
    try:
        return max(0.2, float(raw))
    except ValueError:
        return 5.0


def json_rpc(
    rpc_url: str,
    method: str,
    params: list,
    *,
    timeout: float = 5.0,
    allow_loopback: Optional[bool] = None,
) -> Any:
    url = validate_rpc_url(rpc_url, allow_loopback=allow_loopback)
    payload = json.dumps(
        {"jsonrpc": "2.0", "id": 1, "method": method, "params": params}
    ).encode("utf-8")
    request = urllib.request.Request(
        url,
        data=payload,
        method="POST",
        headers={"Accept": "application/json", "Content-Type": "application/json"},
    )
    parsed = urlparse(request.full_url)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise EscrowError(400, "rpc_url must be http or https with a hostname")
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:  # nosec B310
            raw = response.read()
    except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, socket.timeout, OSError) as exc:
        raise EscrowError(504, f"rpc request failed: {exc}") from exc
    try:
        decoded = json.loads(raw.decode("utf-8") or "{}")
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise EscrowError(502, "rpc returned invalid JSON") from exc
    if not isinstance(decoded, dict):
        raise EscrowError(502, "rpc returned a non-object payload")
    if decoded.get("error"):
        raise EscrowError(502, "rpc returned an error")
    return decoded.get("result")


def _hex_to_int(raw: Any) -> int:
    if isinstance(raw, int):
        return raw
    if not isinstance(raw, str) or not raw.startswith("0x"):
        raise EscrowError(502, "rpc result is not a hex quantity")
    text = raw[2:] or "0"
    return int(text, 16)


def eth_call(
    rpc_url: str,
    contract_address: str,
    data: str,
    *,
    timeout: float = 5.0,
    allow_loopback: Optional[bool] = None,
) -> str:
    result = json_rpc(
        rpc_url,
        "eth_call",
        [{"to": contract_address, "data": data}, "latest"],
        timeout=timeout,
        allow_loopback=allow_loopback,
    )
    if not isinstance(result, str) or not _HEX_RE.match(result):
        raise EscrowError(502, "eth_call returned a non-hex result")
    return result


def _offline_summary(contract_address: str, rpc_url: str) -> Dict[str, Any]:
    return {
        "rpc_ok": False,
        "chain_id": configured_chain_id(),
        "escrow_contract": contract_address,
        "rpc_url": redact_rpc_url(rpc_url),
        "tvl_wei": None,
        "withdraw_delay_sec": None,
        "block_number": None,
        "onchain_chain_id": None,
    }


def read_escrow_summary(
    rpc_url: str,
    contract_address: str,
    timeout: float = 5.0,
    *,
    allow_loopback: Optional[bool] = None,
) -> Dict[str, Any]:
    """Read TVL, block number, withdrawDelay, and chain id. Never raises on RPC failure."""
    try:
        contract = parse_escrow_address(contract_address)
        url = validate_rpc_url(rpc_url, allow_loopback=allow_loopback)
        wait = _rpc_timeout(timeout)
        balance_hex = json_rpc(
            url, "eth_getBalance", [contract, "latest"], timeout=wait, allow_loopback=allow_loopback
        )
        block_hex = json_rpc(
            url, "eth_blockNumber", [], timeout=wait, allow_loopback=allow_loopback
        )
        delay_hex = eth_call(
            url,
            contract,
            "0x" + selector(WITHDRAW_DELAY_GETTER).hex(),
            timeout=wait,
            allow_loopback=allow_loopback,
        )
        chain_hex = eth_call(
            url,
            contract,
            "0x" + selector(CHAIN_ID_GETTER).hex(),
            timeout=wait,
            allow_loopback=allow_loopback,
        )
        return {
            "rpc_ok": True,
            "chain_id": configured_chain_id(),
            "escrow_contract": contract,
            "rpc_url": redact_rpc_url(url),
            "tvl_wei": _hex_to_int(balance_hex),
            "withdraw_delay_sec": _hex_to_int(delay_hex),
            "block_number": _hex_to_int(block_hex),
            "onchain_chain_id": _hex_to_int(chain_hex),
        }
    except (EscrowError, ValueError, TypeError):
        try:
            contract = parse_escrow_address(contract_address)
        except EscrowError:
            contract = str(contract_address)
        return _offline_summary(contract, str(rpc_url))


def read_account_escrow(
    rpc_url: str,
    contract_address: str,
    account_address: str,
    timeout: float = 5.0,
    *,
    allow_loopback: Optional[bool] = None,
) -> Dict[str, Any]:
    contract = parse_escrow_address(contract_address)
    account = parse_escrow_address(account_address)
    data = "0x" + (selector(BALANCE_GETTER) + _addr_word(account)).hex()
    try:
        raw = eth_call(
            rpc_url,
            contract,
            data,
            timeout=_rpc_timeout(timeout),
            allow_loopback=allow_loopback,
        )
        return {
            "rpc_ok": True,
            "account": account,
            "escrow_contract": contract,
            "balance_wei": _hex_to_int(raw),
        }
    except (EscrowError, ValueError, TypeError):
        return {
            "rpc_ok": False,
            "account": account,
            "escrow_contract": contract,
            "balance_wei": None,
        }


def read_settled_cumulative(
    rpc_url: str,
    contract_address: str,
    channel_id_hex: str,
    timeout: float = 5.0,
    *,
    allow_loopback: Optional[bool] = None,
) -> Dict[str, Any]:
    contract = parse_escrow_address(contract_address)
    try:
        channel_id = parse_channel_id(channel_id_hex)
    except VoucherError as exc:
        raise EscrowError(exc.code, exc.msg) from exc
    data = "0x" + (selector(CLAIMED_GETTER) + _bytes32(channel_id)).hex()
    try:
        raw = eth_call(
            rpc_url,
            contract,
            data,
            timeout=_rpc_timeout(timeout),
            allow_loopback=allow_loopback,
        )
        return {
            "rpc_ok": True,
            "channel_id": channel_id,
            "escrow_contract": contract,
            "claimed_amount_wei": _hex_to_int(raw),
        }
    except (EscrowError, ValueError, TypeError):
        return {
            "rpc_ok": False,
            "channel_id": channel_id,
            "escrow_contract": contract,
            "claimed_amount_wei": None,
        }


def encode_claim_voucher_calldata(voucher: Mapping[str, Any]) -> str:
    """ABI-encode claimVoucher(bytes32,address,address,uint64,uint256,uint64,bytes)."""
    try:
        channel_id = parse_channel_id(voucher.get("channel_id") or voucher.get("channelId"))
        payer = parse_escrow_address(voucher.get("payer"))
        payee = parse_escrow_address(voucher.get("payee"))
    except VoucherError as exc:
        raise EscrowError(exc.code, exc.msg) from exc
    nonce = int(voucher.get("nonce"))
    amount = int(voucher.get("cumulative_amount_wei", voucher.get("cumulativeAmountWei")))
    expires_at = int(voucher.get("expires_at", voucher.get("expiresAt")))
    signature = voucher.get("signature")
    if not isinstance(signature, str) or not signature.startswith("0x"):
        raise EscrowError(400, "signature must be a 0x-prefixed hex string")
    try:
        sig = bytes.fromhex(signature[2:])
    except ValueError as exc:
        raise EscrowError(400, "signature must be a 0x-prefixed hex string") from exc
    if len(sig) != 65:
        raise EscrowError(400, "signature must be 65 bytes")
    head = (
        _bytes32(channel_id)
        + _addr_word(payer)
        + _addr_word(payee)
        + _u256(nonce)
        + _u256(amount)
        + _u256(expires_at)
        + _u256(32 * 7)
    )
    tail = _u256(len(sig)) + _pad_bytes(sig)
    return "0x" + (selector(CLAIM_VOUCHER_SIGNATURE) + head + tail).hex()


def sqlite_voucher_summary(store) -> Dict[str, Any]:
    now = int(time.time())
    with store.lock:
        rows = store.db.execute(
            "SELECT channel_id, cumulative_amount_wei, expires_at FROM payment_vouchers"
        ).fetchall()
    tracked = len(rows)
    pending = 0
    total = 0
    for row in rows:
        amount = int(row["cumulative_amount_wei"])
        total += amount
        if int(row["expires_at"]) > now:
            pending += 1
    return {
        "tracked_channels": tracked,
        "pending_vouchers": pending,
        "total_cumulative_wei": total,
    }


def load_channel_voucher(store, channel_id: str) -> Dict[str, Any]:
    try:
        channel = parse_channel_id(channel_id)
    except VoucherError as exc:
        raise EscrowError(exc.code, exc.msg) from exc
    with store.lock:
        row = store.db.execute(
            "SELECT * FROM payment_vouchers WHERE channel_id=?", (channel,)
        ).fetchone()
    if not row:
        raise EscrowError(404, "no signed voucher is stored for channel_id")
    return {
        "channel_id": row["channel_id"],
        "payer": row["payer"],
        "payee": row["payee"],
        "nonce": int(row["nonce"]),
        "cumulative_amount_wei": int(row["cumulative_amount_wei"]),
        "expires_at": int(row["expires_at"]),
        "signature": row["signature"],
        "escrow_contract": store.vouchers.escrow_contract,
        "chain_id": store.vouchers.chain_id,
    }


def prepare_claim(store, body: Mapping[str, Any]) -> Dict[str, Any]:
    voucher = load_channel_voucher(store, body.get("channel_id"))
    now = int(time.time())
    if int(voucher["expires_at"]) <= now:
        raise EscrowError(400, "voucher has expired")
    engine_contract = store.vouchers.escrow_contract
    contract = configured_escrow_contract(
        None if engine_contract == _ZERO_ADDRESS else engine_contract
    )
    chain_id = int(store.vouchers.chain_id or configured_chain_id())
    fields = dict(voucher)
    fields["escrow_contract"] = engine_contract if engine_contract != _ZERO_ADDRESS else contract
    fields["chain_id"] = chain_id
    try:
        normalized = normalize_voucher(
            fields, chain_id=chain_id, escrow_contract=fields["escrow_contract"]
        )
        recovered = recover_voucher_payer(normalized, normalized["signature"])
    except VoucherError as exc:
        raise EscrowError(exc.code, exc.msg) from exc
    if not addresses_equal(recovered, normalized["payer"]):
        raise EscrowError(401, "voucher signature does not recover payer")
    data = encode_claim_voucher_calldata(normalized)
    public_voucher = {
        "channel_id": normalized["channel_id"],
        "payer": normalized["payer"],
        "payee": normalized["payee"],
        "nonce": normalized["nonce"],
        "cumulative_amount_wei": normalized["cumulative_amount_wei"],
        "expires_at": normalized["expires_at"],
        "signature": normalized["signature"],
        "escrow_contract": normalized["escrow_contract"],
        "chain_id": normalized["chain_id"],
    }
    return {
        "to": contract,
        "chain_id": chain_id,
        "data": data,
        "voucher": public_voucher,
    }


class EscrowStatusCache:
    def __init__(self, ttl_sec: float = ESCROW_CACHE_TTL_SEC):
        self.ttl_sec = float(ttl_sec)
        self.lock = threading.Lock()
        self.cached_at = 0.0
        self.payload: Optional[Dict[str, Any]] = None

    def get(self, store, *, rpc_url: Optional[str] = None, timeout: Optional[float] = None) -> Dict[str, Any]:
        now = time.time()
        with self.lock:
            if self.payload is not None and (now - self.cached_at) < self.ttl_sec:
                live = dict(self.payload)
            else:
                live = None
        if live is None:
            contract = configured_escrow_contract(
                None if store.vouchers.escrow_contract == _ZERO_ADDRESS else store.vouchers.escrow_contract
            )
            url = configured_rpc_url(rpc_url)
            summary = read_escrow_summary(url, contract, timeout=_rpc_timeout(timeout))
            with self.lock:
                self.payload = summary
                self.cached_at = time.time()
            live = dict(summary)
        live.update(sqlite_voucher_summary(store))
        live["chain_id"] = int(store.vouchers.chain_id or configured_chain_id())
        live["escrow_contract"] = configured_escrow_contract(
            None if store.vouchers.escrow_contract == _ZERO_ADDRESS else store.vouchers.escrow_contract
        )
        live["rpc_url"] = redact_rpc_url(configured_rpc_url(rpc_url))
        if live.get("withdraw_delay_sec") is None:
            live["withdraw_delay_sec"] = DEFAULT_WITHDRAW_DELAY_SEC
        return live


def encode_selector_hex(signature: str) -> str:
    return "0x" + selector(signature).hex()


def rlp_encode(item: Any) -> bytes:
    if isinstance(item, int):
        if item < 0:
            raise EscrowError(400, "rlp cannot encode a negative integer")
        if item == 0:
            return b"\x80"
        raw = item.to_bytes((item.bit_length() + 7) // 8, "big")
        return rlp_encode(raw)
    if isinstance(item, (bytes, bytearray)):
        blob = bytes(item)
        if len(blob) == 1 and blob[0] < 0x80:
            return blob
        return _rlp_length(len(blob), 0x80) + blob
    if isinstance(item, (list, tuple)):
        payload = b"".join(rlp_encode(part) for part in item)
        return _rlp_length(len(payload), 0xC0) + payload
    raise EscrowError(400, "unsupported rlp type")


def _rlp_length(length: int, offset: int) -> bytes:
    if length < 56:
        return bytes([offset + length])
    raw = length.to_bytes((length.bit_length() + 7) // 8, "big")
    return bytes([offset + 55 + len(raw)]) + raw


def sign_legacy_transaction(
    private_key: bytes,
    *,
    nonce: int,
    gas_price: int,
    gas: int,
    to: str,
    data: str,
    chain_id: int,
    value: int = 0,
) -> str:
    from ethsig import sign_digest

    to_bytes = bytes.fromhex(parse_escrow_address(to)[2:])
    data_bytes = bytes.fromhex(data[2:] if data.startswith("0x") else data)
    unsigned = [nonce, gas_price, gas, to_bytes, value, data_bytes, chain_id, 0, 0]
    digest = keccak256(rlp_encode(unsigned))
    signature = sign_digest(private_key, digest)
    blob = bytes.fromhex(signature[2:])
    r = int.from_bytes(blob[0:32], "big")
    s = int.from_bytes(blob[32:64], "big")
    rec_id = blob[64] - 27 if blob[64] >= 27 else blob[64]
    v = rec_id + 35 + (2 * int(chain_id))
    signed = [nonce, gas_price, gas, to_bytes, value, data_bytes, v, r, s]
    return "0x" + rlp_encode(signed).hex()


def read_hex_key_file(path: str) -> bytes:
    if not path or not str(path).strip():
        raise EscrowError(400, "settler key file path is required")
    try:
        with open(path, encoding="utf-8") as handle:
            raw = handle.read().strip()
    except OSError as exc:
        raise EscrowError(400, "cannot read settler key file") from exc
    if raw.startswith("{"):
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise EscrowError(400, "settler key file JSON is invalid") from exc
        raw = str(parsed.get("private_key") or parsed.get("privateKey") or "").strip()
    if raw.startswith("0x") or raw.startswith("0X"):
        raw = raw[2:]
    if len(raw) != 64 or any(ch not in "0123456789abcdefABCDEF" for ch in raw):
        raise EscrowError(400, "settler key file must contain a 32-byte hex private key")
    return bytes.fromhex(raw)


def broadcast_claim(
    *,
    rpc_url: str,
    private_key: bytes,
    to: str,
    data: str,
    chain_id: int,
    timeout: float = 10.0,
) -> Dict[str, Any]:
    from ethsig import private_key_to_address

    url = validate_rpc_url(rpc_url)
    wait = _rpc_timeout(timeout)
    onchain_chain = _hex_to_int(json_rpc(url, "eth_chainId", [], timeout=wait))
    if onchain_chain != int(chain_id):
        raise EscrowError(400, "rpc chain_id does not match the voucher chain_id")
    sender = private_key_to_address(private_key)
    nonce = _hex_to_int(json_rpc(url, "eth_getTransactionCount", [sender, "pending"], timeout=wait))
    gas_price = _hex_to_int(json_rpc(url, "eth_gasPrice", [], timeout=wait))
    try:
        estimated = json_rpc(
            url,
            "eth_estimateGas",
            [{"from": sender, "to": to, "data": data, "value": "0x0"}],
            timeout=wait,
        )
        gas = int(_hex_to_int(estimated) * 1.25)
    except EscrowError:
        gas = 250000
    raw_tx = sign_legacy_transaction(
        private_key,
        nonce=nonce,
        gas_price=gas_price,
        gas=gas,
        to=to,
        data=data,
        chain_id=int(chain_id),
    )
    tx_hash = json_rpc(url, "eth_sendRawTransaction", [raw_tx], timeout=wait)
    return {"from": sender, "tx_hash": tx_hash, "nonce": nonce}
