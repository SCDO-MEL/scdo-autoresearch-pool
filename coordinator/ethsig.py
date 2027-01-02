"""EIP-55 addresses and EIP-191 personal_sign recovery (stdlib / pure Python).

The coordinator stays stdlib-only: unit-test CI does not install eth_account
or coincurve. Verification uses Keccak-256 plus secp256k1 ecrecover.
"""
from __future__ import annotations

import hashlib
import hmac
import re
from typing import Optional, Tuple

from keccak import keccak256

# secp256k1 domain parameters
_P = 0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFEFFFFFC2F
_N = 0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFEBAAEDCE6AF48A03BBFD25E8CD0364141
_GX = 0x79BE667EF9DCBBAC55A06295CE870B07029BFCDB2DCE28D959F2815B16F81798
_GY = 0x483ADA7726A3C4655DA4FBFC0E1108A8FD17B448A68554199C47D08FFB10D4B8
_G = (_GX, _GY)
_HALF_N = _N // 2

_ADDR_RE = re.compile(r"^0x[0-9a-fA-F]{40}$")
_SIG_RE = re.compile(r"^0x[0-9a-fA-F]{130}$")
_WORKER_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,63}$")


class SignatureError(ValueError):
    """Raised when an address, identity field, or signature is invalid."""


def parse_worker_label(raw, field: str) -> str:
    if not isinstance(raw, str):
        raise SignatureError(f"{field} must be a string")
    value = raw.strip()
    if not _WORKER_RE.match(value):
        raise SignatureError(
            f"{field} must be 1-64 chars of letters, digits, '.', '_', ':', or '-'"
        )
    return value


def to_checksum_address(address: str) -> str:
    body = address[2:].lower()
    digest = keccak256(body.encode("ascii")).hex()
    out = ["0x"]
    for i, ch in enumerate(body):
        out.append(ch.upper() if int(digest[i], 16) >= 8 else ch)
    return "".join(out)


def parse_enrollment_address(raw) -> str:
    """Require a 0x 20-byte address. Mixed-case values must be valid EIP-55."""
    if not isinstance(raw, str):
        raise SignatureError("payout_address must be a 0x-prefixed 20-byte hex address")
    value = raw.strip()
    if not _ADDR_RE.match(value):
        raise SignatureError("payout_address must be a 0x-prefixed 20-byte hex address")
    body = value[2:]
    if body != body.lower() and body != body.upper():
        if to_checksum_address(value) != "0x" + body:
            raise SignatureError("payout_address has an invalid EIP-55 checksum")
    return "0x" + body.lower()


def personal_sign_digest(message: str) -> bytes:
    payload = message.encode("utf-8")
    prefix = b"\x19Ethereum Signed Message:\n" + str(len(payload)).encode("ascii") + payload
    return keccak256(prefix)


def personal_sign_digest_bytes(payload: bytes) -> bytes:
    """EIP-191 digest over raw bytes. A 32-byte payload uses the `\\n32` prefix."""
    if not isinstance(payload, (bytes, bytearray)):
        raise SignatureError("payload must be bytes")
    blob = bytes(payload)
    prefix = b"\x19Ethereum Signed Message:\n" + str(len(blob)).encode("ascii") + blob
    return keccak256(prefix)


def _inv(value: int, modulus: int) -> int:
    return pow(value, -1, modulus)


def _on_curve(point: Optional[Tuple[int, int]]) -> bool:
    if point is None:
        return True
    x, y = point
    return (y * y - (x * x * x + 7)) % _P == 0


def _add(p1, p2):
    if p1 is None:
        return p2
    if p2 is None:
        return p1
    x1, y1 = p1
    x2, y2 = p2
    if x1 == x2 and (y1 + y2) % _P == 0:
        return None
    if p1 == p2:
        slope = (3 * x1 * x1) * _inv(2 * y1, _P) % _P
    else:
        slope = (y2 - y1) * _inv((x2 - x1) % _P, _P) % _P
    x3 = (slope * slope - x1 - x2) % _P
    y3 = (slope * (x1 - x3) - y1) % _P
    return (x3, y3)


def _mul(scalar: int, point):
    result = None
    addend = point
    k = scalar % _N
    while k:
        if k & 1:
            result = _add(result, addend)
        addend = _add(addend, addend)
        k >>= 1
    return result


def _decompress(x: int, odd: bool) -> Optional[Tuple[int, int]]:
    if x >= _P:
        return None
    y_sq = (pow(x, 3, _P) + 7) % _P
    y = pow(y_sq, (_P + 1) // 4, _P)
    if (y * y) % _P != y_sq:
        return None
    if (y & 1) != int(odd):
        y = _P - y
    point = (x, y)
    return point if _on_curve(point) else None


def _pubkey_to_address(point: Tuple[int, int]) -> str:
    raw = point[0].to_bytes(32, "big") + point[1].to_bytes(32, "big")
    return "0x" + keccak256(raw).hex()[-40:]


def parse_signature(raw) -> Tuple[int, int, int]:
    if not isinstance(raw, str):
        raise SignatureError("signature must be a 65-byte 0x hex string")
    value = raw.strip()
    if not _SIG_RE.match(value):
        raise SignatureError("signature must be a 65-byte 0x hex string")
    blob = bytes.fromhex(value[2:])
    r = int.from_bytes(blob[0:32], "big")
    s = int.from_bytes(blob[32:64], "big")
    v = blob[64]
    if v in (0, 1):
        rec_id = v
    elif v in (27, 28):
        rec_id = v - 27
    else:
        raise SignatureError("signature recovery id must be 0, 1, 27, or 28")
    if not (1 <= r < _N and 1 <= s < _N):
        raise SignatureError("signature r/s out of range")
    if s > _HALF_N:
        raise SignatureError("signature s value is not canonical")
    return r, s, rec_id


def recover_digest_signer(digest: bytes, signature: str) -> str:
    """Recover the 0x lowercase address that signed a 32-byte digest."""
    if not isinstance(digest, (bytes, bytearray)) or len(digest) != 32:
        raise SignatureError("digest must be 32 bytes")
    r, s, rec_id = parse_signature(signature)
    return _recover_from_digest(bytes(digest), r, s, rec_id)


def recover_personal_signer_bytes(payload: bytes, signature: str) -> str:
    """Recover the signer of an EIP-191 personal_sign over raw bytes."""
    return recover_digest_signer(personal_sign_digest_bytes(payload), signature)


def recover_personal_signer(message: str, signature: str) -> str:
    """Recover the 0x lowercase address that produced an EIP-191 personal_sign."""
    digest = personal_sign_digest(message)
    r, s, rec_id = parse_signature(signature)
    return _recover_from_digest(digest, r, s, rec_id)


def _recover_from_digest(digest: bytes, r: int, s: int, rec_id: int) -> str:
    x = r
    if rec_id >= 2:
        x += _N
    point_r = _decompress(x, bool(rec_id & 1))
    if point_r is None:
        raise SignatureError("signature recovery failed")
    z = int.from_bytes(digest, "big")
    r_inv = _inv(r, _N)
    # Q = r^-1 (sR - zG)
    s_r = _mul(s, point_r)
    z_g = _mul(z, _G)
    if z_g is None:
        raise SignatureError("signature recovery failed")
    neg_z_g = (z_g[0], (-z_g[1]) % _P)
    point_q = _mul(r_inv, _add(s_r, neg_z_g))
    if point_q is None or not _on_curve(point_q):
        raise SignatureError("signature recovery failed")
    return _pubkey_to_address(point_q)


def addresses_equal(left: str, right: str) -> bool:
    return hmac.compare_digest(left.lower(), right.lower())


def _rfc6979_k(priv: int, digest: bytes) -> int:
    """Deterministic nonce (RFC 6979, HMAC-SHA256) for test signing only."""
    x = priv.to_bytes(32, "big")
    h1 = digest
    v = b"\x01" * 32
    k = b"\x00" * 32
    k = hmac.new(k, v + b"\x00" + x + h1, hashlib.sha256).digest()
    v = hmac.new(k, v, hashlib.sha256).digest()
    k = hmac.new(k, v + b"\x01" + x + h1, hashlib.sha256).digest()
    v = hmac.new(k, v, hashlib.sha256).digest()
    while True:
        v = hmac.new(k, v, hashlib.sha256).digest()
        nonce = int.from_bytes(v, "big")
        if 1 <= nonce < _N:
            return nonce
        k = hmac.new(k, v + b"\x00", hashlib.sha256).digest()
        v = hmac.new(k, v, hashlib.sha256).digest()


def sign_digest(private_key: bytes, digest: bytes) -> str:
    """Create a 0x r||s||v signature over a 32-byte digest. Test helper only."""
    if len(private_key) != 32:
        raise SignatureError("private key must be 32 bytes")
    if not isinstance(digest, (bytes, bytearray)) or len(digest) != 32:
        raise SignatureError("digest must be 32 bytes")
    priv = int.from_bytes(private_key, "big")
    if not (1 <= priv < _N):
        raise SignatureError("private key out of range")
    z = int.from_bytes(bytes(digest), "big")
    nonce = _rfc6979_k(priv, bytes(digest))
    point = _mul(nonce, _G)
    if point is None:
        raise SignatureError("signing failed")
    r = point[0] % _N
    if r == 0:
        raise SignatureError("signing failed")
    s = (_inv(nonce, _N) * (z + r * priv)) % _N
    rec_id = (point[1] & 1) ^ (1 if point[0] >= _N else 0)
    if s > _HALF_N:
        s = _N - s
        rec_id ^= 1
    v = 27 + rec_id
    return "0x" + r.to_bytes(32, "big").hex() + s.to_bytes(32, "big").hex() + bytes([v]).hex()


def sign_personal_bytes(private_key: bytes, payload: bytes) -> str:
    """Create a 0x r||s||v personal_sign over raw bytes. Test helper only."""
    return sign_digest(private_key, personal_sign_digest_bytes(payload))


def sign_personal_message(private_key: bytes, message: str) -> str:
    """Create a 0x r||s||v personal_sign. Used by unit tests; not a wallet API."""
    return sign_digest(private_key, personal_sign_digest(message))


def private_key_to_address(private_key: bytes) -> str:
    priv = int.from_bytes(private_key, "big")
    point = _mul(priv, _G)
    if point is None:
        raise SignatureError("invalid private key")
    return _pubkey_to_address(point)
