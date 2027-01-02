"""Wallet one-click worker registration for SCDO Wallet DiLoCo sidecars.

Public challenge/register routes mint a Bearer token after an EIP-191
personal_sign. SQLite stores SHA-256 token digests only. Challenges are
single-use and short-lived. Crypto stays in the existing pure-Python
Keccak-256 / secp256k1 helpers so scdo-mel-1 needs no native packages.
"""
from __future__ import annotations

import hashlib
import hmac
import secrets
import time
from datetime import datetime, timezone
from typing import Any, Dict, Mapping, Optional

from enroll import SlidingWindowLimiter
from ethsig import (
    SignatureError,
    addresses_equal,
    parse_enrollment_address,
    recover_personal_signer,
)

WALLET_SCHEMA = """
CREATE TABLE IF NOT EXISTS wallet_challenges (
  challenge_id TEXT PRIMARY KEY,
  payout_address TEXT NOT NULL,
  nonce TEXT NOT NULL,
  message TEXT NOT NULL,
  expires_at REAL NOT NULL,
  used_at REAL,
  created_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_wallet_challenges_expires ON wallet_challenges(expires_at);
CREATE TABLE IF NOT EXISTS wallet_worker_tokens (
  token_hash TEXT PRIMARY KEY,
  worker_id TEXT NOT NULL,
  operator TEXT NOT NULL,
  payout_address TEXT NOT NULL,
  created_at REAL NOT NULL,
  revoked INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS idx_wallet_tokens_worker ON wallet_worker_tokens(worker_id);
CREATE INDEX IF NOT EXISTS idx_wallet_tokens_payout ON wallet_worker_tokens(payout_address);
"""

DEFAULT_CHALLENGE_TTL = 300
DEFAULT_RATE_WINDOW = 60.0
DEFAULT_IP_LIMIT = 20
DEFAULT_ADDRESS_LIMIT = 8
DEFAULT_MAX_CHALLENGES = 10000
DEFAULT_COORD_URL = "https://scdo.com.au/autoresearch-pool"
TOKEN_PREFIX = "scdo_w_"
WORKER_ID_PREFIX = "wallet-"
ADDR_HEX_LEN = 10


class WalletRegError(Exception):
    def __init__(self, code: int, msg: str):
        super().__init__(msg)
        self.code = code
        self.msg = msg


def hash_wallet_token(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def wallet_worker_id(payout_address: str) -> str:
    """Deterministic worker_id / operator: wallet-<first 10 hex chars>."""
    body = payout_address[2:].lower()
    return WORKER_ID_PREFIX + body[:ADDR_HEX_LEN]


def build_wallet_message(*, payout_address: str, nonce: str, expires_at: str) -> str:
    return (
        "SCDO Autoresearch Pool Worker Registration\n"
        f"Address: {payout_address}\n"
        f"Nonce: {nonce}\n"
        f"Expires: {expires_at}"
    )


def parse_wallet_address(raw) -> str:
    try:
        return parse_enrollment_address(raw)
    except SignatureError as exc:
        raise WalletRegError(400, str(exc)) from exc


def _iso_utc(ts: float) -> str:
    return datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _require_str(body: Mapping[str, Any], field: str) -> str:
    value = body.get(field)
    if not isinstance(value, str) or not value.strip():
        raise WalletRegError(400, f"missing {field}")
    return value.strip()


class WalletRegistrationService:
    def __init__(
        self,
        store,
        *,
        challenge_ttl: int = DEFAULT_CHALLENGE_TTL,
        ip_limit: int = DEFAULT_IP_LIMIT,
        address_limit: int = DEFAULT_ADDRESS_LIMIT,
        limiter: Optional[SlidingWindowLimiter] = None,
        coord_url: Optional[str] = None,
    ):
        self.store = store
        self.challenge_ttl = int(challenge_ttl)
        self.ip_limit = int(ip_limit)
        self.address_limit = int(address_limit)
        self.limiter = limiter or SlidingWindowLimiter(window_seconds=DEFAULT_RATE_WINDOW)
        self.coord_url = (coord_url or DEFAULT_COORD_URL).rstrip("/")

    def _rate_limit_ip(self, client_ip: str) -> None:
        if not self.limiter.allow("ip:" + (client_ip or "unknown"), self.ip_limit):
            raise WalletRegError(429, "rate limit exceeded")

    def _rate_limit_address(self, payout_address: str) -> None:
        if not self.limiter.allow("addr:" + payout_address, self.address_limit):
            raise WalletRegError(429, "rate limit exceeded")

    def _purge_challenges(self, now: float) -> None:
        self.store.db.execute(
            "DELETE FROM wallet_challenges WHERE expires_at < ? OR used_at IS NOT NULL",
            (now - self.challenge_ttl,),
        )
        count = self.store.db.execute("SELECT COUNT(*) AS n FROM wallet_challenges").fetchone()["n"]
        overflow = int(count) - DEFAULT_MAX_CHALLENGES
        if overflow > 0:
            self.store.db.execute(
                "DELETE FROM wallet_challenges WHERE challenge_id IN ("
                "SELECT challenge_id FROM wallet_challenges ORDER BY created_at ASC LIMIT ?)",
                (overflow,),
            )

    def has_active_token(self, payout_address: str) -> bool:
        """Read-only check for a non-revoked wallet_worker_tokens row."""
        payout = parse_wallet_address(payout_address)
        with self.store.lock:
            row = self.store.db.execute(
                "SELECT token_hash FROM wallet_worker_tokens "
                "WHERE payout_address=? AND revoked=0 LIMIT 1",
                (payout,),
            ).fetchone()
        return row is not None

    def create_challenge(self, body: Mapping[str, Any], client_ip: str) -> Dict[str, Any]:
        self._rate_limit_ip(client_ip)
        payout = parse_wallet_address(body.get("payout_address"))
        self._rate_limit_address(payout)
        now = time.time()
        expires_ts = now + self.challenge_ttl
        expires_at = _iso_utc(expires_ts)
        challenge_id = secrets.token_urlsafe(16)
        nonce = secrets.token_hex(16)
        message = build_wallet_message(
            payout_address=payout, nonce=nonce, expires_at=expires_at
        )
        with self.store.lock:
            self._purge_challenges(now)
            self.store.db.execute(
                "INSERT INTO wallet_challenges(challenge_id,payout_address,nonce,message,"
                "expires_at,used_at,created_at) VALUES(?,?,?,?,?,?,?)",
                (challenge_id, payout, nonce, message, expires_ts, None, now),
            )
            active = self.store.db.execute(
                "SELECT token_hash FROM wallet_worker_tokens "
                "WHERE payout_address=? AND revoked=0 LIMIT 1",
                (payout,),
            ).fetchone()
            self.store.db.commit()
        return {
            "challenge_id": challenge_id,
            "payout_address": payout,
            "message": message,
            "expires_at": expires_at,
            "has_active_token": active is not None,
        }

    def _consume_challenge(self, *, challenge_id: str, payout: str, now: float):
        row = self.store.db.execute(
            "SELECT * FROM wallet_challenges WHERE challenge_id=?", (challenge_id,)
        ).fetchone()
        if not row:
            raise WalletRegError(400, "unknown challenge")
        if row["used_at"] is not None:
            raise WalletRegError(401, "challenge already used")
        if float(row["expires_at"]) <= now:
            raise WalletRegError(401, "challenge expired")
        if not addresses_equal(row["payout_address"], payout):
            raise WalletRegError(400, "challenge payout_address mismatch")
        cur = self.store.db.execute(
            "UPDATE wallet_challenges SET used_at=? "
            "WHERE challenge_id=? AND used_at IS NULL AND expires_at > ?",
            (now, challenge_id, now),
        )
        if cur.rowcount != 1:
            raise WalletRegError(401, "challenge already used")
        return row

    def _rotate_tokens(self, payout: str, worker_id: str) -> None:
        self.store.db.execute(
            "UPDATE wallet_worker_tokens SET revoked=1 "
            "WHERE payout_address=? AND worker_id=? AND revoked=0",
            (payout, worker_id),
        )

    def _assert_worker_available(self, worker_id: str, payout: str, reserved_worker_ids) -> None:
        reserved = set(reserved_worker_ids or ())
        if worker_id in reserved:
            raise WalletRegError(403, "worker_id is reserved by a static worker token")
        other = self.store.db.execute(
            "SELECT payout_address FROM wallet_worker_tokens "
            "WHERE worker_id=? AND revoked=0 AND payout_address != ?",
            (worker_id, payout),
        ).fetchone()
        if other:
            raise WalletRegError(403, "worker_id is registered to a different payout_address")

    def register(
        self,
        body: Mapping[str, Any],
        client_ip: str,
        *,
        reserved_worker_ids=None,
    ) -> Dict[str, Any]:
        self._rate_limit_ip(client_ip)
        payout = parse_wallet_address(body.get("payout_address"))
        self._rate_limit_address(payout)
        challenge_id = _require_str(body, "challenge_id")
        signature = body.get("signature")
        worker_id = wallet_worker_id(payout)
        operator = worker_id
        now = time.time()
        with self.store.lock:
            row = self._consume_challenge(challenge_id=challenge_id, payout=payout, now=now)
            raw_token = self._issue_token_after_signature(
                row=row,
                signature=signature,
                payout=payout,
                worker_id=worker_id,
                operator=operator,
                reserved_worker_ids=reserved_worker_ids,
                now=now,
            )
        return {
            "worker_id": worker_id,
            "operator": operator,
            "payout_address": payout,
            "token": raw_token,
            "coord_url": self.coord_url,
        }

    def _issue_token_after_signature(
        self,
        *,
        row,
        signature,
        payout: str,
        worker_id: str,
        operator: str,
        reserved_worker_ids,
        now: float,
    ) -> str:
        try:
            recovered = recover_personal_signer(row["message"], signature)
        except SignatureError as exc:
            self.store.db.commit()
            raise WalletRegError(401, "invalid signature") from exc
        if not addresses_equal(recovered, payout):
            self.store.db.commit()
            raise WalletRegError(401, "signature does not match payout_address")
        try:
            self._assert_worker_available(worker_id, payout, reserved_worker_ids)
        except WalletRegError:
            self.store.db.commit()
            raise
        self._rotate_tokens(payout, worker_id)
        raw_token = TOKEN_PREFIX + secrets.token_hex(32)
        digest = hash_wallet_token(raw_token)
        self.store.db.execute(
            "INSERT INTO wallet_worker_tokens("
            "token_hash,worker_id,operator,payout_address,created_at,revoked)"
            " VALUES(?,?,?,?,?,0)",
            (digest, worker_id, operator, payout, now),
        )
        self.store.db.commit()
        return raw_token

    def lookup_token(self, token: str) -> Optional[Dict[str, str]]:
        if not token:
            return None
        digest = hash_wallet_token(token)
        with self.store.lock:
            row = self.store.db.execute(
                "SELECT token_hash, worker_id, operator, payout_address "
                "FROM wallet_worker_tokens WHERE token_hash=? AND revoked=0",
                (digest,),
            ).fetchone()
        if not row:
            return None
        if not hmac.compare_digest(str(row["token_hash"]), digest):
            return None
        return {
            "worker_id": row["worker_id"],
            "operator": row["operator"],
            "payout_address": row["payout_address"],
        }
