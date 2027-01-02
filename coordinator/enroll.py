"""Wallet-signed worker enrollment: challenges, hashed tokens, rate limits.

Raw enrolled tokens are returned once and never stored. SQLite keeps SHA-256
hex digests only. Challenge rows are single-use and short-lived.
"""
from __future__ import annotations

import hashlib
import hmac
import secrets
import threading
import time
from collections import OrderedDict, deque
from datetime import datetime, timezone
from typing import Any, Deque, Dict, Mapping, Optional, Tuple

from ethsig import (
    SignatureError,
    addresses_equal,
    parse_enrollment_address,
    parse_worker_label,
    recover_personal_signer,
    to_checksum_address,
)
from pool import SCDO_SHARD0_CHAIN_ID

ENROLL_SCHEMA = """
CREATE TABLE IF NOT EXISTS auth_challenges (
  challenge_id TEXT PRIMARY KEY,
  nonce TEXT NOT NULL,
  payout_address TEXT NOT NULL,
  worker_id TEXT NOT NULL,
  operator TEXT NOT NULL,
  message TEXT NOT NULL,
  expires_at REAL NOT NULL,
  used_at REAL,
  created_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_auth_challenges_expires ON auth_challenges(expires_at);
CREATE TABLE IF NOT EXISTS enrolled_worker_tokens (
  token_hash TEXT PRIMARY KEY,
  worker_id TEXT NOT NULL,
  operator TEXT NOT NULL,
  payout_address TEXT NOT NULL,
  created_at REAL NOT NULL,
  revoked_at REAL
);
CREATE INDEX IF NOT EXISTS idx_enrolled_tokens_worker ON enrolled_worker_tokens(worker_id);
CREATE INDEX IF NOT EXISTS idx_enrolled_tokens_payout ON enrolled_worker_tokens(payout_address);
"""

SERVICE_NAME = "scdo-autoresearch-pool"
DEFAULT_CHALLENGE_TTL = 300
DEFAULT_MAX_ACTIVE_TOKENS = 5
DEFAULT_RATE_WINDOW = 60.0
DEFAULT_IP_LIMIT = 20
DEFAULT_ADDRESS_LIMIT = 8
DEFAULT_LIMITER_KEYS = 4096
DEFAULT_MAX_CHALLENGES = 10000


class EnrollError(Exception):
    def __init__(self, code: int, msg: str):
        super().__init__(msg)
        self.code = code
        self.msg = msg


def hash_enrolled_token(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def _iso_utc(ts: float) -> str:
    return datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def build_signing_message(
    *,
    payout_address: str,
    worker_id: str,
    operator: str,
    nonce: str,
    expires_at: float,
) -> str:
    checksum = to_checksum_address(payout_address)
    return (
        f"{SERVICE_NAME} wants you to enroll a GPU worker.\n"
        f"\n"
        f"Service: {SERVICE_NAME}\n"
        f"Chain ID: {SCDO_SHARD0_CHAIN_ID}\n"
        f"Payout address: {checksum}\n"
        f"Worker ID: {worker_id}\n"
        f"Operator: {operator}\n"
        f"Nonce: {nonce}\n"
        f"Expires at: {_iso_utc(expires_at)}"
    )


class SlidingWindowLimiter:
    """In-memory sliding window with a hard cap on tracked keys."""

    def __init__(
        self,
        *,
        window_seconds: float = DEFAULT_RATE_WINDOW,
        max_keys: int = DEFAULT_LIMITER_KEYS,
    ):
        self.window_seconds = float(window_seconds)
        self.max_keys = int(max_keys)
        if self.window_seconds <= 0 or self.max_keys <= 0:
            raise ValueError("rate limiter window and max_keys must be positive")
        self._hits: "OrderedDict[str, Deque[float]]" = OrderedDict()
        self._lock = threading.Lock()

    def allow(self, key: str, limit: int, now: Optional[float] = None) -> bool:
        now = time.time() if now is None else float(now)
        cutoff = now - self.window_seconds
        with self._lock:
            bucket = self._hits.get(key)
            if bucket is None:
                if len(self._hits) >= self.max_keys:
                    self._hits.popitem(last=False)
                bucket = deque()
                self._hits[key] = bucket
            else:
                self._hits.move_to_end(key)
            while bucket and bucket[0] <= cutoff:
                bucket.popleft()
            if len(bucket) >= int(limit):
                return False
            bucket.append(now)
            return True

    def tracked_keys(self) -> int:
        with self._lock:
            return len(self._hits)


def parse_enroll_identity(body: Mapping[str, Any]) -> Tuple[str, str, str]:
    try:
        payout = parse_enrollment_address(body.get("payout_address"))
        worker_id = parse_worker_label(body.get("worker_id"), "worker_id")
        operator_raw = body.get("operator")
        if operator_raw in (None, ""):
            operator = worker_id
        else:
            operator = parse_worker_label(operator_raw, "operator")
    except SignatureError as exc:
        raise EnrollError(400, str(exc)) from exc
    return payout, worker_id, operator


class EnrollmentService:
    def __init__(
        self,
        store,
        *,
        challenge_ttl: int = DEFAULT_CHALLENGE_TTL,
        max_active_tokens: int = DEFAULT_MAX_ACTIVE_TOKENS,
        ip_limit: int = DEFAULT_IP_LIMIT,
        address_limit: int = DEFAULT_ADDRESS_LIMIT,
        limiter: Optional[SlidingWindowLimiter] = None,
    ):
        self.store = store
        self.challenge_ttl = int(challenge_ttl)
        self.max_active_tokens = int(max_active_tokens)
        self.ip_limit = int(ip_limit)
        self.address_limit = int(address_limit)
        self.limiter = limiter or SlidingWindowLimiter()

    def _rate_limit_ip(self, client_ip: str) -> None:
        ip_key = "ip:" + (client_ip or "unknown")
        if not self.limiter.allow(ip_key, self.ip_limit):
            raise EnrollError(429, "rate limit exceeded")

    def _rate_limit_address(self, payout_address: str) -> None:
        addr_key = "addr:" + payout_address
        if not self.limiter.allow(addr_key, self.address_limit):
            raise EnrollError(429, "rate limit exceeded")

    def _purge_challenges(self, now: float) -> None:
        self.store.db.execute(
            "DELETE FROM auth_challenges WHERE expires_at < ? OR used_at IS NOT NULL",
            (now - self.challenge_ttl,),
        )
        count = self.store.db.execute("SELECT COUNT(*) AS n FROM auth_challenges").fetchone()["n"]
        overflow = int(count) - DEFAULT_MAX_CHALLENGES
        if overflow > 0:
            self.store.db.execute(
                "DELETE FROM auth_challenges WHERE challenge_id IN ("
                "SELECT challenge_id FROM auth_challenges ORDER BY created_at ASC LIMIT ?)",
                (overflow,),
            )

    def create_challenge(self, body: Mapping[str, Any], client_ip: str) -> Dict[str, Any]:
        self._rate_limit_ip(client_ip)
        payout, worker_id, operator = parse_enroll_identity(body)
        self._rate_limit_address(payout)
        now = time.time()
        expires_at = now + self.challenge_ttl
        challenge_id = secrets.token_urlsafe(16)
        nonce = secrets.token_hex(16)
        message = build_signing_message(
            payout_address=payout,
            worker_id=worker_id,
            operator=operator,
            nonce=nonce,
            expires_at=expires_at,
        )
        with self.store.lock:
            self._purge_challenges(now)
            self.store.db.execute(
                "INSERT INTO auth_challenges(challenge_id,nonce,payout_address,worker_id,operator,"
                "message,expires_at,used_at,created_at) VALUES(?,?,?,?,?,?,?,?,?)",
                (challenge_id, nonce, payout, worker_id, operator, message, expires_at, None, now),
            )
            self.store.db.commit()
        return {
            "challenge_id": challenge_id,
            "nonce": nonce,
            "expires_at": expires_at,
            "expires_at_iso": _iso_utc(expires_at),
            "chain_id": SCDO_SHARD0_CHAIN_ID,
            "message": message,
        }

    def _consume_challenge(
        self,
        *,
        challenge_id: str,
        payout: str,
        worker_id: str,
        operator: str,
        now: float,
    ):
        row = self.store.db.execute(
            "SELECT * FROM auth_challenges WHERE challenge_id=?", (challenge_id,)
        ).fetchone()
        if not row:
            raise EnrollError(400, "unknown challenge")
        if row["used_at"] is not None:
            raise EnrollError(401, "challenge already used")
        if float(row["expires_at"]) <= now:
            raise EnrollError(401, "challenge expired")
        if not addresses_equal(row["payout_address"], payout):
            raise EnrollError(400, "challenge payout_address mismatch")
        if row["worker_id"] != worker_id or row["operator"] != operator:
            raise EnrollError(400, "challenge identity mismatch")
        cur = self.store.db.execute(
            "UPDATE auth_challenges SET used_at=? WHERE challenge_id=? AND used_at IS NULL AND expires_at > ?",
            (now, challenge_id, now),
        )
        if cur.rowcount != 1:
            raise EnrollError(401, "challenge already used")
        return row

    def _active_tokens_for_address(self, payout: str):
        return self.store.db.execute(
            "SELECT token_hash, worker_id, created_at FROM enrolled_worker_tokens "
            "WHERE payout_address=? AND revoked_at IS NULL ORDER BY created_at ASC",
            (payout,),
        ).fetchall()

    def _rotate_tokens(self, payout: str, worker_id: str, now: float) -> None:
        self.store.db.execute(
            "UPDATE enrolled_worker_tokens SET revoked_at=? "
            "WHERE worker_id=? AND payout_address=? AND revoked_at IS NULL",
            (now, worker_id, payout),
        )
        active = self._active_tokens_for_address(payout)
        overflow = len(active) - (self.max_active_tokens - 1)
        if overflow > 0:
            for row in active[:overflow]:
                self.store.db.execute(
                    "UPDATE enrolled_worker_tokens SET revoked_at=? WHERE token_hash=? AND revoked_at IS NULL",
                    (now, row["token_hash"]),
                )

    def enroll(
        self,
        body: Mapping[str, Any],
        client_ip: str,
        *,
        reserved_worker_ids=None,
    ) -> Dict[str, Any]:
        self._rate_limit_ip(client_ip)
        payout, worker_id, operator = parse_enroll_identity(body)
        self._rate_limit_address(payout)
        challenge_id = body.get("challenge_id")
        if not isinstance(challenge_id, str) or not challenge_id.strip():
            raise EnrollError(400, "missing challenge_id")
        challenge_id = challenge_id.strip()
        signature = body.get("signature")
        reserved = set(reserved_worker_ids or ())
        now = time.time()
        with self.store.lock:
            row = self._consume_challenge(
                challenge_id=challenge_id,
                payout=payout,
                worker_id=worker_id,
                operator=operator,
                now=now,
            )
            try:
                recovered = recover_personal_signer(row["message"], signature)
            except SignatureError as exc:
                self.store.db.commit()
                raise EnrollError(401, "invalid signature") from exc
            if not addresses_equal(recovered, payout):
                self.store.db.commit()
                raise EnrollError(401, "signature does not match payout_address")
            if worker_id in reserved:
                self.store.db.commit()
                raise EnrollError(403, "worker_id is reserved by a static worker token")
            other = self.store.db.execute(
                "SELECT payout_address FROM enrolled_worker_tokens "
                "WHERE worker_id=? AND revoked_at IS NULL AND payout_address != ?",
                (worker_id, payout),
            ).fetchone()
            if other:
                self.store.db.commit()
                raise EnrollError(403, "worker_id is enrolled to a different payout_address")
            self._rotate_tokens(payout, worker_id, now)
            raw_token = secrets.token_urlsafe(32)
            digest = hash_enrolled_token(raw_token)
            self.store.db.execute(
                "INSERT INTO enrolled_worker_tokens(token_hash,worker_id,operator,payout_address,created_at,revoked_at)"
                " VALUES(?,?,?,?,?,NULL)",
                (digest, worker_id, operator, payout, now),
            )
            self.store.db.commit()
        return {
            "token": raw_token,
            "worker_id": worker_id,
            "operator": operator,
            "payout_address": payout,
        }

    def lookup_token(self, token: str) -> Optional[Dict[str, str]]:
        if not token:
            return None
        digest = hash_enrolled_token(token)
        with self.store.lock:
            row = self.store.db.execute(
                "SELECT token_hash, worker_id, operator, payout_address FROM enrolled_worker_tokens "
                "WHERE token_hash=? AND revoked_at IS NULL",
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

    def revoke(self, body: Mapping[str, Any]) -> Dict[str, Any]:
        worker_id = body.get("worker_id")
        payout_raw = body.get("payout_address")
        token_sha_raw = body.get("token_sha256") or body.get("token_hash")
        if worker_id in (None, "") and payout_raw in (None, "") and token_sha_raw in (None, ""):
            raise EnrollError(400, "worker_id, payout_address, or token_sha256 is required")
        parsed_worker = None
        if worker_id not in (None, ""):
            try:
                parsed_worker = parse_worker_label(worker_id, "worker_id")
            except SignatureError as exc:
                raise EnrollError(400, str(exc)) from exc
        payout = None
        if payout_raw not in (None, ""):
            try:
                payout = parse_enrollment_address(payout_raw)
            except SignatureError as exc:
                raise EnrollError(400, str(exc)) from exc
        token_sha = None
        if token_sha_raw not in (None, ""):
            if not isinstance(token_sha_raw, str) or len(token_sha_raw.strip()) != 64:
                raise EnrollError(400, "token_sha256 must be a 64-character hex digest")
            token_sha = token_sha_raw.strip().lower()
            if any(ch not in "0123456789abcdef" for ch in token_sha):
                raise EnrollError(400, "token_sha256 must be a 64-character hex digest")
        now = time.time()
        with self.store.lock:
            enrolled_sql = "UPDATE enrolled_worker_tokens SET revoked_at=? WHERE revoked_at IS NULL"
            wallet_sql = "UPDATE wallet_worker_tokens SET revoked=1 WHERE revoked=0"
            enrolled_args: list = [now]
            wallet_args: list = []
            if parsed_worker:
                enrolled_sql += " AND worker_id=?"
                wallet_sql += " AND worker_id=?"
                enrolled_args.append(parsed_worker)
                wallet_args.append(parsed_worker)
            if payout:
                enrolled_sql += " AND payout_address=?"
                wallet_sql += " AND payout_address=?"
                enrolled_args.append(payout)
                wallet_args.append(payout)
            if token_sha:
                enrolled_sql += " AND token_hash=?"
                wallet_sql += " AND token_hash=?"
                enrolled_args.append(token_sha)
                wallet_args.append(token_sha)
            enrolled_cur = self.store.db.execute(enrolled_sql, tuple(enrolled_args))
            wallet_cur = self.store.db.execute(wallet_sql, tuple(wallet_args))
            self.store.db.commit()
            revoked = int(enrolled_cur.rowcount) + int(wallet_cur.rowcount)
        out = {"revoked": revoked}
        if parsed_worker:
            out["worker_id"] = parsed_worker
        if payout:
            out["payout_address"] = payout
        if token_sha:
            out["token_sha256"] = token_sha
        return out
