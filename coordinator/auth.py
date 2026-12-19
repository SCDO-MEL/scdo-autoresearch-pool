"""Coordinator authentication and request-hardening helpers (stdlib only).

Tokens are read from the environment and stored only as SHA-256 hashes.
Never log or persist the raw token values.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import os
from typing import Any, Dict, Mapping, Optional, Tuple

DEFAULT_MAX_BODY_BYTES = 1 * 1024 * 1024  # 1 MiB
DEFAULT_MAX_DIFF_BYTES = 512 * 1024       # 512 KiB

LOOPBACK_HOSTS = frozenset({"127.0.0.1", "::1", "localhost"})


class AuthError(Exception):
    def __init__(self, code: int, msg: str):
        super().__init__(msg)
        self.code = code
        self.msg = msg


def sha256_hex(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _const_eq(left: str, right: str) -> bool:
    return hmac.compare_digest(left.encode("utf-8"), right.encode("utf-8"))


def parse_bearer(headers: Mapping[str, str]) -> Optional[str]:
    """Return a Bearer token or X-API-Key value, if present."""
    auth = headers.get("Authorization") or headers.get("authorization") or ""
    if auth:
        parts = auth.split(None, 1)
        if len(parts) == 2 and parts[0].lower() == "bearer" and parts[1].strip():
            return parts[1].strip()
        raise AuthError(401, "invalid Authorization header")
    api_key = headers.get("X-API-Key") or headers.get("X-Api-Key") or headers.get("x-api-key")
    if api_key and str(api_key).strip():
        return str(api_key).strip()
    return None


def parse_worker_tokens(raw: str) -> Dict[str, Dict[str, str]]:
    """Parse COORD_WORKER_TOKENS JSON: {token: {worker_id, operator}}.

    Returns a map of token-hash -> identity. Raw tokens are discarded.
    """
    if not raw or not raw.strip():
        return {}
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError("COORD_WORKER_TOKENS must be a JSON object") from exc
    if not isinstance(data, dict) or not data:
        raise ValueError("COORD_WORKER_TOKENS must be a non-empty JSON object")
    out: Dict[str, Dict[str, str]] = {}
    seen_workers = set()
    for token, ident in data.items():
        if not isinstance(token, str) or not token.strip():
            raise ValueError("COORD_WORKER_TOKENS keys must be non-empty token strings")
        if not isinstance(ident, dict):
            raise ValueError("COORD_WORKER_TOKENS values must be objects with worker_id")
        worker_id = str(ident.get("worker_id") or "").strip()
        if not worker_id:
            raise ValueError("each COORD_WORKER_TOKENS entry needs worker_id")
        operator = str(ident.get("operator") or worker_id).strip() or worker_id
        if worker_id in seen_workers:
            raise ValueError(f"duplicate worker_id in COORD_WORKER_TOKENS: {worker_id}")
        seen_workers.add(worker_id)
        out[sha256_hex(token.strip())] = {"worker_id": worker_id, "operator": operator}
    return out


class AuthConfig:
    """Runtime auth policy for the coordinator HTTP API."""

    def __init__(
        self,
        admin_token: Optional[str] = None,
        worker_tokens: Optional[Mapping[str, Mapping[str, str]]] = None,
        *,
        required: Optional[bool] = None,
        max_body_bytes: int = DEFAULT_MAX_BODY_BYTES,
        max_diff_bytes: int = DEFAULT_MAX_DIFF_BYTES,
        tokens_are_hashed: bool = False,
    ):
        self.max_body_bytes = int(max_body_bytes)
        self.max_diff_bytes = int(max_diff_bytes)
        if self.max_body_bytes <= 0 or self.max_diff_bytes <= 0:
            raise ValueError("body and diff size limits must be positive")

        admin_token = (admin_token or "").strip() or None
        if tokens_are_hashed:
            self._admin_hash = admin_token
        else:
            self._admin_hash = sha256_hex(admin_token) if admin_token else None

        workers: Dict[str, Dict[str, str]] = {}
        for key, ident in (worker_tokens or {}).items():
            digest = str(key) if tokens_are_hashed else sha256_hex(str(key))
            workers[digest] = {
                "worker_id": str(ident["worker_id"]),
                "operator": str(ident.get("operator") or ident["worker_id"]),
            }
        self._workers = workers
        configured = bool(self._admin_hash or self._workers)
        # Tokens always enable auth. An explicit required=False cannot weaken a
        # process that already has tokens configured.
        if configured:
            self.required = True
        elif required is None:
            self.required = False
        else:
            self.required = bool(required)
        if self.required and not self._admin_hash:
            raise ValueError("COORD_ADMIN_TOKEN is required when coordinator auth is enabled")
        if self.required and not self._workers:
            raise ValueError("COORD_WORKER_TOKENS is required when coordinator auth is enabled")

    @classmethod
    def from_env(cls, env: Optional[Mapping[str, str]] = None) -> "AuthConfig":
        env = env or os.environ
        admin = (env.get("COORD_ADMIN_TOKEN") or "").strip() or None
        workers = parse_worker_tokens(env.get("COORD_WORKER_TOKENS") or "")
        max_body = int(env.get("COORD_MAX_BODY_BYTES") or DEFAULT_MAX_BODY_BYTES)
        max_diff = int(env.get("COORD_MAX_DIFF_BYTES") or DEFAULT_MAX_DIFF_BYTES)
        required_flag = (env.get("COORD_AUTH_REQUIRED") or "").strip()
        required = None
        if required_flag in ("1", "true", "TRUE", "yes"):
            required = True
        elif required_flag in ("0", "false", "FALSE", "no"):
            required = False
        return cls(
            admin_token=sha256_hex(admin) if admin else None,
            worker_tokens=workers,
            required=required,
            max_body_bytes=max_body,
            max_diff_bytes=max_diff,
            tokens_are_hashed=True,
        )

    @classmethod
    def disabled(cls, **kwargs: Any) -> "AuthConfig":
        return cls(required=False, **kwargs)

    def authenticate_admin(self, headers: Mapping[str, str]) -> None:
        if not self.required:
            return
        token = parse_bearer(headers)
        if not token:
            raise AuthError(401, "missing bearer token")
        if not self._admin_hash or not _const_eq(sha256_hex(token), self._admin_hash):
            raise AuthError(401, "invalid admin token")

    def authenticate_worker(self, headers: Mapping[str, str]) -> Dict[str, str]:
        """Return the bound worker identity for a worker-authenticated request.

        When auth is disabled, returns an empty dict and callers keep the
        request-supplied worker_id / operator (localhost development only).
        """
        if not self.required:
            return {}
        token = parse_bearer(headers)
        if not token:
            raise AuthError(401, "missing bearer token")
        ident = self._workers.get(sha256_hex(token))
        if not ident:
            raise AuthError(401, "invalid worker token")
        return dict(ident)

    def bind_worker_identity(self, headers: Mapping[str, str], body: Dict[str, Any]) -> Dict[str, Any]:
        """Bind worker_id and operator to the authenticated principal.

        A client cannot spoof worker_id or operator to bypass self-review or
        same-operator anti-collusion checks.
        """
        bound = dict(body or {})
        ident = self.authenticate_worker(headers)
        if not ident:
            return bound
        claimed_id = bound.get("worker_id")
        if claimed_id not in (None, "", ident["worker_id"]):
            raise AuthError(403, "worker_id does not match authenticated principal")
        claimed_op = bound.get("operator")
        if claimed_op not in (None, "", ident["operator"]):
            raise AuthError(403, "operator does not match authenticated principal")
        bound["worker_id"] = ident["worker_id"]
        bound["operator"] = ident["operator"]
        return bound


def is_loopback_host(host: str) -> bool:
    return (host or "").strip().lower() in LOOPBACK_HOSTS


def assert_bind_allowed(host: str, auth: AuthConfig) -> None:
    """Refuse a non-loopback bind unless authentication is configured."""
    if is_loopback_host(host):
        return
    if not auth.required:
        raise SystemExit(
            "refusing to bind coordinator to a non-loopback address without authentication; "
            "set COORD_ADMIN_TOKEN and COORD_WORKER_TOKENS, or bind COORD_HOST=127.0.0.1"
        )


def check_content_length(headers: Mapping[str, str], max_body_bytes: int) -> int:
    raw = headers.get("Content-Length") or headers.get("content-length") or "0"
    try:
        n = int(raw)
    except (TypeError, ValueError) as exc:
        raise AuthError(400, "invalid Content-Length") from exc
    if n < 0:
        raise AuthError(400, "invalid Content-Length")
    if n > max_body_bytes:
        raise AuthError(413, "request body too large")
    return n
