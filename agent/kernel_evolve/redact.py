"""Strip secrets, private endpoints, and restricted benchmark text.

Public Token Factory URLs and content hashes are kept. GPU MODE and
SOL-ExecBench bodies are omitted entirely rather than partially masked.
"""
from __future__ import annotations

import re
from typing import Any, Optional

_RESTRICTED = re.compile(
    r"sol[-_ ]?execbench|reference-kernels|gpu[-_ ]mode|gpumode",
    re.IGNORECASE,
)
_ASSIGNED_SECRET = re.compile(
    r"(?i)\b(?:NEBIUS_API_KEY|NEBIUS_IAM_TOKEN|NEBIUS_TOKEN|NEBIUS_AUTH_TOKEN|"
    r"NEBIUS_SECRET|NEBIUS_SERVICE_ACCOUNT_KEY|API_KEY|AUTH_TOKEN|ACCESS_TOKEN|"
    r"SECRET_KEY|PASSWORD)\b\s*[=:]\s*\S+"
)
_BEARER = re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._~+/\-]{8,}")
_PEM = re.compile(
    r"-----BEGIN [A-Z ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z ]*PRIVATE KEY-----"
)
_PRIVATE_URL = re.compile(
    r"https?://(?:localhost|127\.0\.0\.1|0\.0\.0\.0|"
    r"10\.\d{1,3}\.\d{1,3}\.\d{1,3}|"
    r"192\.168\.\d{1,3}\.\d{1,3}|"
    r"172\.(?:1[6-9]|2\d|3[0-1])\.\d{1,3}\.\d{1,3})"
    r"(?::\d+)?(?:/[^\s\"']*)?",
    re.IGNORECASE,
)
_SECRET_KEY = re.compile(
    r"(SECRET|PRIVATE_KEY|API_TOKEN|API_KEY|PASSWORD|CREDENTIAL|"
    r"IAM_TOKEN|AUTH_TOKEN|AUTHORIZATION)",
    re.IGNORECASE,
)

RESTRICTED_PLACEHOLDER = "[redacted: restricted benchmark content omitted]"
SECRET_PLACEHOLDER = "[redacted]"


def contains_restricted(text: str) -> bool:
    return bool(_RESTRICTED.search(text or ""))


def redact_text(text: str, api_key: Optional[str] = None) -> str:
    """Redact one string. Restricted benchmark text replaces the whole value."""
    if text is None:
        return ""
    cleaned = str(text)
    if contains_restricted(cleaned):
        return RESTRICTED_PLACEHOLDER
    if api_key:
        cleaned = cleaned.replace(api_key, SECRET_PLACEHOLDER)
    cleaned = _PEM.sub(SECRET_PLACEHOLDER, cleaned)
    cleaned = _BEARER.sub("Bearer [redacted]", cleaned)
    cleaned = _ASSIGNED_SECRET.sub(SECRET_PLACEHOLDER, cleaned)
    cleaned = _PRIVATE_URL.sub("[redacted-endpoint]", cleaned)
    return cleaned


def redact_value(value: Any, *, key: Optional[str] = None, api_key: Optional[str] = None) -> Any:
    if isinstance(key, str) and _SECRET_KEY.search(key):
        return SECRET_PLACEHOLDER
    if isinstance(value, str):
        return redact_text(value, api_key)
    if isinstance(value, list):
        return [redact_value(item, api_key=api_key) for item in value]
    if isinstance(value, dict):
        return {
            str(name): redact_value(item, key=str(name), api_key=api_key)
            for name, item in value.items()
        }
    return value
