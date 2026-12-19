"""Environment configuration for the Nebius backend.

Live dispatch uses the Nebius CLI profile under the operator's home
directory. This package never reads API keys, IAM tokens, or service-account
JSON. Dry-run is the default so importing or demoing cannot spend credits.
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass
from typing import Mapping, Optional

from .errors import NebiusError

_KEY_MATERIAL = re.compile(r"^\s*(?:-----BEGIN |\[|\{)")
_GPUS = frozenset({
    "l40s",
    "rtx6000",
    "h100",
    "h200",
    "b200",
    "b300",
})
_MODES = frozenset({"serverless-job"})
_BANNED_INLINE = (
    "NEBIUS_API_KEY",
    "NEBIUS_IAM_TOKEN",
    "NEBIUS_TOKEN",
    "NEBIUS_AUTH_TOKEN",
    "NEBIUS_SERVICE_ACCOUNT_KEY",
    "NEBIUS_SERVICE_ACCOUNT_JSON",
    "NEBIUS_PRIVATE_KEY",
    "NEBIUS_SECRET",
    "NEBIUS_SECRET_KEY",
)


@dataclass(frozen=True)
class NebiusConfig:
    """Resolved settings. ``dry_run`` skips every CLI and network call."""

    dry_run: bool = True
    gpu: str = "l40s"
    platform: Optional[str] = None
    timeout_seconds: int = 3600
    image: Optional[str] = None
    project_id: Optional[str] = None
    cli: str = "nebius"
    mode: str = "serverless-job"
    config_path: Optional[str] = None
    cpu: str = "amd:4"
    disk_size: str = "50Gi"
    shm_size: str = "1Gi"


def validate_config_path(path: str) -> str:
    """Accept a filesystem path and reject inline key material."""
    if not isinstance(path, str) or not path.strip():
        raise NebiusError("NEBIUS_CONFIG must be a path to a CLI profile file")
    if "\n" in path or "\r" in path or _KEY_MATERIAL.match(path):
        raise NebiusError(
            "NEBIUS_CONFIG must be a path to a CLI profile file, not key material"
        )
    stripped = path.strip()
    if "/" not in stripped and "\\" not in stripped and len(stripped) >= 32:
        raise NebiusError(
            "NEBIUS_CONFIG must be a path to a CLI profile file, not key material"
        )
    return stripped


def _flag(raw: Optional[str], name: str, default: str) -> str:
    value = default if raw is None or raw == "" else raw
    if value not in ("0", "1"):
        raise NebiusError(f"{name} must be 0 or 1")
    return value


def _positive_int(raw: Optional[str], name: str, default: int) -> int:
    text = str(default) if raw is None or raw == "" else raw
    try:
        value = int(text)
    except (TypeError, ValueError):
        raise NebiusError(f"{name} must be an integer") from None
    if value <= 0:
        raise NebiusError(f"{name} must be > 0")
    return value


def _looks_like_secret(value: str) -> bool:
    text = value.strip()
    if not text:
        return False
    if _KEY_MATERIAL.match(text):
        return True
    if text.startswith("eyJ") and text.count(".") >= 2:
        return True
    return False


def config_from_env(environ: Optional[Mapping[str, str]] = None) -> NebiusConfig:
    """Build a config from process environment (or an explicit mapping).

    ``NEBIUS_DRY_RUN`` defaults to ``1``. Inline API keys, IAM tokens, and
    service-account JSON are refused. Auth stays in the Nebius CLI profile.
    ``NEBIUS_API_KEY`` is ignored here: Token Factory live inference reads it
    in ``agent.kernel_evolve``, and this worker never copies it into a job.
    """
    env = os.environ if environ is None else environ
    for banned in _BANNED_INLINE:
        raw = env.get(banned)
        if not raw:
            continue
        if banned == "NEBIUS_API_KEY":
            # Present for Token Factory callers. The worker still refuses to
            # treat it as CLI auth or to embed it in a job document.
            continue
        raise NebiusError(
            "refusing to read inline Nebius credentials from the environment; "
            "configure the Nebius CLI profile (or set NEBIUS_CONFIG to a path)"
        )
    dry = _flag(env.get("NEBIUS_DRY_RUN"), "NEBIUS_DRY_RUN", "1")
    gpu = (env.get("NEBIUS_GPU") or "l40s").strip().lower() or "l40s"
    if gpu not in _GPUS:
        raise NebiusError(f"NEBIUS_GPU must be one of {sorted(_GPUS)}")
    mode = (env.get("NEBIUS_MODE") or "serverless-job").strip() or "serverless-job"
    if mode not in _MODES:
        raise NebiusError("NEBIUS_MODE must be serverless-job")
    platform = env.get("NEBIUS_PLATFORM") or None
    if platform is not None and not platform.strip():
        platform = None
    project_id = env.get("NEBIUS_PROJECT_ID") or None
    if project_id is not None:
        project_id = project_id.strip() or None
        if project_id and _looks_like_secret(project_id):
            raise NebiusError("NEBIUS_PROJECT_ID must be a project id, not key material")
    config_raw = env.get("NEBIUS_CONFIG") or None
    config_path = validate_config_path(config_raw) if config_raw else None
    image = env.get("NEBIUS_IMAGE") or None
    if image is not None and not image.strip():
        image = None
    cpu = (env.get("NEBIUS_CPU") or "amd:4").strip() or "amd:4"
    return NebiusConfig(
        dry_run=dry != "0",
        gpu=gpu,
        platform=platform.strip() if isinstance(platform, str) else None,
        timeout_seconds=_positive_int(
            env.get("NEBIUS_TIMEOUT_SECONDS"), "NEBIUS_TIMEOUT_SECONDS", 3600
        ),
        image=image.strip() if isinstance(image, str) else None,
        project_id=project_id,
        cli=(env.get("NEBIUS_CLI") or "nebius").strip() or "nebius",
        mode=mode,
        config_path=config_path,
        cpu=cpu,
        disk_size=(env.get("NEBIUS_DISK_SIZE") or "50Gi").strip() or "50Gi",
        shm_size=(env.get("NEBIUS_SHM_SIZE") or "1Gi").strip() or "1Gi",
    )
