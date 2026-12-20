"""Environment configuration for the Nosana backend.

Live dispatch reads the Nosana CLI, market, network, and wallet *path* from
the environment. Key material is never accepted as a value. Dry-run is the
default so importing or demoing this package cannot spend NOS.
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass
from typing import Mapping, Optional

from .errors import NosanaError

_NETWORKS = frozenset({"devnet", "mainnet"})
_KEY_MATERIAL = re.compile(
    r"^\s*(?:-----BEGIN |\[|\{)",
)


@dataclass(frozen=True)
class NosanaConfig:
    """Resolved settings. ``dry_run`` skips every CLI and network call."""

    dry_run: bool = True
    network: Optional[str] = None
    market: Optional[str] = None
    wallet: Optional[str] = None
    cli: str = "nosana"
    timeout_seconds: int = 3600
    image: Optional[str] = None
    expose: Optional[int] = None
    hf_repo: Optional[str] = None
    trigger: str = "cli"
    rpc_url: Optional[str] = None


def validate_wallet_path(path: str) -> str:
    """Accept a filesystem path and reject inline key material."""
    if not isinstance(path, str) or not path.strip():
        raise NosanaError("NOSANA_WALLET must be a path to a keypair file")
    if "\n" in path or "\r" in path or _KEY_MATERIAL.match(path):
        raise NosanaError(
            "NOSANA_WALLET must be a path to a keypair file, not key material"
        )
    stripped = path.strip()
    # A bare base58 secret is long and has no path separator. A filename
    # such as nosana_key.json is short enough to pass; callers that only
    # have a path (./keys/nosana.json, ~/.nosana/nosana_key.json) pass too.
    if "/" not in stripped and "\\" not in stripped and len(stripped) >= 32:
        raise NosanaError(
            "NOSANA_WALLET must be a path to a keypair file, not key material"
        )
    return stripped


def _flag(raw: Optional[str], name: str, default: str) -> str:
    value = default if raw is None or raw == "" else raw
    if value not in ("0", "1"):
        raise NosanaError(f"{name} must be 0 or 1")
    return value


def _positive_int(raw: Optional[str], name: str, default: int) -> int:
    text = str(default) if raw is None or raw == "" else raw
    try:
        value = int(text)
    except (TypeError, ValueError):
        raise NosanaError(f"{name} must be an integer") from None
    if value <= 0:
        raise NosanaError(f"{name} must be > 0")
    return value


def config_from_env(environ: Optional[Mapping[str, str]] = None) -> NosanaConfig:
    """Build a config from process environment (or an explicit mapping).

    ``NOSANA_DRY_RUN`` defaults to ``1``. ``NOSANA_PRIVATE_KEY`` and similar
    secret variables are refused rather than read.
    """
    env = os.environ if environ is None else environ
    for banned in ("NOSANA_PRIVATE_KEY", "NOSANA_SECRET", "NOSANA_SECRET_KEY"):
        if env.get(banned):
            raise NosanaError(
                "refusing to read private keys from the environment; "
                "set NOSANA_WALLET to a keypair file path"
            )
    dry = _flag(env.get("NOSANA_DRY_RUN"), "NOSANA_DRY_RUN", "1")
    network = env.get("NOSANA_NETWORK") or None
    if network is not None and network not in _NETWORKS:
        raise NosanaError("NOSANA_NETWORK must be devnet or mainnet")
    wallet_raw = env.get("NOSANA_WALLET") or None
    wallet = validate_wallet_path(wallet_raw) if wallet_raw else None
    expose_raw = env.get("NOSANA_EXPOSE") or None
    expose: Optional[int] = None
    if expose_raw:
        expose = _positive_int(expose_raw, "NOSANA_EXPOSE", 1)
        if expose > 65535:
            raise NosanaError("NOSANA_EXPOSE is out of range")
    market = env.get("NOSANA_MARKET") or None
    if market is not None and not market.strip():
        market = None
    return NosanaConfig(
        dry_run=dry != "0",
        network=network,
        market=market.strip() if isinstance(market, str) else None,
        wallet=wallet,
        cli=(env.get("NOSANA_CLI") or "nosana").strip() or "nosana",
        timeout_seconds=_positive_int(
            env.get("NOSANA_TIMEOUT_SECONDS"), "NOSANA_TIMEOUT_SECONDS", 3600
        ),
        image=env.get("NOSANA_IMAGE") or None,
        expose=expose,
        hf_repo=env.get("NOSANA_HF_REPO") or None,
        trigger="cli",
        rpc_url=(env.get("NOSANA_RPC_URL") or "").strip() or None,
    )
