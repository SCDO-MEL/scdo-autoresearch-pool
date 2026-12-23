"""Nemotron 3.5 Super VL kernel-evolution agent.

Dry-run by default. Live Token Factory calls read ``NEBIUS_API_KEY`` from the
environment and talk only to ``https://api.tokenfactory.nebius.com/v1/``.
"""
from __future__ import annotations

from .client import DEFAULT_MODEL, PROVIDER, TOKEN_FACTORY_BASE, TokenFactoryClient
from .errors import KernelEvolveError
from .loop import EvolutionLoop, run_dry_run
from .mutate import parse_candidate, propose, screen_candidate
from .variant import resolve_variant

__all__ = [
    "DEFAULT_MODEL",
    "PROVIDER",
    "TOKEN_FACTORY_BASE",
    "EvolutionLoop",
    "KernelEvolveError",
    "TokenFactoryClient",
    "parse_candidate",
    "propose",
    "resolve_variant",
    "run_dry_run",
    "screen_candidate",
]
