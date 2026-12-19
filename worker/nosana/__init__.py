"""Nosana GPU worker backend for the SCDO autoresearch pool.

Dry-run by default: build Nosana ``container/run`` job definitions for
TRAIN and independent VERIFY jobs, and evaluate them locally with no
network and no NOS.
"""
from __future__ import annotations

from .adapter import NosanaBackend, compare_receipts
from .bridge import NosanaBridge, bridge_config_from_env
from .config import NosanaConfig, config_from_env
from .errors import NosanaError
from .jobdef import assert_independent, build_job_definition, dumps
from .mock import DispatchResult, MockNosanaMarket

__all__ = [
    "DispatchResult",
    "MockNosanaMarket",
    "NosanaBackend",
    "NosanaBridge",
    "NosanaConfig",
    "NosanaError",
    "assert_independent",
    "bridge_config_from_env",
    "build_job_definition",
    "compare_receipts",
    "config_from_env",
    "dumps",
]
