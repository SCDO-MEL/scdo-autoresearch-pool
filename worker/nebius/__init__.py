"""Nebius AI Cloud GPU worker backend for the SCDO autoresearch pool.

Dry-run by default: build Nebius Serverless AI job specs for TRAIN and
independent VERIFY jobs, and evaluate them locally with no network and no
GPU spend.
"""
from __future__ import annotations

from .adapter import NebiusBackend, compare_receipts
from .config import NebiusConfig, config_from_env
from .errors import NebiusError
from .jobdef import assert_independent, build_job_spec, dumps
from .mock import DispatchResult, MockNebiusCloud

__all__ = [
    "DispatchResult",
    "MockNebiusCloud",
    "NebiusBackend",
    "NebiusConfig",
    "NebiusError",
    "assert_independent",
    "build_job_spec",
    "compare_receipts",
    "config_from_env",
    "dumps",
]
