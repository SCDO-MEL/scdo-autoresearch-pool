"""Errors for the Nebius AI Cloud GPU worker backend."""
from __future__ import annotations


class NebiusError(ValueError):
    """Invalid job, configuration, or dispatch for the Nebius backend.

    Raised for schema mistakes, track mismatches, secret-bearing config,
    and live-dispatch refusals. Dry-run never raises this because a network
    call failed — dry-run does not make network calls.
    """
