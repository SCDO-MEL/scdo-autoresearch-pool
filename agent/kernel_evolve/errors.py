"""Errors for the Nemotron kernel-evolution agent."""
from __future__ import annotations


class KernelEvolveError(ValueError):
    """Invalid candidate, budget, configuration, or live-mode refusal."""
