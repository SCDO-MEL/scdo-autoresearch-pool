"""Errors for the Nemotron kernel-evolution agent."""
from __future__ import annotations


class KernelEvolveError(ValueError):
    """Invalid candidate, budget, configuration, or live-mode refusal."""


class BudgetExceeded(KernelEvolveError):
    """A hackathon cap stopped the run before another paid call or job."""
