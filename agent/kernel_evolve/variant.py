"""Opt-in before/after variants for the kernel-evolution loop.

The default (no variant) preserves the original loop: the feedback PNG is
attached to both ``diagnose`` and ``propose``, history is uncapped, AST
screening happens inside ``propose`` with no retry, and chat payloads omit
``max_tokens``. ``before`` is the same baseline, named so a comparison run
can label it. ``after`` applies the tracing-driven fixes.
"""
from __future__ import annotations

import os
from typing import Optional

from .errors import KernelEvolveError

HISTORY_CAP = 3
AFTER_MAX_TOKENS = 4096
AFTER_RETRY_MAX_TOKENS = 8192
VARIANT_ENV = "KERNEL_EVOLVE_VARIANT"
THINKING_ENV = "KERNEL_EVOLVE_ENABLE_THINKING"


def resolve_variant(explicit: Optional[str] = None) -> Optional[str]:
    """Return ``before``, ``after``, or ``None`` (preserve existing behavior)."""
    raw = explicit if explicit is not None else os.environ.get(VARIANT_ENV)
    if raw is None:
        return None
    value = str(raw).strip().lower()
    if not value:
        return None
    if value in ("before", "after"):
        return value
    raise KernelEvolveError("variant must be 'before' or 'after'")


def is_after(variant: Optional[str]) -> bool:
    return variant == "after"


def attach_propose_image(variant: Optional[str]) -> bool:
    """``after`` reuses the diagnose text and does not re-attach the PNG."""
    return not is_after(variant)


def history_cap(variant: Optional[str]) -> Optional[int]:
    return HISTORY_CAP if is_after(variant) else None


def retry_ast(variant: Optional[str]) -> bool:
    return is_after(variant)


def request_max_tokens(variant: Optional[str]) -> Optional[int]:
    return AFTER_MAX_TOKENS if is_after(variant) else None


def retry_max_tokens(variant: Optional[str]) -> Optional[int]:
    return AFTER_RETRY_MAX_TOKENS if is_after(variant) else None


def disable_thinking(variant: Optional[str], explicit: Optional[bool] = None) -> bool:
    """``after`` disables Nemotron thinking unless the environment overrides it."""
    if explicit is not None:
        return not bool(explicit)
    raw = (os.environ.get(THINKING_ENV) or "").strip().lower()
    if raw in ("1", "true", "yes", "on"):
        return False
    if raw in ("0", "false", "no", "off"):
        return True
    return is_after(variant)


def cpu_target_contract(variant: Optional[str], cpu_eval: bool) -> bool:
    return bool(cpu_eval) and is_after(variant)


def screen_inside_propose(variant: Optional[str]) -> bool:
    """Baseline screens inside ``propose`` and drops the round on failure."""
    return not is_after(variant)
