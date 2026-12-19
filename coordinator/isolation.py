"""Campaign track_config isolation checks for the coordinator (stdlib only).

Workers re-validate the same rules at execution time. Keep this module free of
worker imports so the coordinator stays a single-process stdlib service.
"""
from __future__ import annotations

import os
import re
from typing import Any, Dict, Iterable, Optional

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
ALLOWED_EVALUATOR_DIRS = (
    os.path.join(REPO_ROOT, "campaigns"),
    os.path.join(REPO_ROOT, "tests", "fixtures"),
)

# Campaigns may only inject evaluator-facing knobs, never process-control vars.
_ALLOWED_ENV_KEY = re.compile(r"^(SCDO_[A-Z0-9_]+|GPUMODE_REPO_DIR|SOLEXEC_DIR)$")
_DENIED_ENV_KEYS = frozenset({
    "PATH",
    "PYTHONPATH",
    "PYTHONHOME",
    "PYTHONSTARTUP",
    "PYTHONUSERBASE",
    "LD_PRELOAD",
    "LD_LIBRARY_PATH",
    "LD_AUDIT",
    "DYLD_INSERT_LIBRARIES",
    "DYLD_LIBRARY_PATH",
    "SCDO_SIMULATE",
    "WORKER_DRY_RUN",
    "AUTORESEARCH_DRY_RUN",
    "COORD_ADMIN_TOKEN",
    "COORD_WORKER_TOKEN",
    "COORD_WORKER_TOKENS",
    "NEBIUS_API_KEY",
    "DEPLOYER_PRIVATE_KEY",
    "NOSANA_WALLET",
})
_SECRET_NAME = re.compile(r"(SECRET|TOKEN|PASSWORD|PASSWD|PRIVATE_KEY|API_KEY|CREDENTIAL)", re.I)


class IsolationError(ValueError):
    """Raised when track_config fails an isolation check."""


def _is_within(path: str, root: str) -> bool:
    try:
        path_real = os.path.realpath(path)
        root_real = os.path.realpath(root)
    except OSError:
        return False
    return path_real == root_real or path_real.startswith(root_real + os.sep)


def resolve_evaluator_path(evaluator: Any, *, must_exist: bool = True) -> str:
    """Return a realpath to an allowlisted evaluator, or raise IsolationError."""
    if not isinstance(evaluator, str) or not evaluator.strip():
        raise IsolationError("track_config.evaluator must be a non-empty string path")
    raw = evaluator.strip()
    if "\x00" in raw:
        raise IsolationError("track_config.evaluator contains an invalid NUL byte")
    if os.path.isabs(raw):
        candidate = raw
    else:
        # Relative paths are always resolved from the repository root.
        candidate = os.path.join(REPO_ROOT, raw)
    real = os.path.realpath(candidate)
    if not any(_is_within(real, allowed) for allowed in ALLOWED_EVALUATOR_DIRS):
        raise IsolationError(
            "track_config.evaluator must resolve inside campaigns/ or tests/fixtures/"
        )
    if not real.endswith(".py"):
        raise IsolationError("track_config.evaluator must be a .py file")
    if must_exist and not os.path.isfile(real):
        raise IsolationError("track_config.evaluator does not exist")
    return real


def sanitize_env_overrides(extra_env: Any) -> Dict[str, str]:
    """Allowlist campaign-supplied subprocess environment overrides."""
    if extra_env is None or extra_env == "":
        return {}
    if not isinstance(extra_env, dict):
        raise IsolationError("track_config.env must be a JSON object")
    clean: Dict[str, str] = {}
    for key, value in extra_env.items():
        name = str(key)
        if name in _DENIED_ENV_KEYS or _SECRET_NAME.search(name):
            raise IsolationError(f"track_config.env may not set {name}")
        if not _ALLOWED_ENV_KEY.match(name):
            raise IsolationError(
                f"track_config.env key {name!r} is not allowlisted "
                "(allowed: SCDO_*, GPUMODE_REPO_DIR, SOLEXEC_DIR)"
            )
        if value is None:
            continue
        clean[name] = str(value)
    return clean


def validate_track_config(track_config: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Validate isolation-sensitive campaign fields. Returns a shallow copy."""
    cfg = dict(track_config or {})
    if "evaluator" in cfg and cfg.get("evaluator") not in (None, ""):
        cfg["evaluator"] = resolve_evaluator_path(cfg["evaluator"], must_exist=True)
        # Store the repo-relative form when possible so workers re-resolve safely.
        try:
            rel = os.path.relpath(cfg["evaluator"], REPO_ROOT)
            if not rel.startswith(".."):
                cfg["evaluator"] = rel.replace(os.sep, "/")
        except ValueError:
            pass
    if "env" in cfg:
        cfg["env"] = sanitize_env_overrides(cfg.get("env"))
    repo = cfg.get("repo")
    if repo:
        raise IsolationError(
            "track_config.repo is not accepted from campaign creators; "
            "workers use AUTORESEARCH_REPO / AUTORESEARCH_MLX_REPO / local checkout paths"
        )
    return cfg


def allowed_evaluator_roots() -> Iterable[str]:
    return ALLOWED_EVALUATOR_DIRS
