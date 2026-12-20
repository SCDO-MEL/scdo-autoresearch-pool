"""Worker-side execution isolation for evaluator paths, env overrides, and host runs."""
from __future__ import annotations

import os
import re
from typing import Any, Dict, Optional

from .base import TrackError

# Checkout layout: worker/tracks/isolation.py -> repo root.
# Nosana image layout: /opt/scdo/tracks/isolation.py -> /opt, because the
# Dockerfiles copy worker/ to /opt/scdo. Relative evaluator paths in presets
# are repo-relative (`tests/fixtures/...`, `campaigns/...`), so the container
# copies those trees to /opt as well as /opt/scdo.
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
_WORKER_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
_EVALUATOR_SUBDIRS = ("campaigns", os.path.join("tests", "fixtures"), "evaluators")


def _candidate_roots() -> tuple:
    roots = []
    for root in (REPO_ROOT, _WORKER_ROOT, "/opt", "/opt/scdo"):
        if root and root not in roots:
            roots.append(root)
    return tuple(roots)


def allowed_evaluator_dirs() -> tuple:
    dirs = []
    for root in _candidate_roots():
        for sub in _EVALUATOR_SUBDIRS:
            path = os.path.join(root, sub)
            if path not in dirs:
                dirs.append(path)
    return tuple(dirs)


ALLOWED_EVALUATOR_DIRS = allowed_evaluator_dirs()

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

_HOST_EVAL_WARNED = False
_NATIVE_WARNED = False


def _is_within(path: str, root: str) -> bool:
    path_real = os.path.realpath(path)
    root_real = os.path.realpath(root)
    return path_real == root_real or path_real.startswith(root_real + os.sep)


def _allowlisted(real: str) -> bool:
    return any(_is_within(real, allowed) for allowed in allowed_evaluator_dirs())


def resolve_evaluator(evaluator: Any) -> str:
    """Resolve track_config.evaluator to an allowlisted Python file.

    Relative paths are tried against the checkout root, the worker package
    root, and the Nosana image prefixes ``/opt`` and ``/opt/scdo``.
    """
    if not evaluator:
        raise TrackError("evaluator path is required")
    if not isinstance(evaluator, str):
        raise TrackError("evaluator path must be a string")
    raw = evaluator.strip()
    if not raw or "\x00" in raw:
        raise TrackError("invalid evaluator path")
    if os.path.isabs(raw):
        candidates = [raw]
    else:
        candidates = [os.path.join(root, raw) for root in _candidate_roots()]
    saw_allowlisted = False
    for candidate in candidates:
        real = os.path.realpath(candidate)
        if not _allowlisted(real):
            continue
        saw_allowlisted = True
        if not real.endswith(".py"):
            raise TrackError("evaluator must be a .py file")
        if os.path.isfile(real):
            return real
    if not saw_allowlisted:
        raise TrackError(
            "evaluator path must resolve inside campaigns/ or tests/fixtures/"
        )
    if not raw.endswith(".py"):
        raise TrackError("evaluator must be a .py file")
    raise TrackError(f"evaluator not found: {evaluator}")


def sanitize_env_overrides(extra_env: Any) -> Dict[str, str]:
    if extra_env is None or extra_env == "":
        return {}
    if not isinstance(extra_env, dict):
        raise TrackError("track_config.env must be a JSON object")
    clean: Dict[str, str] = {}
    for key, value in extra_env.items():
        name = str(key)
        if name in _DENIED_ENV_KEYS or _SECRET_NAME.search(name):
            raise TrackError(f"track_config.env may not set {name}")
        if not _ALLOWED_ENV_KEY.match(name):
            raise TrackError(
                f"track_config.env key {name!r} is not allowlisted "
                "(allowed: SCDO_*, GPUMODE_REPO_DIR, SOLEXEC_DIR)"
            )
        if value is None:
            continue
        clean[name] = str(value)
    return clean


def host_evaluator_allowed(cfg: Optional[Dict[str, Any]] = None) -> bool:
    cfg = cfg or {}
    if cfg.get("allow_host_evaluator"):
        return True
    return os.environ.get("WORKER_ALLOW_HOST_EVALUATOR") == "1"


def require_host_evaluator(cfg: Optional[Dict[str, Any]] = None) -> None:
    """Host-side evaluator processes execute candidate code with worker privileges."""
    global _HOST_EVAL_WARNED
    if not host_evaluator_allowed(cfg):
        raise TrackError(
            "host-side evaluator execution is disabled; set WORKER_ALLOW_HOST_EVALUATOR=1 "
            "only for trusted workers, or keep WORKER_DRY_RUN=1"
        )
    if not _HOST_EVAL_WARNED:
        print(
            "WARNING: running evaluator on the host Python interpreter. "
            "Candidate code is not container-sandboxed.",
            flush=True,
        )
        _HOST_EVAL_WARNED = True


def unsandboxed_allowed(cfg: Optional[Dict[str, Any]] = None) -> bool:
    cfg = cfg or {}
    if cfg.get("allow_unsandboxed"):
        return True
    return os.environ.get("WORKER_ALLOW_UNSANDBOXED") == "1"


def require_native_opt_in(cfg: Optional[Dict[str, Any]] = None) -> None:
    """WORKER_NATIVE=1 runs patched train.py on the host GPU with user privileges."""
    global _NATIVE_WARNED
    if not unsandboxed_allowed(cfg):
        raise TrackError(
            "WORKER_NATIVE=1 runs candidate training code on the host; "
            "set WORKER_ALLOW_UNSANDBOXED=1 only for trusted candidates"
        )
    if not _NATIVE_WARNED:
        print(
            "WARNING: WORKER_NATIVE=1 executes candidate code on the host with no Docker sandbox.",
            flush=True,
        )
        _NATIVE_WARNED = True


def apply_safe_env(base_env: Dict[str, str], extra_env: Any) -> Dict[str, str]:
    env = dict(base_env)
    env.update(sanitize_env_overrides(extra_env))
    return env
