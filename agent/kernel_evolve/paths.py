"""Confine kernel-evolve directories to trusted roots.

CLI flags such as ``--artifact-dir`` and ``--output-dir`` are untrusted input.
Resolve them, reject NUL bytes and filesystem-root targets, and rebuild the
path from an allowlisted component walk under the working directory, the
repository, or the system temp directory.
"""
from __future__ import annotations

import os
import re
import tempfile
from typing import Optional

from .errors import KernelEvolveError

_SAFE_PART = re.compile(r"[A-Za-z0-9._-]+\Z")
_REPO_ROOT = os.path.realpath(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
)


def _is_within(path: str, root: str) -> bool:
    return path == root or path.startswith(root + os.sep)


def allowed_directory_roots() -> tuple:
    roots = []
    for raw in (os.getcwd(), _REPO_ROOT, tempfile.gettempdir()):
        try:
            resolved = os.path.realpath(raw)
        except OSError:
            continue
        if resolved not in roots:
            roots.append(resolved)
    return tuple(roots)


def _rebuild_under_root(resolved: str, root: str, *, label: str) -> str:
    relative = os.path.relpath(resolved, root)
    if relative == ".":
        return root
    current = root
    for part in relative.split(os.sep):
        if part in (".", "..") or _SAFE_PART.fullmatch(part) is None:
            raise KernelEvolveError(
                f"{label} contains an illegal path component"
            )
        current = os.path.join(current, part)
    rebuilt = os.path.realpath(current)
    if not _is_within(rebuilt, root):
        raise KernelEvolveError(f"{label} escaped its trusted root")
    return rebuilt


def confine_directory(
    raw: Optional[str],
    *,
    label: str = "directory",
    must_exist: bool = False,
) -> str:
    """Return a rebuilt directory path that stays inside a trusted root."""
    if raw is None or not str(raw).strip():
        raise KernelEvolveError(f"{label} is required")
    text = os.fspath(raw).strip()
    if "\x00" in text:
        raise KernelEvolveError(f"{label} contains an illegal NUL byte")
    resolved = os.path.realpath(os.path.abspath(os.path.expanduser(text)))
    if resolved == os.path.realpath(os.sep):
        raise KernelEvolveError(f"refusing to use the filesystem root as {label}")
    for root in allowed_directory_roots():
        if _is_within(resolved, root):
            rebuilt = _rebuild_under_root(resolved, root, label=label)
            if must_exist and not os.path.isdir(rebuilt):
                raise KernelEvolveError(f"no such {label}: {text}")
            return rebuilt
    raise KernelEvolveError(
        f"{label} must stay under the working directory, the repository, "
        "or the system temp directory"
    )


def confined_file(
    directory: str,
    name: str,
    *,
    must_exist: bool = False,
    label: str = "directory",
) -> str:
    """Join a constant file name onto a confined directory.

    Existing files are re-selected from ``os.scandir`` so the returned path
    comes from the directory listing rather than from caller-supplied text.
    """
    if os.path.basename(name) != name or _SAFE_PART.fullmatch(name) is None:
        raise KernelEvolveError("refusing unexpected file name")
    root = confine_directory(directory, label=label, must_exist=True)
    try:
        with os.scandir(root) as entries:
            for entry in entries:
                if entry.name == name:
                    return os.path.join(root, entry.name)
    except OSError as exc:
        raise KernelEvolveError(f"cannot read {label}") from exc
    if must_exist:
        raise KernelEvolveError(f"no {name} in {root}")
    return os.path.join(root, name)
