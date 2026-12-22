"""Live-readiness checks that do not create jobs or call Token Factory.

The report states whether a value is present. It never includes the value of
``NEBIUS_API_KEY``, IAM tokens, or the body of a CLI profile.
"""
from __future__ import annotations

import os
import shutil
import sys
from typing import Any, Callable, Dict, List, Mapping, Optional

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_WORKER = os.path.join(_ROOT, "worker")
if _WORKER not in sys.path:
    sys.path.insert(0, _WORKER)

from nebius.config import config_from_env  # noqa: E402
from nebius.errors import NebiusError  # noqa: E402


def _check(name: str, ok: bool, detail: str) -> Dict[str, Any]:
    return {"name": name, "ok": bool(ok), "detail": detail}


def _hide(path: str, api_key: str) -> str:
    if api_key and api_key in path:
        return "[redacted-path]"
    return path


def run_preflight(
    environ: Optional[Mapping[str, str]] = None,
    *,
    which: Optional[Callable[[str], Optional[str]]] = None,
    home: Optional[str] = None,
) -> Dict[str, Any]:
    """Return a JSON-ready report. ``ok`` is true only when every check passed.

    This function does not open a socket, does not invoke the Nebius CLI, and
    does not read the profile file it looks for.
    """
    env = os.environ if environ is None else environ
    finder = shutil.which if which is None else which
    home_dir = home or env.get("HOME") or os.path.expanduser("~")
    api_key = (env.get("NEBIUS_API_KEY") or "").strip()
    checks: List[Dict[str, Any]] = []

    if not api_key:
        checks.append(_check(
            "NEBIUS_API_KEY",
            False,
            "NEBIUS_API_KEY is not set. Create a Token Factory API key in the "
            "Nebius console and export it in this shell "
            "(export NEBIUS_API_KEY='<your-key>'). "
            "The harness reads the key at call time and never prints it or "
            "writes it into artifacts.",
        ))
    else:
        checks.append(_check(
            "NEBIUS_API_KEY",
            True,
            "NEBIUS_API_KEY is set (value hidden). It is not printed and is "
            "not written into artifacts.",
        ))

    config = None
    try:
        config = config_from_env(env)
    except NebiusError as exc:
        checks.append(_check(
            "AI Cloud configuration",
            False,
            "Nebius worker configuration was rejected: "
            f"{exc}. Fix the NEBIUS_* variables. Preflight does not call the API.",
        ))
    else:
        checks.append(_check(
            "AI Cloud configuration",
            True,
            f"Worker config parsed. GPU selector is {config.gpu}. "
            "Project id and profile contents are not printed.",
        ))
        if config.dry_run:
            checks.append(_check(
                "NEBIUS_DRY_RUN",
                False,
                "NEBIUS_DRY_RUN is not 0, so GPU jobs stay local and spend nothing. "
                "For a live smoke test or live evolution, export NEBIUS_DRY_RUN=0. "
                "The zero-credit demo UI and --dry-run harness do not need this.",
            ))
        else:
            checks.append(_check(
                "NEBIUS_DRY_RUN",
                True,
                "NEBIUS_DRY_RUN=0. Live dispatch is allowed once the other checks pass. "
                "This preflight still does not create a job.",
            ))

    cli_name = config.cli if config is not None else (env.get("NEBIUS_CLI") or "nebius")
    cli_name = (cli_name or "nebius").strip() or "nebius"
    found = finder(cli_name)
    if not found:
        checks.append(_check(
            "nebius CLI",
            False,
            f"The {cli_name} CLI was not found on PATH. Install it from "
            "https://docs.nebius.com/cli/install and authenticate with "
            "`nebius init`. Preflight does not start a job and does not call the API.",
        ))
    else:
        checks.append(_check(
            "nebius CLI",
            True,
            f"The {cli_name} CLI is on PATH. Preflight does not execute it.",
        ))

    if config is not None and config.config_path:
        profile = config.config_path
    else:
        profile = os.path.join(home_dir, ".nebius", "config.yaml")
    profile_shown = _hide(profile, api_key)
    if not os.path.isfile(profile) or os.path.getsize(profile) <= 0:
        checks.append(_check(
            "CLI profile",
            False,
            f"No Nebius CLI profile file was found at {profile_shown}. "
            "Run `nebius init` and finish AI Cloud login. This check only tests "
            "that the file exists; it does not read or print the file.",
        ))
    else:
        checks.append(_check(
            "CLI profile",
            True,
            f"A Nebius CLI profile file exists at {profile_shown}. Contents were not read.",
        ))

    return {
        "ok": all(item["ok"] for item in checks),
        "checks": checks,
        "network_calls": 0,
        "credits_spent": False,
    }


def format_preflight(report: Mapping[str, Any]) -> str:
    lines = ["Nebius live preflight (no jobs created, no Token Factory calls)"]
    for item in report.get("checks") or []:
        mark = "PASS" if item.get("ok") else "FAIL"
        lines.append(f"  [{mark}] {item.get('name')}: {item.get('detail')}")
    lines.append("ready: yes" if report.get("ok") else "ready: no")
    lines.append("network_calls: 0")
    return "\n".join(lines) + "\n"
