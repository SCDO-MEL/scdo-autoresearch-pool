#!/usr/bin/env python3
"""Dry-run the Nebius TRAIN → VERIFY lifecycle. No network, no GPU spend.

    python3 examples/nebius_dry_run_demo.py
    python3 examples/nebius_dry_run_demo.py --json
    python3 examples/nebius_dry_run_demo.py --track kernelbench
"""
from __future__ import annotations

import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_WORKER = os.path.join(_ROOT, "worker")
if _WORKER not in sys.path:
    sys.path.insert(0, _WORKER)

from nebius.cli import main  # noqa: E402


if __name__ == "__main__":
    argv = sys.argv[1:]
    if not argv or argv[0].startswith("-"):
        argv = ["demo", *argv]
    sys.exit(main(argv))
