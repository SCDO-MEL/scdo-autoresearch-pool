#!/usr/bin/env python3
"""Dry-run Nemotron kernel evolution with TRAIN, VERIFY, and a MISMATCH reject.

    python3 examples/nebius_kernel_evolve_demo.py
    python3 examples/nebius_kernel_evolve_demo.py --json
"""
from __future__ import annotations

import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_WORKER = os.path.join(_ROOT, "worker")
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)
if _WORKER not in sys.path:
    sys.path.insert(0, _WORKER)

from agent.kernel_evolve.__main__ import main  # noqa: E402


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
