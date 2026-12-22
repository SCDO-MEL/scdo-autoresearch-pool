#!/usr/bin/env python3
"""Open the judge-facing kernel-evolution demo. Zero credits by default.

    python3 examples/nebius_kernel_evolve_ui.py
    python3 examples/nebius_kernel_evolve_ui.py --artifact-dir ./live-bundle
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

from agent.kernel_evolve.demo_ui import main  # noqa: E402


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
