#!/usr/bin/env python3
"""Budget-guarded Nebius harness for the hackathon. Dry-run spends nothing.

    python3 examples/nebius_hackathon_harness.py --preflight
    python3 examples/nebius_hackathon_harness.py --dry-run --output-dir ./demo-bundle
    python3 examples/nebius_hackathon_harness.py --smoke-test --dry-run
    python3 examples/nebius_hackathon_harness.py --smoke-test
    python3 examples/nebius_hackathon_harness.py --live --budget-usd 5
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

from agent.kernel_evolve.harness import main  # noqa: E402


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
