#!/usr/bin/env python3
"""Container entrypoint referenced by Nebius job specs.

Job specs set ``container_command`` to ``python`` and ``args`` to
``/opt/scdo/nebius_entry.py``. The image (or a bind mount, same convention
as ``run_fixed_step.py``) provides this file next to the ``nebius`` package.

``SCDO_SIMULATE=1`` prints the deterministic receipt the dry-run cloud also
produces. A posted spec does not set that variable, so this entrypoint will
not invent a live training metric.
"""
from __future__ import annotations

import os
import sys

_WORKER = os.path.dirname(os.path.abspath(__file__))
if _WORKER not in sys.path:
    sys.path.insert(0, _WORKER)

from nebius.simulate import main_from_environ  # noqa: E402


if __name__ == "__main__":
    sys.exit(main_from_environ())
