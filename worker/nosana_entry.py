#!/usr/bin/env python3
"""Container entrypoint referenced by Nosana job definitions.

Job definitions set ``cmd`` to ``python /opt/scdo/nosana_entry.py``. The
image (or a bind mount, same convention as ``run_fixed_step.py``) provides
this file next to the ``nosana`` package.

``SCDO_SIMULATE=1`` prints the deterministic receipt the dry-run market
also produces. ``SCDO_LIVE=1`` (baked into the worker image, never posted
in job JSON) decodes the candidate diff, checks its hash, and runs the
track adapter. With neither flag the process exits 2.
"""
from __future__ import annotations

import os
import sys

_WORKER = os.path.dirname(os.path.abspath(__file__))
if _WORKER not in sys.path:
    sys.path.insert(0, _WORKER)

from nosana.simulate import main_from_environ  # noqa: E402


if __name__ == "__main__":
    sys.exit(main_from_environ())
