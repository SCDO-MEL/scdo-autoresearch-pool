"""Stand-in sol-execbench CLI. Prints a trace and optionally touches a marker file."""
import json
import os
import sys
from pathlib import Path

marker = os.environ.get("SCDO_FAKE_CLI_MARKER")
if marker:
    Path(marker).write_text("called\n" + " ".join(sys.argv[1:]), encoding="utf-8")

traces = [
    {
        "definition": "synthetic_rmsnorm",
        "evaluation": {
            "status": "PASSED",
            "correctness": {"max_relative_error": 0.0, "max_absolute_error": 0.0},
            "performance": {
                "latency_ms": 1.0,
                "reference_latency_ms": 2.0,
                "speedup_factor": 2.0,
            },
            "environment": {"hardware": "NVIDIA_H100", "libs": {"cuda": "12.6", "torch": "2.6.0"}},
            "timestamp": "2026-01-01T00:00:00Z",
        },
    },
    {
        "definition": "synthetic_rmsnorm",
        "evaluation": {
            "status": "PASSED",
            "correctness": {"max_relative_error": 0.0, "max_absolute_error": 0.0},
            "performance": {
                "latency_ms": 2.0,
                "reference_latency_ms": 16.0,
                "speedup_factor": 8.0,
            },
            "environment": {"hardware": "NVIDIA_H100", "libs": {"cuda": "12.6"}},
            "timestamp": "2026-01-01T00:00:00Z",
        },
    },
]
sys.stdout.write("compiling synthetic trace\n")
json.dump(traces, sys.stdout)
sys.stdout.write("\n")
