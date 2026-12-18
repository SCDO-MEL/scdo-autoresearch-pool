#!/usr/bin/env python3
"""Local KernelBench-style evaluator for tests (no CUDA required).

Usage: python kernelbench_eval.py <kernel.py>

Loads `kernel(x)`, checks correctness vs reference square, and reports a
deterministic speedup based on content hash + SCDO_SEED.
Prints one JSON object to stdout (and SCDO_RECEIPT line).
"""
import hashlib
import json
import os
import sys
import time


def reference(x):
    return [v * v for v in x]


def main():
    path = sys.argv[1]
    seed = int(os.environ.get("SCDO_SEED", "42"))
    t0 = time.time()
    ns = {}
    with open(path, encoding="utf-8") as f:
        src = f.read()
    try:
        exec(compile(src, path, "exec"), ns)
    except Exception as e:
        out = {"status": "failed", "correct": False, "speedup": 0.0, "error": f"import: {e}"}
        print(json.dumps(out))
        print("SCDO_RECEIPT: " + json.dumps(out, sort_keys=True))
        return 1
    fn = ns.get("kernel")
    if not callable(fn):
        out = {"status": "failed", "correct": False, "speedup": 0.0, "error": "no kernel()"}
        print(json.dumps(out))
        print("SCDO_RECEIPT: " + json.dumps(out, sort_keys=True))
        return 1
    x = [(i * 17 + seed) % 97 for i in range(64)]
    try:
        y = fn(x)
        correct = list(y) == reference(x)
    except Exception as e:
        out = {"status": "failed", "correct": False, "speedup": 0.0, "error": f"run: {e}"}
        print(json.dumps(out))
        print("SCDO_RECEIPT: " + json.dumps(out, sort_keys=True))
        return 1
    content_hash = hashlib.sha256(src.encode()).hexdigest()
    h = int(content_hash[:8], 16)
    # Faster kernels (shorter source with 'fast' marker) get a boost — deterministic.
    boost = 1.5 if "fast" in src else 1.0
    speedup = 0.0 if not correct else round(boost * (1.0 + ((h + seed) % 4000) / 1000.0), 6)
    out = {
        "status": "ok" if correct else "failed",
        "correct": correct,
        "speedup": speedup,
        "metric_value": speedup,
        "content_hash": content_hash,
        "wall_seconds": round(time.time() - t0, 4),
        "error": None if correct else "correctness mismatch",
    }
    print(json.dumps(out))
    print("SCDO_RECEIPT: " + json.dumps(out, sort_keys=True))
    return 0 if correct else 1


if __name__ == "__main__":
    sys.exit(main())
