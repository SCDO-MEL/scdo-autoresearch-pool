#!/usr/bin/env python3
"""Local OpenEvolve-style evaluator for tests.

Usage: python openevolve_eval.py <program.py>

Loads `solve(n)`, checks functional correctness against sum(range(n)), and
scores by a deterministic mix of correctness + a tiny complexity bonus so
VERIFY can reproduce the same score for the same program + seed.
"""
import hashlib
import json
import os
import sys
import time


def main():
    path = sys.argv[1]
    seed = int(os.environ.get("SCDO_SEED", "42"))
    t0 = time.time()
    with open(path, encoding="utf-8") as f:
        src = f.read()
    ns = {}
    try:
        exec(compile(src, path, "exec"), ns)
    except Exception as e:
        out = {"status": "failed", "score": 0.0, "error": f"import: {e}"}
        print(json.dumps(out))
        return 1
    fn = ns.get("solve")
    if not callable(fn):
        out = {"status": "failed", "score": 0.0, "error": "no solve()"}
        print(json.dumps(out))
        return 1
    ok = True
    for n in (0, 1, 10, 25, 100):
        try:
            if fn(n) != sum(range(n)):
                ok = False
                break
        except Exception:
            ok = False
            break
    content_hash = hashlib.sha256(src.encode()).hexdigest()
    if not ok:
        score = 0.0
    else:
        # Prefer shorter programs slightly; keep fully deterministic.
        length_penalty = min(len(src), 400) / 400.0
        bonus = 10.0 if "n*(n-1)//2" in src.replace(" ", "") else 0.0
        score = round(80.0 + bonus + ((int(content_hash[:6], 16) ^ seed) % 1000) / 100.0 - length_penalty, 4)
    out = {
        "status": "ok" if ok else "failed",
        "score": score,
        "metric_value": score,
        "content_hash": content_hash,
        "wall_seconds": round(time.time() - t0, 4),
        "error": None if ok else "incorrect solve()",
    }
    print(json.dumps(out))
    print("SCDO_RECEIPT: " + json.dumps(out, sort_keys=True))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
