#!/usr/bin/env python3
"""OpenEvolve track evaluator for Kaggle Squares in Squares.

Usage: python campaigns/squares_in_squares/evaluator.py <candidate_solver.py>

Loads solve(n_max=..., seed=...) from the candidate program, runs it for
n=1..SCDO_N_MAX (default 1000) with SCDO_SEED (default 42), strictly verifies
all packings using exact SAT (tol=0.0), and emits a deterministic SCDO_RECEIPT
line with the competition score sum(L_n / sqrt(n) - 1) (lower is better).

If SCDO_EXPORT_CSV is set, also exports the Kaggle-format CSV to that path and
re-verifies the exported file round-trip.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from campaigns.squares_in_squares.export_csv import write_kaggle_csv  # noqa: E402
from campaigns.squares_in_squares.verifier import DEFAULT_N_MAX, verify_csv, verify_solution  # noqa: E402


def _load_candidate(path: str):
    spec = importlib.util.spec_from_file_location("scdo_squares_candidate", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load module from {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main() -> int:
    if len(sys.argv) < 2:
        print(json.dumps({"status": "failed", "error": "missing candidate path"}))
        return 1
    path = sys.argv[1]
    seed = int(os.environ.get("SCDO_SEED", "42"))
    n_max = int(os.environ.get("SCDO_N_MAX", str(DEFAULT_N_MAX)))
    export_csv_path = os.environ.get("SCDO_EXPORT_CSV")
    t0 = time.time()

    with open(path, "rb") as fh:
        content_hash = hashlib.sha256(fh.read()).hexdigest()

    try:
        mod = _load_candidate(path)
        fn = getattr(mod, "solve", None)
        if not callable(fn):
            raise RuntimeError("candidate must define callable solve(n_max=..., seed=...)")
        solution = fn(n_max=n_max, seed=seed)
    except Exception as exc:
        out = {
            "status": "failed",
            "error": f"solver execution failed: {exc}",
            "content_hash": content_hash,
            "wall_seconds": round(time.time() - t0, 4),
        }
        print(json.dumps(out))
        print("SCDO_RECEIPT: " + json.dumps(out, sort_keys=True))
        return 1

    report = verify_solution(solution, n_max=n_max, tol=0.0)
    if not report["valid"]:
        out = {
            "status": "failed",
            "error": f"verification failed: {report['failed_puzzles'][:3]}",
            "content_hash": content_hash,
            "wall_seconds": round(time.time() - t0, 4),
        }
        print(json.dumps(out))
        print("SCDO_RECEIPT: " + json.dumps(out, sort_keys=True))
        return 1

    csv_verified = None
    if export_csv_path:
        written = write_kaggle_csv(solution, export_csv_path, n_max=n_max)
        csv_rep = verify_csv(written, n_max=n_max, tol=0.0)
        if not csv_rep["valid"]:
            out = {
                "status": "failed",
                "error": f"exported CSV verification failed: {csv_rep.get('error')}",
                "content_hash": content_hash,
                "wall_seconds": round(time.time() - t0, 4),
            }
            print(json.dumps(out))
            print("SCDO_RECEIPT: " + json.dumps(out, sort_keys=True))
            return 1
        csv_verified = str(written.resolve())

    score = round(float(report["score"]), 6)
    out = {
        "status": "ok",
        "score": score,
        "metric_value": score,
        "grid_baseline_score": round(float(report["grid_baseline_score"]), 6),
        "improvement": round(float(report["improvement"]), 6),
        "puzzles_beating_grid": int(report["puzzles_beating_grid"]),
        "n_max": n_max,
        "content_hash": content_hash,
        "wall_seconds": round(time.time() - t0, 4),
        "csv_verified": csv_verified,
        "error": None,
    }
    print(json.dumps(out))
    print("SCDO_RECEIPT: " + json.dumps(out, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
