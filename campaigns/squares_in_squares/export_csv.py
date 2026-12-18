#!/usr/bin/env python3
"""Export a verified Kaggle Squares in Squares submission CSV.

Schema: id,n,square_id,x,y,angle (angles in radians; 500,500 rows for n=1..1000).
Re-runs exact SAT verification on the written CSV before reporting success.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from campaigns.squares_in_squares.solver import solve  # noqa: E402
from campaigns.squares_in_squares.verifier import DEFAULT_N_MAX, KAGGLE_COLUMNS, verify_csv  # noqa: E402


def write_kaggle_csv(solution, output_path: str | Path, n_max: int = DEFAULT_N_MAX) -> Path:
    """Write solution dict {n: [(x, y, angle), ...]} to Kaggle CSV format."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + ".tmp")
    row_id = 0
    with tmp.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(KAGGLE_COLUMNS)
        for n in range(1, n_max + 1):
            sqs = solution[n]
            if len(sqs) != n:
                raise ValueError(f"puzzle n={n} has {len(sqs)} squares, expected {n}")
            for sid, (x, y, angle) in enumerate(sqs):
                writer.writerow([row_id, n, sid, f"{x:.15g}", f"{y:.15g}", f"{angle:.15g}"])
                row_id += 1
    tmp.replace(out)
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-max", type=int, default=DEFAULT_N_MAX)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=Path("submission_squares_in_squares.csv"))
    args = parser.parse_args()

    solution = solve(n_max=args.n_max, seed=args.seed)
    out_path = write_kaggle_csv(solution, args.output, n_max=args.n_max)
    report = verify_csv(out_path, n_max=args.n_max, tol=0.0)
    summary = {
        "valid": report["valid"],
        "csv_path": str(out_path.resolve()),
        "n_max": args.n_max,
        "rows": report.get("rows"),
        "score": round(float(report["score"]), 6) if report["valid"] else None,
        "grid_baseline_score": round(float(report["grid_baseline_score"]), 6) if report["valid"] else None,
        "improvement": round(float(report["improvement"]), 6) if report["valid"] else None,
        "puzzles_beating_grid": report.get("puzzles_beating_grid"),
        "max_overlap": report.get("max_overlap"),
        "error": report.get("error") or (report.get("failed_puzzles") or None),
    }
    print(json.dumps(summary, indent=2))
    return 0 if report["valid"] else 1


if __name__ == "__main__":
    sys.exit(main())
