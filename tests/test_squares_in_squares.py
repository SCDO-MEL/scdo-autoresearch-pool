"""Unit tests for the Kaggle Squares in Squares campaign package and openevolve integration."""
from __future__ import annotations

import math
import os
import tempfile
import unittest
from pathlib import Path

from campaigns.squares_in_squares.baseline import grid_baseline_score, grid_packing, solve_baseline
from campaigns.squares_in_squares.export_csv import write_kaggle_csv
from campaigns.squares_in_squares.solver import _packing_n5, solve
from campaigns.squares_in_squares.verifier import (
    KAGGLE_COLUMNS,
    bounding_square_side,
    squares_overlap_depth,
    verify_csv,
    verify_packing,
    verify_solution,
)
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "worker") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "worker"))

from tracks.openevolve import OpenEvolveAdapter  # noqa: E402


class TestSquaresInSquares(unittest.TestCase):
    def test_sat_overlap_detection(self):
        # Axis-aligned overlapping squares
        self.assertGreater(squares_overlap_depth((0.5, 0.5, 0.0), (1.2, 0.5, 0.0)), 0.25)
        # Axis-aligned touching squares (depth == 0.0)
        self.assertAlmostEqual(squares_overlap_depth((0.5, 0.5, 0.0), (1.5, 0.5, 0.0)), 0.0, places=12)
        # Axis-aligned strictly separated squares
        self.assertLess(squares_overlap_depth((0.5, 0.5, 0.0), (1.6, 0.5, 0.0)), 0.0)

        # Rotated 45-deg squares: center-to-center along x must be >= sqrt(2) to avoid overlap
        self.assertGreater(squares_overlap_depth((0.0, 0.0, math.pi / 4), (1.2, 0.0, math.pi / 4)), 0.0)
        self.assertLess(squares_overlap_depth((0.0, 0.0, math.pi / 4), (1.42, 0.0, math.pi / 4)), 0.0)

        # verify_packing catches overlaps and non-finite coordinates
        bad = verify_packing(2, [(0.5, 0.5, 0.0), (1.0, 0.5, 0.0)], tol=0.0)
        self.assertFalse(bad["valid"])
        self.assertGreater(len(bad["overlap_pairs"]), 0)

        bad_nan = verify_packing(1, [(float("nan"), 0.5, 0.0)], tol=0.0)
        self.assertFalse(bad_nan["valid"])

    def test_n5_rotated_beats_trivial_grid(self):
        side, sqs = _packing_n5()
        self.assertLess(side, 2.7072)
        self.assertAlmostEqual(side, 2.0 + 1.0 / math.sqrt(2.0), places=5)
        res = verify_packing(5, sqs, tol=0.0)
        self.assertTrue(res["valid"], msg=res.get("error"))
        self.assertLess(float(res["side"]), 3.0)

    def test_grid_baseline_score_n1000(self):
        score = grid_baseline_score(1000)
        self.assertAlmostEqual(score, 28.937670, places=5)
        p4 = grid_packing(4)
        self.assertAlmostEqual(bounding_square_side(p4), 2.0, places=12)
        self.assertTrue(verify_packing(4, p4, tol=0.0)["valid"])
        base10 = solve_baseline(10)
        rep10 = verify_solution(base10, n_max=10, tol=0.0)
        self.assertTrue(rep10["valid"])

    def test_full_n1000_solver_validity_and_improvement(self):
        sol = solve(n_max=1000, seed=42)
        rep = verify_solution(sol, n_max=1000, tol=0.0)
        self.assertTrue(rep["valid"], msg=rep.get("failed_puzzles"))
        self.assertLess(float(rep["score"]), float(rep["grid_baseline_score"]) - 3.0)
        self.assertGreater(int(rep["puzzles_beating_grid"]), 250)
        self.assertLessEqual(float(rep["max_overlap"]), 0.0)

    def test_csv_export_and_roundtrip_verification(self):
        n_max = 25
        sol = solve(n_max=n_max, seed=42)
        direct = verify_solution(sol, n_max=n_max, tol=0.0)
        self.assertTrue(direct["valid"])

        with tempfile.TemporaryDirectory() as td:
            csv_path = Path(td) / "submission.csv"
            write_kaggle_csv(sol, csv_path, n_max=n_max)
            with csv_path.open("r", encoding="utf-8") as fh:
                header = fh.readline().strip().split(",")
            self.assertEqual(tuple(header), KAGGLE_COLUMNS)

            csv_rep = verify_csv(csv_path, n_max=n_max, tol=0.0)
            self.assertTrue(csv_rep["valid"], msg=csv_rep.get("error"))
            self.assertEqual(csv_rep["rows"], n_max * (n_max + 1) // 2)
            self.assertAlmostEqual(float(csv_rep["score"]), float(direct["score"]), places=9)

    def test_openevolve_adapter_integration(self):
        solver_src = (REPO_ROOT / "campaigns" / "squares_in_squares" / "solver.py").read_text(encoding="utf-8")
        evaluator_path = str(REPO_ROOT / "campaigns" / "squares_in_squares" / "evaluator.py")
        adapter = OpenEvolveAdapter()
        job = {
            "id": 999,
            "track": "openevolve",
            "metric_name": "score",
            "metric_direction": "minimize",
            "fixed_steps": 1,
            "seed": 42,
            "diff": solver_src,
            "track_config": {
                "target_file": "solver.py",
                "evaluator": evaluator_path,
                "raw_file": True,
                "timeout": 120,
            },
        }
        old_n_max = os.environ.get("SCDO_N_MAX")
        os.environ["SCDO_N_MAX"] = "30"
        try:
            r1 = adapter.run(job, {"dry_run": False, "allow_host_evaluator": True})
            r2 = adapter.run(job, {"dry_run": False, "allow_host_evaluator": True})
        finally:
            if old_n_max is None:
                os.environ.pop("SCDO_N_MAX", None)
            else:
                os.environ["SCDO_N_MAX"] = old_n_max

        self.assertEqual(r1["status"], "ok", msg=r1)
        self.assertEqual(r2["status"], "ok", msg=r2)
        self.assertAlmostEqual(float(r1["metric_value"]), float(r2["metric_value"]), places=6)
        self.assertLess(float(r1["metric_value"]), grid_baseline_score(30))



    def test_monotonic_archive_roundtrip(self):
        import tempfile
        from campaigns.squares_in_squares.archive import load_archive, merge_monotonic, save_archive
        from campaigns.squares_in_squares.baseline import grid_packing

        sol = solve(n_max=20, seed=42)
        base = {n: grid_packing(n) for n in range(1, 21)}
        merged, improved = merge_monotonic(base, sol)
        self.assertIn(5, improved)
        self.assertIn(10, improved)
        self.assertIn(18, improved)
        merged2, improved2 = merge_monotonic(merged, base)
        self.assertEqual(improved2, [])
        with tempfile.TemporaryDirectory() as tmp:
            ap = Path(tmp) / "archive.json"
            save_archive(ap, merged)
            loaded = load_archive(ap, n_max=20)
            self.assertEqual(len(loaded), 20)
            self.assertAlmostEqual(
                bounding_square_side(loaded[18]),
                bounding_square_side(merged[18]),
                places=9,
            )


if __name__ == "__main__":
    unittest.main()
