"""Exact deterministic geometric verifier for Kaggle Squares in Squares.

Verifies packings of n unit squares (side length 1, center (x, y), angle in
radians) into an axis-aligned square container using the Separating Axis
Theorem (SAT) and computes the official competition score:

    score = sum_{n=1..N} (L_n / sqrt(n) - 1)

where L_n = max(max_x - min_x, max_y - min_y) over all 4n vertices.
"""
from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Sequence, Tuple

KAGGLE_COLUMNS: Tuple[str, ...] = ("id", "n", "square_id", "x", "y", "angle")
DEFAULT_N_MAX = 1000

Square = Tuple[float, float, float]


def square_corners(x: float, y: float, angle: float) -> Tuple[Tuple[float, float], ...]:
    """Return the 4 vertices of a unit square centered at (x, y) rotated by angle (rad)."""
    c = 0.5 * math.cos(angle)
    s = 0.5 * math.sin(angle)
    return (
        (x + c - s, y + s + c),
        (x - c - s, y - s + c),
        (x - c + s, y - s - c),
        (x + c + s, y + s - c),
    )


def bounding_square_side(squares: Sequence[Square]) -> float:
    """Compute exact minimum axis-aligned square container side L_n from centers/angles."""
    if not squares:
        return 0.0
    min_x = math.inf
    max_x = -math.inf
    min_y = math.inf
    max_y = -math.inf
    for x, y, angle in squares:
        hw = 0.5 * (abs(math.cos(angle)) + abs(math.sin(angle)))
        if x - hw < min_x:
            min_x = x - hw
        if x + hw > max_x:
            max_x = x + hw
        if y - hw < min_y:
            min_y = y - hw
        if y + hw > max_y:
            max_y = y + hw
    return max(max_x - min_x, max_y - min_y)


def squares_overlap_depth(s1: Square, s2: Square) -> float:
    """Exact SAT overlap depth between two unit squares.

    Returns a positive value if interiors strictly overlap, 0.0 if touching
    at boundary, and a negative value if strictly separated.
    """
    x1, y1, a1 = s1
    x2, y2, a2 = s2
    dx = x2 - x1
    dy = y2 - y1
    dist2 = dx * dx + dy * dy
    # Circumradius of a unit square is sqrt(2)/2; sum of circumradii squared is 2.0.
    if dist2 >= 2.0:
        return 0.0 if dist2 == 2.0 else -(math.sqrt(dist2) - math.sqrt(2.0))

    c1 = math.cos(a1)
    s1_sin = math.sin(a1)
    c2 = math.cos(a2)
    s2_sin = math.sin(a2)

    # For two unit squares, the projection half-sum is identical on all 4 edge normals:
    # 0.5 + 0.5 * (|cos(a2 - a1)| + |sin(a2 - a1)|).
    da = a2 - a1
    r_sum = 0.5 * (1.0 + abs(math.cos(da)) + abs(math.sin(da)))

    p1 = abs(dx * c1 + dy * s1_sin)
    p2 = abs(-dx * s1_sin + dy * c1)
    p3 = abs(dx * c2 + dy * s2_sin)
    p4 = abs(-dx * s2_sin + dy * c2)
    max_proj = max(p1, p2, p3, p4)
    return r_sum - max_proj


def verify_packing(
    n: int,
    squares: Sequence[Square],
    tol: float = 0.0,
    max_recorded_overlaps: int = 10,
) -> Dict[str, object]:
    """Verify a single n-square packing using spatial-hashed exact SAT.

    tol=0.0 enforces strict non-overlap (touching at boundary is allowed, any
    positive penetration depth > 0.0 is rejected).
    """
    if len(squares) != n:
        return {
            "valid": False,
            "n": n,
            "side": math.inf,
            "term": math.inf,
            "max_overlap": math.inf,
            "overlap_pairs": [],
            "error": f"expected {n} squares, got {len(squares)}",
        }

    cleaned: List[Square] = []
    for idx, sq in enumerate(squares):
        if len(sq) != 3:
            return {
                "valid": False,
                "n": n,
                "side": math.inf,
                "term": math.inf,
                "max_overlap": math.inf,
                "overlap_pairs": [],
                "error": f"square {idx} must be (x, y, angle)",
            }
        x, y, angle = float(sq[0]), float(sq[1]), float(sq[2])
        if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(angle)):
            return {
                "valid": False,
                "n": n,
                "side": math.inf,
                "term": math.inf,
                "max_overlap": math.inf,
                "overlap_pairs": [],
                "error": f"square {idx} contains non-finite value",
            }
        cleaned.append((x, y, angle))

    # Spatial hash with cell size 1.5 (> sqrt(2)) guarantees all potentially
    # overlapping pairs are in the same or adjacent 3x3 cells.
    cell_size = 1.5
    grid: Dict[Tuple[int, int], List[int]] = {}
    max_overlap = -math.inf
    overlap_pairs: List[Tuple[int, int, float]] = []

    for i, sq_i in enumerate(cleaned):
        gx = math.floor(sq_i[0] / cell_size)
        gy = math.floor(sq_i[1] / cell_size)
        for dx_c in (-1, 0, 1):
            for dy_c in (-1, 0, 1):
                bucket = grid.get((gx + dx_c, gy + dy_c))
                if not bucket:
                    continue
                for j in bucket:
                    depth = squares_overlap_depth(sq_i, cleaned[j])
                    if depth > max_overlap:
                        max_overlap = depth
                    if depth > tol:
                        if len(overlap_pairs) < max_recorded_overlaps:
                            overlap_pairs.append((j, i, depth))
        grid.setdefault((gx, gy), []).append(i)

    if n <= 1:
        max_overlap = 0.0

    side = bounding_square_side(cleaned)
    term = side / math.sqrt(n) - 1.0
    valid = len(overlap_pairs) == 0
    error = None if valid else f"detected {len(overlap_pairs)}+ overlapping pair(s), max_overlap={max_overlap:.3e}"
    return {
        "valid": valid,
        "n": n,
        "side": side,
        "term": term,
        "max_overlap": max_overlap,
        "overlap_pairs": overlap_pairs,
        "error": error,
    }


def grid_side(n: int) -> float:
    return float(math.ceil(math.sqrt(n)))


def verify_solution(
    solution: Mapping[int, Sequence[Square]],
    n_max: int = DEFAULT_N_MAX,
    tol: float = 0.0,
) -> Dict[str, object]:
    """Verify all puzzles n=1..n_max and compute exact competition score."""
    total_score = 0.0
    baseline_score = 0.0
    puzzles_beating_grid = 0
    failed_puzzles: List[Dict[str, object]] = []
    sides: Dict[int, float] = {}
    worst_overlap = -math.inf

    for n in range(1, n_max + 1):
        g_side = grid_side(n)
        baseline_score += g_side / math.sqrt(n) - 1.0
        if n not in solution:
            failed_puzzles.append({"n": n, "error": f"missing puzzle n={n}"})
            continue
        res = verify_packing(n, solution[n], tol=tol)
        if not res["valid"]:
            failed_puzzles.append({"n": n, "error": res["error"], "max_overlap": res["max_overlap"]})
            continue
        side = float(res["side"])
        sides[n] = side
        total_score += float(res["term"])
        if side < g_side - 1e-12:
            puzzles_beating_grid += 1
        mo = float(res["max_overlap"])
        if mo > worst_overlap:
            worst_overlap = mo

    valid = len(failed_puzzles) == 0
    return {
        "valid": valid,
        "n_max": n_max,
        "score": total_score if valid else math.inf,
        "grid_baseline_score": baseline_score,
        "improvement": (baseline_score - total_score) if valid else -math.inf,
        "puzzles_beating_grid": puzzles_beating_grid,
        "max_overlap": worst_overlap if valid else math.inf,
        "failed_puzzles": failed_puzzles[:20],
        "sides": sides,
    }


def verify_csv(
    csv_path: str | Path,
    n_max: int = DEFAULT_N_MAX,
    tol: float = 0.0,
) -> Dict[str, object]:
    """Read a Kaggle-format CSV and verify schema, row count, and all packings."""
    path = Path(csv_path)
    expected_rows = n_max * (n_max + 1) // 2
    solution: Dict[int, List[Square]] = {}

    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle)
        try:
            header = tuple(next(reader))
        except StopIteration:
            return {"valid": False, "error": "empty CSV file"}
        if header != KAGGLE_COLUMNS:
            return {
                "valid": False,
                "error": f"invalid header {header!r}; expected {KAGGLE_COLUMNS!r}",
            }

        row_idx = 0
        for row in reader:
            if len(row) != 6:
                return {"valid": False, "error": f"row {row_idx} has {len(row)} columns, expected 6"}
            rid = int(row[0])
            n = int(row[1])
            sid = int(row[2])
            if rid != row_idx:
                return {"valid": False, "error": f"row {row_idx} has id={rid}, expected {row_idx}"}
            if not (1 <= n <= n_max):
                return {"valid": False, "error": f"row {row_idx} has out-of-range n={n}"}
            bucket = solution.setdefault(n, [])
            if sid != len(bucket):
                return {"valid": False, "error": f"row {row_idx} (n={n}) has square_id={sid}, expected {len(bucket)}"}
            bucket.append((float(row[3]), float(row[4]), float(row[5])))
            row_idx += 1

    if row_idx != expected_rows:
        return {
            "valid": False,
            "error": f"row count mismatch: got {row_idx}, expected {expected_rows} for n_max={n_max}",
        }

    result = verify_solution(solution, n_max=n_max, tol=tol)
    result["rows"] = row_idx
    result["csv_path"] = str(path)
    return result
