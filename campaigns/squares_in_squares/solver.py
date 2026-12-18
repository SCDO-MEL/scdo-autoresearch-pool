"""Deterministic evolutionary-ready solver for Kaggle Squares in Squares.

Combines:
1. Classical exact/known small-n rotated constructions (n=5 optimal 2+1/sqrt(2)).
2. Parametric 45-degree diagonal band packings (Gobel / Erdos-Graham family)
   with spatial-hashed greedy corner axis-aligned fill and incremental
   integer L-layer expansion up to n=1000.
3. Tilted-block + 4-corner axis-aligned fill constructions.
4. Seeded local perturbation / hill-climbing compaction for small puzzles.

Every non-grid packing receives a tiny conservative center dilation (1 + 1e-9)
and is strictly verified with exact SAT (tol=0.0) before acceptance, so no
invalid or overlapping packing can ever be emitted.
"""
from __future__ import annotations

import math
import random
from typing import Dict, List, Tuple

from campaigns.squares_in_squares.baseline import grid_packing
from campaigns.squares_in_squares.verifier import (
    DEFAULT_N_MAX,
    Square,
    bounding_square_side,
    squares_overlap_depth,
    verify_packing,
)

SQRT2 = math.sqrt(2.0)
INV_SQRT2 = 1.0 / SQRT2
PI_OVER_4 = math.pi / 4.0
SAFETY_DILATION = 1.0 + 1e-9


def _dilate_about_origin(squares: List[Square], factor: float = SAFETY_DILATION) -> List[Square]:
    """Scale centers slightly to keep rotated packings strictly disjoint in float64."""
    return [(x * factor, y * factor, a) for x, y, a in squares]


def _normalize_to_origin(squares: List[Square]) -> List[Square]:
    """Shift packing so its axis-aligned bounding box starts at (0, 0)."""
    min_x = math.inf
    min_y = math.inf
    for x, y, a in squares:
        hw = 0.5 * (abs(math.cos(a)) + abs(math.sin(a)))
        if x - hw < min_x:
            min_x = x - hw
        if y - hw < min_y:
            min_y = y - hw
    return [(x - min_x, y - min_y, a) for x, y, a in squares]


class _SpatialSet:
    """Fast O(1)-average spatial hash for incremental greedy square placement."""

    def __init__(self, initial: List[Square], cell_size: float = 1.5) -> None:
        self.cell_size = cell_size
        self.squares: List[Square] = []
        self.grid: Dict[Tuple[int, int], List[int]] = {}
        for sq in initial:
            self.add(sq)

    def can_place(self, cand: Square, tol: float = 1e-11) -> bool:
        gx = math.floor(cand[0] / self.cell_size)
        gy = math.floor(cand[1] / self.cell_size)
        for dx_c in (-1, 0, 1):
            for dy_c in (-1, 0, 1):
                bucket = self.grid.get((gx + dx_c, gy + dy_c))
                if not bucket:
                    continue
                for idx in bucket:
                    if squares_overlap_depth(cand, self.squares[idx]) > tol:
                        return False
        return True

    def add(self, sq: Square) -> None:
        idx = len(self.squares)
        self.squares.append(sq)
        gx = math.floor(sq[0] / self.cell_size)
        gy = math.floor(sq[1] / self.cell_size)
        self.grid.setdefault((gx, gy), []).append(idx)


def _packing_n5() -> Tuple[float, List[Square]]:
    """Optimal n=5 packing: 4 axis-aligned corner squares + 1 center 45-deg square."""
    side = 2.0 + INV_SQRT2
    raw = [
        (0.5, 0.5, 0.0),
        (side - 0.5, 0.5, 0.0),
        (0.5, side - 0.5, 0.0),
        (side - 0.5, side - 0.5, 0.0),
        (side * 0.5, side * 0.5, PI_OVER_4),
    ]
    sqs = _normalize_to_origin(_dilate_about_origin(raw))
    return bounding_square_side(sqs), sqs


def _build_diagonal_band(k: int, r: int) -> Tuple[float, List[Square]]:
    """Gobel / Erdos-Graham 45-degree diagonal band construction.

    Container side L = k + r / sqrt(2) for integers k >= 1, r >= 1.
    """
    side = k + r * INV_SQRT2
    squares: List[Square] = []

    # Bottom-left and top-right axis-aligned triangles.
    for i in range(max(0, k - 1)):
        for j in range(max(0, k - 1 - i)):
            squares.append((i + 0.5, j + 0.5, 0.0))
            squares.append((side - i - 0.5, side - j - 0.5, 0.0))

    # r parallel rows of 45-deg rotated unit squares along x + y = k + (m + 0.5) * sqrt(2).
    margin = INV_SQRT2
    for m in range(r):
        s_val = k + (m + 0.5) * SQRT2
        x_lo = max(margin, s_val - (side - margin))
        x_hi = min(side - margin, s_val - margin)
        if x_hi < x_lo - 1e-12:
            continue
        span_along_row = (x_hi - x_lo) * SQRT2
        count = int(math.floor(span_along_row + 1e-12)) + 1
        if count <= 0:
            continue
        used_span = (count - 1) * 1.0
        start_offset = 0.5 * (span_along_row - used_span) * INV_SQRT2
        for t in range(count):
            cx = x_lo + start_offset + t * INV_SQRT2
            cy = s_val - cx
            squares.append((cx, cy, PI_OVER_4))

    # Greedily add axis-aligned squares in top-left and bottom-right corners via spatial hash.
    sp = _SpatialSet(squares)
    limit = int(math.floor(side))
    for i in range(limit):
        for j in range(limit):
            # Only near the top-left (x small, y near side) or bottom-right (x near side, y small)
            # can axis-aligned squares possibly fit outside the two triangles and diagonal band.
            if i + j > limit:
                break
            c1 = (i + 0.5, side - j - 0.5, 0.0)
            if 0.5 - 1e-12 <= c1[0] <= side - 0.5 + 1e-12 and 0.5 - 1e-12 <= c1[1] <= side - 0.5 + 1e-12:
                if sp.can_place(c1):
                    sp.add(c1)
            c2 = (side - i - 0.5, j + 0.5, 0.0)
            if 0.5 - 1e-12 <= c2[0] <= side - 0.5 + 1e-12 and 0.5 - 1e-12 <= c2[1] <= side - 0.5 + 1e-12:
                if sp.can_place(c2):
                    sp.add(c2)

    sqs = _normalize_to_origin(_dilate_about_origin(sp.squares))
    return bounding_square_side(sqs), sqs


def _tilted_strip_packing(rows_a: int, cols_a: int, tilt_deg: float = 45.0) -> Tuple[float, List[Square]]:
    """Pack a tilted rectangle of rows_a x cols_a unit squares inside an axis-aligned square,
    then fill the 4 triangular corners with axis-aligned squares via spatial hash."""
    theta = math.radians(tilt_deg)
    c = math.cos(theta)
    s = math.sin(theta)
    rot: List[Square] = []
    for r in range(rows_a):
        for col in range(cols_a):
            lx = col - 0.5 * (cols_a - 1)
            ly = r - 0.5 * (rows_a - 1)
            rx = lx * c - ly * s
            ry = lx * s + ly * c
            rot.append((rx, ry, theta))
    rot = _normalize_to_origin(rot)
    side = bounding_square_side(rot)
    max_x = max(x + 0.5 * (abs(math.cos(a)) + abs(math.sin(a))) for x, _, a in rot)
    max_y = max(y + 0.5 * (abs(math.cos(a)) + abs(math.sin(a))) for _, y, a in rot)
    shift_x = 0.5 * (side - max_x)
    shift_y = 0.5 * (side - max_y)
    sp = _SpatialSet([(x + shift_x, y + shift_y, a) for x, y, a in rot])

    limit = int(math.floor(side))
    for i in range(limit):
        for j in range(limit):
            for cand in (
                (i + 0.5, j + 0.5, 0.0),
                (side - i - 0.5, j + 0.5, 0.0),
                (i + 0.5, side - j - 0.5, 0.0),
                (side - i - 0.5, side - j - 0.5, 0.0),
            ):
                if sp.can_place(cand):
                    sp.add(cand)

    sqs = _normalize_to_origin(_dilate_about_origin(sp.squares))
    return bounding_square_side(sqs), sqs


def _local_compact(squares: List[Square], rng: random.Random, steps: int = 200) -> Tuple[float, List[Square]]:
    """Deterministic seeded local compaction (hill climbing) on a small packing."""
    best = list(squares)
    best_side = bounding_square_side(best)
    n = len(best)
    if n <= 1 or steps <= 0:
        return best_side, best

    cur = list(best)
    step_xy = 0.03
    step_ang = 0.03
    for step in range(steps):
        if step == steps // 2:
            step_xy *= 0.35
            step_ang *= 0.35
        idx = rng.randrange(n)
        x, y, a = cur[idx]
        cand = (
            x + rng.uniform(-step_xy, step_xy),
            y + rng.uniform(-step_xy, step_xy),
            a + rng.uniform(-step_ang, step_ang),
        )
        ok = True
        for j in range(n):
            if j == idx:
                continue
            if squares_overlap_depth(cand, cur[j]) > -1e-9:
                ok = False
                break
        if not ok:
            continue
        old = cur[idx]
        cur[idx] = cand
        new_side = bounding_square_side(cur)
        if new_side < best_side - 1e-9:
            best_side = new_side
            best = list(cur)
        else:
            cur[idx] = old

    best = _normalize_to_origin(best)
    return bounding_square_side(best), best


def solve(n_max: int = DEFAULT_N_MAX, seed: int = 42) -> Dict[int, List[Square]]:
    """Generate strictly verified packings for n=1..n_max beating the grid baseline."""
    rng = random.Random(seed)
    max_side_needed = math.ceil(math.sqrt(n_max))

    best_side: Dict[int, float] = {n: float(math.ceil(math.sqrt(n))) for n in range(1, n_max + 1)}
    best_packing: Dict[int, List[Square]] = {n: grid_packing(n) for n in range(1, n_max + 1)}

    def register_candidate(side: float, sqs: List[Square]) -> bool:
        cap = min(len(sqs), n_max)
        if cap < 1 or side >= best_side[cap] - 1e-9:
            return False
        chk = verify_packing(len(sqs), sqs, tol=0.0)
        if not chk["valid"]:
            return False
        verified_side = float(chk["side"])
        improved = False
        floor_sq = int(math.floor(verified_side)) ** 2
        for target_n in range(cap, max(0, floor_sq), -1):
            if verified_side < best_side[target_n] - 1e-9:
                subset = sqs[:target_n]
                sub_side = bounding_square_side(subset)
                if sub_side < best_side[target_n] - 1e-9:
                    best_side[target_n] = sub_side
                    best_packing[target_n] = subset
                    improved = True
        return improved

    def expand_with_layers(base_side: float, base_sqs: List[Square]) -> None:
        cur_sqs = list(base_sqs)
        cur_side = base_side
        while cur_side + 1.0 < max_side_needed and len(cur_sqs) < n_max:
            next_side = cur_side + 1.0
            n_right = int(math.floor(next_side + 1e-12))
            for j in range(n_right):
                cur_sqs.append((cur_side + 0.5, j + 0.5, 0.0))
            n_top = int(math.floor(cur_side + 1e-12))
            for i in range(n_top):
                cur_sqs.append((i + 0.5, cur_side + 0.5, 0.0))
            cur_side = next_side
            register_candidate(bounding_square_side(cur_sqs), list(cur_sqs))

    # 1. Exact optimal n=5 and its incremental integer-layer expansions.
    s5, p5 = _packing_n5()
    register_candidate(s5, p5)
    expand_with_layers(s5, p5)

    # 2. Parametric Gobel / Erdos-Graham 45-degree diagonal bands (k, r) + layer expansions.
    base_winners: List[Tuple[float, List[Square]]] = []
    for k in range(1, max_side_needed + 1):
        for r in range(1, int((max_side_needed - k) * SQRT2) + 2):
            side_est = k + r * INV_SQRT2
            if side_est >= max_side_needed:
                break
            side_cand, sqs_cand = _build_diagonal_band(k, r)
            cap = min(len(sqs_cand), n_max)
            if cap >= 1 and side_cand < best_side[cap] - 1e-9:
                if register_candidate(side_cand, sqs_cand) and cap <= 250:
                    base_winners.append((side_cand, sqs_cand))

    for b_side, b_sqs in base_winners:
        expand_with_layers(b_side, b_sqs)

    # 3. Tilted-block + 4-corner axis-aligned fill for small/medium blocks.
    for rows_a in range(1, min(8, max_side_needed)):
        for cols_a in range(rows_a, min(10, max_side_needed)):
            for tilt in (30.0, 45.0):
                st, pt = _tilted_strip_packing(rows_a, cols_a, tilt_deg=tilt)
                if st < max_side_needed and len(pt) >= 1:
                    if register_candidate(st, pt) and len(pt) <= 120:
                        expand_with_layers(st, pt)

    # 4. Seeded local compaction on small non-trivial puzzles (n <= 20).
    for n in range(5, min(21, n_max + 1)):
        if n in (9, 16):
            continue
        sc, pc = _local_compact(best_packing[n], rng, steps=200)
        if sc < best_side[n] - 1e-9:
            chk = verify_packing(n, pc, tol=0.0)
            if chk["valid"] and float(chk["side"]) < best_side[n] - 1e-9:
                best_side[n] = float(chk["side"])
                best_packing[n] = pc

    return best_packing
