"""Deterministic multi-family solver for Kaggle Squares in Squares (n=1..1000).

Combines:
1. Exact optimal small-n rotated constructions (n=5 optimal 2+1/sqrt(2)) and
   incremental integer L-layer expansions.
2. Parametric Gobel / Erdos-Graham 45-degree diagonal band packings (k, r)
   with spatial-hashed greedy corner axis-aligned fill and layer expansions.
3. Chung-Graham L-block decomposition: axis-aligned A x B core + tilted right
   strip (L - A) x L + tilted top strip A x (L - B), where each strip picks
   the best of:
     (a) axis-aligned grid,
     (b) 45-degree staggered brickwork (herringbone),
     (c) Erdos-Graham slid tilted rows at closed-form optimal angle theta(r, w)
         with optimal vertical/horizontal axis-aligned triangle fill.
4. Full-box slid-column tilted lattice sweep across angles in (0, pi/4].
5. Multi-angle tilted rectangle + 4-corner axis-aligned fill constructions.
6. Seeded local compaction on small non-trivial puzzles.
7. Optional persistent monotonic archive merge (via SCDO_ARCHIVE_PATH).

Every non-grid packing receives a tiny conservative center dilation (1 + 1e-9)
and is strictly verified with exact SAT (tol=0.0) before acceptance, so no
invalid or overlapping packing can ever be emitted.
"""
from __future__ import annotations

import math
import os
import random
from typing import Dict, List, Optional, Tuple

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
SAFETY_DILATION = 1.0 + 1e-7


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
    """Gobel / Erdos-Graham 45-degree diagonal band construction."""
    side = k + r * INV_SQRT2
    squares: List[Square] = []

    for i in range(max(0, k - 1)):
        for j in range(max(0, k - 1 - i)):
            squares.append((i + 0.5, j + 0.5, 0.0))
            squares.append((side - i - 0.5, side - j - 0.5, 0.0))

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

    sp = _SpatialSet(squares)
    limit = int(math.floor(side))
    for i in range(limit):
        for j in range(limit):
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


# --- Chung-Graham Strip & L-Block Constructors ---

def _best_strip_spec(W: float, H: float) -> Tuple[int, Tuple]:
    """Return (count, spec) for the densest analytic packing inside [0, W] x [0, H]."""
    if W < 1.0 - 1e-12 or H < 1.0 - 1e-12:
        return 0, ("aa", False)
    fw0 = int(math.floor(W + 1e-12))
    fh0 = int(math.floor(H + 1e-12))
    best = fw0 * fh0
    best_spec: Tuple = ("aa", False)

    # (b) 45-degree staggered brickwork (herringbone)
    for swap, (w, h) in ((False, (W, H)), (True, (H, W))):
        r_max = int(math.floor(w * SQRT2 + 1e-12)) - 1
        if r_max >= 1:
            n_even = int(math.floor(h * INV_SQRT2 + 1e-12))
            n_odd = int(math.floor((h - INV_SQRT2) * INV_SQRT2 + 1e-12)) if h >= SQRT2 - 1e-12 else 0
            cnt_45 = ((r_max + 1) // 2) * n_even + (r_max // 2) * n_odd
            if cnt_45 > best:
                best = cnt_45
                best_spec = ("brick45", swap, r_max, n_even, n_odd)

    # (c) Erdos-Graham slid tilted rows of r squares across width w, stacked along h
    for swap, (w, h) in ((False, (W, H)), (True, (H, W))):
        fw = int(math.floor(w + 1e-12))
        fh = int(math.floor(h + 1e-12))
        if fw < 2 or fh < 2:
            continue
        for r in range(fw + 1, min(fw + 8, int(w * SQRT2) + 2)):
            hypot = math.hypot(r, 1.0)
            if w >= hypot - 1e-12:
                continue
            theta = math.atan2(1.0, r) + math.acos(w / hypot)
            if theta > PI_OVER_4 + 1e-12:
                continue
            ct = math.cos(theta)
            st = math.sin(theta)
            if r * ct * h + 2 < best:
                continue
            sec = 1.0 / ct
            row_span = r * st + ct
            max_c = int(math.floor((h - row_span) / sec + 1e-12)) + 1
            if max_c < 1:
                continue
            cx0 = 0.5 * (ct + st)
            cy0 = (r - 1) * st + 0.5 * (ct + st)
            for c in range(max_c, max(0, max_c - 2), -1):
                slack = max(0.0, h - ((c - 1) * sec + row_span))
                for y_shift in (0.0, 0.5 * slack):
                    cy0s = y_shift + cy0
                    # Bottom triangle: vertical cols vs horizontal rows
                    bv = 0
                    for i in range(fw):
                        ym = cy0s - ((i + 1.0) - cx0) * st / ct - 0.5 / ct - 1e-8
                        cnt = min(fh, int(math.floor(ym)))
                        if cnt <= 0:
                            break
                        bv += cnt
                    bh = 0
                    for j in range(fh):
                        xm = cx0 + (cy0s - (j + 1.0) - 0.5 / ct) * ct / st - 1e-8
                        cnt = min(fw, int(math.floor(xm)))
                        if cnt <= 0:
                            break
                        bh += cnt
                    # Top triangle: vertical cols vs horizontal rows
                    cy_last = cy0s + (c - 1) * sec
                    tv = 0
                    for i in range(fw):
                        x_bl = w - (i + 1.0)
                        ym = cy_last - (x_bl - cx0) * st / ct + 0.5 / ct + 1e-8
                        cnt = min(fh, int(math.floor(h - ym)))
                        if cnt <= 0:
                            break
                        tv += cnt
                    th = 0
                    for j in range(fh):
                        y_bl = h - (j + 1.0)
                        xm = cx0 + (cy_last - y_bl + 0.5 / ct) * ct / st + 1e-8
                        cnt = min(fw, int(math.floor(w - xm)))
                        if cnt <= 0:
                            break
                        th += cnt
                    bot_mode = "v" if bv >= bh else "h"
                    top_mode = "v" if tv >= th else "h"
                    tot = c * r + max(bv, bh) + max(tv, th)
                    if tot > best:
                        best = tot
                        best_spec = ("slid", swap, r, c, theta, y_shift, bot_mode, top_mode)

    return best, best_spec


def _materialize_strip(W: float, H: float, spec: Tuple, ox: float, oy: float) -> List[Square]:
    """Materialize squares for a strip spec inside [ox, ox + W] x [oy, oy + H]."""
    kind = spec[0]
    if kind == "aa":
        fw = int(math.floor(W + 1e-12))
        fh = int(math.floor(H + 1e-12))
        return [(ox + i + 0.5, oy + j + 0.5, 0.0) for i in range(fw) for j in range(fh)]

    swap = spec[1]
    w, h = (H, W) if swap else (W, H)
    local: List[Square] = []

    if kind == "brick45":
        _, _, r_max, n_even, n_odd = spec
        for row in range(r_max):
            x = (row + 1) * INV_SQRT2
            if row % 2 == 0:
                for k in range(n_even):
                    local.append((x, INV_SQRT2 + k * SQRT2, PI_OVER_4))
            else:
                for k in range(n_odd):
                    local.append((x, SQRT2 + k * SQRT2, PI_OVER_4))
    elif kind == "slid":
        _, _, r, c, theta, y_shift, bot_mode, top_mode = spec
        ct = math.cos(theta)
        st = math.sin(theta)
        sec = 1.0 / ct
        cx0 = 0.5 * (ct + st)
        cy0s = y_shift + (r - 1) * st + 0.5 * (ct + st)
        # Tilted rows (angle = -theta so local x is (ct, -st), local y is (st, ct))
        for row_idx in range(c):
            ry0 = cy0s + row_idx * sec
            for k in range(r):
                local.append((cx0 + k * ct, ry0 - k * st, -theta))
        fw = int(math.floor(w + 1e-12))
        fh = int(math.floor(h + 1e-12))
        # Bottom triangle
        if bot_mode == "v":
            for i in range(fw):
                ym = cy0s - ((i + 1.0) - cx0) * st / ct - 0.5 / ct - 1e-8
                cnt = min(fh, int(math.floor(ym)))
                if cnt <= 0:
                    break
                for j in range(cnt):
                    local.append((i + 0.5, j + 0.5, 0.0))
        else:
            for j in range(fh):
                xm = cx0 + (cy0s - (j + 1.0) - 0.5 / ct) * ct / st - 1e-8
                cnt = min(fw, int(math.floor(xm)))
                if cnt <= 0:
                    break
                for i in range(cnt):
                    local.append((i + 0.5, j + 0.5, 0.0))
        # Top triangle
        cy_last = cy0s + (c - 1) * sec
        if top_mode == "v":
            for i in range(fw):
                x_bl = w - (i + 1.0)
                ym = cy_last - (x_bl - cx0) * st / ct + 0.5 / ct + 1e-8
                cnt = min(fh, int(math.floor(h - ym)))
                if cnt <= 0:
                    break
                for j in range(cnt):
                    local.append((w - i - 0.5, h - j - 0.5, 0.0))
        else:
            for j in range(fh):
                y_bl = h - (j + 1.0)
                xm = cx0 + (cy_last - y_bl + 0.5 / ct) * ct / st + 1e-8
                cnt = min(fw, int(math.floor(w - xm)))
                if cnt <= 0:
                    break
                for i in range(cnt):
                    local.append((w - i - 0.5, h - j - 0.5, 0.0))

    if swap:
        return [(ox + y, oy + x, -a) for x, y, a in local]
    return [(ox + x, oy + y, a) for x, y, a in local]


def _build_chung_graham_lblock(
    L: float, A: int, B: int, spec_right: Tuple, spec_top: Optional[Tuple]
) -> Tuple[float, List[Square]]:
    """Materialize an L-block packing: A x B axis-aligned + right strip + optional top strip."""
    sqs: List[Square] = []
    for i in range(A):
        for j in range(B):
            sqs.append((i + 0.5, j + 0.5, 0.0))
    sqs.extend(_materialize_strip(L - A, L, spec_right, float(A), 0.0))
    if spec_top is not None and A > 0:
        sqs.extend(_materialize_strip(float(A), L - B, spec_top, 0.0, float(B)))
    sqs = _normalize_to_origin(_dilate_about_origin(sqs))
    return bounding_square_side(sqs), sqs


def _build_slid_tilted_lattice(L: float, theta: float, phase: float) -> Tuple[float, List[Square]]:
    """Full-box slid-column tilted lattice at angle theta in (0, pi/4]."""
    ct = math.cos(theta)
    st = math.sin(theta)
    hw = 0.5 * (ct + st)
    if L < 2.0 * hw - 1e-12:
        return L, []
    lo_c = hw
    hi_c = L - hw
    v_min = lo_c * (ct + st)
    v_max = hi_c * (ct + st)
    v0 = v_min + phase
    raw: List[Square] = []
    while v0 <= v_max + 1e-12:
        u_lo = max((v0 * ct - hi_c) / st, (lo_c - v0 * st) / ct)
        u_hi = min((v0 * ct - lo_c) / st, (hi_c - v0 * st) / ct)
        if u_hi >= u_lo - 1e-12:
            cnt = int(math.floor(u_hi - u_lo + 1e-12)) + 1
            u_start = 0.5 * (u_lo + u_hi - (cnt - 1))
            for k in range(cnt):
                u = u_start + k
                raw.append((v0 * ct - u * st, v0 * st + u * ct, theta))
        v0 += 1.0
    if not raw:
        return L, []
    sqs = _normalize_to_origin(_dilate_about_origin(raw))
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
            gap = 1e-7
            next_side = cur_side + 1.0 + gap
            n_right = int(math.floor(cur_side + 1.0 + 1e-12))
            for j in range(n_right):
                cur_sqs.append((cur_side + gap + 0.5, j + 0.5 + j * 1e-9, 0.0))
            n_top = int(math.floor(cur_side + 1e-12))
            for i in range(n_top):
                cur_sqs.append((i + 0.5 + i * 1e-9, cur_side + gap + 0.5, 0.0))
            cur_side = bounding_square_side(cur_sqs)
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

    # 3. Multi-angle tilted-block + 4-corner axis-aligned fill for small/medium blocks.
    for rows_a in range(1, min(8, max_side_needed)):
        for cols_a in range(rows_a, min(10, max_side_needed)):
            for tilt in (15.0, 22.5, 30.0, 45.0):
                st, pt = _tilted_strip_packing(rows_a, cols_a, tilt_deg=tilt)
                if st < max_side_needed and len(pt) >= 1:
                    if register_candidate(st, pt) and len(pt) <= 120:
                        expand_with_layers(st, pt)

    # 4. Full-box slid-column tilted lattice sweep (fast, catches rotated lattice optima).
    if n_max >= 10:
        lat_step = 0.02
        lat_hi = int(math.ceil(max_side_needed / lat_step))
        for idx in range(int(2.5 / lat_step), lat_hi + 1):
            L = idx * lat_step
            fl = int(math.floor(L))
            if L - fl < 0.05 or L >= max_side_needed:
                continue
            for deg in (15.0, 22.5, 30.0, 45.0):
                theta = math.radians(deg)
                ct, st_v = math.cos(theta), math.sin(theta)
                hw = 0.5 * (ct + st_v)
                if L < 2.0 * hw:
                    continue
                lo_c, hi_c = hw, L - hw
                v_min, v_max = lo_c * (ct + st_v), hi_c * (ct + st_v)
                for phase in (0.0, 0.25, 0.5):
                    v0 = v_min + phase
                    cnt = 0
                    while v0 <= v_max + 1e-12:
                        u_lo = max((v0 * ct - hi_c) / st_v, (lo_c - v0 * st_v) / ct)
                        u_hi = min((v0 * ct - lo_c) / st_v, (hi_c - v0 * st_v) / ct)
                        if u_hi >= u_lo - 1e-12:
                            cnt += int(math.floor(u_hi - u_lo + 1e-12)) + 1
                        v0 += 1.0
                    cap = min(cnt, n_max)
                    if cap > fl * fl and L < best_side[cap] - 1e-4:
                        sl, pl = _build_slid_tilted_lattice(L, theta, phase)
                        if register_candidate(sl, pl) and cap <= 200:
                            expand_with_layers(sl, pl)

    # 5. Chung-Graham L-block sweep (A x B axis-aligned + right tilted strip + top tilted strip).
    # Fast analytic count screen first; materialize + SAT-verify only strict improvements!
    cg_step = 0.02
    cg_hi = int(math.ceil(max_side_needed / cg_step))
    cg_winners: List[Tuple[float, List[Square]]] = []
    for idx in range(int(2.5 / cg_step), cg_hi + 1):
        L = idx * cg_step
        fl = int(math.floor(L))
        if L - fl < 0.08 or L >= max_side_needed:
            continue
        a_lo = max(0, fl - 18)
        best_cnt = fl * fl
        best_choice: Optional[Tuple[int, int, Tuple, Optional[Tuple]]] = None

        r_specs: Dict[int, Tuple[int, Tuple]] = {}
        for A in range(a_lo, fl + 1):
            c_r, sp_r = _best_strip_spec(L - A, L)
            r_specs[A] = (c_r, sp_r)
            tot1 = A * fl + c_r
            if tot1 > best_cnt:
                best_cnt = tot1
                best_choice = (A, fl, sp_r, None)

        for A in range(max(1, a_lo), fl + 1):
            c_r, sp_r = r_specs[A]
            b_lo = max(0, fl - 14)
            b_hi = max(0, fl - 2)
            for B in range(b_lo, b_hi + 1):
                c_t, sp_t = _best_strip_spec(float(A), L - B)
                tot2 = A * B + c_r + c_t
                if tot2 > best_cnt:
                    best_cnt = tot2
                    best_choice = (A, B, sp_r, sp_t)

        if best_choice is not None:
            cap = min(best_cnt, n_max)
            if cap > fl * fl and L < best_side[cap] - 1e-4:
                A, B, sp_r, sp_t = best_choice
                sc, pc = _build_chung_graham_lblock(L, A, B, sp_r, sp_t)
                if register_candidate(sc, pc) and cap <= 300:
                    cg_winners.append((sc, pc))

    for c_side, c_sqs in cg_winners:
        expand_with_layers(c_side, c_sqs)

    # 6. Seeded local compaction on small non-trivial puzzles (n <= 20).
    for n in range(5, min(21, n_max + 1)):
        if n in (9, 16):
            continue
        sc, pc = _local_compact(best_packing[n], rng, steps=200)
        if sc < best_side[n] - 1e-9:
            chk = verify_packing(n, pc, tol=0.0)
            if chk["valid"] and float(chk["side"]) < best_side[n] - 1e-9:
                best_side[n] = float(chk["side"])
                best_packing[n] = pc

    # 7. Optional monotonic archive merge if SCDO_ARCHIVE_PATH is provided.
    archive_path = os.environ.get("SCDO_ARCHIVE_PATH")
    if archive_path:
        from campaigns.squares_in_squares.archive import load_archive

        archived = load_archive(archive_path, n_max=n_max)
        for n, sqs in archived.items():
            s_arch = bounding_square_side(sqs)
            if s_arch < best_side[n] - 1e-9:
                best_side[n] = s_arch
                best_packing[n] = sqs

    return best_packing

