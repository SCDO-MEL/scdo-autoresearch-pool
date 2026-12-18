"""Deterministic trivial grid baseline for Kaggle Squares in Squares."""
from __future__ import annotations

import math
from typing import Dict, List

from .verifier import DEFAULT_N_MAX, Square


def grid_packing(n: int) -> List[Square]:
    """Pack n unit squares in a ceil(sqrt(n)) x ceil(sqrt(n)) axis-aligned grid."""
    if n < 1:
        raise ValueError("n must be >= 1")
    k = math.ceil(math.sqrt(n))
    squares: List[Square] = []
    for idx in range(n):
        row = idx // k
        col = idx % k
        squares.append((col + 0.5, row + 0.5, 0.0))
    return squares


def grid_baseline_score(n_max: int = DEFAULT_N_MAX) -> float:
    """Exact trivial grid baseline score sum_{n=1..n_max} (ceil(sqrt(n))/sqrt(n) - 1)."""
    return sum(math.ceil(math.sqrt(n)) / math.sqrt(n) - 1.0 for n in range(1, n_max + 1))


def solve_baseline(n_max: int = DEFAULT_N_MAX) -> Dict[int, List[Square]]:
    """Build trivial grid packings for all n=1..n_max."""
    return {n: grid_packing(n) for n in range(1, n_max + 1)}
