"""Kaggle Squares in Squares external-bounty campaign for scdo-autoresearch-pool."""

from .baseline import grid_baseline_score, grid_packing, solve_baseline
from .verifier import (
    DEFAULT_N_MAX,
    KAGGLE_COLUMNS,
    bounding_square_side,
    square_corners,
    squares_overlap_depth,
    verify_csv,
    verify_packing,
    verify_solution,
)

__all__ = [
    "DEFAULT_N_MAX",
    "KAGGLE_COLUMNS",
    "bounding_square_side",
    "grid_baseline_score",
    "grid_packing",
    "solve_baseline",
    "square_corners",
    "squares_overlap_depth",
    "verify_csv",
    "verify_packing",
    "verify_solution",
]
