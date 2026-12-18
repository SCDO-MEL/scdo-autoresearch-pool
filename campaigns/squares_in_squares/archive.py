"""Persistent monotonic archive for Kaggle Squares in Squares packings.

Stores the best strictly verified (exact SAT, tol=0.0) packing per puzzle n
so repeated optimization runs only ever improve or preserve the best score.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Mapping, Sequence, Tuple

from campaigns.squares_in_squares.verifier import (
    Square,
    bounding_square_side,
    verify_packing,
)


def load_archive(path: str | Path, n_max: int | None = None) -> Dict[int, List[Square]]:
    """Load verified packings from a JSON archive file if it exists."""
    p = Path(path)
    if not p.exists():
        return {}
    raw = json.loads(p.read_text(encoding="utf-8"))
    packings_raw = raw.get("packings", raw) if isinstance(raw, dict) else {}
    out: Dict[int, List[Square]] = {}
    for k_str, sqs_raw in packings_raw.items():
        n = int(k_str)
        if n_max is not None and n > n_max:
            continue
        sqs: List[Square] = [(float(s[0]), float(s[1]), float(s[2])) for s in sqs_raw]
        chk = verify_packing(n, sqs, tol=0.0)
        if chk["valid"]:
            out[n] = sqs
    return out


def merge_monotonic(
    existing: Mapping[int, Sequence[Square]],
    candidate: Mapping[int, Sequence[Square]],
    tol: float = 0.0,
) -> Tuple[Dict[int, List[Square]], List[int]]:
    """Merge candidate packings into existing, keeping only strictly verified improvements."""
    merged: Dict[int, List[Square]] = {n: [tuple(s) for s in sqs] for n, sqs in existing.items()}
    improved: List[int] = []
    for n, sqs in candidate.items():
        cand_list: List[Square] = [(float(s[0]), float(s[1]), float(s[2])) for s in sqs]
        chk = verify_packing(n, cand_list, tol=tol)
        if not chk["valid"]:
            continue
        cand_side = float(chk["side"])
        if n not in merged:
            merged[n] = cand_list
            improved.append(n)
        else:
            cur_side = bounding_square_side(merged[n])
            if cand_side < cur_side - 1e-9:
                merged[n] = cand_list
                improved.append(n)
    return merged, sorted(improved)


def save_archive(path: str | Path, solution: Mapping[int, Sequence[Square]]) -> Path:
    """Save a strictly verified solution dictionary to a JSON archive atomically."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "format": "scdo-squares-archive-v1",
        "count": len(solution),
        "packings": {
            str(n): [[round(float(x), 12), round(float(y), 12), round(float(a), 12)] for x, y, a in sqs]
            for n, sqs in sorted(solution.items())
        },
    }
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
    tmp.replace(p)
    return p

