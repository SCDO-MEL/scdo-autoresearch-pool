"""Coordinator-as-witness DiLoCo verification and MAD confidence scoring.

Stdlib-only except optional PyTorch, which is imported lazily through
``diloco_torch.try_evaluate_loss``. Verification never rejects a submitted
delta and never rolls a checkpoint back.
"""
from __future__ import annotations

import json
import math
import os
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

DEFAULT_VERIFY_MODE = "shadow"
DEFAULT_MIN_PEER_COSINE = 0.0
DEFAULT_NORM_OUTLIER_RATIO = 5.0
DEFAULT_REGRESSION_ABS = 0.0
FLAG_PEER_COSINE = "peer_cosine"
FLAG_NORM_OUTLIER = "norm_outlier"
FLAG_DUPLICATE_PAYLOAD = "duplicate_payload"
FLAG_LEAVE_ONE_OUT = "leave_one_out"
VERDICT_OK = "OK"
VERDICT_SUSPECT = "SUSPECT"
VERDICT_INCONCLUSIVE = "inconclusive"


def _env_float(name: str, default: float) -> float:
    raw = (os.getenv(name) or "").strip()
    if not raw:
        return float(default)
    try:
        value = float(raw)
    except ValueError:
        return float(default)
    if not math.isfinite(value):
        return float(default)
    return value


def verify_mode() -> str:
    raw = (os.getenv("DILOCO_VERIFY_MODE") or DEFAULT_VERIFY_MODE).strip().lower()
    if raw in ("shadow", "enforce"):
        return raw
    return DEFAULT_VERIFY_MODE


def min_peer_cosine() -> float:
    return _env_float("DILOCO_MIN_PEER_COSINE", DEFAULT_MIN_PEER_COSINE)


def norm_outlier_ratio() -> float:
    ratio = _env_float("DILOCO_NORM_OUTLIER_RATIO", DEFAULT_NORM_OUTLIER_RATIO)
    if ratio <= 0.0:
        return DEFAULT_NORM_OUTLIER_RATIO
    return ratio


def regression_abs() -> float:
    value = _env_float("DILOCO_REGRESSION_ABS", DEFAULT_REGRESSION_ABS)
    if value < 0.0:
        return DEFAULT_REGRESSION_ABS
    return value


def median(values: Sequence[float]) -> float:
    """Return the median of ``values``. Empty input returns 0.0."""
    nums = [float(v) for v in values]
    if not nums:
        return 0.0
    nums.sort()
    mid = len(nums) // 2
    if len(nums) % 2 == 0:
        return (nums[mid - 1] + nums[mid]) / 2.0
    return nums[mid]


def mad(values: Sequence[float]) -> float:
    """Median absolute deviation of ``values`` around their median."""
    nums = [float(v) for v in values]
    if not nums:
        return 0.0
    center = median(nums)
    return median([abs(v - center) for v in nums])


def median_nonzero_adjacent_step(values: Sequence[float]) -> float:
    """Median of nonzero absolute adjacent differences. Empty -> 0.0."""
    nums = [float(v) for v in values]
    steps = []
    for idx in range(1, len(nums)):
        delta = abs(nums[idx] - nums[idx - 1])
        if delta > 0.0:
            steps.append(delta)
    if not steps:
        return 0.0
    return median(steps)


def noise_floor(values: Sequence[float]) -> Optional[float]:
    """Local noise floor: min(MAD, median nonzero adjacent step).

    Matches pi-autoresearch ``computeConfidence``: when both estimators are
    positive, take the smaller; otherwise take whichever is positive; else
    ``None``.
    """
    mad_value = mad(values)
    step_median = median_nonzero_adjacent_step(values)
    if mad_value > 0.0 and step_median > 0.0:
        return min(mad_value, step_median)
    chosen = mad_value or step_median
    if chosen > 0.0:
        return float(chosen)
    return None


def round_confidence(
    history: Sequence[float],
    prev_exact_loss: Optional[float],
    curr_exact_loss: Optional[float],
) -> Optional[float]:
    """``(prev - curr) / noise_floor``. Positive means improvement."""
    if prev_exact_loss is None or curr_exact_loss is None:
        return None
    if len(history) < 3:
        return None
    floor = noise_floor(history)
    if floor is None or floor <= 0.0:
        return None
    return (float(prev_exact_loss) - float(curr_exact_loss)) / float(floor)


def is_regression(
    prev_exact_loss: Optional[float],
    curr_exact_loss: Optional[float],
    floor: Optional[float],
    abs_margin: Optional[float] = None,
) -> int:
    """Informational regression flag. Never used to roll a checkpoint back."""
    if prev_exact_loss is None or curr_exact_loss is None:
        return 0
    margin = max(float(floor or 0.0), float(regression_abs() if abs_margin is None else abs_margin))
    if float(curr_exact_loss) > float(prev_exact_loss) + margin:
        return 1
    return 0


def cosine_similarity(left: Sequence[float], right: Sequence[float]) -> Optional[float]:
    if len(left) != len(right) or not left:
        return None
    try:
        import numpy as np
    except ImportError:
        np = None
    if np is not None:
        a = np.asarray(left, dtype=np.float64)
        b = np.asarray(right, dtype=np.float64)
        na = float(np.linalg.norm(a))
        nb = float(np.linalg.norm(b))
        if na <= 0.0 or nb <= 0.0:
            return 0.0
        return float(np.dot(a, b) / (na * nb))
    dot = 0.0
    na = 0.0
    nb = 0.0
    for x, y in zip(left, right):
        fx = float(x)
        fy = float(y)
        dot += fx * fy
        na += fx * fx
        nb += fy * fy
    if na <= 0.0 or nb <= 0.0:
        return 0.0
    return dot / math.sqrt(na * nb)


def mean_vector(vectors: Sequence[Sequence[float]]) -> List[float]:
    if not vectors:
        raise ValueError("need at least one vector to average")
    n = len(vectors[0])
    acc = [0.0] * n
    for vec in vectors:
        if len(vec) != n:
            raise ValueError("vector length mismatch")
        for i, value in enumerate(vec):
            acc[i] += float(value)
    inv = 1.0 / float(len(vectors))
    return [x * inv for x in acc]


def peer_cosine_scores(deltas: Sequence[Sequence[float]]) -> List[Optional[float]]:
    """Cosine of each delta to the mean of the other accepted deltas.

    Skipped (all ``None``) when fewer than 3 deltas are present.
    """
    n = len(deltas)
    if n < 3:
        return [None] * n
    scores: List[Optional[float]] = []
    for idx in range(n):
        others = [deltas[j] for j in range(n) if j != idx]
        scores.append(cosine_similarity(deltas[idx], mean_vector(others)))
    return scores


def duplicate_payload_indexes(payload_sha256s: Sequence[str]) -> List[int]:
    counts: Dict[str, int] = {}
    for digest in payload_sha256s:
        key = str(digest or "")
        counts[key] = counts.get(key, 0) + 1
    flagged = []
    for idx, digest in enumerate(payload_sha256s):
        key = str(digest or "")
        if key and counts.get(key, 0) > 1:
            flagged.append(idx)
    return flagged


def norm_outlier_indexes(norms: Sequence[float], ratio: Optional[float] = None) -> List[int]:
    values = [float(n) for n in norms]
    if not values:
        return []
    center = median(values)
    if center <= 0.0:
        return []
    threshold = float(norm_outlier_ratio() if ratio is None else ratio) * center
    return [idx for idx, value in enumerate(values) if value > threshold]


def leave_one_out_indexes(
    deltas: Sequence[Sequence[float]],
    *,
    theta: Sequence[float],
    momentum: Sequence[float],
    outer_lr: float,
    outer_momentum: float,
    eval_fn: Callable[[Sequence[float]], Optional[float]],
    outer_step_fn: Callable[..., Tuple[Sequence[float], Sequence[float]]],
    mean_fn: Callable[[Sequence[Sequence[float]]], Sequence[float]],
    margin: float,
) -> List[int]:
    """Flag worker i when removing it lowers exact loss by more than ``margin``."""
    n = len(deltas)
    if n < 2:
        return []
    try:
        full_mean = mean_fn(deltas)
        full_theta, _ = outer_step_fn(
            theta, full_mean, momentum, outer_lr=outer_lr, outer_momentum=outer_momentum
        )
        full_loss = eval_fn(full_theta)
    except (ValueError, TypeError, RuntimeError, ArithmeticError):
        return []
    if full_loss is None or not math.isfinite(float(full_loss)):
        return []
    flagged = []
    limit = float(margin)
    for idx in range(n):
        others = [deltas[j] for j in range(n) if j != idx]
        if not others:
            continue
        try:
            loo_mean = mean_fn(others)
            loo_theta, _ = outer_step_fn(
                theta, loo_mean, momentum, outer_lr=outer_lr, outer_momentum=outer_momentum
            )
            loo_loss = eval_fn(loo_theta)
        except (ValueError, TypeError, RuntimeError, ArithmeticError):
            continue
        if loo_loss is None or not math.isfinite(float(loo_loss)):
            continue
        if float(full_loss) - float(loo_loss) > limit:
            flagged.append(idx)
    return flagged


def _append_flag(flags: List[List[str]], indexes: Iterable[int], name: str) -> None:
    for idx in indexes:
        if name not in flags[idx]:
            flags[idx].append(name)


def verify_accepted_deltas(
    deltas: Sequence[Sequence[float]],
    *,
    norms: Sequence[float],
    payload_sha256s: Sequence[str],
    theta: Optional[Sequence[float]] = None,
    momentum: Optional[Sequence[float]] = None,
    outer_lr: Optional[float] = None,
    outer_momentum: Optional[float] = None,
    eval_fn: Optional[Callable[[Sequence[float]], Optional[float]]] = None,
    outer_step_fn: Optional[Callable[..., Tuple[Sequence[float], Sequence[float]]]] = None,
    mean_fn: Optional[Callable[[Sequence[Sequence[float]]], Sequence[float]]] = None,
    loo_margin: float = 0.0,
    cosine_threshold: Optional[float] = None,
    outlier_ratio: Optional[float] = None,
) -> List[Dict[str, Any]]:
    """Return per-delta peer cosine, flags, and OK/SUSPECT verdicts."""
    n = len(deltas)
    flags: List[List[str]] = [[] for _ in range(n)]
    scores = peer_cosine_scores(deltas)
    threshold = min_peer_cosine() if cosine_threshold is None else float(cosine_threshold)
    for idx, score in enumerate(scores):
        if score is not None and score < threshold:
            flags[idx].append(FLAG_PEER_COSINE)
    _append_flag(flags, norm_outlier_indexes(norms, ratio=outlier_ratio), FLAG_NORM_OUTLIER)
    _append_flag(flags, duplicate_payload_indexes(payload_sha256s), FLAG_DUPLICATE_PAYLOAD)
    can_loo = (
        eval_fn is not None
        and outer_step_fn is not None
        and mean_fn is not None
        and theta is not None
        and momentum is not None
        and outer_lr is not None
        and outer_momentum is not None
    )
    if can_loo:
        _append_flag(
            flags,
            leave_one_out_indexes(
                deltas,
                theta=theta,
                momentum=momentum,
                outer_lr=float(outer_lr),
                outer_momentum=float(outer_momentum),
                eval_fn=eval_fn,
                outer_step_fn=outer_step_fn,
                mean_fn=mean_fn,
                margin=float(loo_margin),
            ),
            FLAG_LEAVE_ONE_OUT,
        )
    results = []
    for idx in range(n):
        verdict = VERDICT_SUSPECT if flags[idx] else VERDICT_OK
        results.append({
            "peer_cosine": scores[idx],
            "verify_flags": list(flags[idx]),
            "verify_verdict": verdict,
        })
    return results


def select_aggregation_indexes(
    verdicts: Sequence[str],
    min_participants: int,
    mode: Optional[str] = None,
) -> Tuple[List[int], str]:
    """Choose which accepted deltas enter the mean.

    Shadow mode always keeps every accepted delta. Enforce mode drops
    ``SUSPECT`` deltas only when the remainder still meets
    ``min_participants``; otherwise every accepted delta is kept and the
    round is marked ``inconclusive``.
    """
    n = len(verdicts)
    all_idx = list(range(n))
    suspect = [idx for idx, verdict in enumerate(verdicts) if verdict == VERDICT_SUSPECT]
    active_mode = verify_mode() if mode is None else str(mode)
    if not suspect:
        return all_idx, VERDICT_OK
    if active_mode != "enforce":
        return all_idx, VERDICT_SUSPECT
    remaining = [idx for idx in all_idx if idx not in set(suspect)]
    if len(remaining) >= int(min_participants):
        return remaining, VERDICT_SUSPECT
    return all_idx, VERDICT_INCONCLUSIVE


def flags_reason(flags: Sequence[str]) -> str:
    return ",".join(str(flag) for flag in flags)


def dumps_flags(flags: Sequence[str]) -> str:
    return json.dumps(list(flags))


def loads_flags(raw: Any) -> Optional[List[str]]:
    if raw in (None, ""):
        return None
    if isinstance(raw, list):
        return [str(item) for item in raw]
    try:
        parsed = json.loads(raw)
    except (TypeError, ValueError, json.JSONDecodeError):
        return None
    if not isinstance(parsed, list):
        return None
    return [str(item) for item in parsed]


def finite_or_none(value: Any) -> Optional[float]:
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(number):
        return None
    return number
