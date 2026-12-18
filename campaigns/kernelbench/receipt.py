"""Deterministic kernelbench receipt builder.

hardware_verified is true only when this process timed a kernel with CUDA
events, or a local sol-execbench run reported a GPU name that matches the
device visible on this machine. Mock, CPU fallback, and caller-supplied trace
files never set the flag, and they never copy a trace's GPU name into gpu_name.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
from typing import Any, Dict, Iterable, List, Optional

SCHEMA = "scdo-kernelbench-receipt/v1"

SENTINEL_GPU_NAMES = {
    "cpu-mock",
    "cpu-fallback",
    "sol-execbench-unverified",
    "sol-trace-file",
    "unavailable",
}

REQUIRED_RECEIPT_KEYS = (
    "schema",
    "status",
    "correct",
    "speedup",
    "metric_value",
    "score",
    "score_kind",
    "sol_score",
    "content_hash",
    "candidate_sha256",
    "problem",
    "upstream_repo",
    "upstream_commit",
    "upstream_commit_pin",
    "gpu_name",
    "detected_gpu_name",
    "compute_cap",
    "driver",
    "cuda",
    "torch",
    "hardware_verified",
    "timing_backend",
    "timing",
    "cases",
    "trace_hardware",
    "error",
    "seed",
    "evaluator",
)

REQUIRED_TIMING_KEYS = (
    "warmup",
    "iterations",
    "unit",
    "median_ms",
    "mean_ms",
    "reference_median_ms",
    "reference_mean_ms",
    "candidate_median_ms",
    "candidate_mean_ms",
    "l2_cleared",
)

_PROBE: Optional[Dict[str, Any]] = None


def sha256_file(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def env_flag(name: str) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return False
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return default
    return int(raw)


def median(values: Iterable[float]) -> float:
    xs = sorted(float(v) for v in values)
    if not xs:
        raise ValueError("median of empty sequence")
    mid = len(xs) // 2
    if len(xs) % 2:
        return xs[mid]
    return 0.5 * (xs[mid - 1] + xs[mid])


def mean(values: Iterable[float]) -> float:
    xs = [float(v) for v in values]
    if not xs:
        raise ValueError("mean of empty sequence")
    return sum(xs) / len(xs)


def geomean(values: Iterable[float]) -> float:
    xs = [float(v) for v in values]
    if not xs or any(v <= 0.0 or not math.isfinite(v) for v in xs):
        raise ValueError("geometric mean needs positive finite values")
    return math.exp(sum(math.log(v) for v in xs) / len(xs))


def round_metric(value: Optional[float], ndigits: int = 6) -> Optional[float]:
    if value is None:
        return None
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("non-finite metric")
    return round(number, ndigits)


def core_gpu_token(name: str) -> str:
    text = "".join(ch for ch in (name or "").lower() if ch.isalnum())
    for prefix in ("nvidiageforce", "nvidia", "geforce"):
        if text.startswith(prefix):
            text = text[len(prefix):]
            break
    return text


def hardware_names_match(local: Optional[str], reported: Optional[str]) -> bool:
    """True when two GPU name strings refer to the same device family."""
    left = core_gpu_token(local or "")
    right = core_gpu_token(reported or "")
    if not left or not right:
        return False
    return left == right or left in right or right in left


def empty_timing(warmup: Optional[int], iterations: Optional[int]) -> Dict[str, Any]:
    return {
        "warmup": warmup,
        "iterations": iterations,
        "unit": "ms",
        "median_ms": None,
        "mean_ms": None,
        "reference_median_ms": None,
        "reference_mean_ms": None,
        "candidate_median_ms": None,
        "candidate_mean_ms": None,
        "l2_cleared": None,
    }


def aggregate_case_timings(cases: List[dict]) -> Dict[str, Optional[float]]:
    """Geometric mean across per-case medians, means, and speedups."""
    ok = [
        case for case in cases
        if case.get("correct") and case.get("speedup") and case.get("candidate_median_ms")
    ]
    if not ok:
        raise ValueError("no timed cases")
    return {
        "reference_median_ms": geomean(case["reference_median_ms"] for case in ok),
        "reference_mean_ms": geomean(case["reference_mean_ms"] for case in ok),
        "candidate_median_ms": geomean(case["candidate_median_ms"] for case in ok),
        "candidate_mean_ms": geomean(case["candidate_mean_ms"] for case in ok),
        "speedup": geomean(case["speedup"] for case in ok),
    }


def _run_text(cmd: List[str], timeout: float = 3.0) -> str:
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return ""
    return proc.stdout or ""


def probe_hardware(refresh: bool = False) -> Dict[str, Any]:
    """Read local GPU identity. Missing tools yield nulls, never a guessed GPU."""
    global _PROBE
    if _PROBE is not None and not refresh:
        return dict(_PROBE)
    info: Dict[str, Any] = {
        "gpu_name": None,
        "detected_gpu_name": None,
        "compute_cap": None,
        "driver": None,
        "cuda": None,
        "torch": None,
        "cuda_available": False,
    }
    if shutil.which("nvidia-smi"):
        csv_out = _run_text(
            ["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"]
        )
        line = next((ln.strip() for ln in csv_out.splitlines() if ln.strip()), "")
        if line and "failed" not in line.lower():
            parts = [part.strip() for part in line.split(",")]
            if parts and parts[0]:
                info["detected_gpu_name"] = parts[0]
            if len(parts) > 1 and parts[1]:
                info["driver"] = parts[1]
        banner = _run_text(["nvidia-smi"])
        match = re.search(r"CUDA Version:\s*([0-9.]+)", banner)
        if match:
            info["cuda"] = match.group(1)
    try:
        import torch
    except Exception:
        torch = None
    if torch is not None:
        info["torch"] = getattr(torch, "__version__", None)
        cuda_ok = False
        try:
            cuda_ok = bool(torch.cuda.is_available())
        except Exception:
            cuda_ok = False
        info["cuda_available"] = cuda_ok
        if cuda_ok:
            try:
                info["gpu_name"] = torch.cuda.get_device_name(0)
            except Exception:
                info["gpu_name"] = None
            try:
                major, minor = torch.cuda.get_device_capability(0)
                info["compute_cap"] = f"sm_{major}{minor}"
            except Exception:
                pass
            cuda_ver = getattr(getattr(torch, "version", None), "cuda", None)
            if cuda_ver:
                info["cuda"] = str(cuda_ver)
        if info["gpu_name"] is None:
            info["gpu_name"] = info["detected_gpu_name"]
    elif info["detected_gpu_name"]:
        info["gpu_name"] = info["detected_gpu_name"]
    _PROBE = dict(info)
    return dict(info)


def foreign_git_commit(start: Optional[os.PathLike], repo_root: os.PathLike) -> Optional[str]:
    """HEAD of a checkout that is not this repository. Fixtures return None."""
    if not start:
        return None
    try:
        top = subprocess.run(
            ["git", "-C", str(start), "rev-parse", "--show-toplevel"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=3,
            check=False,
        )
        if top.returncode != 0:
            return None
        toplevel = os.path.realpath(top.stdout.strip())
        if toplevel == os.path.realpath(str(repo_root)):
            return None
        head = subprocess.run(
            ["git", "-C", toplevel, "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=3,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if head.returncode != 0:
        return None
    commit = head.stdout.strip()
    if len(commit) < 7:
        return None
    return commit


def build_receipt(
    *,
    evaluator: str,
    problem: str,
    upstream_repo: str,
    upstream_commit_pin: str,
    content_hash: str,
    correct: bool,
    speedup: float,
    timing_backend: str,
    gpu_name: Optional[str],
    error: Optional[str] = None,
    seed: Optional[int] = None,
    cases: Optional[List[dict]] = None,
    timing: Optional[dict] = None,
    upstream_commit: Optional[str] = None,
    detected_gpu_name: Optional[str] = None,
    compute_cap: Optional[str] = None,
    driver: Optional[str] = None,
    cuda: Optional[str] = None,
    torch_version: Optional[str] = None,
    cuda_available: bool = False,
    trace_file: bool = False,
    trace_hardware: Optional[str] = None,
    sol_score: Optional[float] = None,
    definition: Optional[str] = None,
) -> Dict[str, Any]:
    """Assemble a receipt and force mock/CPU paths to stay unverified."""
    if timing_backend == "cpu-mock":
        gpu_name = "cpu-mock"
    elif timing_backend == "cpu-fallback":
        gpu_name = "cpu-fallback"
    elif timing_backend == "sol-trace-file" or trace_file:
        timing_backend = "sol-trace-file"
        gpu_name = "sol-trace-file"
    elif timing_backend == "sol-execbench" and not cuda_available:
        gpu_name = "sol-execbench-unverified"

    verified = False
    if (
        correct
        and timing_backend == "cuda-events"
        and cuda_available
        and gpu_name
        and gpu_name not in SENTINEL_GPU_NAMES
    ):
        verified = True
    elif (
        correct
        and timing_backend == "sol-execbench"
        and not trace_file
        and cuda_available
        and gpu_name
        and gpu_name not in SENTINEL_GPU_NAMES
        and hardware_names_match(gpu_name, trace_hardware)
    ):
        verified = True

    if not correct:
        speedup_out = 0.0
        verified = False
    else:
        try:
            speedup_out = round_metric(speedup)
        except ValueError:
            speedup_out = 0.0
            correct = False
            verified = False
            error = error or "refusing to emit a non-finite speedup"
        if speedup_out is None or speedup_out <= 0.0:
            speedup_out = 0.0
            correct = False
            verified = False
            error = error or "refusing to emit a non-positive speedup"

    timing_out = dict(timing or empty_timing(None, None))
    for key in REQUIRED_TIMING_KEYS:
        timing_out.setdefault(key, None)
    for key in (
        "median_ms",
        "mean_ms",
        "reference_median_ms",
        "reference_mean_ms",
        "candidate_median_ms",
        "candidate_mean_ms",
    ):
        if timing_out.get(key) is not None:
            try:
                timing_out[key] = round_metric(timing_out[key])
            except ValueError:
                timing_out[key] = None
                correct = False
                verified = False
                speedup_out = 0.0
                error = error or "non-finite latency in timing summary"

    sol_out = None
    if sol_score is not None:
        try:
            sol_out = round_metric(sol_score)
        except ValueError:
            sol_out = None

    receipt: Dict[str, Any] = {
        "schema": SCHEMA,
        "status": "ok" if correct else "failed",
        "correct": bool(correct),
        "speedup": speedup_out,
        "metric_value": speedup_out,
        "score": speedup_out,
        "score_kind": "speedup",
        "sol_score": sol_out,
        "content_hash": content_hash,
        "candidate_sha256": content_hash,
        "problem": problem,
        "definition": definition,
        "upstream_repo": upstream_repo,
        "upstream_commit": upstream_commit,
        "upstream_commit_pin": upstream_commit_pin,
        "gpu_name": gpu_name,
        "detected_gpu_name": detected_gpu_name,
        "compute_cap": compute_cap,
        "driver": driver,
        "cuda": cuda,
        "torch": torch_version,
        "hardware_verified": bool(verified),
        "timing_backend": timing_backend,
        "timing": timing_out,
        "cases": cases or [],
        "trace_hardware": trace_hardware,
        "error": error,
        "seed": seed,
        "evaluator": evaluator,
    }
    return receipt


def emit_receipt(receipt: Dict[str, Any]) -> None:
    line = json.dumps(receipt, sort_keys=True, allow_nan=False)
    print(line, flush=True)
    print("SCDO_RECEIPT: " + line, flush=True)
    if receipt.get("error"):
        print(receipt["error"], file=sys.stderr, flush=True)
