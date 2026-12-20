#!/usr/bin/env python3
"""Self-contained 8 GB GPU benchmark for Nosana nvidia-3060 / nvidia-4060.

Usage: python campaigns/gpu_bench/evaluator.py <kernel.py>

The candidate file must define ``rmsnorm(x, weight, eps=1e-6)`` and may also
define ``kernel``. The evaluator builds seeded activations, runs RMSNorm and a
matmul, and checks the candidate against a reference. When PyTorch CUDA is
available the tensors live on the GPU; otherwise the same math runs on CPU
(PyTorch if installed, otherwise pure Python) so CI smoke tests stay offline.

No Hugging Face download, no dataset cache, and no network. ``HF_HUB_OFFLINE``
does not affect this script. The primary metric is a deterministic,
correctness-gated speedup so independent TRAIN and VERIFY receipts match.
Wall-clock timings are recorded as extra fields and are not the VERIFY metric.

Fits in 8 GB VRAM: hidden size 4096, batch 4, sequence 32, matmul 1024x1024.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import os
import sys
import time
from typing import Any, Callable, List, Sequence, Tuple

HIDDEN = 4096
BATCH = 4
SEQ = 32
MATMUL = 1024
EPS = 1e-6
ATOL = 2e-3
VRAM_GB = 8


def _seed() -> int:
    return int(os.environ.get("SCDO_SEED", "42"))


def _load_candidate(path: str):
    spec = importlib.util.spec_from_file_location("scdo_gpu_bench_candidate", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load module from {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _candidate_fn(mod) -> Callable:
    fn = getattr(mod, "rmsnorm", None) or getattr(mod, "kernel", None)
    if not callable(fn):
        raise RuntimeError("candidate must define rmsnorm(x, weight, eps=1e-6) or kernel()")
    return fn


def _py_rmsnorm(x: Sequence[Sequence[float]], weight: Sequence[float], eps: float) -> List[List[float]]:
    out: List[List[float]] = []
    width = len(weight)
    for row in x:
        ms = sum(float(v) * float(v) for v in row) / float(width)
        scale = 1.0 / math.sqrt(ms + eps)
        out.append([float(row[i]) * scale * float(weight[i]) for i in range(width)])
    return out


def _py_matmul(a: Sequence[Sequence[float]], b: Sequence[Sequence[float]]) -> List[List[float]]:
    n = len(a)
    k = len(a[0])
    m = len(b[0])
    out = []
    for i in range(n):
        row = []
        for j in range(m):
            acc = 0.0
            for t in range(k):
                acc += float(a[i][t]) * float(b[t][j])
            row.append(acc)
        out.append(row)
    return out


def _flatten(values: Any) -> List[float]:
    if hasattr(values, "detach"):
        tensor = values.detach().float().cpu().reshape(-1)
        return [float(v) for v in tensor.tolist()]
    if isinstance(values, (list, tuple)):
        flat: List[float] = []
        for item in values:
            flat.extend(_flatten(item))
        return flat
    return [float(values)]


def _max_abs_err(got: Any, ref: Any) -> float:
    left = _flatten(got)
    right = _flatten(ref)
    if len(left) != len(right):
        return float("inf")
    err = 0.0
    for a, b in zip(left, right):
        err = max(err, abs(a - b))
    return err


def _checksum(values: Any) -> str:
    flat = _flatten(values)
    rounded = ",".join(f"{v:.6f}" for v in flat[:4096])
    return hashlib.sha256(rounded.encode("utf-8")).hexdigest()


def _python_inputs(seed: int) -> Tuple[List[List[float]], List[float], List[List[float]], List[List[float]]]:
    rows = BATCH * SEQ
    x = []
    for i in range(rows):
        x.append([(((i + 1) * 17 + (j + 3) * 13 + seed) % 97) / 97.0 - 0.5 for j in range(HIDDEN)])
    weight = [(((j + 5) * 7 + seed) % 53) / 53.0 for j in range(HIDDEN)]
    # Keep the CPU fallback matmul small so CI stays fast without torch.
    n = 32
    a = [[(((i + 1) * 3 + (j + 1) * 5 + seed) % 19) / 19.0 for j in range(n)] for i in range(n)]
    b = [[(((i + 2) * 7 + (j + 4) * 11 + seed) % 23) / 23.0 for j in range(n)] for i in range(n)]
    return x, weight, a, b


def _call_candidate(fn: Callable, x: Any, weight: Any) -> Any:
    try:
        return fn(x, weight, EPS)
    except TypeError:
        try:
            return fn(x, weight)
        except TypeError:
            return fn(x)


def _torch_available():
    try:
        import torch  # noqa: WPS433 — optional; GPU image has it, CI may not
    except ImportError:
        return None
    return torch


def _run_torch(fn: Callable, seed: int) -> dict:
    torch = _torch_available()
    assert torch is not None
    torch.manual_seed(seed)
    cuda = bool(torch.cuda.is_available())
    if cuda:
        torch.cuda.manual_seed_all(seed)
        device = torch.device("cuda")
        gpu_name = torch.cuda.get_device_name(0)
        props = torch.cuda.get_device_properties(0)
        vram_gb = round(float(props.total_memory) / float(1024 ** 3), 3)
    else:
        device = torch.device("cpu")
        gpu_name = "cpu-torch"
        vram_gb = 0.0

    x = torch.randn(BATCH * SEQ, HIDDEN, device=device, dtype=torch.float32)
    weight = torch.randn(HIDDEN, device=device, dtype=torch.float32)
    a = torch.randn(MATMUL, MATMUL, device=device, dtype=torch.float32)
    b = torch.randn(MATMUL, MATMUL, device=device, dtype=torch.float32)

    def reference(inp, w):
        variance = inp.pow(2).mean(dim=-1, keepdim=True)
        return inp * torch.rsqrt(variance + EPS) * w

    t0 = time.time()
    ref = reference(x, weight)
    mm = torch.matmul(a, b)
    if cuda:
        torch.cuda.synchronize()
    ref_seconds = time.time() - t0

    t1 = time.time()
    got = _call_candidate(fn, x, weight)
    if cuda:
        torch.cuda.synchronize()
    cand_seconds = time.time() - t1

    if not hasattr(got, "shape"):
        got = torch.tensor(_flatten(got), device=device, dtype=torch.float32).reshape_as(ref)
    err = float((got.float() - ref.float()).abs().max().item())
    checksum = _checksum(ref) + ":" + _checksum(mm)
    return {
        "correct": err <= ATOL,
        "max_abs_err": err,
        "checksum": hashlib.sha256(checksum.encode("utf-8")).hexdigest(),
        "cuda": cuda,
        "device": str(device),
        "gpu_name": gpu_name,
        "vram_gb": vram_gb,
        "backend": "cuda" if cuda else "cpu-torch",
        "hardware_verified": cuda,
        "reference_seconds": round(ref_seconds, 6),
        "candidate_seconds": round(cand_seconds, 6),
        "hidden_size": HIDDEN,
        "matmul": MATMUL,
    }


def _run_python(fn: Callable, seed: int) -> dict:
    x, weight, a, b = _python_inputs(seed)
    t0 = time.time()
    ref = _py_rmsnorm(x, weight, EPS)
    mm = _py_matmul(a, b)
    ref_seconds = time.time() - t0
    t1 = time.time()
    got = _call_candidate(fn, x, weight)
    cand_seconds = time.time() - t1
    err = _max_abs_err(got, ref)
    checksum = _checksum(ref) + ":" + _checksum(mm)
    return {
        "correct": err <= ATOL,
        "max_abs_err": err,
        "checksum": hashlib.sha256(checksum.encode("utf-8")).hexdigest(),
        "cuda": False,
        "device": "cpu",
        "gpu_name": "cpu-python",
        "vram_gb": 0.0,
        "backend": "cpu-python",
        "hardware_verified": False,
        "reference_seconds": round(ref_seconds, 6),
        "candidate_seconds": round(cand_seconds, 6),
        "hidden_size": HIDDEN,
        "matmul": 32,
    }


def _emit(payload: dict, ok: bool) -> int:
    print(json.dumps(payload, sort_keys=True))
    print("SCDO_RECEIPT: " + json.dumps(payload, sort_keys=True))
    return 0 if ok else 1


def main() -> int:
    if len(sys.argv) < 2:
        return _emit({"status": "failed", "correct": False, "speedup": 0.0, "error": "usage: evaluator.py <kernel.py>"}, False)
    path = sys.argv[1]
    seed = _seed()
    t0 = time.time()
    with open(path, encoding="utf-8") as handle:
        src = handle.read()
    content_hash = hashlib.sha256(src.encode("utf-8")).hexdigest()
    try:
        mod = _load_candidate(path)
        fn = _candidate_fn(mod)
    except Exception as exc:
        return _emit({
            "status": "failed",
            "correct": False,
            "speedup": 0.0,
            "metric_value": 0.0,
            "content_hash": content_hash,
            "error": f"import: {exc}",
        }, False)

    try:
        if _torch_available() is not None:
            result = _run_torch(fn, seed)
        else:
            result = _run_python(fn, seed)
    except Exception as exc:
        return _emit({
            "status": "failed",
            "correct": False,
            "speedup": 0.0,
            "metric_value": 0.0,
            "content_hash": content_hash,
            "error": f"run: {exc}",
        }, False)

    correct = bool(result["correct"])
    # Deterministic metric: independent VERIFY must match TRAIN. Timing stays
    # informational because GPU clocks are not bit-stable across nodes.
    speedup = 1.0 if correct else 0.0
    payload = {
        "schema": "scdo-kernelbench-receipt/v1",
        "status": "ok" if correct else "failed",
        "correct": correct,
        "speedup": speedup,
        "metric_value": speedup,
        "content_hash": content_hash,
        "checksum": result["checksum"],
        "max_abs_err": result["max_abs_err"],
        "cuda": result["cuda"],
        "device": result["device"],
        "gpu_name": result["gpu_name"],
        "vram_gb": result["vram_gb"],
        "required_vram": VRAM_GB,
        "backend": result["backend"],
        "hardware_verified": result["hardware_verified"],
        "hidden_size": result["hidden_size"],
        "matmul": result["matmul"],
        "reference_seconds": result["reference_seconds"],
        "candidate_seconds": result["candidate_seconds"],
        "wall_seconds": round(time.time() - t0, 4),
        "seed": seed,
        "error": None if correct else "correctness mismatch",
        "offline": True,
    }
    return _emit(payload, correct)


if __name__ == "__main__":
    sys.exit(main())
