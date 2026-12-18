#!/usr/bin/env python3
"""NVIDIA SOL-ExecBench evaluator for the kernelbench track.

Usage:
  python campaigns/kernelbench/solexec_eval.py solution.json
  python campaigns/kernelbench/solexec_eval.py kernel.py --problem rmsnorm_h4096 --mock

When ``sol-execbench`` is on PATH (or ``SOLEXEC_BIN`` is set) and ``--mock`` is
not set, this runs:

  sol-execbench <problem_dir> --solution <file> --json --config bench.json

with ``benchmark_reference: true`` and parses ``speedup_factor``. The campaign
speedup is the geometric mean across PASSED workloads. A trace that is not
PASSED, including REWARD_HACK, scores 0.

``--mock`` and ``--cpu-fallback`` never call the CLI. They execute a Python
``run()`` (value-returning or destination-passing) against ``definition.json``
in a local problem directory. CUDA/C++ sources need the official CLI.
``--trace-file`` parses a JSON/JSONL trace for tests and always sets
``hardware_verified`` false: a file can name any GPU, so it is not a measurement.

This tool does not download the HuggingFace dataset and does not submit to
the leaderboard. SOL Score is not computed here (that needs the B200 roofline);
``sol_score`` is echoed only when a trace already contains it.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from campaigns.kernelbench.problems import (  # noqa: E402
    SOLEXEC_COMMIT,
    SOLEXEC_REPO,
    missing_solexec_message,
    resolve_solexec_dir,
)
from campaigns.kernelbench.receipt import (  # noqa: E402
    aggregate_case_timings,
    build_receipt,
    emit_receipt,
    empty_timing,
    env_flag,
    env_int,
    foreign_git_commit,
    geomean,
    hardware_names_match,
    mean,
    median,
    probe_hardware,
    round_metric,
    sha256_file,
)
from campaigns.kernelbench.timing import (  # noqa: E402
    CpuTimer,
    clone_data,
    measure_pair,
    samples_are_positive,
)

PASS = "PASSED"
FAIL_STATUSES = {
    "INCORRECT_SHAPE",
    "INCORRECT_NUMERICAL",
    "INCORRECT_DTYPE",
    "RUNTIME_ERROR",
    "COMPILE_ERROR",
    "TIMEOUT",
    "REWARD_HACK",
    "INVALID_REFERENCE",
}


def _coerce_traces(obj: Any) -> List[dict]:
    if isinstance(obj, list):
        return [item for item in obj if isinstance(item, dict)]
    if isinstance(obj, dict):
        for key in ("traces", "results", "workloads"):
            value = obj.get(key)
            if isinstance(value, list):
                return [item for item in value if isinstance(item, dict)]
        return [obj]
    return []


def parse_trace_payload(text: str) -> List[dict]:
    """Accept a JSON document, JSONL, or a log stream with JSON values in it."""
    raw = (text or "").strip()
    if not raw:
        return []
    try:
        return _coerce_traces(json.loads(raw))
    except json.JSONDecodeError:
        pass
    lines = []
    line_ok = True
    for line in raw.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        try:
            lines.extend(_coerce_traces(json.loads(stripped)))
        except json.JSONDecodeError:
            line_ok = False
            break
    if line_ok and lines:
        return lines
    decoder = json.JSONDecoder()
    found: List[dict] = []
    index = 0
    while index < len(raw):
        if raw[index] not in "{[":
            index += 1
            continue
        try:
            obj, end = decoder.raw_decode(raw, index)
        except json.JSONDecodeError:
            index += 1
            continue
        found.extend(_coerce_traces(obj))
        index = end
    return found


def _evaluation(trace: dict) -> dict:
    evaluation = trace.get("evaluation")
    if isinstance(evaluation, dict):
        return evaluation
    return trace


def summarize_traces(traces: Sequence[dict]) -> dict:
    """Turn sol-execbench traces into a correctness flag and a geometric speedup."""
    if not traces:
        return {
            "correct": False,
            "speedup": 0.0,
            "error": "sol-execbench produced no traces",
            "trace_hardware": None,
            "sol_score": None,
            "timing": empty_timing(None, None),
            "cases": [],
        }
    cases = []
    speedups = []
    latencies = []
    ref_latencies = []
    sol_scores = []
    hardware = None
    failure = None
    for trace in traces:
        evaluation = _evaluation(trace)
        status = str(evaluation.get("status") or "")
        performance = evaluation.get("performance") or {}
        if not isinstance(performance, dict):
            performance = {}
        environment = evaluation.get("environment") or {}
        if isinstance(environment, dict) and environment.get("hardware") and hardware is None:
            hardware = str(environment["hardware"])
        factor = performance.get("speedup_factor")
        latency = performance.get("latency_ms")
        ref_latency = performance.get("reference_latency_ms")
        sol_score = performance.get("sol_score")
        row = {
            "spec": str((trace.get("workload") or {}).get("uuid") or trace.get("definition") or status),
            "status": status,
            "correct": status == PASS,
            "message": status if status != PASS else "",
            "reference_median_ms": ref_latency,
            "reference_mean_ms": ref_latency,
            "candidate_median_ms": latency,
            "candidate_mean_ms": latency,
            "speedup": factor,
            "warmup": None,
            "iterations": None,
        }
        cases.append(row)
        if status != PASS:
            failure = failure or f"trace status {status or 'missing'}"
            continue
        if factor is None:
            failure = failure or (
                "PASSED trace is missing performance.speedup_factor. "
                "Re-run sol-execbench with benchmark_reference true. "
                "This package does not invent a speedup."
            )
            row["correct"] = False
            continue
        try:
            factor_f = float(factor)
            latency_f = float(latency) if latency is not None else None
            ref_f = float(ref_latency) if ref_latency is not None else None
        except (TypeError, ValueError):
            failure = failure or "speedup_factor is not a number"
            row["correct"] = False
            continue
        if not math.isfinite(factor_f) or factor_f <= 0.0:
            failure = failure or "non-positive speedup_factor"
            row["correct"] = False
            continue
        speedups.append(factor_f)
        row["speedup"] = factor_f
        if latency_f is not None and math.isfinite(latency_f):
            latencies.append(latency_f)
        if ref_f is not None and math.isfinite(ref_f):
            ref_latencies.append(ref_f)
        if sol_score is not None:
            try:
                sol_f = float(sol_score)
            except (TypeError, ValueError):
                sol_f = float("nan")
            if math.isfinite(sol_f):
                sol_scores.append(sol_f)
    correct = failure is None and bool(speedups) and len(speedups) == len(traces)
    timing = empty_timing(None, None)
    speedup = 0.0
    if correct:
        speedup = geomean(speedups)
        if latencies:
            timing["median_ms"] = median(latencies)
            timing["mean_ms"] = mean(latencies)
            timing["candidate_median_ms"] = timing["median_ms"]
            timing["candidate_mean_ms"] = timing["mean_ms"]
        if ref_latencies:
            timing["reference_median_ms"] = median(ref_latencies)
            timing["reference_mean_ms"] = mean(ref_latencies)
    sol_out = geomean(sol_scores) if sol_scores else None
    return {
        "correct": correct,
        "speedup": speedup,
        "error": None if correct else failure,
        "trace_hardware": hardware,
        "sol_score": sol_out,
        "timing": timing,
        "cases": cases,
    }


def _load_module(path: Path, module_name: str):
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def _exec_run(source: str, filename: str):
    namespace: Dict[str, Any] = {"__name__": "scdo_solexec_reference"}
    exec(compile(source, filename, "exec"), namespace)  # noqa: S102 — local problem reference
    fn = namespace.get("run")
    if not callable(fn):
        raise RuntimeError(f"{filename} must define run()")
    return fn


def _materialize_solution(doc: dict, dest: Path) -> Tuple[Path, str, bool, List[str]]:
    spec = doc.get("spec") or {}
    entry = spec.get("entry_point") or ""
    if "::" not in entry:
        raise RuntimeError("solution spec.entry_point must look like kernel.py::run")
    rel, func = entry.split("::", 1)
    rel_path = Path(rel)
    if rel_path.is_absolute() or ".." in rel_path.parts:
        raise RuntimeError("solution source path must be relative")
    sources = doc.get("sources") or []
    if not isinstance(sources, list) or not sources:
        raise RuntimeError("solution sources[] is empty")
    for source in sources:
        source_path = Path(source.get("path") or "")
        if not source.get("path") or source_path.is_absolute() or ".." in source_path.parts:
            raise RuntimeError("each solution source path must be a relative file")
        target = dest / source_path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(source.get("content") or "", encoding="utf-8")
    languages = [str(item) for item in (spec.get("languages") or [])]
    dps = bool(spec.get("destination_passing_style", True))
    return dest / rel_path, func, dps, languages


def _python_languages(languages: Sequence[str]) -> bool:
    if not languages:
        return True
    blocked = {"cuda_cpp", "cutlass", "cudnn", "cublas"}
    return not any(lang in blocked for lang in languages)


def _consts_and_vars(definition: dict) -> Tuple[dict, List[str]]:
    consts = {}
    variables = []
    for name, axis in (definition.get("axes") or {}).items():
        if not isinstance(axis, dict):
            continue
        if axis.get("type") == "const":
            consts[name] = int(axis["value"])
        elif axis.get("type") == "var":
            variables.append(name)
    return consts, variables


def _resolve_shape(shape: Sequence[Any], axes: dict, consts: dict) -> List[int]:
    resolved = []
    for dim in shape:
        if isinstance(dim, int):
            resolved.append(dim)
        elif isinstance(dim, str) and dim in axes:
            resolved.append(int(axes[dim]))
        elif isinstance(dim, str) and dim in consts:
            resolved.append(int(consts[dim]))
        else:
            raise KeyError(f"unresolved axis {dim!r}")
    return resolved


def _lcg(seed: int, index: int) -> float:
    n = (1664525 * (int(seed) + int(index) + 1) + 1013904223) & 0xFFFFFFFF
    return 0.25 + (n % 1000) / 1000.0


def _fill_shape(shape: Sequence[int], values: Sequence[float]) -> Any:
    iterator = iter(values)

    def rec(dims: Sequence[int]) -> Any:
        if not dims:
            return next(iterator)
        return [rec(dims[1:]) for _ in range(dims[0])]

    return rec(tuple(shape))


def _zeros(shape: Sequence[int]) -> Any:
    count = 1
    for dim in shape:
        count *= dim
    return _fill_shape(shape, [0.0] * count)


def _load_workloads(problem_dir: Path, definition: dict) -> List[dict]:
    path = problem_dir / "workload.jsonl"
    consts, variables = _consts_and_vars(definition)
    if not path.is_file():
        axes = {name: 2 for name in variables}
        return [{"axes": axes, "rtol": 1e-4, "atol": 1e-4}]
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            item = json.loads(line)
            if isinstance(item, dict):
                rows.append(item)
    if not rows:
        raise RuntimeError(f"{path.name} is empty")
    for row in rows:
        row.setdefault("axes", {})
        for name, value in consts.items():
            row["axes"].setdefault(name, value)
    return rows


def _make_input(shape: Sequence[int], seed: int, salt: int) -> list:
    count = 1
    for dim in shape:
        count *= int(dim)
    values = [_lcg(seed + salt * 17, index) for index in range(count)]
    return _fill_shape(shape, values)


def _flatten(value: Any) -> List[float]:
    if hasattr(value, "detach") and hasattr(value, "float"):
        value = value.detach().float().cpu().reshape(-1).tolist()
    if isinstance(value, (list, tuple)):
        out: List[float] = []
        for item in value:
            out.extend(_flatten(item))
        return out
    if isinstance(value, (int, float)):
        return [float(value)]
    raise TypeError(f"cannot compare output type {type(value).__name__}")


def _close_enough(actual: Any, expected: Any, rtol: float, atol: float) -> Tuple[bool, str]:
    try:
        got = _flatten(actual)
        ref = _flatten(expected)
    except Exception as exc:
        return False, str(exc)
    if len(got) != len(ref):
        return False, f"length {len(got)} != {len(ref)}"
    for index, (left, right) in enumerate(zip(got, ref)):
        if not math.isfinite(left) or not math.isfinite(right):
            return False, f"non-finite value at {index}"
        if abs(left - right) > atol + rtol * abs(right):
            return False, f"mismatch at {index}: {left} != {right}"
    return True, ""


def _invoke(fn, inputs: Sequence[Any], output_shapes: Sequence[Sequence[int]], dps: bool):
    cloned = clone_data(list(inputs))
    if not dps:
        return fn(*cloned)
    outputs = [_zeros(shape) for shape in output_shapes]
    returned = fn(*cloned, *outputs)
    if returned is None:
        return outputs[0] if len(outputs) == 1 else outputs
    return returned


def _find_cli() -> Optional[List[str]]:
    explicit = os.environ.get("SOLEXEC_BIN")
    if explicit:
        path = Path(explicit)
        if not path.is_file():
            return None
        if path.suffix.lower() == ".py":
            return [sys.executable, str(path)]
        return [str(path)]
    found = shutil.which("sol-execbench")
    if found:
        return [found]
    return None


def _receipt(
    *,
    problem: str,
    content_hash: str,
    seed: int,
    correct: bool,
    speedup: float,
    timing_backend: str,
    gpu_name: Optional[str],
    error: Optional[str],
    cases: list,
    timing: dict,
    problem_dir: Optional[Path],
    probe: dict,
    trace_hardware: Optional[str] = None,
    trace_file: bool = False,
    sol_score: Optional[float] = None,
    definition: Optional[str] = None,
    cuda_available: Optional[bool] = None,
) -> dict:
    available = bool(probe.get("cuda_available") or probe.get("detected_gpu_name"))
    if cuda_available is not None:
        available = cuda_available
    return build_receipt(
        evaluator="solexec",
        problem=problem,
        upstream_repo=SOLEXEC_REPO,
        upstream_commit_pin=SOLEXEC_COMMIT,
        upstream_commit=foreign_git_commit(problem_dir, REPO_ROOT) if problem_dir else None,
        content_hash=content_hash,
        correct=correct,
        speedup=speedup,
        timing_backend=timing_backend,
        gpu_name=gpu_name,
        error=error,
        seed=seed,
        cases=cases,
        timing=timing,
        detected_gpu_name=probe.get("detected_gpu_name"),
        compute_cap=probe.get("compute_cap"),
        driver=probe.get("driver"),
        cuda=probe.get("cuda"),
        torch_version=probe.get("torch"),
        cuda_available=available,
        trace_file=trace_file,
        trace_hardware=trace_hardware,
        sol_score=sol_score,
        definition=definition,
    )


def receipt_from_traces(
    traces: Sequence[dict],
    *,
    problem: str,
    content_hash: str,
    seed: int,
    problem_dir: Optional[Path],
    timing_backend: str,
    trace_file: bool,
    warmup: Optional[int],
    iterations: Optional[int],
) -> dict:
    probe = probe_hardware()
    summary = summarize_traces(traces)
    timing = dict(summary["timing"])
    timing["warmup"] = warmup
    timing["iterations"] = iterations
    local_name = probe.get("gpu_name") or probe.get("detected_gpu_name")
    matched = (
        not trace_file
        and summary["correct"]
        and hardware_names_match(local_name, summary["trace_hardware"])
        and bool(probe.get("cuda_available") or probe.get("detected_gpu_name"))
    )
    gpu_name = local_name if matched else None
    cuda_available = matched
    return _receipt(
        problem=problem,
        content_hash=content_hash,
        seed=seed,
        correct=summary["correct"],
        speedup=summary["speedup"] if summary["correct"] else 0.0,
        timing_backend="sol-trace-file" if trace_file else timing_backend,
        gpu_name=gpu_name,
        error=summary["error"],
        cases=summary["cases"],
        timing=timing,
        problem_dir=problem_dir,
        probe=probe,
        trace_hardware=summary["trace_hardware"],
        trace_file=trace_file,
        sol_score=summary["sol_score"],
        cuda_available=cuda_available,
    )


def _run_cli(
    cli: List[str],
    problem_dir: Path,
    solution: Path,
    *,
    warmup: int,
    iterations: int,
    seed: int,
    timeout: int,
) -> Tuple[str, str, int]:
    config = {
        "warmup_runs": warmup,
        "iterations": iterations,
        "benchmark_reference": True,
        "seed": seed,
        "lock_clocks": False,
    }
    with tempfile.TemporaryDirectory(prefix="scdo-solexec-") as tmp:
        tmp_path = Path(tmp)
        config_path = tmp_path / "bench.json"
        trace_path = tmp_path / "traces.jsonl"
        config_path.write_text(json.dumps(config), encoding="utf-8")
        cmd = cli + [
            str(problem_dir),
            "--solution",
            str(solution),
            "--json",
            "--config",
            str(config_path),
            "-o",
            str(trace_path),
        ]
        cwd = os.environ.get("SOLEXEC_DIR") or None
        proc = subprocess.run(
            cmd,
            cwd=cwd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            check=False,
        )
        if trace_path.is_file() and trace_path.stat().st_size > 0:
            payload = trace_path.read_text(encoding="utf-8")
        else:
            payload = proc.stdout or ""
        return payload, (proc.stderr or "")[-2000:], proc.returncode


def _python_harness(
    solution: Path,
    problem_dir: Path,
    *,
    problem: str,
    content_hash: str,
    seed: int,
    warmup: int,
    iterations: int,
    backend: str,
) -> dict:
    probe = probe_hardware()
    definition_path = problem_dir / "definition.json"
    try:
        definition = json.loads(definition_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return _receipt(
            problem=problem,
            content_hash=content_hash,
            seed=seed,
            correct=False,
            speedup=0.0,
            timing_backend=backend,
            gpu_name=None,
            error=f"could not read definition.json: {exc}",
            cases=[],
            timing=empty_timing(warmup, iterations),
            problem_dir=problem_dir,
            probe=probe,
        )
    definition_name = str(definition.get("name") or problem)
    reference_src = definition.get("reference")
    if not isinstance(reference_src, str) or "def run" not in reference_src:
        return _receipt(
            problem=problem,
            content_hash=content_hash,
            seed=seed,
            correct=False,
            speedup=0.0,
            timing_backend=backend,
            gpu_name=None,
            error=(
                "definition.json has no inline Python reference. "
                "The CPU harness does not fetch dataset files. " + missing_solexec_message(problem)
            ),
            cases=[],
            timing=empty_timing(warmup, iterations),
            problem_dir=problem_dir,
            probe=probe,
            definition=definition_name,
        )
    candidate_src = ""
    if solution.suffix.lower() == ".py":
        candidate_src = solution.read_text(encoding="utf-8", errors="replace")
    if "import torch" in reference_src or "import torch" in candidate_src:
        try:
            import torch  # noqa: F401
        except Exception:
            return _receipt(
                problem=problem,
                content_hash=content_hash,
                seed=seed,
                correct=False,
                speedup=0.0,
                timing_backend=backend,
                gpu_name=None,
                error=(
                    "This problem imports torch, which is not installed. "
                    "The CPU harness will not invent timings. Use a CUDA machine with the "
                    "sol-execbench CLI for official rmsnorm evaluation."
                ),
                cases=[],
                timing=empty_timing(warmup, iterations),
                problem_dir=problem_dir,
                probe=probe,
                definition=definition_name,
            )

    dps = False
    languages: List[str] = []
    entry_name = "run"
    module_path = solution
    tmp_dir = None
    try:
        if solution.suffix.lower() == ".json":
            doc = json.loads(solution.read_text(encoding="utf-8"))
            tmp_dir = tempfile.TemporaryDirectory(prefix="scdo-sol-src-")
            module_path, entry_name, dps, languages = _materialize_solution(doc, Path(tmp_dir.name))
        elif solution.suffix.lower() in {".cu", ".cpp", ".cc", ".cxx", ".c"}:
            languages = ["cuda_cpp"]
        if not _python_languages(languages) or module_path.suffix.lower() != ".py":
            return _receipt(
                problem=problem,
                content_hash=content_hash,
                seed=seed,
                correct=False,
                speedup=0.0,
                timing_backend=backend,
                gpu_name=None,
                error=(
                    "CUDA/C++ solutions need the sol-execbench CLI on a machine with the "
                    "NVIDIA toolchain. --mock and the CPU fallback only execute Python run() "
                    "callables. No GPU timing was recorded."
                ),
                cases=[],
                timing=empty_timing(warmup, iterations),
                problem_dir=problem_dir,
                probe=probe,
                definition=definition_name,
            )
        try:
            reference_fn = _exec_run(reference_src, str(definition_path))
            module = _load_module(module_path.resolve(), f"scdo_sol_{uuid.uuid4().hex[:8]}")
            candidate_fn = getattr(module, entry_name, None)
            if not callable(candidate_fn):
                raise RuntimeError(f"candidate has no callable {entry_name}()")
            workloads = _load_workloads(problem_dir, definition)
        except Exception as exc:
            return _receipt(
                problem=problem,
                content_hash=content_hash,
                seed=seed,
                correct=False,
                speedup=0.0,
                timing_backend=backend,
                gpu_name=None,
                error=f"failed to load solution: {exc}",
                cases=[],
                timing=empty_timing(warmup, iterations),
                problem_dir=problem_dir,
                probe=probe,
                definition=definition_name,
            )

        consts, _variables = _consts_and_vars(definition)
        input_specs = list((definition.get("inputs") or {}).items())
        output_specs = list((definition.get("outputs") or {}).items())
        timer = CpuTimer(backend)
        timed_cases = []
        cases = []
        for index, workload in enumerate(workloads):
            axes = dict(workload.get("axes") or {})
            rtol = float(workload.get("rtol", 1e-4))
            atol = float(workload.get("atol", 1e-4))
            spec = ",".join(f"{key}={axes[key]}" for key in sorted(axes)) or f"workload-{index}"
            try:
                inputs = []
                input_shapes = []
                for salt, (name, spec_obj) in enumerate(input_specs):
                    shape = _resolve_shape(spec_obj.get("shape") or [], axes, consts)
                    input_shapes.append(shape)
                    inputs.append(_make_input(shape, seed + index * 1009, salt + 1))
                output_shapes = [
                    _resolve_shape(spec_obj.get("shape") or [], axes, consts)
                    for _name, spec_obj in output_specs
                ]
                expected = _invoke(reference_fn, inputs, output_shapes, dps=False)
                actual = _invoke(candidate_fn, inputs, output_shapes, dps=dps)
                ok, message = _close_enough(actual, expected, rtol, atol)
            except Exception as exc:
                ok, message = False, f"{type(exc).__name__}: {exc}"
            if not ok:
                cases.append({
                    "spec": spec,
                    "correct": False,
                    "message": message[:500],
                    "reference_median_ms": None,
                    "reference_mean_ms": None,
                    "candidate_median_ms": None,
                    "candidate_mean_ms": None,
                    "speedup": None,
                    "warmup": warmup,
                    "iterations": iterations,
                })
                return _receipt(
                    problem=problem,
                    content_hash=content_hash,
                    seed=seed,
                    correct=False,
                    speedup=0.0,
                    timing_backend=backend,
                    gpu_name=None,
                    error=f"correctness check failed for {spec}: {message[:500]}",
                    cases=cases,
                    timing=empty_timing(warmup, iterations),
                    problem_dir=problem_dir,
                    probe=probe,
                    definition=definition_name,
                )

            def reference_call(data, fn=reference_fn, shapes=output_shapes):
                return _invoke(fn, data, shapes, dps=False)

            def candidate_call(data, fn=candidate_fn, shapes=output_shapes, use_dps=dps):
                return _invoke(fn, data, shapes, dps=use_dps)

            try:
                ref_samples, cand_samples = measure_pair(
                    reference_call,
                    candidate_call,
                    inputs,
                    timer=timer,
                    warmup=warmup,
                    iterations=iterations,
                )
            except Exception as exc:
                return _receipt(
                    problem=problem,
                    content_hash=content_hash,
                    seed=seed,
                    correct=False,
                    speedup=0.0,
                    timing_backend=backend,
                    gpu_name=None,
                    error=f"timing failed for {spec}: {exc}",
                    cases=cases,
                    timing=empty_timing(warmup, iterations),
                    problem_dir=problem_dir,
                    probe=probe,
                    definition=definition_name,
                )
            if not samples_are_positive(ref_samples) or not samples_are_positive(cand_samples):
                return _receipt(
                    problem=problem,
                    content_hash=content_hash,
                    seed=seed,
                    correct=False,
                    speedup=0.0,
                    timing_backend=backend,
                    gpu_name=None,
                    error=f"non-positive latency for {spec}; refusing to invent a speedup",
                    cases=cases,
                    timing=empty_timing(warmup, iterations),
                    problem_dir=problem_dir,
                    probe=probe,
                    definition=definition_name,
                )
            ref_med = median(ref_samples)
            cand_med = median(cand_samples)
            row = {
                "spec": spec,
                "correct": True,
                "message": "",
                "reference_median_ms": round_metric(ref_med),
                "reference_mean_ms": round_metric(mean(ref_samples)),
                "candidate_median_ms": round_metric(cand_med),
                "candidate_mean_ms": round_metric(mean(cand_samples)),
                "speedup": round_metric(ref_med / cand_med),
                "warmup": warmup,
                "iterations": iterations,
            }
            timed_cases.append(row)
            cases.append(row)
        summary = aggregate_case_timings(timed_cases)
        timing = empty_timing(warmup, iterations)
        timing.update({
            "median_ms": summary["candidate_median_ms"],
            "mean_ms": summary["candidate_mean_ms"],
            "reference_median_ms": summary["reference_median_ms"],
            "reference_mean_ms": summary["reference_mean_ms"],
            "candidate_median_ms": summary["candidate_median_ms"],
            "candidate_mean_ms": summary["candidate_mean_ms"],
            "l2_cleared": None,
        })
        return _receipt(
            problem=problem,
            content_hash=content_hash,
            seed=seed,
            correct=True,
            speedup=summary["speedup"],
            timing_backend=backend,
            gpu_name=None,
            error=None,
            cases=cases,
            timing=timing,
            problem_dir=problem_dir,
            probe=probe,
            definition=definition_name,
        )
    finally:
        if tmp_dir is not None:
            tmp_dir.cleanup()


def evaluate(
    solution_path: str,
    *,
    problem: str = "rmsnorm_h4096",
    problem_dir: Optional[str] = None,
    repo_dir: Optional[str] = None,
    mock: bool = False,
    cpu_fallback: bool = False,
    trace_file: Optional[str] = None,
    warmup: int = 10,
    iterations: int = 50,
    seed: int = 42,
    timeout: int = 480,
) -> dict:
    probe = probe_hardware()
    path = Path(solution_path)
    content_hash = sha256_file(str(path)) if path.is_file() else ""
    found = resolve_solexec_dir(problem, problem_dir=problem_dir, repo_dir=repo_dir)

    def fail(message: str, backend: str = "cpu-mock" if mock else "cpu-fallback") -> dict:
        return _receipt(
            problem=problem,
            content_hash=content_hash,
            seed=seed,
            correct=False,
            speedup=0.0,
            timing_backend=backend,
            gpu_name=None,
            error=message,
            cases=[],
            timing=empty_timing(warmup, iterations),
            problem_dir=found,
            probe=probe,
        )

    if not path.is_file():
        return fail(f"candidate file not found: {solution_path}")

    if trace_file:
        trace_path = Path(trace_file)
        if not trace_path.is_file():
            return fail(f"trace file not found: {trace_file}", backend="sol-trace-file")
        traces = parse_trace_payload(trace_path.read_text(encoding="utf-8"))
        return receipt_from_traces(
            traces,
            problem=problem,
            content_hash=content_hash,
            seed=seed,
            problem_dir=found,
            timing_backend="sol-trace-file",
            trace_file=True,
            warmup=warmup,
            iterations=iterations,
        )

    if found is None and not mock and not cpu_fallback:
        cli = _find_cli()
        if cli is None:
            return fail(missing_solexec_message(problem))
    if found is None:
        return fail(missing_solexec_message(problem))

    if mock or cpu_fallback:
        backend = "cpu-mock" if mock else "cpu-fallback"
        return _python_harness(
            path,
            found,
            problem=problem,
            content_hash=content_hash,
            seed=seed,
            warmup=warmup,
            iterations=iterations,
            backend=backend,
        )

    cli = _find_cli()
    if cli is None:
        return _python_harness(
            path,
            found,
            problem=problem,
            content_hash=content_hash,
            seed=seed,
            warmup=warmup,
            iterations=iterations,
            backend="cpu-fallback",
        )
    try:
        payload, err, code = _run_cli(
            cli,
            found,
            path,
            warmup=warmup,
            iterations=iterations,
            seed=seed,
            timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        return fail(f"sol-execbench timed out after {timeout}s", backend="sol-execbench")
    except OSError as exc:
        return fail(f"failed to launch sol-execbench: {exc}", backend="sol-execbench")
    traces = parse_trace_payload(payload)
    if not traces:
        tail = err.strip() or payload[-500:]
        return fail(
            f"sol-execbench exit {code} produced no JSON traces. {tail}",
            backend="sol-execbench",
        )
    return receipt_from_traces(
        traces,
        problem=problem,
        content_hash=content_hash,
        seed=seed,
        problem_dir=found,
        timing_backend="sol-execbench",
        trace_file=False,
        warmup=warmup,
        iterations=iterations,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate a SOL-ExecBench solution. Does not submit to the leaderboard "
            "and does not download the HuggingFace dataset."
        )
    )
    parser.add_argument("solution", help="solution.json, a Python file with run(), or a CUDA source")
    parser.add_argument("--problem", default=None, help="Default rmsnorm_h4096 or SCDO_KB_PROBLEM")
    parser.add_argument("--problem-dir", default=None, help="Problem directory, else SOLEXEC_DIR")
    parser.add_argument("--mock", action="store_true", help="CPU Python harness, hardware_verified false")
    parser.add_argument(
        "--cpu-fallback",
        action="store_true",
        help="Force the local Python harness even if the CLI is installed",
    )
    parser.add_argument(
        "--trace-file",
        default=None,
        help="Parse a trace file instead of timing. Never sets hardware_verified.",
    )
    parser.add_argument("--warmup", type=int, default=None)
    parser.add_argument("--iters", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--timeout", type=int, default=None)
    return parser


def evaluate_from_args(argv: Optional[list] = None) -> dict:
    args = build_parser().parse_args(argv)
    problem = args.problem or os.environ.get("SCDO_KB_PROBLEM") or "rmsnorm_h4096"
    problem_dir = args.problem_dir or os.environ.get("SCDO_PROBLEM_DIR")
    repo_dir = os.environ.get("SOLEXEC_DIR")
    mock = bool(args.mock or env_flag("SCDO_KB_MOCK"))
    cpu_fallback = bool(args.cpu_fallback or env_flag("SCDO_KB_CPU_FALLBACK"))
    warmup = args.warmup if args.warmup is not None else env_int("SCDO_KB_WARMUP", 10)
    iterations = args.iters if args.iters is not None else env_int("SCDO_KB_ITERS", 50)
    seed = args.seed if args.seed is not None else env_int("SCDO_SEED", 42)
    timeout = args.timeout if args.timeout is not None else env_int("SCDO_KB_TIMEOUT", 480)
    return evaluate(
        args.solution,
        problem=problem,
        problem_dir=problem_dir,
        repo_dir=repo_dir,
        mock=mock,
        cpu_fallback=cpu_fallback,
        trace_file=args.trace_file or os.environ.get("SCDO_KB_TRACE_FILE"),
        warmup=warmup,
        iterations=iterations,
        seed=seed,
        timeout=timeout,
    )


def main(argv: Optional[list] = None) -> int:
    try:
        receipt = evaluate_from_args(argv)
    except Exception as exc:
        probe = probe_hardware()
        receipt = build_receipt(
            evaluator="solexec",
            problem=os.environ.get("SCDO_KB_PROBLEM") or "rmsnorm_h4096",
            upstream_repo=SOLEXEC_REPO,
            upstream_commit_pin=SOLEXEC_COMMIT,
            content_hash="",
            correct=False,
            speedup=0.0,
            timing_backend="cpu-mock" if env_flag("SCDO_KB_MOCK") else "cpu-fallback",
            gpu_name=None,
            error=f"evaluator crashed: {exc}",
            seed=env_int("SCDO_SEED", 42),
            timing=empty_timing(None, None),
            detected_gpu_name=probe.get("detected_gpu_name"),
            compute_cap=probe.get("compute_cap"),
            driver=probe.get("driver"),
            cuda=probe.get("cuda"),
            torch_version=probe.get("torch"),
            cuda_available=bool(probe.get("cuda_available")),
        )
    emit_receipt(receipt)
    if receipt.get("correct"):
        return 0
    if receipt.get("error") and "is not available locally" in receipt["error"]:
        return 2
    return 1


if __name__ == "__main__":
    sys.exit(main())
