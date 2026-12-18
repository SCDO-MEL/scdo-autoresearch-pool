#!/usr/bin/env python3
"""GPU MODE pmpp_v3 evaluator for the kernelbench track.

Usage:
  python campaigns/kernelbench/gpumode_eval.py submission.py
  python campaigns/kernelbench/gpumode_eval.py submission.py --problem vectoradd_v3 --mock

The worker adapter invokes this as ``python <evaluator> <submission.py>`` and
reads the last ``SCDO_RECEIPT:`` line. Select the problem with ``--problem``,
``SCDO_KB_PROBLEM``, or ``track_config.problem``. Point at a local clone with
``--problem-dir``, ``SCDO_PROBLEM_DIR``, or ``GPUMODE_REPO_DIR``.

``--mock`` (or ``SCDO_KB_MOCK=1``) times the candidate on the CPU and sets
``hardware_verified`` false. It refuses CUDA tensors instead of relabeling GPU
work as CPU time. Real CUDA event timing runs only when generate_input returns
CUDA tensors and this process can see a CUDA device.
"""
from __future__ import annotations

import argparse
import importlib.util
import os
import sys
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator, Optional

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from campaigns.kernelbench.problems import (  # noqa: E402
    GPUMODE_COMMIT,
    GPUMODE_REPO,
    canonical_pmpp_problem,
    missing_gpumode_message,
    parse_task_cases,
    resolve_gpumode_dir,
)
from campaigns.kernelbench.receipt import (  # noqa: E402
    aggregate_case_timings,
    build_receipt,
    emit_receipt,
    empty_timing,
    env_flag,
    env_int,
    foreign_git_commit,
    mean,
    median,
    probe_hardware,
    round_metric,
    sha256_file,
)
from campaigns.kernelbench.timing import (  # noqa: E402
    CpuTimer,
    CudaEventTimer,
    clone_data,
    data_on_cuda,
    measure_pair,
    samples_are_positive,
)


def _load_module(path: Path, module_name: str):
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


@contextmanager
def _problem_import_path(problem_dir: Path) -> Iterator[None]:
    problem_dir = problem_dir.resolve()
    parent = problem_dir.parent
    inserted = []
    for entry in (str(problem_dir), str(parent)):
        if entry not in sys.path:
            sys.path.insert(0, entry)
            inserted.append(entry)
    saved = {}
    for name in ("utils", "task", "reference", "submission"):
        if name in sys.modules:
            saved[name] = sys.modules.pop(name)
    try:
        yield
    finally:
        for name in ("utils", "task", "reference", "submission"):
            sys.modules.pop(name, None)
        sys.modules.update(saved)
        for entry in inserted:
            try:
                sys.path.remove(entry)
            except ValueError:
                pass


def _interpret_check(result: Any) -> tuple:
    if isinstance(result, tuple):
        ok = bool(result[0])
        message = str(result[1]) if len(result) > 1 and result[1] else ""
        return ok, message
    return bool(result), ""


def _case_spec(case: dict) -> str:
    parts = []
    for key in sorted(case):
        parts.append(f"{key}={case[key]}")
    return ";".join(parts)


def _base_receipt(
    *,
    problem: str,
    content_hash: str,
    seed: int,
    correct: bool,
    speedup: float,
    timing_backend: str,
    gpu_name: Optional[str],
    error: Optional[str],
    cases: Optional[list],
    timing: Optional[dict],
    problem_dir: Optional[Path],
    probe: dict,
    definition: Optional[str] = None,
) -> dict:
    return build_receipt(
        evaluator="gpumode",
        problem=problem,
        upstream_repo=GPUMODE_REPO,
        upstream_commit_pin=GPUMODE_COMMIT,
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
        cuda_available=bool(probe.get("cuda_available")),
        definition=definition or (problem_dir.name if problem_dir else None),
    )


def evaluate(
    submission_path: str,
    *,
    problem: str = "grayscale_v3",
    problem_dir: Optional[str] = None,
    repo_dir: Optional[str] = None,
    mock: bool = False,
    warmup: int = 10,
    iterations: int = 20,
    max_benchmarks: Optional[int] = None,
    seed: int = 42,
) -> dict:
    problem = canonical_pmpp_problem(problem)
    probe = probe_hardware()
    path = Path(submission_path)
    content_hash = sha256_file(str(path)) if path.is_file() else ""
    found = resolve_gpumode_dir(problem, problem_dir=problem_dir, repo_dir=repo_dir)

    def fail(message: str, backend: str = "cpu-mock" if mock else "cpu-fallback") -> dict:
        return _base_receipt(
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
        return fail(f"candidate file not found: {submission_path}")
    if found is None:
        return fail(missing_gpumode_message(problem))
    if warmup < 0 or iterations < 1:
        return fail("warmup must be >= 0 and iterations must be >= 1")

    try:
        task = parse_task_cases((found / "task.yml").read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return fail(f"could not read task.yml in {found.name}: {exc}")
    tests = task["tests"]
    benchmarks = list(task["benchmarks"] or task["tests"])
    if max_benchmarks is not None:
        benchmarks = benchmarks[: max(0, max_benchmarks)]
    if not tests and not benchmarks:
        return fail(f"{found.name}/task.yml has no tests or benchmarks")

    try:
        with _problem_import_path(found):
            reference = _load_module(found / "reference.py", "reference")
            submission = _load_module(path.resolve(), f"scdo_kb_submission_{uuid.uuid4().hex[:8]}")
            generate_input = reference.generate_input
            check_implementation = reference.check_implementation
            ref_kernel = reference.ref_kernel
            custom_kernel = submission.custom_kernel
    except Exception as exc:
        return fail(f"failed to load reference or submission: {exc}")

    for label, fn in (
        ("generate_input", generate_input),
        ("check_implementation", check_implementation),
        ("ref_kernel", ref_kernel),
        ("custom_kernel", custom_kernel),
    ):
        if not callable(fn):
            return fail(f"{label} is not callable")

    try:
        sample = generate_input(**tests[0] if tests else benchmarks[0])
    except Exception as exc:
        text = str(exc)
        if "cuda" in text.lower():
            return fail(
                "This problem's generate_input allocates CUDA tensors and this process "
                "cannot time them. Run on an NVIDIA GPU without --mock "
                f"(RTX 3060 sm_86 is supported by the problem scripts). {text}"
            )
        return fail(f"generate_input failed: {text}")

    on_cuda = data_on_cuda(sample)
    if mock and on_cuda:
        return fail(
            "Refusing --mock for CUDA tensors. Omit --mock to record CUDA events. "
            "Mock mode does not relabel GPU work as CPU time.",
            backend="cpu-mock",
        )
    if on_cuda and not probe.get("cuda_available"):
        return fail(
            "Inputs are on CUDA but torch.cuda.is_available() is false. "
            "Refusing to invent a CPU speedup for a GPU problem."
        )

    if on_cuda:
        try:
            import torch
            timer = CudaEventTimer(torch)
            backend = "cuda-events"
            gpu_name = probe.get("gpu_name")
        except Exception as exc:
            return fail(f"CUDA event timer failed to start: {exc}")
    else:
        backend = "cpu-mock" if mock else "cpu-fallback"
        timer = CpuTimer(backend)
        gpu_name = None

    cases = []
    for case in list(tests) + list(benchmarks):
        spec = _case_spec(case)
        try:
            data = generate_input(**case)
            output = custom_kernel(clone_data(data))
            ok, message = _interpret_check(check_implementation(clone_data(data), output))
        except Exception as exc:
            ok, message = False, f"{type(exc).__name__}: {exc}"
        cases.append({
            "spec": spec,
            "phase": "check",
            "correct": bool(ok),
            "message": message[:500],
            "reference_median_ms": None,
            "reference_mean_ms": None,
            "candidate_median_ms": None,
            "candidate_mean_ms": None,
            "speedup": None,
            "warmup": warmup,
            "iterations": iterations,
        })
        if not ok:
            return _base_receipt(
                problem=problem,
                content_hash=content_hash,
                seed=seed,
                correct=False,
                speedup=0.0,
                timing_backend=backend,
                gpu_name=gpu_name,
                error=f"correctness check failed for {spec}: {message[:500]}",
                cases=cases,
                timing=empty_timing(warmup, iterations),
                problem_dir=found,
                probe=probe,
            )

    timed_cases = []
    for case in benchmarks:
        spec = _case_spec(case)
        try:
            data = generate_input(**case)
            ref_samples, cand_samples = measure_pair(
                ref_kernel,
                custom_kernel,
                data,
                timer=timer,
                warmup=warmup,
                iterations=iterations,
            )
        except Exception as exc:
            return _base_receipt(
                problem=problem,
                content_hash=content_hash,
                seed=seed,
                correct=False,
                speedup=0.0,
                timing_backend=backend,
                gpu_name=gpu_name,
                error=f"timing failed for {spec}: {exc}",
                cases=cases,
                timing=empty_timing(warmup, iterations),
                problem_dir=found,
                probe=probe,
            )
        if not samples_are_positive(ref_samples) or not samples_are_positive(cand_samples):
            return _base_receipt(
                problem=problem,
                content_hash=content_hash,
                seed=seed,
                correct=False,
                speedup=0.0,
                timing_backend=backend,
                gpu_name=gpu_name,
                error=(
                    f"non-positive latency for {spec}; refusing to invent a speedup "
                    f"(reference={ref_samples}, candidate={cand_samples})"
                ),
                cases=cases,
                timing=empty_timing(warmup, iterations),
                problem_dir=found,
                probe=probe,
            )
        ref_med = median(ref_samples)
        ref_avg = mean(ref_samples)
        cand_med = median(cand_samples)
        cand_avg = mean(cand_samples)
        ratio = ref_med / cand_med
        row = {
            "spec": spec,
            "phase": "benchmark",
            "correct": True,
            "message": "",
            "reference_median_ms": round_metric(ref_med),
            "reference_mean_ms": round_metric(ref_avg),
            "candidate_median_ms": round_metric(cand_med),
            "candidate_mean_ms": round_metric(cand_avg),
            "speedup": round_metric(ratio),
            "warmup": warmup,
            "iterations": iterations,
        }
        timed_cases.append(row)
        cases.append(row)

    try:
        summary = aggregate_case_timings(timed_cases)
    except ValueError as exc:
        return fail(str(exc), backend=backend)

    timing = empty_timing(warmup, iterations)
    timing.update({
        "median_ms": summary["candidate_median_ms"],
        "mean_ms": summary["candidate_mean_ms"],
        "reference_median_ms": summary["reference_median_ms"],
        "reference_mean_ms": summary["reference_mean_ms"],
        "candidate_median_ms": summary["candidate_median_ms"],
        "candidate_mean_ms": summary["candidate_mean_ms"],
        "l2_cleared": getattr(timer, "l2_cleared", None),
    })
    return _base_receipt(
        problem=problem,
        content_hash=content_hash,
        seed=seed,
        correct=True,
        speedup=summary["speedup"],
        timing_backend=backend,
        gpu_name=gpu_name,
        error=None,
        cases=cases,
        timing=timing,
        problem_dir=found,
        probe=probe,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Time a GPU MODE pmpp_v3 submission against the local reference clone. "
            "Does not submit to the leaderboard."
        )
    )
    parser.add_argument("submission", help="Path to submission.py defining custom_kernel(data)")
    parser.add_argument(
        "--problem",
        default=None,
        help="Leaderboard id, default grayscale_v3 or SCDO_KB_PROBLEM",
    )
    parser.add_argument(
        "--problem-dir",
        default=None,
        help="Problem directory or reference-kernels checkout (else SCDO_PROBLEM_DIR / GPUMODE_REPO_DIR)",
    )
    parser.add_argument("--mock", action="store_true", help="CPU timing, hardware_verified false")
    parser.add_argument("--warmup", type=int, default=None)
    parser.add_argument("--iters", type=int, default=None)
    parser.add_argument("--max-benchmarks", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None, help="Campaign seed recorded on the receipt")
    return parser


def evaluate_from_args(argv: Optional[list] = None) -> dict:
    args = build_parser().parse_args(argv)
    problem = args.problem or os.environ.get("SCDO_KB_PROBLEM") or "grayscale_v3"
    problem_dir = args.problem_dir or os.environ.get("SCDO_PROBLEM_DIR")
    repo_dir = os.environ.get("GPUMODE_REPO_DIR")
    mock = bool(args.mock or env_flag("SCDO_KB_MOCK"))
    warmup = args.warmup if args.warmup is not None else env_int("SCDO_KB_WARMUP", 10)
    iterations = args.iters if args.iters is not None else env_int("SCDO_KB_ITERS", 20)
    max_benchmarks = args.max_benchmarks
    if max_benchmarks is None and os.environ.get("SCDO_KB_MAX_BENCHMARKS"):
        max_benchmarks = int(os.environ["SCDO_KB_MAX_BENCHMARKS"])
    seed = args.seed if args.seed is not None else env_int("SCDO_SEED", 42)
    return evaluate(
        args.submission,
        problem=problem,
        problem_dir=problem_dir,
        repo_dir=repo_dir,
        mock=mock,
        warmup=warmup,
        iterations=iterations,
        max_benchmarks=max_benchmarks,
        seed=seed,
    )


def main(argv: Optional[list] = None) -> int:
    try:
        receipt = evaluate_from_args(argv)
    except Exception as exc:
        probe = probe_hardware()
        receipt = build_receipt(
            evaluator="gpumode",
            problem=os.environ.get("SCDO_KB_PROBLEM") or "grayscale_v3",
            upstream_repo=GPUMODE_REPO,
            upstream_commit_pin=GPUMODE_COMMIT,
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
