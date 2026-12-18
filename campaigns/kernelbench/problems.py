"""Pinned upstream identities and local path resolution.

Directory names are the public leaderboard index only. Problem sources stay
in the operator's local clone and are never written into this repository.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional

GPUMODE_REPO = "gpu-mode/reference-kernels"
GPUMODE_COMMIT = "5b8c7e99bf1fb04d20f23cd30e6da324330c33df"
GPUMODE_URL = "https://github.com/gpu-mode/reference-kernels"

SOLEXEC_REPO = "NVIDIA/SOL-ExecBench"
SOLEXEC_COMMIT = "08f66938bcca823a4406c7b0fc6ce546d3731aa7"
SOLEXEC_URL = "https://github.com/NVIDIA/SOL-ExecBench"

# Leaderboard id -> directory under problems/pmpp_v3/. From the public index.
PMPP_V3_DIRS = {
    "conv2d_v3": "conv2d_py",
    "grayscale_v3": "grayscale_py",
    "histogram_v3": "histogram_py",
    "matmul_v3": "matmul_py",
    "prefixsum_v3": "prefixsum_py",
    "sort_v3": "sort_py",
    "vectoradd_v3": "vectoradd_py",
    "vectorsum_v3": "vectorsum_py",
}

# Starter SOL-ExecBench example shipped in the Apache-2.0 repo (not the HF dataset).
SOLEXEC_PROBLEMS = {
    "rmsnorm_h4096": "examples/triton/rmsnorm",
}

STARTER_GPUMODE = ("grayscale_v3", "vectoradd_v3")
STARTER_SOLEXEC = ("rmsnorm_h4096",)


def missing_gpumode_message(problem: str) -> str:
    return (
        f"GPU MODE problem {problem!r} is not available locally. "
        f"Clone {GPUMODE_URL} at commit {GPUMODE_COMMIT} and set GPUMODE_REPO_DIR "
        "to that checkout, or pass --problem-dir. Do not copy problems/pmpp_v3 into "
        "this public MIT repository. reference-kernels is under the Researcher "
        "Reciprocity License: attribute GPU Mode and reference-kernels if you "
        "redistribute their files, and do not use them to train models. "
        "This evaluator does not register accounts or submit to the GPU MODE leaderboard."
    )


def missing_solexec_message(problem: str) -> str:
    return (
        f"SOL-ExecBench problem {problem!r} is not available locally. "
        f"Clone {SOLEXEC_URL} at commit {SOLEXEC_COMMIT} and set SOLEXEC_DIR "
        "to that checkout, or pass --problem-dir pointing at a problem directory "
        "such as examples/triton/rmsnorm. Do not download or commit the HuggingFace "
        "dataset nvidia/SOL-ExecBench (NVIDIA Evaluation Dataset License: internal "
        "evaluation only, no redistribution or training use). "
        "Install the sol-execbench CLI to time kernels on a GPU, or pass --mock "
        "to correctness-check a Python run() on CPU. "
        "This evaluator does not submit to the SOL-ExecBench leaderboard."
    )


def parse_task_cases(text: str) -> Dict[str, List[dict]]:
    """Parse the subset of pmpp task.yml that lists tests and benchmarks.

    Upstream lists each case as a one-line JSON object. A full YAML parser is
    intentionally not required.
    """
    section: Optional[str] = None
    out: Dict[str, List[dict]] = {"tests": [], "benchmarks": []}
    for lineno, raw in enumerate(text.splitlines(), start=1):
        stripped = raw.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if stripped.startswith("tests:"):
            section = "tests"
            continue
        if stripped.startswith("benchmarks:"):
            section = "benchmarks"
            continue
        if section and stripped.startswith("-"):
            payload = stripped[1:].strip()
            if not payload.startswith("{"):
                continue
            try:
                item = json.loads(payload)
            except json.JSONDecodeError as exc:
                raise ValueError(f"task.yml line {lineno} is not a JSON case: {exc}") from exc
            if not isinstance(item, dict):
                raise ValueError(f"task.yml line {lineno} case must be an object")
            out[section].append(item)
            continue
        if stripped.endswith(":") and not stripped.startswith("-"):
            section = None
    return out


def canonical_pmpp_problem(name: str) -> str:
    if name in PMPP_V3_DIRS:
        return name
    for leaderboard, directory in PMPP_V3_DIRS.items():
        if name == directory:
            return leaderboard
    return name


def resolve_gpumode_dir(
    problem: str,
    problem_dir: Optional[str] = None,
    repo_dir: Optional[str] = None,
) -> Optional[Path]:
    """Find a local problem directory that contains reference.py."""
    leaderboard = canonical_pmpp_problem(problem)
    directory = PMPP_V3_DIRS.get(leaderboard, problem)
    candidates = []
    for root in (problem_dir, repo_dir):
        if not root:
            continue
        base = Path(root).expanduser()
        candidates.extend(
            [
                base,
                base / directory,
                base / leaderboard,
                base / "problems" / "pmpp_v3" / directory,
                base / "pmpp_v3" / directory,
            ]
        )
    seen = set()
    for candidate in candidates:
        try:
            resolved = candidate.resolve()
        except OSError:
            continue
        key = str(resolved)
        if key in seen:
            continue
        seen.add(key)
        if (resolved / "reference.py").is_file() and (resolved / "task.yml").is_file():
            return resolved
    return None


def resolve_solexec_dir(
    problem: str,
    problem_dir: Optional[str] = None,
    repo_dir: Optional[str] = None,
) -> Optional[Path]:
    """Find a local problem directory that contains definition.json."""
    relative = SOLEXEC_PROBLEMS.get(problem)
    candidates = []
    if problem_dir:
        base = Path(problem_dir).expanduser()
        candidates.append(base)
        if relative:
            candidates.append(base / relative)
        candidates.append(base / problem)
    if repo_dir:
        root = Path(repo_dir).expanduser()
        if relative:
            candidates.append(root / relative)
        candidates.append(root / problem)
        candidates.append(root / "examples" / "triton" / "rmsnorm")
    seen = set()
    for candidate in candidates:
        try:
            resolved = candidate.resolve()
        except OSError:
            continue
        key = str(resolved)
        if key in seen:
            continue
        seen.add(key)
        if (resolved / "definition.json").is_file():
            return resolved
    return None
