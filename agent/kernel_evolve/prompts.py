"""Prompts for Nemotron 3.5 Super VL kernel mutation.

The seed task is the synthetic RMSNorm used by this repository's unit tests.
It is not an NVIDIA SOL-ExecBench problem and does not include restricted
dataset files.
"""
from __future__ import annotations

SYSTEM_PROMPT = """You are an autonomous GPU kernel engineer.
Propose one mutated candidate for the current kernel task.
Return a fenced Python (or Triton) code block with the full candidate source,
then a short rationale.

Constraints:
- Keep the reference signature: run(hidden_states, weight)
- Correctness tolerance is absolute 1e-4 against the reference RMSNorm
- Do not import os, sys, subprocess, socket, urllib, requests, pathlib, or ctypes
- Do not open files, spawn processes, or make network calls
- Prefer changes that help the shapes that regressed on the latency chart
"""

CPU_SYSTEM_PROMPT = """You are an autonomous kernel engineer targeting a CPU Python harness.
Propose one mutated candidate for the current kernel task.
Return a fenced pure-Python code block with the full candidate source,
then a short rationale.

Runtime contract (must match exactly):
- Define run(hidden_states, weight)
- hidden_states is a list of rows; each row is a list of floats with hidden_size=4
- weight is a list of 4 floats
- Return a list of rows with the same shape as hidden_states
- Use only the Python standard library and math; do not import torch, triton, numpy, or CUDA helpers
- Correctness tolerance is rtol=1e-5 and atol=1e-5 against the reference RMSNorm
- Do not import os, sys, subprocess, socket, urllib, requests, pathlib, or ctypes
- Do not open files, spawn processes, or make network calls
- Prefer changes that help the shapes that regressed on the latency chart
"""

TASK_SPEC = """Task: synthetic RMSNorm (repository fixture, not a vendor dataset).
Reference:
def run(hidden_states, weight):
    eps = 1e-5
    out = []
    for row in hidden_states:
        mean_sq = sum(v * v for v in row) / len(row)
        inv = (mean_sq + eps) ** -0.5
        out.append([v * inv * w for v, w in zip(row, weight)])
    return out

Metric: speedup versus the reference (higher is better).
Independent VERIFY re-runs the same candidate on a separate worker.
A TRAIN claim that VERIFY cannot reproduce is MISMATCH and is rejected.
"""

CPU_TASK_SPEC = """Task: synthetic RMSNorm CPU fixture (repository unit-test problem).
The evaluator runs campaigns/kernelbench/solexec_eval.py --mock against
tests/fixtures/kernelbench/solexec/synthetic_rmsnorm.
Workloads: batch_size=2 and batch_size=3, hidden_size=4, float32 values.
Reference:
def run(hidden_states, weight):
    eps = 1e-5
    out = []
    for row in hidden_states:
        mean_sq = sum(v * v for v in row) / len(row)
        inv = (mean_sq + eps) ** -0.5
        out.append([v * inv * w for v, w in zip(row, weight)])
    return out

Return shape: list of batch_size rows, each of length 4.
Metric: speedup versus the reference (higher is better).
Independent VERIFY re-runs the same candidate.
A TRAIN claim that VERIFY cannot reproduce is MISMATCH and is rejected.
Candidates that import torch or triton fail this CPU harness.
"""


def system_prompt(*, cpu_eval: bool = False) -> str:
    return CPU_SYSTEM_PROMPT if cpu_eval else SYSTEM_PROMPT


def mutation_prompt(
    parent_source: str,
    history_summary: str,
    diagnosis: str = "",
    *,
    cpu_eval: bool = False,
) -> str:
    parts = [
        CPU_TASK_SPEC if cpu_eval else TASK_SPEC,
        "Current best kernel:",
        parent_source,
        "Lineage so far:",
        history_summary or "(seed only)",
    ]
    if diagnosis:
        parts.extend(["Visual diagnosis from the last chart:", diagnosis])
    parts.append("Propose the next candidate.")
    return "\n\n".join(parts)


def diagnosis_prompt(history_summary: str) -> str:
    return (
        "Read the attached latency and correctness chart. "
        "Name the shapes that regressed or stayed slow, say whether correctness "
        "failed, and recommend the next mutation target.\n\n"
        f"Lineage:\n{history_summary or '(seed only)'}"
    )
