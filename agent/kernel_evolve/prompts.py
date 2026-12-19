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


def mutation_prompt(
    parent_source: str,
    history_summary: str,
    diagnosis: str = "",
) -> str:
    parts = [
        TASK_SPEC,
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
