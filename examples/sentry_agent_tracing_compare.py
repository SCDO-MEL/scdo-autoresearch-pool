#!/usr/bin/env python3
"""Compare kernel-evolution ``before`` and ``after`` variants.

Dry-run (default, no network, no Sentry DSN required):

    python3 examples/sentry_agent_tracing_compare.py

Live Token Factory inference with real CPU kernel evaluation:

    python3 examples/sentry_agent_tracing_compare.py --live-inference --iterations 8 --cpu-eval

Writes ``comparison.json`` and ``comparison.md`` under ``--output-dir``.
Sentry tracing is enabled only when ``SENTRY_DSN`` is set and ``sentry-sdk``
is installed. This script never prints API keys or DSNs.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time
import traceback
from typing import Any, Dict, List, Optional

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_WORKER = os.path.join(_ROOT, "worker")
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)
if _WORKER not in sys.path:
    sys.path.insert(0, _WORKER)

from agent.kernel_evolve.errors import KernelEvolveError  # noqa: E402

_ALLOWED_OUTPUT_NAMES = frozenset({"comparison.json", "comparison.md"})
_ALLOWED_VARIANT_DIRS = frozenset({"before", "after"})


def _allowed_output_roots() -> tuple:
    return (
        os.path.realpath(os.getcwd()),
        os.path.realpath(tempfile.gettempdir()),
    )


def _is_within(path: str, root: str) -> bool:
    return path == root or path.startswith(root + os.sep)


def safe_output_dir(raw: Optional[str]) -> str:
    """Resolve ``--output-dir`` and keep writes under cwd or the temp directory."""
    if raw is None or not str(raw).strip():
        return tempfile.mkdtemp(prefix="scdo-sentry-compare-")
    text = str(raw).strip()
    if "\x00" in text:
        raise KernelEvolveError("output-dir contains an illegal NUL byte")
    resolved = os.path.realpath(os.path.abspath(os.path.expanduser(text)))
    if resolved == os.path.abspath(os.sep):
        raise KernelEvolveError("refusing to write comparison output to the filesystem root")
    if not any(_is_within(resolved, root) for root in _allowed_output_roots()):
        raise KernelEvolveError(
            "output-dir must stay under the working directory or the system temp directory"
        )
    return resolved


def safe_child_dir(parent: str, name: str) -> str:
    if name not in _ALLOWED_VARIANT_DIRS:
        raise KernelEvolveError("variant output directory must be before or after")
    parent_real = os.path.realpath(parent)
    child = os.path.realpath(os.path.join(parent_real, name))
    if os.path.dirname(child) != parent_real:
        raise KernelEvolveError("refusing path traversal in comparison output")
    return child


def safe_output_file(directory: str, name: str) -> str:
    if name not in _ALLOWED_OUTPUT_NAMES:
        raise KernelEvolveError("refusing to write unexpected comparison file")
    directory_real = os.path.realpath(directory)
    path = os.path.realpath(os.path.join(directory_real, name))
    if os.path.dirname(path) != directory_real:
        raise KernelEvolveError("refusing path traversal in comparison output")
    return path
from agent.kernel_evolve.loop import EvolutionLoop  # noqa: E402
from agent.kernel_evolve import telemetry  # noqa: E402


def _payload_has_image(payload: Dict[str, Any]) -> bool:
    messages = payload.get("messages") or []
    if not messages:
        return False
    content = messages[-1].get("content")
    if not isinstance(content, list):
        return False
    return any(isinstance(part, dict) and part.get("type") == "image_url" for part in content)


def _duplicate_images_from_stub(loop: EvolutionLoop) -> int:
    stub = getattr(loop, "stub", None)
    payloads = list(getattr(stub, "payloads", None) or [])
    duplicates = 0
    pending_diagnose_image = False
    for payload in payloads:
        messages = payload.get("messages") or []
        text = ""
        last = messages[-1] if messages else {}
        content = last.get("content")
        if isinstance(content, list):
            for part in content:
                if isinstance(part, dict) and part.get("type") == "text":
                    text += part.get("text") or ""
        elif isinstance(content, str):
            text = content
        has_image = _payload_has_image(payload)
        if "Read the attached latency" in text:
            pending_diagnose_image = has_image
            continue
        if pending_diagnose_image and has_image:
            duplicates += 1
        pending_diagnose_image = False
    return duplicates


def _error_metrics(variant: str, exc: BaseException, elapsed: float, loop: Optional[EvolutionLoop]) -> Dict[str, Any]:
    metrics: Dict[str, Any] = {
        "variant": variant,
        "error": str(exc),
        "error_type": type(exc).__name__,
        "latency_seconds": elapsed,
        "input_tokens": 0,
        "output_tokens": 0,
        "reasoning_tokens": 0,
        "total_tokens": 0,
        "duplicate_image_attachments": 0,
        "image_attachments": 0,
        "ast_errors": 0,
        "train_errors": 0,
        "verify_errors": 0,
        "verified_count": 0,
        "conversation_id": None,
        "rounds": 0,
        "history_chars_max": 0,
    }
    if loop is not None:
        metrics["input_tokens"] = loop.client.prompt_tokens
        metrics["output_tokens"] = loop.client.completion_tokens
        metrics["reasoning_tokens"] = getattr(loop.client, "reasoning_tokens", 0)
        metrics["total_tokens"] = loop.client.prompt_tokens + loop.client.completion_tokens
        metrics["conversation_id"] = loop.run_id
        metrics["trace_id"] = telemetry.current_trace_id()
        metrics.update({key: loop.metrics.get(key, metrics.get(key)) for key in (
            "duplicate_image_attachments",
            "image_attachments",
            "ast_errors",
            "train_errors",
            "verify_errors",
        )})
        lineage_path = os.path.join(loop.output_dir, "lineage.json")
        if os.path.isfile(lineage_path):
            metrics["lineage_path"] = lineage_path
            try:
                with open(lineage_path, encoding="utf-8") as handle:
                    report = json.load(handle)
                metrics["verified_count"] = sum(
                    1 for row in (report.get("rounds") or []) if row.get("verdict") == "VERIFIED"
                )
                metrics["rounds"] = len(report.get("rounds") or [])
                metrics["best_speedup"] = report.get("best_speedup")
            except (OSError, json.JSONDecodeError):
                pass
    return metrics


def _run_variant(
    variant: str,
    *,
    output_dir: str,
    iterations: int,
    live_inference: bool,
    cpu_eval: bool,
) -> Dict[str, Any]:
    env_name = "before-fix" if variant == "before" else "after-fix"
    previous_env = os.environ.get("SENTRY_ENV")
    if os.environ.get("SENTRY_DSN") and not previous_env:
        os.environ["SENTRY_ENV"] = env_name
    telemetry.reset_telemetry_for_tests()
    telemetry.init_telemetry()
    telemetry.start_new_trace()
    started = time.perf_counter()
    loop: Optional[EvolutionLoop] = None
    try:
        loop = EvolutionLoop(
            output_dir=output_dir,
            dry_run=not live_inference,
            live_worker=False,
            max_iterations=iterations,
            max_gpu_jobs=max(8, iterations * 2),
            max_tokens=200000,
            variant=variant,
            cpu_eval=cpu_eval,
            run_id=f"kernel-evolve-{variant}-{int(time.time())}",
        )
        report = loop.run()
    except Exception as exc:
        elapsed = time.perf_counter() - started
        metrics = _error_metrics(variant, exc, elapsed, loop)
        metrics["traceback"] = traceback.format_exc(limit=8)
        return metrics
    finally:
        if previous_env is None:
            os.environ.pop("SENTRY_ENV", None)
        else:
            os.environ["SENTRY_ENV"] = previous_env
        telemetry.flush_telemetry()
    elapsed = time.perf_counter() - started
    metrics = dict(report.get("metrics") or {})
    stub_duplicates = _duplicate_images_from_stub(loop)
    if stub_duplicates:
        metrics["duplicate_image_attachments"] = stub_duplicates
    metrics["latency_seconds"] = elapsed
    metrics["conversation_id"] = report.get("conversation_id") or report.get("run_id")
    metrics["trace_id"] = report.get("trace_id") or telemetry.current_trace_id()
    metrics["variant"] = variant
    metrics["mode"] = report.get("mode")
    metrics["best_speedup"] = report.get("best_speedup")
    metrics["rounds"] = len(report.get("rounds") or [])
    metrics["lineage_path"] = report.get("lineage_path")
    metrics["reasoning_tokens"] = int(
        metrics.get("reasoning_tokens")
        or report.get("metrics", {}).get("reasoning_tokens")
        or getattr(loop.client, "reasoning_tokens", 0)
        or 0
    )
    metrics["history_chars_last"] = 0
    if report.get("rounds"):
        metrics["history_chars_last"] = int(report["rounds"][-1].get("history_chars") or 0)
        metrics["history_chars_max"] = max(int(row.get("history_chars") or 0) for row in report["rounds"])
    else:
        metrics["history_chars_max"] = 0
    return metrics


def _table(rows: List[Dict[str, Any]]) -> str:
    headers = [
        ("variant", "variant"),
        ("input_tokens", "input_tok"),
        ("output_tokens", "output_tok"),
        ("reasoning_tokens", "reason_tok"),
        ("total_tokens", "total_tok"),
        ("duplicate_image_attachments", "dup_png"),
        ("latency_seconds", "latency_s"),
        ("ast_errors", "ast_err"),
        ("train_errors", "train_err"),
        ("verify_errors", "verify_err"),
        ("verified_count", "verified"),
        ("conversation_id", "conversation_id"),
    ]
    formatted = []
    for row in rows:
        item = {}
        for key, _label in headers:
            value = row.get(key)
            if key == "latency_seconds" and isinstance(value, float):
                item[key] = f"{value:.3f}"
            else:
                item[key] = "" if value is None else str(value)
        formatted.append(item)
    widths = {
        key: max(len(label), *(len(item[key]) for item in formatted))
        for key, label in headers
    }
    line = "  ".join(label.ljust(widths[key]) for key, label in headers)
    sep = "  ".join("-" * widths[key] for key, _label in headers)
    body = [
        "  ".join(item[key].ljust(widths[key]) for key, _label in headers)
        for item in formatted
    ]
    return "\n".join([line, sep, *body])


def _markdown(summary: Dict[str, Any]) -> str:
    before = summary.get("before") or {}
    after = summary.get("after") or {}
    lines = [
        "# Kernel evolution before vs after",
        "",
        f"- mode: `{summary['mode']}`",
        f"- iterations: {summary['iterations']}",
        f"- cpu_eval: {str(summary['cpu_eval']).lower()}",
        f"- live_inference: {str(summary['live_inference']).lower()}",
        "",
        "| metric | before | after |",
        "|---|---:|---:|",
    ]
    keys = [
        "input_tokens",
        "output_tokens",
        "reasoning_tokens",
        "total_tokens",
        "duplicate_image_attachments",
        "image_attachments",
        "latency_seconds",
        "ast_errors",
        "train_errors",
        "verify_errors",
        "verified_count",
        "history_chars_max",
        "conversation_id",
        "trace_id",
        "error",
    ]
    for key in keys:
        left = before.get(key)
        right = after.get(key)
        if key == "latency_seconds":
            left = f"{float(left or 0):.3f}"
            right = f"{float(right or 0):.3f}"
        lines.append(f"| {key} | {left} | {right} |")
    lines.extend([
        "",
        "The `after` variant attaches the feedback PNG only to `diagnose`,",
        "caps lineage history, retries one AST failure, disables runaway",
        "Nemotron thinking, and retries truncated completions at a higher cap.",
        "CPU eval receipts are measured on the synthetic RMSNorm fixture and",
        "are never `hardware_verified`.",
        "",
    ])
    return "\n".join(lines)


def _write_outputs(output_dir: str, summary: Dict[str, Any]) -> tuple:
    json_path = safe_output_file(output_dir, "comparison.json")
    md_path = safe_output_file(output_dir, "comparison.md")
    with open(json_path, "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
        handle.write("\n")
    with open(md_path, "w", encoding="utf-8") as handle:
        handle.write(_markdown(summary))
    return json_path, md_path


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Compare kernel-evolve before vs after variants")
    parser.add_argument("--output-dir")
    parser.add_argument("--iterations", type=int, default=8)
    parser.add_argument("--live-inference", action="store_true")
    parser.add_argument("--cpu-eval", action="store_true")
    parser.add_argument("--variant", choices=["before", "after"], default=None)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(list(argv) if argv is not None else None)
    try:
        output_dir = safe_output_dir(args.output_dir)
    except KernelEvolveError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    os.makedirs(output_dir, exist_ok=True)
    mode = "live-inference" if args.live_inference else "dry-run"
    if args.cpu_eval:
        mode += "-cpu-eval"
    selected = [args.variant] if args.variant else ["before", "after"]
    results = {}
    for variant in selected:
        results[variant] = _run_variant(
            variant,
            output_dir=safe_child_dir(output_dir, variant),
            iterations=args.iterations,
            live_inference=bool(args.live_inference),
            cpu_eval=bool(args.cpu_eval),
        )
    before = results.get("before") or {}
    after = results.get("after") or {}
    summary = {
        "schema": "scdo-kernel-evolve-sentry-compare/v1",
        "mode": mode,
        "iterations": args.iterations,
        "cpu_eval": bool(args.cpu_eval),
        "live_inference": bool(args.live_inference),
        "variant": args.variant,
        "before": before,
        "after": after,
        "delta": {
            "total_tokens": int(after.get("total_tokens") or 0) - int(before.get("total_tokens") or 0),
            "reasoning_tokens": int(after.get("reasoning_tokens") or 0) - int(before.get("reasoning_tokens") or 0),
            "duplicate_image_attachments": int(after.get("duplicate_image_attachments") or 0)
            - int(before.get("duplicate_image_attachments") or 0),
            "history_chars_max": int(after.get("history_chars_max") or 0)
            - int(before.get("history_chars_max") or 0),
            "verified_count": int(after.get("verified_count") or 0) - int(before.get("verified_count") or 0),
        },
    }
    json_path, md_path = _write_outputs(output_dir, summary)
    table = _table([row for row in (before, after) if row])
    if args.json:
        print(json.dumps(summary, indent=2))
    else:
        print(table)
        print(f"wrote {json_path}")
        print(f"wrote {md_path}")
        if before.get("error"):
            print(f"before error: {before['error']}", file=sys.stderr)
        if after.get("error"):
            print(f"after error: {after['error']}", file=sys.stderr)
    telemetry.flush_telemetry()
    if before.get("error") or after.get("error"):
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
