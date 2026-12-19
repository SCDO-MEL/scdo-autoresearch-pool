"""KernelBench track: CUDA/Triton kernel optimization (speedup, maximize).

Applies a candidate kernel patch/file, runs correctness + benchmark harness
(or a deterministic dry-run / local Python reference evaluator), and returns
scalar speedup plus correctness flag + content hash.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any, Dict

from .base import TrackAdapter, TrackError, apply_diff, parse_receipt_line, run_evaluator
from .isolation import apply_safe_env, require_host_evaluator, resolve_evaluator


def _resolve_evaluator(evaluator):
    """Return an allowlisted absolute evaluator path.

    Campaign configs store a repo-relative path. Absolute paths and traversal
    outside campaigns/ or tests/fixtures/ are rejected.
    """
    if not evaluator:
        return evaluator
    return resolve_evaluator(evaluator)


class KernelBenchAdapter(TrackAdapter):
    name = "kernelbench"
    default_metric_name = "speedup"
    default_metric_direction = "maximize"

    def run(self, job: Dict[str, Any], cfg: Dict[str, Any]) -> Dict[str, Any]:
        track_cfg = job.get("track_config") or {}
        if isinstance(track_cfg, str):
            track_cfg = json.loads(track_cfg or "{}")

        dry = bool(cfg.get("dry_run")) or os.environ.get("WORKER_DRY_RUN") == "1"
        target_rel = track_cfg.get("target_file", "kernel.py")
        evaluator = track_cfg.get("evaluator")
        timeout = int(track_cfg.get("timeout", cfg.get("timeout", 120)))
        seed = int(job.get("seed", 42))
        diff = job.get("diff") or ""
        diff_sha = hashlib.sha256(diff.encode()).hexdigest()
        t0 = time.time()

        tmp = tempfile.mkdtemp(prefix=f"scdo-kb-job{job['id']}-")
        try:
            workdir = os.path.join(tmp, "work")
            os.makedirs(workdir, exist_ok=True)

            baseline_repo = track_cfg.get("repo") or cfg.get("kernelbench_repo") or ""
            if baseline_repo and os.path.isdir(baseline_repo):
                shutil.copytree(
                    baseline_repo, workdir,
                    dirs_exist_ok=True,
                    ignore=shutil.ignore_patterns(".git", ".venv", "__pycache__"),
                )
            else:
                baseline = track_cfg.get("baseline_src") or (
                    "def kernel(x):\n"
                    "    # reference: elementwise square\n"
                    "    return [v * v for v in x]\n"
                )
                target_path = os.path.join(workdir, target_rel)
                os.makedirs(os.path.dirname(target_path) or ".", exist_ok=True)
                with open(target_path, "w", encoding="utf-8") as f:
                    f.write(baseline)

            if track_cfg.get("raw_file"):
                with open(os.path.join(workdir, target_rel), "w", encoding="utf-8") as f:
                    f.write(diff)
            else:
                try:
                    apply_diff(workdir, diff)
                except TrackError as e:
                    return {"status": "failed", "error": str(e), "diff_sha256": diff_sha}

            target_path = os.path.join(workdir, target_rel)
            if not os.path.isfile(target_path):
                return {
                    "status": "failed",
                    "error": f"target file missing after apply: {target_rel}",
                    "diff_sha256": diff_sha,
                }
            with open(target_path, "rb") as _hf:
                content_hash = hashlib.sha256(_hf.read()).hexdigest()

            if dry and not evaluator:
                h = int(content_hash[:8], 16)
                with open(target_path, encoding="utf-8") as _tf:
                    correct = "raise " not in _tf.read()
                speedup = 1.0 + ((h + seed) % 5000) / 1000.0
                if not correct:
                    speedup = 0.0
                receipt = {
                    "schema": "scdo-kernelbench-receipt/v1",
                    "status": "ok" if correct else "failed",
                    "error": None if correct else "correctness failed (dry-run heuristic)",
                    "metric_value": speedup,
                    "val_bpb": speedup,
                    "speedup": speedup,
                    "correct": correct,
                    "content_hash": content_hash,
                    "steps_completed": int(job.get("fixed_steps", 1)),
                    "fixed_steps": int(job.get("fixed_steps", 1)),
                    "seed": seed,
                    "diff_sha256": diff_sha,
                    "gpu_name": "kernelbench-dry-run",
                    "wall_seconds": round(time.time() - t0, 3),
                    "dry_run": True,
                }
                return self.normalize_receipt(receipt, job)

            try:
                evaluator = _resolve_evaluator(evaluator)
            except TrackError as e:
                return {"status": "failed", "error": str(e), "diff_sha256": diff_sha}
            if not evaluator or not os.path.isfile(evaluator):
                return {
                    "status": "failed",
                    "error": "kernelbench requires track_config.evaluator (or WORKER_DRY_RUN=1)",
                    "diff_sha256": diff_sha,
                }
            try:
                require_host_evaluator(cfg)
            except TrackError as e:
                return {"status": "failed", "error": str(e), "diff_sha256": diff_sha}

            try:
                env = apply_safe_env(dict(os.environ), track_cfg.get("env"))
            except TrackError as e:
                return {"status": "failed", "error": str(e), "diff_sha256": diff_sha}
            env.update({
                "SCDO_TRACK": "kernelbench",
                "SCDO_TARGET": target_path,
                "SCDO_SEED": str(seed),
                "SCDO_WORKDIR": workdir,
                "SCDO_CONTENT_HASH": content_hash,
            })
            # Campaign JSON is the source of truth for which problem to time.
            # Values are strings so they can cross the subprocess boundary.
            if track_cfg.get("problem"):
                env["SCDO_KB_PROBLEM"] = str(track_cfg["problem"])
            if track_cfg.get("problem_dir"):
                env["SCDO_PROBLEM_DIR"] = str(track_cfg["problem_dir"])
            cmd = [cfg.get("python") or sys.executable, evaluator, target_path]
            print(f"+ kernelbench {' '.join(cmd)}", flush=True)
            try:
                p = run_evaluator(cmd, cwd=workdir, env=env, timeout=timeout)
            except subprocess.TimeoutExpired:
                return {
                    "status": "failed",
                    "error": f"evaluator timeout after {timeout}s",
                    "diff_sha256": diff_sha,
                }

            receipt = parse_receipt_line(p.stdout)
            if receipt is None:
                try:
                    receipt = json.loads((p.stdout or "").strip().splitlines()[-1])
                except Exception:
                    return {
                        "status": "failed",
                        "error": f"evaluator produced no parseable result (exit {p.returncode})",
                        "stderr_tail": (p.stderr or "")[-2000:],
                        "diff_sha256": diff_sha,
                    }

            correct = bool(receipt.get("correct", receipt.get("status") == "ok"))
            speedup = float(receipt.get("speedup", receipt.get("metric_value", 0.0)))
            if not correct:
                speedup = 0.0
                receipt["status"] = "failed"
                receipt.setdefault("error", "correctness check failed")
            else:
                receipt["status"] = receipt.get("status") or "ok"

            receipt.update({
                "metric_value": speedup,
                "val_bpb": speedup,
                "speedup": speedup,
                "correct": correct,
                "content_hash": receipt.get("content_hash", content_hash),
                "steps_completed": int(job.get("fixed_steps", 1)),
                "fixed_steps": int(job.get("fixed_steps", 1)),
                "seed": seed,
                "diff_sha256": diff_sha,
                "wall_seconds": round(time.time() - t0, 3),
            })
            return self.normalize_receipt(receipt, job)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
