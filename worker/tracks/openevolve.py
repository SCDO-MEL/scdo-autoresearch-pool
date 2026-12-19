"""OpenEvolve track: generic evolutionary program optimization (score).

Applies a candidate patch/program to a target file, runs a configured evaluator
script with fixed seed & timeout, parses JSON/scalar score, checks hash &
reproducibility.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any, Dict

from .base import TrackAdapter, TrackError, apply_diff, parse_receipt_line, run_evaluator
from .isolation import apply_safe_env, require_host_evaluator, resolve_evaluator


class OpenEvolveAdapter(TrackAdapter):
    name = "openevolve"
    default_metric_name = "score"
    default_metric_direction = "maximize"

    def run(self, job: Dict[str, Any], cfg: Dict[str, Any]) -> Dict[str, Any]:
        track_cfg = job.get("track_config") or {}
        if isinstance(track_cfg, str):
            track_cfg = json.loads(track_cfg or "{}")

        dry = bool(cfg.get("dry_run")) or os.environ.get("WORKER_DRY_RUN") == "1"
        target_rel = track_cfg.get("target_file", "program.py")
        evaluator = track_cfg.get("evaluator")
        timeout = int(track_cfg.get("timeout", cfg.get("timeout", 120)))
        seed = int(job.get("seed", 42))
        direction = (
            job.get("metric_direction")
            or track_cfg.get("metric_direction")
            or self.default_metric_direction
        )
        diff = job.get("diff") or ""
        diff_sha = hashlib.sha256(diff.encode()).hexdigest()
        t0 = time.time()

        tmp = tempfile.mkdtemp(prefix=f"scdo-oe-job{job['id']}-")
        try:
            workdir = os.path.join(tmp, "work")
            os.makedirs(workdir, exist_ok=True)

            baseline_repo = track_cfg.get("repo") or cfg.get("openevolve_repo") or ""
            if baseline_repo and os.path.isdir(baseline_repo):
                shutil.copytree(
                    baseline_repo, workdir,
                    dirs_exist_ok=True,
                    ignore=shutil.ignore_patterns(".git", ".venv", "__pycache__"),
                )
            else:
                baseline = track_cfg.get("baseline_src") or (
                    "def solve(n):\n"
                    "    # baseline: O(n) sum\n"
                    "    return sum(range(n))\n"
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
                score = ((h ^ seed) % 10000) / 100.0
                receipt = {
                    "schema": "scdo-openevolve-receipt/v1",
                    "status": "ok",
                    "error": None,
                    "metric_value": score,
                    "val_bpb": score,
                    "score": score,
                    "content_hash": content_hash,
                    "steps_completed": int(job.get("fixed_steps", 1)),
                    "fixed_steps": int(job.get("fixed_steps", 1)),
                    "seed": seed,
                    "diff_sha256": diff_sha,
                    "gpu_name": "openevolve-dry-run",
                    "wall_seconds": round(time.time() - t0, 3),
                    "dry_run": True,
                }
                return self.normalize_receipt(receipt, job)

            try:
                evaluator = resolve_evaluator(evaluator) if evaluator else evaluator
            except TrackError as e:
                return {"status": "failed", "error": str(e), "diff_sha256": diff_sha}
            if not evaluator or not os.path.isfile(evaluator):
                return {
                    "status": "failed",
                    "error": "openevolve requires track_config.evaluator (or WORKER_DRY_RUN=1)",
                    "diff_sha256": diff_sha,
                }
            try:
                require_host_evaluator(cfg)
                env = apply_safe_env(dict(os.environ), track_cfg.get("env"))
            except TrackError as e:
                return {"status": "failed", "error": str(e), "diff_sha256": diff_sha}
            env.update({
                "SCDO_TRACK": "openevolve",
                "SCDO_TARGET": target_path,
                "SCDO_SEED": str(seed),
                "SCDO_WORKDIR": workdir,
                "SCDO_CONTENT_HASH": content_hash,
                "SCDO_METRIC_DIRECTION": direction,
            })
            cmd = [cfg.get("python") or sys.executable, evaluator, target_path]
            print(f"+ openevolve {' '.join(cmd)}", flush=True)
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
                raw = (p.stdout or "").strip()
                score = None
                try:
                    for line in reversed(raw.splitlines()):
                        line = line.strip()
                        if not line:
                            continue
                        if line.startswith("{"):
                            receipt = json.loads(line)
                            break
                        m = re.fullmatch(r"-?[0-9]+(?:\.[0-9]+)?", line)
                        if m:
                            score = float(m.group(0))
                            break
                except Exception:
                    receipt = None
                if receipt is None and score is not None:
                    receipt = {"status": "ok", "score": score, "metric_value": score}
                if receipt is None:
                    return {
                        "status": "failed",
                        "error": f"evaluator produced no parseable score (exit {p.returncode})",
                        "stderr_tail": (p.stderr or "")[-2000:],
                        "stdout_tail": raw[-1000:],
                        "diff_sha256": diff_sha,
                    }

            if p.returncode != 0 and receipt.get("status") != "ok":
                return {
                    "status": "failed",
                    "error": receipt.get("error") or f"evaluator exit {p.returncode}",
                    "diff_sha256": diff_sha,
                    "stderr_tail": (p.stderr or "")[-2000:],
                }

            score = float(receipt.get("score", receipt.get("metric_value", receipt.get("val_bpb"))))
            receipt.update({
                "status": receipt.get("status") or "ok",
                "metric_value": score,
                "val_bpb": score,
                "score": score,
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
