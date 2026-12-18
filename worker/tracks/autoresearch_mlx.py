"""Apple Silicon MLX port of autoresearch (val_bpb, minimize).

Env:
  AUTORESEARCH_MLX_REPO  checkout of an MLX autoresearch port (must contain train.py)
  WORKER_DRY_RUN=1       simulate receipt without invoking MLX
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

from .base import TrackAdapter, TrackError, apply_diff, parse_receipt_line


class AutoresearchMlxAdapter(TrackAdapter):
    name = "autoresearch-mlx"
    default_metric_name = "val_bpb"
    default_metric_direction = "minimize"

    def run(self, job: Dict[str, Any], cfg: Dict[str, Any]) -> Dict[str, Any]:
        track_cfg = job.get("track_config") or {}
        if isinstance(track_cfg, str):
            track_cfg = json.loads(track_cfg or "{}")

        repo = (
            track_cfg.get("repo")
            or cfg.get("mlx_repo")
            or os.environ.get("AUTORESEARCH_MLX_REPO")
            or cfg.get("repo")
            or ""
        )
        dry = bool(cfg.get("dry_run")) or os.environ.get("WORKER_DRY_RUN") == "1"

        if not dry and (not repo or not os.path.isfile(os.path.join(repo, "train.py"))):
            return {
                "status": "failed",
                "error": "AUTORESEARCH_MLX_REPO must point to an MLX autoresearch checkout with train.py",
                "diff_sha256": job.get("diff_sha256"),
            }

        tmp = tempfile.mkdtemp(prefix=f"scdo-mlx-job{job['id']}-")
        t0 = time.time()
        try:
            if dry and (not repo or not os.path.isfile(os.path.join(repo, "train.py"))):
                val = 0.997900 - (int(job.get("seed", 42)) % 7) * 1e-6
                bump = (int(hashlib.sha256((job.get("diff") or "").encode()).hexdigest()[:6], 16) % 1000) * 1e-7
                metric = round(val - bump, 6)
                receipt = {
                    "schema": "scdo-autoresearch-receipt/v1",
                    "status": "ok",
                    "error": None,
                    "val_bpb": metric,
                    "metric_value": metric,
                    "steps_completed": int(job["fixed_steps"]),
                    "fixed_steps": int(job["fixed_steps"]),
                    "seed": int(job.get("seed", 42)),
                    "diff_sha256": hashlib.sha256((job.get("diff") or "").encode()).hexdigest(),
                    "gpu_name": "mlx-dry-run",
                    "wall_seconds": round(time.time() - t0, 3),
                    "dry_run": True,
                    "backend": "mlx",
                }
                return self.normalize_receipt(receipt, job)

            workdir = os.path.join(tmp, "repo")
            shutil.copytree(
                repo, workdir, ignore=shutil.ignore_patterns(".git", ".venv", "__pycache__")
            )
            difffile = os.path.join(tmp, "candidate.diff")
            with open(difffile, "w", encoding="utf-8") as f:
                f.write(job.get("diff") or "")
            try:
                apply_diff(workdir, job.get("diff") or "")
            except TrackError as e:
                return {"status": "failed", "error": str(e), "diff_sha256": job["diff_sha256"]}

            env = dict(
                os.environ,
                AUTORESEARCH_DIR=workdir,
                FIXED_STEPS=str(job["fixed_steps"]),
                SEED=str(job["seed"]),
                DIFF_FILE=difffile,
                SCDO_TRACK="autoresearch-mlx",
            )
            if dry:
                env["AUTORESEARCH_DRY_RUN"] = "1"
                runner = os.path.join(
                    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                    "run_fixed_step.py",
                )
                cmd = [sys.executable, runner]
            else:
                env.pop("AUTORESEARCH_DRY_RUN", None)
                train_py = os.path.join(workdir, "train.py")
                cmd = [cfg.get("python") or sys.executable, train_py]

            print(f"+ mlx {' '.join(cmd)} FIXED_STEPS={job['fixed_steps']}", flush=True)
            p = subprocess.run(
                cmd, env=env, capture_output=True, text=True,
                timeout=cfg["timeout"], cwd=workdir,
            )
            receipt = parse_receipt_line(p.stdout)
            if receipt is None:
                m = re.search(r"^val_bpb:\s+([0-9]*\.?[0-9]+)\s*$", p.stdout or "", re.M)
                if not m:
                    return {
                        "status": "failed",
                        "error": f"no MLX receipt (exit {p.returncode})",
                        "stderr_tail": (p.stderr or "")[-2000:],
                        "diff_sha256": job["diff_sha256"],
                    }
                receipt = {
                    "schema": "scdo-autoresearch-receipt/v1",
                    "status": "ok" if p.returncode == 0 else "failed",
                    "val_bpb": float(m.group(1)),
                    "steps_completed": int(job["fixed_steps"]),
                    "diff_sha256": hashlib.sha256((job.get("diff") or "").encode()).hexdigest(),
                    "gpu_name": "mlx",
                    "wall_seconds": round(time.time() - t0, 3),
                    "dry_run": dry,
                    "backend": "mlx",
                }
            receipt["worker_diff_sha256"] = receipt.get("diff_sha256")
            receipt["diff_sha256"] = hashlib.sha256(
                (job.get("diff") or "").encode()
            ).hexdigest()
            receipt["backend"] = "mlx"
            return self.normalize_receipt(receipt, job)
        except subprocess.TimeoutExpired:
            return {
                "status": "failed",
                "error": f"timeout after {cfg['timeout']}s",
                "diff_sha256": job["diff_sha256"],
            }
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
