"""Classic karpathy/autoresearch track (Docker or WORKER_NATIVE=1 fixed-step runner)."""
from __future__ import annotations

import hashlib
import os
import shutil
import subprocess
import sys
import tempfile
from typing import Any, Dict

from .base import TrackAdapter, TrackError, apply_diff, parse_receipt_line
from .isolation import require_native_opt_in

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUNNER = os.path.join(HERE, "run_fixed_step.py")


def _docker_cmd(job: Dict[str, Any], workdir: str, difffile: str, cfg: Dict[str, Any]) -> list:
    return [
        "docker", "run", "--rm",
        "--gpus", cfg["gpus"],
        "--network=none",
        "--read-only",
        "--tmpfs", "/tmp:rw,exec,size=8g",  # nosec B108
        "--memory", cfg["memory"],
        "--memory-swap", cfg["memory"],
        "--pids-limit", cfg["pids"],
        "--shm-size", "1g",
        "--cap-drop=ALL",
        "--security-opt", "no-new-privileges",
        "-v", f"{workdir}:/workspace:ro",
        "-v", f"{cfg['dataset_cache']}:/root/.cache/autoresearch:ro",
        "-v", f"{RUNNER}:/opt/scdo/run_fixed_step.py:ro",
        "-v", f"{difffile}:/opt/scdo/candidate.diff:ro",
        "-e", "AUTORESEARCH_DIR=/workspace",
        "-e", f"FIXED_STEPS={job['fixed_steps']}",
        "-e", f"SEED={job['seed']}",
        "-e", "DIFF_FILE=/opt/scdo/candidate.diff",
        "-e", "HOME=/tmp",
        "-e", "TORCHINDUCTOR_CACHE_DIR=/tmp/inductor",
        "-e", "TRITON_CACHE_DIR=/tmp/triton",
        "-e", "HF_HOME=/tmp/hf",
        "-e", "HF_HUB_OFFLINE=1",
        cfg["image"],
        "python", "/opt/scdo/run_fixed_step.py",
    ]


class AutoresearchAdapter(TrackAdapter):
    name = "autoresearch"
    default_metric_name = "val_bpb"
    default_metric_direction = "minimize"

    def run(self, job: Dict[str, Any], cfg: Dict[str, Any]) -> Dict[str, Any]:
        repo = cfg.get("repo") or ""
        if not repo or not os.path.isfile(os.path.join(repo, "train.py")):
            return {
                "status": "failed",
                "error": "AUTORESEARCH_REPO must point to a pinned karpathy/autoresearch checkout",
                "diff_sha256": job.get("diff_sha256"),
            }

        tmp = tempfile.mkdtemp(prefix=f"scdo-ar-job{job['id']}-")
        try:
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

            if cfg.get("dry_run"):
                env = dict(
                    os.environ,
                    AUTORESEARCH_DIR=workdir,
                    FIXED_STEPS=str(job["fixed_steps"]),
                    SEED=str(job["seed"]),
                    DIFF_FILE=difffile,
                    AUTORESEARCH_DRY_RUN="1",
                )
                p = subprocess.run(
                    [sys.executable, RUNNER],
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=cfg["timeout"],
                )
            elif cfg.get("native"):
                try:
                    require_native_opt_in(cfg)
                except TrackError as e:
                    return {"status": "failed", "error": str(e), "diff_sha256": job.get("diff_sha256")}
                env = dict(
                    os.environ,
                    AUTORESEARCH_DIR=workdir,
                    FIXED_STEPS=str(job["fixed_steps"]),
                    SEED=str(job["seed"]),
                    DIFF_FILE=difffile,
                )
                env.pop("AUTORESEARCH_DRY_RUN", None)
                py = cfg.get("python") or sys.executable
                print(
                    f"+ native {py} {RUNNER} FIXED_STEPS={job['fixed_steps']} SEED={job['seed']}",
                    flush=True,
                )
                p = subprocess.run(
                    [py, RUNNER],
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=cfg["timeout"],
                    cwd=workdir,
                )
            else:
                cmd = _docker_cmd(job, workdir, difffile, cfg)
                print("+ " + " ".join(cmd), flush=True)
                try:
                    p = subprocess.run(cmd, capture_output=True, text=True, timeout=cfg["timeout"])
                except subprocess.TimeoutExpired:
                    subprocess.run(
                        ["docker", "kill", f"scdo-job{job['id']}"], capture_output=True
                    )
                    return {
                        "status": "failed",
                        "error": f"timeout after {cfg['timeout']}s",
                        "diff_sha256": job["diff_sha256"],
                    }

            receipt = parse_receipt_line(p.stdout)
            if receipt is None:
                return {
                    "status": "failed",
                    "error": f"no receipt (exit {p.returncode})",
                    "stderr_tail": (p.stderr or "")[-2000:],
                    "diff_sha256": job["diff_sha256"],
                }
            receipt["worker_diff_sha256"] = receipt.get("diff_sha256")
            receipt["diff_sha256"] = hashlib.sha256(
                (job.get("diff") or "").encode()
            ).hexdigest()
            return self.normalize_receipt(receipt, job)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
