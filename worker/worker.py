#!/usr/bin/env python3
"""SCDO autoresearch sandbox worker (stdlib only).

Loop: POST /api/v1/workers/lease -> apply candidate train.py diff in a temp copy of the
pinned autoresearch checkout -> run run_fixed_step.py inside a locked-down Docker container
-> POST receipt to /api/v1/jobs/{job_id}/result.

Sandbox: --network=none, --read-only rootfs, dataset cache mounted read-only, repo mounted
read-only, tmpfs for /tmp (torch.compile / inductor caches), memory / pids / shm caps,
wall-clock timeout (upstream program.md treats >10 min as failure; fixed-step runs on slow
consumer GPUs need a larger cap, default 3600 s).

Env:
  COORD_URL          default http://127.0.0.1:8787
  WORKER_ID          default hostname
  WORKER_OPERATOR    optional operator tag (coordinator avoids same-operator verification)
  AUTORESEARCH_REPO  pinned karpathy/autoresearch checkout (read by worker, copied per job)
  DATASET_CACHE      host dir with ~/.cache/autoresearch contents (data/ + tokenizer/)
  DATASET_HASH       sha256 manifest the worker claims to hold (refuse jobs with other hash)
  IMAGE              default scdo-autoresearch-worker:v1
  GPUS               default "device=0"
  JOB_TIMEOUT        seconds, default 3600
  WORKER_DRY_RUN=1   no docker; run run_fixed_step.py locally with AUTORESEARCH_DRY_RUN=1
  WORKER_NATIVE=1   no docker; run run_fixed_step.py on host GPU (e.g. Windows without Docker)
  WORKER_PYTHON     optional python for native runs (default sys.executable)
  WORKER_ONCE=1      lease at most one job then exit
"""
import hashlib
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
RUNNER = os.path.join(HERE, "run_fixed_step.py")


def post(url, body):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), method="POST",
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.loads(r.read().decode())


def dataset_manifest_hash(cache_dir):
    """sha256 over sorted 'relpath size sha256' lines of the dataset cache."""
    h = hashlib.sha256()
    lines = []
    for root, _, files in os.walk(cache_dir):
        for fn in files:
            p = os.path.join(root, fn)
            fh = hashlib.sha256()
            with open(p, "rb") as f:
                for c in iter(lambda: f.read(1 << 20), b""):
                    fh.update(c)
            lines.append(f"{os.path.relpath(p, cache_dir)} {os.path.getsize(p)} {fh.hexdigest()}")
    for ln in sorted(lines):
        h.update((ln + "\n").encode())
    return h.hexdigest()


def apply_diff(workdir, diff_text):
    if not diff_text.strip():
        return
    p = subprocess.run(["patch", "-p1", "--batch", "--forward", "-d", workdir],
                       input=diff_text, text=True, capture_output=True)
    if p.returncode != 0:
        # fall back to git-style paths without a/ b/ prefixes
        p2 = subprocess.run(["patch", "-p0", "--batch", "--forward", "-d", workdir],
                            input=diff_text, text=True, capture_output=True)
        if p2.returncode != 0:
            raise RuntimeError(f"diff did not apply: {p.stdout}{p.stderr}{p2.stdout}{p2.stderr}")


def docker_cmd(job, workdir, difffile, cfg):
    return [
        "docker", "run", "--rm",
        "--gpus", cfg["gpus"],
        "--network=none",
        "--read-only",
        "--tmpfs", "/tmp:rw,exec,size=8g",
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


def parse_receipt(stdout):
    for line in reversed(stdout.splitlines()):
        if line.startswith("SCDO_RECEIPT: "):
            return json.loads(line[len("SCDO_RECEIPT: "):])
    return None


def run_job(job, cfg):
    tmp = tempfile.mkdtemp(prefix=f"scdo-job{job['id']}-")
    try:
        workdir = os.path.join(tmp, "repo")
        shutil.copytree(cfg["repo"], workdir, ignore=shutil.ignore_patterns(".git", ".venv", "__pycache__"))
        difffile = os.path.join(tmp, "candidate.diff")
        with open(difffile, "w") as f:
            f.write(job.get("diff") or "")
        try:
            apply_diff(workdir, job.get("diff") or "")
        except RuntimeError as e:
            return {"status": "failed", "error": str(e), "diff_sha256": job["diff_sha256"]}

        if cfg["dry_run"]:
            env = dict(os.environ, AUTORESEARCH_DIR=workdir, FIXED_STEPS=str(job["fixed_steps"]),
                       SEED=str(job["seed"]), DIFF_FILE=difffile, AUTORESEARCH_DRY_RUN="1")
            p = subprocess.run([sys.executable, RUNNER], env=env, capture_output=True, text=True,
                               timeout=cfg["timeout"])
        elif cfg["native"]:
            # Host GPU path for machines without Docker (e.g. Windows ASUS RTX 3060).
            env = dict(os.environ, AUTORESEARCH_DIR=workdir, FIXED_STEPS=str(job["fixed_steps"]),
                       SEED=str(job["seed"]), DIFF_FILE=difffile)
            env.pop("AUTORESEARCH_DRY_RUN", None)
            # Native compat knobs (optional): SCDO_DISABLE_COMPILE, SCDO_DEVICE_BATCH_SIZE, SCDO_ATTN_BACKEND
            py = cfg.get("python") or sys.executable
            print(f"+ native {py} {RUNNER} FIXED_STEPS={job['fixed_steps']} SEED={job['seed']}", flush=True)
            p = subprocess.run([py, RUNNER], env=env, capture_output=True, text=True,
                               timeout=cfg["timeout"], cwd=workdir)
        else:
            cmd = docker_cmd(job, workdir, difffile, cfg)
            print("+ " + " ".join(cmd), flush=True)
            try:
                p = subprocess.run(cmd, capture_output=True, text=True, timeout=cfg["timeout"])
            except subprocess.TimeoutExpired:
                subprocess.run(["docker", "kill", f"scdo-job{job['id']}"], capture_output=True)
                return {"status": "failed", "error": f"timeout after {cfg['timeout']}s",
                        "diff_sha256": job["diff_sha256"]}
        receipt = parse_receipt(p.stdout)
        if receipt is None:
            return {"status": "failed", "error": f"no receipt (exit {p.returncode})",
                    "stderr_tail": p.stderr[-2000:], "diff_sha256": job["diff_sha256"]}
        # the coordinator keys on the job's diff hash; report what we actually hashed
        receipt["worker_diff_sha256"] = receipt.get("diff_sha256")
        receipt["diff_sha256"] = hashlib.sha256((job.get("diff") or "").encode()).hexdigest()
        receipt["job_kind"] = job["kind"]
        return receipt
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main():
    cfg = {
        "coord": os.environ.get("COORD_URL", "http://127.0.0.1:8787").rstrip("/"),
        "worker_id": os.environ.get("WORKER_ID", socket.gethostname()),
        "operator": os.environ.get("WORKER_OPERATOR"),
        "repo": os.environ.get("AUTORESEARCH_REPO", ""),
        "dataset_cache": os.environ.get("DATASET_CACHE", os.path.expanduser("~/.cache/autoresearch")),
        "dataset_hash": os.environ.get("DATASET_HASH"),
        "image": os.environ.get("IMAGE", "scdo-autoresearch-worker:v1"),
        "gpus": os.environ.get("GPUS", "device=0"),
        "memory": os.environ.get("MEMORY_LIMIT", "24g"),
        "pids": os.environ.get("PIDS_LIMIT", "4096"),
        "timeout": int(os.environ.get("JOB_TIMEOUT", "3600")),
        "dry_run": os.environ.get("WORKER_DRY_RUN") == "1",
        "native": os.environ.get("WORKER_NATIVE") == "1",
        "python": os.environ.get("WORKER_PYTHON"),
        "once": os.environ.get("WORKER_ONCE") == "1",
        "poll": float(os.environ.get("POLL_SECONDS", "15")),
    }
    if not cfg["repo"] or not os.path.isfile(os.path.join(cfg["repo"], "train.py")):
        sys.exit("AUTORESEARCH_REPO must point to a pinned karpathy/autoresearch checkout")
    while True:
        body = {"worker_id": cfg["worker_id"], "lease_seconds": cfg["timeout"] + 600}
        if cfg["operator"]:
            body["operator"] = cfg["operator"]
        try:
            lease = post(cfg["coord"] + "/api/v1/workers/lease", body)
        except (urllib.error.URLError, OSError) as e:
            print(f"lease failed: {e}", flush=True)
            if cfg["once"]:
                return 1
            time.sleep(cfg["poll"])
            continue
        job = lease.get("job")
        if not job:
            if cfg["once"]:
                print("no job", flush=True)
                return 0
            time.sleep(cfg["poll"])
            continue
        print(f"leased {job['kind']} job {job['id']} (campaign {job['campaign_id']})", flush=True)
        if cfg["dataset_hash"] and job["dataset_hash"] != cfg["dataset_hash"]:
            receipt = {"status": "failed", "error": "dataset_hash mismatch on worker"}
        else:
            receipt = run_job(job, cfg)
        receipt["worker_id"] = cfg["worker_id"]
        res = post(f"{cfg['coord']}/api/v1/jobs/{job['id']}/result",
                   {"worker_id": cfg["worker_id"], "receipt": receipt})
        print(json.dumps(res, indent=2), flush=True)
        if cfg["once"]:
            return 0


if __name__ == "__main__":
    sys.exit(main())
