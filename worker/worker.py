#!/usr/bin/env python3
"""SCDO autoresearch sandbox worker (stdlib only) with multi-track adapters.

Loop: POST /api/v1/workers/lease -> dispatch to track adapter -> POST receipt.

Env:
  COORD_URL          default http://127.0.0.1:8787
  COORD_WORKER_TOKEN Bearer token issued for this worker (required when coordinator auth is on)
  WORKER_ID          default hostname
  WORKER_OPERATOR    optional operator tag (coordinator avoids same-operator verification)
  WORKER_TRACKS      comma-separated tracks this node can run
                     (default: autoresearch). Examples:
                       SCDO-ASUS: autoresearch,kernelbench,openevolve
                       SCDO-MAC:  autoresearch-mlx
  AUTORESEARCH_REPO  pinned karpathy/autoresearch checkout
  AUTORESEARCH_MLX_REPO  optional MLX port checkout
  DATASET_CACHE      host dir with ~/.cache/autoresearch contents
  DATASET_HASH       sha256 manifest the worker claims to hold
  IMAGE              default scdo-autoresearch-worker:v1
  GPUS               default "device=0"
  JOB_TIMEOUT        seconds, default 3600
  WORKER_DRY_RUN=1   no docker; simulate / dry-run adapters
  WORKER_NATIVE=1    no docker; run fixed-step on host GPU
                     requires WORKER_ALLOW_UNSANDBOXED=1 (trusted candidates only)
  WORKER_ALLOW_UNSANDBOXED=1
                     explicit opt-in for WORKER_NATIVE host execution
  WORKER_ALLOW_HOST_EVALUATOR=1
                     explicit opt-in for kernelbench/openevolve host evaluators
  WORKER_PYTHON      optional python for native runs
  WORKER_ONCE=1      lease at most one job then exit
  WORKER_GPU_NAME    optional GPU label advertised to the pool
  WORKER_VRAM_GB     optional VRAM capacity advertised at registration
  WORKER_PAYOUT_ADDRESS  optional SCDO payout address (0x…); never a private key
"""
import hashlib
import json
import os
import socket
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from tracks import ALL_TRACKS, get_adapter  # noqa: E402
from tracks.base import TrackError  # noqa: E402


def post(url, body, token=None):
    headers = {"Content-Type": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme not in ("http", "https"):
        raise ValueError(f"COORD_URL must be http or https, got {parsed.scheme!r}")
    req = urllib.request.Request(url, data=json.dumps(body).encode(), method="POST",
                                 headers=headers)
    with urllib.request.urlopen(req, timeout=30) as r:  # nosec B310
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


def parse_tracks_env(raw):
    if not raw or not raw.strip():
        return ["autoresearch"]
    return [t.strip() for t in raw.split(",") if t.strip()]


def register_with_pool(cfg):
    """Advertise this GPU to the coordinator pool. Best-effort: a 404 is ignored."""
    body = {
        "worker_id": cfg["worker_id"],
        "tracks": cfg["tracks"],
    }
    if cfg.get("operator"):
        body["operator"] = cfg["operator"]
    if cfg.get("gpu_name"):
        body["gpu_name"] = cfg["gpu_name"]
    if cfg.get("vram_gb") is not None:
        body["vram_gb"] = cfg["vram_gb"]
    if cfg.get("payout_address"):
        body["payout_address"] = cfg["payout_address"]
    try:
        return post(cfg["coord"] + "/api/v1/workers/register", body, token=cfg.get("token"))
    except urllib.error.HTTPError as e:
        if e.code == 404:
            print("coordinator has no pool register endpoint; continuing with lease-only join", flush=True)
            return None
        raise


def run_job(job, cfg):
    track = job.get("track") or "autoresearch"
    if track not in cfg["tracks"]:
        return {
            "status": "failed",
            "error": f"worker does not support track {track!r} (supported={cfg['tracks']})",
            "diff_sha256": job.get("diff_sha256"),
        }
    try:
        adapter = get_adapter(track)
    except TrackError as e:
        return {"status": "failed", "error": str(e), "diff_sha256": job.get("diff_sha256")}
    return adapter.run(job, cfg)


def main():
    tracks = parse_tracks_env(os.environ.get("WORKER_TRACKS", "autoresearch"))
    unknown = [t for t in tracks if t not in ALL_TRACKS]
    if unknown:
        sys.exit(f"WORKER_TRACKS has unknown tracks: {unknown}; known={list(ALL_TRACKS)}")

    cfg = {
        "coord": os.environ.get("COORD_URL", "http://127.0.0.1:8787").rstrip("/"),
        "worker_id": os.environ.get("WORKER_ID", socket.gethostname()),
        "operator": os.environ.get("WORKER_OPERATOR"),
        "tracks": tracks,
        "repo": os.environ.get("AUTORESEARCH_REPO", ""),
        "mlx_repo": os.environ.get("AUTORESEARCH_MLX_REPO", ""),
        "dataset_cache": os.environ.get("DATASET_CACHE", os.path.expanduser("~/.cache/autoresearch")),
        "dataset_hash": os.environ.get("DATASET_HASH"),
        "image": os.environ.get("IMAGE", "scdo-autoresearch-worker:v1"),
        "gpus": os.environ.get("GPUS", "device=0"),
        "memory": os.environ.get("MEMORY_LIMIT", "24g"),
        "pids": os.environ.get("PIDS_LIMIT", "4096"),
        "timeout": int(os.environ.get("JOB_TIMEOUT", "3600")),
        "dry_run": os.environ.get("WORKER_DRY_RUN") == "1",
        "native": os.environ.get("WORKER_NATIVE") == "1",
        "allow_unsandboxed": os.environ.get("WORKER_ALLOW_UNSANDBOXED") == "1",
        "allow_host_evaluator": os.environ.get("WORKER_ALLOW_HOST_EVALUATOR") == "1",
        "python": os.environ.get("WORKER_PYTHON"),
        "once": os.environ.get("WORKER_ONCE") == "1",
        "poll": float(os.environ.get("POLL_SECONDS", "15")),
        "token": os.environ.get("COORD_WORKER_TOKEN") or os.environ.get("COORD_API_KEY"),
        "gpu_name": os.environ.get("WORKER_GPU_NAME") or os.environ.get("GPU_NAME"),
        "vram_gb": os.environ.get("WORKER_VRAM_GB"),
        "payout_address": os.environ.get("WORKER_PAYOUT_ADDRESS"),
    }
    if cfg["vram_gb"] is not None:
        try:
            cfg["vram_gb"] = float(cfg["vram_gb"])
        except ValueError:
            sys.exit("WORKER_VRAM_GB must be a number")
    if cfg["native"] and not cfg["allow_unsandboxed"]:
        sys.exit(
            "WORKER_NATIVE=1 runs candidate training code on the host. "
            "Set WORKER_ALLOW_UNSANDBOXED=1 only for trusted candidates, or use Docker mode."
        )
    # Classic autoresearch still requires a repo unless this worker only runs other tracks.
    if "autoresearch" in tracks:
        if not cfg["repo"] or not os.path.isfile(os.path.join(cfg["repo"], "train.py")):
            sys.exit("AUTORESEARCH_REPO must point to a pinned karpathy/autoresearch checkout")

    try:
        registered = register_with_pool(cfg)
        if registered:
            print(
                f"registered worker {cfg['worker_id']} tracks={cfg['tracks']} "
                f"gpu={registered.get('gpu_name')}",
                flush=True,
            )
    except (urllib.error.URLError, OSError, urllib.error.HTTPError) as e:
        print(f"pool registration failed: {e}", flush=True)
        if cfg["once"]:
            return 1

    while True:
        body = {
            "worker_id": cfg["worker_id"],
            "lease_seconds": cfg["timeout"] + 600,
            "tracks": cfg["tracks"],
        }
        if cfg["operator"]:
            body["operator"] = cfg["operator"]
        if cfg.get("gpu_name"):
            body["gpu_name"] = cfg["gpu_name"]
        try:
            lease = post(cfg["coord"] + "/api/v1/workers/lease", body, token=cfg.get("token"))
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
        track = job.get("track") or "autoresearch"
        print(
            f"leased {job['kind']} job {job['id']} track={track} (campaign {job['campaign_id']})",
            flush=True,
        )
        if cfg["dataset_hash"] and job.get("dataset_hash") and job["dataset_hash"] != cfg["dataset_hash"]:
            # Only enforce dataset hash for autoresearch-family tracks
            if track in ("autoresearch", "autoresearch-mlx"):
                receipt = {"status": "failed", "error": "dataset_hash mismatch on worker"}
            else:
                receipt = run_job(job, cfg)
        else:
            receipt = run_job(job, cfg)
        receipt["worker_id"] = cfg["worker_id"]
        res = post(
            f"{cfg['coord']}/api/v1/jobs/{job['id']}/result",
            {"worker_id": cfg["worker_id"], "receipt": receipt},
            token=cfg.get("token"),
        )
        print(json.dumps(res, indent=2), flush=True)
        if cfg["once"]:
            return 0


if __name__ == "__main__":
    sys.exit(main())
