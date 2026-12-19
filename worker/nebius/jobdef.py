"""Build Nebius Serverless AI job specs for coordinator TRAIN and VERIFY jobs.

Each call returns one job document. A VERIFY job is a second document that
replays the same image, command, seed, diff, step budget, dataset, and
hardware selector. It is not a follow-on of the TRAIN job, and it does not
name the trainer, so Nebius can schedule it on a different GPU node.
"""
from __future__ import annotations

import base64
import hashlib
import json
import re
from typing import Any, Dict, Mapping, Optional

from .config import NebiusConfig
from .errors import NebiusError
from .profiles import PROFILES
from .schema import JOB_VERSION, KINDS, SCHEMA_ID, validate_job_spec

_INT = re.compile(r"-?\d+")
_RESERVED_ENV = frozenset({
    "SCDO_KIND",
    "SCDO_TRACK",
    "SCDO_SEED",
    "SEED",
    "SCDO_FIXED_STEPS",
    "FIXED_STEPS",
    "SCDO_DATASET_HASH",
    "SCDO_DIFF_SHA256",
    "SCDO_DIFF_B64",
    "SCDO_METRIC_NAME",
    "SCDO_METRIC_DIRECTION",
    "SCDO_TIMEOUT_SECONDS",
    "SCDO_JOB_ID",
    "SCDO_CAMPAIGN_ID",
    "SCDO_SIMULATE",
})


def parse_int(value: Any, name: str) -> int:
    if isinstance(value, bool):
        raise NebiusError(f"{name} must be an integer")
    if isinstance(value, int):
        return value
    if isinstance(value, str) and _INT.fullmatch(value.strip()):
        return int(value.strip())
    raise NebiusError(f"{name} must be an integer")


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def spec_sha256(spec: Mapping[str, Any]) -> str:
    blob = json.dumps(spec, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def dumps(spec: Mapping[str, Any]) -> str:
    return json.dumps(spec, indent=2) + "\n"


def timeout_duration(timeout_seconds: int) -> str:
    """Format seconds as a Nebius CLI duration, at least 5 minutes."""
    if timeout_seconds <= 0:
        raise NebiusError("timeout must be > 0")
    seconds = max(int(timeout_seconds), 300)
    hours, rem = divmod(seconds, 3600)
    minutes, secs = divmod(rem, 60)
    parts = []
    if hours:
        parts.append(f"{hours}h")
    if minutes:
        parts.append(f"{minutes}m")
    if secs:
        parts.append(f"{secs}s")
    return "".join(parts) or "5m"


def parse_track_config(raw: Any) -> Dict[str, Any]:
    if raw is None or raw == "":
        return {}
    if isinstance(raw, dict):
        return dict(raw)
    if isinstance(raw, str):
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise NebiusError(f"track_config is not JSON: {exc}") from exc
        if not isinstance(parsed, dict):
            raise NebiusError("track_config must be a JSON object")
        return parsed
    raise NebiusError("track_config must be a JSON object")


def _timeout_seconds(job: Mapping[str, Any], track_cfg: Mapping[str, Any], config: NebiusConfig) -> int:
    for source, name in (
        (job.get("timeout_seconds"), "timeout_seconds"),
        (job.get("timeout"), "timeout"),
        (track_cfg.get("timeout_seconds"), "track_config.timeout_seconds"),
        (track_cfg.get("timeout"), "track_config.timeout"),
    ):
        if source is not None:
            value = parse_int(source, name)
            if value <= 0:
                raise NebiusError(f"{name} must be > 0")
            return value
    if config.timeout_seconds <= 0:
        raise NebiusError("timeout must be > 0")
    return config.timeout_seconds


def _extra_env(track_cfg: Mapping[str, Any]) -> Dict[str, str]:
    raw = track_cfg.get("extra_env") or {}
    if not isinstance(raw, dict):
        raise NebiusError("track_config.extra_env must be an object")
    cleaned: Dict[str, str] = {}
    for key, val in raw.items():
        if not isinstance(key, str) or not key:
            raise NebiusError("extra_env names must be strings")
        if key in _RESERVED_ENV:
            raise NebiusError(f"extra_env cannot override {key}")
        if isinstance(val, bool) or not isinstance(val, (str, int, float)):
            raise NebiusError(f"extra_env.{key} must be a string or number")
        cleaned[key] = val if isinstance(val, str) else str(val)
    return cleaned


def normalize_job(job: Mapping[str, Any], config: Optional[NebiusConfig] = None) -> Dict[str, Any]:
    """Return the canonical fields a job spec is built from."""
    if not isinstance(job, Mapping):
        raise NebiusError("job must be an object")
    config = config or NebiusConfig()
    kind = job.get("kind")
    if kind not in KINDS:
        raise NebiusError(f"kind must be one of {KINDS}")
    track = str(job.get("track") or "autoresearch").strip()
    profile = PROFILES.get(track)
    if profile is None:
        known = ", ".join(PROFILES)
        raise NebiusError(f"unknown track {track!r}; known tracks: {known}")
    if "seed" not in job or job.get("seed") is None:
        raise NebiusError("missing seed")
    seed = parse_int(job.get("seed"), "seed")
    if seed < 0:
        raise NebiusError("seed must be >= 0")
    if "fixed_steps" not in job or job.get("fixed_steps") is None:
        raise NebiusError("missing fixed_steps")
    fixed_steps = parse_int(job.get("fixed_steps"), "fixed_steps")
    if fixed_steps <= 0:
        raise NebiusError("fixed_steps must be > 0")
    dataset_hash = job.get("dataset_hash")
    if not isinstance(dataset_hash, str) or not dataset_hash.strip():
        raise NebiusError("missing dataset_hash")
    diff = job.get("diff", "")
    if not isinstance(diff, str):
        raise NebiusError("diff must be a string")
    diff_sha = sha256_text(diff)
    supplied = job.get("diff_sha256")
    if supplied is not None and supplied != diff_sha:
        raise NebiusError("diff_sha256 does not match diff")

    track_cfg = parse_track_config(job.get("track_config"))
    timeout_seconds = _timeout_seconds(job, track_cfg, config)
    if "gpu" in track_cfg:
        gpu = bool(track_cfg["gpu"])
    else:
        gpu = bool(profile["gpu"])
    gpu_selector = str(track_cfg.get("gpu_selector") or config.gpu or profile["gpu_selector"])
    cpu_selector = str(track_cfg.get("cpu_selector") or config.cpu or profile["cpu_selector"])
    image = str(track_cfg.get("image") or config.image or profile["image"])
    metric_name = str(
        job.get("metric_name") or track_cfg.get("metric_name") or profile["metric_name"]
    )
    metric_direction = str(
        job.get("metric_direction")
        or track_cfg.get("metric_direction")
        or profile["metric_direction"]
    )
    if metric_direction not in ("minimize", "maximize"):
        raise NebiusError("metric_direction must be minimize or maximize")

    job_id = parse_int(job.get("id", job.get("job_id", 0)), "job id")
    campaign_id = parse_int(job.get("campaign_id", 0), "campaign_id")
    if job_id < 0 or campaign_id < 0:
        raise NebiusError("job id and campaign_id must be >= 0")
    command = str(track_cfg.get("container_command") or profile["container_command"])
    args = str(track_cfg.get("args") or profile["args"])
    return {
        "kind": kind,
        "track": track,
        "seed": seed,
        "fixed_steps": fixed_steps,
        "dataset_hash": dataset_hash,
        "diff": diff,
        "diff_sha256": diff_sha,
        "timeout_seconds": timeout_seconds,
        "gpu": gpu,
        "gpu_selector": gpu_selector,
        "cpu_selector": cpu_selector,
        "image": image,
        "container_command": command,
        "args": args,
        "working_dir": str(track_cfg.get("working_dir") or profile["working_dir"]),
        "shm_size": str(track_cfg.get("shm_size") or config.shm_size or profile["shm_size"]),
        "disk_size": str(track_cfg.get("disk_size") or (config.disk_size if gpu else profile["disk_size"])),
        "extra_env": _extra_env(track_cfg),
        "metric_name": metric_name,
        "metric_direction": metric_direction,
        "job_id": job_id,
        "campaign_id": campaign_id,
        "platform": config.platform,
        "profile": profile,
    }


def _env(norm: Mapping[str, Any]) -> Dict[str, str]:
    diff_b64 = base64.b64encode(norm["diff"].encode("utf-8")).decode("ascii")
    env = {
        "PYTHONUNBUFFERED": "1",
        "SCDO_KIND": norm["kind"],
        "SCDO_TRACK": norm["track"],
        "SCDO_SEED": str(norm["seed"]),
        "SEED": str(norm["seed"]),
        "SCDO_FIXED_STEPS": str(norm["fixed_steps"]),
        "FIXED_STEPS": str(norm["fixed_steps"]),
        "SCDO_DATASET_HASH": norm["dataset_hash"],
        "SCDO_DIFF_SHA256": norm["diff_sha256"],
        "SCDO_DIFF_B64": diff_b64,
        "SCDO_METRIC_NAME": norm["metric_name"],
        "SCDO_METRIC_DIRECTION": norm["metric_direction"],
        "SCDO_TIMEOUT_SECONDS": str(norm["timeout_seconds"]),
        "SCDO_JOB_ID": str(norm["job_id"]),
        "SCDO_CAMPAIGN_ID": str(norm["campaign_id"]),
        "HF_HUB_OFFLINE": "1",
    }
    env.update(norm["extra_env"])
    if "SCDO_SIMULATE" in env:
        raise NebiusError("job specs must not set SCDO_SIMULATE")
    return {key: env[key] for key in sorted(env)}


def job_name(kind: str, job_id: int, diff_sha256: str) -> str:
    return f"scdo-{kind.lower()}-{int(job_id)}-{diff_sha256[:8]}"


def build_job_spec(
    job: Mapping[str, Any],
    config: Optional[NebiusConfig] = None,
) -> Dict[str, Any]:
    """Build one validated Nebius job spec for a TRAIN or VERIFY job."""
    config = config or NebiusConfig()
    norm = normalize_job(job, config)
    env = _env(norm)
    spec: Dict[str, Any] = {
        "version": JOB_VERSION,
        "name": job_name(norm["kind"], norm["job_id"], norm["diff_sha256"]),
        "image": norm["image"],
        "container_command": norm["container_command"],
        "args": norm["args"],
        "env": env,
        "timeout": timeout_duration(norm["timeout_seconds"]),
        "timeout_seconds": norm["timeout_seconds"],
        "working_dir": norm["working_dir"],
        "shm_size": norm["shm_size"],
        "disk_size": norm["disk_size"],
        "meta": {
            "scdo": {
                "schema": SCHEMA_ID,
                "kind": norm["kind"],
                "track": norm["track"],
                "campaign_id": norm["campaign_id"],
                "job_id": norm["job_id"],
                "seed": norm["seed"],
                "fixed_steps": norm["fixed_steps"],
                "dataset_hash": norm["dataset_hash"],
                "diff_sha256": norm["diff_sha256"],
                "metric_name": norm["metric_name"],
                "metric_direction": norm["metric_direction"],
                "timeout_seconds": norm["timeout_seconds"],
                "independent": True,
            },
        },
    }
    if norm["gpu"]:
        spec["gpu"] = norm["gpu_selector"]
    else:
        spec["cpu"] = norm["cpu_selector"]
    if norm["platform"]:
        spec["platform"] = norm["platform"]
    validate_job_spec(spec)
    return spec


def _env_replay(env: Mapping[str, str]) -> Dict[str, str]:
    """Env that must match for VERIFY to be a replay of TRAIN."""
    skip = {"SCDO_KIND", "SCDO_JOB_ID"}
    return {key: val for key, val in env.items() if key not in skip}


def assert_independent(train_spec: Mapping[str, Any], verify_spec: Mapping[str, Any]) -> None:
    """Raise unless ``verify_spec`` is an independent replay of ``train_spec``.

    Independence means two documents, two job names, the same deterministic
    inputs, and no field that would pin verification to the training node.
    """
    if train_spec is verify_spec:
        raise NebiusError("TRAIN and VERIFY must be separate job specs")
    validate_job_spec(train_spec)
    validate_job_spec(verify_spec)
    train = train_spec["meta"]["scdo"]
    verify = verify_spec["meta"]["scdo"]
    if train["kind"] != "TRAIN" or verify["kind"] != "VERIFY":
        raise NebiusError("expected one TRAIN spec and one VERIFY spec")
    for field in (
        "track",
        "seed",
        "fixed_steps",
        "dataset_hash",
        "diff_sha256",
        "metric_name",
        "metric_direction",
        "timeout_seconds",
        "campaign_id",
    ):
        if train[field] != verify[field]:
            raise NebiusError(
                f"VERIFY {field} {verify[field]!r} != TRAIN {field} {train[field]!r}"
            )
    if train_spec["name"] == verify_spec["name"]:
        raise NebiusError("TRAIN and VERIFY job names must differ")
    for field in (
        "image",
        "container_command",
        "args",
        "gpu",
        "cpu",
        "timeout",
        "timeout_seconds",
        "working_dir",
        "shm_size",
        "disk_size",
        "platform",
    ):
        if train_spec.get(field) != verify_spec.get(field):
            raise NebiusError(f"VERIFY {field} does not replay TRAIN")
    if _env_replay(train_spec["env"]) != _env_replay(verify_spec["env"]):
        raise NebiusError("VERIFY environment does not replay TRAIN seed, diff, and steps")
    if train_spec["env"]["SCDO_KIND"] != "TRAIN" or verify_spec["env"]["SCDO_KIND"] != "VERIFY":
        raise NebiusError("SCDO_KIND must be TRAIN on the training job and VERIFY on the other")
    blob = json.dumps({"train": train_spec, "verify": verify_spec})
    for needle in ("depends_on", "parent_job", "train_job_id", "after_train"):
        if needle in blob:
            raise NebiusError("independent VERIFY must not link to the TRAIN job")
