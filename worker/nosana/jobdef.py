"""Build Nosana job definitions for coordinator TRAIN and VERIFY jobs.

Each call returns one Nosana job with a single ``container/run`` op. A
VERIFY job is a second document that replays the same image, command, seed,
diff, step budget, dataset, and resource limits. It is not a second op in
the TRAIN job, and it does not ``depends_on`` the trainer, so Nosana can
schedule it on a different GPU node.
"""
from __future__ import annotations

import base64
import copy
import hashlib
import json
import re
from typing import Any, Dict, Mapping, Optional

from .config import NosanaConfig
from .errors import NosanaError
from .profiles import PROFILES
from .schema import (
    JOB_TYPE,
    JOB_VERSION,
    KINDS,
    OP_TYPE,
    RESULT_SPECS,
    SCHEMA_ID,
    validate_job_definition,
)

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
    "SCDO_LIVE",
    "SCDO_TRACK_CONFIG",
    "SCDO_TRACK_CONFIG_B64",
})


def parse_int(value: Any, name: str) -> int:
    if isinstance(value, bool):
        raise NosanaError(f"{name} must be an integer")
    if isinstance(value, int):
        return value
    if isinstance(value, str) and _INT.fullmatch(value.strip()):
        return int(value.strip())
    raise NosanaError(f"{name} must be an integer")


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def definition_sha256(definition: Mapping[str, Any]) -> str:
    blob = json.dumps(definition, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def dumps(definition: Mapping[str, Any]) -> str:
    return json.dumps(definition, indent=2) + "\n"


def parse_track_config(raw: Any) -> Dict[str, Any]:
    if raw is None or raw == "":
        return {}
    if isinstance(raw, dict):
        return dict(raw)
    if isinstance(raw, str):
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise NosanaError(f"track_config is not JSON: {exc}") from exc
        if not isinstance(parsed, dict):
            raise NosanaError("track_config must be a JSON object")
        return parsed
    raise NosanaError("track_config must be a JSON object")


def _timeout_seconds(job: Mapping[str, Any], track_cfg: Mapping[str, Any], config: NosanaConfig) -> int:
    for source, name in (
        (job.get("timeout_seconds"), "timeout_seconds"),
        (job.get("timeout"), "timeout"),
        (track_cfg.get("timeout_seconds"), "track_config.timeout_seconds"),
        (track_cfg.get("timeout"), "track_config.timeout"),
    ):
        if source is not None:
            value = parse_int(source, name)
            if value <= 0:
                raise NosanaError(f"{name} must be > 0")
            return value
    if config.timeout_seconds <= 0:
        raise NosanaError("timeout must be > 0")
    return config.timeout_seconds


def _resources(track_cfg: Mapping[str, Any], profile: Mapping[str, Any], config: NosanaConfig) -> list:
    resources = []
    hf_repo = track_cfg.get("hf_repo") or config.hf_repo
    if hf_repo:
        target = track_cfg.get("hf_target") or profile["dataset_target"]
        resources.append({"type": "HF", "repo": str(hf_repo), "target": str(target)})
    extra = track_cfg.get("resources") or []
    if not isinstance(extra, list):
        raise NosanaError("track_config.resources must be a list")
    resources.extend(extra)
    return resources


def _cmd(track_cfg: Mapping[str, Any], profile: Mapping[str, Any]) -> list:
    cmd = track_cfg.get("cmd") or profile["cmd"]
    if isinstance(cmd, str):
        cmd = ["python", cmd] if cmd.endswith(".py") else ["sh", "-c", cmd]
    if not isinstance(cmd, list):
        raise NosanaError("cmd must be a list of strings")
    return [str(part) for part in cmd]


def _expose(track_cfg: Mapping[str, Any], config: NosanaConfig) -> Optional[Any]:
    if "expose" in track_cfg:
        expose = track_cfg["expose"]
    else:
        expose = config.expose
    if expose is None:
        return None
    if isinstance(expose, list):
        return [parse_int(port, "expose") for port in expose]
    return parse_int(expose, "expose")


_ADAPTER_TRACK_KEYS = frozenset({
    "evaluator",
    "target_file",
    "raw_file",
    "repo",
    "problem",
    "problem_dir",
    "baseline_src",
    "timeout",
    "timeout_seconds",
    "metric_direction",
    "env",
})


def _adapter_track_config(track_cfg: Mapping[str, Any]) -> Dict[str, Any]:
    """Subset of track_config the in-container adapter needs.

    Image, GPU, HF repo, and extra_env already live on the job definition.
    Keeping those out of SCDO_TRACK_CONFIG avoids duplicating resource URLs
    that the schema checks separately.
    """
    cleaned: Dict[str, Any] = {}
    for key, value in track_cfg.items():
        if key not in _ADAPTER_TRACK_KEYS:
            continue
        cleaned[key] = value
    return cleaned


def _extra_env(track_cfg: Mapping[str, Any]) -> Dict[str, str]:
    raw = track_cfg.get("extra_env") or {}
    if not isinstance(raw, dict):
        raise NosanaError("track_config.extra_env must be an object")
    cleaned: Dict[str, str] = {}
    for key, val in raw.items():
        if not isinstance(key, str) or not key:
            raise NosanaError("extra_env names must be strings")
        if key in _RESERVED_ENV:
            raise NosanaError(f"extra_env cannot override {key}")
        if isinstance(val, bool) or not isinstance(val, (str, int, float)):
            raise NosanaError(f"extra_env.{key} must be a string or number")
        cleaned[key] = val if isinstance(val, str) else str(val)
    return cleaned


def normalize_job(job: Mapping[str, Any], config: Optional[NosanaConfig] = None) -> Dict[str, Any]:
    """Return the canonical fields a job definition is built from."""
    if not isinstance(job, Mapping):
        raise NosanaError("job must be an object")
    config = config or NosanaConfig()
    kind = job.get("kind")
    if kind not in KINDS:
        raise NosanaError(f"kind must be one of {KINDS}")
    track = str(job.get("track") or "autoresearch").strip()
    profile = PROFILES.get(track)
    if profile is None:
        known = ", ".join(PROFILES)
        raise NosanaError(f"unknown track {track!r}; known tracks: {known}")
    if "seed" not in job or job.get("seed") is None:
        raise NosanaError("missing seed")
    seed = parse_int(job.get("seed"), "seed")
    if seed < 0:
        raise NosanaError("seed must be >= 0")
    if "fixed_steps" not in job or job.get("fixed_steps") is None:
        raise NosanaError("missing fixed_steps")
    fixed_steps = parse_int(job.get("fixed_steps"), "fixed_steps")
    if fixed_steps <= 0:
        raise NosanaError("fixed_steps must be > 0")
    dataset_hash = job.get("dataset_hash")
    if not isinstance(dataset_hash, str) or not dataset_hash.strip():
        raise NosanaError("missing dataset_hash")
    diff = job.get("diff", "")
    if not isinstance(diff, str):
        raise NosanaError("diff must be a string")
    diff_sha = sha256_text(diff)
    supplied = job.get("diff_sha256")
    if supplied is not None and supplied != diff_sha:
        raise NosanaError("diff_sha256 does not match diff")

    track_cfg = parse_track_config(job.get("track_config"))
    timeout_seconds = _timeout_seconds(job, track_cfg, config)
    if "gpu" in track_cfg:
        gpu = bool(track_cfg["gpu"])
    else:
        gpu = bool(profile["gpu"])
    if "required_vram" in track_cfg:
        required_vram = parse_int(track_cfg["required_vram"], "required_vram")
    elif gpu:
        required_vram = int(profile["required_vram"])
    else:
        required_vram = 0
    if gpu and required_vram < 1:
        raise NosanaError("gpu jobs require required_vram >= 1")
    if not gpu and required_vram != 0:
        raise NosanaError("non-gpu jobs must set required_vram to 0")
    required_ram = parse_int(
        track_cfg.get("required_ram", profile["required_ram"]), "required_ram"
    )
    if required_ram < 1:
        raise NosanaError("required_ram must be >= 1")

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
        raise NosanaError("metric_direction must be minimize or maximize")

    job_id = parse_int(job.get("id", job.get("job_id", 0)), "job id")
    campaign_id = parse_int(job.get("campaign_id", 0), "campaign_id")
    if job_id < 0 or campaign_id < 0:
        raise NosanaError("job id and campaign_id must be >= 0")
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
        "required_vram": required_vram,
        "required_ram": required_ram,
        # @nosana/cli 1.0.133 rejects ops[].args.shm_size. Keep it opt-in.
        "shm_size": str(track_cfg["shm_size"]) if track_cfg.get("shm_size") else None,
        "image": image,
        "cmd": _cmd(track_cfg, profile),
        "work_dir": str(track_cfg.get("work_dir") or profile["work_dir"]),
        "expose": _expose(track_cfg, config),
        "resources": _resources(track_cfg, profile, config),
        "extra_env": _extra_env(track_cfg),
        "track_config": track_cfg,
        "metric_name": metric_name,
        "metric_direction": metric_direction,
        "job_id": job_id,
        "campaign_id": campaign_id,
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
    track_json = json.dumps(
        _adapter_track_config(norm.get("track_config") or {}),
        sort_keys=True,
        separators=(",", ":"),
    )
    # Raw JSON stays for older images. Base64 survives Nosana env quote mangling.
    env["SCDO_TRACK_CONFIG"] = track_json
    env["SCDO_TRACK_CONFIG_B64"] = base64.b64encode(track_json.encode("utf-8")).decode("ascii")
    env.update(norm["extra_env"])
    if "SCDO_SIMULATE" in env:
        raise NosanaError("job definitions must not set SCDO_SIMULATE")
    if "SCDO_LIVE" in env:
        raise NosanaError("job definitions must not set SCDO_LIVE")
    return {key: env[key] for key in sorted(env)}


def build_job_definition(
    job: Mapping[str, Any],
    config: Optional[NosanaConfig] = None,
) -> Dict[str, Any]:
    """Build one validated Nosana job definition for a TRAIN or VERIFY job."""
    config = config or NosanaConfig()
    norm = normalize_job(job, config)
    env = _env(norm)
    args: Dict[str, Any] = {
        "image": norm["image"],
        "cmd": list(norm["cmd"]),
        "env": env,
        "gpu": norm["gpu"],
        "resources": norm["resources"],
    }
    if norm.get("shm_size"):
        args["shm_size"] = norm["shm_size"]
    if norm["expose"] is not None:
        args["expose"] = norm["expose"]
    definition = {
        "version": JOB_VERSION,
        "type": JOB_TYPE,
        "meta": {
            "trigger": config.trigger,
            "system_resources": {
                "required_vram": norm["required_vram"],
                "required_ram": norm["required_ram"],
            },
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
        "global": {
            "image": norm["image"],
            "gpu": norm["gpu"],
            "env": dict(env),
            "work_dir": norm["work_dir"],
        },
        "ops": [
            {
                "id": f"scdo-{norm['kind'].lower()}-{norm['job_id']}",
                "type": OP_TYPE,
                "args": args,
                "results": copy.deepcopy(RESULT_SPECS),
            }
        ],
    }
    validate_job_definition(definition)
    return definition


def _env_replay(env: Mapping[str, str]) -> Dict[str, str]:
    """Env that must match for VERIFY to be a replay of TRAIN."""
    skip = {"SCDO_KIND", "SCDO_JOB_ID"}
    return {key: val for key, val in env.items() if key not in skip}


def assert_independent(train_def: Mapping[str, Any], verify_def: Mapping[str, Any]) -> None:
    """Raise unless ``verify_def`` is an independent replay of ``train_def``.

    Independence means two documents, two op ids, the same deterministic
    inputs, and no ``depends_on`` edge that would pin verification to the
    training node.
    """
    if train_def is verify_def:
        raise NosanaError("TRAIN and VERIFY must be separate job definitions")
    validate_job_definition(train_def)
    validate_job_definition(verify_def)
    train = train_def["meta"]["scdo"]
    verify = verify_def["meta"]["scdo"]
    if train["kind"] != "TRAIN" or verify["kind"] != "VERIFY":
        raise NosanaError("expected one TRAIN definition and one VERIFY definition")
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
            raise NosanaError(
                f"VERIFY {field} {verify[field]!r} != TRAIN {field} {train[field]!r}"
            )
    train_op = train_def["ops"][0]
    verify_op = verify_def["ops"][0]
    if train_op["id"] == verify_op["id"]:
        raise NosanaError("TRAIN and VERIFY op ids must differ")
    for field in ("image", "cmd", "gpu", "resources", "shm_size"):
        if train_op["args"].get(field) != verify_op["args"].get(field):
            raise NosanaError(f"VERIFY args.{field} does not replay TRAIN")
    if train_op["args"].get("expose") != verify_op["args"].get("expose"):
        raise NosanaError("VERIFY args.expose does not replay TRAIN")
    if _env_replay(train_op["args"]["env"]) != _env_replay(verify_op["args"]["env"]):
        raise NosanaError("VERIFY environment does not replay TRAIN seed, diff, and steps")
    if train_op["args"]["env"]["SCDO_KIND"] != "TRAIN" or verify_op["args"]["env"]["SCDO_KIND"] != "VERIFY":
        raise NosanaError("SCDO_KIND must be TRAIN on the training job and VERIFY on the other")
    if train_op["results"] != verify_op["results"]:
        raise NosanaError("VERIFY results contract differs from TRAIN")
    if train_def["meta"]["system_resources"] != verify_def["meta"]["system_resources"]:
        raise NosanaError("VERIFY resource limits differ from TRAIN")
    for op in (train_op, verify_op):
        execution = op.get("execution") or {}
        if execution.get("depends_on"):
            raise NosanaError("independent VERIFY must not depend_on the TRAIN op")
