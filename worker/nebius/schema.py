"""Nebius Serverless AI job spec used by this backend.

The builder emits one document per coordinator job. Validation checks the
fields this package generates and the live CLI consumes: name, image,
container command, args, env, GPU or CPU selector, timeout, and
``meta.scdo``. Secrets, private addresses, and simulation flags are rejected
before a spec can be posted.
"""
from __future__ import annotations

import base64
import hashlib
import re
from typing import Any, Dict

from .errors import NebiusError

JOB_VERSION = "0.1"
SCHEMA_ID = "scdo-nebius-job/v1"
RECEIPT_SCHEMA = "scdo-nebius-receipt/v1"
KINDS = ("TRAIN", "VERIFY")

TOP_LEVEL_KEYS = frozenset({
    "version",
    "name",
    "image",
    "container_command",
    "args",
    "env",
    "gpu",
    "cpu",
    "timeout",
    "timeout_seconds",
    "working_dir",
    "shm_size",
    "disk_size",
    "platform",
    "meta",
})
META_KEYS = frozenset({"scdo"})
SCDO_KEYS = frozenset({
    "schema",
    "kind",
    "track",
    "campaign_id",
    "job_id",
    "seed",
    "fixed_steps",
    "dataset_hash",
    "diff_sha256",
    "metric_name",
    "metric_direction",
    "timeout_seconds",
    "independent",
})

_NAME = re.compile(r"^[a-z][a-z0-9-]{1,62}$")
_SHA256 = re.compile(r"^[a-f0-9]{64}$")
_TIMEOUT = re.compile(r"^(?:[1-9]\d*h)?(?:[1-9]\d*m)?(?:[1-9]\d*s)?$")
_QUANTITY = re.compile(r"^[1-9]\d*(?:Gi|Mi|Ti)$")
_GPU = re.compile(r"^[a-z0-9]+(?::[1-9]\d*)?$")
_CPU = re.compile(r"^(?:amd|intel):[1-9]\d*$")
_PRIVATE_HOST = re.compile(
    r"(?:^|//|@)(?:127\.0\.0\.1|localhost"
    r"|10\.\d{1,3}\.\d{1,3}\.\d{1,3}"
    r"|192\.168\.\d{1,3}\.\d{1,3}"
    r"|172\.(?:1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3})"
    r"(?::\d+)?(?:/|$)",
    re.IGNORECASE,
)
_CRED_IN_REF = re.compile(r":[^/@\s]+@")
_SECRET_KEY = re.compile(
    r"(SECRET|PRIVATE_KEY|API_TOKEN|API_KEY|PASSWORD|CREDENTIAL|BEGIN PRIVATE|IAM_TOKEN|AUTH_TOKEN)",
    re.IGNORECASE,
)
_PEM = re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----", re.IGNORECASE)


def _fail(msg: str) -> None:
    raise NebiusError(msg)


def _scan_text(value: str, where: str) -> None:
    if _PRIVATE_HOST.search(value):
        _fail(f"{where} must not contain a private address")
    if _PEM.search(value):
        _fail(f"{where} must not contain key material")
    if _CRED_IN_REF.search(value):
        _fail(f"{where} embeds credentials")


def _check_env(env: Any, where: str) -> None:
    if not isinstance(env, dict):
        _fail(f"{where} must be an object of strings")
    for key, val in env.items():
        if not isinstance(key, str) or not key:
            _fail(f"{where} has an invalid name")
        if _SECRET_KEY.search(key):
            _fail(f"{where}.{key} looks like a secret; refusing to embed it")
        if not isinstance(val, str):
            _fail(f"{where}.{key} must be a string")
        _scan_text(val, f"{where}.{key}")


def _check_image(image: Any, where: str) -> None:
    if not isinstance(image, str) or not image.strip() or image != image.strip():
        _fail(f"{where} must be a non-empty image reference")
    if any(ch.isspace() for ch in image):
        _fail(f"{where} must not contain whitespace")
    _scan_text(image, where)


def validate_job_spec(spec: Any) -> None:
    """Raise ``NebiusError`` when ``spec`` is not a job we can post."""
    if not isinstance(spec, dict):
        _fail("job spec must be a JSON object")
    extra = set(spec) - TOP_LEVEL_KEYS
    if extra:
        _fail(f"unsupported top-level fields {sorted(extra)}")
    if spec.get("version") != JOB_VERSION:
        _fail(f"version must be {JOB_VERSION!r}")
    name = spec.get("name")
    if not isinstance(name, str) or not _NAME.fullmatch(name):
        _fail("name must be a lowercase Nebius job name")
    _check_image(spec.get("image"), "image")
    command = spec.get("container_command")
    if not isinstance(command, str) or not command.strip():
        _fail("container_command must be a non-empty string")
    _scan_text(command, "container_command")
    args = spec.get("args")
    if not isinstance(args, str) or not args.strip():
        _fail("args must be a non-empty string")
    _scan_text(args, "args")
    if "env" not in spec:
        _fail("env is required")
    _check_env(spec["env"], "env")
    gpu = spec.get("gpu")
    cpu = spec.get("cpu")
    if gpu is None and cpu is None:
        _fail("job spec must set gpu or cpu")
    if gpu is not None and cpu is not None:
        _fail("job spec must not set both gpu and cpu")
    if gpu is not None:
        if not isinstance(gpu, str) or not _GPU.fullmatch(gpu):
            _fail("gpu must look like 'l40s' or 'h100:1'")
    if cpu is not None:
        if not isinstance(cpu, str) or not _CPU.fullmatch(cpu):
            _fail("cpu must look like 'amd:4'")
    timeout = spec.get("timeout")
    if not isinstance(timeout, str) or not timeout or not _TIMEOUT.fullmatch(timeout):
        _fail("timeout must be a duration such as '1h' or '5m'")
    timeout_seconds = spec.get("timeout_seconds")
    if isinstance(timeout_seconds, bool) or not isinstance(timeout_seconds, int) or timeout_seconds <= 0:
        _fail("timeout_seconds must be an integer > 0")
    work = spec.get("working_dir")
    if not isinstance(work, str) or not work.startswith("/"):
        _fail("working_dir must be an absolute path")
    for field in ("shm_size", "disk_size"):
        value = spec.get(field)
        if not isinstance(value, str) or not _QUANTITY.fullmatch(value):
            _fail(f"{field} must look like '1Gi' or '50Gi'")
    platform = spec.get("platform")
    if platform is not None and (not isinstance(platform, str) or not platform.strip()):
        _fail("platform must be a non-empty string when set")

    meta = spec.get("meta")
    if not isinstance(meta, dict):
        _fail("meta must be an object")
    extra = set(meta) - META_KEYS
    if extra:
        _fail(f"unsupported meta fields {sorted(extra)}")
    scdo = meta.get("scdo")
    if not isinstance(scdo, dict):
        _fail("meta.scdo must be an object")
    extra = set(scdo) - SCDO_KEYS
    if extra:
        _fail(f"unsupported meta.scdo fields {sorted(extra)}")
    _check_scdo(spec, scdo)


def _check_scdo(spec: Dict[str, Any], scdo: Dict[str, Any]) -> None:
    if scdo.get("schema") != SCHEMA_ID:
        _fail(f"meta.scdo.schema must be {SCHEMA_ID!r}")
    kind = scdo.get("kind")
    if kind not in KINDS:
        _fail(f"meta.scdo.kind must be one of {KINDS}")
    if not spec["name"].startswith(f"scdo-{kind.lower()}-"):
        _fail(f"name {spec['name']!r} does not match kind {kind}")
    env = spec["env"]
    if env.get("SCDO_KIND") != kind:
        _fail("env.SCDO_KIND must match meta.scdo.kind")
    for field, env_key, caster in (
        ("seed", "SEED", int),
        ("fixed_steps", "FIXED_STEPS", int),
        ("timeout_seconds", "SCDO_TIMEOUT_SECONDS", int),
    ):
        if field not in scdo:
            _fail(f"meta.scdo.{field} is required")
        try:
            if caster(env[env_key]) != int(scdo[field]):
                raise ValueError
        except (KeyError, TypeError, ValueError):
            _fail(f"env.{env_key} must match meta.scdo.{field}")
    if int(scdo["timeout_seconds"]) != int(spec["timeout_seconds"]):
        _fail("timeout_seconds must match meta.scdo.timeout_seconds")
    diff_sha = scdo.get("diff_sha256")
    if not isinstance(diff_sha, str) or not _SHA256.fullmatch(diff_sha):
        _fail("meta.scdo.diff_sha256 must be 64 hex characters")
    if env.get("SCDO_DIFF_SHA256") != diff_sha:
        _fail("env.SCDO_DIFF_SHA256 must match meta.scdo.diff_sha256")
    if env.get("SCDO_SIMULATE"):
        _fail("job specs must not set SCDO_SIMULATE")
    b64 = env.get("SCDO_DIFF_B64")
    if not isinstance(b64, str):
        _fail("env.SCDO_DIFF_B64 is required")
    try:
        diff = base64.b64decode(b64, validate=True).decode("utf-8")
    except (ValueError, UnicodeDecodeError):
        _fail("env.SCDO_DIFF_B64 is not valid base64 utf-8")
    if hashlib.sha256(diff.encode("utf-8")).hexdigest() != diff_sha:
        _fail("env.SCDO_DIFF_B64 does not match diff_sha256")
    if env.get("SCDO_TRACK") != scdo.get("track"):
        _fail("env.SCDO_TRACK must match meta.scdo.track")
    if env.get("SCDO_DATASET_HASH") != scdo.get("dataset_hash"):
        _fail("env.SCDO_DATASET_HASH must match meta.scdo.dataset_hash")
    if int(scdo["fixed_steps"]) <= 0 or int(scdo["timeout_seconds"]) <= 0:
        _fail("fixed_steps and timeout_seconds must be > 0")
    if int(scdo["seed"]) < 0:
        _fail("seed must be >= 0")
    if scdo.get("independent") is not True:
        _fail("meta.scdo.independent must be true")
    if env.get("SCDO_METRIC_NAME") != scdo.get("metric_name"):
        _fail("env.SCDO_METRIC_NAME must match meta.scdo.metric_name")
