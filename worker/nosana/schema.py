"""Nosana job-definition shape used by this backend.

The builder emits Nosana job definition schema ``0.1`` (``type: container``,
ops of ``container/run``). Validation here is the preflight subset Nosana's
strict checker cares about for the fields we generate: version, type, meta
system resources, global defaults, and per-op image, cmd, env, gpu, resources,
expose, optional shm_size, and results. It is not a reimplementation of ``@nosana/kit``
``validateJobDefinition``, and it rejects secrets and private addresses before
a definition can be posted.
"""
from __future__ import annotations

import base64
import hashlib
import json
import re
from typing import Any, Dict

from .errors import NosanaError

JOB_VERSION = "0.1"
JOB_TYPE = "container"
OP_TYPE = "container/run"
SCHEMA_ID = "scdo-nosana-job/v1"
RECEIPT_SCHEMA = "scdo-nosana-receipt/v1"
KINDS = ("TRAIN", "VERIFY")

TOP_LEVEL_KEYS = frozenset({"version", "type", "meta", "global", "ops"})
META_KEYS = frozenset({"trigger", "system_resources", "scdo"})
GLOBAL_KEYS = frozenset({"image", "gpu", "entrypoint", "env", "work_dir"})
OP_KEYS = frozenset({"id", "type", "args", "results"})
ARG_KEYS = frozenset({
    "image", "cmd", "env", "gpu", "expose", "resources", "shm_size", "entrypoint", "volumes",
})
RESOURCE_TYPES = frozenset({"HF", "S3"})
HF_KEYS = frozenset({"type", "repo", "target"})
S3_KEYS = frozenset({"type", "url", "target", "files", "bucket"})
RESULT_LOG_TYPES = frozenset({"stdout", "stderr"})

# stdout contract the container entry prints and results regexes extract.
RESULT_SPECS: Dict[str, Dict[str, Any]] = {
    "scdo_receipt": {
        "regex": r"SCDO_RECEIPT:\s*(\{.*\})",
        "logType": ["stdout"],
    },
    "metric_value": {
        "regex": r"SCDO_METRIC:\s*([+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?)",
        "logType": ["stdout"],
    },
    "steps_completed": {
        "regex": r"SCDO_STEPS:\s*(\d+)",
        "logType": ["stdout"],
    },
    "diff_sha256": {
        "regex": r"SCDO_DIFF_SHA256:\s*([a-f0-9]{64})",
        "logType": ["stdout"],
    },
    "artifact_sha256": {
        "regex": r"SCDO_ARTIFACT_SHA256:\s*([a-f0-9]{64})",
        "logType": ["stdout"],
    },
}

_OP_ID = re.compile(r"^[A-Za-z][A-Za-z0-9_.-]*$")
_SHA256 = re.compile(r"^[a-f0-9]{64}$")
_SHM = re.compile(r"^(?:0|[1-9]\d*)(?:[kmgtp](?:i?b)?)?$", re.IGNORECASE)
_HF_REPO = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$")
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
    r"(SECRET|PRIVATE_KEY|API_TOKEN|API_KEY|PASSWORD|CREDENTIAL|BEGIN PRIVATE)",
    re.IGNORECASE,
)
_PEM = re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----", re.IGNORECASE)


def _fail(msg: str) -> None:
    raise NosanaError(msg)


def _number(value: Any, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        _fail(f"{name} must be a number")


def _scan_text(value: str, where: str) -> None:
    if _PRIVATE_HOST.search(value):
        _fail(f"{where} must not contain a private address")
    if _PEM.search(value):
        _fail(f"{where} must not contain key material")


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


def _check_resources(resources: Any) -> None:
    if not isinstance(resources, list):
        _fail("args.resources must be a list")
    for i, res in enumerate(resources):
        if not isinstance(res, dict):
            _fail(f"resources[{i}] must be an object")
        if "IAM" in res or "authentication" in res:
            _fail(
                f"resources[{i}] embeds credentials; use Nosana confidential "
                "delivery instead of putting keys in the job definition"
            )
        rtype = res.get("type")
        if rtype not in RESOURCE_TYPES:
            _fail(f"resources[{i}].type must be one of {sorted(RESOURCE_TYPES)}")
        allowed = HF_KEYS if rtype == "HF" else S3_KEYS
        extra = set(res) - allowed
        if extra:
            _fail(f"resources[{i}] has unsupported fields {sorted(extra)}")
        target = res.get("target")
        if not isinstance(target, str) or not target.startswith("/"):
            _fail(f"resources[{i}].target must be an absolute container path")
        _scan_text(target, f"resources[{i}].target")
        if rtype == "HF":
            repo = res.get("repo")
            if not isinstance(repo, str) or not _HF_REPO.fullmatch(repo):
                _fail(f"resources[{i}].repo must look like 'owner/name'")
            _scan_text(repo, f"resources[{i}].repo")
        else:
            url = res.get("url")
            if not isinstance(url, str) or not (url.startswith("https://") or url.startswith("s3://")):
                _fail(f"resources[{i}].url must be https:// or s3://")
            if _CRED_IN_REF.search(url):
                _fail(f"resources[{i}].url embeds credentials")
            _scan_text(url, f"resources[{i}].url")
            files = res.get("files")
            if files is not None:
                if not isinstance(files, list) or not all(isinstance(f, str) and f for f in files):
                    _fail(f"resources[{i}].files must be a list of strings")


def _check_expose(expose: Any) -> None:
    ports = expose if isinstance(expose, list) else [expose]
    if isinstance(expose, list) and not expose:
        _fail("args.expose list is empty")
    for port in ports:
        if isinstance(port, bool) or not isinstance(port, int):
            _fail("args.expose must be a port number or a list of port numbers")
        if not 1 <= port <= 65535:
            _fail(f"args.expose port {port} is out of range")


def _check_results(results: Any) -> None:
    if not isinstance(results, dict) or not results:
        _fail("op.results must be a non-empty object")
    for key, spec in results.items():
        if not isinstance(key, str) or not key:
            _fail("op.results has an invalid key")
        if isinstance(spec, str):
            pattern = spec
            log_types = ["stdout", "stderr"]
        elif isinstance(spec, dict):
            extra = set(spec) - {"regex", "logType"}
            if extra or "regex" not in spec:
                _fail(f"op.results.{key} must be a regex string or {{regex, logType}}")
            pattern = spec["regex"]
            log_types = spec.get("logType", ["stdout", "stderr"])
        else:
            _fail(f"op.results.{key} must be a regex string or {{regex, logType}}")
        if not isinstance(pattern, str) or not pattern:
            _fail(f"op.results.{key}.regex must be a string")
        try:
            re.compile(pattern)
        except re.error as exc:
            _fail(f"op.results.{key}.regex is invalid: {exc}")
        if (
            not isinstance(log_types, list)
            or not log_types
            or any(item not in RESULT_LOG_TYPES for item in log_types)
        ):
            _fail(f"op.results.{key}.logType must list stdout and/or stderr")


def _check_image(image: Any, where: str) -> None:
    if not isinstance(image, str) or not image.strip() or image != image.strip():
        _fail(f"{where} must be a non-empty image reference")
    if any(ch.isspace() for ch in image):
        _fail(f"{where} must not contain whitespace")
    if _CRED_IN_REF.search(image):
        _fail(f"{where} embeds credentials")
    _scan_text(image, where)


def validate_job_definition(definition: Any) -> None:
    """Raise ``NosanaError`` when ``definition`` is not a job we can post."""
    if not isinstance(definition, dict):
        _fail("job definition must be a JSON object")
    extra = set(definition) - TOP_LEVEL_KEYS
    if extra:
        _fail(f"unsupported top-level fields {sorted(extra)}")
    if definition.get("version") != JOB_VERSION:
        _fail(f"version must be {JOB_VERSION!r}")
    if definition.get("type") != JOB_TYPE:
        _fail("type must be 'container'")

    meta = definition.get("meta")
    if not isinstance(meta, dict):
        _fail("meta must be an object")
    extra = set(meta) - META_KEYS
    if extra:
        _fail(f"unsupported meta fields {sorted(extra)}")
    trigger = meta.get("trigger")
    if trigger is not None and not isinstance(trigger, str):
        _fail("meta.trigger must be a string")
    resources = meta.get("system_resources")
    if not isinstance(resources, dict) or not resources:
        _fail("meta.system_resources must be a non-empty object")
    for key, val in resources.items():
        if not isinstance(key, str):
            _fail("meta.system_resources has a non-string key")
        _number(val, f"meta.system_resources.{key}")

    glob = definition.get("global")
    if glob is not None:
        if not isinstance(glob, dict):
            _fail("global must be an object")
        extra = set(glob) - GLOBAL_KEYS
        if extra:
            _fail(f"unsupported global fields {sorted(extra)}")
        if "image" in glob:
            _check_image(glob["image"], "global.image")
        if "gpu" in glob and not isinstance(glob["gpu"], bool):
            _fail("global.gpu must be a boolean")
        if "env" in glob:
            _check_env(glob["env"], "global.env")
        work = glob.get("work_dir")
        if work is not None and (not isinstance(work, str) or not work.startswith("/")):
            _fail("global.work_dir must be an absolute path")

    ops = definition.get("ops")
    if not isinstance(ops, list) or not ops:
        _fail("ops must be a non-empty list")
    seen = set()
    for i, op in enumerate(ops):
        if not isinstance(op, dict):
            _fail(f"ops[{i}] must be an object")
        extra = set(op) - OP_KEYS
        if extra:
            _fail(f"ops[{i}] has unsupported fields {sorted(extra)}")
        if op.get("type") != OP_TYPE:
            _fail(f"ops[{i}].type must be 'container/run'")
        oid = op.get("id")
        if not isinstance(oid, str) or not _OP_ID.fullmatch(oid):
            _fail(f"ops[{i}].id must be an identifier")
        if oid in seen:
            _fail(f"duplicate op id {oid!r}")
        seen.add(oid)
        args = op.get("args")
        if not isinstance(args, dict):
            _fail(f"ops[{i}].args must be an object")
        extra = set(args) - ARG_KEYS
        if extra:
            _fail(f"ops[{i}].args has unsupported fields {sorted(extra)}")
        _check_image(args.get("image"), f"ops[{i}].args.image")
        cmd = args.get("cmd")
        if not isinstance(cmd, list) or not cmd or not all(isinstance(p, str) and p for p in cmd):
            _fail(f"ops[{i}].args.cmd must be a non-empty list of strings")
        for part in cmd:
            _scan_text(part, f"ops[{i}].args.cmd")
        if "env" not in args:
            _fail(f"ops[{i}].args.env is required")
        _check_env(args["env"], f"ops[{i}].args.env")
        if not isinstance(args.get("gpu"), bool):
            _fail(f"ops[{i}].args.gpu must be a boolean")
        if "resources" not in args:
            _fail(f"ops[{i}].args.resources is required")
        _check_resources(args["resources"])
        if "expose" in args:
            _check_expose(args["expose"])
        shm = args.get("shm_size")
        if shm is not None and (not isinstance(shm, str) or not _SHM.fullmatch(shm)):
            _fail(f"ops[{i}].args.shm_size must look like '1g' or '512m'")
        if "results" not in op:
            _fail(f"ops[{i}].results is required")
        _check_results(op["results"])
        if args["gpu"]:
            vram = resources.get("required_vram")
            if not isinstance(vram, (int, float)) or isinstance(vram, bool) or vram < 1:
                _fail("gpu jobs require meta.system_resources.required_vram >= 1")

    scdo = meta.get("scdo")
    if isinstance(scdo, dict):
        _check_scdo(definition, scdo)


def _check_scdo(definition: Dict[str, Any], scdo: Dict[str, Any]) -> None:
    if scdo.get("schema") != SCHEMA_ID:
        _fail(f"meta.scdo.schema must be {SCHEMA_ID!r}")
    kind = scdo.get("kind")
    if kind not in KINDS:
        _fail(f"meta.scdo.kind must be one of {KINDS}")
    if len(definition["ops"]) != 1:
        _fail("a SCDO Nosana job is one container/run op so TRAIN and VERIFY stay independent")
    op = definition["ops"][0]
    if not op["id"].startswith(f"scdo-{kind.lower()}-"):
        _fail(f"op id {op['id']!r} does not match kind {kind}")
    env = op["args"]["env"]
    if env.get("SCDO_KIND") != kind:
        _fail("args.env.SCDO_KIND must match meta.scdo.kind")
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
            _fail(f"args.env.{env_key} must match meta.scdo.{field}")
    diff_sha = scdo.get("diff_sha256")
    if not isinstance(diff_sha, str) or not _SHA256.fullmatch(diff_sha):
        _fail("meta.scdo.diff_sha256 must be 64 hex characters")
    if env.get("SCDO_DIFF_SHA256") != diff_sha:
        _fail("args.env.SCDO_DIFF_SHA256 must match meta.scdo.diff_sha256")
    if env.get("SCDO_SIMULATE"):
        _fail("job definitions must not set SCDO_SIMULATE")
    if env.get("SCDO_LIVE"):
        _fail("job definitions must not set SCDO_LIVE")
    b64 = env.get("SCDO_DIFF_B64")
    if not isinstance(b64, str):
        _fail("args.env.SCDO_DIFF_B64 is required")
    try:
        diff = base64.b64decode(b64, validate=True).decode("utf-8")
    except (ValueError, UnicodeDecodeError):
        _fail("args.env.SCDO_DIFF_B64 is not valid base64 utf-8")
    if hashlib.sha256(diff.encode("utf-8")).hexdigest() != diff_sha:
        _fail("args.env.SCDO_DIFF_B64 does not match diff_sha256")
    track_b64 = env.get("SCDO_TRACK_CONFIG_B64")
    if track_b64 is not None:
        if not isinstance(track_b64, str) or not track_b64:
            _fail("args.env.SCDO_TRACK_CONFIG_B64 must be a non-empty string")
        try:
            decoded = base64.b64decode(track_b64, validate=True).decode("utf-8")
            parsed = json.loads(decoded)
        except (ValueError, UnicodeDecodeError, json.JSONDecodeError):
            _fail("args.env.SCDO_TRACK_CONFIG_B64 is not valid base64 JSON")
        if not isinstance(parsed, dict):
            _fail("args.env.SCDO_TRACK_CONFIG_B64 must decode to a JSON object")
    if env.get("SCDO_TRACK") != scdo.get("track"):
        _fail("args.env.SCDO_TRACK must match meta.scdo.track")
    if env.get("SCDO_DATASET_HASH") != scdo.get("dataset_hash"):
        _fail("args.env.SCDO_DATASET_HASH must match meta.scdo.dataset_hash")
    if int(scdo["fixed_steps"]) <= 0 or int(scdo["timeout_seconds"]) <= 0:
        _fail("fixed_steps and timeout_seconds must be > 0")
    if int(scdo["seed"]) < 0:
        _fail("seed must be >= 0")
    glob = definition.get("global") or {}
    if glob.get("image") != op["args"]["image"] or glob.get("gpu") != op["args"]["gpu"]:
        _fail("global image/gpu must match the container/run op")
    if glob.get("env") != env:
        _fail("global.env must match the container/run env")
    for key in RESULT_SPECS:
        if key not in op["results"]:
            _fail(f"op.results is missing {key}")
    gpu = op["args"]["gpu"]
    vram = definition["meta"]["system_resources"].get("required_vram", 0)
    if gpu and vram < 1:
        _fail("gpu jobs require required_vram >= 1")
    if not gpu and vram != 0:
        _fail("non-gpu jobs must set required_vram to 0")
