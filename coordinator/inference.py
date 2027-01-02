"""M1 wallet-pool inference: devices, pull leases, credits (stdlib only).

Canonical availability-policy hashes use compact UTF-8 JSON with ASCII-sorted
object keys. Device consent is an EIP-191 personal_sign recovered with the
existing coordinator helpers. Jobs are leased by NAT-friendly worker pulls.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import secrets
import time
from datetime import datetime, timezone
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from ethsig import (
    SignatureError,
    addresses_equal,
    parse_enrollment_address,
    parse_worker_label,
    recover_personal_signer,
)

INFERENCE_SCHEMA = """
CREATE TABLE IF NOT EXISTS inference_devices (
  device_id TEXT PRIMARY KEY,
  worker_id TEXT NOT NULL,
  wallet_address TEXT NOT NULL,
  device_address TEXT NOT NULL,
  gpu_uuid TEXT,
  gpu_model TEXT,
  vram_mb INTEGER,
  sm_arch TEXT,
  driver_version TEXT,
  w4a16_version TEXT,
  supported_kv_dtypes TEXT NOT NULL DEFAULT '[]',
  whitelisted_models TEXT NOT NULL DEFAULT '[]',
  availability_policy TEXT NOT NULL,
  policy_sha256 TEXT NOT NULL,
  consent_json TEXT NOT NULL,
  state TEXT NOT NULL,
  disabled INTEGER NOT NULL DEFAULT 0,
  gpu_temp_c REAL,
  vram_used_mb INTEGER,
  vram_total_mb INTEGER,
  active_requests INTEGER,
  active_model TEXT,
  last_heartbeat_at REAL,
  created_at REAL NOT NULL,
  updated_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_inference_devices_worker ON inference_devices(worker_id);
CREATE TABLE IF NOT EXISTS inference_jobs (
  job_id TEXT PRIMARY KEY,
  model_id TEXT NOT NULL,
  lora_id TEXT,
  openai_payload TEXT NOT NULL,
  max_tokens INTEGER NOT NULL,
  lease_ttl_sec INTEGER NOT NULL,
  is_canary INTEGER NOT NULL DEFAULT 0,
  expected_output_sha256 TEXT,
  status TEXT NOT NULL,
  leased_device_id TEXT,
  leased_worker_id TEXT,
  lease_expires_at REAL,
  retry_count INTEGER NOT NULL DEFAULT 0,
  max_retries INTEGER NOT NULL DEFAULT 3,
  output_text TEXT,
  output_sha256 TEXT,
  prompt_tokens INTEGER,
  completion_tokens INTEGER,
  ttft_ms INTEGER,
  total_ms INTEGER,
  error TEXT,
  canary_match INTEGER,
  trace_id TEXT,
  caller_wallet TEXT,
  hop_count INTEGER NOT NULL DEFAULT 0,
  routed_via TEXT,
  created_at REAL NOT NULL,
  updated_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_inference_jobs_status ON inference_jobs(status, created_at);
CREATE TABLE IF NOT EXISTS inference_credits (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  worker_id TEXT NOT NULL,
  wallet_address TEXT,
  job_id TEXT NOT NULL UNIQUE,
  device_id TEXT NOT NULL,
  prompt_tokens INTEGER NOT NULL,
  completion_tokens INTEGER NOT NULL,
  credit_units INTEGER NOT NULL,
  created_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_inference_credits_worker ON inference_credits(worker_id);
"""

DEVICE_STATES = (
    "OFFLINE",
    "IDLE_MINING",
    "SWITCHING",
    "READY_INFERENCE",
    "BUSY_INFERENCE",
    "COOLDOWN",
)
REGISTER_STATES = ("READY_INFERENCE", "OFFLINE")
POLICY_MODES = ("manual", "idle_auto", "schedule")
JOB_COMPLETE_STATUSES = ("completed", "failed", "aborted")
DEFAULT_MAX_RETRIES = 3
DEFAULT_LEASE_TTL_SEC = 60
DEFAULT_MAX_TOKENS = 256
DEFAULT_WHITELIST = ("scdo-tiny-chat", "mock-w4a16")
_DEVICE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}$")
_SHA256_RE = re.compile(r"^[0-9a-fA-F]{64}$")
_HHMM_RE = re.compile(r"^([01][0-9]|2[0-3]):[0-5][0-9]$")


class InferenceError(Exception):
    def __init__(self, code: int, msg: str):
        super().__init__(msg)
        self.code = code
        self.msg = msg


def _reject_noncanonical(value: Any, path: str = "$") -> None:
    if isinstance(value, bool) or value is None:
        if value is None:
            raise InferenceError(400, f"policy field {path} must not be null")
        return
    if isinstance(value, float):
        raise InferenceError(400, f"policy numeric field {path} must be an integer")
    if isinstance(value, int):
        return
    if isinstance(value, str):
        return
    if isinstance(value, list):
        for idx, item in enumerate(value):
            _reject_noncanonical(item, f"{path}[{idx}]")
        return
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                raise InferenceError(400, "policy object keys must be strings")
            _reject_noncanonical(item, f"{path}.{key}")
        return
    raise InferenceError(400, f"policy field {path} has an unsupported type")


def canonical_policy_json(policy: Mapping[str, Any]) -> str:
    """Return compact UTF-8 JSON with recursively ASCII-sorted object keys."""
    if not isinstance(policy, dict):
        raise InferenceError(400, "availability_policy must be a JSON object")
    _reject_noncanonical(policy)
    return json.dumps(policy, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def canonical_policy_sha256(policy: Mapping[str, Any]) -> str:
    payload = canonical_policy_json(policy).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def parse_device_id(raw: Any) -> str:
    if not isinstance(raw, str) or not raw.strip():
        raise InferenceError(400, "device_id must be a non-empty string")
    value = raw.strip()
    if not _DEVICE_ID_RE.match(value):
        raise InferenceError(400, "device_id contains invalid characters")
    return value


def parse_wallet_address(raw: Any, field: str = "wallet_address") -> str:
    try:
        return parse_enrollment_address(raw)
    except SignatureError as exc:
        raise InferenceError(400, f"{field} must be a 0x-prefixed 20-byte hex address") from exc


def parse_sha256_hex(raw: Any, field: str) -> str:
    if not isinstance(raw, str) or not _SHA256_RE.match(raw.strip()):
        raise InferenceError(400, f"{field} must be a 64-character hex SHA-256 digest")
    return raw.strip().lower()


def _require_str(body: Mapping[str, Any], field: str) -> str:
    value = body.get(field)
    if not isinstance(value, str) or not value.strip():
        raise InferenceError(400, f"missing {field}")
    return value.strip()


def _require_int(body: Mapping[str, Any], field: str, *, minimum: Optional[int] = None) -> int:
    value = body.get(field)
    if isinstance(value, bool) or not isinstance(value, int):
        try:
            if isinstance(value, str) and value.strip().lstrip("-").isdigit():
                value = int(value.strip())
            else:
                raise InferenceError(400, f"{field} must be an integer")
        except (TypeError, ValueError) as exc:
            raise InferenceError(400, f"{field} must be an integer") from exc
    if minimum is not None and int(value) < minimum:
        raise InferenceError(400, f"{field} must be >= {minimum}")
    return int(value)


def _optional_int(body: Mapping[str, Any], field: str) -> Optional[int]:
    if field not in body or body.get(field) is None:
        return None
    return _require_int(body, field)


def _parse_timestamp(raw: Any, field: str) -> float:
    if isinstance(raw, bool) or raw is None:
        raise InferenceError(400, f"{field} is required")
    if isinstance(raw, (int, float)):
        return float(raw)
    if not isinstance(raw, str) or not raw.strip():
        raise InferenceError(400, f"{field} is required")
    text = raw.strip()
    if text.isdigit() or (text.startswith("-") and text[1:].isdigit()):
        return float(text)
    iso = text.replace("Z", "+00:00")
    try:
        parsed = datetime.fromisoformat(iso)
    except ValueError as exc:
        raise InferenceError(400, f"{field} must be an ISO-8601 timestamp or unix time") from exc
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.timestamp()


def _json_list(raw: Any, field: str) -> List[str]:
    if raw is None:
        return []
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise InferenceError(400, f"{field} must be a JSON array") from exc
    if not isinstance(raw, list) or not all(isinstance(item, str) and item.strip() for item in raw):
        raise InferenceError(400, f"{field} must be an array of non-empty strings")
    return [item.strip() for item in raw]


def validate_availability_policy(policy: Mapping[str, Any]) -> Dict[str, Any]:
    if not isinstance(policy, dict):
        raise InferenceError(400, "availability_policy must be a JSON object")
    _reject_noncanonical(policy)
    mode = policy.get("mode")
    if mode not in POLICY_MODES:
        raise InferenceError(400, "availability_policy.mode must be manual, idle_auto, or schedule")
    for field in ("idle_return_sec", "max_batch_size", "max_temp_c", "max_vram_mb"):
        value = policy.get(field)
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise InferenceError(400, f"availability_policy.{field} must be a positive integer")
    schedule = policy.get("schedule")
    if not isinstance(schedule, dict):
        raise InferenceError(400, "availability_policy.schedule must be an object")
    days = schedule.get("days")
    if (
        not isinstance(days, list)
        or not days
        or any(isinstance(day, bool) or not isinstance(day, int) or day < 1 or day > 7 for day in days)
    ):
        raise InferenceError(400, "availability_policy.schedule.days must be integers 1-7")
    for field in ("start_hhmm", "end_hhmm"):
        value = schedule.get(field)
        if not isinstance(value, str) or not _HHMM_RE.match(value):
            raise InferenceError(400, f"availability_policy.schedule.{field} must be HH:MM")
    tz = schedule.get("tz")
    if not isinstance(tz, str) or not tz.strip():
        raise InferenceError(400, "availability_policy.schedule.tz must be a timezone name")
    return dict(policy)


def credit_units_for_tokens(prompt_tokens: int, completion_tokens: int) -> int:
    return int(prompt_tokens) + 4 * int(completion_tokens)


def default_model_whitelist(env_value: Optional[str] = None) -> Tuple[str, ...]:
    raw = (env_value or "").strip()
    if not raw:
        return DEFAULT_WHITELIST
    items = tuple(part.strip() for part in raw.split(",") if part.strip())
    return items or DEFAULT_WHITELIST


def _row_dict(row) -> Optional[Dict[str, Any]]:
    return {k: row[k] for k in row.keys()} if row else None


def device_public(row: Mapping[str, Any]) -> Dict[str, Any]:
    data = dict(row)
    for field in ("supported_kv_dtypes", "whitelisted_models"):
        raw = data.get(field)
        if isinstance(raw, str):
            try:
                data[field] = json.loads(raw)
            except json.JSONDecodeError:
                data[field] = []
    policy_raw = data.get("availability_policy")
    if isinstance(policy_raw, str):
        try:
            data["availability_policy"] = json.loads(policy_raw)
        except json.JSONDecodeError:
            data["availability_policy"] = {}
    data["disabled"] = bool(int(data.get("disabled") or 0))
    data.pop("consent_json", None)
    return data


class InferenceEngine:
    def __init__(self, store, *, model_whitelist: Optional[Sequence[str]] = None):
        self.store = store
        self.model_whitelist = tuple(model_whitelist or default_model_whitelist())

    def _device(self, device_id: str):
        row = self.store.db.execute(
            "SELECT * FROM inference_devices WHERE device_id=?", (device_id,)
        ).fetchone()
        if not row:
            raise InferenceError(404, f"device {device_id} not found")
        return row

    def _assert_owner(self, row, worker_id: Optional[str]) -> None:
        if worker_id and row["worker_id"] != worker_id:
            raise InferenceError(403, "device is registered to a different worker")

    def _requeue_expired_locked(self, now: float) -> None:
        self.store.db.execute(
            "UPDATE inference_jobs SET status='queued', leased_device_id=NULL, "
            "leased_worker_id=NULL, lease_expires_at=NULL, updated_at=? "
            "WHERE status='leased' AND lease_expires_at IS NOT NULL AND lease_expires_at < ?",
            (now, now),
        )

    def register_device(
        self,
        device_id: str,
        body: Mapping[str, Any],
        *,
        worker_id: str,
        wallet_address: Optional[str] = None,
    ) -> Dict[str, Any]:
        device_id = parse_device_id(device_id)
        try:
            worker_id = parse_worker_label(worker_id, "worker_id")
        except SignatureError as exc:
            raise InferenceError(400, str(exc)) from exc
        device_address = parse_wallet_address(body.get("device_address"), "device_address")
        gpu_uuid = _require_str(body, "gpu_uuid")
        gpu_model = _require_str(body, "gpu_model")
        vram_mb = _require_int(body, "vram_mb", minimum=1)
        sm_arch = _require_str(body, "sm_arch")
        driver_version = _require_str(body, "driver_version")
        w4a16_version = _require_str(body, "w4a16_version")
        kv_dtypes = _json_list(body.get("supported_kv_dtypes"), "supported_kv_dtypes")
        models = _json_list(body.get("whitelisted_models"), "whitelisted_models")
        if not models:
            raise InferenceError(400, "whitelisted_models must not be empty")
        policy = validate_availability_policy(body.get("availability_policy") or {})
        policy_sha = canonical_policy_sha256(policy)
        consent = body.get("consent")
        if not isinstance(consent, dict):
            raise InferenceError(400, "consent must be an object")
        consent_wallet = parse_wallet_address(consent.get("wallet_address"), "consent.wallet_address")
        consent_policy = parse_sha256_hex(consent.get("policy_sha256"), "consent.policy_sha256")
        if consent_policy != policy_sha:
            raise InferenceError(400, "consent.policy_sha256 does not match availability_policy")
        message = consent.get("message")
        signature = consent.get("signature")
        if not isinstance(message, str) or not message:
            raise InferenceError(400, "consent.message is required")
        if device_id not in message or device_address not in message or policy_sha not in message:
            raise InferenceError(400, "consent.message must contain device_id, device_address, and policy_sha256")
        expires_at = _parse_timestamp(consent.get("expires_at"), "consent.expires_at")
        now = time.time()
        if expires_at <= now:
            raise InferenceError(401, "consent has expired")
        if consent.get("issued_at") not in (None, ""):
            issued_at = _parse_timestamp(consent.get("issued_at"), "consent.issued_at")
            if issued_at > now + 300:
                raise InferenceError(400, "consent.issued_at is in the future")
        try:
            recovered = recover_personal_signer(message, signature)
        except SignatureError as exc:
            raise InferenceError(401, "invalid consent signature") from exc
        if not addresses_equal(recovered, consent_wallet):
            raise InferenceError(401, "consent signature does not match wallet_address")
        bound_wallet = None
        if wallet_address:
            bound_wallet = parse_wallet_address(wallet_address)
            if not addresses_equal(bound_wallet, consent_wallet):
                raise InferenceError(403, "consent wallet_address does not match the worker wallet")
        requested_state = body.get("state") or "READY_INFERENCE"
        if requested_state not in REGISTER_STATES:
            raise InferenceError(400, "initial device state must be READY_INFERENCE or OFFLINE")
        if vram_mb > int(policy["max_vram_mb"]) and int(policy["max_vram_mb"]) < 1:
            raise InferenceError(400, "invalid max_vram_mb")
        with self.store.lock:
            existing = self.store.db.execute(
                "SELECT worker_id, disabled FROM inference_devices WHERE device_id=?",
                (device_id,),
            ).fetchone()
            if existing and existing["worker_id"] != worker_id:
                if int(existing["disabled"] or 0) != 1:
                    raise InferenceError(403, "device_id is registered to a different worker")
            created = now
            if existing:
                prev = self.store.db.execute(
                    "SELECT created_at FROM inference_devices WHERE device_id=?", (device_id,)
                ).fetchone()
                created = float(prev["created_at"]) if prev else now
            self.store.db.execute(
                "INSERT INTO inference_devices("
                "device_id,worker_id,wallet_address,device_address,gpu_uuid,gpu_model,vram_mb,"
                "sm_arch,driver_version,w4a16_version,supported_kv_dtypes,whitelisted_models,"
                "availability_policy,policy_sha256,consent_json,state,disabled,created_at,updated_at"
                ") VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,0,?,?) "
                "ON CONFLICT(device_id) DO UPDATE SET "
                "worker_id=excluded.worker_id, wallet_address=excluded.wallet_address, "
                "device_address=excluded.device_address, gpu_uuid=excluded.gpu_uuid, "
                "gpu_model=excluded.gpu_model, vram_mb=excluded.vram_mb, sm_arch=excluded.sm_arch, "
                "driver_version=excluded.driver_version, w4a16_version=excluded.w4a16_version, "
                "supported_kv_dtypes=excluded.supported_kv_dtypes, "
                "whitelisted_models=excluded.whitelisted_models, "
                "availability_policy=excluded.availability_policy, "
                "policy_sha256=excluded.policy_sha256, consent_json=excluded.consent_json, "
                "state=excluded.state, disabled=0, updated_at=excluded.updated_at",
                (
                    device_id,
                    worker_id,
                    consent_wallet,
                    device_address,
                    gpu_uuid,
                    gpu_model,
                    vram_mb,
                    sm_arch,
                    driver_version,
                    w4a16_version,
                    json.dumps(kv_dtypes),
                    json.dumps(models),
                    canonical_policy_json(policy),
                    policy_sha,
                    json.dumps(consent, sort_keys=True),
                    requested_state,
                    created,
                    now,
                ),
            )
            self.store.db.commit()
            row = self._device(device_id)
            return device_public(row)

    def heartbeat(self, body: Mapping[str, Any], *, worker_id: str) -> Dict[str, Any]:
        device_id = parse_device_id(body.get("device_id"))
        state = body.get("state")
        if state not in DEVICE_STATES:
            raise InferenceError(400, "state must be a valid inference device state")
        gpu_temp_c = body.get("gpu_temp_c")
        if gpu_temp_c is not None:
            try:
                gpu_temp_c = float(gpu_temp_c)
            except (TypeError, ValueError) as exc:
                raise InferenceError(400, "gpu_temp_c must be a number") from exc
        vram_used = _optional_int(body, "vram_used_mb")
        vram_total = _optional_int(body, "vram_total_mb")
        active_requests = _optional_int(body, "active_requests")
        active_model = body.get("active_model")
        if active_model is not None and not isinstance(active_model, str):
            raise InferenceError(400, "active_model must be a string or null")
        w4a16_version = body.get("w4a16_version")
        if w4a16_version is not None and not isinstance(w4a16_version, str):
            raise InferenceError(400, "w4a16_version must be a string")
        now = time.time()
        with self.store.lock:
            row = self._device(device_id)
            self._assert_owner(row, worker_id)
            disabled = bool(int(row["disabled"] or 0))
            next_state = "OFFLINE" if disabled else state
            self.store.db.execute(
                "UPDATE inference_devices SET state=?, gpu_temp_c=?, vram_used_mb=?, "
                "vram_total_mb=?, active_requests=?, active_model=?, "
                "w4a16_version=COALESCE(?, w4a16_version), last_heartbeat_at=?, updated_at=? "
                "WHERE device_id=?",
                (
                    next_state,
                    gpu_temp_c,
                    vram_used,
                    vram_total,
                    active_requests,
                    active_model,
                    w4a16_version,
                    now,
                    now,
                    device_id,
                ),
            )
            self.store.db.commit()
        return {"ok": True, "server_time": now, "disabled": disabled}

    def enqueue_job(self, body: Mapping[str, Any]) -> Dict[str, Any]:
        model_id = _require_str(body, "model_id")
        if model_id not in self.model_whitelist:
            raise InferenceError(400, "model_id is not whitelisted")
        payload = body.get("openai_payload")
        if not isinstance(payload, dict):
            raise InferenceError(400, "openai_payload must be a JSON object")
        lora_id = body.get("lora_id")
        if lora_id not in (None, "") and not isinstance(lora_id, str):
            raise InferenceError(400, "lora_id must be a string or null")
        if lora_id == "":
            lora_id = None
        max_tokens = body.get("max_tokens", DEFAULT_MAX_TOKENS)
        if isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or max_tokens <= 0:
            raise InferenceError(400, "max_tokens must be a positive integer")
        lease_ttl = body.get("lease_ttl_sec", DEFAULT_LEASE_TTL_SEC)
        if isinstance(lease_ttl, bool) or not isinstance(lease_ttl, int) or lease_ttl <= 0:
            raise InferenceError(400, "lease_ttl_sec must be a positive integer")
        is_canary = bool(body.get("is_canary"))
        expected = body.get("expected_output_sha256")
        if expected not in (None, ""):
            expected = parse_sha256_hex(expected, "expected_output_sha256")
        else:
            expected = None
        max_retries = body.get("max_retries", DEFAULT_MAX_RETRIES)
        if isinstance(max_retries, bool) or not isinstance(max_retries, int) or max_retries < 0:
            raise InferenceError(400, "max_retries must be a non-negative integer")
        trace_id = body.get("trace_id")
        if trace_id not in (None, "") and not isinstance(trace_id, str):
            raise InferenceError(400, "trace_id must be a string or null")
        caller_wallet = body.get("caller_wallet")
        if caller_wallet not in (None, ""):
            caller_wallet = parse_wallet_address(caller_wallet, "caller_wallet")
        else:
            caller_wallet = None
        hop_count = body.get("hop_count", 0)
        if isinstance(hop_count, bool) or not isinstance(hop_count, int) or hop_count < 0:
            raise InferenceError(400, "hop_count must be a non-negative integer")
        routed_via = body.get("routed_via")
        if routed_via not in (None, "") and not isinstance(routed_via, str):
            raise InferenceError(400, "routed_via must be a string or null")
        job_id = "inf_" + secrets.token_hex(12)
        now = time.time()
        with self.store.lock:
            self.store.db.execute(
                "INSERT INTO inference_jobs("
                "job_id,model_id,lora_id,openai_payload,max_tokens,lease_ttl_sec,is_canary,"
                "expected_output_sha256,status,retry_count,max_retries,trace_id,caller_wallet,"
                "hop_count,routed_via,created_at,updated_at"
                ") VALUES(?,?,?,?,?,?,?,?, 'queued', 0, ?, ?, ?, ?, ?, ?, ?)",
                (
                    job_id,
                    model_id,
                    lora_id,
                    json.dumps(payload, separators=(",", ":"), ensure_ascii=False),
                    max_tokens,
                    lease_ttl,
                    1 if is_canary else 0,
                    expected,
                    max_retries,
                    trace_id or None,
                    caller_wallet,
                    hop_count,
                    routed_via or None,
                    now,
                    now,
                ),
            )
            self.store.db.commit()
        return {"job_id": job_id, "status": "queued"}

    def job_snapshot(self, job_id: str) -> Dict[str, Any]:
        with self.store.lock:
            row = self.store.db.execute(
                "SELECT * FROM inference_jobs WHERE job_id=?", (job_id,)
            ).fetchone()
        if not row:
            raise InferenceError(404, f"job {job_id} not found")
        result = None
        if row["status"] == "completed":
            result = {
                "output_text": row["output_text"],
                "output_sha256": row["output_sha256"],
                "prompt_tokens": row["prompt_tokens"],
                "completion_tokens": row["completion_tokens"],
            }
        return {
            "job_id": row["job_id"],
            "status": row["status"],
            "trace_id": row["trace_id"] if "trace_id" in row.keys() else None,
            "hop_count": int(row["hop_count"] or 0) if "hop_count" in row.keys() else 0,
            "result": result,
            "error": row["error"],
        }

    def wait_for_job(self, job_id: str, timeout_sec: float) -> Dict[str, Any]:
        deadline = time.time() + max(0.1, float(timeout_sec))
        snapshot = self.job_snapshot(job_id)
        while time.time() < deadline:
            if snapshot["status"] in ("completed", "failed"):
                return snapshot
            time.sleep(0.05)
            snapshot = self.job_snapshot(job_id)
        return snapshot

    def _device_models(self, row) -> List[str]:
        try:
            models = json.loads(row["whitelisted_models"] or "[]")
        except json.JSONDecodeError:
            models = []
        return [str(item) for item in models]

    def _policy(self, row) -> Dict[str, Any]:
        try:
            policy = json.loads(row["availability_policy"] or "{}")
        except json.JSONDecodeError:
            policy = {}
        return policy if isinstance(policy, dict) else {}

    def lease(self, body: Mapping[str, Any], *, worker_id: str) -> Dict[str, Any]:
        device_id = parse_device_id(body.get("device_id"))
        supported = _json_list(body.get("supported_models"), "supported_models")
        if not supported:
            raise InferenceError(400, "supported_models must not be empty")
        max_jobs = body.get("max_jobs", 1)
        if isinstance(max_jobs, bool) or not isinstance(max_jobs, int) or max_jobs < 1:
            raise InferenceError(400, "max_jobs must be a positive integer")
        now = time.time()
        with self.store.lock:
            self._requeue_expired_locked(now)
            row = self._device(device_id)
            self._assert_owner(row, worker_id)
            if int(row["disabled"] or 0):
                self.store.db.commit()
                raise InferenceError(403, "device is disabled")
            policy = self._policy(row)
            max_temp = policy.get("max_temp_c")
            temp = row["gpu_temp_c"]
            if row["state"] == "COOLDOWN" or (
                temp is not None and isinstance(max_temp, int) and float(temp) >= float(max_temp)
            ):
                self.store.db.commit()
                raise InferenceError(429, "device is thermal-throttled")
            allowed = set(supported) & set(self._device_models(row)) & set(self.model_whitelist)
            jobs = self.store.db.execute(
                "SELECT * FROM inference_jobs WHERE status='queued' ORDER BY created_at ASC, job_id ASC"
            ).fetchall()
            chosen = None
            for job in jobs:
                if job["model_id"] in allowed:
                    chosen = job
                    break
            if not chosen:
                self.store.db.commit()
                return {"job": None}
            ttl = int(chosen["lease_ttl_sec"] or DEFAULT_LEASE_TTL_SEC)
            expires = now + ttl
            self.store.db.execute(
                "UPDATE inference_jobs SET status='leased', leased_device_id=?, leased_worker_id=?, "
                "lease_expires_at=?, updated_at=? WHERE job_id=? AND status='queued'",
                (device_id, worker_id, expires, now, chosen["job_id"]),
            )
            self.store.db.execute(
                "UPDATE inference_devices SET state='BUSY_INFERENCE', active_model=?, updated_at=? "
                "WHERE device_id=?",
                (chosen["model_id"], now, device_id),
            )
            self.store.db.commit()
            payload = json.loads(chosen["openai_payload"])
            return {
                "job": {
                    "job_id": chosen["job_id"],
                    "model_id": chosen["model_id"],
                    "lora_id": chosen["lora_id"],
                    "openai_payload": payload,
                    "max_tokens": int(chosen["max_tokens"]),
                    "lease_ttl_sec": ttl,
                    "lease_expires_at": expires,
                }
            }

    def complete(self, body: Mapping[str, Any], *, worker_id: str) -> Dict[str, Any]:
        job_id = _require_str(body, "job_id")
        device_id = parse_device_id(body.get("device_id"))
        status = body.get("status")
        if status not in JOB_COMPLETE_STATUSES:
            raise InferenceError(400, "status must be completed, failed, or aborted")
        now = time.time()
        with self.store.lock:
            self._requeue_expired_locked(now)
            device = self._device(device_id)
            self._assert_owner(device, worker_id)
            job = self.store.db.execute(
                "SELECT * FROM inference_jobs WHERE job_id=?", (job_id,)
            ).fetchone()
            if not job:
                raise InferenceError(404, f"job {job_id} not found")
            if job["status"] != "leased" or job["leased_device_id"] != device_id:
                raise InferenceError(409, "job is not leased by this device")
            if job["leased_worker_id"] != worker_id:
                raise InferenceError(403, "job is leased by a different worker")
            if status in ("failed", "aborted"):
                retries = int(job["retry_count"] or 0) + 1
                if retries <= int(job["max_retries"] or DEFAULT_MAX_RETRIES):
                    next_status = "queued"
                else:
                    next_status = "failed"
                self.store.db.execute(
                    "UPDATE inference_jobs SET status=?, leased_device_id=NULL, leased_worker_id=NULL, "
                    "lease_expires_at=NULL, retry_count=?, error=?, updated_at=? WHERE job_id=?",
                    (next_status, retries, body.get("error"), now, job_id),
                )
                self.store.db.execute(
                    "UPDATE inference_devices SET state='READY_INFERENCE', active_model=NULL, "
                    "active_requests=0, updated_at=? WHERE device_id=?",
                    (now, device_id),
                )
                self.store.db.commit()
                return {
                    "job_id": job_id,
                    "status": next_status,
                    "retry_count": retries,
                    "released": True,
                }
            output_text = body.get("output_text")
            if not isinstance(output_text, str):
                raise InferenceError(400, "output_text must be a string")
            output_sha = parse_sha256_hex(body.get("output_sha256"), "output_sha256")
            if sha256_text(output_text) != output_sha:
                raise InferenceError(400, "output_sha256 does not match output_text")
            prompt_tokens = _require_int(body, "prompt_tokens", minimum=0)
            completion_tokens = _require_int(body, "completion_tokens", minimum=0)
            ttft_ms = _optional_int(body, "ttft_ms")
            total_ms = _optional_int(body, "total_ms")
            canary_match = None
            if int(job["is_canary"] or 0):
                expected = job["expected_output_sha256"]
                canary_match = 1 if expected and expected == output_sha else 0
            units = credit_units_for_tokens(prompt_tokens, completion_tokens)
            self.store.db.execute(
                "UPDATE inference_jobs SET status='completed', output_text=?, output_sha256=?, "
                "prompt_tokens=?, completion_tokens=?, ttft_ms=?, total_ms=?, error=NULL, "
                "canary_match=?, lease_expires_at=NULL, updated_at=? WHERE job_id=?",
                (
                    output_text,
                    output_sha,
                    prompt_tokens,
                    completion_tokens,
                    ttft_ms,
                    total_ms,
                    canary_match,
                    now,
                    job_id,
                ),
            )
            self.store.db.execute(
                "INSERT INTO inference_credits("
                "worker_id,wallet_address,job_id,device_id,prompt_tokens,completion_tokens,"
                "credit_units,created_at) VALUES(?,?,?,?,?,?,?,?)",
                (
                    worker_id,
                    device["wallet_address"],
                    job_id,
                    device_id,
                    prompt_tokens,
                    completion_tokens,
                    units,
                    now,
                ),
            )
            self.store.db.execute(
                "UPDATE inference_devices SET state='READY_INFERENCE', active_model=NULL, "
                "active_requests=0, updated_at=? WHERE device_id=?",
                (now, device_id),
            )
            self.store.db.commit()
            return {
                "job_id": job_id,
                "status": "completed",
                "credit_units": units,
                "canary_match": None if canary_match is None else bool(canary_match),
            }

    def account(self, *, worker_id: str) -> Dict[str, Any]:
        with self.store.lock:
            credits = self.store.db.execute(
                "SELECT COALESCE(SUM(credit_units),0) AS total_credits, "
                "COALESCE(SUM(prompt_tokens),0) AS total_prompt_tokens, "
                "COALESCE(SUM(completion_tokens),0) AS total_completion_tokens, "
                "COUNT(*) AS completed_jobs FROM inference_credits WHERE worker_id=?",
                (worker_id,),
            ).fetchone()
            wallet = self.store.db.execute(
                "SELECT wallet_address FROM inference_devices WHERE worker_id=? "
                "ORDER BY updated_at DESC LIMIT 1",
                (worker_id,),
            ).fetchone()
            if not wallet:
                token_wallet = self.store.db.execute(
                    "SELECT payout_address FROM enrolled_worker_tokens "
                    "WHERE worker_id=? AND revoked_at IS NULL LIMIT 1",
                    (worker_id,),
                ).fetchone()
                if not token_wallet:
                    token_wallet = self.store.db.execute(
                        "SELECT payout_address FROM wallet_worker_tokens "
                        "WHERE worker_id=? AND revoked=0 LIMIT 1",
                        (worker_id,),
                    ).fetchone()
                wallet_address = token_wallet["payout_address"] if token_wallet else None
            else:
                wallet_address = wallet["wallet_address"]
            devices = [
                device_public(row)
                for row in self.store.db.execute(
                    "SELECT * FROM inference_devices WHERE worker_id=? ORDER BY device_id",
                    (worker_id,),
                ).fetchall()
            ]
            return {
                "worker_id": worker_id,
                "wallet_address": wallet_address,
                "total_credits": int(credits["total_credits"] or 0),
                "total_prompt_tokens": int(credits["total_prompt_tokens"] or 0),
                "total_completion_tokens": int(credits["total_completion_tokens"] or 0),
                "completed_jobs": int(credits["completed_jobs"] or 0),
                "devices": devices,
                "settlements": [],
            }

    def _revoke_worker_tokens_locked(self, worker_id: str, now: float) -> int:
        enrolled = self.store.db.execute(
            "UPDATE enrolled_worker_tokens SET revoked_at=? "
            "WHERE worker_id=? AND revoked_at IS NULL",
            (now, worker_id),
        )
        wallet = self.store.db.execute(
            "UPDATE wallet_worker_tokens SET revoked=1 WHERE worker_id=? AND revoked=0",
            (worker_id,),
        )
        return int(enrolled.rowcount) + int(wallet.rowcount)

    def disable(self, body: Mapping[str, Any], *, worker_id: str) -> Dict[str, Any]:
        reason = body.get("reason") or "user_disabled"
        if not isinstance(reason, str) or not reason.strip():
            raise InferenceError(400, "reason must be a string")
        now = time.time()
        with self.store.lock:
            leased = self.store.db.execute(
                "SELECT job_id FROM inference_jobs WHERE status='leased' AND leased_worker_id=?",
                (worker_id,),
            ).fetchall()
            released = len(leased)
            self.store.db.execute(
                "UPDATE inference_jobs SET status='queued', leased_device_id=NULL, "
                "leased_worker_id=NULL, lease_expires_at=NULL, updated_at=? "
                "WHERE status='leased' AND leased_worker_id=?",
                (now, worker_id),
            )
            self.store.db.execute(
                "UPDATE inference_devices SET state='OFFLINE', disabled=1, active_model=NULL, "
                "active_requests=0, updated_at=? WHERE worker_id=?",
                (now, worker_id),
            )
            self._revoke_worker_tokens_locked(worker_id, now)
            self.store.db.commit()
        return {
            "disabled": True,
            "worker_id": worker_id,
            "released_leases": released,
            "reason": reason.strip(),
        }

    def public_status(self) -> Dict[str, Any]:
        now = time.time()
        try:
            price = int((os.environ.get("COORD_PRICE_PER_1K_WEI") or "0").strip() or "0")
        except ValueError:
            price = 0
        gpus = []
        models = set()
        with self.store.lock:
            rows = self.store.db.execute(
                "SELECT * FROM inference_devices WHERE disabled=0 AND state IN "
                "('READY_INFERENCE','IDLE_MINING','BUSY_INFERENCE') ORDER BY device_id"
            ).fetchall()
        for row in rows:
            heartbeat = row["last_heartbeat_at"]
            if heartbeat is None or (now - float(heartbeat)) > 60:
                continue
            try:
                advertised = json.loads(row["whitelisted_models"] or "[]")
            except json.JSONDecodeError:
                advertised = []
            advertised = [str(item) for item in advertised]
            models.update(advertised)
            gpus.append(
                {
                    "device_id": row["device_id"],
                    "gpu_model": row["gpu_model"],
                    "models": advertised,
                    "state": row["state"],
                    "price_per_1k_wei": price,
                    "w4a16_version": row["w4a16_version"],
                }
            )
        return {
            "online_gpus": gpus,
            "online_workers": len(gpus),
            "models": sorted(models),
            "price_per_1k_wei": price,
        }
