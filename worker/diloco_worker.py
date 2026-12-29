#!/usr/bin/env python3
"""DiLoCo inner-loop worker for consumer GPUs and CI CPU fallback.

Connects to COORD_URL with COORD_WORKER_TOKEN, joins an open round, trains
H inner steps on the assigned shard, and submits a compressed pseudo-gradient.

``diloco-char-lm-v1`` uses the JSON float16 path. ``diloco-gpt-mini-v1``
downloads ``checkpoint.bin``, trains with PyTorch (CUDA when available),
and uploads ``delta.bin``.

``--watch`` polls ``GET /api/v1/diloco/status`` and trains each new OPEN
round. Transient network errors retry the same round. Structured
``SCDO_DILOCO: {...}`` lines go to stdout.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import signal
import socket
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Dict, Optional, Set, Tuple

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "coordinator"))

from diloco_blob import (  # noqa: E402
    DilocoBlobError,
    F16_ENCODING,
    INT8_ENCODING,
    compress_f16_zlib,
    compress_int8_zlib,
    decompress_delta_zlib,
    decompress_f16_zlib,
    l2_norm_vec,
    sha256_hex,
)
from diloco_math import (  # noqa: E402
    CTX,
    D_MODEL,
    HIDDEN,
    MODEL_ID,
    PARAM_COUNT,
    VOCAB_SIZE,
    DilocoMathError,
    compress_params,
    decompress_params,
    encode_text,
    evaluate_loss,
    inner_train,
    l2_norm,
    pseudo_gradient,
    shard_text,
)
from diloco_torch import (  # noqa: E402
    MODEL_ID as GPT_MODEL_ID,
    PARAM_COUNT as GPT_PARAM_COUNT,
    DilocoTorchError,
    inner_train as inner_train_gpt,
    require_torch,
    try_import_torch,
)

torch, nn, F = try_import_torch()

SCDO_PREFIX = "SCDO_DILOCO: "
DEFAULT_POLL_INTERVAL = 10.0
MIN_POLL_INTERVAL = 1.0
DEFAULT_MAX_ROUND_RETRIES = 3
JSON_HTTP_TIMEOUT = 60
BLOB_HTTP_TIMEOUT = 120
_PAYOUT_RE = re.compile(r"^0x[0-9a-fA-F]{40}$")
_STOP = threading.Event()
_RETRYABLE_HTTP_STATUS = frozenset({408, 429})
_TERMINAL_HTTP_STATUS = frozenset({400, 401, 403, 404, 409})
_WATCH_ROUND_ERRORS = (
    RuntimeError,
    DilocoMathError,
    DilocoBlobError,
    DilocoTorchError,
    urllib.error.URLError,
    TimeoutError,
    socket.timeout,
    ConnectionError,
    OSError,
)


class DilocoRequestError(RuntimeError):
    """Coordinator HTTP failure that keeps the status code for retry policy."""

    def __init__(self, message: str, status: Optional[int] = None):
        super().__init__(message)
        self.status = status


def _headers(token: Optional[str], content_type: Optional[str] = "application/json") -> Dict[str, str]:
    headers: Dict[str, str] = {}
    if content_type:
        headers["Content-Type"] = content_type
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return headers


def validate_coord_url(base: str, path: str) -> str:
    """Return a reconstructed coordinator URL after scheme and host checks."""
    if not isinstance(path, str) or not path.startswith("/") or path.startswith("//"):
        raise RuntimeError("coordinator path must be an absolute URL path")
    parsed = urllib.parse.urlparse(str(base).strip())
    if parsed.scheme not in ("http", "https"):
        raise RuntimeError(f"COORD_URL must be http or https, got {parsed.scheme!r}")
    if not parsed.hostname:
        raise RuntimeError("COORD_URL must include a hostname")
    if parsed.username or parsed.password:
        raise RuntimeError("COORD_URL must not include credentials")
    host = parsed.hostname
    if ":" in host:
        host = f"[{host}]"
    if parsed.port:
        host = f"{host}:{parsed.port}"
    prefix = (parsed.path or "").rstrip("/")
    safe_base = urllib.parse.urlunparse((parsed.scheme, host, prefix, "", "", ""))
    return safe_base + path


def call(base: str, method: str, path: str, body: Optional[Dict[str, Any]] = None, token: Optional[str] = None):
    data = json.dumps(body).encode("utf-8") if body is not None else None
    url = validate_coord_url(base, path)
    req = urllib.request.Request(url, data=data, method=method, headers=_headers(token))
    try:
        with urllib.request.urlopen(req, timeout=JSON_HTTP_TIMEOUT) as resp:  # nosec B310
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        payload = exc.read()
        try:
            parsed = json.loads(payload.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            parsed = {"error": payload.decode("utf-8", "replace")}
        return exc.code, parsed


def call_bytes(
    base: str,
    method: str,
    path: str,
    data: Optional[bytes] = None,
    token: Optional[str] = None,
    headers: Optional[Dict[str, str]] = None,
    timeout: int = BLOB_HTTP_TIMEOUT,
) -> Tuple[int, bytes, Dict[str, str]]:
    url = validate_coord_url(base, path)
    req_headers = _headers(token, content_type="application/octet-stream" if data is not None else None)
    if headers:
        req_headers.update(headers)
    req = urllib.request.Request(url, data=data, method=method, headers=req_headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:  # nosec B310
            return resp.status, resp.read(), {k: v for k, v in resp.headers.items()}
    except urllib.error.HTTPError as exc:
        payload = exc.read()
        return exc.code, payload, {k: v for k, v in exc.headers.items()} if exc.headers else {}


def detect_device(requested: str = "auto") -> str:
    choice = (requested or "auto").strip().lower()
    if choice not in ("auto", "cuda", "cpu"):
        raise RuntimeError("device must be auto, cuda, or cpu")
    cuda_ok = torch is not None and bool(torch.cuda.is_available())
    if choice == "cpu":
        return "cpu"
    if choice == "cuda":
        if not cuda_ok:
            raise RuntimeError("CUDA was requested but is not available")
        return "cuda"
    if cuda_ok:
        return "cuda"
    if torch is not None:
        print("diloco worker: CUDA unavailable, falling back to CPU", flush=True)
    return "cpu"


def emit_scdo(payload: Dict[str, Any]) -> None:
    """Write one SCDO_DILOCO JSON line and flush so the wallet sidecar can parse it."""
    print(SCDO_PREFIX + json.dumps(payload, sort_keys=True), flush=True)


def resolve_payout_address(cli_value: Optional[str] = None) -> Optional[str]:
    raw = (cli_value or os.environ.get("WORKER_PAYOUT_ADDRESS") or "").strip()
    if not raw:
        return None
    if not _PAYOUT_RE.match(raw):
        raise RuntimeError("payout_address must be a 0x-prefixed 20-byte hex address")
    return "0x" + raw[2:].lower()


def parse_poll_interval(raw: Any) -> float:
    try:
        value = float(raw)
    except (TypeError, ValueError) as exc:
        raise RuntimeError("poll-interval must be a number of seconds") from exc
    if value < MIN_POLL_INTERVAL:
        raise RuntimeError("poll-interval must be >= 1.0")
    return value


def parse_max_rounds(raw: Any) -> int:
    try:
        value = int(raw)
    except (TypeError, ValueError) as exc:
        raise RuntimeError("max-rounds must be an integer") from exc
    if value < 0:
        raise RuntimeError("max-rounds must be >= 0")
    return value


def parse_max_round_retries(raw: Any) -> int:
    try:
        value = int(raw)
    except (TypeError, ValueError) as exc:
        raise RuntimeError("max-round-retries must be an integer") from exc
    if value < 0:
        raise RuntimeError("max-round-retries must be >= 0")
    return value


def request_status(exc: BaseException) -> Optional[int]:
    status = getattr(exc, "status", None)
    if isinstance(status, int):
        return status
    return None


def is_retryable_round_error(exc: BaseException) -> bool:
    status = request_status(exc)
    if status in _TERMINAL_HTTP_STATUS:
        return False
    if status in _RETRYABLE_HTTP_STATUS:
        return True
    if status is not None and status >= 500:
        return True
    if status is not None:
        return False
    return True


def round_counts_as_done(submit_status: Optional[int]) -> bool:
    return submit_status in (200, 409)


def round_event_payload(
    telemetry: Dict[str, Any],
    *,
    event: str,
    status: str,
    payout_address: Optional[str] = None,
) -> Dict[str, Any]:
    payload = dict(telemetry)
    payload["event"] = event
    payload["status"] = status
    if payout_address:
        payload["payout_address"] = payout_address
    for key in (
        "round_id",
        "device",
        "elapsed_s",
        "tokens_per_sec",
        "local_val_loss",
        "peak_vram_mb",
        "submit_status",
    ):
        payload.setdefault(key, None)
    return payload


def gpu_telemetry(device: str) -> Dict[str, Any]:
    info = {
        "device": device,
        "gpu_name": "cpu",
        "peak_vram_mb": 0.0,
    }
    if device == "cuda" and torch is not None and torch.cuda.is_available():
        info["gpu_name"] = torch.cuda.get_device_name(0)
        info["peak_vram_mb"] = float(torch.cuda.max_memory_allocated()) / (1024.0 * 1024.0)
    return info


def _torch_available() -> bool:
    return torch is not None and nn is not None


class TorchCharLM(nn.Module if nn is not None else object):
    """Same layout as the stdlib compact causal LM."""

    def __init__(self):
        if nn is None:
            raise RuntimeError("torch is not installed")
        super().__init__()
        self.embed = nn.Embedding(VOCAB_SIZE, D_MODEL)
        self.w1 = nn.Linear(CTX * D_MODEL, HIDDEN)
        self.w2 = nn.Linear(HIDDEN, VOCAB_SIZE, bias=True)

    def forward(self, ctx_ids):
        embedded = self.embed(ctx_ids).reshape(ctx_ids.shape[0], CTX * D_MODEL)
        hidden = torch.tanh(self.w1(embedded))
        return self.w2(hidden)


def _load_torch_params(model: "TorchCharLM", params) -> None:
    offset = 0
    embed = params[offset:offset + VOCAB_SIZE * D_MODEL]
    offset += VOCAB_SIZE * D_MODEL
    w1 = params[offset:offset + (CTX * D_MODEL) * HIDDEN]
    offset += (CTX * D_MODEL) * HIDDEN
    b1 = params[offset:offset + HIDDEN]
    offset += HIDDEN
    w2 = params[offset:offset + HIDDEN * VOCAB_SIZE]
    offset += HIDDEN * VOCAB_SIZE
    b2 = params[offset:offset + VOCAB_SIZE]
    with torch.no_grad():
        model.embed.weight.copy_(torch.tensor(embed, dtype=torch.float32).view(VOCAB_SIZE, D_MODEL))
        # stdlib W1 is row-major [hidden, in]; Linear.weight is [out, in].
        model.w1.weight.copy_(torch.tensor(w1, dtype=torch.float32).view(HIDDEN, CTX * D_MODEL))
        model.w1.bias.copy_(torch.tensor(b1, dtype=torch.float32))
        # stdlib W2 is [hidden, vocab]; Linear.weight is [vocab, hidden].
        model.w2.weight.copy_(torch.tensor(w2, dtype=torch.float32).view(HIDDEN, VOCAB_SIZE).t().contiguous())
        model.w2.bias.copy_(torch.tensor(b2, dtype=torch.float32))


def _dump_torch_params(model: "TorchCharLM"):
    embed = model.embed.weight.detach().cpu().reshape(-1).tolist()
    w1 = model.w1.weight.detach().cpu().reshape(-1).tolist()
    b1 = model.w1.bias.detach().cpu().reshape(-1).tolist()
    w2 = model.w2.weight.detach().cpu().t().contiguous().reshape(-1).tolist()
    b2 = model.w2.bias.detach().cpu().reshape(-1).tolist()
    return embed + w1 + b1 + w2 + b2


def inner_train_torch(theta0, *, shard_id: int, seed: int, steps: int, lr: float, optimizer: str, n_shards: int, device: str):
    model = TorchCharLM().to(device)
    _load_torch_params(model, theta0)
    text = shard_text(shard_id, n_shards=n_shards)
    ids = encode_text(text)
    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(seed))
    opt_name = (optimizer or "adamw").lower()
    if opt_name == "sgd":
        opt = torch.optim.SGD(model.parameters(), lr=lr)
    else:
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    span = len(ids) - CTX
    model.train()
    for _ in range(int(steps)):
        t = CTX + int(torch.randint(0, span, (1,), generator=gen).item())
        ctx = torch.tensor([ids[t - CTX:t]], dtype=torch.long, device=device)
        target = torch.tensor([ids[t]], dtype=torch.long, device=device)
        opt.zero_grad(set_to_none=True)
        logits = model(ctx)
        loss = F.cross_entropy(logits, target)
        loss.backward()
        opt.step()
    theta_h = _dump_torch_params(model)
    return theta_h, evaluate_loss(theta_h)


def train_inner(theta0, join: Dict[str, Any], device: str):
    kwargs = dict(
        shard_id=int(join["shard_id"]),
        seed=int(join["seed"]),
        steps=int(join["inner_steps"]),
        lr=float(join.get("inner_lr") or 0.02),
        optimizer=str(join.get("optimizer") or "adamw"),
        n_shards=int(join.get("n_shards") or 2),
    )
    if device == "cuda" and _torch_available():
        return inner_train_torch(theta0, device=device, **kwargs)
    return inner_train(theta0, **kwargs)


def resolve_delta_encoding(raw: Optional[str] = None) -> str:
    text = (raw if raw is not None else os.environ.get("DILOCO_DELTA_ENCODING") or F16_ENCODING)
    encoding = str(text).strip().lower() or F16_ENCODING
    if encoding not in (F16_ENCODING, INT8_ENCODING):
        raise RuntimeError("DILOCO_DELTA_ENCODING must be f16-zlib or int8-zlib")
    return encoding


def compress_gpt_delta(delta, encoding: Optional[str] = None) -> Tuple[bytes, Any]:
    chosen = resolve_delta_encoding(encoding)
    limit = 32 * 1024 * 1024
    if chosen == INT8_ENCODING:
        packed = compress_int8_zlib(delta, max_compressed_bytes=limit)
    else:
        packed = compress_f16_zlib(delta, max_compressed_bytes=limit)
    decoded = decompress_delta_zlib(packed, expected_n=GPT_PARAM_COUNT, max_compressed_bytes=limit)
    return packed, decoded


def _gpt_delta(theta0, theta_h):
    if len(theta0) != len(theta_h):
        raise DilocoMathError("pseudo-gradient length mismatch")
    return [float(a) - float(b) for a, b in zip(theta0, theta_h)]


def _fetch_checkpoint_bin(coord_url: str, token: Optional[str], round_id: int, expected_sha: str):
    status, payload, headers = call_bytes(
        coord_url,
        "GET",
        f"/api/v1/diloco/rounds/{int(round_id)}/checkpoint.bin",
        token=token,
        timeout=BLOB_HTTP_TIMEOUT,
    )
    if status != 200:
        raise DilocoRequestError(
            f"checkpoint.bin failed: {status} {payload[:200]!r}",
            status=status,
        )
    claimed = (headers.get("X-Checkpoint-Sha256") or headers.get("x-checkpoint-sha256") or "").strip().lower()
    if expected_sha and claimed and claimed != expected_sha:
        raise RuntimeError("checkpoint.bin sha256 does not match the join response")
    payload_sha = (headers.get("X-Payload-Sha256") or headers.get("x-payload-sha256") or "").strip().lower()
    if payload_sha and payload_sha != sha256_hex(payload):
        raise RuntimeError("checkpoint.bin payload sha256 mismatch")
    return decompress_f16_zlib(payload, expected_n=GPT_PARAM_COUNT, max_compressed_bytes=32 * 1024 * 1024)


def run_gpt_round(
    *,
    coord_url: str,
    token: Optional[str],
    worker_id: str,
    operator: str,
    joined: Dict[str, Any],
    device: str,
    payout_address: Optional[str] = None,
) -> Dict[str, Any]:
    require_torch()
    round_id = int(joined["round_id"])
    theta0 = _fetch_checkpoint_bin(coord_url, token, round_id, str(joined.get("base_checkpoint_sha256") or ""))
    started = time.perf_counter()
    theta_h, local_val_loss, train_info = inner_train_gpt(
        theta0,
        shard_id=int(joined["shard_id"]),
        seed=int(joined["seed"]),
        steps=int(joined["inner_steps"]),
        lr=float(joined.get("inner_lr") or 3e-4),
        optimizer=str(joined.get("optimizer") or "adamw"),
        n_shards=int(joined.get("n_shards") or 4),
        device=device,
    )
    elapsed_s = time.perf_counter() - started
    delta = _gpt_delta(theta0, theta_h)
    packed, decoded = compress_gpt_delta(delta)
    digest = sha256_hex(packed)
    headers = {
        "X-Worker-Id": worker_id,
        "X-Operator": operator,
        "X-Steps-Completed": str(int(joined["inner_steps"])),
        "X-Local-Val-Loss": str(float(local_val_loss)),
        "X-Delta-Sha256": digest,
        "X-Delta-L2-Norm": str(float(l2_norm_vec(decoded))),
        "X-Device": str(train_info.get("device") or device),
        "X-Gpu-Name": str(train_info.get("gpu_name") or "cpu"),
        "X-Peak-Vram-Mb": str(float(train_info.get("peak_vram_mb") or 0.0)),
        "X-Tokens-Per-Sec": str(float(train_info.get("tokens_per_sec") or 0.0)),
    }
    if payout_address:
        headers["X-Payout-Address"] = payout_address
    status, raw, _resp_headers = call_bytes(
        coord_url,
        "POST",
        f"/api/v1/diloco/rounds/{round_id}/delta.bin",
        data=packed,
        token=token,
        headers=headers,
        timeout=BLOB_HTTP_TIMEOUT,
    )
    try:
        submitted = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        submitted = {"error": raw.decode("utf-8", "replace")}
    telemetry = {
        "round_id": round_id,
        "worker_id": worker_id,
        "operator": operator,
        "model_id": GPT_MODEL_ID,
        "device": train_info.get("device") or device,
        "gpu_name": train_info.get("gpu_name"),
        "peak_vram_mb": train_info.get("peak_vram_mb"),
        "tokens_per_sec": train_info.get("tokens_per_sec"),
        "elapsed_s": elapsed_s,
        "shard_id": joined["shard_id"],
        "seed": joined["seed"],
        "inner_steps": joined["inner_steps"],
        "local_val_loss": local_val_loss,
        "delta_l2_norm": float(l2_norm_vec(decoded)),
        "payload_sha256": digest,
        "submit_status": status,
        "submit": submitted,
    }
    event = "completed" if status == 200 else "failed"
    round_status = "submitted" if status == 200 else "submit_failed"
    emit_scdo(round_event_payload(
        telemetry, event=event, status=round_status, payout_address=payout_address
    ))
    if status != 200:
        raise DilocoRequestError(
            f"delta.bin submit failed: {status} {submitted}",
            status=status,
        )
    return telemetry


def run_round(
    *,
    coord_url: str,
    token: Optional[str],
    worker_id: str,
    operator: str,
    round_id: Optional[int] = None,
    device: str = "auto",
    payout_address: Optional[str] = None,
) -> Dict[str, Any]:
    resolved = detect_device(device)
    if round_id is None:
        status, payload = call(coord_url, "GET", "/api/v1/diloco/status", token=token)
        if status != 200:
            raise DilocoRequestError(f"status failed: {status} {payload}", status=status)
        active = payload.get("active_rounds") or []
        if not active:
            raise RuntimeError("no active DiLoCo round")
        round_id = int(active[0]["round_id"])
    join_body = {"worker_id": worker_id, "operator": operator}
    if payout_address:
        join_body["payout_address"] = payout_address
    join_body.update(gpu_telemetry(resolved))
    status, joined = call(
        coord_url,
        "POST",
        f"/api/v1/diloco/rounds/{int(round_id)}/join",
        join_body,
        token=token,
    )
    if status != 200:
        raise DilocoRequestError(f"join failed: {status} {joined}", status=status)
    model_id = joined.get("model_id")
    if model_id == GPT_MODEL_ID:
        if not _torch_available():
            raise RuntimeError(
                "diloco-gpt-mini-v1 requires PyTorch. Install torch with CUDA support "
                "on this miner, or join a diloco-char-lm-v1 round."
            )
        return run_gpt_round(
            coord_url=coord_url,
            token=token,
            worker_id=worker_id,
            operator=operator,
            joined=joined,
            device=resolved,
            payout_address=payout_address,
        )
    if model_id != MODEL_ID:
        raise RuntimeError(f"unsupported model_id {model_id}")
    theta0 = decompress_params(joined["checkpoint"], expected_n=PARAM_COUNT)
    started = time.perf_counter()
    theta_h, local_val_loss = train_inner(theta0, joined, resolved)
    elapsed_s = time.perf_counter() - started
    delta = pseudo_gradient(theta0, theta_h)
    packed = compress_params(delta)
    decoded = decompress_params(packed, expected_n=PARAM_COUNT)
    body = {
        "worker_id": worker_id,
        "operator": operator,
        "steps_completed": int(joined["inner_steps"]),
        "local_val_loss": float(local_val_loss),
        "delta_l2_norm": float(l2_norm(decoded)),
        "delta": packed,
    }
    if payout_address:
        body["payout_address"] = payout_address
    status, submitted = call(
        coord_url,
        "POST",
        f"/api/v1/diloco/rounds/{int(round_id)}/delta",
        body,
        token=token,
    )
    gpu = gpu_telemetry(resolved)
    telemetry = {
        "round_id": int(round_id),
        "worker_id": worker_id,
        "operator": operator,
        "model_id": MODEL_ID,
        "device": resolved,
        "gpu_name": gpu["gpu_name"],
        "peak_vram_mb": gpu["peak_vram_mb"],
        "tokens_per_sec": None,
        "elapsed_s": elapsed_s,
        "shard_id": joined["shard_id"],
        "seed": joined["seed"],
        "inner_steps": joined["inner_steps"],
        "local_val_loss": local_val_loss,
        "delta_l2_norm": body["delta_l2_norm"],
        "payload_sha256": packed["payload_sha256"],
        "submit_status": status,
        "submit": submitted,
    }
    if payout_address:
        telemetry["payout_address"] = payout_address
    event = "completed" if status == 200 else "failed"
    round_status = "submitted" if status == 200 else "submit_failed"
    emit_scdo(round_event_payload(
        telemetry, event=event, status=round_status, payout_address=payout_address
    ))
    if status != 200:
        raise DilocoRequestError(
            f"delta submit failed: {status} {submitted}",
            status=status,
        )
    return telemetry


def open_round_ids(payload: Dict[str, Any]) -> list:
    found = []
    for item in payload.get("active_rounds") or []:
        if not isinstance(item, dict):
            continue
        if str(item.get("status") or "") != "OPEN":
            continue
        try:
            found.append(int(item["round_id"]))
        except (KeyError, TypeError, ValueError):
            continue
    return found


def _status_payload(
    *,
    event: str,
    device: str,
    payout_address: Optional[str],
    extra: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    payload = {
        "event": event,
        "round_id": None,
        "status": event,
        "device": device,
        "elapsed_s": None,
        "tokens_per_sec": None,
        "local_val_loss": None,
        "peak_vram_mb": None,
        "submit_status": None,
    }
    if payout_address:
        payload["payout_address"] = payout_address
    if extra:
        payload.update(extra)
    return payload


def _install_stop_handlers() -> None:
    def _handle(_signum, _frame):
        _STOP.set()

    signal.signal(signal.SIGINT, _handle)
    signal.signal(signal.SIGTERM, _handle)


def _emit_round_error(
    *,
    round_id: int,
    device: str,
    payout_address: Optional[str],
    error: str,
    retry: int,
    will_retry: bool,
    submit_status: Optional[int] = None,
) -> None:
    emit_scdo(_status_payload(
        event="error",
        device=device,
        payout_address=payout_address,
        extra={
            "round_id": int(round_id),
            "status": "error",
            "error": error,
            "retry": int(retry),
            "will_retry": bool(will_retry),
            "submit_status": submit_status,
        },
    ))


def _run_watched_round(
    *,
    coord_url: str,
    token: Optional[str],
    worker_id: str,
    operator: str,
    round_id: int,
    device: str,
    payout_address: Optional[str],
) -> Dict[str, Any]:
    try:
        telemetry = run_round(
            coord_url=coord_url,
            token=token,
            worker_id=worker_id,
            operator=operator,
            round_id=round_id,
            device=device,
            payout_address=payout_address,
        )
        status = 200
        if isinstance(telemetry, dict) and telemetry.get("submit_status") is not None:
            status = int(telemetry["submit_status"])
        return {"ok": True, "submit_status": status, "error": None, "exc": None}
    except _WATCH_ROUND_ERRORS as exc:
        return {
            "ok": False,
            "submit_status": request_status(exc),
            "error": str(exc),
            "exc": exc,
        }


def _watch_exit_code(*, stopper: threading.Event, rounds_done: int, limit: int) -> int:
    if limit and rounds_done >= limit:
        return 0
    if stopper.is_set():
        return 0
    return 1


def watch_rounds(
    *,
    coord_url: str,
    token: Optional[str],
    worker_id: str,
    operator: str,
    device: str = "auto",
    payout_address: Optional[str] = None,
    poll_interval: float = DEFAULT_POLL_INTERVAL,
    max_rounds: int = 0,
    max_round_retries: int = DEFAULT_MAX_ROUND_RETRIES,
    stop_event: Optional[threading.Event] = None,
) -> int:
    """Poll for OPEN DiLoCo rounds and train each successful round."""
    resolved = detect_device(device)
    interval = parse_poll_interval(poll_interval)
    limit = parse_max_rounds(max_rounds)
    retry_limit = parse_max_round_retries(max_round_retries)
    stopper = stop_event if stop_event is not None else _STOP
    seen_rounds: Set[int] = set()
    retry_counts: Dict[int, int] = {}
    rounds_done = 0
    emit_scdo(_status_payload(
        event="watching",
        device=resolved,
        payout_address=payout_address,
        extra={
            "poll_interval": interval,
            "max_rounds": limit,
            "max_round_retries": retry_limit,
        },
    ))
    while not stopper.is_set():
        pending, poll_error = _poll_open_rounds(coord_url, token, seen_rounds)
        if poll_error:
            emit_scdo(_status_payload(
                event="error",
                device=resolved,
                payout_address=payout_address,
                extra={"status": "error", "error": poll_error, "will_retry": True},
            ))
            if stopper.wait(timeout=interval):
                break
            continue
        if not pending:
            emit_scdo(_status_payload(
                event="idle",
                device=resolved,
                payout_address=payout_address,
            ))
            if stopper.wait(timeout=interval):
                break
            continue
        rounds_done, should_stop = _run_pending_rounds(
            pending,
            seen_rounds=seen_rounds,
            retry_counts=retry_counts,
            rounds_done=rounds_done,
            limit=limit,
            retry_limit=retry_limit,
            interval=interval,
            stopper=stopper,
            coord_url=coord_url,
            token=token,
            worker_id=worker_id,
            operator=operator,
            device=device,
            payout_address=payout_address,
        )
        if should_stop:
            break
    return _watch_exit_code(stopper=stopper, rounds_done=rounds_done, limit=limit)


def _poll_open_rounds(coord_url: str, token: Optional[str], seen_rounds: Set[int]):
    try:
        status, payload = call(coord_url, "GET", "/api/v1/diloco/status", token=token)
        if status != 200:
            raise DilocoRequestError(f"status failed: {status} {payload}", status=status)
        pending = [rid for rid in open_round_ids(payload) if rid not in seen_rounds]
        return pending, None
    except (RuntimeError, OSError, urllib.error.URLError, TimeoutError, ValueError) as exc:
        return [], str(exc)


def _mark_round_done(
    round_id: int,
    *,
    seen_rounds: Set[int],
    rounds_done: int,
    submit_status: Optional[int],
) -> int:
    seen_rounds.add(int(round_id))
    if round_counts_as_done(submit_status):
        return rounds_done + 1
    return rounds_done


def _handle_round_failure(
    *,
    round_id: int,
    result: Dict[str, Any],
    seen_rounds: Set[int],
    retry_counts: Dict[int, int],
    retry_limit: int,
    rounds_done: int,
    device: str,
    payout_address: Optional[str],
) -> tuple:
    status = result.get("submit_status")
    error = str(result.get("error") or "round failed")
    if status == 409:
        done = _mark_round_done(
            round_id, seen_rounds=seen_rounds, rounds_done=rounds_done, submit_status=409
        )
        return done, False
    retryable = True
    exc = result.get("exc")
    if isinstance(exc, BaseException):
        retryable = is_retryable_round_error(exc)
    elif status is not None:
        retryable = is_retryable_round_error(DilocoRequestError(error, status=status))
    retry = retry_counts.get(int(round_id), 0) + 1
    retry_counts[int(round_id)] = retry
    will_retry = retryable and retry <= retry_limit
    _emit_round_error(
        round_id=round_id,
        device=device,
        payout_address=payout_address,
        error=error,
        retry=retry,
        will_retry=will_retry,
        submit_status=status if isinstance(status, int) else None,
    )
    if not will_retry:
        seen_rounds.add(int(round_id))
    return rounds_done, will_retry


def _run_pending_rounds(
    pending: list,
    *,
    seen_rounds: Set[int],
    retry_counts: Dict[int, int],
    rounds_done: int,
    limit: int,
    retry_limit: int,
    interval: float,
    stopper: threading.Event,
    coord_url: str,
    token: Optional[str],
    worker_id: str,
    operator: str,
    device: str,
    payout_address: Optional[str],
):
    done = rounds_done
    for round_id in pending:
        if stopper.is_set():
            return done, True
        result = _run_watched_round(
            coord_url=coord_url,
            token=token,
            worker_id=worker_id,
            operator=operator,
            round_id=int(round_id),
            device=device,
            payout_address=payout_address,
        )
        if result.get("ok") and round_counts_as_done(result.get("submit_status")):
            done = _mark_round_done(
                int(round_id),
                seen_rounds=seen_rounds,
                rounds_done=done,
                submit_status=result.get("submit_status"),
            )
            if limit and done >= limit:
                return done, True
            continue
        done, will_retry = _handle_round_failure(
            round_id=int(round_id),
            result=result,
            seen_rounds=seen_rounds,
            retry_counts=retry_counts,
            retry_limit=retry_limit,
            rounds_done=done,
            device=device,
            payout_address=payout_address,
        )
        if result.get("submit_status") == 409 and limit and done >= limit:
            return done, True
        if will_retry:
            if stopper.wait(timeout=interval):
                return done, True
            return done, False
    return done, False


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="SCDO DiLoCo inner-loop worker")
    parser.add_argument("--coord-url", default=os.environ.get("COORD_URL", "http://127.0.0.1:8787"))
    parser.add_argument("--round-id", type=int, default=None)
    parser.add_argument("--worker-id", default=os.environ.get("WORKER_ID", "diloco-worker"))
    parser.add_argument("--operator", default=os.environ.get("WORKER_OPERATOR", os.environ.get("WORKER_ID", "diloco-worker")))
    parser.add_argument("--device", default=os.environ.get("WORKER_DEVICE", "auto"), choices=("auto", "cuda", "cpu"))
    parser.add_argument("--payout-address", default=os.environ.get("WORKER_PAYOUT_ADDRESS"))
    parser.add_argument("--watch", action="store_true")
    parser.add_argument("--poll-interval", type=float, default=DEFAULT_POLL_INTERVAL)
    parser.add_argument("--max-rounds", type=int, default=0)
    parser.add_argument("--max-round-retries", type=int, default=DEFAULT_MAX_ROUND_RETRIES)
    parser.add_argument(
        "--delta-encoding",
        default=os.environ.get("DILOCO_DELTA_ENCODING", F16_ENCODING),
        choices=(F16_ENCODING, INT8_ENCODING),
        help="GPT mini delta codec. Default f16-zlib keeps existing workers compatible.",
    )
    return parser


def main(argv: Optional[list] = None) -> int:
    args = _build_parser().parse_args(argv)
    token = (os.environ.get("COORD_WORKER_TOKEN") or "").strip() or None
    try:
        payout = resolve_payout_address(args.payout_address)
        poll_interval = parse_poll_interval(args.poll_interval)
        max_rounds = parse_max_rounds(args.max_rounds)
        max_round_retries = parse_max_round_retries(args.max_round_retries)
        os.environ["DILOCO_DELTA_ENCODING"] = resolve_delta_encoding(args.delta_encoding)
        if args.watch:
            _STOP.clear()
            _install_stop_handlers()
            return watch_rounds(
                coord_url=args.coord_url,
                token=token,
                worker_id=args.worker_id,
                operator=args.operator,
                device=args.device,
                payout_address=payout,
                poll_interval=poll_interval,
                max_rounds=max_rounds,
                max_round_retries=max_round_retries,
            )
        run_round(
            coord_url=args.coord_url,
            token=token,
            worker_id=args.worker_id,
            operator=args.operator,
            round_id=args.round_id,
            device=args.device,
            payout_address=payout,
        )
    except (RuntimeError, DilocoMathError, DilocoBlobError, DilocoTorchError, OSError) as exc:
        print(f"diloco worker failed: {exc}", file=sys.stderr)
        emit_scdo({
            "event": "failed",
            "round_id": args.round_id,
            "status": "failed",
            "device": None,
            "elapsed_s": None,
            "tokens_per_sec": None,
            "local_val_loss": None,
            "peak_vram_mb": None,
            "submit_status": None,
            "error": str(exc),
        })
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
