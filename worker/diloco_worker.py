#!/usr/bin/env python3
"""DiLoCo inner-loop worker for consumer GPUs and CI CPU fallback.

Connects to COORD_URL with COORD_WORKER_TOKEN, joins an open round, trains
H inner steps on the assigned shard, and submits a compressed pseudo-gradient.

``diloco-char-lm-v1`` uses the JSON float16 path. ``diloco-gpt-mini-v1``
downloads ``checkpoint.bin``, trains with PyTorch (CUDA when available),
and uploads ``delta.bin``.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Dict, Optional, Tuple

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "coordinator"))

from diloco_blob import (  # noqa: E402
    DilocoBlobError,
    compress_f16_zlib,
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
        with urllib.request.urlopen(req, timeout=60) as resp:  # nosec B310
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
    timeout: int = 120,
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


def _gpt_delta(theta0, theta_h):
    if len(theta0) != len(theta_h):
        raise DilocoMathError("pseudo-gradient length mismatch")
    return [float(a) - float(b) for a, b in zip(theta0, theta_h)]


def _fetch_checkpoint_bin(coord_url: str, token: Optional[str], round_id: int, expected_sha: str):
    status, payload, headers = call_bytes(
        coord_url, "GET", f"/api/v1/diloco/rounds/{int(round_id)}/checkpoint.bin", token=token
    )
    if status != 200:
        raise RuntimeError(f"checkpoint.bin failed: {status} {payload[:200]!r}")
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
    packed = compress_f16_zlib(delta, max_compressed_bytes=32 * 1024 * 1024)
    decoded = decompress_f16_zlib(packed, expected_n=GPT_PARAM_COUNT, max_compressed_bytes=32 * 1024 * 1024)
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
    status, raw, _resp_headers = call_bytes(
        coord_url,
        "POST",
        f"/api/v1/diloco/rounds/{round_id}/delta.bin",
        data=packed,
        token=token,
        headers=headers,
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
    print("SCDO_DILOCO: " + json.dumps(telemetry, sort_keys=True), flush=True)
    if status != 200:
        raise RuntimeError(f"delta.bin submit failed: {status} {submitted}")
    return telemetry


def run_round(
    *,
    coord_url: str,
    token: Optional[str],
    worker_id: str,
    operator: str,
    round_id: Optional[int] = None,
    device: str = "auto",
) -> Dict[str, Any]:
    resolved = detect_device(device)
    if round_id is None:
        status, payload = call(coord_url, "GET", "/api/v1/diloco/status", token=token)
        if status != 200:
            raise RuntimeError(f"status failed: {status} {payload}")
        active = payload.get("active_rounds") or []
        if not active:
            raise RuntimeError("no active DiLoCo round")
        round_id = int(active[0]["round_id"])
    join_body = {"worker_id": worker_id, "operator": operator}
    join_body.update(gpu_telemetry(resolved))
    status, joined = call(
        coord_url,
        "POST",
        f"/api/v1/diloco/rounds/{int(round_id)}/join",
        join_body,
        token=token,
    )
    if status != 200:
        raise RuntimeError(f"join failed: {status} {joined}")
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
    print("SCDO_DILOCO: " + json.dumps(telemetry, sort_keys=True), flush=True)
    if status != 200:
        raise RuntimeError(f"delta submit failed: {status} {submitted}")
    return telemetry


def main(argv: Optional[list] = None) -> int:
    parser = argparse.ArgumentParser(description="SCDO DiLoCo inner-loop worker")
    parser.add_argument("--coord-url", default=os.environ.get("COORD_URL", "http://127.0.0.1:8787"))
    parser.add_argument("--round-id", type=int, default=None)
    parser.add_argument("--worker-id", default=os.environ.get("WORKER_ID", "diloco-worker"))
    parser.add_argument("--operator", default=os.environ.get("WORKER_OPERATOR", os.environ.get("WORKER_ID", "diloco-worker")))
    parser.add_argument("--device", default=os.environ.get("WORKER_DEVICE", "auto"), choices=("auto", "cuda", "cpu"))
    args = parser.parse_args(argv)
    token = (os.environ.get("COORD_WORKER_TOKEN") or "").strip() or None
    try:
        run_round(
            coord_url=args.coord_url,
            token=token,
            worker_id=args.worker_id,
            operator=args.operator,
            round_id=args.round_id,
            device=args.device,
        )
    except (RuntimeError, DilocoMathError, DilocoBlobError, DilocoTorchError) as exc:
        print(f"diloco worker failed: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
