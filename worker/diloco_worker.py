#!/usr/bin/env python3
"""DiLoCo inner-loop worker for consumer GPUs and CI CPU fallback.

Connects to COORD_URL with COORD_WORKER_TOKEN, joins an open round, trains
H inner steps on the assigned shard, and submits a compressed pseudo-gradient.

PyTorch CUDA is used when installed. Otherwise the stdlib compact causal
char-LM in coordinator/diloco_math.py runs on CPU.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Dict, Optional

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "coordinator"))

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

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ImportError:  # CI and default coordinator hosts stay stdlib-only.
    torch = None
    nn = None
    F = None


def _headers(token: Optional[str]) -> Dict[str, str]:
    headers = {"Content-Type": "application/json"}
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


def detect_device() -> str:
    if torch is not None and torch.cuda.is_available():
        return "cuda"
    return "cpu"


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


def run_round(
    *,
    coord_url: str,
    token: Optional[str],
    worker_id: str,
    operator: str,
    round_id: Optional[int] = None,
) -> Dict[str, Any]:
    if round_id is None:
        status, payload = call(coord_url, "GET", "/api/v1/diloco/status", token=token)
        if status != 200:
            raise RuntimeError(f"status failed: {status} {payload}")
        active = payload.get("active_rounds") or []
        if not active:
            raise RuntimeError("no active DiLoCo round")
        round_id = int(active[0]["round_id"])
    status, joined = call(
        coord_url,
        "POST",
        f"/api/v1/diloco/rounds/{int(round_id)}/join",
        {"worker_id": worker_id, "operator": operator},
        token=token,
    )
    if status != 200:
        raise RuntimeError(f"join failed: {status} {joined}")
    if joined.get("model_id") != MODEL_ID:
        raise RuntimeError(f"unsupported model_id {joined.get('model_id')}")
    theta0 = decompress_params(joined["checkpoint"], expected_n=PARAM_COUNT)
    device = detect_device()
    theta_h, local_val_loss = train_inner(theta0, joined, device)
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
    telemetry = {
        "round_id": int(round_id),
        "worker_id": worker_id,
        "operator": operator,
        "device": device,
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
    args = parser.parse_args(argv)
    token = (os.environ.get("COORD_WORKER_TOKEN") or "").strip() or None
    try:
        run_round(
            coord_url=args.coord_url,
            token=token,
            worker_id=args.worker_id,
            operator=args.operator,
            round_id=args.round_id,
        )
    except (RuntimeError, DilocoMathError) as exc:
        print(f"diloco worker failed: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
