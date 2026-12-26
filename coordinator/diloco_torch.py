"""Byte-level causal Transformer for DiLoCo GPU miners.

``diloco-gpt-mini-v1`` is sized for 8-12 GB consumer cards. PyTorch is
imported lazily so the coordinator and stdlib tests still run when torch
is absent. Coordinator aggregation stays in float32 via ``diloco_blob``.
"""
from __future__ import annotations

import math
import random
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

from diloco_blob import Vector, as_f32
from diloco_math import DilocoMathError

MODEL_ID = "diloco-gpt-mini-v1"
VOCAB_SIZE = 256
BLOCK_SIZE = 256
N_EMBD = 256
N_HEAD = 4
N_LAYER = 6
FFN_MULT = 4
HEAD_DIM = N_EMBD // N_HEAD

DEFAULT_INNER_LR = 3e-4
DEFAULT_MAX_DELTA_NORM = 10_000.0
DEFAULT_BATCH_SIZE = 8

CORPUS = (
    "the gold miner trains a small transformer on a home gpu. "
    "idle consumer cards join the scdo pool and share verified work. "
    "diloco keeps wan traffic to one pseudo-gradient per miner per round. "
)
TRAIN_BYTES = b"".join(
    f"block {i:04d} {CORPUS}".encode("utf-8") for i in range(160)
)
VAL_BYTES = (CORPUS * 8).encode("utf-8")

_INIT_CACHE: Dict[int, Any] = {}


class DilocoTorchError(DilocoMathError):
    """Raised when the GPT mini model cannot train or evaluate."""


def try_import_torch():
    try:
        import torch
        import torch.nn as nn
        import torch.nn.functional as F
    except ImportError:
        return None, None, None
    return torch, nn, F


def require_torch():
    torch, nn, functional = try_import_torch()
    if torch is None:
        raise DilocoTorchError(
            "diloco-gpt-mini-v1 requires PyTorch. Install a CUDA build of torch "
            "on the miner, or use diloco-char-lm-v1 for the stdlib CPU path."
        )
    return torch, nn, functional


def _linear_count(out_features: int, in_features: int, bias: bool = True) -> int:
    return out_features * in_features + (out_features if bias else 0)


INIT_NORMAL = 0
INIT_ZEROS = 1
INIT_ONES = 2


def param_layout() -> Tuple[Tuple[str, int, float, int], ...]:
    """Return (name, count, init_std, init_kind) entries in flatten order."""
    ffn = N_EMBD * FFN_MULT
    rows: List[Tuple[str, int, float, int]] = [
        ("tok_emb", VOCAB_SIZE * N_EMBD, 0.02, INIT_NORMAL),
        ("pos_emb", BLOCK_SIZE * N_EMBD, 0.02, INIT_NORMAL),
    ]
    for idx in range(N_LAYER):
        prefix = f"block{idx}"
        rows.extend(
            (
                (f"{prefix}.ln1.weight", N_EMBD, 1.0, INIT_ONES),
                (f"{prefix}.ln1.bias", N_EMBD, 0.0, INIT_ZEROS),
                (f"{prefix}.attn.qkv.weight", _linear_count(3 * N_EMBD, N_EMBD, bias=False), 0.02, INIT_NORMAL),
                (f"{prefix}.attn.qkv.bias", 3 * N_EMBD, 0.0, INIT_ZEROS),
                (f"{prefix}.attn.proj.weight", _linear_count(N_EMBD, N_EMBD, bias=False), 0.02, INIT_NORMAL),
                (f"{prefix}.attn.proj.bias", N_EMBD, 0.0, INIT_ZEROS),
                (f"{prefix}.ln2.weight", N_EMBD, 1.0, INIT_ONES),
                (f"{prefix}.ln2.bias", N_EMBD, 0.0, INIT_ZEROS),
                (f"{prefix}.mlp.fc.weight", _linear_count(ffn, N_EMBD, bias=False), 0.02, INIT_NORMAL),
                (f"{prefix}.mlp.fc.bias", ffn, 0.0, INIT_ZEROS),
                (f"{prefix}.mlp.proj.weight", _linear_count(N_EMBD, ffn, bias=False), 0.02, INIT_NORMAL),
                (f"{prefix}.mlp.proj.bias", N_EMBD, 0.0, INIT_ZEROS),
            )
        )
    rows.extend(
        (
            ("ln_f.weight", N_EMBD, 1.0, INIT_ONES),
            ("ln_f.bias", N_EMBD, 0.0, INIT_ZEROS),
        )
    )
    return tuple(rows)


PARAM_LAYOUT = param_layout()
PARAM_COUNT = sum(count for _, count, _, _ in PARAM_LAYOUT)


def default_n_shards(min_participants: int) -> int:
    return max(int(min_participants), 4)


def shard_bytes(shard_id: int, n_shards: int = 4) -> bytes:
    """Deterministic contiguous training shard with BLOCK_SIZE overlap."""
    n_shards = max(int(n_shards), 1)
    shard_id = int(shard_id) % n_shards
    n = len(TRAIN_BYTES)
    width = max(n // n_shards, BLOCK_SIZE + 2)
    start = shard_id * (n // n_shards)
    end = n if shard_id == n_shards - 1 else min(n, start + width + BLOCK_SIZE)
    start = max(0, start - (BLOCK_SIZE if shard_id else 0))
    return TRAIN_BYTES[start:end]


def _fill_tensor(count: int, scale: float, init_kind: int, rng: random.Random) -> List[float]:
    if init_kind == INIT_ONES:
        return [1.0] * count
    if init_kind == INIT_ZEROS:
        return [0.0] * count
    return [rng.gauss(0.0, scale) for _ in range(count)]


def init_params(seed: int = 42):
    cached = _INIT_CACHE.get(int(seed))
    if cached is not None:
        return as_f32(cached)
    try:
        import numpy as np
    except ImportError:
        np = None
    if np is not None:
        rng = np.random.default_rng(int(seed))
        chunks = []
        for _name, count, scale, init_kind in PARAM_LAYOUT:
            if init_kind == INIT_ONES:
                chunks.append(np.ones(count, dtype=np.float32))
            elif init_kind == INIT_ZEROS:
                chunks.append(np.zeros(count, dtype=np.float32))
            else:
                chunks.append(rng.normal(0.0, scale, size=count).astype(np.float32))
        values = np.concatenate(chunks)
        _INIT_CACHE[int(seed)] = values
        return as_f32(values)
    rng = random.Random(int(seed))
    params: List[float] = []
    for _name, count, scale, init_kind in PARAM_LAYOUT:
        params.extend(_fill_tensor(count, scale, init_kind, rng))
    packed = as_f32(params)
    _INIT_CACHE[int(seed)] = packed
    return as_f32(packed)


def _build_module():
    torch, nn, functional = require_torch()

    class CausalSelfAttention(nn.Module):
        def __init__(self):
            super().__init__()
            self.qkv = nn.Linear(N_EMBD, 3 * N_EMBD)
            self.proj = nn.Linear(N_EMBD, N_EMBD)
            mask = torch.tril(torch.ones(BLOCK_SIZE, BLOCK_SIZE)).view(1, 1, BLOCK_SIZE, BLOCK_SIZE)
            self.register_buffer("mask", mask)

        def forward(self, x):
            batch, steps, width = x.shape
            qkv = self.qkv(x).view(batch, steps, 3, N_HEAD, HEAD_DIM)
            query, key, value = qkv.unbind(dim=2)
            query = query.transpose(1, 2)
            key = key.transpose(1, 2)
            value = value.transpose(1, 2)
            scale = 1.0 / math.sqrt(HEAD_DIM)
            att = (query @ key.transpose(-2, -1)) * scale
            att = att.masked_fill(self.mask[:, :, :steps, :steps] == 0, float("-inf"))
            att = functional.softmax(att, dim=-1)
            out = (att @ value).transpose(1, 2).contiguous().view(batch, steps, width)
            return self.proj(out)

    class Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.ln1 = nn.LayerNorm(N_EMBD)
            self.attn = CausalSelfAttention()
            self.ln2 = nn.LayerNorm(N_EMBD)
            self.mlp_fc = nn.Linear(N_EMBD, N_EMBD * FFN_MULT)
            self.mlp_proj = nn.Linear(N_EMBD * FFN_MULT, N_EMBD)

        def forward(self, x):
            x = x + self.attn(self.ln1(x))
            hidden = functional.gelu(self.mlp_fc(self.ln2(x)))
            return x + self.mlp_proj(hidden)

    class MiniGPT(nn.Module):
        def __init__(self):
            super().__init__()
            self.tok_emb = nn.Embedding(VOCAB_SIZE, N_EMBD)
            self.pos_emb = nn.Embedding(BLOCK_SIZE, N_EMBD)
            self.blocks = nn.ModuleList(Block() for _ in range(N_LAYER))
            self.ln_f = nn.LayerNorm(N_EMBD)

        def forward(self, idx):
            _batch, steps = idx.shape
            if steps > BLOCK_SIZE:
                raise DilocoTorchError("sequence is longer than the context window")
            pos = torch.arange(steps, device=idx.device)
            x = self.tok_emb(idx) + self.pos_emb(pos)
            for block in self.blocks:
                x = block(x)
            logits = self.ln_f(x) @ self.tok_emb.weight.t()
            return logits

    return MiniGPT()


def _named_tensors(model) -> List[Tuple[str, Any]]:
    tensors = [
        ("tok_emb", model.tok_emb.weight),
        ("pos_emb", model.pos_emb.weight),
    ]
    for idx, block in enumerate(model.blocks):
        prefix = f"block{idx}"
        tensors.extend(
            (
                (f"{prefix}.ln1.weight", block.ln1.weight),
                (f"{prefix}.ln1.bias", block.ln1.bias),
                (f"{prefix}.attn.qkv.weight", block.attn.qkv.weight),
                (f"{prefix}.attn.qkv.bias", block.attn.qkv.bias),
                (f"{prefix}.attn.proj.weight", block.attn.proj.weight),
                (f"{prefix}.attn.proj.bias", block.attn.proj.bias),
                (f"{prefix}.ln2.weight", block.ln2.weight),
                (f"{prefix}.ln2.bias", block.ln2.bias),
                (f"{prefix}.mlp.fc.weight", block.mlp_fc.weight),
                (f"{prefix}.mlp.fc.bias", block.mlp_fc.bias),
                (f"{prefix}.mlp.proj.weight", block.mlp_proj.weight),
                (f"{prefix}.mlp.proj.bias", block.mlp_proj.bias),
            )
        )
    tensors.extend((("ln_f.weight", model.ln_f.weight), ("ln_f.bias", model.ln_f.bias)))
    return tensors


def load_params(model, params: Vector) -> None:
    torch, _nn, _f = require_torch()
    flat = torch.tensor(list(as_f32(params)), dtype=torch.float32)
    if flat.numel() != PARAM_COUNT:
        raise DilocoTorchError(f"expected {PARAM_COUNT} parameters, got {flat.numel()}")
    offset = 0
    with torch.no_grad():
        for name, tensor in _named_tensors(model):
            count = tensor.numel()
            chunk = flat[offset:offset + count].view_as(tensor)
            tensor.copy_(chunk)
            offset += count
    if offset != PARAM_COUNT:
        raise DilocoTorchError("parameter layout does not cover the full vector")


def dump_params(model):
    torch, _nn, _f = require_torch()
    pieces = [tensor.detach().to(dtype=torch.float32).reshape(-1).cpu() for _n, tensor in _named_tensors(model)]
    flat = torch.cat(pieces)
    if flat.numel() != PARAM_COUNT:
        raise DilocoTorchError("dumped parameter count mismatch")
    return as_f32(flat.tolist())


def _grad_scaler(torch, enabled: bool):
    amp = getattr(torch, "amp", None)
    scaler_cls = getattr(amp, "GradScaler", None) if amp is not None else None
    if scaler_cls is not None:
        try:
            return scaler_cls("cuda", enabled=enabled)
        except TypeError:
            return scaler_cls(enabled=enabled)
    return torch.cuda.amp.GradScaler(enabled=enabled)


def _amp_dtype(torch, device: str):
    if device != "cuda" or not torch.cuda.is_available():
        return None
    if hasattr(torch.cuda, "is_bf16_supported") and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float16


def _batch_from_ids(torch, ids: Sequence[int], starts: Sequence[int], device: str):
    xs = []
    ys = []
    for start in starts:
        window = ids[start:start + BLOCK_SIZE + 1]
        xs.append(window[:-1])
        ys.append(window[1:])
    x = torch.tensor(xs, dtype=torch.long, device=device)
    y = torch.tensor(ys, dtype=torch.long, device=device)
    return x, y


def evaluate_loss(params: Vector, data: bytes = VAL_BYTES, device: str = "cpu") -> float:
    torch, _nn, functional = require_torch()
    model = _build_module().to(device)
    load_params(model, params)
    model.eval()
    ids = list(data)
    if len(ids) <= BLOCK_SIZE:
        raise DilocoTorchError("evaluation text is shorter than the context window")
    total = 0.0
    count = 0
    with torch.no_grad():
        for start in range(0, len(ids) - BLOCK_SIZE, BLOCK_SIZE):
            x, y = _batch_from_ids(torch, ids, [start], device)
            logits = model(x)
            loss = functional.cross_entropy(logits.reshape(-1, VOCAB_SIZE), y.reshape(-1), reduction="sum")
            total += float(loss.item())
            count += int(y.numel())
    if count <= 0:
        raise DilocoTorchError("evaluation produced no tokens")
    return total / float(count)


def _make_optimizer(torch, model, optimizer: str, lr: float):
    opt_name = (optimizer or "adamw").strip().lower()
    if opt_name == "sgd":
        return torch.optim.SGD(model.parameters(), lr=lr)
    if opt_name == "adamw":
        return torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    raise DilocoTorchError("optimizer must be adamw or sgd")


def _train_step(torch, functional, model, opt, x, y, amp_dtype, scaler) -> None:
    opt.zero_grad(set_to_none=True)
    if amp_dtype is None:
        logits = model(x)
        loss = functional.cross_entropy(logits.reshape(-1, VOCAB_SIZE), y.reshape(-1))
        loss.backward()
        opt.step()
        return
    with torch.autocast(device_type="cuda", dtype=amp_dtype):
        logits = model(x)
        loss = functional.cross_entropy(logits.reshape(-1, VOCAB_SIZE), y.reshape(-1))
    scaler.scale(loss).backward()
    scaler.step(opt)
    scaler.update()


def inner_train(
    theta0: Vector,
    *,
    shard_id: int,
    seed: int,
    steps: int,
    lr: float = DEFAULT_INNER_LR,
    optimizer: str = "adamw",
    n_shards: int = 4,
    device: str = "cpu",
    batch_size: int = DEFAULT_BATCH_SIZE,
) -> Tuple[Any, float, Dict[str, Any]]:
    """Run H inner steps and return (theta_H, local_val_loss, telemetry)."""
    if steps <= 0:
        raise DilocoTorchError("inner steps must be > 0")
    torch, _nn, functional = require_torch()
    if device == "cuda" and not torch.cuda.is_available():
        raise DilocoTorchError("CUDA was requested but torch.cuda.is_available() is false")
    model = _build_module().to(device)
    load_params(model, theta0)
    ids = list(shard_bytes(shard_id, n_shards=n_shards))
    if len(ids) <= BLOCK_SIZE:
        raise DilocoTorchError("shard is shorter than the context window")
    opt = _make_optimizer(torch, model, optimizer, lr)
    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(seed))
    amp_dtype = _amp_dtype(torch, device)
    scaler = _grad_scaler(torch, enabled=(amp_dtype == torch.float16))
    span = len(ids) - BLOCK_SIZE
    batch = max(1, int(batch_size))
    tokens = 0
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
    wall_start = time.perf_counter()
    model.train()
    for _ in range(int(steps)):
        starts = [int(torch.randint(0, span, (1,), generator=gen).item()) for _ in range(batch)]
        x, y = _batch_from_ids(torch, ids, starts, device)
        _train_step(torch, functional, model, opt, x, y, amp_dtype, scaler)
        tokens += int(y.numel())
    elapsed_s = max(time.perf_counter() - wall_start, 1e-9)
    peak_vram_mb = 0.0
    gpu_name = "cpu"
    if device == "cuda":
        torch.cuda.synchronize()
        peak_vram_mb = float(torch.cuda.max_memory_allocated()) / (1024.0 * 1024.0)
        gpu_name = torch.cuda.get_device_name(0)
    theta_h = dump_params(model)
    val_loss = evaluate_loss(theta_h, VAL_BYTES, device=device)
    telemetry = {
        "device": device,
        "gpu_name": gpu_name,
        "peak_vram_mb": peak_vram_mb,
        "tokens_per_sec": float(tokens) / elapsed_s,
        "elapsed_s": elapsed_s,
        "tokens": tokens,
    }
    return theta_h, val_loss, telemetry


def try_evaluate_loss(params: Vector) -> Optional[float]:
    torch, _nn, _f = try_import_torch()
    if torch is None:
        return None
    device = "cuda" if torch.cuda.is_available() else "cpu"
    return evaluate_loss(params, VAL_BYTES, device=device)
