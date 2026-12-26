"""DiLoCo math, compact causal LM, and delta compression (stdlib only).

Inner workers minimise next-token loss for H steps, then submit the
pseudo-gradient ``theta_0 - theta_H``. The coordinator averages accepted
deltas and applies an outer Nesterov momentum step.

No NumPy or PyTorch is required. Optional GPU acceleration lives in the
worker and must emit the same flattened parameter layout.
"""
from __future__ import annotations

import base64
import hashlib
import math
import random
import struct
import zlib
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

MODEL_ID = "diloco-char-lm-v1"
ENCODING = "f16-zlib-b64"

# Compact causal char-LM: concat(ctx embeddings) -> tanh hidden -> vocab logits.
CTX = 6
D_MODEL = 12
HIDDEN = 24
CORPUS = (
    "the gold miner trains a small model on a home gpu. "
    "idle consumer cards join the scdo pool and share verified work. "
)
VAL_TEXT = CORPUS * 8
TRAIN_TEXT = CORPUS * 40

DEFAULT_INNER_LR = 0.12
DEFAULT_ADAM_BETA1 = 0.9
DEFAULT_ADAM_BETA2 = 0.999
DEFAULT_ADAM_EPS = 1e-8
DEFAULT_WEIGHT_DECAY = 0.01

MAX_COMPRESSED_BYTES = 256 * 1024
MAX_PARAM_COUNT = 200_000


class DilocoMathError(ValueError):
    """Raised when a delta, checkpoint, or hyperparameter is unusable."""


def vocab() -> List[str]:
    return sorted(set(TRAIN_TEXT + VAL_TEXT))


VOCAB = vocab()
STOI = {ch: i for i, ch in enumerate(VOCAB)}
VOCAB_SIZE = len(VOCAB)


def param_shapes() -> Tuple[int, ...]:
    return (
        VOCAB_SIZE * D_MODEL,          # embed
        (CTX * D_MODEL) * HIDDEN,      # W1
        HIDDEN,                        # b1
        HIDDEN * VOCAB_SIZE,           # W2
        VOCAB_SIZE,                    # b2
    )


PARAM_COUNT = sum(param_shapes())


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def checkpoint_sha256(params: Sequence[float]) -> str:
    packed = struct.pack("<" + "f" * len(params), *[float(x) for x in params])
    return sha256_bytes(packed)


def l2_norm(vec: Sequence[float]) -> float:
    return math.sqrt(sum(float(x) * float(x) for x in vec))


def all_finite(vec: Iterable[float]) -> bool:
    return all(math.isfinite(float(x)) for x in vec)


def clip_by_norm(vec: Sequence[float], max_norm: float) -> List[float]:
    values = [float(x) for x in vec]
    if max_norm <= 0:
        raise DilocoMathError("max_delta_norm must be > 0")
    norm = l2_norm(values)
    if norm <= max_norm or norm <= 0.0:
        return values
    scale = max_norm / norm
    return [x * scale for x in values]


def mean_vectors(vectors: Sequence[Sequence[float]]) -> List[float]:
    if not vectors:
        raise DilocoMathError("need at least one delta to average")
    n = len(vectors[0])
    acc = [0.0] * n
    for vec in vectors:
        if len(vec) != n:
            raise DilocoMathError("delta length mismatch")
        if not all_finite(vec):
            raise DilocoMathError("delta contains NaN or Inf")
        for i, value in enumerate(vec):
            acc[i] += float(value)
    inv = 1.0 / float(len(vectors))
    return [x * inv for x in acc]


def nesterov_outer_step(
    theta: Sequence[float],
    delta: Sequence[float],
    momentum: Sequence[float],
    *,
    outer_lr: float,
    outer_momentum: float,
) -> Tuple[List[float], List[float]]:
    """Apply one DiLoCo outer Nesterov step.

    ``delta`` is the averaged pseudo-gradient ``theta_0 - theta_H``.
    """
    if len(theta) != len(delta) or len(theta) != len(momentum):
        raise DilocoMathError("outer step length mismatch")
    if not all_finite(theta) or not all_finite(delta) or not all_finite(momentum):
        raise DilocoMathError("outer step received NaN or Inf")
    mu = float(outer_momentum)
    lr = float(outer_lr)
    new_momentum = [mu * float(m) + float(g) for m, g in zip(momentum, delta)]
    new_theta = [
        float(t) - lr * (float(g) + mu * float(v))
        for t, g, v in zip(theta, delta, new_momentum)
    ]
    if not all_finite(new_theta) or not all_finite(new_momentum):
        raise DilocoMathError("outer step produced NaN or Inf")
    return new_theta, new_momentum


def init_params(seed: int = 42) -> List[float]:
    rng = random.Random(int(seed))
    scales = (0.08, 0.08, 0.0, 0.08, 0.0)
    zero_bias = (False, False, True, False, True)
    params: List[float] = []
    for count, scale, is_bias in zip(param_shapes(), scales, zero_bias):
        if is_bias:
            params.extend([0.0] * count)
        else:
            params.extend(rng.gauss(0.0, scale) for _ in range(count))
    return params


def _unpack(params: Sequence[float]) -> Tuple[List[float], ...]:
    if len(params) != PARAM_COUNT:
        raise DilocoMathError(f"expected {PARAM_COUNT} parameters, got {len(params)}")
    out = []
    offset = 0
    values = [float(x) for x in params]
    for count in param_shapes():
        out.append(values[offset:offset + count])
        offset += count
    return tuple(out)


def _softmax(logits: Sequence[float]) -> List[float]:
    peak = max(logits)
    exps = [math.exp(x - peak) for x in logits]
    total = sum(exps)
    return [e / total for e in exps]


def encode_text(text: str) -> List[int]:
    try:
        return [STOI[ch] for ch in text]
    except KeyError as exc:
        raise DilocoMathError(f"unknown character {exc.args[0]!r}") from exc


def shard_text(shard_id: int, n_shards: int = 2) -> str:
    """Deterministic contiguous training shard with CTX overlap."""
    n_shards = max(int(n_shards), 1)
    shard_id = int(shard_id) % n_shards
    n = len(TRAIN_TEXT)
    width = max(n // n_shards, CTX + 2)
    start = shard_id * (n // n_shards)
    end = n if shard_id == n_shards - 1 else min(n, start + width + CTX)
    start = max(0, start - (CTX if shard_id else 0))
    return TRAIN_TEXT[start:end]


def assign_shard(round_id: int, worker_id: str, n_shards: int = 2) -> Dict[str, int]:
    digest = hashlib.sha256(f"{int(round_id)}:{worker_id}".encode("utf-8")).digest()
    shard_id = int.from_bytes(digest[:4], "big") % max(int(n_shards), 1)
    seed = int.from_bytes(digest[4:8], "big")
    return {
        "shard_id": shard_id,
        "seed": seed,
        "seed_start": seed,
        "seed_end": seed + 1_000_003,
        "n_shards": max(int(n_shards), 1),
    }


def _forward(params: Sequence[float], ctx_ids: Sequence[int]):
    embed, w1, b1, w2, b2 = _unpack(params)
    hidden_in: List[float] = []
    for tid in ctx_ids:
        hidden_in.extend(embed[tid * D_MODEL:(tid + 1) * D_MODEL])
    hidden = []
    for j in range(HIDDEN):
        acc = b1[j]
        base = j * (CTX * D_MODEL)
        for i, value in enumerate(hidden_in):
            acc += w1[base + i] * value
        hidden.append(math.tanh(acc))
    logits = []
    for k in range(VOCAB_SIZE):
        acc = b2[k]
        for j in range(HIDDEN):
            acc += w2[j * VOCAB_SIZE + k] * hidden[j]
        logits.append(acc)
    return logits, (w1, w2, hidden_in, hidden)


def evaluate_loss(params: Sequence[float], text: str = VAL_TEXT) -> float:
    ids = encode_text(text)
    if len(ids) <= CTX:
        raise DilocoMathError("evaluation text is shorter than the context window")
    total = 0.0
    count = 0
    for t in range(CTX, len(ids)):
        logits, _ = _forward(params, ids[t - CTX:t])
        probs = _softmax(logits)
        total += -math.log(max(probs[ids[t]], 1e-12))
        count += 1
    return total / float(count)


def _sgd_grads(params: Sequence[float], ctx_ids: Sequence[int], target: int) -> List[float]:
    logits, cache = _forward(params, ctx_ids)
    w1, w2, hidden_in, hidden = cache
    probs = _softmax(logits)
    dlogits = list(probs)
    dlogits[target] -= 1.0
    grads = [0.0] * PARAM_COUNT
    off_e = 0
    off_w1 = VOCAB_SIZE * D_MODEL
    off_b1 = off_w1 + (CTX * D_MODEL) * HIDDEN
    off_w2 = off_b1 + HIDDEN
    off_b2 = off_w2 + HIDDEN * VOCAB_SIZE
    d_hidden = [0.0] * HIDDEN
    for k in range(VOCAB_SIZE):
        grads[off_b2 + k] += dlogits[k]
        for j in range(HIDDEN):
            grads[off_w2 + j * VOCAB_SIZE + k] += dlogits[k] * hidden[j]
            d_hidden[j] += dlogits[k] * w2[j * VOCAB_SIZE + k]
    d_in = [0.0] * (CTX * D_MODEL)
    for j in range(HIDDEN):
        dt = d_hidden[j] * (1.0 - hidden[j] * hidden[j])
        grads[off_b1 + j] += dt
        base = j * (CTX * D_MODEL)
        for i in range(CTX * D_MODEL):
            grads[off_w1 + base + i] += dt * hidden_in[i]
            d_in[i] += dt * w1[base + i]
    for c, tid in enumerate(ctx_ids):
        for d in range(D_MODEL):
            grads[off_e + tid * D_MODEL + d] += d_in[c * D_MODEL + d]
    return grads


def inner_train(
    theta0: Sequence[float],
    *,
    shard_id: int,
    seed: int,
    steps: int,
    lr: float = DEFAULT_INNER_LR,
    optimizer: str = "adamw",
    n_shards: int = 2,
) -> Tuple[List[float], float]:
    """Run H inner steps and return (theta_H, local_val_loss)."""
    if steps <= 0:
        raise DilocoMathError("inner steps must be > 0")
    params = [float(x) for x in theta0]
    text = shard_text(shard_id, n_shards=n_shards)
    ids = encode_text(text)
    if len(ids) <= CTX:
        raise DilocoMathError("shard is shorter than the context window")
    rng = random.Random(int(seed))
    opt = (optimizer or "adamw").strip().lower()
    if opt not in ("adamw", "sgd"):
        raise DilocoMathError("optimizer must be adamw or sgd")
    m = [0.0] * PARAM_COUNT
    v = [0.0] * PARAM_COUNT
    span = len(ids) - CTX
    for step in range(1, int(steps) + 1):
        t = CTX + rng.randrange(span)
        grads = _sgd_grads(params, ids[t - CTX:t], ids[t])
        if opt == "sgd":
            for i, g in enumerate(grads):
                params[i] -= lr * g
            continue
        beta1 = DEFAULT_ADAM_BETA1
        beta2 = DEFAULT_ADAM_BETA2
        for i, g in enumerate(grads):
            m[i] = beta1 * m[i] + (1.0 - beta1) * g
            v[i] = beta2 * v[i] + (1.0 - beta2) * g * g
            mhat = m[i] / (1.0 - beta1 ** step)
            vhat = v[i] / (1.0 - beta2 ** step)
            params[i] -= lr * (mhat / (math.sqrt(vhat) + DEFAULT_ADAM_EPS) + DEFAULT_WEIGHT_DECAY * params[i])
    if not all_finite(params):
        raise DilocoMathError("inner training produced NaN or Inf")
    return params, evaluate_loss(params, VAL_TEXT)


def pseudo_gradient(theta0: Sequence[float], theta_h: Sequence[float]) -> List[float]:
    if len(theta0) != len(theta_h):
        raise DilocoMathError("pseudo-gradient length mismatch")
    delta = [float(a) - float(b) for a, b in zip(theta0, theta_h)]
    if not all_finite(delta):
        raise DilocoMathError("pseudo-gradient contains NaN or Inf")
    return delta


def pack_f16(params: Sequence[float]) -> bytes:
    try:
        return struct.pack("<" + "e" * len(params), *[float(x) for x in params])
    except (OverflowError, struct.error) as exc:
        raise DilocoMathError("parameter does not fit in float16") from exc


def unpack_f16(blob: bytes, count: int) -> List[float]:
    expected = count * 2
    if len(blob) != expected:
        raise DilocoMathError("float16 payload length mismatch")
    values = list(struct.unpack("<" + "e" * count, blob))
    if not all_finite(values):
        raise DilocoMathError("decoded parameters contain NaN or Inf")
    return values


def compress_params(params: Sequence[float]) -> Dict[str, object]:
    raw = pack_f16(params)
    compressed = zlib.compress(raw, level=9)
    if len(compressed) > MAX_COMPRESSED_BYTES:
        raise DilocoMathError("compressed payload exceeds size limit")
    return {
        "encoding": ENCODING,
        "n": len(params),
        "payload_b64": base64.b64encode(compressed).decode("ascii"),
        "payload_sha256": sha256_bytes(compressed),
        "nbytes": len(compressed),
    }


def decompress_params(
    payload: Dict[str, object],
    *,
    expected_n: Optional[int] = None,
    max_compressed_bytes: int = MAX_COMPRESSED_BYTES,
) -> List[float]:
    if not isinstance(payload, dict):
        raise DilocoMathError("delta payload must be an object")
    encoding = str(payload.get("encoding") or ENCODING)
    if encoding != ENCODING:
        raise DilocoMathError(f"unsupported encoding {encoding}")
    try:
        count = int(payload.get("n"))
    except (TypeError, ValueError) as exc:
        raise DilocoMathError("payload n must be an integer") from exc
    if count <= 0 or count > MAX_PARAM_COUNT:
        raise DilocoMathError("payload n is out of range")
    if expected_n is not None and count != int(expected_n):
        raise DilocoMathError("payload n does not match the round model")
    b64 = payload.get("payload_b64")
    if not isinstance(b64, str) or not b64:
        raise DilocoMathError("payload_b64 is required")
    try:
        compressed = base64.b64decode(b64.encode("ascii"), validate=True)
    except (ValueError, TypeError) as exc:
        raise DilocoMathError("payload_b64 is not valid base64") from exc
    if len(compressed) > int(max_compressed_bytes):
        raise DilocoMathError("compressed payload exceeds size limit")
    claimed = str(payload.get("payload_sha256") or "").strip().lower()
    actual = sha256_bytes(compressed)
    if not claimed or claimed != actual:
        raise DilocoMathError("payload_sha256 mismatch")
    max_out = count * 2
    try:
        decoder = zlib.decompressobj()
        raw = decoder.decompress(compressed, max_out)
        leftover = decoder.unused_data or decoder.unconsumed_tail
    except zlib.error as exc:
        raise DilocoMathError("payload is not valid zlib data") from exc
    if leftover or len(raw) != max_out:
        raise DilocoMathError("decompressed payload length mismatch")
    return unpack_f16(raw, count)


def compress_checkpoint(params: Sequence[float]) -> Dict[str, object]:
    packed = compress_params(params)
    packed["checkpoint_sha256"] = checkpoint_sha256(params)
    packed["param_count"] = len(params)
    packed["model_id"] = MODEL_ID
    return packed
