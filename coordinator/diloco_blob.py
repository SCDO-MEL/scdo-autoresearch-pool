"""Disk-backed DiLoCo blobs and float32 vector math (stdlib, optional NumPy).

Multi-megabyte checkpoints and pseudo-gradients live under
``<db_dir>/diloco_blobs/<sha256>.bin``. Filenames are strict lowercase
hex SHA-256 digests so a caller cannot escape the blob directory.
"""
from __future__ import annotations

import array
import hashlib
import math
import os
import re
import struct
import sys
import tempfile
import zlib
from typing import Iterable, List, Optional, Sequence, Tuple, Union

from diloco_math import DilocoMathError, sha256_bytes

try:
    import numpy as np
except ImportError:  # Coordinator hosts stay usable without NumPy.
    np = None

SHA256_HEX = re.compile(r"^[0-9a-f]{64}$")
DEFAULT_MAX_BLOB_BYTES = 32 * 1024 * 1024
BLOB_DIRNAME = "diloco_blobs"
Vector = Union[Sequence[float], array.array]


class DilocoBlobError(DilocoMathError):
    """Raised when a blob path, digest, or compressed tensor is unusable."""


def parse_max_blob_bytes(raw: Optional[str] = None) -> int:
    text = (raw if raw is not None else os.environ.get("COORD_DILOCO_MAX_BLOB_BYTES") or "").strip()
    if not text:
        return DEFAULT_MAX_BLOB_BYTES
    try:
        value = int(text)
    except ValueError as exc:
        raise DilocoBlobError("COORD_DILOCO_MAX_BLOB_BYTES must be an integer") from exc
    if value <= 0:
        raise DilocoBlobError("COORD_DILOCO_MAX_BLOB_BYTES must be > 0")
    return value


def validate_sha256_hex(value: str) -> str:
    digest = str(value or "").strip()
    if digest != digest.lower() or not SHA256_HEX.fullmatch(digest):
        raise DilocoBlobError("sha256 must be 64 lowercase hex characters")
    return digest


def blob_root_for_db(db_path: Optional[str]) -> str:
    if not db_path or db_path == ":memory:":
        return tempfile.mkdtemp(prefix="diloco_blobs_")
    parent = os.path.dirname(os.path.abspath(db_path)) or os.getcwd()
    return os.path.join(parent, BLOB_DIRNAME)


class BlobStore:
    """Atomic SHA-256 addressed files under one directory."""

    def __init__(self, root: str):
        self.root = os.path.abspath(root)
        os.makedirs(self.root, exist_ok=True)

    def path_for(self, digest: str) -> str:
        name = validate_sha256_hex(digest) + ".bin"
        path = os.path.abspath(os.path.join(self.root, name))
        if os.path.dirname(path) != self.root:
            raise DilocoBlobError("blob path escaped the storage directory")
        return path

    def write(self, data: bytes) -> str:
        digest = sha256_bytes(data)
        dest = self.path_for(digest)
        if os.path.isfile(dest):
            return digest
        fd, tmp = tempfile.mkstemp(prefix=".tmp-", suffix=".bin", dir=self.root)
        try:
            with os.fdopen(fd, "wb") as handle:
                handle.write(data)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp, dest)
        except Exception:
            try:
                os.unlink(tmp)
            except OSError:
                pass
            raise
        return digest

    def read(self, digest: str) -> bytes:
        path = self.path_for(digest)
        if not os.path.isfile(path):
            raise DilocoBlobError("blob not found")
        with open(path, "rb") as handle:
            data = handle.read()
        if sha256_bytes(data) != validate_sha256_hex(digest):
            raise DilocoBlobError("blob sha256 mismatch")
        return data


def as_f32(values: Vector) -> array.array:
    if isinstance(values, array.array) and values.typecode == "f":
        return values
    return array.array("f", (float(x) for x in values))


def f32_bytes(values: Vector) -> bytes:
    if np is not None:
        return np.asarray(values, dtype="<f4").tobytes()
    vec = as_f32(values)
    if sys.byteorder != "little":
        swapped = array.array("f", vec)
        swapped.byteswap()
        return swapped.tobytes()
    return vec.tobytes()


def load_f32_bytes(blob: bytes, count: int) -> array.array:
    expected = int(count) * 4
    if len(blob) != expected:
        raise DilocoBlobError("float32 payload length mismatch")
    if np is not None:
        arr = np.frombuffer(blob, dtype="<f4")
        if arr.size != int(count) or not np.isfinite(arr).all():
            raise DilocoBlobError("decoded parameters contain NaN or Inf")
        out = array.array("f")
        out.frombytes(arr.astype(np.float32).tobytes())
        if sys.byteorder != "little":
            out.byteswap()
        return out
    vec = array.array("f")
    vec.frombytes(blob)
    if sys.byteorder != "little":
        vec.byteswap()
    if len(vec) != int(count):
        raise DilocoBlobError("float32 payload length mismatch")
    if not all_finite_vec(vec):
        raise DilocoBlobError("decoded parameters contain NaN or Inf")
    return vec


def checkpoint_sha256_vec(values: Vector) -> str:
    return sha256_bytes(f32_bytes(values))


def all_finite_vec(values: Iterable[float]) -> bool:
    if np is not None and isinstance(values, np.ndarray):
        return bool(np.isfinite(values).all())
    return all(math.isfinite(float(x)) for x in values)


def l2_norm_vec(values: Vector) -> float:
    if np is not None:
        arr = np.asarray(values, dtype=np.float64)
        return float(np.linalg.norm(arr))
    total = 0.0
    for value in values:
        total += float(value) * float(value)
    return math.sqrt(total)


def clip_by_norm_vec(values: Vector, max_norm: float) -> array.array:
    if max_norm <= 0:
        raise DilocoMathError("max_delta_norm must be > 0")
    vec = as_f32(values)
    norm = l2_norm_vec(vec)
    if norm <= max_norm or norm <= 0.0:
        return vec
    scale = float(max_norm) / norm
    if np is not None:
        clipped = np.asarray(vec, dtype=np.float32) * np.float32(scale)
        out = array.array("f")
        out.frombytes(clipped.tobytes())
        return out
    return array.array("f", (float(x) * scale for x in vec))


def mean_vectors_vec(vectors: Sequence[Vector]) -> array.array:
    if not vectors:
        raise DilocoMathError("need at least one delta to average")
    n = len(vectors[0])
    if np is not None:
        acc = np.zeros(n, dtype=np.float64)
        for vec in vectors:
            if len(vec) != n:
                raise DilocoMathError("delta length mismatch")
            arr = np.asarray(vec, dtype=np.float64)
            if not np.isfinite(arr).all():
                raise DilocoMathError("delta contains NaN or Inf")
            acc += arr
        mean = (acc / float(len(vectors))).astype(np.float32)
        out = array.array("f")
        out.frombytes(mean.tobytes())
        return out
    acc = [0.0] * n
    for vec in vectors:
        if len(vec) != n:
            raise DilocoMathError("delta length mismatch")
        if not all_finite_vec(vec):
            raise DilocoMathError("delta contains NaN or Inf")
        for i, value in enumerate(vec):
            acc[i] += float(value)
    inv = 1.0 / float(len(vectors))
    return array.array("f", (x * inv for x in acc))


def nesterov_outer_step_vec(
    theta: Vector,
    delta: Vector,
    momentum: Vector,
    *,
    outer_lr: float,
    outer_momentum: float,
) -> Tuple[array.array, array.array]:
    if len(theta) != len(delta) or len(theta) != len(momentum):
        raise DilocoMathError("outer step length mismatch")
    if not all_finite_vec(theta) or not all_finite_vec(delta) or not all_finite_vec(momentum):
        raise DilocoMathError("outer step received NaN or Inf")
    mu = float(outer_momentum)
    lr = float(outer_lr)
    if np is not None:
        t = np.asarray(theta, dtype=np.float32)
        g = np.asarray(delta, dtype=np.float32)
        m = np.asarray(momentum, dtype=np.float32)
        new_m = (np.float32(mu) * m + g).astype(np.float32)
        new_t = (t - np.float32(lr) * (g + np.float32(mu) * new_m)).astype(np.float32)
        if not np.isfinite(new_t).all() or not np.isfinite(new_m).all():
            raise DilocoMathError("outer step produced NaN or Inf")
        theta_out = array.array("f")
        mom_out = array.array("f")
        theta_out.frombytes(new_t.tobytes())
        mom_out.frombytes(new_m.tobytes())
        return theta_out, mom_out
    new_momentum = array.array("f", (mu * float(m) + float(g) for m, g in zip(momentum, delta)))
    new_theta = array.array(
        "f",
        (
            float(t) - lr * (float(g) + mu * float(v))
            for t, g, v in zip(theta, delta, new_momentum)
        ),
    )
    if not all_finite_vec(new_theta) or not all_finite_vec(new_momentum):
        raise DilocoMathError("outer step produced NaN or Inf")
    return new_theta, new_momentum


def pack_f16_bytes(values: Vector) -> bytes:
    if np is not None:
        arr = np.asarray(values, dtype=np.float32)
        packed = arr.astype(np.float16)
        return packed.astype("<f2").tobytes()
    try:
        return struct.pack("<" + "e" * len(values), *[float(x) for x in values])
    except (OverflowError, struct.error) as exc:
        raise DilocoBlobError("parameter does not fit in float16") from exc


def unpack_f16_bytes(blob: bytes, count: int) -> array.array:
    expected = int(count) * 2
    if len(blob) != expected:
        raise DilocoBlobError("float16 payload length mismatch")
    if np is not None:
        arr = np.frombuffer(blob, dtype="<f2").astype(np.float32)
        if arr.size != int(count) or not np.isfinite(arr).all():
            raise DilocoBlobError("decoded parameters contain NaN or Inf")
        out = array.array("f")
        out.frombytes(arr.tobytes())
        return out
    values = struct.unpack("<" + "e" * int(count), blob)
    if not all_finite_vec(values):
        raise DilocoBlobError("decoded parameters contain NaN or Inf")
    return array.array("f", values)


def _check_compressed_size(compressed: bytes, max_compressed_bytes: int) -> bytes:
    if len(compressed) > int(max_compressed_bytes):
        raise DilocoBlobError("compressed payload exceeds size limit")
    return compressed


def compress_f16_zlib(values: Vector, *, max_compressed_bytes: int) -> bytes:
    return _check_compressed_size(
        zlib.compress(pack_f16_bytes(values), level=6),
        max_compressed_bytes,
    )


def decompress_f16_zlib(
    compressed: bytes,
    *,
    expected_n: int,
    max_compressed_bytes: int,
) -> array.array:
    count = _require_positive_n(expected_n)
    raw = _zlib_decompress_bounded(
        compressed,
        max_compressed_bytes=max_compressed_bytes,
        max_out=count * 2,
        exact_len=count * 2,
    )
    return unpack_f16_bytes(raw, count)


INT8_MAGIC = b"I8Z1"
INT8_ENCODING = "int8-zlib"
F16_ENCODING = "f16-zlib"
DEFAULT_INT8_BLOCK = 256
MIN_INT8_BLOCK = 16
MAX_INT8_BLOCK = 4096
INT8_QMAX = 127
INT8_HEADER = struct.Struct("<4sIHI")


def _require_positive_n(expected_n: int) -> int:
    count = int(expected_n)
    if count <= 0:
        raise DilocoBlobError("payload n is out of range")
    return count


def _zlib_decompress_bounded(
    compressed: bytes,
    *,
    max_compressed_bytes: int,
    max_out: int,
    exact_len: Optional[int] = None,
) -> bytes:
    if len(compressed) > int(max_compressed_bytes):
        raise DilocoBlobError("compressed payload exceeds size limit")
    if int(max_out) <= 0:
        raise DilocoBlobError("payload n is out of range")
    try:
        decoder = zlib.decompressobj()
        raw = decoder.decompress(compressed, int(max_out))
        leftover = decoder.unused_data or decoder.unconsumed_tail
    except zlib.error as exc:
        raise DilocoBlobError("payload is not valid zlib data") from exc
    if leftover:
        raise DilocoBlobError("decompressed payload length mismatch")
    if exact_len is not None and len(raw) != int(exact_len):
        raise DilocoBlobError("decompressed payload length mismatch")
    if exact_len is None and len(raw) > int(max_out):
        raise DilocoBlobError("decompressed payload length mismatch")
    return raw


def _n_blocks(count: int, block_size: int) -> int:
    return (int(count) + int(block_size) - 1) // int(block_size)


def int8_uncompressed_nbytes(count: int, block_size: int = DEFAULT_INT8_BLOCK) -> int:
    blocks = _n_blocks(count, block_size)
    return INT8_HEADER.size + blocks * 2 + int(count)


def _int8_max_uncompressed(count: int) -> int:
    return int8_uncompressed_nbytes(count, MIN_INT8_BLOCK)


def _as_f16_scale(scale: float) -> float:
    packed = struct.pack("<e", float(scale))
    return float(struct.unpack("<e", packed)[0])


def _quantize_block(values: Sequence[float]) -> Tuple[float, List[int]]:
    absmax = 0.0
    for value in values:
        mag = abs(float(value))
        if mag > absmax:
            absmax = mag
    if absmax <= 0.0:
        return 0.0, [0] * len(values)
    scale = _as_f16_scale(absmax / float(INT8_QMAX))
    if scale <= 0.0 or not math.isfinite(scale):
        return 0.0, [0] * len(values)
    quantized = []
    for value in values:
        q = int(round(float(value) / scale))
        if q > INT8_QMAX:
            q = INT8_QMAX
        elif q < -INT8_QMAX:
            q = -INT8_QMAX
        quantized.append(q)
    return scale, quantized


def pack_int8_blockwise(values: Vector, *, block_size: int = DEFAULT_INT8_BLOCK) -> bytes:
    count = len(values)
    if count <= 0:
        raise DilocoBlobError("payload n is out of range")
    size = int(block_size)
    if size < MIN_INT8_BLOCK or size > MAX_INT8_BLOCK:
        raise DilocoBlobError("int8 block size is out of range")
    if not all_finite_vec(values):
        raise DilocoBlobError("decoded parameters contain NaN or Inf")
    blocks = _n_blocks(count, size)
    scales: List[float] = []
    quants = bytearray()
    for index in range(blocks):
        start = index * size
        chunk = [float(values[i]) for i in range(start, min(start + size, count))]
        scale, quantized = _quantize_block(chunk)
        scales.append(scale)
        quants.extend(struct.pack("<" + "b" * len(quantized), *quantized))
    header = INT8_HEADER.pack(INT8_MAGIC, count, size, blocks)
    scale_bytes = struct.pack("<" + "e" * blocks, *scales)
    return header + scale_bytes + bytes(quants)


def unpack_int8_blockwise(blob: bytes, count: int) -> array.array:
    expected = int(count)
    if expected <= 0:
        raise DilocoBlobError("payload n is out of range")
    if len(blob) < INT8_HEADER.size:
        raise DilocoBlobError("int8 payload is truncated")
    magic, stored_n, block_size, n_blocks = INT8_HEADER.unpack_from(blob, 0)
    if magic != INT8_MAGIC:
        raise DilocoBlobError("int8 payload magic mismatch")
    if int(stored_n) != expected:
        raise DilocoBlobError("int8 payload n mismatch")
    if int(block_size) < MIN_INT8_BLOCK or int(block_size) > MAX_INT8_BLOCK:
        raise DilocoBlobError("int8 block size is out of range")
    if int(n_blocks) != _n_blocks(expected, int(block_size)):
        raise DilocoBlobError("int8 block count mismatch")
    scale_nbytes = int(n_blocks) * 2
    expected_len = INT8_HEADER.size + scale_nbytes + expected
    if len(blob) != expected_len:
        raise DilocoBlobError("int8 payload length mismatch")
    scale_off = INT8_HEADER.size
    scales = struct.unpack_from("<" + "e" * int(n_blocks), blob, scale_off)
    quant_off = scale_off + scale_nbytes
    quants = struct.unpack_from("<" + "b" * expected, blob, quant_off)
    out = array.array("f")
    size = int(block_size)
    for index, scale in enumerate(scales):
        scale_f = float(scale)
        if not math.isfinite(scale_f) or scale_f < 0.0:
            raise DilocoBlobError("int8 scale is invalid")
        start = index * size
        end = min(start + size, expected)
        for offset in range(start, end):
            q = int(quants[offset])
            if q < -INT8_QMAX or q > INT8_QMAX:
                raise DilocoBlobError("int8 quantized value is out of range")
            if scale_f <= 0.0 and q != 0:
                raise DilocoBlobError("int8 zero-scale block is not empty")
            out.append(scale_f * float(q))
    if not all_finite_vec(out):
        raise DilocoBlobError("decoded parameters contain NaN or Inf")
    return out


def compress_int8_zlib(
    values: Vector,
    *,
    max_compressed_bytes: int,
    block_size: int = DEFAULT_INT8_BLOCK,
) -> bytes:
    return _check_compressed_size(
        zlib.compress(pack_int8_blockwise(values, block_size=block_size), level=6),
        max_compressed_bytes,
    )


def decompress_int8_zlib(
    compressed: bytes,
    *,
    expected_n: int,
    max_compressed_bytes: int,
) -> array.array:
    count = _require_positive_n(expected_n)
    raw = _zlib_decompress_bounded(
        compressed,
        max_compressed_bytes=max_compressed_bytes,
        max_out=_int8_max_uncompressed(count),
    )
    return unpack_int8_blockwise(raw, count)


def decompress_delta_zlib(
    compressed: bytes,
    *,
    expected_n: int,
    max_compressed_bytes: int,
) -> array.array:
    """Decode a GPT mini delta as f16-zlib or opt-in int8-zlib."""
    count = _require_positive_n(expected_n)
    f16_len = count * 2
    max_out = max(f16_len, _int8_max_uncompressed(count))
    raw = _zlib_decompress_bounded(
        compressed,
        max_compressed_bytes=max_compressed_bytes,
        max_out=max_out,
    )
    if len(raw) == f16_len:
        return unpack_f16_bytes(raw, count)
    if raw.startswith(INT8_MAGIC):
        return unpack_int8_blockwise(raw, count)
    raise DilocoBlobError("unsupported delta encoding")


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()
