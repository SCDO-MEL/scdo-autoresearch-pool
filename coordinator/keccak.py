"""Keccak-256 (Ethereum) in pure Python. Stdlib hashlib SHA-3 is NIST, not Keccak."""
from __future__ import annotations

_ROUNDS = 24
_RC = (
    0x0000000000000001, 0x0000000000008082, 0x800000000000808A, 0x8000000080008000,
    0x000000000000808B, 0x0000000080000001, 0x8000000080008081, 0x8000000000008009,
    0x000000000000008A, 0x0000000000000088, 0x0000000080008009, 0x000000008000000A,
    0x000000008000808B, 0x800000000000008B, 0x8000000000008089, 0x8000000000008003,
    0x8000000000008002, 0x8000000000000080, 0x000000000000800A, 0x800000008000000A,
    0x8000000080008081, 0x8000000000008080, 0x0000000080000001, 0x8000000080008008,
)
_ROT = (
    (0, 36, 3, 41, 18),
    (1, 44, 10, 45, 2),
    (62, 6, 43, 15, 61),
    (28, 55, 25, 21, 56),
    (27, 20, 39, 8, 14),
)
_MASK = (1 << 64) - 1
_RATE = 136


def _rotl64(value: int, shift: int) -> int:
    shift %= 64
    return ((value << shift) | (value >> (64 - shift))) & _MASK


def _keccak_f(state: list) -> None:
    for rnd in range(_ROUNDS):
        c = [state[x][0] ^ state[x][1] ^ state[x][2] ^ state[x][3] ^ state[x][4] for x in range(5)]
        d = [c[(x - 1) % 5] ^ _rotl64(c[(x + 1) % 5], 1) for x in range(5)]
        for x in range(5):
            for y in range(5):
                state[x][y] ^= d[x]
        rotated = [[0] * 5 for _ in range(5)]
        for x in range(5):
            for y in range(5):
                rotated[y][(2 * x + 3 * y) % 5] = _rotl64(state[x][y], _ROT[x][y])
        for x in range(5):
            for y in range(5):
                state[x][y] = rotated[x][y] ^ ((~rotated[(x + 1) % 5][y]) & rotated[(x + 2) % 5][y])
        state[0][0] ^= _RC[rnd]


def _absorb_block(state: list, block: bytes) -> None:
    for i in range(_RATE // 8):
        lane = int.from_bytes(block[i * 8 : (i + 1) * 8], "little")
        state[i % 5][i // 5] ^= lane
    _keccak_f(state)


def keccak256(data: bytes) -> bytes:
    """Return the 32-byte Keccak-256 digest used by Ethereum."""
    state = [[0] * 5 for _ in range(5)]
    padded = bytearray(data)
    padded.append(0x01)
    while (len(padded) % _RATE) != (_RATE - 1):
        padded.append(0x00)
    padded.append(0x80)
    for offset in range(0, len(padded), _RATE):
        _absorb_block(state, bytes(padded[offset : offset + _RATE]))
    out = bytearray()
    while len(out) < 32:
        for i in range(_RATE // 8):
            if len(out) >= 32:
                break
            lane = state[i % 5][i // 5]
            take = min(8, 32 - len(out))
            out.extend(lane.to_bytes(8, "little")[:take])
        if len(out) < 32:
            _keccak_f(state)
    return bytes(out)
