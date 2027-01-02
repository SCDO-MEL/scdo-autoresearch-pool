#!/usr/bin/env python3
"""Generate an Ed25519 manifest signing keypair (scdo-model-release-1).

Uses the `cryptography` package when it is installed, otherwise a stdlib
RFC 8032 implementation based on hashlib SHA-512. The private key is written
only to the path you choose and is never printed unless --print-private is
set. Do not commit private keys, PEM files, or generated secrets.
"""
from __future__ import annotations

import argparse
import hashlib
import os
import re
import sys
import tempfile

KEY_ID = "scdo-model-release-1"
_SAFE_PART = re.compile(r"[A-Za-z0-9._-]+\Z")
_REPO_ROOT = os.path.realpath(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Ed25519 / RFC 8032 constants
_P = 2**255 - 19
_L = 2**252 + 27742317777372353535851937790883648493
_D = (-121665 * pow(121666, -1, _P)) % _P
_I = pow(2, (_P - 1) // 4, _P)


def _sha512(data: bytes) -> bytes:
    return hashlib.sha512(data).digest()


def _inv(x: int) -> int:
    return pow(x, _P - 2, _P)


def _xrecover(y: int) -> int:
    xx = (y * y - 1) * _inv(_D * y * y + 1)
    x = pow(xx, (_P + 3) // 8, _P)
    if (x * x - xx) % _P != 0:
        x = (x * _I) % _P
    if x % 2 != 0:
        x = _P - x
    return x


_BY = (4 * _inv(5)) % _P
_BX = _xrecover(_BY)
_B = (_BX % _P, _BY % _P)


def _edwards_add(p, q):
    x1, y1 = p
    x2, y2 = q
    denom_x = _inv(1 + _D * x1 * x2 * y1 * y2)
    denom_y = _inv(1 - _D * x1 * x2 * y1 * y2)
    x3 = ((x1 * y2 + x2 * y1) * denom_x) % _P
    y3 = ((y1 * y2 + x1 * x2) * denom_y) % _P
    return (x3, y3)


def _scalarmult(p, e: int):
    if e == 0:
        return (0, 1)
    q = _scalarmult(p, e // 2)
    q = _edwards_add(q, q)
    if e & 1:
        q = _edwards_add(q, p)
    return q


def _encode_point(p) -> bytes:
    x, y = p
    bits = bytearray(y.to_bytes(32, "little"))
    bits[31] |= (x & 1) << 7
    return bytes(bits)


def _clamp(digest: bytes) -> int:
    scalar = bytearray(digest[:32])
    scalar[0] &= 248
    scalar[31] &= 63
    scalar[31] |= 64
    return int.from_bytes(scalar, "little")


def _generate_with_cryptography():
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    from cryptography.hazmat.primitives.serialization import (
        Encoding,
        NoEncryption,
        PrivateFormat,
        PublicFormat,
    )

    private = Ed25519PrivateKey.generate()
    priv_bytes = private.private_bytes(Encoding.Raw, PrivateFormat.Raw, NoEncryption())
    pub_bytes = private.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw)
    return priv_bytes, pub_bytes


def _generate_stdlib():
    seed = os.urandom(32)
    public = _encode_point(_scalarmult(_B, _clamp(_sha512(seed))))
    return seed, public


def generate_keypair():
    try:
        return _generate_with_cryptography()
    except Exception:
        return _generate_stdlib()


def _is_within(path: str, root: str) -> bool:
    return path == root or path.startswith(root + os.sep)


def confine_out_dir(raw: str) -> str:
    text = os.fspath(raw).strip()
    if not text or "\x00" in text:
        raise SystemExit("out-dir is required and must not contain a NUL byte")
    resolved = os.path.realpath(os.path.abspath(os.path.expanduser(text)))
    if resolved == os.path.realpath(os.sep):
        raise SystemExit("refusing to write keys to the filesystem root")
    roots = []
    for candidate in (os.getcwd(), _REPO_ROOT, tempfile.gettempdir(), os.path.expanduser("~")):
        try:
            roots.append(os.path.realpath(candidate))
        except OSError:
            continue
    for root in roots:
        if not _is_within(resolved, root):
            continue
        relative = os.path.relpath(resolved, root)
        if relative == ".":
            return root
        current = root
        for part in relative.split(os.sep):
            if part in (".", "..") or _SAFE_PART.fullmatch(part) is None:
                raise SystemExit("out-dir contains an illegal path component")
            current = os.path.join(current, part)
        rebuilt = os.path.realpath(current)
        if not _is_within(rebuilt, root):
            raise SystemExit("out-dir escaped its trusted root")
        return rebuilt
    raise SystemExit("out-dir must stay under the working directory, repository, home, or temp directory")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Generate scdo-model-release-1 Ed25519 keypair")
    parser.add_argument(
        "--out-dir",
        default=os.path.join("secrets", "manifest"),
        help="directory for the private key file (gitignored)",
    )
    parser.add_argument("--print-private", action="store_true", help="also print the private key hex")
    args = parser.parse_args(argv)
    priv, pub = generate_keypair()
    out_dir = confine_out_dir(args.out_dir)
    os.makedirs(out_dir, mode=0o700, exist_ok=True)
    priv_path = confine_out_dir(os.path.join(out_dir, KEY_ID + ".key"))
    pub_path = confine_out_dir(os.path.join(out_dir, KEY_ID + ".pub"))
    with open(priv_path, "wb") as fh:
        fh.write(priv)
    os.chmod(priv_path, 0o600)
    with open(pub_path, "w", encoding="utf-8") as fh:
        fh.write(pub.hex() + "\n")
    print(f"key_id: {KEY_ID}")
    print(f"public_key_hex: {pub.hex()}")
    print(f"public_key_path: {pub_path}")
    print(f"private_key_path: {priv_path}")
    if args.print_private:
        print(f"private_key_hex: {priv.hex()}")
    else:
        print("private key written to disk only; it was not printed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
