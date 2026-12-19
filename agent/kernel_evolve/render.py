"""Render per-round latency and correctness charts without third-party plotters.

SVG is always written. PNG is encoded with the standard library so a
zero-dependency environment can still attach an image to Nemotron VL.
"""
from __future__ import annotations

import struct
import zlib
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple


def _cases_from_receipt(receipt: Optional[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    if not receipt:
        return []
    cases = receipt.get("cases") or []
    if isinstance(cases, list) and cases:
        return [dict(case) for case in cases if isinstance(case, Mapping)]
    speedup = float(receipt.get("speedup") or receipt.get("metric_value") or 1.0)
    return [{
        "spec": "aggregate",
        "correct": bool(receipt.get("correct", receipt.get("status") == "ok")),
        "speedup": speedup,
        "reference_median_ms": 1.0,
        "candidate_median_ms": 1.0 / max(speedup, 1e-9),
    }]


def chart_model(
    rounds: Sequence[Mapping[str, Any]],
    latest_receipt: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    receipt = latest_receipt
    if receipt is None and rounds:
        receipt = rounds[-1].get("train_receipt") or rounds[-1].get("verify_receipt")
    cases = _cases_from_receipt(receipt)
    return {
        "title": "SCDO kernel evolution — latency and correctness",
        "rounds": [
            {
                "round": row.get("round"),
                "verdict": row.get("verdict"),
                "speedup": (row.get("train_receipt") or {}).get("metric_value"),
            }
            for row in rounds
        ],
        "cases": cases,
        "speedup": None if not receipt else receipt.get("metric_value"),
        "correct": None if not receipt else receipt.get("correct", receipt.get("status") == "ok"),
        "hardware_verified": False if not receipt else bool(receipt.get("hardware_verified")),
        "timing_backend": None if not receipt else receipt.get("timing_backend"),
        "dry_run": True if not receipt else bool(receipt.get("dry_run", True)),
    }


def render_svg(model: Mapping[str, Any]) -> str:
    cases = list(model.get("cases") or [])
    width = 720
    height = 80 + max(1, len(cases)) * 56 + 80
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#0f172a"/>',
        f'<text x="24" y="32" fill="#e2e8f0" font-size="18" font-family="sans-serif">{_xml(model.get("title"))}</text>',
        '<text x="24" y="54" fill="#94a3b8" font-size="12" font-family="sans-serif">'
        "reference vs candidate median latency (ms); dry-run charts are simulated</text>",
    ]
    max_ms = 0.001
    for case in cases:
        max_ms = max(
            max_ms,
            float(case.get("reference_median_ms") or 0.0),
            float(case.get("candidate_median_ms") or 0.0),
        )
    y = 78
    for case in cases:
        spec = _xml(case.get("spec") or "case")
        ref = float(case.get("reference_median_ms") or 0.0)
        cand = float(case.get("candidate_median_ms") or 0.0)
        ok = bool(case.get("correct"))
        ref_w = int(420 * (ref / max_ms))
        cand_w = int(420 * (cand / max_ms))
        color = "#22c55e" if ok else "#ef4444"
        lines.append(f'<text x="24" y="{y}" fill="#cbd5e1" font-size="12" font-family="sans-serif">{spec}</text>')
        lines.append(f'<rect x="220" y="{y - 12}" width="{ref_w}" height="10" fill="#64748b"/>')
        lines.append(f'<rect x="220" y="{y + 2}" width="{cand_w}" height="10" fill="{color}"/>')
        label = "pass" if ok else "FAIL"
        lines.append(
            f'<text x="650" y="{y + 4}" fill="{color}" font-size="12" font-family="sans-serif">{label}</text>'
        )
        y += 56
    speedup = model.get("speedup")
    verdict_bits = [
        f"speedup={speedup}",
        f"correct={model.get('correct')}",
        f"timing_backend={model.get('timing_backend')}",
        f"hardware_verified={model.get('hardware_verified')}",
    ]
    lines.append(
        f'<text x="24" y="{height - 28}" fill="#e2e8f0" font-size="13" font-family="sans-serif">'
        f'{_xml(" | ".join(str(bit) for bit in verdict_bits))}</text>'
    )
    lines.append("</svg>\n")
    return "\n".join(lines)


def _xml(value: Any) -> str:
    text = "" if value is None else str(value)
    return (
        text.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )


def _png_chunk(tag: bytes, data: bytes) -> bytes:
    crc = zlib.crc32(tag + data) & 0xFFFFFFFF
    return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)


def render_png(model: Mapping[str, Any], width: int = 640, height: int = 360) -> bytes:
    """Encode a simple RGB PNG of the same bars as the SVG chart."""
    pixels = bytearray([15, 23, 42] * width * height)

    def put(x: int, y: int, rgb: Tuple[int, int, int]) -> None:
        if 0 <= x < width and 0 <= y < height:
            idx = (y * width + x) * 3
            pixels[idx:idx + 3] = bytes(rgb)

    def fill_rect(x0: int, y0: int, x1: int, y1: int, rgb: Tuple[int, int, int]) -> None:
        for y in range(max(0, y0), min(height, y1)):
            for x in range(max(0, x0), min(width, x1)):
                put(x, y, rgb)

    cases = list(model.get("cases") or [])
    max_ms = 0.001
    for case in cases:
        max_ms = max(
            max_ms,
            float(case.get("reference_median_ms") or 0.0),
            float(case.get("candidate_median_ms") or 0.0),
        )
    fill_rect(0, 0, width, 36, (30, 41, 59))
    y = 56
    bar_max = width - 80
    for case in cases:
        ref = float(case.get("reference_median_ms") or 0.0)
        cand = float(case.get("candidate_median_ms") or 0.0)
        ok = bool(case.get("correct"))
        fill_rect(24, y, 24 + int(bar_max * (ref / max_ms)), y + 12, (100, 116, 139))
        color = (34, 197, 94) if ok else (239, 68, 68)
        fill_rect(24, y + 16, 24 + int(bar_max * (cand / max_ms)), y + 28, color)
        y += 48
        if y > height - 24:
            break

    raw = bytearray()
    stride = width * 3
    for row in range(height):
        raw.append(0)
        start = row * stride
        raw.extend(pixels[start:start + stride])
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + _png_chunk(b"IHDR", ihdr)
        + _png_chunk(b"IDAT", zlib.compress(bytes(raw), 9))
        + _png_chunk(b"IEND", b"")
    )


def write_charts(
    directory: str,
    rounds: Sequence[Mapping[str, Any]],
    latest_receipt: Optional[Mapping[str, Any]] = None,
    stem: str = "chart",
) -> Dict[str, str]:
    import os

    os.makedirs(directory, exist_ok=True)
    model = chart_model(rounds, latest_receipt)
    svg_path = os.path.join(directory, f"{stem}.svg")
    png_path = os.path.join(directory, f"{stem}.png")
    with open(svg_path, "w", encoding="utf-8") as handle:
        handle.write(render_svg(model))
    with open(png_path, "wb") as handle:
        handle.write(render_png(model))
    return {"svg": svg_path, "png": png_path, "model": model}  # type: ignore[dict-item]
