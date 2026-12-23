"""Load and export the public artifact bundle the demo UI reads.

Export rewrites lineage and receipts so a directory can be shared: secrets
and restricted benchmark bodies are removed, and a simulated receipt cannot
keep ``hardware_verified: true``. The loader recomputes the provenance badge
from the metadata that remains.
"""
from __future__ import annotations

import difflib
import json
import os
import shutil
from typing import Any, Dict, List, Mapping, Optional

from .client import DEFAULT_MODEL, PROVIDER, TOKEN_FACTORY_BASE
from .mutate import screen_candidate, sha256_text
from .provenance import (
    LIVE_HARDWARE_VERIFIED,
    SIMULATED_DRY_RUN,
    correct_hardware_flag,
    lineage_provenance,
    provenance_detail,
    round_provenance,
)
from .redact import (
    RESTRICTED_PLACEHOLDER,
    contains_restricted,
    redact_text,
    redact_value,
)
from .errors import KernelEvolveError
from .paths import confine_directory, confined_file

VIEW_SCHEMA = "scdo-kernel-evolve-demo-view/v1"
MANIFEST_SCHEMA = "scdo-kernel-evolve-public-bundle/v1"


def _worker_path() -> None:
    worker = os.path.join(
        os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
        "worker",
    )
    if worker not in __import__("sys").path:
        __import__("sys").path.insert(0, worker)


def recover_seed_source(lineage: Mapping[str, Any]) -> str:
    source = lineage.get("seed_source")
    if isinstance(source, str) and source.strip():
        return source
    _worker_path()
    from .dryrun import SEED_KERNEL

    if lineage.get("seed_sha256") == sha256_text(SEED_KERNEL):
        return SEED_KERNEL
    return ""


def safety_report(source: str) -> Dict[str, str]:
    if not source or source == RESTRICTED_PLACEHOLDER:
        return {
            "status": "not-reached",
            "detail": "No candidate source is available to screen.",
        }
    try:
        screen_candidate(source)
    except KernelEvolveError as exc:
        return {"status": "fail", "detail": str(exc)}
    return {
        "status": "pass",
        "detail": (
            "Static screen accepted the candidate. "
            "It defines run() or custom_kernel() and does not import process, "
            "file, or network helpers. This is not a sandbox."
        ),
    }


def kernel_diff(parent: str, candidate: str) -> str:
    if contains_restricted(parent) or contains_restricted(candidate):
        return RESTRICTED_PLACEHOLDER
    if not candidate:
        return ""
    if parent == candidate:
        return "(no textual change)"
    text = "".join(
        difflib.unified_diff(
            parent.splitlines(keepends=True),
            candidate.splitlines(keepends=True),
            fromfile="parent.py",
            tofile="candidate.py",
        )
    )
    return text or "(no textual change)"


def _chart_name(directory: str, raw: Optional[str]) -> Optional[str]:
    if not raw or not isinstance(raw, str):
        return None
    name = os.path.basename(raw)
    if name and os.path.isfile(os.path.join(directory, name)):
        return name
    return None


def _vision_chart_name(
    directory: str,
    row: Mapping[str, Any],
    previous: Optional[str],
) -> Optional[str]:
    explicit = _chart_name(directory, row.get("vision_chart_png"))
    if explicit:
        return explicit
    if row.get("round") == 1:
        for name in ("round-0.png",):
            if os.path.isfile(os.path.join(directory, name)):
                return name
    return previous


def _speed(receipt: Optional[Mapping[str, Any]]) -> Optional[float]:
    if not isinstance(receipt, Mapping):
        return None
    value = receipt.get("metric_value")
    if value is None:
        value = receipt.get("speedup")
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def sanitize_receipt(receipt: Optional[Mapping[str, Any]]) -> Optional[Dict[str, Any]]:
    corrected = correct_hardware_flag(receipt)
    if corrected is None:
        return None
    cleaned = redact_value(corrected)
    if not isinstance(cleaned, dict):
        return None
    if cleaned.get("hardware_verified") is not True:
        cleaned["hardware_verified"] = False
    return cleaned


def sanitize_lineage(lineage: Mapping[str, Any]) -> Dict[str, Any]:
    """Return a JSON-ready lineage with secrets and restricted bodies removed."""
    if not isinstance(lineage, Mapping):
        raise KernelEvolveError("lineage must be a JSON object")
    cleaned = redact_value(dict(lineage))
    if not isinstance(cleaned, dict):
        raise KernelEvolveError("lineage must be a JSON object")
    rounds = []
    for row in cleaned.get("rounds") or []:
        if not isinstance(row, dict):
            continue
        updated = dict(row)
        source = updated.get("candidate_source")
        if isinstance(source, str):
            updated["static_safety"] = safety_report(source)
        for key in ("train_receipt", "verify_receipt"):
            if updated.get(key) is not None:
                updated[key] = sanitize_receipt(updated.get(key))
        rounds.append(updated)
    cleaned["rounds"] = rounds
    cleaned.pop("provenance", None)
    return cleaned


def build_view(lineage: Mapping[str, Any], directory: str) -> Dict[str, Any]:
    directory = confine_directory(directory, label="bundle directory", must_exist=True)
    cleaned = sanitize_lineage(lineage)
    label = lineage_provenance(cleaned)
    seed = recover_seed_source(cleaned)
    parent = seed
    previous_chart = _chart_name(directory, None)
    if os.path.isfile(os.path.join(directory, "round-0.png")):
        previous_chart = "round-0.png"
    rounds: List[Dict[str, Any]] = []
    progression = [{
        "label": "seed",
        "round": 0,
        "speedup": 1.0,
        "claimed_speedup": 1.0,
        "verified_speedup": 1.0,
        "kept": True,
        "verdict": "SEED",
    }]
    for row in cleaned.get("rounds") or []:
        source = row.get("candidate_source") if isinstance(row.get("candidate_source"), str) else ""
        safety = row.get("static_safety") if isinstance(row.get("static_safety"), dict) else safety_report(source)
        train = row.get("train_receipt") if isinstance(row.get("train_receipt"), dict) else None
        verify = row.get("verify_receipt") if isinstance(row.get("verify_receipt"), dict) else None
        vision_chart = _vision_chart_name(directory, row, previous_chart)
        result_chart = _chart_name(directory, row.get("chart_png"))
        if result_chart:
            previous_chart = result_chart
        claimed = _speed(train)
        verified = _speed(verify)
        kept = bool(row.get("accepted"))
        shown_speed = verified if kept and verified is not None else claimed
        round_label = round_provenance(
            {"train_receipt": train, "verify_receipt": verify},
            cleaned,
        )
        rounds.append({
            "round": row.get("round"),
            "verdict": row.get("verdict"),
            "accepted": kept,
            "reason": row.get("reason") or "",
            "provenance": round_label,
            "model": row.get("model") or cleaned.get("model") or DEFAULT_MODEL,
            "provider": row.get("provider") or cleaned.get("provider") or PROVIDER,
            "token_factory_base": (
                row.get("token_factory_base")
                or cleaned.get("token_factory_base")
                or TOKEN_FACTORY_BASE
            ),
            "diagnosis": row.get("diagnosis") or "",
            "vision": bool(row.get("vision")),
            "diff": kernel_diff(parent, source) if source else "",
            "candidate_source": source,
            "candidate_sha256": row.get("candidate_sha256"),
            "parent_sha256": row.get("parent_sha256"),
            "safety": safety,
            "chart": vision_chart,
            "result_chart": result_chart,
            "vision_cases": row.get("vision_cases") if isinstance(row.get("vision_cases"), list) else [],
            "train_receipt": train,
            "verify_receipt": verify,
            "claimed_speedup": claimed,
            "verified_speedup": verified,
        })
        progression.append({
            "label": f"round {row.get('round')}",
            "round": row.get("round"),
            "speedup": shown_speed if shown_speed is not None else 0.0,
            "claimed_speedup": claimed,
            "verified_speedup": verified,
            "kept": kept,
            "verdict": row.get("verdict"),
        })
        if kept and source and source != RESTRICTED_PLACEHOLDER:
            parent = source
    try:
        best = float(cleaned.get("best_speedup") or 1.0)
    except (TypeError, ValueError):
        best = 1.0
    try:
        network_calls = int(cleaned.get("network_calls") or 0)
    except (TypeError, ValueError):
        network_calls = 0
    return {
        "schema": VIEW_SCHEMA,
        "provenance": label,
        "provenance_detail": provenance_detail(cleaned, label),
        "mode": cleaned.get("mode"),
        "network_calls": network_calls,
        "hardware_verified": label == LIVE_HARDWARE_VERIFIED,
        "model": cleaned.get("model") or DEFAULT_MODEL,
        "provider": cleaned.get("provider") or PROVIDER,
        "token_factory_base": cleaned.get("token_factory_base") or TOKEN_FACTORY_BASE,
        "best_speedup": best,
        "seed_speedup": 1.0,
        "stopped_reason": cleaned.get("stopped_reason"),
        "smoke_test": bool(cleaned.get("smoke_test")),
        "budget": cleaned.get("budget"),
        "entity": "9Y9 Pty Ltd",
        "country": "Australia",
        "license": "MIT",
        "license_note": "MIT License, an OSI-approved open source license.",
        "rounds": rounds,
        "progression": progression,
        "dry_run_badge": SIMULATED_DRY_RUN,
        "live_badge": LIVE_HARDWARE_VERIFIED,
    }


def load_lineage(directory: str) -> Dict[str, Any]:
    directory = confine_directory(directory, label="bundle directory", must_exist=True)
    try:
        path = confined_file(
            directory, "lineage.json", must_exist=True, label="bundle directory"
        )
    except KernelEvolveError as exc:
        raise KernelEvolveError(f"no lineage.json in {directory}") from exc
    try:
        with open(path, "r", encoding="utf-8") as handle:
            payload = json.load(handle)
    except json.JSONDecodeError as exc:
        raise KernelEvolveError(f"lineage.json is not JSON: {exc}") from exc
    if not isinstance(payload, dict):
        raise KernelEvolveError("lineage.json must contain an object")
    return payload


def load_bundle(directory: str) -> Dict[str, Any]:
    return build_view(load_lineage(directory), directory)


def _write_json(path: str, payload: Mapping[str, Any]) -> None:
    directory = confine_directory(os.path.dirname(path) or ".", label="bundle directory")
    os.makedirs(directory, exist_ok=True)
    directory = confine_directory(directory, label="bundle directory", must_exist=True)
    target = confined_file(directory, os.path.basename(path), label="bundle directory")
    with open(target, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
        handle.write("\n")


def export_public_bundle(source_dir: str, destination: Optional[str] = None) -> Dict[str, Any]:
    """Write a shareable bundle. In-place export rewrites lineage.json."""
    source_dir = confine_directory(source_dir, label="bundle directory", must_exist=True)
    lineage = sanitize_lineage(load_lineage(source_dir))
    dest = confine_directory(destination or source_dir, label="bundle directory")
    os.makedirs(dest, exist_ok=True)
    dest = confine_directory(dest, label="bundle directory", must_exist=True)
    same = source_dir == dest
    if not same:
        for name in os.listdir(source_dir):
            if name.endswith((".png", ".svg")):
                src = confined_file(source_dir, name, must_exist=True, label="bundle directory")
                dst = confined_file(dest, name, label="bundle directory")
                shutil.copy2(src, dst)
    _write_json(confined_file(dest, "lineage.json", label="bundle directory"), lineage)
    receipt_dir = confine_directory(os.path.join(dest, "receipts"), label="bundle directory")
    os.makedirs(receipt_dir, exist_ok=True)
    receipt_dir = confine_directory(receipt_dir, label="bundle directory", must_exist=True)
    receipt_files = []
    for row in lineage.get("rounds") or []:
        try:
            index = int(row.get("round"))
        except (TypeError, ValueError) as exc:
            raise KernelEvolveError("receipt round index must be an integer") from exc
        for key, suffix in (("train_receipt", "train"), ("verify_receipt", "verify")):
            receipt = row.get(key)
            if not isinstance(receipt, dict):
                continue
            filename = f"round-{index}-{suffix}.json"
            _write_json(confined_file(receipt_dir, filename, label="bundle directory"), receipt)
            receipt_files.append(f"receipts/{filename}")
    view = build_view(lineage, dest)
    charts = sorted(
        name for name in os.listdir(dest) if name.endswith((".png", ".svg"))
    )
    manifest = {
        "schema": MANIFEST_SCHEMA,
        "provenance": view["provenance"],
        "hardware_verified": view["hardware_verified"],
        "network_calls": view["network_calls"],
        "model": view["model"],
        "provider": view["provider"],
        "token_factory_base": view["token_factory_base"],
        "mode": view["mode"],
        "files": ["lineage.json", "manifest.json", *charts, *receipt_files],
        "restricted_benchmarks_included": False,
        "note": (
            "Sanitized for sharing. Tokens, private endpoints, GPU MODE files, "
            "and SOL-ExecBench files are omitted. Provenance is recomputed on load."
        ),
    }
    _write_json(confined_file(dest, "manifest.json", label="bundle directory"), manifest)
    return {
        "destination": dest,
        "manifest": manifest,
        "provenance": view["provenance"],
        "view": view,
    }
