"""Versioned Nosana campaign track presets.

Presets live next to this module under ``presets/``. They are JSON documents
with schema ``scdo-nosana-preset/v1`` and never contain secrets, wallet
paths, or live-network credentials.
"""
from __future__ import annotations

import json
import os
import re
from typing import Any, Dict, List, Mapping, Optional

from .errors import NosanaError

PRESET_SCHEMA = "scdo-nosana-preset/v1"
PRESET_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "presets")
ALLOWED_TRACKS = ("autoresearch", "autoresearch-mlx", "kernelbench", "openevolve")
BUILTIN_PRESETS = ("autoresearch", "gpu-bench", "kernelbench", "openevolve")
_PRESET_ID = re.compile(r"^[a-z][a-z0-9_-]{0,63}$")
_SECRET_KEY = re.compile(
    r"(SECRET|TOKEN|PASSWORD|PASSWD|PRIVATE_KEY|API_KEY|CREDENTIAL|WALLET)",
    re.I,
)
_REQUIRED_CAMPAIGN = ("name", "track", "fixed_steps", "dataset_hash")


def list_presets() -> List[str]:
    names = []
    if not os.path.isdir(PRESET_DIR):
        return names
    for filename in sorted(os.listdir(PRESET_DIR)):
        if filename.endswith(".json"):
            names.append(filename[:-5])
    return names


def preset_path(name_or_path: str) -> str:
    raw = (name_or_path or "").strip()
    if not raw:
        raise NosanaError("preset name or path is required")
    if os.path.isfile(raw):
        return os.path.realpath(raw)
    if raw.endswith(".json") and os.path.isfile(os.path.join(PRESET_DIR, raw)):
        return os.path.join(PRESET_DIR, raw)
    candidate = os.path.join(PRESET_DIR, f"{raw}.json")
    if os.path.isfile(candidate):
        return candidate
    known = ", ".join(list_presets()) or "(none)"
    raise NosanaError(f"unknown preset {raw!r}; available: {known}")


def _reject_secrets(payload: Any, where: str) -> None:
    if isinstance(payload, dict):
        for key, value in payload.items():
            name = str(key)
            if _SECRET_KEY.search(name):
                raise NosanaError(f"{where}.{name} looks like a secret; presets must not embed credentials")
            _reject_secrets(value, f"{where}.{name}")
    elif isinstance(payload, list):
        for i, item in enumerate(payload):
            _reject_secrets(item, f"{where}[{i}]")
    elif isinstance(payload, str):
        if "-----BEGIN " in payload and "PRIVATE KEY" in payload:
            raise NosanaError(f"{where} must not contain key material")


def validate_preset(payload: Mapping[str, Any]) -> Dict[str, Any]:
    if not isinstance(payload, dict):
        raise NosanaError("preset must be a JSON object")
    _reject_secrets(payload, "preset")
    if payload.get("schema") != PRESET_SCHEMA:
        raise NosanaError(f"preset schema must be {PRESET_SCHEMA}")
    preset_id = str(payload.get("id") or "").strip()
    if not _PRESET_ID.match(preset_id):
        raise NosanaError("preset id must be a lowercase slug")
    version = str(payload.get("version") or "").strip()
    if not version:
        raise NosanaError("preset version is required")
    track = str(payload.get("track") or "").strip()
    if track not in ALLOWED_TRACKS:
        raise NosanaError(f"preset track must be one of {ALLOWED_TRACKS}")
    campaign = payload.get("campaign")
    if not isinstance(campaign, dict):
        raise NosanaError("preset campaign must be a JSON object")
    for key in _REQUIRED_CAMPAIGN:
        if key not in campaign:
            raise NosanaError(f"preset campaign missing {key}")
    if campaign.get("track") != track:
        raise NosanaError("preset campaign.track must match preset track")
    try:
        steps = int(campaign["fixed_steps"])
    except (TypeError, ValueError) as exc:
        raise NosanaError("preset campaign.fixed_steps must be an integer") from exc
    if steps <= 0:
        raise NosanaError("preset campaign.fixed_steps must be > 0")
    budget = payload.get("budget") or {}
    if not isinstance(budget, dict):
        raise NosanaError("preset budget must be a JSON object")
    sample_diff = payload.get("sample_diff", "")
    if sample_diff is None:
        sample_diff = ""
    if not isinstance(sample_diff, str):
        raise NosanaError("preset sample_diff must be a string")
    image = payload.get("image")
    if image is not None and not isinstance(image, str):
        raise NosanaError("preset image must be a string or null")
    timeout = payload.get("timeout_seconds", 3600)
    try:
        timeout_seconds = int(timeout)
    except (TypeError, ValueError) as exc:
        raise NosanaError("preset timeout_seconds must be an integer") from exc
    if timeout_seconds <= 0:
        raise NosanaError("preset timeout_seconds must be > 0")
    return {
        "schema": PRESET_SCHEMA,
        "id": preset_id,
        "version": version,
        "description": str(payload.get("description") or ""),
        "track": track,
        "campaign": dict(campaign),
        "sample_diff": sample_diff,
        "budget": dict(budget),
        "timeout_seconds": timeout_seconds,
        "image": image.strip() if isinstance(image, str) and image.strip() else None,
    }


def load_preset(name_or_path: str) -> Dict[str, Any]:
    path = preset_path(name_or_path)
    try:
        with open(path, "r", encoding="utf-8") as handle:
            payload = json.load(handle)
    except json.JSONDecodeError as exc:
        raise NosanaError(f"{path} is not JSON: {exc}") from exc
    preset = validate_preset(payload)
    preset["path"] = path
    return preset


def apply_overrides(
    preset: Mapping[str, Any],
    *,
    campaign_name: Optional[str] = None,
    budget: Optional[Mapping[str, Any]] = None,
    image: Optional[str] = None,
    timeout_seconds: Optional[int] = None,
) -> Dict[str, Any]:
    out = validate_preset(preset)
    if campaign_name:
        out["campaign"] = dict(out["campaign"])
        out["campaign"]["name"] = campaign_name
    if budget:
        merged = dict(out["budget"])
        merged.update({k: v for k, v in budget.items() if v is not None})
        out["budget"] = merged
    if image:
        out["image"] = image.strip()
    if timeout_seconds is not None:
        if int(timeout_seconds) <= 0:
            raise NosanaError("timeout_seconds must be > 0")
        out["timeout_seconds"] = int(timeout_seconds)
    return out
