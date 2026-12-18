"""Per-track container profiles for Nosana job definitions.

Profiles stay aligned with ``worker.tracks`` so a campaign the coordinator
can lease is a campaign this backend can turn into a Nosana job.
"""
from __future__ import annotations

from typing import Any, Dict

from tracks import ALL_TRACKS, TRACK_DEFAULTS

# One image contract: the container runs worker/nosana_entry.py, mounted at
# /opt/scdo/nosana_entry.py the same way run_fixed_step.py is mounted today.
# Track selection is the SCDO_TRACK environment variable, not a different cmd.
_ENTRY_CMD = ["python", "/opt/scdo/nosana_entry.py"]


def _profile(
    track: str,
    *,
    image: str,
    gpu: bool,
    required_vram: int,
    required_ram: int,
    shm_size: str = "1g",
) -> Dict[str, Any]:
    defaults = TRACK_DEFAULTS[track]
    return {
        "track": track,
        "image": image,
        "cmd": list(_ENTRY_CMD),
        "gpu": gpu,
        "required_vram": required_vram,
        "required_ram": required_ram,
        "shm_size": shm_size,
        "work_dir": "/workspace",
        "metric_name": defaults["metric_name"],
        "metric_direction": defaults["metric_direction"],
        "dataset_target": (
            "/root/.cache/autoresearch/"
            if track in ("autoresearch", "autoresearch-mlx")
            else "/data/"
        ),
    }


# VRAM figures follow the consumer-GPU notes in ARCHITECTURE.md (12 GB class
# for classic autoresearch). MLX is Apple Silicon, so the job is still built
# for track compatibility but does not request an NVIDIA GPU.
PROFILES: Dict[str, Dict[str, Any]] = {
    "autoresearch": _profile(
        "autoresearch",
        image="docker.io/scdo/autoresearch-worker:v1",
        gpu=True,
        required_vram=12,
        required_ram=24,
    ),
    "autoresearch-mlx": _profile(
        "autoresearch-mlx",
        image="docker.io/scdo/autoresearch-mlx-worker:v1",
        gpu=False,
        required_vram=0,
        required_ram=16,
    ),
    "kernelbench": _profile(
        "kernelbench",
        image="docker.io/scdo/kernelbench-worker:v1",
        gpu=True,
        required_vram=8,
        required_ram=16,
    ),
    "openevolve": _profile(
        "openevolve",
        image="docker.io/scdo/openevolve-worker:v1",
        gpu=True,
        required_vram=8,
        required_ram=16,
    ),
}

_missing = [name for name in ALL_TRACKS if name not in PROFILES]
_extra = [name for name in PROFILES if name not in ALL_TRACKS]
if _missing or _extra:
    raise RuntimeError(
        f"Nosana profiles drifted from registered tracks; missing={_missing} extra={_extra}"
    )
