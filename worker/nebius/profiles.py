"""Per-track hardware profiles for Nebius Serverless AI jobs.

Profiles stay aligned with ``worker.tracks`` so a campaign the coordinator
can lease is a campaign this backend can turn into a Nebius job. Kernelbench
defaults to L40S, the lowest-priced NVIDIA GPU on the public Nebius list at
the time of this backend. Confirm availability in the account region before
a live run.
"""
from __future__ import annotations

from typing import Any, Dict

from tracks import ALL_TRACKS, TRACK_DEFAULTS

_ENTRY_COMMAND = "python"
_ENTRY_ARGS = "/opt/scdo/nebius_entry.py"


def _profile(
    track: str,
    *,
    image: str,
    gpu: bool,
    gpu_selector: str,
    cpu_selector: str = "amd:4",
) -> Dict[str, Any]:
    defaults = TRACK_DEFAULTS[track]
    return {
        "track": track,
        "image": image,
        "container_command": _ENTRY_COMMAND,
        "args": _ENTRY_ARGS,
        "gpu": gpu,
        "gpu_selector": gpu_selector,
        "cpu_selector": cpu_selector,
        "working_dir": "/workspace",
        "shm_size": "1Gi",
        "disk_size": "50Gi" if gpu else "20Gi",
        "metric_name": defaults["metric_name"],
        "metric_direction": defaults["metric_direction"],
    }


PROFILES: Dict[str, Dict[str, Any]] = {
    "autoresearch": _profile(
        "autoresearch",
        image="docker.io/scdo/autoresearch-worker:v1",
        gpu=True,
        gpu_selector="l40s",
    ),
    "autoresearch-mlx": _profile(
        "autoresearch-mlx",
        image="docker.io/scdo/autoresearch-mlx-worker:v1",
        gpu=False,
        gpu_selector="l40s",
        cpu_selector="amd:4",
    ),
    "kernelbench": _profile(
        "kernelbench",
        image="docker.io/scdo/kernelbench-worker:v1",
        gpu=True,
        gpu_selector="l40s",
    ),
    "openevolve": _profile(
        "openevolve",
        image="docker.io/scdo/openevolve-worker:v1",
        gpu=True,
        gpu_selector="l40s",
    ),
}

_missing = [name for name in ALL_TRACKS if name not in PROFILES]
_extra = [name for name in PROFILES if name not in ALL_TRACKS]
if _missing or _extra:
    raise RuntimeError(
        f"Nebius profiles drifted from registered tracks; missing={_missing} extra={_extra}"
    )
