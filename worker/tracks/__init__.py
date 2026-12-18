"""Track adapter registry for scdo-autoresearch-pool workers."""
from __future__ import annotations

from typing import Dict, List, Type

from .base import TrackAdapter, TrackError
from .autoresearch import AutoresearchAdapter
from .autoresearch_mlx import AutoresearchMlxAdapter
from .kernelbench import KernelBenchAdapter
from .openevolve import OpenEvolveAdapter

_ADAPTERS: Dict[str, Type[TrackAdapter]] = {
    AutoresearchAdapter.name: AutoresearchAdapter,
    AutoresearchMlxAdapter.name: AutoresearchMlxAdapter,
    KernelBenchAdapter.name: KernelBenchAdapter,
    OpenEvolveAdapter.name: OpenEvolveAdapter,
}

ALL_TRACKS: List[str] = list(_ADAPTERS.keys())

# Sensible metric defaults when creating campaigns
TRACK_DEFAULTS = {
    "autoresearch": {"metric_name": "val_bpb", "metric_direction": "minimize"},
    "autoresearch-mlx": {"metric_name": "val_bpb", "metric_direction": "minimize"},
    "kernelbench": {"metric_name": "speedup", "metric_direction": "maximize"},
    "openevolve": {"metric_name": "score", "metric_direction": "maximize"},
}


def get_adapter(track: str) -> TrackAdapter:
    key = (track or "autoresearch").strip()
    cls = _ADAPTERS.get(key)
    if cls is None:
        raise TrackError(
            f"unknown track {track!r}; known tracks: {', '.join(ALL_TRACKS)}"
        )
    return cls()


def list_tracks() -> List[str]:
    return list(ALL_TRACKS)


__all__ = [
    "ALL_TRACKS",
    "TRACK_DEFAULTS",
    "TrackAdapter",
    "TrackError",
    "get_adapter",
    "list_tracks",
]
