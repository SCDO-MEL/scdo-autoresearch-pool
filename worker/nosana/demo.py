"""Dry-run TRAIN → VERIFY lifecycle across every registered track.

The demo never reads ``NOSANA_DRY_RUN`` from the environment. It always
constructs a dry-run config so a shell that is set up for live posting
cannot accidentally spend NOS by running the example.
"""
from __future__ import annotations

from typing import Any, Dict, Iterable, List, Mapping, Optional

from .adapter import NosanaBackend
from .config import NosanaConfig
from .errors import NosanaError
from .mock import DispatchResult
from .profiles import PROFILES

_DIFFS = {
    "autoresearch": "--- a/train.py\n+++ b/train.py\n@@ -1 +1 @@\n-old\n+new\n",
    "autoresearch-mlx": "--- a/train.py\n+++ b/train.py\n@@ -1 +1 @@\n-old\n+mlx\n",
    "kernelbench": "def kernel(x):\n    return [v * v for v in x]\n",
    "openevolve": "def solve(n):\n    return n * (n - 1) // 2\n",
}


def sample_job(track: str, kind: str, job_id: int, campaign_id: int = 1) -> Dict[str, Any]:
    """A coordinator-shaped job for the dry-run demo."""
    profile = PROFILES.get(track)
    if profile is None:
        known = ", ".join(PROFILES)
        raise NosanaError(f"unknown track {track!r}; known tracks: {known}")
    if track not in _DIFFS:
        raise NosanaError(f"no demo candidate for track {track!r}")
    steps = 300 if track.startswith("autoresearch") else 1
    track_config: Dict[str, Any] = {}
    # Show the full container/run surface (resources + expose + results) on
    # the classic CUDA track. Other tracks keep expose optional.
    if track == "autoresearch":
        track_config = {
            "hf_repo": "karpathy/climbmix-400b-shuffle",
            "expose": 8080,
        }
    return {
        "id": job_id,
        "campaign_id": campaign_id,
        "kind": kind,
        "track": track,
        "diff": _DIFFS[track],
        "fixed_steps": steps,
        "seed": 42,
        "dataset_hash": f"ds-{track}",
        "metric_name": profile["metric_name"],
        "metric_direction": profile["metric_direction"],
        "eps": 0.0,
        "track_config": track_config,
    }


def _public_dispatch(result: DispatchResult) -> Dict[str, Any]:
    receipt = result.receipt or {}
    return {
        "mode": result.mode,
        "network": result.network,
        "state": result.state,
        "nosana_job_id": result.nosana_job_id,
        "definition_sha256": result.definition_sha256,
        "op_id": result.definition["ops"][0]["id"],
        "image": result.definition["ops"][0]["args"]["image"],
        "gpu": result.definition["ops"][0]["args"]["gpu"],
        "metric_value": receipt.get("metric_value"),
        "artifact_sha256": receipt.get("artifact_sha256"),
        "seed": receipt.get("seed"),
        "steps_completed": receipt.get("steps_completed"),
        "node_id": receipt.get("node_id"),
        "results": result.results,
        "definition": result.definition,
    }


def run_demo(tracks: Optional[Iterable[str]] = None) -> Dict[str, Any]:
    """Run TRAIN then an independent VERIFY for each track. No network."""
    names: List[str] = list(PROFILES) if tracks is None else list(tracks)
    if not names:
        raise NosanaError("demo needs at least one track")
    unknown = [name for name in names if name not in PROFILES]
    if unknown:
        known = ", ".join(PROFILES)
        raise NosanaError(f"unknown track {unknown!r}; known tracks: {known}")
    backend = NosanaBackend(NosanaConfig(dry_run=True))
    rows = []
    for index, track in enumerate(names):
        train_job = sample_job(track, "TRAIN", index * 2 + 1)
        verify_job = sample_job(track, "VERIFY", index * 2 + 2)
        outcome = backend.run_round_trip(
            train_job,
            verify_job,
            train_node=f"{track}-train",
            verify_node=f"{track}-verify",
        )
        train = _public_dispatch(outcome["train"])
        verify = _public_dispatch(outcome["verify"])
        rows.append({
            "track": track,
            "verdict": outcome["verdict"],
            "independent": outcome["independent"],
            "seed": train_job["seed"],
            "fixed_steps": train_job["fixed_steps"],
            "train": train,
            "verify": verify,
        })
    return {
        "mode": "dry-run",
        "network_calls": 0,
        "tracks": rows,
    }


def format_report(report: Mapping[str, Any]) -> str:
    lines = [
        "Nosana GPU worker backend — dry-run TRAIN → VERIFY",
        f"mode: {report['mode']}  network_calls: {report['network_calls']}",
        "",
    ]
    for row in report["tracks"]:
        train = row["train"]
        verify = row["verify"]
        expose = train["definition"]["ops"][0]["args"].get("expose")
        vram = train["definition"]["meta"]["system_resources"]["required_vram"]
        timeout = train["definition"]["meta"]["scdo"]["timeout_seconds"]
        lines.append(
            f"{row['track']}: {row['verdict']}"
            f"  seed={row['seed']} steps={row['fixed_steps']}"
            f"  gpu={str(train['gpu']).lower()} vram={vram}G timeout={timeout}s"
            f"  expose={expose if expose is not None else '-'}"
        )
        lines.append(
            f"  TRAIN  {train['op_id']}  {train['nosana_job_id']}"
            f"  metric={train['metric_value']}  node={train['node_id']}"
        )
        lines.append(
            f"  VERIFY {verify['op_id']}  {verify['nosana_job_id']}"
            f"  metric={verify['metric_value']}  node={verify['node_id']}"
            f"  independent={str(row['independent']).lower()}"
        )
    lines.append("")
    lines.append("dry-run complete (no Nosana network, no NOS tokens)")
    return "\n".join(lines) + "\n"
