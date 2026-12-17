"""Base interface and shared helpers for scdo-autoresearch-pool track adapters."""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
from abc import ABC, abstractmethod
from typing import Any, Dict, Optional


class TrackError(RuntimeError):
    """Raised when a track adapter cannot execute a job safely."""


class TrackAdapter(ABC):
    """One adapter per campaign track (autoresearch, kernelbench, ...)."""

    name: str = ""
    default_metric_name: str = "val_bpb"
    default_metric_direction: str = "minimize"  # minimize | maximize

    @abstractmethod
    def run(self, job: Dict[str, Any], cfg: Dict[str, Any]) -> Dict[str, Any]:
        """Execute a TRAIN or VERIFY job and return a receipt dict.

        Receipt must include either val_bpb or metric_value (coordinator aliases both),
        status ('ok' | 'failed'), steps_completed (when applicable), and diff_sha256.
        """

    def normalize_receipt(
        self,
        receipt: Dict[str, Any],
        job: Dict[str, Any],
        metric_name: Optional[str] = None,
        metric_direction: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Ensure val_bpb <-> metric_value aliasing and track metadata on the receipt."""
        out = dict(receipt)
        metric_name = metric_name or job.get("metric_name") or self.default_metric_name
        metric_direction = metric_direction or job.get("metric_direction") or self.default_metric_direction
        out["track"] = job.get("track") or self.name
        out["metric_name"] = metric_name
        out["metric_direction"] = metric_direction
        # alias metric_value <-> val_bpb
        if out.get("metric_value") is None and out.get("val_bpb") is not None:
            out["metric_value"] = out["val_bpb"]
        if out.get("val_bpb") is None and out.get("metric_value") is not None:
            out["val_bpb"] = out["metric_value"]
        # also mirror named metric key when useful (e.g. speedup, score)
        if metric_name and metric_name not in ("val_bpb", "metric_value") and out.get(metric_name) is None:
            if out.get("metric_value") is not None:
                out[metric_name] = out["metric_value"]
        out.setdefault("diff_sha256", job.get("diff_sha256"))
        out.setdefault("job_kind", job.get("kind"))
        return out


def sha256_text(s: str) -> str:
    return hashlib.sha256((s or "").encode("utf-8")).hexdigest()


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def apply_diff(workdir: str, diff_text: str) -> None:
    """Apply a unified diff under workdir. Empty diff is a no-op."""
    if not (diff_text or "").strip():
        return
    p = subprocess.run(
        ["patch", "-p1", "--batch", "--forward", "-d", workdir],
        input=diff_text,
        text=True,
        capture_output=True,
    )
    if p.returncode != 0:
        p2 = subprocess.run(
            ["patch", "-p0", "--batch", "--forward", "-d", workdir],
            input=diff_text,
            text=True,
            capture_output=True,
        )
        if p2.returncode != 0:
            raise TrackError(
                f"diff did not apply: {p.stdout}{p.stderr}{p2.stdout}{p2.stderr}"
            )


def parse_receipt_line(stdout: str) -> Optional[Dict[str, Any]]:
    for line in reversed((stdout or "").splitlines()):
        if line.startswith("SCDO_RECEIPT: "):
            return json.loads(line[len("SCDO_RECEIPT: "):])
    return None


def write_candidate_file(path: str, content: str) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(content)


def run_evaluator(
    cmd: list,
    *,
    cwd: Optional[str] = None,
    env: Optional[Dict[str, str]] = None,
    timeout: int = 120,
) -> subprocess.CompletedProcess:
    return subprocess.run(
        cmd,
        cwd=cwd,
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout,
    )
