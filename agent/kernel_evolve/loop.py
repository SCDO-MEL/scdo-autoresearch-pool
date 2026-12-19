"""Closed-loop kernel evolution: propose, TRAIN, independent VERIFY, archive."""
from __future__ import annotations

import json
import os
import sys
import time
from typing import Any, Dict, List, Mapping, Optional

from .client import DEFAULT_MODEL, PROVIDER, TOKEN_FACTORY_BASE, TokenFactoryClient
from .dryrun import SEED_KERNEL, DryRunKernelWorker, DryRunNemotron
from .errors import KernelEvolveError
from .mutate import diagnose, propose, screen_candidate, sha256_text
from .render import write_charts

_WORKER = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "worker")
if _WORKER not in sys.path:
    sys.path.insert(0, _WORKER)

from nebius.adapter import compare_receipts  # noqa: E402
from nebius.jobdef import assert_independent  # noqa: E402


def _history_summary(rounds: List[Mapping[str, Any]]) -> str:
    if not rounds:
        return "(seed only)"
    lines = []
    for row in rounds:
        lines.append(
            f"round {row.get('round')}: verdict={row.get('verdict')} "
            f"sha={str(row.get('candidate_sha256') or '')[:12]} "
            f"speedup={(row.get('train_receipt') or {}).get('metric_value')}"
        )
    return "\n".join(lines)


def _kernel_job(source: str, kind: str, job_id: int, campaign_id: int = 1) -> Dict[str, Any]:
    return {
        "id": job_id,
        "campaign_id": campaign_id,
        "kind": kind,
        "track": "kernelbench",
        "diff": source,
        "fixed_steps": 1,
        "seed": 42,
        "dataset_hash": "synthetic-rmsnorm-fixture",
        "metric_name": "speedup",
        "metric_direction": "maximize",
        "eps": 0.10,
        "timeout_seconds": 600,
        "track_config": {},
    }


def _redact_lineage(value: Any) -> Any:
    blob = json.dumps(value)
    if "NEBIUS_API_KEY" in blob or "Bearer " in blob:
        raise KernelEvolveError("refusing to write secrets into lineage")
    return value


class EvolutionLoop:
    """Nemotron proposes; Nebius TRAIN/VERIFY decides what is kept."""

    def __init__(
        self,
        *,
        output_dir: str,
        dry_run: bool = True,
        live_worker: bool = False,
        max_iterations: int = 2,
        max_tokens: int = 20000,
        max_gpu_jobs: int = 8,
        eps: float = 0.10,
        model: str = DEFAULT_MODEL,
        seed_source: str = SEED_KERNEL,
    ) -> None:
        self.output_dir = output_dir
        self.dry_run = dry_run
        self.live_worker = live_worker
        self.max_iterations = max_iterations
        self.max_tokens = max_tokens
        self.max_gpu_jobs = max_gpu_jobs
        self.eps = eps
        self.model = model
        self.seed_source = seed_source
        self.gpu_jobs = 0
        if dry_run:
            self.stub = DryRunNemotron()
            self.client = TokenFactoryClient(model=model, dry_run=True, stub=self.stub)
            self.worker = DryRunKernelWorker()
        else:
            if not (os.environ.get("NEBIUS_API_KEY") or "").strip():
                raise KernelEvolveError("live inference requires NEBIUS_API_KEY")
            self.stub = None
            self.client = TokenFactoryClient(model=model, dry_run=False)
            if live_worker:
                from nebius.adapter import NebiusBackend
                from nebius.config import config_from_env

                cfg = config_from_env()
                if cfg.dry_run:
                    raise KernelEvolveError("live worker requires NEBIUS_DRY_RUN=0")
                self.worker = NebiusBackend(cfg)
            else:
                self.worker = DryRunKernelWorker()

    def _budget_ok(self) -> None:
        used = self.client.prompt_tokens + self.client.completion_tokens
        if used > self.max_tokens:
            raise KernelEvolveError("token budget exhausted")
        if self.gpu_jobs > self.max_gpu_jobs:
            raise KernelEvolveError("GPU job budget exhausted")

    def run(self) -> Dict[str, Any]:
        os.makedirs(self.output_dir, exist_ok=True)
        screen_candidate(self.seed_source)
        best_source = self.seed_source
        best_speedup = 1.0
        rounds: List[Dict[str, Any]] = []
        diagnosis = ""
        parent_png: Optional[bytes] = None
        job_seq = 1

        seed_chart = write_charts(self.output_dir, rounds, latest_receipt={
            "metric_value": 1.0,
            "speedup": 1.0,
            "correct": True,
            "status": "ok",
            "hardware_verified": False,
            "timing_backend": "dry-run",
            "dry_run": True,
            "cases": [
                {
                    "spec": "batch_size=1,hidden_size=4096",
                    "correct": True,
                    "speedup": 1.0,
                    "reference_median_ms": 0.042,
                    "candidate_median_ms": 0.042,
                },
                {
                    "spec": "batch_size=8,hidden_size=4096",
                    "correct": True,
                    "speedup": 1.0,
                    "reference_median_ms": 0.081,
                    "candidate_median_ms": 0.081,
                },
                {
                    "spec": "batch_size=32,hidden_size=4096",
                    "correct": True,
                    "speedup": 1.0,
                    "reference_median_ms": 0.210,
                    "candidate_median_ms": 0.210,
                },
            ],
        }, stem="round-0")
        with open(seed_chart["png"], "rb") as handle:
            parent_png = handle.read()

        for index in range(1, self.max_iterations + 1):
            self._budget_ok()
            history = _history_summary(rounds)
            if parent_png is not None:
                vision = diagnose(self.client, history, parent_png)
                diagnosis = vision["summary"]
            else:
                vision = None
            try:
                proposal = propose(
                    self.client,
                    best_source,
                    history,
                    diagnosis=diagnosis,
                    feedback_png=parent_png,
                )
            except KernelEvolveError as exc:
                record = {
                    "round": index,
                    "verdict": "FAILED",
                    "reason": str(exc),
                    "model": self.model,
                    "provider": PROVIDER,
                    "diagnosis": diagnosis,
                    "accepted": False,
                }
                rounds.append(record)
                continue

            source = proposal["source"]
            train_job = _kernel_job(source, "TRAIN", job_seq)
            verify_job = _kernel_job(source, "VERIFY", job_seq + 1)
            job_seq += 2
            self.gpu_jobs += 1
            self._budget_ok()

            if self.dry_run or not self.live_worker:
                train = self.worker.run(train_job, node_id=f"evolve-train-{index}")
            else:
                train = self.worker.dispatch(train_job, node_id=f"evolve-train-{index}")
            train_receipt = train.receipt or {"status": "failed"}
            charts = write_charts(
                self.output_dir, rounds, latest_receipt=train_receipt, stem=f"round-{index}-train"
            )
            with open(charts["png"], "rb") as handle:
                parent_png = handle.read()

            record: Dict[str, Any] = {
                "round": index,
                "parent_sha256": sha256_text(best_source),
                "candidate_source": source,
                "candidate_sha256": proposal["candidate_sha256"],
                "prompt_sha256": proposal["prompt_sha256"],
                "model": proposal["model"],
                "provider": proposal["provider"],
                "token_factory_base": TOKEN_FACTORY_BASE,
                "vision": True,
                "diagnosis": diagnosis,
                "vision_prompt_sha256": None if vision is None else vision["prompt_sha256"],
                "train_receipt": train_receipt,
                "verify_receipt": None,
                "chart_svg": charts["svg"],
                "chart_png": charts["png"],
                "accepted": False,
            }

            if train_receipt.get("status") != "ok":
                record["verdict"] = "FAILED"
                record["reason"] = "TRAIN receipt failed"
                rounds.append(record)
                continue

            claimed = float(train_receipt.get("metric_value") or 0.0)
            if claimed <= best_speedup:
                record["verdict"] = "REJECTED"
                record["reason"] = "TRAIN did not beat the current best speedup"
                rounds.append(record)
                continue

            self.gpu_jobs += 1
            self._budget_ok()
            if self.dry_run or not self.live_worker:
                outcome_verify = self.worker.run(verify_job, node_id=f"evolve-verify-{index}")
                train_spec = self.worker.backend.build(train_job) if hasattr(self.worker, "backend") else None
                verify_spec = self.worker.backend.build(verify_job) if hasattr(self.worker, "backend") else None
                if train_spec is not None and verify_spec is not None:
                    assert_independent(train_spec, verify_spec)
                verify_receipt = outcome_verify.receipt
            else:
                dispatched = self.worker.dispatch(verify_job, node_id=f"evolve-verify-{index}")
                verify_receipt = dispatched.receipt
            record["verify_receipt"] = verify_receipt
            verdict = compare_receipts(train_receipt, verify_receipt, self.eps)
            record["verdict"] = verdict
            if verdict == "VERIFIED" and float((verify_receipt or {}).get("metric_value") or 0.0) > best_speedup:
                best_source = source
                best_speedup = float(verify_receipt["metric_value"])
                record["accepted"] = True
                record["reason"] = "independent VERIFY reproduced the speedup"
            else:
                record["accepted"] = False
                record["reason"] = f"candidate rejected with verdict {verdict}"
            rounds.append(record)

        lineage = {
            "schema": "scdo-kernel-evolve-lineage/v1",
            "mode": "dry-run" if self.dry_run else ("live" if self.live_worker else "live-inference"),
            "network_calls": 0 if self.dry_run else self.client.calls,
            "model": self.model,
            "provider": PROVIDER,
            "token_factory_base": TOKEN_FACTORY_BASE,
            "seed_sha256": sha256_text(self.seed_source),
            "best_sha256": sha256_text(best_source),
            "best_speedup": best_speedup,
            "best_source": best_source,
            "prompt_tokens": self.client.prompt_tokens,
            "completion_tokens": self.client.completion_tokens,
            "gpu_jobs": self.gpu_jobs,
            "rounds": rounds,
            "dry_run_receipts_are_simulated": True if self.dry_run else False,
            "created_unix": int(time.time()),
        }
        _redact_lineage(lineage)
        path = os.path.join(self.output_dir, "lineage.json")
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(lineage, handle, indent=2)
            handle.write("\n")
        lineage["lineage_path"] = path
        return lineage


def run_dry_run(output_dir: str, max_iterations: int = 2) -> Dict[str, Any]:
    loop = EvolutionLoop(output_dir=output_dir, dry_run=True, max_iterations=max_iterations)
    return loop.run()
