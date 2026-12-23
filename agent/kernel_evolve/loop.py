"""Closed-loop kernel evolution: propose, TRAIN, independent VERIFY, archive."""
from __future__ import annotations

import json
import os
import sys
import time
import uuid
from typing import Any, Dict, List, Mapping, Optional

from .budget import BudgetGuard
from .client import DEFAULT_MODEL, PROVIDER, TOKEN_FACTORY_BASE, TokenFactoryClient
from .cpu_eval import CpuEvalKernelWorker
from .dryrun import SEED_KERNEL, DryRunKernelWorker, DryRunNemotron
from .errors import BudgetExceeded, KernelEvolveError
from .mutate import diagnose, propose, screen_candidate, sha256_text
from .paths import confine_directory, confined_file
from .render import write_charts
from . import telemetry
from .variant import (
    attach_propose_image,
    cpu_target_contract,
    disable_thinking,
    history_cap,
    request_max_tokens,
    resolve_variant,
    retry_ast,
    retry_max_tokens,
    screen_inside_propose,
)

_WORKER = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "worker")
if _WORKER not in sys.path:
    sys.path.insert(0, _WORKER)

from nebius.adapter import compare_receipts  # noqa: E402
from nebius.jobdef import assert_independent  # noqa: E402


def _history_summary(
    rounds: List[Mapping[str, Any]],
    *,
    cap: Optional[int] = None,
    best_speedup: Optional[float] = None,
    best_sha256: Optional[str] = None,
) -> str:
    if not rounds:
        return "(seed only)"
    selected = list(rounds)
    lines: List[str] = []
    if cap is not None and cap > 0 and len(selected) > cap:
        lines.append(f"(showing last {cap} of {len(selected)} rounds)")
        selected = selected[-cap:]
    if cap is not None and best_speedup is not None:
        lines.append(
            f"best so far: speedup={best_speedup} sha={str(best_sha256 or '')[:12]}"
        )
    for row in selected:
        lines.append(
            f"round {row.get('round')}: verdict={row.get('verdict')} "
            f"sha={str(row.get('candidate_sha256') or '')[:12]} "
            f"speedup={(row.get('train_receipt') or {}).get('metric_value')}"
        )
    return "\n".join(lines)


def _kernel_job(
    source: str,
    kind: str,
    job_id: int,
    campaign_id: int = 1,
    timeout_seconds: int = 600,
) -> Dict[str, Any]:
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
        "timeout_seconds": timeout_seconds,
        "track_config": {},
    }


def _public_receipt(result: Any) -> Dict[str, Any]:
    receipt = dict(getattr(result, "receipt", None) or {"status": "failed"})
    job_id = getattr(result, "nebius_job_id", None)
    if job_id and not receipt.get("nebius_job_id"):
        receipt["nebius_job_id"] = job_id
    if receipt.get("hardware_verified") is not True:
        receipt["hardware_verified"] = False
    return receipt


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
        budget: Optional[BudgetGuard] = None,
        job_timeout_seconds: int = 600,
        variant: Optional[str] = None,
        cpu_eval: bool = False,
        run_id: Optional[str] = None,
    ) -> None:
        self.output_dir = confine_directory(output_dir, label="output directory")
        self.dry_run = dry_run
        self.live_worker = live_worker
        self.max_iterations = max_iterations
        self.max_tokens = max_tokens
        self.max_gpu_jobs = max_gpu_jobs
        self.eps = eps
        self.model = model
        self.seed_source = seed_source
        self.budget = budget
        self.job_timeout_seconds = job_timeout_seconds
        self.variant = resolve_variant(variant)
        self.cpu_eval = bool(cpu_eval)
        self.run_id = run_id or f"kernel-evolve-{uuid.uuid4().hex[:12]}"
        self.gpu_jobs = 0
        self.metrics = {
            "image_attachments": 0,
            "duplicate_image_attachments": 0,
            "ast_errors": 0,
            "train_errors": 0,
            "verify_errors": 0,
            "chat_calls": 0,
            "reasoning_tokens": 0,
            "empty_content_retries": 0,
        }
        if dry_run:
            self.stub = DryRunNemotron()
            self.client = TokenFactoryClient(model=model, dry_run=True, stub=self.stub)
        else:
            if not (os.environ.get("NEBIUS_API_KEY") or "").strip():
                raise KernelEvolveError("live inference requires NEBIUS_API_KEY")
            self.stub = None
            self.client = TokenFactoryClient(model=model, dry_run=False)
        self.client.request_max_tokens = request_max_tokens(self.variant)
        self.client.retry_max_tokens = retry_max_tokens(self.variant)
        self.client.disable_thinking = disable_thinking(self.variant)
        self.cpu_contract = cpu_target_contract(self.variant, self.cpu_eval)
        if self.cpu_eval and not live_worker:
            self.worker = CpuEvalKernelWorker()
        elif dry_run:
            self.worker = DryRunKernelWorker()
        elif live_worker:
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

    def _inference(self, fn):
        if self.budget is not None:
            self.budget.reserve_inference()
        before_calls = self.client.calls
        before_prompt = self.client.prompt_tokens
        before_completion = self.client.completion_tokens
        try:
            return fn()
        finally:
            if self.budget is not None:
                delta = self.client.calls - before_calls
                if delta > 0:
                    self.budget.commit_inference(
                        self.client.prompt_tokens - before_prompt,
                        self.client.completion_tokens - before_completion,
                        calls=delta,
                    )

    def _execute(self, job: Mapping[str, Any], node_id: str):
        if self.cpu_eval or self.dry_run or not self.live_worker:
            return self.worker.run(job, node_id=node_id)
        return self.worker.dispatch(job, node_id=node_id)

    def _note_image(self, attached: bool, *, duplicate: bool = False) -> None:
        if attached:
            self.metrics["image_attachments"] += 1
            if duplicate:
                self.metrics["duplicate_image_attachments"] += 1

    def _propose_once(
        self,
        best_source: str,
        history: str,
        diagnosis: str,
        parent_png: Optional[bytes],
        round_index: int,
    ) -> Dict[str, Any]:
        attach = attach_propose_image(self.variant)
        feedback = parent_png if attach else None
        self._note_image(feedback is not None, duplicate=feedback is not None)
        return propose(
            self.client,
            best_source,
            history,
            diagnosis=diagnosis,
            feedback_png=feedback,
            screen=screen_inside_propose(self.variant),
            round_index=round_index,
            max_tokens=request_max_tokens(self.variant),
            cpu_eval=self.cpu_contract,
        )

    def _screen_with_retry(
        self,
        proposal: Dict[str, Any],
        *,
        best_source: str,
        history: str,
        diagnosis: str,
        parent_png: Optional[bytes],
        round_index: int,
    ) -> Dict[str, Any]:
        source = proposal["source"]
        try:
            screen_candidate(source, round_index=round_index, cpu_eval=self.cpu_contract)
            return proposal
        except KernelEvolveError as exc:
            self.metrics["ast_errors"] += 1
            if not retry_ast(self.variant):
                raise
            retry_diagnosis = (
                (diagnosis or "")
                + "\n\nAST screen rejected the previous candidate: "
                + str(exc)
                + "\nPropose a safe replacement that defines run() and avoids "
                "process, file, and network helpers."
            )
            if self.cpu_contract:
                retry_diagnosis += (
                    " Use pure Python stdlib/math only; do not import torch or triton."
                )
            retried = self._inference(lambda: self._propose_once(
                best_source, history, retry_diagnosis, parent_png, round_index
            ))
            self.metrics["chat_calls"] += 1
            try:
                screen_candidate(retried["source"], round_index=round_index, cpu_eval=self.cpu_contract)
            except KernelEvolveError:
                self.metrics["ast_errors"] += 1
                raise
            retried["retried_after_ast"] = True
            return retried

    def _cloud(self, fn):
        if self.budget is not None:
            self.budget.reserve_cloud_job(self.job_timeout_seconds)
        self.gpu_jobs += 1
        self._budget_ok()
        result = fn()
        if self.budget is not None:
            self.budget.commit_cloud_job(self.job_timeout_seconds)
        return result

    def run(self) -> Dict[str, Any]:
        telemetry.init_telemetry()
        telemetry.start_new_trace()
        telemetry.set_conversation_id(self.run_id)
        started = time.perf_counter()
        try:
            with telemetry.invoke_agent_span(
                run_id=self.run_id,
                variant=self.variant,
                input_text="Evolve the synthetic RMSNorm kernel.",
            ) as agent_span:
                lineage = self._run_body()
                telemetry.set_span_attribute(
                    agent_span,
                    "gen_ai.output.messages",
                    telemetry.output_messages_for_span(
                        f"best_speedup={lineage.get('best_speedup')} rounds={len(lineage.get('rounds') or [])}"
                    ),
                )
                return lineage
        finally:
            elapsed = time.perf_counter() - started
            self.metrics["latency_seconds"] = elapsed
            telemetry.flush_telemetry()

    def _run_body(self) -> Dict[str, Any]:
        os.makedirs(self.output_dir, exist_ok=True)
        self.output_dir = confine_directory(
            self.output_dir, label="output directory", must_exist=True
        )
        screen_candidate(self.seed_source, cpu_eval=self.cpu_contract)
        best_source = self.seed_source
        best_speedup = 1.0
        rounds: List[Dict[str, Any]] = []
        diagnosis = ""
        parent_png: Optional[bytes] = None
        job_seq = 1
        stop_reason: Optional[str] = None
        started = time.perf_counter()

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
        seed_png = confined_file(
            self.output_dir,
            os.path.basename(seed_chart["png"]),
            must_exist=True,
            label="output directory",
        )
        with open(seed_png, "rb") as handle:
            parent_png = handle.read()
        vision_chart_path = seed_chart["png"]
        vision_cases = list((seed_chart.get("model") or {}).get("cases") or [])

        try:
            for index in range(1, self.max_iterations + 1):
                if self.budget is not None:
                    self.budget.note_round(index)
                self._budget_ok()
                history = _history_summary(
                    rounds,
                    cap=history_cap(self.variant),
                    best_speedup=best_speedup,
                    best_sha256=sha256_text(best_source),
                )
                with telemetry.invoke_agent_span(
                    run_id=self.run_id,
                    variant=self.variant,
                    round_index=index,
                    input_text=history,
                ):
                    if parent_png is not None:
                        self._note_image(True, duplicate=False)
                        try:
                            vision = self._inference(lambda: diagnose(
                                self.client,
                                history,
                                parent_png,
                                round_index=index,
                                max_tokens=request_max_tokens(self.variant),
                                cpu_eval=self.cpu_contract,
                            ))
                            diagnosis = vision["summary"]
                            self.metrics["chat_calls"] += 1
                        except BudgetExceeded:
                            raise
                        except KernelEvolveError as exc:
                            rounds.append({
                                "round": index,
                                "verdict": "FAILED",
                                "reason": f"diagnose failed: {exc}",
                                "model": self.model,
                                "provider": PROVIDER,
                                "diagnosis": diagnosis,
                                "vision_chart_png": vision_chart_path,
                                "vision_cases": vision_cases,
                                "history_chars": len(history),
                                "accepted": False,
                            })
                            continue
                    else:
                        vision = None
                    try:
                        proposal = self._inference(lambda: self._propose_once(
                            best_source, history, diagnosis, parent_png, index
                        ))
                        self.metrics["chat_calls"] += 1
                        if retry_ast(self.variant):
                            proposal = self._screen_with_retry(
                                proposal,
                                best_source=best_source,
                                history=history,
                                diagnosis=diagnosis,
                                parent_png=parent_png,
                                round_index=index,
                            )
                    except BudgetExceeded:
                        raise
                    except KernelEvolveError as exc:
                        if not retry_ast(self.variant) and (
                            "unsafe" in str(exc) or "not valid Python" in str(exc) or "candidate" in str(exc)
                        ):
                            self.metrics["ast_errors"] += 1
                        rounds.append({
                            "round": index,
                            "verdict": "FAILED",
                            "reason": str(exc),
                            "model": self.model,
                            "provider": PROVIDER,
                            "diagnosis": diagnosis,
                            "vision_chart_png": vision_chart_path,
                            "vision_cases": vision_cases,
                            "history_chars": len(history),
                            "accepted": False,
                        })
                        continue

                    source = proposal["source"]
                    train_job = _kernel_job(
                        source, "TRAIN", job_seq, timeout_seconds=self.job_timeout_seconds
                    )
                    verify_job = _kernel_job(
                        source, "VERIFY", job_seq + 1, timeout_seconds=self.job_timeout_seconds
                    )
                    job_seq += 2
                    try:
                        with telemetry.tool_span(
                            name="train_kernel",
                            arguments={
                                "kind": "TRAIN",
                                "candidate_sha256": proposal["candidate_sha256"],
                                "round": index,
                                "cpu_eval": self.cpu_eval,
                            },
                            round_index=index,
                        ) as train_span:
                            train = self._cloud(
                                lambda: self._execute(train_job, f"evolve-train-{index}")
                            )
                            train_receipt_preview = _public_receipt(train)
                            train_failed = train_receipt_preview.get("status") != "ok"
                            if train_failed:
                                self.metrics["train_errors"] += 1
                            telemetry.finish_tool_span(
                                train_span,
                                {
                                    "status": train_receipt_preview.get("status"),
                                    "metric_value": train_receipt_preview.get("metric_value"),
                                    "error": train_receipt_preview.get("error"),
                                    "correct": train_receipt_preview.get("correct"),
                                },
                                failed=train_failed,
                                error_type="TrainFailure" if train_failed else None,
                                error_message=str(train_receipt_preview.get("error") or "TRAIN receipt failed")
                                if train_failed
                                else None,
                            )
                    except BudgetExceeded as exc:
                        rounds.append({
                            "round": index,
                            "verdict": "STOPPED",
                            "reason": str(exc),
                            "model": proposal["model"],
                            "provider": proposal["provider"],
                            "token_factory_base": TOKEN_FACTORY_BASE,
                            "diagnosis": diagnosis,
                            "vision": True,
                            "vision_chart_png": vision_chart_path,
                            "vision_cases": vision_cases,
                            "candidate_source": source,
                            "candidate_sha256": proposal["candidate_sha256"],
                            "parent_sha256": sha256_text(best_source),
                            "train_receipt": None,
                            "verify_receipt": None,
                            "accepted": False,
                        })
                        raise

                    train_receipt = _public_receipt(train)
                    charts = write_charts(
                        self.output_dir,
                        rounds,
                        latest_receipt=train_receipt,
                        stem=f"round-{index}-train",
                    )
                    train_png = confined_file(
                        self.output_dir,
                        os.path.basename(charts["png"]),
                        must_exist=True,
                        label="output directory",
                    )
                    with open(train_png, "rb") as handle:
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
                        "vision_chart_png": vision_chart_path,
                        "vision_cases": vision_cases,
                        "history_chars": len(history),
                        "propose_image_attached": attach_propose_image(self.variant),
                        "train_receipt": train_receipt,
                        "verify_receipt": None,
                        "chart_svg": charts["svg"],
                        "chart_png": charts["png"],
                        "accepted": False,
                    }
                    vision_chart_path = charts["png"]
                    vision_cases = list((charts.get("model") or {}).get("cases") or [])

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

                    if self.dry_run or not self.live_worker:
                        backend = getattr(self.worker, "backend", None)
                        if backend is not None:
                            assert_independent(backend.build(train_job), backend.build(verify_job))
                    try:
                        with telemetry.tool_span(
                            name="verify_kernel",
                            arguments={
                                "kind": "VERIFY",
                                "candidate_sha256": proposal["candidate_sha256"],
                                "round": index,
                                "cpu_eval": self.cpu_eval,
                            },
                            round_index=index,
                        ) as verify_span:
                            outcome_verify = self._cloud(
                                lambda: self._execute(verify_job, f"evolve-verify-{index}")
                            )
                            verify_preview = _public_receipt(outcome_verify)
                            verify_failed = verify_preview.get("status") != "ok"
                            if verify_failed:
                                self.metrics["verify_errors"] += 1
                            telemetry.finish_tool_span(
                                verify_span,
                                {
                                    "status": verify_preview.get("status"),
                                    "metric_value": verify_preview.get("metric_value"),
                                    "error": verify_preview.get("error"),
                                    "correct": verify_preview.get("correct"),
                                },
                                failed=verify_failed,
                                error_type="VerifyFailure" if verify_failed else None,
                                error_message=str(verify_preview.get("error") or "VERIFY receipt failed")
                                if verify_failed
                                else None,
                            )
                    except BudgetExceeded as exc:
                        record["verdict"] = "STOPPED"
                        record["reason"] = str(exc)
                        record["accepted"] = False
                        rounds.append(record)
                        raise

                    verify_receipt = _public_receipt(outcome_verify)
                    record["verify_receipt"] = verify_receipt
                    with telemetry.tool_span(
                        name="coordinator_verdict",
                        arguments={
                            "eps": self.eps,
                            "train_status": train_receipt.get("status"),
                            "verify_status": verify_receipt.get("status"),
                            "round": index,
                        },
                        round_index=index,
                    ) as verdict_span:
                        verdict = compare_receipts(train_receipt, verify_receipt, self.eps)
                        telemetry.finish_tool_span(
                            verdict_span,
                            {"verdict": verdict},
                            failed=verdict == "FAILED",
                            error_type="VerdictFailed" if verdict == "FAILED" else None,
                        )
                    record["verdict"] = verdict
                    if (
                        verdict == "VERIFIED"
                        and float((verify_receipt or {}).get("metric_value") or 0.0) > best_speedup
                    ):
                        best_source = source
                        best_speedup = float(verify_receipt["metric_value"])
                        record["accepted"] = True
                        record["reason"] = "independent VERIFY reproduced the speedup"
                    else:
                        record["accepted"] = False
                        record["reason"] = f"candidate rejected with verdict {verdict}"
                    rounds.append(record)
        except BudgetExceeded as exc:
            stop_reason = str(exc)

        lineage = {
            "schema": "scdo-kernel-evolve-lineage/v1",
            "mode": (
                "dry-run-cpu-eval" if self.cpu_eval and self.dry_run
                else "live-inference-cpu-eval" if self.cpu_eval and not self.live_worker
                else "dry-run" if self.dry_run
                else "live" if self.live_worker
                else "live-inference"
            ),
            "network_calls": 0 if self.dry_run else self.client.calls,
            "model": self.model,
            "provider": PROVIDER,
            "token_factory_base": TOKEN_FACTORY_BASE,
            "seed_sha256": sha256_text(self.seed_source),
            "seed_source": self.seed_source,
            "best_sha256": sha256_text(best_source),
            "best_speedup": best_speedup,
            "best_source": best_source,
            "prompt_tokens": self.client.prompt_tokens,
            "completion_tokens": self.client.completion_tokens,
            "gpu_jobs": self.gpu_jobs,
            "rounds": rounds,
            "dry_run_receipts_are_simulated": True if self.dry_run and not self.cpu_eval else False,
            "cpu_eval": self.cpu_eval,
            "variant": self.variant or "default",
            "run_id": self.run_id,
            "conversation_id": self.run_id,
            "trace_id": telemetry.current_trace_id(),
            "metrics": {
                **self.metrics,
                "latency_seconds": time.perf_counter() - started,
                "total_tokens": self.client.prompt_tokens + self.client.completion_tokens,
                "input_tokens": self.client.prompt_tokens,
                "output_tokens": self.client.completion_tokens,
                "reasoning_tokens": self.client.reasoning_tokens,
                "verified_count": sum(1 for row in rounds if row.get("verdict") == "VERIFIED"),
            },
            "created_unix": int(time.time()),
        }
        if stop_reason:
            lineage["stopped_reason"] = stop_reason
        if self.budget is not None:
            lineage["budget"] = self.budget.snapshot()
        _redact_lineage(lineage)
        path = confined_file(self.output_dir, "lineage.json", label="output directory")
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(lineage, handle, indent=2)
            handle.write("\n")
        lineage["lineage_path"] = path
        return lineage


def run_dry_run(
    output_dir: str,
    max_iterations: int = 2,
    *,
    variant: Optional[str] = None,
    cpu_eval: bool = False,
) -> Dict[str, Any]:
    loop = EvolutionLoop(
        output_dir=output_dir,
        dry_run=True,
        max_iterations=max_iterations,
        variant=variant,
        cpu_eval=cpu_eval,
    )
    return loop.run()
