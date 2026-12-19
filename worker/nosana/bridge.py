"""Coordinator ↔ Nosana bridge.

Leases a job from the coordinator, builds a Nosana job definition, executes
it in dry-run (default) or via the live CLI, parses logs with the definition
regexes, and submits a normalized receipt. Live posting requires
``NOSANA_DRY_RUN=0`` plus market and wallet path.
"""
from __future__ import annotations

import os
import socket
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Mapping, Optional

from .budget import (
    BudgetExceeded,
    BudgetLedger,
    CampaignBudget,
    budget_from_env,
    default_ledger_path,
    default_usage_dir,
)
from .cli_dispatch import CliNosanaDispatcher
from .config import NosanaConfig, config_from_env
from .coord import CoordinatorClient
from .errors import NosanaError
from .independence import (
    SameHostError,
    evaluate_independence,
    independence_retries_from_env,
    require_independent_or_retry,
)
from .jobdef import build_job_definition, definition_sha256
from .mock import MockNosanaMarket
from .retry import RetryPolicy, failed_receipt, run_with_retries
from .schema import validate_job_definition
from .status import (
    CliJobClient,
    parse_job_logs,
    poll_seconds_from_env,
    receipt_from_parsed,
)

Sleeper = Callable[[float], None]


def _tracks_from_env(environ: Mapping[str, str]) -> List[str]:
    raw = environ.get("NOSANA_TRACKS") or environ.get("WORKER_TRACKS")
    if not raw:
        return ["autoresearch", "autoresearch-mlx", "kernelbench", "openevolve"]
    tracks = [part.strip() for part in raw.split(",") if part.strip()]
    if not tracks:
        raise NosanaError("NOSANA_TRACKS must list at least one track")
    return tracks


def require_live_config(config: NosanaConfig) -> None:
    if config.dry_run:
        raise NosanaError("refusing live Nosana dispatch while NOSANA_DRY_RUN is not 0")
    if not config.market:
        raise NosanaError(
            "NOSANA_MARKET is required for live dispatch (market slug or address from `nosana market list`)"
        )
    if not config.wallet:
        raise NosanaError("NOSANA_WALLET path is required for live dispatch")


@dataclass
class BridgeConfig:
    coord_url: str = "http://127.0.0.1:8787"
    worker_id: str = "nosana-bridge"
    operator: Optional[str] = None
    tracks: List[str] = field(default_factory=lambda: [
        "autoresearch", "autoresearch-mlx", "kernelbench", "openevolve",
    ])
    worker_token: Optional[str] = None
    once: bool = False
    poll_seconds: float = 5.0
    lease_seconds: int = 4200
    independence_retries: int = 3
    usage_dir: str = "."
    ledger_path: str = ":memory:"
    dry_run_node_prefix: str = "nosana-dry"
    campaign_id: Optional[int] = None


def bridge_config_from_env(
    environ: Optional[Mapping[str, str]] = None,
    *,
    once: Optional[bool] = None,
) -> BridgeConfig:
    env = os.environ if environ is None else environ
    flag_once = env.get("BRIDGE_ONCE") == "1" or env.get("WORKER_ONCE") == "1"
    worker = (
        env.get("NOSANA_WORKER_ID")
        or env.get("WORKER_ID")
        or socket.gethostname()
        or "nosana-bridge"
    )
    return BridgeConfig(
        coord_url=(env.get("COORD_URL") or "http://127.0.0.1:8787").rstrip("/"),
        worker_id=worker,
        operator=env.get("NOSANA_OPERATOR") or env.get("WORKER_OPERATOR") or None,
        tracks=_tracks_from_env(env),
        worker_token=env.get("COORD_WORKER_TOKEN") or None,
        once=flag_once if once is None else bool(once),
        poll_seconds=poll_seconds_from_env(env),
        lease_seconds=int(env.get("NOSANA_LEASE_SECONDS") or 4200),
        independence_retries=independence_retries_from_env(env),
        usage_dir=default_usage_dir(env),
        ledger_path=default_ledger_path(env) if env.get("NOSANA_LEDGER") else ":memory:",
        dry_run_node_prefix=env.get("NOSANA_DRY_NODE_PREFIX") or "nosana-dry",
        campaign_id=int(env["NOSANA_CAMPAIGN_ID"]) if env.get("NOSANA_CAMPAIGN_ID") else None,
    )


class NosanaBridge:
    """One coordinator worker that executes leased jobs on Nosana."""

    def __init__(
        self,
        nosana: Optional[NosanaConfig] = None,
        bridge: Optional[BridgeConfig] = None,
        *,
        client: Optional[CoordinatorClient] = None,
        ledger: Optional[BudgetLedger] = None,
        dispatcher: Optional[CliNosanaDispatcher] = None,
        job_client: Optional[CliJobClient] = None,
        runner: Any = None,
        sleeper: Optional[Sleeper] = None,
        node_picker: Optional[Callable[[Mapping[str, Any], int], str]] = None,
        executor: Optional[Callable[..., Dict[str, Any]]] = None,
    ) -> None:
        self.nosana = nosana or config_from_env()
        self.bridge = bridge or bridge_config_from_env()
        self.client = client or CoordinatorClient(
            self.bridge.coord_url, worker_token=self.bridge.worker_token
        )
        self.ledger = ledger or BudgetLedger(self.bridge.ledger_path)
        self.dispatcher = dispatcher or CliNosanaDispatcher()
        self.job_client = job_client
        self.runner = runner
        self.sleeper = sleeper
        self.node_picker = node_picker
        self.executor = executor
        self.network_calls = 0

    def close(self) -> None:
        self.ledger.close()

    def _budget(self, campaign_id: Any) -> CampaignBudget:
        return budget_from_env(campaign_id=campaign_id)

    def _retry_policy(self, budget: CampaignBudget) -> RetryPolicy:
        return RetryPolicy(max_retries=budget.max_retries, backoff_seconds=0.0 if self.nosana.dry_run else 0.5)

    def _node_id(self, job: Mapping[str, Any], attempt: int) -> str:
        if self.node_picker:
            return self.node_picker(job, attempt)
        kind = str(job.get("kind") or "TRAIN").lower()
        return f"{self.bridge.dry_run_node_prefix}-{kind}-{job.get('id', 0)}-{attempt}"

    def lease_body(self) -> Dict[str, Any]:
        body: Dict[str, Any] = {
            "worker_id": self.bridge.worker_id,
            "lease_seconds": self.bridge.lease_seconds,
            "tracks": list(self.bridge.tracks),
        }
        if self.bridge.operator:
            body["operator"] = self.bridge.operator
        if self.bridge.campaign_id is not None:
            body["campaign_id"] = int(self.bridge.campaign_id)
        return body

    def normalize_receipt(
        self,
        receipt: Mapping[str, Any],
        job: Mapping[str, Any],
        *,
        nosana_job_id: Optional[str],
        definition_sha: str,
        node_id: Optional[str],
        dry_run: bool,
        independence: Optional[Mapping[str, Any]] = None,
    ) -> Dict[str, Any]:
        out = dict(receipt)
        metric = out.get("metric_value", out.get("val_bpb"))
        if metric is not None:
            out["metric_value"] = float(metric)
            out["val_bpb"] = float(metric)
        out["backend"] = "nosana"
        out["nosana_job_id"] = nosana_job_id
        out["definition_sha256"] = definition_sha
        out["dry_run"] = bool(dry_run)
        out["node_id"] = node_id or out.get("node_id")
        out["job_kind"] = job.get("kind")
        out["track"] = job.get("track") or out.get("track")
        out.setdefault("diff_sha256", job.get("diff_sha256"))
        out.setdefault("seed", job.get("seed"))
        out.setdefault("steps_completed", job.get("fixed_steps"))
        if independence:
            out["independent_host"] = bool(independence.get("independent_host"))
            if independence.get("train_node_id"):
                out["train_node_id"] = independence.get("train_node_id")
        return out

    def _execute_dry_run(self, job: Mapping[str, Any], definition: Mapping[str, Any], attempt: int) -> Dict[str, Any]:
        node_id = self._node_id(job, attempt)
        result = MockNosanaMarket(node_id).run(definition)
        parsed = parse_job_logs(result.logs, definition["ops"][0]["results"])
        receipt = receipt_from_parsed(parsed, result.logs)
        receipt["node_id"] = node_id
        return {
            "receipt": receipt,
            "logs": result.logs,
            "nosana_job_id": result.nosana_job_id,
            "definition_sha256": result.definition_sha256,
            "node_id": node_id,
            "state": result.state,
            "dry_run": True,
            "network": False,
        }

    def _live_client(self) -> CliJobClient:
        if self.job_client is not None:
            return self.job_client
        return CliJobClient(
            self.nosana,
            runner=self.runner,
            sleeper=self.sleeper,
            poll_seconds=self.bridge.poll_seconds,
        )

    def _execute_live(self, job: Mapping[str, Any], definition: Mapping[str, Any], attempt: int) -> Dict[str, Any]:
        require_live_config(self.nosana)
        posted = self.dispatcher.post(definition, self.nosana, runner=self.runner)
        self.network_calls += 1
        client = self._live_client()
        timeout = int(definition["meta"]["scdo"]["timeout_seconds"])
        status = client.wait(posted.nosana_job_id, timeout_seconds=timeout)
        self.network_calls += 1
        if status.dropout:
            raise NosanaError(f"node dropout for job {posted.nosana_job_id}")
        if status.state == "TIMEOUT":
            raise NosanaError(f"timeout waiting for job {posted.nosana_job_id}")
        if status.state == "FAILED":
            raise NosanaError(f"Nosana job {posted.nosana_job_id} failed")
        if status.state != "COMPLETED":
            raise NosanaError(f"Nosana job {posted.nosana_job_id} ended in {status.state}")
        logs = client.logs(posted.nosana_job_id)
        self.network_calls += 1
        try:
            parsed = parse_job_logs(logs, definition["ops"][0]["results"])
            receipt = receipt_from_parsed(parsed, logs)
        except NosanaError as exc:
            raise NosanaError(f"unparseable logs: {exc}") from exc
        node_id = status.node_id or receipt.get("node_id") or self._node_id(job, attempt)
        receipt["node_id"] = node_id
        receipt["dry_run"] = False
        return {
            "receipt": receipt,
            "logs": logs,
            "nosana_job_id": posted.nosana_job_id,
            "definition_sha256": posted.definition_sha256,
            "node_id": node_id,
            "state": status.state,
            "dry_run": False,
            "network": True,
        }

    def execute_definition(
        self,
        job: Mapping[str, Any],
        definition: Mapping[str, Any],
        attempt: int,
    ) -> Dict[str, Any]:
        if self.executor is not None:
            return self.executor(job, definition, attempt)
        if self.nosana.dry_run:
            return self._execute_dry_run(job, definition, attempt)
        return self._execute_live(job, definition, attempt)

    def run_leased_job(self, job: Mapping[str, Any]) -> Dict[str, Any]:
        campaign_id = job.get("campaign_id", 0)
        budget = self._budget(campaign_id)
        definition = build_job_definition(job, self.nosana)
        validate_job_definition(definition)
        digest = definition_sha256(definition)
        post_id = self.ledger.begin_post(
            campaign_id,
            budget,
            job_id=int(job.get("id") or 0),
            kind=str(job.get("kind") or ""),
            dry_run=self.nosana.dry_run,
        )
        policy = self._retry_policy(budget)

        def attempt_once(attempt: int) -> Dict[str, Any]:
            outcome = self.execute_definition(job, definition, attempt)
            node_id = outcome.get("node_id")
            last_attempt = attempt >= policy.max_retries
            if not last_attempt:
                require_independent_or_retry(
                    job,
                    node_id,
                    self.ledger,
                    attempt=attempt,
                    max_retries=self.bridge.independence_retries,
                )
            independence = evaluate_independence(job, node_id, self.ledger)
            receipt = self.normalize_receipt(
                outcome["receipt"],
                job,
                nosana_job_id=outcome.get("nosana_job_id"),
                definition_sha=outcome.get("definition_sha256") or digest,
                node_id=node_id,
                dry_run=bool(outcome.get("dry_run", self.nosana.dry_run)),
                independence=independence,
            )
            if receipt.get("status") != "ok":
                raise NosanaError("partial or failed run is not a valid result")
            outcome["receipt"] = receipt
            return outcome

        try:
            outcome = run_with_retries(attempt_once, policy, sleeper=self.sleeper)
            self.ledger.mark(
                post_id,
                state="COMPLETED",
                nosana_job_id=outcome.get("nosana_job_id"),
                node_id=outcome.get("node_id"),
                finished=True,
            )
            submitted = self.client.submit_result(int(job["id"]), {
                "worker_id": self.bridge.worker_id,
                "receipt": outcome["receipt"],
            })
            usage_path = self.ledger.export_usage(campaign_id, budget, self.bridge.usage_dir)
            return {
                "job": dict(job),
                "receipt": outcome["receipt"],
                "coordinator": submitted,
                "usage_path": usage_path,
                "definition_sha256": digest,
                "dry_run": self.nosana.dry_run,
                "network_calls": self.network_calls,
            }
        except Exception as exc:
            self.ledger.mark(post_id, state="FAILED", finished=True)
            receipt = failed_receipt(
                error=str(exc),
                job=dict(job),
                extra={
                    "dry_run": self.nosana.dry_run,
                    "definition_sha256": digest,
                    "backend": "nosana",
                },
            )
            submitted = self.client.submit_result(int(job["id"]), {
                "worker_id": self.bridge.worker_id,
                "status": "failed",
                "receipt": receipt,
            })
            usage_path = self.ledger.export_usage(campaign_id, budget, self.bridge.usage_dir)
            return {
                "job": dict(job),
                "receipt": receipt,
                "coordinator": submitted,
                "usage_path": usage_path,
                "definition_sha256": digest,
                "dry_run": self.nosana.dry_run,
                "network_calls": self.network_calls,
                "error": str(exc),
            }

    def run_once(self) -> Dict[str, Any]:
        # When the campaign is known, refuse before leasing so a capped
        # campaign does not strand a LEASED job.
        if self.bridge.campaign_id is not None:
            budget = self._budget(self.bridge.campaign_id)
            try:
                self.ledger.check(self.bridge.campaign_id, budget)
            except BudgetExceeded as exc:
                return {
                    "job": None,
                    "status": "refused",
                    "refused": True,
                    "error": str(exc),
                    "network_calls": self.network_calls,
                }
        leased = self.client.lease(self.lease_body())
        job = leased.get("job")
        if not job:
            return {"job": None, "status": "idle", "network_calls": self.network_calls}
        campaign_id = job.get("campaign_id", 0)
        budget = self._budget(campaign_id)
        try:
            self.ledger.check(campaign_id, budget)
        except BudgetExceeded as exc:
            receipt = failed_receipt(error=str(exc), job=job, extra={"budget_refused": True})
            submitted = self.client.submit_result(int(job["id"]), {
                "worker_id": self.bridge.worker_id,
                "status": "failed",
                "receipt": receipt,
            })
            return {
                "job": job,
                "receipt": receipt,
                "coordinator": submitted,
                "refused": True,
                "error": str(exc),
                "network_calls": self.network_calls,
            }
        return self.run_leased_job(job)

    def run(self) -> Dict[str, Any]:
        results = []
        while True:
            outcome = self.run_once()
            results.append(outcome)
            if self.bridge.once or outcome.get("job") is None:
                break
        return {
            "mode": "dry-run" if self.nosana.dry_run else "live",
            "network_calls": self.network_calls,
            "results": results,
        }


def refuse_if_capped(ledger: BudgetLedger, campaign_id: Any, budget: CampaignBudget) -> None:
    ledger.check(campaign_id, budget)
