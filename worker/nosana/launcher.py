"""One-command Nosana campaign launcher.

Validates a versioned track preset, optionally registers it with a
coordinator, submits a sample TRAIN job, and runs the Nosana bridge for
TRAIN plus independent VERIFY. Dry-run is the default. Live dispatch still
requires ``NOSANA_DRY_RUN=0``, a market, and a wallet path.
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import threading
from dataclasses import dataclass, replace
from typing import Any, Dict, Mapping, Optional

from .bridge import BridgeConfig, NosanaBridge, require_live_config
from .budget import budget_from_mapping
from .config import NosanaConfig, config_from_env
from .coord import CoordinatorClient
from .errors import NosanaError
from .presets import apply_overrides, load_preset

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
_COORD_DIR = os.path.join(_REPO_ROOT, "coordinator")


@dataclass
class LaunchRequest:
    preset: str
    coord_url: Optional[str] = None
    campaign_id: Optional[int] = None
    campaign_name: Optional[str] = None
    register: bool = True
    submit: bool = True
    local: bool = False
    market: Optional[str] = None
    image: Optional[str] = None
    max_jobs: Optional[int] = None
    max_spend: Optional[float] = None
    max_concurrent: Optional[int] = None
    admin_token: Optional[str] = None
    worker_token: Optional[str] = None
    verify_worker_token: Optional[str] = None
    usage_dir: Optional[str] = None
    ledger_path: Optional[str] = None
    db_path: Optional[str] = None
    dry_run: Optional[bool] = None


def _ensure_coord_path() -> None:
    if _COORD_DIR not in sys.path:
        sys.path.insert(0, _COORD_DIR)


def resolve_live_config(
    *,
    market: Optional[str] = None,
    image: Optional[str] = None,
    timeout_seconds: Optional[int] = None,
    dry_run: Optional[bool] = None,
    environ: Optional[Mapping[str, str]] = None,
) -> NosanaConfig:
    env = dict(os.environ if environ is None else environ)
    if dry_run is True:
        env["NOSANA_DRY_RUN"] = "1"
    elif dry_run is False:
        env["NOSANA_DRY_RUN"] = "0"
    if market:
        env["NOSANA_MARKET"] = market
    if image:
        env["NOSANA_IMAGE"] = image
    if timeout_seconds:
        env["NOSANA_TIMEOUT_SECONDS"] = str(int(timeout_seconds))
    config = config_from_env(env)
    if not config.dry_run:
        require_live_config(config)
    return config


def _budget_env(preset: Mapping[str, Any], request: LaunchRequest) -> Dict[str, str]:
    budget = dict(preset.get("budget") or {})
    if request.max_jobs is not None:
        budget["max_jobs"] = request.max_jobs
    if request.max_spend is not None:
        budget["max_spend"] = request.max_spend
    if request.max_concurrent is not None:
        budget["max_concurrent"] = request.max_concurrent
    resolved = budget_from_mapping(budget)
    return {
        "NOSANA_MAX_JOBS": str(resolved.max_jobs),
        "NOSANA_MAX_CONCURRENT": str(resolved.max_concurrent),
        "NOSANA_MAX_SPEND": str(resolved.max_spend),
        "NOSANA_MAX_RETRIES": str(resolved.max_retries),
        "NOSANA_ESTIMATED_NOS_PER_JOB": str(resolved.estimated_nos_per_job),
    }


class _LocalCoordinator:
    def __init__(self, db_path: str) -> None:
        _ensure_coord_path()
        import app as coord  # noqa: WPS433 — local coordinator is optional
        from auth import AuthConfig  # noqa: WPS433

        self.store = coord.Store(db_path)
        self.httpd = coord.serve("127.0.0.1", 0, None, store=self.store, auth=AuthConfig.disabled())
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()
        host, port = self.httpd.server_address[:2]
        self.url = f"http://{host}:{port}"

    def close(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()
        self.store.close()


def _bridge(
    config: NosanaConfig,
    *,
    coord_url: str,
    worker_id: str,
    operator: str,
    worker_token: Optional[str],
    campaign_id: int,
    track: str,
    usage_dir: str,
    ledger_path: str,
) -> NosanaBridge:
    bridge_cfg = BridgeConfig(
        coord_url=coord_url,
        worker_id=worker_id,
        operator=operator,
        tracks=[track],
        worker_token=worker_token,
        once=True,
        poll_seconds=0.0,
        usage_dir=usage_dir,
        ledger_path=ledger_path,
        campaign_id=campaign_id,
        independence_retries=2,
    )
    return NosanaBridge(config, bridge_cfg)


def launch(request: LaunchRequest, *, config: Optional[NosanaConfig] = None) -> Dict[str, Any]:
    preset = apply_overrides(
        load_preset(request.preset),
        campaign_name=request.campaign_name,
        budget={
            "max_jobs": request.max_jobs,
            "max_spend": request.max_spend,
            "max_concurrent": request.max_concurrent,
        },
        image=request.image,
    )
    nosana = config or resolve_live_config(
        market=request.market,
        image=request.image or preset.get("image"),
        timeout_seconds=preset.get("timeout_seconds"),
        dry_run=request.dry_run,
    )
    if request.image:
        nosana = replace(nosana, image=request.image)
    elif preset.get("image") and not nosana.image:
        nosana = replace(nosana, image=preset["image"])
    if request.market and nosana.market != request.market:
        nosana = replace(nosana, market=request.market)
    if not nosana.dry_run:
        require_live_config(nosana)

    admin_token = request.admin_token or os.environ.get("COORD_ADMIN_TOKEN") or None
    worker_token = request.worker_token or os.environ.get("COORD_WORKER_TOKEN") or None
    verify_token = (
        request.verify_worker_token
        or os.environ.get("COORD_VERIFY_WORKER_TOKEN")
        or worker_token
    )

    local = None
    coord_url = (request.coord_url or os.environ.get("COORD_URL") or "").rstrip("/")
    start_local = request.local or not coord_url
    usage_dir = request.usage_dir or tempfile.mkdtemp(prefix="scdo-nosana-launch-")
    ledger_path = request.ledger_path or os.path.join(usage_dir, "nosana-ledger.sqlite3")
    os.makedirs(usage_dir, exist_ok=True)

    budget_backup = {}
    budget_env = _budget_env(preset, request)
    try:
        for key, value in budget_env.items():
            budget_backup[key] = os.environ.get(key)
            os.environ[key] = value

        db_path = request.db_path
        if start_local:
            if not db_path:
                db_path = os.path.join(usage_dir, "coordinator.sqlite3")
            local = _LocalCoordinator(db_path)
            coord_url = local.url

        client = CoordinatorClient(
            coord_url,
            worker_token=worker_token,
            admin_token=admin_token,
        )
        campaign_id = request.campaign_id
        campaign = None
        if campaign_id is None:
            if not request.register:
                raise NosanaError("campaign id is required when --no-register is set")
            campaign = client.create_campaign(preset["campaign"])
            campaign_id = int(campaign["id"])
        if request.submit:
            client.create_job({
                "campaign_id": campaign_id,
                "diff": preset.get("sample_diff") or "",
                "submitter": f"preset:{preset['id']}",
            })

        train = _bridge(
            nosana,
            coord_url=coord_url,
            worker_id="nosana-launch-train",
            operator="launch-train",
            worker_token=worker_token,
            campaign_id=campaign_id,
            track=preset["track"],
            usage_dir=usage_dir,
            ledger_path=ledger_path,
        )
        verify = _bridge(
            nosana,
            coord_url=coord_url,
            worker_id="nosana-launch-verify",
            operator="launch-verify",
            worker_token=verify_token,
            campaign_id=campaign_id,
            track=preset["track"],
            usage_dir=usage_dir,
            ledger_path=ledger_path,
        )
        try:
            train_out = train.run_once()
            verify_out = verify.run_once()
        finally:
            train.close()
            verify.close()

        board = client.leaderboard(campaign_id)
        export = client.export_campaign(campaign_id)
        usage_path = None
        usage = None
        candidate = os.path.join(usage_dir, f"nosana-usage-{campaign_id}.json")
        if os.path.isfile(candidate):
            usage_path = candidate
            with open(candidate, encoding="utf-8") as handle:
                usage = json.load(handle)

        verdict = None
        for entry in export.get("entries") or []:
            verdict = entry.get("verdict") or entry.get("status")
        refused = bool(train_out.get("refused") or verify_out.get("refused"))
        network_calls = int(train.network_calls) + int(verify.network_calls)
        return {
            "mode": "dry-run" if nosana.dry_run else "live",
            "dry_run": bool(nosana.dry_run),
            "network_calls": network_calls,
            "preset": {
                "id": preset["id"],
                "version": preset["version"],
                "track": preset["track"],
            },
            "coord_url": coord_url,
            "local_coordinator": bool(local),
            "campaign_id": campaign_id,
            "campaign": campaign or board.get("campaign"),
            "train": train_out,
            "verify": verify_out,
            "leaderboard": board,
            "export": export,
            "verdict": verdict,
            "usage_path": usage_path,
            "usage": usage,
            "db_path": db_path,
            "refused": refused,
            "budget": budget_from_mapping(preset.get("budget") or {}).__dict__,
        }
    finally:
        for key, old in budget_backup.items():
            if old is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = old
        if local is not None:
            local.close()
