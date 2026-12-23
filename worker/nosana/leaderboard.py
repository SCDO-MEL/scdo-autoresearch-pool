"""Public leaderboard and Nosana provenance exporter.

Reads coordinator campaign/submission data from SQLite or the coordinator
HTTP API, optionally merges a ``nosana-usage-<campaign>.json`` report, and
writes ``leaderboard.json``, ``leaderboard.md``, and a self-contained
``leaderboard.html`` with no external CDN dependencies.
"""
from __future__ import annotations

import html
import json
import os
import sqlite3
from typing import Any, Dict, Iterable, List, Mapping, Optional

from .coord import CoordinatorClient
from .errors import NosanaError

SCHEMA = "scdo-leaderboard/v1"


def _parse_json(raw: Any) -> Dict[str, Any]:
    if not raw:
        return {}
    if isinstance(raw, dict):
        return raw
    try:
        parsed = json.loads(raw)
    except (TypeError, json.JSONDecodeError):
        return {}
    return parsed if isinstance(parsed, dict) else {}


def public_verdict(status: Any) -> str:
    if status == "VERIFIED":
        return "VERIFIED"
    if status == "MISMATCH":
        return "MISMATCH"
    return "PENDING"


def provenance_from_receipts(train_raw: Any, verify_raw: Any = None) -> Dict[str, Any]:
    train = _parse_json(train_raw)
    verify = _parse_json(verify_raw)
    dry_run = bool(train.get("dry_run") or verify.get("dry_run"))
    hardware = train.get("hardware_verified")
    if hardware is None:
        hardware = verify.get("hardware_verified")
    if dry_run:
        hardware = False
    independent = verify.get("independent_host")
    if independent is None:
        independent = train.get("independent_host")
    return {
        "backend": train.get("backend") or verify.get("backend"),
        "nosana_job_id": train.get("nosana_job_id"),
        "verify_nosana_job_id": verify.get("nosana_job_id"),
        "train_node_id": train.get("train_node_id") or train.get("node_id"),
        "verify_node_id": verify.get("node_id") or verify.get("verify_node_id") or train.get("verify_node_id"),
        "independent_host": independent,
        "hardware_verified": bool(hardware) if hardware is not None else False,
        "dry_run": dry_run,
        "definition_sha256": train.get("definition_sha256") or verify.get("definition_sha256"),
    }


def _entry_from_row(row: Mapping[str, Any], campaign: Mapping[str, Any]) -> Dict[str, Any]:
    status = row.get("status")
    if row.get("receipt_json") or row.get("verify_receipt_json"):
        provenance = provenance_from_receipts(row.get("receipt_json"), row.get("verify_receipt_json"))
    else:
        provenance = {
            "backend": row.get("backend"),
            "nosana_job_id": row.get("nosana_job_id"),
            "verify_nosana_job_id": row.get("verify_nosana_job_id"),
            "train_node_id": row.get("train_node_id"),
            "verify_node_id": row.get("verify_node_id"),
            "independent_host": row.get("independent_host"),
            "hardware_verified": bool(row.get("hardware_verified")),
            "dry_run": bool(row.get("dry_run")),
            "definition_sha256": row.get("definition_sha256"),
        }
    if provenance.get("dry_run"):
        provenance["hardware_verified"] = False
    metric = row.get("metric_value", row.get("val_bpb"))
    return {
        "submission_id": row.get("submission_id") or row.get("id"),
        "track": row.get("track") or campaign.get("track") or "autoresearch",
        "metric_value": metric,
        "metric_name": row.get("metric_name") or campaign.get("metric_name") or "val_bpb",
        "status": status,
        "verdict": row.get("verdict") or public_verdict(status),
        "worker_id": row.get("worker_id"),
        "verify_worker_id": row.get("verify_worker_id"),
        "diff_sha256": row.get("diff_sha256"),
        "verify_reason": row.get("verify_reason"),
        **provenance,
    }


def load_usage(path: Optional[str]) -> Optional[Dict[str, Any]]:
    if not path:
        return None
    try:
        with open(path, "r", encoding="utf-8") as handle:
            payload = json.load(handle)
    except FileNotFoundError as exc:
        raise NosanaError(f"usage report not found: {path}") from exc
    except json.JSONDecodeError as exc:
        raise NosanaError(f"usage report is not JSON: {exc}") from exc
    if not isinstance(payload, dict):
        raise NosanaError("usage report must be a JSON object")
    return payload


def load_from_sqlite(db_path: str, campaign_id: int) -> Dict[str, Any]:
    if not os.path.isfile(db_path):
        raise NosanaError(f"coordinator database not found: {db_path}")
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    try:
        campaign_row = conn.execute("SELECT * FROM campaigns WHERE id=?", (int(campaign_id),)).fetchone()
        if campaign_row is None:
            raise NosanaError(f"campaign {campaign_id} not found")
        campaign = {k: campaign_row[k] for k in campaign_row.keys()}
        track_config = campaign.get("track_config")
        if isinstance(track_config, str):
            campaign["track_config"] = _parse_json(track_config)
        cols = {r[1] for r in conn.execute("PRAGMA table_info(submissions)").fetchall()}
        if "verify_receipt_json" in cols:
            rows = conn.execute(
                "SELECT id AS submission_id, job_id, worker_id, val_bpb, diff_sha256, status, verify_reason, "
                "receipt_json, verify_receipt_json, verify_worker_id, verify_val_bpb "
                "FROM submissions WHERE campaign_id=? ORDER BY id ASC",
                (int(campaign_id),),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT id AS submission_id, job_id, worker_id, val_bpb, diff_sha256, status, verify_reason, "
                "receipt_json, NULL AS verify_receipt_json, verify_worker_id, verify_val_bpb "
                "FROM submissions WHERE campaign_id=? ORDER BY id ASC",
                (int(campaign_id),),
            ).fetchall()
        entries = [_entry_from_row({k: row[k] for k in row.keys()}, campaign) for row in rows]
    finally:
        conn.close()
    return {
        "campaign": campaign,
        "metric_name": campaign.get("metric_name") or "val_bpb",
        "metric_direction": campaign.get("metric_direction") or "minimize",
        "track": campaign.get("track") or "autoresearch",
        "entries": entries,
        "source": "sqlite",
    }


def load_from_http(
    coord_url: str,
    campaign_id: int,
    *,
    worker_token: Optional[str] = None,
    admin_token: Optional[str] = None,
) -> Dict[str, Any]:
    client = CoordinatorClient(coord_url, worker_token=worker_token, admin_token=admin_token)
    try:
        payload = client.export_campaign(campaign_id)
        source = "http-export"
    except NosanaError:
        payload = client.leaderboard(campaign_id)
        source = "http-leaderboard"
    campaign = payload.get("campaign") or {}
    entries = [_entry_from_row(row, campaign) for row in payload.get("entries") or []]
    return {
        "campaign": campaign,
        "metric_name": payload.get("metric_name") or campaign.get("metric_name") or "val_bpb",
        "metric_direction": payload.get("metric_direction") or campaign.get("metric_direction") or "minimize",
        "track": payload.get("track") or campaign.get("track") or "autoresearch",
        "sota_verified_metric_value": payload.get("sota_verified_metric_value"),
        "entries": entries,
        "source": source,
    }


def _sort_entries(entries: Iterable[Mapping[str, Any]], direction: str) -> List[Dict[str, Any]]:
    reverse = direction == "maximize"
    decorated = []
    for row in entries:
        try:
            metric = float(row.get("metric_value"))
        except (TypeError, ValueError):
            metric = None
        decorated.append((row, metric))
    verified = [item for item in decorated if item[0].get("verdict") == "VERIFIED"]
    rest = [item for item in decorated if item[0].get("verdict") != "VERIFIED"]

    def metric_sort(items, reverse_metric):
        present = [item for item in items if item[1] is not None]
        missing = [item for item in items if item[1] is None]
        present.sort(key=lambda item: (item[1], int(item[0].get("submission_id") or 0)), reverse=reverse_metric)
        missing.sort(key=lambda item: int(item[0].get("submission_id") or 0))
        return present + missing

    ordered = metric_sort(verified, reverse) + metric_sort(rest, reverse)
    return [dict(item[0]) for item in ordered]


def build_leaderboard(
    payload: Mapping[str, Any],
    *,
    usage: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    campaign = dict(payload.get("campaign") or {})
    direction = payload.get("metric_direction") or campaign.get("metric_direction") or "minimize"
    normalized = [_entry_from_row(row, campaign) for row in payload.get("entries") or []]
    entries = _sort_entries(normalized, direction)
    dry_run_count = sum(1 for row in entries if row.get("dry_run"))
    live_verified = [
        row for row in entries
        if row.get("verdict") == "VERIFIED" and not row.get("dry_run") and row.get("hardware_verified")
    ]
    usage_block = None
    if usage:
        usage_block = {
            "campaign_id": usage.get("campaign_id"),
            "jobs": usage.get("jobs"),
            "concurrent": usage.get("concurrent"),
            "estimated_spend": usage.get("estimated_spend"),
            "caps": usage.get("caps"),
            "posts": usage.get("posts") or [],
        }
    return {
        "schema": SCHEMA,
        "campaign": {
            "id": campaign.get("id"),
            "name": campaign.get("name"),
            "track": payload.get("track") or campaign.get("track"),
            "metric_name": payload.get("metric_name") or campaign.get("metric_name"),
            "metric_direction": direction,
        },
        "source": payload.get("source"),
        "sota_verified_metric_value": payload.get("sota_verified_metric_value"),
        "entry_count": len(entries),
        "dry_run_entries": dry_run_count,
        "live_hardware_verified_entries": len(live_verified),
        "dry_run": dry_run_count > 0 and len(live_verified) == 0,
        "usage": usage_block,
        "entries": entries,
        "notes": [
            "dry_run: true entries are simulated and are not GPU measurements.",
            "hardware_verified is true only for live receipts that recorded it.",
            "VERIFIED means independent VERIFY agreed within the campaign eps.",
        ],
    }


def _fmt(value: Any) -> str:
    if value is None:
        return "—"
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value)


def render_markdown(board: Mapping[str, Any]) -> str:
    campaign = board.get("campaign") or {}
    lines = [
        f"# Leaderboard: {_fmt(campaign.get('name'))}",
        "",
        f"- Campaign id: `{_fmt(campaign.get('id'))}`",
        f"- Track: `{_fmt(campaign.get('track'))}`",
        f"- Metric: `{_fmt(campaign.get('metric_name'))}` ({_fmt(campaign.get('metric_direction'))})",
        f"- Entries: {board.get('entry_count', 0)}",
        f"- Dry-run entries: {board.get('dry_run_entries', 0)}",
        f"- Live hardware-verified entries: {board.get('live_hardware_verified_entries', 0)}",
        "",
    ]
    if board.get("dry_run"):
        lines.extend([
            "> **dry_run: true** — every listed run is simulated. Do not quote these metrics as GPU results.",
            "",
        ])
    usage = board.get("usage")
    if usage:
        caps = usage.get("caps") or {}
        lines.extend([
            "## Campaign budget / usage",
            "",
            f"- Jobs posted: {_fmt(usage.get('jobs'))} / cap {_fmt(caps.get('max_jobs'))}",
            f"- Estimated spend: {_fmt(usage.get('estimated_spend'))} / cap {_fmt(caps.get('max_spend'))}",
            f"- Concurrent cap: {_fmt(caps.get('max_concurrent'))}",
            "",
        ])
    lines.extend([
        "## Entries",
        "",
        "| submission_id | track | metric_value | verdict | hardware_verified | backend | nosana_job_id | train_node_id | verify_node_id | independent_host | dry_run |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ])
    for row in board.get("entries") or []:
        lines.append(
            "| {submission_id} | {track} | {metric_value} | {verdict} | {hardware_verified} | {backend} | {nosana_job_id} | {train_node_id} | {verify_node_id} | {independent_host} | {dry_run} |".format(
                submission_id=_fmt(row.get("submission_id")),
                track=_fmt(row.get("track")),
                metric_value=_fmt(row.get("metric_value")),
                verdict=_fmt(row.get("verdict")),
                hardware_verified=_fmt(row.get("hardware_verified")),
                backend=_fmt(row.get("backend")),
                nosana_job_id=_fmt(row.get("nosana_job_id")),
                train_node_id=_fmt(row.get("train_node_id")),
                verify_node_id=_fmt(row.get("verify_node_id")),
                independent_host=_fmt(row.get("independent_host")),
                dry_run=_fmt(row.get("dry_run")),
            )
        )
    lines.extend(["", "## Notes", ""])
    for note in board.get("notes") or []:
        lines.append(f"- {note}")
    lines.append("")
    return "\n".join(lines)


def render_html(board: Mapping[str, Any]) -> str:
    campaign = board.get("campaign") or {}
    esc = html.escape

    def cell(value: Any) -> str:
        return esc(_fmt(value))

    banner = ""
    if board.get("dry_run") or int(board.get("dry_run_entries") or 0) > 0:
        banner = (
            '<p class="banner">dry_run: true — simulated entries are labelled and are '
            "not hardware-verified GPU measurements.</p>"
        )
    usage_html = ""
    usage = board.get("usage")
    if usage:
        caps = usage.get("caps") or {}
        usage_html = (
            "<section><h2>Campaign budget / usage</h2><ul>"
            f"<li>Jobs posted: {cell(usage.get('jobs'))} / cap {cell(caps.get('max_jobs'))}</li>"
            f"<li>Estimated spend: {cell(usage.get('estimated_spend'))} / cap {cell(caps.get('max_spend'))}</li>"
            f"<li>Concurrent cap: {cell(caps.get('max_concurrent'))}</li>"
            "</ul></section>"
        )
    rows = []
    for row in board.get("entries") or []:
        klass = "dry" if row.get("dry_run") else "live"
        rows.append(
            "<tr class=\"{klass}\">"
            "<td>{submission_id}</td><td>{track}</td><td>{metric_value}</td>"
            "<td>{verdict}</td><td>{hardware_verified}</td><td>{backend}</td>"
            "<td>{nosana_job_id}</td><td>{train_node_id}</td><td>{verify_node_id}</td>"
            "<td>{independent_host}</td><td>{dry_run}</td>"
            "</tr>".format(
                klass=klass,
                submission_id=cell(row.get("submission_id")),
                track=cell(row.get("track")),
                metric_value=cell(row.get("metric_value")),
                verdict=cell(row.get("verdict")),
                hardware_verified=cell(row.get("hardware_verified")),
                backend=cell(row.get("backend")),
                nosana_job_id=cell(row.get("nosana_job_id")),
                train_node_id=cell(row.get("train_node_id")),
                verify_node_id=cell(row.get("verify_node_id")),
                independent_host=cell(row.get("independent_host")),
                dry_run=cell(row.get("dry_run")),
            )
        )
    notes = "".join(f"<li>{esc(str(note))}</li>" for note in board.get("notes") or [])
    title = esc(f"Leaderboard: {_fmt(campaign.get('name'))}")
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>{title}</title>
  <style>
    body {{ font-family: sans-serif; margin: 2rem; color: #1b1b1b; background: #fafafa; }}
    h1, h2 {{ margin-bottom: 0.4rem; }}
    .banner {{ background: #fff3cd; border: 1px solid #e0c36a; padding: 0.75rem 1rem; }}
    table {{ border-collapse: collapse; width: 100%; background: #fff; }}
    th, td {{ border: 1px solid #ccc; padding: 0.4rem 0.55rem; text-align: left; font-size: 0.92rem; }}
    th {{ background: #f0f0f0; }}
    tr.dry {{ background: #fff8e8; }}
    tr.live {{ background: #eef8ee; }}
    .meta {{ color: #333; }}
  </style>
</head>
<body>
  <h1>{title}</h1>
  {banner}
  <p class="meta">Campaign id {cell(campaign.get('id'))} · track {cell(campaign.get('track'))} ·
     metric {cell(campaign.get('metric_name'))} ({cell(campaign.get('metric_direction'))})</p>
  <p class="meta">Entries {cell(board.get('entry_count'))} · dry-run {cell(board.get('dry_run_entries'))} ·
     live hardware-verified {cell(board.get('live_hardware_verified_entries'))}</p>
  {usage_html}
  <section>
    <h2>Entries</h2>
    <table>
      <thead>
        <tr>
          <th>submission_id</th><th>track</th><th>metric_value</th><th>verdict</th>
          <th>hardware_verified</th><th>backend</th><th>nosana_job_id</th>
          <th>train_node_id</th><th>verify_node_id</th><th>independent_host</th><th>dry_run</th>
        </tr>
      </thead>
      <tbody>
        {''.join(rows)}
      </tbody>
    </table>
  </section>
  <section>
    <h2>Notes</h2>
    <ul>{notes}</ul>
  </section>
</body>
</html>
"""


def write_outputs(board: Mapping[str, Any], out_dir: str) -> Dict[str, str]:
    os.makedirs(out_dir, exist_ok=True)
    paths = {
        "json": os.path.join(out_dir, "leaderboard.json"),
        "markdown": os.path.join(out_dir, "leaderboard.md"),
        "html": os.path.join(out_dir, "leaderboard.html"),
    }
    with open(paths["json"], "w", encoding="utf-8") as handle:
        json.dump(board, handle, indent=2, sort_keys=True)
        handle.write("\n")
    with open(paths["markdown"], "w", encoding="utf-8") as handle:
        handle.write(render_markdown(board))
    with open(paths["html"], "w", encoding="utf-8") as handle:
        handle.write(render_html(board))
    return paths


def export_leaderboard(
    *,
    campaign_id: int,
    db_path: Optional[str] = None,
    coord_url: Optional[str] = None,
    usage_path: Optional[str] = None,
    out_dir: str = ".",
    worker_token: Optional[str] = None,
    admin_token: Optional[str] = None,
) -> Dict[str, Any]:
    if db_path:
        payload = load_from_sqlite(db_path, campaign_id)
    elif coord_url:
        payload = load_from_http(
            coord_url,
            campaign_id,
            worker_token=worker_token,
            admin_token=admin_token,
        )
    else:
        raise NosanaError("leaderboard export requires --db or --coord-url")
    usage = load_usage(usage_path)
    board = build_leaderboard(payload, usage=usage)
    paths = write_outputs(board, out_dir)
    return {"leaderboard": board, "paths": paths}
