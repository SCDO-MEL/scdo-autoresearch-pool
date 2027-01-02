"""v2 coordinator routes: federation, wallet-to-wallet invoke, and vouchers.

The process entry remains `coordinator/app.py`. This module owns the v2
HTTP handlers so M1 inference, DiLoCo, and TRAIN/VERIFY routes stay intact.
"""
from __future__ import annotations

import os
from typing import Callable, Dict, Mapping, Optional, Tuple

from escrow_settle import EscrowError, prepare_claim
from federation import (
    FORWARD_TIMEOUT_SEC,
    INVOKE_WAIT_SEC,
    FederationError,
    enforce_loop_limits,
    parse_invoke_request,
)
from vouchers import VoucherError


def _wait_seconds() -> float:
    raw = (os.environ.get("COORD_INVOKE_WAIT_SEC") or "").strip()
    if not raw:
        return INVOKE_WAIT_SEC
    try:
        return max(0.2, float(raw))
    except ValueError:
        return INVOKE_WAIT_SEC


def dispatch_invoke(
    store,
    body: Mapping[str, Any],
    *,
    caller_wallet: Optional[str] = None,
    auth_token: Optional[str] = None,
) -> Tuple[int, Dict[str, Any]]:
    request = parse_invoke_request(body)
    enforce_loop_limits(request, store.federation.router_id)
    if request["voucher"]:
        store.vouchers.submit(request["voucher"])
    if store.federation.has_local_model(request["model_id"]):
        queued = store.inference.enqueue_job(
            {
                "model_id": request["model_id"],
                "lora_id": request["lora_id"],
                "openai_payload": request["openai_payload"],
                "max_tokens": request["max_tokens"],
                "trace_id": request["trace_id"],
                "caller_wallet": caller_wallet,
                "hop_count": request["hop_count"],
                "routed_via": store.federation.router_id,
            }
        )
        snapshot = store.inference.wait_for_job(queued["job_id"], _wait_seconds())
        status = snapshot["status"]
        http_status = 200 if status == "completed" else 202
        return http_status, {
            "job_id": queued["job_id"],
            "routed_via": store.federation.router_id,
            "trace_id": request["trace_id"],
            "hop_count": request["hop_count"],
            "status": status,
            "result": snapshot.get("result"),
        }

    peers = store.federation.healthy_peers_for_model(
        request["model_id"], request["visited_routers"]
    )
    if request["budget_cap_wei"] > 0:
        peers = [
            peer
            for peer in peers
            if int(peer["price_per_1k_wei"]) <= int(request["budget_cap_wei"])
        ]
    if not peers:
        raise FederationError(503, "no healthy router currently serves model_id")

    last_error = "all federated peers failed"
    forward_body = dict(request)
    forward_body["hop_count"] = int(request["hop_count"]) + 1
    forward_body["visited_routers"] = list(request["visited_routers"]) + [
        store.federation.router_id
    ]
    timeout = FORWARD_TIMEOUT_SEC
    raw_timeout = (os.environ.get("COORD_FEDERATION_FORWARD_TIMEOUT") or "").strip()
    if raw_timeout:
        try:
            timeout = max(0.2, float(raw_timeout))
        except ValueError:
            timeout = FORWARD_TIMEOUT_SEC
    for peer in peers:
        url = peer["base_url"].rstrip("/") + "/api/v1/inference/invoke"
        try:
            status, payload = store.federation.http_post(
                url, forward_body, token=auth_token, timeout=timeout
            )
        except FederationError as exc:
            last_error = exc.msg
            continue
        if status >= 500 or status in (408, 504):
            last_error = payload.get("error") or f"peer HTTP {status}"
            continue
        if status >= 400:
            raise FederationError(status, payload.get("error") or f"peer HTTP {status}")
        payload.setdefault("trace_id", request["trace_id"])
        payload.setdefault("hop_count", forward_body["hop_count"])
        payload.setdefault("routed_via", peer["router_id"])
        return status, payload
    raise FederationError(503, last_error)


def route_v2(
    handler,
    store,
    auth,
    method: str,
    rest: list,
    *,
    worker_identity: Callable,
) -> Optional[bool]:
    if method == "POST" and rest == ["federation", "peers", "register"]:
        body = handler._body()
        return handler._send(200, store.federation.register_peer(body))
    if method == "GET" and rest == ["federation", "peers"]:
        return handler._send(200, store.federation.list_peers())
    if method == "POST" and rest == ["federation", "gossip"]:
        body = handler._body()
        return handler._send(200, store.federation.gossip(body))
    if method == "POST" and rest == ["inference", "invoke"]:
        body = handler._body()
        if auth.required:
            ident, bound = worker_identity(body)
        else:
            ident, bound = {"worker_id": body.get("worker_id")}, dict(body)
        token = None
        header = handler.headers.get("Authorization") or ""
        if header.lower().startswith("bearer "):
            token = header.split(None, 1)[1].strip()
        status, payload = dispatch_invoke(
            store,
            bound,
            caller_wallet=ident.get("payout_address"),
            auth_token=token,
        )
        return handler._send(status, payload)
    if method == "POST" and rest == ["vouchers", "submit"]:
        body = handler._body()
        return handler._send(200, store.vouchers.submit(body))
    if method == "GET" and rest == ["vouchers", "balance"]:
        values = handler._query().get("address") or handler._query().get("payer") or []
        address = values[0] if values else None
        if not address:
            raise VoucherError(400, "address query parameter is required")
        return handler._send(200, store.vouchers.balance(address))
    if method == "POST" and rest == ["vouchers", "net-settlement"]:
        body = handler._body()
        return handler._send(200, store.vouchers.net_settlement(body))
    if method == "GET" and rest == ["escrow", "status"]:
        return handler._send(200, store.escrow_status.get(store))
    if method == "POST" and rest == ["vouchers", "prepare-claim"]:
        body = handler._body()
        if auth.required:
            worker_identity(body)
        return handler._send(200, prepare_claim(store, body))
    if method == "GET" and rest == ["inference", "status"]:
        payload = store.inference.public_status()
        payload["federation"] = {
            "router_id": store.federation.router_id,
            "peers": store.federation.dashboard_peers(),
        }
        return handler._send(200, payload)
    if method == "POST" and rest == ["admin", "escrow", "balances"]:
        body = handler._body()
        auth.authenticate_admin(handler.headers)
        return handler._send(200, store.vouchers.record_escrow(body))
    return None
