"""Multi-node federated router mesh and loop-safe wallet-to-wallet invocation.

Peer descriptors are EIP-191 signed by `router_address`. Outbound HTTP is
confined to `http`/`https` URLs with a non-empty hostname. Loopback and
private addresses are rejected unless test mode explicitly allows them.
"""
from __future__ import annotations

import ipaddress
import json
import logging
import os
import re
import socket
import threading
import time
import urllib.error
import urllib.request
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple
from urllib.parse import urlparse

from ethsig import (
    SignatureError,
    addresses_equal,
    parse_enrollment_address,
    private_key_to_address,
    recover_personal_signer,
    sign_personal_message,
)

LOG = logging.getLogger("scdo.coordinator")
DEFAULT_GOSSIP_INTERVAL_SEC = 45.0

FEDERATION_SCHEMA = """
CREATE TABLE IF NOT EXISTS federation_peers (
  router_id TEXT PRIMARY KEY,
  base_url TEXT NOT NULL,
  router_address TEXT NOT NULL,
  models_json TEXT NOT NULL,
  price_per_1k_wei TEXT NOT NULL,
  online_workers INTEGER NOT NULL DEFAULT 0,
  avg_latency_ms INTEGER NOT NULL DEFAULT 0,
  last_seen_at REAL NOT NULL,
  status TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_federation_peers_status ON federation_peers(status, last_seen_at);
"""

HARD_MAX_HOPS = 5
DEFAULT_MAX_HOPS = 3
PEER_STALE_SEC = 120.0
FORWARD_TIMEOUT_SEC = 30.0
INVOKE_WAIT_SEC = 20.0
_ROUTER_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,63}$")
_MODEL_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}$")
LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})


class FederationError(Exception):
    def __init__(self, code: int, msg: str):
        super().__init__(msg)
        self.code = code
        self.msg = msg


def parse_router_id(raw: Any) -> str:
    if not isinstance(raw, str) or not raw.strip():
        raise FederationError(400, "router_id must be a non-empty string")
    value = raw.strip()
    if not _ROUTER_ID_RE.match(value):
        raise FederationError(400, "router_id contains invalid characters")
    return value


def parse_model_id(raw: Any) -> str:
    if not isinstance(raw, str) or not raw.strip():
        raise FederationError(400, "model_id must be a non-empty string")
    value = raw.strip()
    if not _MODEL_RE.match(value):
        raise FederationError(400, "model_id contains invalid characters")
    return value


def _env_flag(name: str) -> bool:
    return (os.environ.get(name) or "").strip().lower() in ("1", "true", "yes")


def allow_loopback_peers() -> bool:
    return _env_flag("COORD_FEDERATION_ALLOW_LOOPBACK") or _env_flag("COORD_TEST_MODE")


def _hostname_is_blocked(hostname: str, *, allow_loopback: bool) -> bool:
    host = hostname.strip().lower().rstrip(".")
    if not host:
        return True
    if host in LOOPBACK_HOSTS or host.endswith(".localhost"):
        return not allow_loopback
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        ip = None
    if ip is not None:
        if ip.is_loopback or ip.is_private or ip.is_link_local or ip.is_multicast or ip.is_reserved:
            return not allow_loopback
        return False
    if allow_loopback:
        return False
    try:
        infos = socket.getaddrinfo(host, None)
    except socket.gaierror:
        return True
    for info in infos:
        addr = info[4][0]
        try:
            resolved = ipaddress.ip_address(addr)
        except ValueError:
            return True
        if (
            resolved.is_loopback
            or resolved.is_private
            or resolved.is_link_local
            or resolved.is_multicast
            or resolved.is_reserved
        ):
            return True
    return False


def validate_peer_url(raw: Any, *, allow_loopback: Optional[bool] = None) -> str:
    if not isinstance(raw, str) or not raw.strip():
        raise FederationError(400, "base_url must be a non-empty http(s) URL")
    text = raw.strip().rstrip("/")
    parsed = urlparse(text)
    if parsed.scheme not in ("http", "https"):
        raise FederationError(400, "base_url must use http or https")
    hostname = parsed.hostname or ""
    if not hostname:
        raise FederationError(400, "base_url must include a hostname")
    if parsed.username or parsed.password:
        raise FederationError(400, "base_url must not include credentials")
    allowed = allow_loopback_peers() if allow_loopback is None else bool(allow_loopback)
    if _hostname_is_blocked(hostname, allow_loopback=allowed):
        raise FederationError(400, "base_url hostname is not allowed")
    if parsed.path not in ("", "/"):
        raise FederationError(400, "base_url must not include a path")
    return text


def safe_urlopen(request: urllib.request.Request, timeout: float):
    parsed = urlparse(request.full_url)
    if parsed.scheme not in ("http", "https"):
        raise FederationError(400, "only http/https URLs are allowed")
    if not parsed.hostname:
        raise FederationError(400, "URL must include a hostname")
    return urllib.request.urlopen(request, timeout=timeout)  # nosec B310


def canonical_peer_message(descriptor: Mapping[str, Any], *, kind: str) -> str:
    models = descriptor.get("models") or []
    if not isinstance(models, list):
        raise FederationError(400, "models must be an array")
    models_json = json.dumps(models, separators=(",", ":"), ensure_ascii=True)
    return (
        f"SCDO Federation {kind}\n"
        f"Router ID: {descriptor['router_id']}\n"
        f"Base URL: {descriptor['base_url']}\n"
        f"Router Address: {descriptor['router_address']}\n"
        f"Models: {models_json}\n"
        f"Price Per 1k Wei: {int(descriptor['price_per_1k_wei'])}\n"
        f"Online Workers: {int(descriptor['online_workers'])}\n"
        f"Avg Latency Ms: {int(descriptor['avg_latency_ms'])}\n"
        f"Timestamp: {int(descriptor['timestamp'])}"
    )


def _parse_int(raw: Any, field: str, *, minimum: int = 0) -> int:
    if isinstance(raw, bool) or raw is None:
        raise FederationError(400, f"{field} must be an integer")
    if isinstance(raw, int):
        value = raw
    elif isinstance(raw, str) and raw.strip().lstrip("-").isdigit():
        value = int(raw.strip())
    else:
        raise FederationError(400, f"{field} must be an integer")
    if value < minimum:
        raise FederationError(400, f"{field} must be >= {minimum}")
    return value


def parse_peer_descriptor(body: Mapping[str, Any], *, allow_loopback: Optional[bool] = None) -> Dict[str, Any]:
    router_id = parse_router_id(body.get("router_id"))
    base_url = validate_peer_url(body.get("base_url"), allow_loopback=allow_loopback)
    try:
        router_address = parse_enrollment_address(body.get("router_address"))
    except SignatureError as exc:
        raise FederationError(400, "router_address must be a 0x-prefixed 20-byte hex address") from exc
    models_raw = body.get("models") or []
    if not isinstance(models_raw, list) or not all(isinstance(item, str) and item.strip() for item in models_raw):
        raise FederationError(400, "models must be an array of non-empty strings")
    models = [parse_model_id(item) for item in models_raw]
    price = _parse_int(body.get("price_per_1k_wei", 0), "price_per_1k_wei")
    workers = _parse_int(body.get("online_workers", 0), "online_workers")
    latency = _parse_int(body.get("avg_latency_ms", 0), "avg_latency_ms")
    timestamp = _parse_int(body.get("timestamp"), "timestamp", minimum=1)
    signature = body.get("signature")
    if not isinstance(signature, str) or not signature.strip():
        raise FederationError(400, "signature is required")
    return {
        "router_id": router_id,
        "base_url": base_url,
        "router_address": router_address,
        "models": models,
        "price_per_1k_wei": price,
        "online_workers": workers,
        "avg_latency_ms": latency,
        "timestamp": timestamp,
        "signature": signature.strip(),
    }


def verify_peer_signature(descriptor: Mapping[str, Any], *, kind: str) -> None:
    now = int(time.time())
    if abs(now - int(descriptor["timestamp"])) > 300:
        raise FederationError(401, "peer signature timestamp is stale")
    message = canonical_peer_message(descriptor, kind=kind)
    try:
        recovered = recover_personal_signer(message, descriptor["signature"])
    except SignatureError as exc:
        raise FederationError(401, "invalid peer signature") from exc
    if not addresses_equal(recovered, descriptor["router_address"]):
        raise FederationError(401, "peer signature does not match router_address")


def peer_public(row: Mapping[str, Any]) -> Dict[str, Any]:
    try:
        models = json.loads(row["models_json"] or "[]")
    except json.JSONDecodeError:
        models = []
    return {
        "router_id": row["router_id"],
        "base_url": row["base_url"],
        "router_address": row["router_address"],
        "models": models,
        "price_per_1k_wei": int(row["price_per_1k_wei"]),
        "online_workers": int(row["online_workers"]),
        "avg_latency_ms": int(row["avg_latency_ms"]),
        "last_seen_at": float(row["last_seen_at"]),
        "status": row["status"],
    }


class FederationEngine:
    def __init__(
        self,
        store,
        *,
        router_id: Optional[str] = None,
        router_address: Optional[str] = None,
        allow_loopback: Optional[bool] = None,
        http_post: Optional[Callable[..., Tuple[int, Dict[str, Any]]]] = None,
    ):
        self.store = store
        self.router_id = parse_router_id(
            router_id or os.environ.get("COORD_ROUTER_ID") or "local-router"
        )
        addr = (router_address or os.environ.get("COORD_ROUTER_ADDRESS") or "").strip()
        self.router_address = addr.lower() if addr else ""
        self.allow_loopback = allow_loopback
        self.http_post = http_post or self._http_post

    def _http_post(
        self,
        url: str,
        body: Mapping[str, Any],
        *,
        token: Optional[str] = None,
        timeout: float = FORWARD_TIMEOUT_SEC,
    ) -> Tuple[int, Dict[str, Any]]:
        parsed = urlparse(url)
        if parsed.scheme not in ("http", "https") or not parsed.hostname:
            raise FederationError(400, "forward URL must be http or https with a hostname")
        payload = json.dumps(body).encode("utf-8")
        headers = {"Accept": "application/json", "Content-Type": "application/json"}
        if token:
            headers["Authorization"] = "Bearer " + token
        request = urllib.request.Request(url, data=payload, method="POST", headers=headers)
        try:
            with safe_urlopen(request, timeout=timeout) as response:
                raw = response.read()
                decoded = json.loads(raw.decode("utf-8") or "{}") if raw else {}
                if not isinstance(decoded, dict):
                    decoded = {"result": decoded}
                return int(response.status), decoded
        except urllib.error.HTTPError as err:
            raw = err.read()
            try:
                decoded = json.loads(raw.decode("utf-8") or "{}")
            except json.JSONDecodeError:
                decoded = {"error": raw.decode("utf-8", "replace")}
            if not isinstance(decoded, dict):
                decoded = {"error": str(decoded)}
            return int(err.code), decoded
        except (urllib.error.URLError, TimeoutError, socket.timeout, OSError) as exc:
            raise FederationError(504, f"peer request failed: {exc}") from exc

    def _upsert_peer(self, descriptor: Mapping[str, Any], *, status: str) -> Dict[str, Any]:
        now = time.time()
        with self.store.lock:
            self.store.db.execute(
                "INSERT INTO federation_peers("
                "router_id,base_url,router_address,models_json,price_per_1k_wei,"
                "online_workers,avg_latency_ms,last_seen_at,status"
                ") VALUES(?,?,?,?,?,?,?,?,?) "
                "ON CONFLICT(router_id) DO UPDATE SET "
                "base_url=excluded.base_url, router_address=excluded.router_address, "
                "models_json=excluded.models_json, price_per_1k_wei=excluded.price_per_1k_wei, "
                "online_workers=excluded.online_workers, avg_latency_ms=excluded.avg_latency_ms, "
                "last_seen_at=excluded.last_seen_at, status=excluded.status",
                (
                    descriptor["router_id"],
                    descriptor["base_url"],
                    descriptor["router_address"],
                    json.dumps(descriptor["models"], separators=(",", ":")),
                    str(int(descriptor["price_per_1k_wei"])),
                    int(descriptor["online_workers"]),
                    int(descriptor["avg_latency_ms"]),
                    now,
                    status,
                ),
            )
            self.store.db.commit()
            row = self.store.db.execute(
                "SELECT * FROM federation_peers WHERE router_id=?",
                (descriptor["router_id"],),
            ).fetchone()
        return peer_public(row)

    def register_peer(self, body: Mapping[str, Any]) -> Dict[str, Any]:
        descriptor = parse_peer_descriptor(body, allow_loopback=self.allow_loopback)
        if descriptor["router_id"] == self.router_id:
            raise FederationError(400, "cannot register this router as its own peer")
        verify_peer_signature(descriptor, kind="Register")
        return {"accepted": True, "peer": self._upsert_peer(descriptor, status="healthy")}

    def gossip(self, body: Mapping[str, Any]) -> Dict[str, Any]:
        descriptor = parse_peer_descriptor(body, allow_loopback=self.allow_loopback)
        verify_peer_signature(descriptor, kind="Gossip")
        status = "healthy" if int(descriptor["online_workers"]) >= 0 else "unhealthy"
        if body.get("status") in ("healthy", "unhealthy", "offline"):
            status = str(body.get("status"))
        return {"accepted": True, "peer": self._upsert_peer(descriptor, status=status)}

    def list_peers(self) -> Dict[str, Any]:
        now = time.time()
        with self.store.lock:
            rows = self.store.db.execute(
                "SELECT * FROM federation_peers ORDER BY router_id"
            ).fetchall()
        peers = []
        for row in rows:
            item = peer_public(row)
            stale = (now - float(item["last_seen_at"])) > PEER_STALE_SEC
            if item["status"] == "healthy" and not stale:
                peers.append(item)
        return {"router_id": self.router_id, "peers": peers}

    def healthy_peers_for_model(
        self, model_id: str, visited: Sequence[str]
    ) -> List[Dict[str, Any]]:
        blocked = set(visited)
        blocked.add(self.router_id)
        peers = [
            peer
            for peer in self.list_peers()["peers"]
            if peer["router_id"] not in blocked and model_id in peer["models"]
        ]
        peers.sort(key=lambda item: (item["price_per_1k_wei"], item["avg_latency_ms"], item["router_id"]))
        return peers

    def local_capability(self) -> Dict[str, Any]:
        models = set()
        workers = 0
        with self.store.lock:
            rows = self.store.db.execute(
                "SELECT * FROM inference_devices WHERE disabled=0 AND state IN "
                "('READY_INFERENCE','IDLE_MINING','BUSY_INFERENCE')"
            ).fetchall()
        now = time.time()
        for row in rows:
            heartbeat = row["last_heartbeat_at"]
            if heartbeat is not None and (now - float(heartbeat)) > 60:
                continue
            workers += 1
            try:
                advertised = json.loads(row["whitelisted_models"] or "[]")
            except json.JSONDecodeError:
                advertised = []
            for model in advertised:
                models.add(str(model))
        return {"models": sorted(models), "online_workers": workers}

    def has_local_model(self, model_id: str) -> bool:
        return model_id in self.local_capability()["models"]

    def dashboard_peers(self) -> List[Dict[str, Any]]:
        now = time.time()
        with self.store.lock:
            rows = self.store.db.execute(
                "SELECT * FROM federation_peers ORDER BY router_id"
            ).fetchall()
        peers = []
        for row in rows:
            item = peer_public(row)
            stale = (now - float(item["last_seen_at"])) > PEER_STALE_SEC
            if stale and item["status"] == "healthy":
                item["status"] = "offline"
            peers.append(item)
        return peers


def parse_invoke_request(body: Mapping[str, Any]) -> Dict[str, Any]:
    model_id = parse_model_id(body.get("model_id"))
    payload = body.get("openai_payload")
    if payload is None and isinstance(body.get("messages"), list):
        payload = {"messages": body.get("messages")}
    if not isinstance(payload, dict):
        raise FederationError(400, "openai_payload must be a JSON object")
    lora_id = body.get("lora_id")
    if lora_id not in (None, "") and not isinstance(lora_id, str):
        raise FederationError(400, "lora_id must be a string or null")
    if lora_id == "":
        lora_id = None
    max_tokens = body.get("max_tokens", 256)
    if isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or max_tokens <= 0:
        raise FederationError(400, "max_tokens must be a positive integer")
    trace_id = body.get("trace_id")
    if not isinstance(trace_id, str) or not trace_id.strip():
        raise FederationError(400, "trace_id is required")
    hop_count = body.get("hop_count", 0)
    max_hops = body.get("max_hops", DEFAULT_MAX_HOPS)
    if isinstance(hop_count, bool) or not isinstance(hop_count, int) or hop_count < 0:
        raise FederationError(400, "hop_count must be a non-negative integer")
    if isinstance(max_hops, bool) or not isinstance(max_hops, int) or max_hops <= 0:
        raise FederationError(400, "max_hops must be a positive integer")
    visited = body.get("visited_routers") or []
    if not isinstance(visited, list) or not all(isinstance(item, str) for item in visited):
        raise FederationError(400, "visited_routers must be an array of strings")
    budget = body.get("budget_cap_wei", 0)
    if isinstance(budget, bool) or not isinstance(budget, int) or budget < 0:
        raise FederationError(400, "budget_cap_wei must be a non-negative integer")
    voucher = body.get("voucher")
    if voucher is not None and not isinstance(voucher, dict):
        raise FederationError(400, "voucher must be an object or null")
    return {
        "model_id": model_id,
        "lora_id": lora_id,
        "openai_payload": payload,
        "max_tokens": max_tokens,
        "trace_id": trace_id.strip(),
        "hop_count": hop_count,
        "max_hops": max_hops,
        "visited_routers": [item.strip() for item in visited if item.strip()],
        "budget_cap_wei": budget,
        "voucher": voucher,
    }


def enforce_loop_limits(request: Mapping[str, Any], router_id: str) -> None:
    limit = min(int(request["max_hops"]), HARD_MAX_HOPS)
    if int(request["hop_count"]) >= limit:
        raise FederationError(400, "hop_count exceeds max_hops")
    if router_id in request["visited_routers"]:
        raise FederationError(400, "routing loop detected")


def parse_bootstrap_peers(raw: Optional[str] = None) -> List[str]:
    text = raw if raw is not None else (os.environ.get("COORD_FEDERATION_BOOTSTRAP_PEERS") or "")
    peers = []
    for part in text.split(","):
        item = part.strip()
        if not item:
            continue
        peers.append(validate_peer_url(item))
    return peers


def gossip_interval_sec() -> float:
    raw = (os.environ.get("COORD_FEDERATION_GOSSIP_INTERVAL_SEC") or "").strip()
    if not raw:
        return DEFAULT_GOSSIP_INTERVAL_SEC
    try:
        return max(5.0, float(raw))
    except ValueError:
        return DEFAULT_GOSSIP_INTERVAL_SEC


def load_router_key_file(path: Optional[str] = None) -> bytes:
    key_path = (path or os.environ.get("COORD_ROUTER_KEY_FILE") or "").strip()
    if not key_path:
        raise FederationError(400, "COORD_ROUTER_KEY_FILE is required for federation bootstrap")
    try:
        with open(key_path, encoding="utf-8") as handle:
            raw = handle.read().strip()
    except OSError as exc:
        raise FederationError(400, "cannot read COORD_ROUTER_KEY_FILE") from exc
    if raw.startswith("{"):
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise FederationError(400, "COORD_ROUTER_KEY_FILE JSON is invalid") from exc
        raw = str(parsed.get("private_key") or parsed.get("privateKey") or "").strip()
    if raw.startswith("0x") or raw.startswith("0X"):
        raw = raw[2:]
    if len(raw) != 64 or any(ch not in "0123456789abcdefABCDEF" for ch in raw):
        raise FederationError(400, "COORD_ROUTER_KEY_FILE must contain a 32-byte hex private key")
    return bytes.fromhex(raw)


def local_router_descriptor(
    store,
    *,
    kind: str,
    private_key: bytes,
    public_url: Optional[str] = None,
) -> Dict[str, Any]:
    base_url = validate_peer_url(
        public_url or os.environ.get("COORD_ROUTER_PUBLIC_URL") or ""
    )
    address = private_key_to_address(private_key)
    configured = (store.federation.router_address or "").strip().lower()
    if configured and configured != address:
        raise FederationError(400, "COORD_ROUTER_ADDRESS does not match COORD_ROUTER_KEY_FILE")
    store.federation.router_address = address
    capability = store.federation.local_capability()
    price_raw = (os.environ.get("COORD_PRICE_PER_1K_WEI") or "0").strip() or "0"
    try:
        price = int(price_raw)
    except ValueError:
        price = 0
    body = {
        "router_id": store.federation.router_id,
        "base_url": base_url,
        "router_address": address,
        "models": capability["models"],
        "price_per_1k_wei": price,
        "online_workers": capability["online_workers"],
        "avg_latency_ms": 0,
        "timestamp": int(time.time()),
    }
    body["signature"] = sign_personal_message(
        private_key, canonical_peer_message(body, kind=kind)
    )
    return body


def announce_to_bootstrap_peers(
    store,
    *,
    peers: Optional[Sequence[str]] = None,
    private_key: Optional[bytes] = None,
    public_url: Optional[str] = None,
    kind: str = "Register",
    http_post: Optional[Callable[..., Tuple[int, Dict[str, Any]]]] = None,
) -> List[Dict[str, Any]]:
    """Sign a federation descriptor and POST it to each bootstrap peer."""
    targets = list(peers) if peers is not None else parse_bootstrap_peers()
    key = private_key if private_key is not None else load_router_key_file()
    descriptor = local_router_descriptor(
        store, kind=kind, private_key=key, public_url=public_url
    )
    poster = http_post or store.federation.http_post
    path = "/api/v1/federation/peers/register" if kind == "Register" else "/api/v1/federation/gossip"
    results = []
    for peer in targets:
        url = validate_peer_url(peer).rstrip("/") + path
        try:
            status, payload = poster(url, descriptor, timeout=FORWARD_TIMEOUT_SEC)
            results.append({"peer": peer, "ok": 200 <= int(status) < 300, "status": int(status), "body": payload})
        except FederationError as exc:
            results.append({"peer": peer, "ok": False, "status": exc.code, "body": {"error": exc.msg}})
    return results


def start_federation_bootstrap(store, stop_event: Optional[threading.Event] = None) -> Optional[threading.Thread]:
    try:
        peers = parse_bootstrap_peers()
    except FederationError as exc:
        LOG.warning("federation bootstrap peers are invalid: %s", exc.msg)
        return None
    if not peers:
        return None
    public_url = (os.environ.get("COORD_ROUTER_PUBLIC_URL") or "").strip()
    if not public_url:
        LOG.warning("COORD_ROUTER_PUBLIC_URL is required when bootstrap peers are configured")
        return None
    try:
        key = load_router_key_file()
        validate_peer_url(public_url)
    except FederationError as exc:
        LOG.warning("federation bootstrap is disabled: %s", exc.msg)
        return None
    halt = stop_event or threading.Event()

    def _loop() -> None:
        first = True
        while not halt.is_set():
            kind = "Register" if first else "Gossip"
            try:
                announce_to_bootstrap_peers(
                    store, peers=peers, private_key=key, public_url=public_url, kind=kind
                )
            except Exception:
                LOG.exception("federation bootstrap announce failed")
            first = False
            halt.wait(gossip_interval_sec())

    thread = threading.Thread(target=_loop, name="federation-bootstrap", daemon=True)
    thread.start()
    store.federation_bootstrap_stop = halt
    store.federation_bootstrap_thread = thread
    return thread
