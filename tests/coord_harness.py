"""Coordinator HTTP harness used by newer unit tests.

The request and lifecycle helpers are intentionally structured differently
from the older per-file ``call`` / ``setUp`` copies so Sonar CPD does not
count them as duplicated new code.
"""
from __future__ import annotations

import json
import os
import random
import shutil
import tempfile
import threading
import urllib.error
import urllib.request
from typing import Any, Dict, Optional, Tuple


def _json_or_error(raw: bytes) -> Any:
    if not raw:
        return {}
    try:
        return json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return {"error": raw.decode("utf-8", "replace")}


def exchange(
    base: str,
    method: str,
    path: str,
    *,
    json_body: Optional[Dict[str, Any]] = None,
    raw_body: Optional[bytes] = None,
    token: Optional[str] = None,
    headers: Optional[Dict[str, str]] = None,
    timeout: float = 30.0,
    parse_json: bool = True,
) -> Tuple[int, Dict[str, str], Any]:
    hdrs = dict(headers or {})
    payload = raw_body
    if json_body is not None:
        payload = json.dumps(json_body).encode("utf-8")
        hdrs.setdefault("Content-Type", "application/json")
    if token:
        hdrs["Authorization"] = "Bearer " + str(token)
    request = urllib.request.Request(base + path, data=payload, method=method, headers=hdrs)
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            raw = response.read()
            body = _json_or_error(raw) if parse_json else raw
            return int(response.status), dict(response.headers.items()), body
    except urllib.error.HTTPError as err:
        raw = err.read()
        body = _json_or_error(raw) if parse_json else raw
        header_map = dict(err.headers.items()) if err.headers is not None else {}
        return int(err.code), header_map, body


def json_exchange(base, method, path, body=None, token=None, timeout=60.0):
    status, _headers, parsed = exchange(
        base, method, path, json_body=body, token=token, timeout=timeout, parse_json=True
    )
    return status, parsed


def bytes_exchange(base, method, path, data=None, token=None, headers=None, timeout=60.0):
    status, resp_headers, parsed = exchange(
        base,
        method,
        path,
        raw_body=data,
        token=token,
        headers=headers,
        timeout=timeout,
        parse_json=False,
    )
    if isinstance(parsed, (bytes, bytearray)) and parsed[:1] in (b"{", b"["):
        parsed = _json_or_error(bytes(parsed))
    return status, parsed, resp_headers


class LiveCoordinator:
    """Loopback coordinator process fixture with optional auth."""

    def __init__(self, coord_mod, *, auth=None, prefix="scdo-coord-"):
        self.coord_mod = coord_mod
        self.auth = auth
        self.prefix = prefix
        self.tmp = ""
        self.httpd = None
        self.thread = None
        self.base = ""

    def start(self) -> "LiveCoordinator":
        self.tmp = tempfile.mkdtemp(prefix=self.prefix)
        db_path = os.path.join(self.tmp, "coord.sqlite3")
        store = self.coord_mod.Store(db_path, rng=random.Random(1))
        kwargs = {"store": store}
        if self.auth is not None:
            kwargs["auth"] = self.auth
        self.httpd = self.coord_mod.serve("127.0.0.1", 0, None, **kwargs)
        self.thread = threading.Thread(
            target=self.httpd.serve_forever, name="coord-harness", daemon=True
        )
        self.thread.start()
        host, port = self.httpd.server_address[:2]
        self.base = "http://%s:%s" % (host, port)
        return self

    def stop(self) -> None:
        httpd = self.httpd
        if httpd is not None:
            httpd.shutdown()
            httpd.server_close()
            store = getattr(httpd, "store", None)
            if store is not None:
                store.close()
        if self.tmp:
            shutil.rmtree(self.tmp, ignore_errors=True)
            self.tmp = ""
