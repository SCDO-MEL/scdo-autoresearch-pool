"""Stdlib HTTP client for the SCDO coordinator lease/result API.

Talks only to ``COORD_URL``. Optional ``COORD_WORKER_TOKEN`` is sent as a
Bearer header for forward compatibility with authenticated coordinators.
"""
from __future__ import annotations

import json
import urllib.error
import urllib.request
from typing import Any, Callable, Dict, Mapping, Optional

from .errors import NosanaError

Opener = Callable[..., Any]


class CoordinatorClient:
    def __init__(
        self,
        base_url: str,
        *,
        worker_token: Optional[str] = None,
        timeout: float = 30.0,
        opener: Optional[Opener] = None,
    ) -> None:
        if not base_url:
            raise NosanaError("COORD_URL is required")
        self.base_url = base_url.rstrip("/")
        self.worker_token = worker_token or None
        self.timeout = timeout
        self.opener = opener or urllib.request.urlopen

    def _headers(self) -> Dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.worker_token:
            headers["Authorization"] = f"Bearer {self.worker_token}"
        return headers

    def post(self, path: str, body: Mapping[str, Any]) -> Dict[str, Any]:
        url = self.base_url + path
        data = json.dumps(body).encode("utf-8")
        req = urllib.request.Request(url, data=data, method="POST", headers=self._headers())
        try:
            with self.opener(req, timeout=self.timeout) as response:
                payload = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise NosanaError(f"coordinator HTTP {exc.code} for {path}: {detail}") from exc
        except (urllib.error.URLError, OSError, TimeoutError) as exc:
            raise NosanaError(f"coordinator request failed for {path}: {exc}") from exc
        except json.JSONDecodeError as exc:
            raise NosanaError(f"coordinator returned non-JSON for {path}") from exc
        if not isinstance(payload, dict):
            raise NosanaError(f"coordinator returned a non-object for {path}")
        return payload

    def lease(self, body: Mapping[str, Any]) -> Dict[str, Any]:
        return self.post("/api/v1/workers/lease", body)

    def submit_result(self, job_id: int, body: Mapping[str, Any]) -> Dict[str, Any]:
        return self.post(f"/api/v1/jobs/{int(job_id)}/result", body)
