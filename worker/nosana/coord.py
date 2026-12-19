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
        admin_token: Optional[str] = None,
        timeout: float = 30.0,
        opener: Optional[Opener] = None,
    ) -> None:
        if not base_url:
            raise NosanaError("COORD_URL is required")
        self.base_url = base_url.rstrip("/")
        self.worker_token = worker_token or None
        self.admin_token = admin_token or None
        self.timeout = timeout
        self.opener = opener or urllib.request.urlopen

    def _headers(self, *, admin: bool = False) -> Dict[str, str]:
        headers = {"Content-Type": "application/json"}
        token = self.admin_token if admin else self.worker_token
        if token:
            headers["Authorization"] = f"Bearer {token}"
        return headers

    def _read(self, req: urllib.request.Request, path: str) -> Dict[str, Any]:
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

    def post(self, path: str, body: Mapping[str, Any], *, admin: bool = False) -> Dict[str, Any]:
        url = self.base_url + path
        data = json.dumps(body).encode("utf-8")
        req = urllib.request.Request(url, data=data, method="POST", headers=self._headers(admin=admin))
        return self._read(req, path)

    def get(self, path: str, *, admin: bool = False) -> Dict[str, Any]:
        url = self.base_url + path
        req = urllib.request.Request(url, method="GET", headers=self._headers(admin=admin))
        return self._read(req, path)

    def lease(self, body: Mapping[str, Any]) -> Dict[str, Any]:
        return self.post("/api/v1/workers/lease", body)

    def submit_result(self, job_id: int, body: Mapping[str, Any]) -> Dict[str, Any]:
        return self.post(f"/api/v1/jobs/{int(job_id)}/result", body)

    def create_campaign(self, body: Mapping[str, Any]) -> Dict[str, Any]:
        return self.post("/api/v1/campaigns", body, admin=True)

    def create_job(self, body: Mapping[str, Any]) -> Dict[str, Any]:
        return self.post("/api/v1/jobs", body, admin=True)

    def leaderboard(self, campaign_id: int) -> Dict[str, Any]:
        return self.get(f"/api/v1/leaderboard/{int(campaign_id)}")

    def export_campaign(self, campaign_id: int) -> Dict[str, Any]:
        return self.get(f"/api/v1/export/{int(campaign_id)}")
