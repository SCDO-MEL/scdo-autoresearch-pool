"""Minimal OpenAI-compatible client for Nebius Token Factory.

Calls go directly to ``https://api.tokenfactory.nebius.com/v1/``. The API key
is read from ``NEBIUS_API_KEY`` at call time and is never logged.
"""
from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from typing import Any, Dict, Mapping, Optional

from .errors import KernelEvolveError

TOKEN_FACTORY_BASE = "https://api.tokenfactory.nebius.com/v1/"
DEFAULT_MODEL = "nvidia/Nemotron-3.5-Super-VL"
PROVIDER = "Nebius Token Factory"


def redact_secrets(text: str, api_key: Optional[str] = None) -> str:
    cleaned = text or ""
    if api_key:
        cleaned = cleaned.replace(api_key, "[redacted]")
    return cleaned


class TokenFactoryClient:
    """Chat-completions client pinned to Token Factory."""

    def __init__(
        self,
        *,
        model: str = DEFAULT_MODEL,
        base_url: str = TOKEN_FACTORY_BASE,
        timeout_seconds: int = 60,
        dry_run: bool = True,
        stub: Any = None,
    ) -> None:
        if base_url.rstrip("/") + "/" != TOKEN_FACTORY_BASE:
            raise KernelEvolveError(
                "Token Factory base URL must be https://api.tokenfactory.nebius.com/v1/"
            )
        self.model = model or DEFAULT_MODEL
        self.base_url = TOKEN_FACTORY_BASE
        self.timeout_seconds = timeout_seconds
        self.dry_run = dry_run
        self.stub = stub
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.calls = 0
        self.request_max_tokens: Optional[int] = None

    def complete(
        self,
        messages: list,
        *,
        image_png: Optional[bytes] = None,
        max_tokens: Optional[int] = None,
    ) -> Dict[str, Any]:
        payload = self.build_payload(
            messages,
            image_png=image_png,
            max_tokens=self.request_max_tokens if max_tokens is None else max_tokens,
        )
        self.calls += 1
        if self.dry_run:
            if self.stub is None:
                raise KernelEvolveError("dry-run Token Factory client needs a stub")
            response = self.stub(payload)
        else:
            response = self._post(payload)
        usage = response.get("usage") or {}
        self.prompt_tokens += int(usage.get("prompt_tokens") or 0)
        self.completion_tokens += int(usage.get("completion_tokens") or 0)
        return response

    def build_payload(
        self,
        messages: list,
        *,
        image_png: Optional[bytes] = None,
        max_tokens: Optional[int] = None,
    ) -> Dict[str, Any]:
        cooked = []
        for message in messages:
            cooked.append(dict(message))
        if image_png is not None:
            if not cooked:
                raise KernelEvolveError("vision request needs a user message")
            last = dict(cooked[-1])
            content = last.get("content")
            parts = []
            if isinstance(content, str):
                parts.append({"type": "text", "text": content})
            elif isinstance(content, list):
                parts.extend(content)
            else:
                raise KernelEvolveError("message content must be text or a content list")
            import base64

            b64 = base64.b64encode(image_png).decode("ascii")
            parts.append({
                "type": "image_url",
                "image_url": {"url": f"data:image/png;base64,{b64}"},
            })
            last["content"] = parts
            cooked[-1] = last
        payload: Dict[str, Any] = {
            "model": self.model,
            "messages": cooked,
        }
        cap = self.request_max_tokens if max_tokens is None else max_tokens
        if cap is not None:
            payload["max_tokens"] = int(cap)
        return payload

    def _post(self, payload: Mapping[str, Any]) -> Dict[str, Any]:
        api_key = os.environ.get("NEBIUS_API_KEY") or ""
        if not api_key.strip():
            raise KernelEvolveError(
                "live Token Factory calls require NEBIUS_API_KEY in the environment"
            )
        url = self.base_url.rstrip("/") + "/chat/completions"
        body = json.dumps(payload).encode("utf-8")
        request = urllib.request.Request(
            url,
            data=body,
            method="POST",
            headers={
                "Content-Type": "application/json",
                "Accept": "application/json",
                "Authorization": f"Bearer {api_key}",
            },
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout_seconds) as handle:  # nosec B310
                raw = handle.read().decode("utf-8")
        except urllib.error.HTTPError as exc:
            detail = redact_secrets(exc.read().decode("utf-8", "replace"), api_key)
            raise KernelEvolveError(f"Token Factory HTTP {exc.code}: {detail[:500]}") from None
        except urllib.error.URLError as exc:
            raise KernelEvolveError(
                f"Token Factory request failed: {redact_secrets(str(exc), api_key)}"
            ) from None
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise KernelEvolveError(f"Token Factory response was not JSON: {exc}") from exc
        if not isinstance(parsed, dict):
            raise KernelEvolveError("Token Factory response must be a JSON object")
        return parsed

    def message_text(self, response: Mapping[str, Any]) -> str:
        choices = response.get("choices") or []
        if not choices:
            raise KernelEvolveError("Token Factory response had no choices")
        message = choices[0].get("message") or {}
        content = message.get("content")
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            texts = [part.get("text", "") for part in content if isinstance(part, dict)]
            return "\n".join(texts)
        raise KernelEvolveError("Token Factory message content was empty")
