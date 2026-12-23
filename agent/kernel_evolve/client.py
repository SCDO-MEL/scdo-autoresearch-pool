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


def reasoning_tokens_from_usage(usage: Optional[Mapping[str, Any]]) -> int:
    payload = usage or {}
    details = payload.get("completion_tokens_details") or {}
    if isinstance(details, Mapping) and details.get("reasoning_tokens") is not None:
        return int(details.get("reasoning_tokens") or 0)
    if payload.get("reasoning_tokens") is not None:
        return int(payload.get("reasoning_tokens") or 0)
    return 0


def _kwargs_rejected(detail: str) -> bool:
    text = (detail or "").lower()
    if "http 400" not in text and "http 422" not in text:
        return False
    return "chat_template_kwargs" in text or "enable_thinking" in text or "unknown" in text or "extra" in text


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
        self.reasoning_tokens = 0
        self.calls = 0
        self.request_max_tokens: Optional[int] = None
        self.retry_max_tokens: Optional[int] = None
        self.disable_thinking = False
        self.chat_template_kwargs_fallback = False

    def complete(
        self,
        messages: list,
        *,
        image_png: Optional[bytes] = None,
        max_tokens: Optional[int] = None,
    ) -> Dict[str, Any]:
        cap = self.request_max_tokens if max_tokens is None else max_tokens
        payload = self.build_payload(messages, image_png=image_png, max_tokens=cap)
        response = self._dispatch(payload)
        self._accumulate_usage(response)
        if self._needs_retry(response) and self.retry_max_tokens:
            retry_cap = max(int(cap or 0), int(self.retry_max_tokens))
            payload = self.build_payload(messages, image_png=image_png, max_tokens=retry_cap)
            response = self._dispatch(payload)
            self._accumulate_usage(response)
        return response

    def _dispatch(self, payload: Mapping[str, Any]) -> Dict[str, Any]:
        self.calls += 1
        if self.dry_run:
            if self.stub is None:
                raise KernelEvolveError("dry-run Token Factory client needs a stub")
            return self.stub(payload)
        try:
            return self._post(payload)
        except KernelEvolveError as exc:
            if payload.get("chat_template_kwargs") and _kwargs_rejected(str(exc)):
                stripped = dict(payload)
                stripped.pop("chat_template_kwargs", None)
                self.chat_template_kwargs_fallback = True
                self.calls += 1
                return self._post(stripped)
            raise

    def _accumulate_usage(self, response: Mapping[str, Any]) -> None:
        usage = response.get("usage") or {}
        self.prompt_tokens += int(usage.get("prompt_tokens") or 0)
        self.completion_tokens += int(usage.get("completion_tokens") or 0)
        self.reasoning_tokens += reasoning_tokens_from_usage(usage)

    def _needs_retry(self, response: Mapping[str, Any]) -> bool:
        if not self.retry_max_tokens:
            return False
        choices = response.get("choices") or []
        if not choices:
            return True
        choice = choices[0] if isinstance(choices[0], dict) else {}
        finish = str(choice.get("finish_reason") or "")
        message = choice.get("message") or {}
        content = message.get("content") if isinstance(message, dict) else None
        empty = content is None or content == "" or content == []
        return finish == "length" or empty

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
        if self.disable_thinking:
            payload["chat_template_kwargs"] = {"enable_thinking": False}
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
        if isinstance(content, str) and content.strip():
            return content
        if isinstance(content, list):
            texts = [part.get("text", "") for part in content if isinstance(part, dict)]
            joined = "\n".join(texts).strip()
            if joined:
                return joined
        for key in ("reasoning_content", "reasoning"):
            fallback = message.get(key)
            if isinstance(fallback, str) and fallback.strip():
                return fallback
        raise KernelEvolveError("Token Factory message content was empty")
