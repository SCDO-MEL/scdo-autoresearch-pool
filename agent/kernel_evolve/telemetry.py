"""Optional Sentry Agent Tracing for the kernel-evolution loop.

This module never imports ``sentry-sdk`` at package import time. When
``SENTRY_DSN`` is unset or ``sentry-sdk`` is not installed, every helper is a
no-op and the rest of the agent stays stdlib-only. DSNs and API keys are read
from the environment only and are never written into spans.
"""
from __future__ import annotations

import atexit
import hashlib
import json
import os
import re
import time
import uuid
from contextlib import contextmanager
from typing import Any, Dict, Iterator, List, Mapping, Optional, Sequence

AGENT_NAME = "kernel_evolve"
PROVIDER_NAME = "nebius"
FLUSH_TIMEOUT_SECONDS = 10.0

_DATA_URL = re.compile(
    r"data:image/(?:png|jpeg|jpg|webp|gif);base64,([A-Za-z0-9+/=\s]+)",
    re.IGNORECASE,
)
_LONG_B64 = re.compile(r"(?<![A-Za-z0-9+/])[A-Za-z0-9+/]{256,}={0,2}")
_BEARER = re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._~+/\-]{8,}")
_SENTRY_DSN = re.compile(
    r"https?://[A-Za-z0-9]+(?::[A-Za-z0-9]+)?@[A-Za-z0-9._-]+(?::\d+)?/\d+"
)
_ASSIGNED_SECRET = re.compile(
    r"(?i)\b(?:NEBIUS_API_KEY|SENTRY_DSN|API_KEY|AUTH_TOKEN|ACCESS_TOKEN|"
    r"SECRET_KEY|PASSWORD|AUTHORIZATION)\b\s*[=:]\s*\S+"
)
_SECRET_KEYS = re.compile(
    r"(SECRET|PRIVATE_KEY|API_TOKEN|API_KEY|PASSWORD|CREDENTIAL|"
    r"IAM_TOKEN|AUTH_TOKEN|AUTHORIZATION|SENTRY_DSN|DSN)",
    re.IGNORECASE,
)

_STATE: Dict[str, Any] = {
    "initialized": False,
    "enabled": False,
    "sdk": None,
    "atexit": False,
    "trace_id": None,
}


def _image_meta(raw: bytes) -> Dict[str, Any]:
    return {
        "image_sha256": hashlib.sha256(raw).hexdigest(),
        "image_bytes": len(raw),
    }


def image_metadata(image_png: Optional[bytes]) -> Dict[str, Any]:
    if not image_png:
        return {"image_attached": False, "image_sha256": None, "image_bytes": 0}
    meta = _image_meta(image_png)
    meta["image_attached"] = True
    return meta


def _decode_b64(blob: str) -> Optional[bytes]:
    import base64

    cleaned = re.sub(r"\s+", "", blob or "")
    if not cleaned:
        return None
    pad = (-len(cleaned)) % 4
    try:
        return base64.b64decode(cleaned + ("=" * pad), validate=False)
    except (ValueError, TypeError):
        return None


def _replace_data_url(match: re.Match) -> str:
    raw = _decode_b64(match.group(1))
    if raw is None:
        return "[image omitted]"
    meta = _image_meta(raw)
    return (
        f"[image sha256={meta['image_sha256']} bytes={meta['image_bytes']}]"
    )


def _replace_long_b64(match: re.Match) -> str:
    raw = _decode_b64(match.group(0))
    if raw is None or len(raw) < 32:
        return match.group(0)
    # Only rewrite blobs that look like binary image payloads.
    if raw.startswith(b"\x89PNG") or raw[:3] == b"\xff\xd8\xff" or raw[:4] == b"RIFF":
        meta = _image_meta(raw)
        return f"[image sha256={meta['image_sha256']} bytes={meta['image_bytes']}]"
    return match.group(0)


def redact_text(text: str) -> str:
    cleaned = text or ""
    dsn = (os.environ.get("SENTRY_DSN") or "").strip()
    api_key = (os.environ.get("NEBIUS_API_KEY") or "").strip()
    if dsn:
        cleaned = cleaned.replace(dsn, "[redacted-dsn]")
    if api_key:
        cleaned = cleaned.replace(api_key, "[redacted]")
    cleaned = _SENTRY_DSN.sub("[redacted-dsn]", cleaned)
    cleaned = _BEARER.sub("Bearer [redacted]", cleaned)
    cleaned = _ASSIGNED_SECRET.sub("[redacted]", cleaned)
    cleaned = _DATA_URL.sub(_replace_data_url, cleaned)
    cleaned = _LONG_B64.sub(_replace_long_b64, cleaned)
    return cleaned


def scrub_value(value: Any, *, key: Optional[str] = None) -> Any:
    if isinstance(key, str) and _SECRET_KEYS.search(key):
        return "[redacted]"
    if isinstance(value, str):
        return redact_text(value)
    if isinstance(value, list):
        return [scrub_value(item) for item in value]
    if isinstance(value, tuple):
        return [scrub_value(item) for item in value]
    if isinstance(value, dict):
        return {str(name): scrub_value(item, key=str(name)) for name, item in value.items()}
    return value


def before_send(event: Optional[Dict[str, Any]], hint: Optional[Mapping[str, Any]] = None) -> Optional[Dict[str, Any]]:
    if not event:
        return event
    return scrub_value(event)


def before_send_span(span: Optional[Dict[str, Any]], hint: Optional[Mapping[str, Any]] = None) -> Optional[Dict[str, Any]]:
    if not span:
        return span
    scrubbed = scrub_value(span)
    attributes = scrubbed.get("attributes")
    if isinstance(attributes, dict):
        scrubbed["attributes"] = _compact_image_attributes(attributes)
    data = scrubbed.get("data")
    if isinstance(data, dict):
        scrubbed["data"] = _compact_image_attributes(data)
    return scrubbed


def _compact_image_attributes(attributes: Dict[str, Any]) -> Dict[str, Any]:
    compacted = dict(attributes)
    for key, value in list(compacted.items()):
        if not isinstance(value, str):
            continue
        if "base64," in value or _DATA_URL.search(value) or _LONG_B64.search(value):
            compacted[key] = redact_text(value)
    return compacted


def sentry_available() -> bool:
    try:
        import sentry_sdk  # noqa: F401
    except ImportError:
        return False
    return True


def is_enabled() -> bool:
    return bool(_STATE.get("enabled"))


def init_telemetry(*, force: bool = False) -> bool:
    """Initialize Sentry from the environment. Safe to call more than once."""
    if _STATE["initialized"] and not force:
        return bool(_STATE["enabled"])
    _STATE["initialized"] = True
    _STATE["enabled"] = False
    _STATE["sdk"] = None
    dsn = (os.environ.get("SENTRY_DSN") or "").strip()
    if not dsn:
        return False
    try:
        import sentry_sdk
    except ImportError:
        return False
    environment = (os.environ.get("SENTRY_ENV") or "").strip() or None
    release = (os.environ.get("SENTRY_RELEASE") or "").strip() or None
    sentry_sdk.init(
        dsn=dsn,
        traces_sample_rate=1.0,
        data_collection={"gen_ai": {"inputs": True, "outputs": True}},
        before_send=before_send,
        before_send_span=before_send_span,
        environment=environment,
        release=release,
    )
    _STATE["enabled"] = True
    _STATE["sdk"] = sentry_sdk
    if not _STATE["atexit"]:
        atexit.register(flush_telemetry)
        _STATE["atexit"] = True
    return True


def current_trace_id() -> Optional[str]:
    """Return the active Sentry trace id, or the local id minted for this run."""
    if is_enabled():
        sdk = _STATE.get("sdk")
        try:
            scope = sdk.get_current_scope()
            context = scope.get_active_propagation_context()
            trace_id = getattr(context, "trace_id", None)
            if trace_id:
                _STATE["trace_id"] = str(trace_id)
                return str(trace_id)
        except Exception:
            pass
    value = _STATE.get("trace_id")
    return str(value) if value else None


def start_new_trace() -> Optional[str]:
    """Start a fresh trace for the next root span.

    sentry-sdk 3.x is span-first: a root span with no parent reuses the
    scope propagation context for the whole process. ``traces.new_trace()``
    replaces that context. When Sentry is disabled this still mints a local
    id so comparison metrics can distinguish runs.
    """
    _STATE["trace_id"] = uuid.uuid4().hex
    if not is_enabled():
        return current_trace_id()
    sdk = _STATE.get("sdk")
    try:
        new_trace = getattr(getattr(sdk, "traces", None), "new_trace", None)
        if callable(new_trace):
            new_trace()
    except Exception:
        pass
    return current_trace_id()


def set_conversation_id(run_id: str) -> None:
    if not run_id:
        return
    if not is_enabled():
        return
    try:
        import sentry_sdk.ai as sentry_ai
    except ImportError:
        return
    sentry_ai.set_conversation_id(str(run_id))


def flush_telemetry(timeout: float = FLUSH_TIMEOUT_SECONDS) -> None:
    sdk = _STATE.get("sdk")
    if not is_enabled() or sdk is None:
        return
    sdk.flush(timeout=float(timeout))


def reset_telemetry_for_tests() -> None:
    """Clear process-local init state. Tests only."""
    _STATE["initialized"] = False
    _STATE["enabled"] = False
    _STATE["sdk"] = None
    _STATE["trace_id"] = None


class _NoOpSpan:
    status = "ok"

    def set_attribute(self, key: str, value: Any) -> None:
        return None

    def set_status(self, status: str) -> None:
        self.status = status


def _set_span_status(span: Any, status: str) -> None:
    if span is None:
        return
    try:
        span.status = status
    except Exception:
        setter = getattr(span, "set_status", None)
        if callable(setter):
            setter(status)


def set_span_attribute(span: Any, key: str, value: Any) -> None:
    _set_attr(span, key, value)


def _set_attr(span: Any, key: str, value: Any) -> None:
    if span is None or value is None:
        return
    setter = getattr(span, "set_attribute", None)
    if callable(setter):
        setter(key, value)
        return
    legacy = getattr(span, "set_data", None)
    if callable(legacy):
        legacy(key, value)


def messages_for_span(
    messages: Sequence[Mapping[str, Any]],
    *,
    image_png: Optional[bytes] = None,
) -> str:
    """Serialize chat messages for a span, replacing image blobs with metadata."""
    cooked: List[Dict[str, Any]] = []
    meta = image_metadata(image_png)
    for message in messages:
        role = str(message.get("role") or "user")
        content = message.get("content")
        parts: List[Dict[str, Any]] = []
        if isinstance(content, str):
            parts.append({"type": "text", "content": redact_text(content)})
        elif isinstance(content, list):
            for part in content:
                if not isinstance(part, Mapping):
                    continue
                kind = part.get("type")
                if kind == "image_url":
                    parts.append({
                        "type": "image_url",
                        "image_sha256": meta.get("image_sha256"),
                        "image_bytes": meta.get("image_bytes"),
                    })
                elif kind == "text":
                    parts.append({"type": "text", "content": redact_text(str(part.get("text") or ""))})
                else:
                    parts.append(scrub_value(dict(part)))
        cooked.append({"role": role, "parts": parts})
    if image_png and cooked:
        last_parts = cooked[-1].setdefault("parts", [])
        if not any(part.get("type") == "image_url" for part in last_parts if isinstance(part, dict)):
            last_parts.append({
                "type": "image_url",
                "image_sha256": meta.get("image_sha256"),
                "image_bytes": meta.get("image_bytes"),
            })
    return json.dumps(cooked, ensure_ascii=True)


def output_messages_for_span(text: str) -> str:
    return json.dumps(
        [{"role": "assistant", "parts": [{"type": "text", "content": redact_text(text or "")}]}],
        ensure_ascii=True,
    )


@contextmanager
def invoke_agent_span(
    *,
    run_id: str,
    variant: Optional[str] = None,
    round_index: Optional[int] = None,
    input_text: str = "",
) -> Iterator[Any]:
    init_telemetry()
    name = f"invoke_agent {AGENT_NAME}"
    if round_index is not None:
        name = f"invoke_agent {AGENT_NAME} round {round_index}"
    attributes = {
        "sentry.op": "gen_ai.invoke_agent",
        "gen_ai.operation.name": "invoke_agent",
        "gen_ai.agent.name": AGENT_NAME,
        "gen_ai.conversation.id": run_id,
        "kernel_evolve.run_id": run_id,
        "kernel_evolve.variant": variant or "default",
    }
    if round_index is not None:
        attributes["kernel_evolve.round"] = int(round_index)
    if input_text:
        attributes["gen_ai.input.messages"] = json.dumps(
            [{"role": "user", "parts": [{"type": "text", "content": redact_text(input_text)}]}]
        )
    if not is_enabled():
        yield _NoOpSpan()
        return
    sdk = _STATE["sdk"]
    with sdk.start_span(name=name, attributes=attributes) as span:
        try:
            yield span
        except Exception as exc:
            _set_span_status(span, "error")
            _set_attr(span, "error.type", type(exc).__name__)
            raise


@contextmanager
def chat_span(
    *,
    step: str,
    model: str,
    messages: Sequence[Mapping[str, Any]],
    image_png: Optional[bytes] = None,
    round_index: Optional[int] = None,
    history_chars: int = 0,
    max_tokens: Optional[int] = None,
) -> Iterator[Any]:
    init_telemetry()
    meta = image_metadata(image_png)
    attributes: Dict[str, Any] = {
        "sentry.op": "gen_ai.chat",
        "gen_ai.operation.name": "chat",
        "gen_ai.provider.name": PROVIDER_NAME,
        "gen_ai.request.model": model,
        "gen_ai.agent.name": AGENT_NAME,
        "gen_ai.input.messages": messages_for_span(messages, image_png=image_png),
        "kernel_evolve.step": step,
        "kernel_evolve.image_attached": bool(meta["image_attached"]),
        "kernel_evolve.image_bytes": int(meta["image_bytes"] or 0),
        "kernel_evolve.history_chars": int(history_chars),
    }
    if meta.get("image_sha256"):
        attributes["kernel_evolve.image_sha256"] = meta["image_sha256"]
    if round_index is not None:
        attributes["kernel_evolve.round"] = int(round_index)
    if max_tokens is not None:
        attributes["gen_ai.request.max_tokens"] = int(max_tokens)
    if not is_enabled():
        yield _NoOpSpan()
        return
    sdk = _STATE["sdk"]
    with sdk.start_span(name=f"chat {model}", attributes=attributes) as span:
        try:
            yield span
        except Exception as exc:
            _set_span_status(span, "error")
            _set_attr(span, "error.type", type(exc).__name__)
            raise


def finish_chat_span(span: Any, response: Mapping[str, Any], text: str) -> None:
    usage = response.get("usage") or {}
    _set_attr(span, "gen_ai.response.model", response.get("model"))
    _set_attr(span, "gen_ai.response.id", response.get("id"))
    _set_attr(span, "gen_ai.output.messages", output_messages_for_span(text))
    if usage.get("prompt_tokens") is not None:
        _set_attr(span, "gen_ai.usage.input_tokens", int(usage.get("prompt_tokens") or 0))
    if usage.get("completion_tokens") is not None:
        _set_attr(span, "gen_ai.usage.output_tokens", int(usage.get("completion_tokens") or 0))
    details = usage.get("completion_tokens_details") or {}
    reasoning = None
    if isinstance(details, dict) and details.get("reasoning_tokens") is not None:
        reasoning = int(details.get("reasoning_tokens") or 0)
    elif usage.get("reasoning_tokens") is not None:
        reasoning = int(usage.get("reasoning_tokens") or 0)
    if reasoning is not None:
        _set_attr(span, "kernel_evolve.reasoning_tokens", reasoning)
        _set_attr(span, "gen_ai.usage.reasoning_tokens", reasoning)
        _set_attr(span, "gen_ai.usage.reasoning.output_tokens", reasoning)
    choices = response.get("choices") or []
    if choices and isinstance(choices[0], dict) and choices[0].get("finish_reason"):
        _set_attr(span, "gen_ai.response.finish_reasons", json.dumps([choices[0].get("finish_reason")]))


@contextmanager
def tool_span(
    *,
    name: str,
    arguments: Optional[Mapping[str, Any]] = None,
    round_index: Optional[int] = None,
) -> Iterator[Any]:
    init_telemetry()
    payload = scrub_value(dict(arguments or {}))
    attributes: Dict[str, Any] = {
        "sentry.op": "gen_ai.execute_tool",
        "gen_ai.operation.name": "execute_tool",
        "gen_ai.agent.name": AGENT_NAME,
        "gen_ai.tool.name": name,
        "gen_ai.tool.call.arguments": json.dumps(payload, ensure_ascii=True, default=str),
        "kernel_evolve.step": name,
    }
    if round_index is not None:
        attributes["kernel_evolve.round"] = int(round_index)
    started = time.perf_counter()
    if not is_enabled():
        span = _NoOpSpan()
        try:
            yield span
        except Exception as exc:
            _set_span_status(span, "error")
            raise
        finally:
            _ = started
        return
    sdk = _STATE["sdk"]
    with sdk.start_span(name=f"execute_tool {name}", attributes=attributes) as span:
        try:
            yield span
        except Exception as exc:
            _set_span_status(span, "error")
            _set_attr(span, "error.type", type(exc).__name__)
            _set_attr(span, "sentry.status.message", redact_text(str(exc))[:500])
            raise


def finish_tool_span(
    span: Any,
    result: Any,
    *,
    failed: bool = False,
    error_type: Optional[str] = None,
    error_message: Optional[str] = None,
) -> None:
    try:
        rendered = json.dumps(scrub_value(result), ensure_ascii=True, default=str)
    except TypeError:
        rendered = redact_text(str(result))
    if len(rendered) > 4000:
        rendered = rendered[:4000] + "…"
    _set_attr(span, "gen_ai.tool.call.result", rendered)
    if failed:
        _set_span_status(span, "error")
        _set_attr(span, "error.type", error_type or "ToolFailure")
        if error_message:
            _set_attr(span, "sentry.status.message", redact_text(error_message)[:500])
