"""OpenAI-compatible public models list and authenticated chat completions.

This module stays on the Python standard library. Chat requests reuse the
v2.0 federated invoke pipeline so local GPUs and multi-hop peer routers
share one routing path. Streaming responses emit OpenAI
``chat.completion.chunk`` SSE frames after the invoke job completes.
"""
from __future__ import annotations

import json
import secrets
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from auth import AuthError
from federation import DEFAULT_MAX_HOPS, FederationError, parse_model_id
from inference import InferenceError
from server import dispatch_invoke
from vouchers import VoucherError

OWNED_BY = "scdo-compute-pool"
DEFAULT_MAX_TOKENS = 256
ERROR_TYPES = {
    400: ("invalid_request_error", "invalid_request"),
    401: ("authentication_error", "invalid_api_key"),
    402: ("insufficient_quota", "insufficient_quota"),
    404: ("invalid_request_error", "not_found"),
    503: ("server_error", "service_unavailable"),
}


class OpenAIGatewayError(Exception):
    def __init__(
        self,
        code: int,
        message: str,
        *,
        err_type: Optional[str] = None,
        err_code: Optional[str] = None,
    ):
        super().__init__(message)
        mapped_type, mapped_code = ERROR_TYPES.get(code, ("server_error", "internal_error"))
        self.code = int(code)
        self.message = str(message)
        self.err_type = err_type or mapped_type
        self.err_code = err_code or mapped_code

    def envelope(self) -> Dict[str, Any]:
        return {
            "error": {
                "message": self.message,
                "type": self.err_type,
                "code": self.err_code,
            }
        }


def openai_error_payload(code: int, message: str) -> Dict[str, Any]:
    return OpenAIGatewayError(code, message).envelope()


def _as_int(raw: Any, field: str, *, default: Optional[int] = None, minimum: Optional[int] = None) -> int:
    if raw is None:
        if default is None:
            raise OpenAIGatewayError(400, f"{field} is required")
        value = default
    elif isinstance(raw, bool) or not isinstance(raw, int):
        raise OpenAIGatewayError(400, f"{field} must be an integer")
    else:
        value = raw
    if minimum is not None and value < minimum:
        raise OpenAIGatewayError(400, f"{field} must be >= {minimum}")
    return value


def _as_optional_float(raw: Any, field: str) -> Optional[float]:
    if raw is None:
        return None
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        raise OpenAIGatewayError(400, f"{field} must be a number")
    return float(raw)


def split_model_and_lora(raw: Any) -> Tuple[str, Optional[str]]:
    if not isinstance(raw, str) or not raw.strip():
        raise OpenAIGatewayError(400, "model is required")
    value = raw.strip()
    lora_id = None
    model_id = value
    if ":" in value:
        left, right = value.split(":", 1)
        model_id = left.strip()
        lora_id = right.strip() or None
        if not model_id:
            raise OpenAIGatewayError(400, "model is required")
    try:
        model_id = parse_model_id(model_id)
    except FederationError as exc:
        raise OpenAIGatewayError(400, exc.msg) from exc
    if lora_id is not None:
        try:
            parse_model_id(lora_id)
        except FederationError as exc:
            raise OpenAIGatewayError(400, "lora_id contains invalid characters") from exc
    return model_id, lora_id


def _token_count(text: Any) -> int:
    if not isinstance(text, str) or not text:
        return 0
    parts = text.split()
    return len(parts) if parts else 1


def _prompt_tokens_from_messages(messages: Sequence[Mapping[str, Any]]) -> int:
    total = 0
    for item in messages:
        total += _token_count(item.get("content"))
    return total


def _usage_from_result(
    result: Optional[Mapping[str, Any]],
    messages: Sequence[Mapping[str, Any]],
    output_text: str,
) -> Dict[str, int]:
    prompt = None
    completion = None
    if isinstance(result, Mapping):
        if isinstance(result.get("prompt_tokens"), int) and not isinstance(result.get("prompt_tokens"), bool):
            prompt = int(result["prompt_tokens"])
        if isinstance(result.get("completion_tokens"), int) and not isinstance(result.get("completion_tokens"), bool):
            completion = int(result["completion_tokens"])
    if prompt is None:
        prompt = _prompt_tokens_from_messages(messages)
    if completion is None:
        completion = _token_count(output_text)
    return {
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "total_tokens": prompt + completion,
    }


def _empty_model_bucket() -> Dict[str, Any]:
    return {"routers": [], "prices": [], "online_workers": 0}


def _add_model(
    catalog: Dict[str, Dict[str, Any]],
    model_id: str,
    *,
    router_id: str,
    price: int,
    workers: int,
) -> None:
    bucket = catalog.setdefault(model_id, _empty_model_bucket())
    if router_id not in bucket["routers"]:
        bucket["routers"].append(router_id)
    bucket["prices"].append(int(price))
    bucket["online_workers"] += max(0, int(workers))


def _local_model_workers(store) -> Dict[str, int]:
    counts: Dict[str, int] = {}
    status = store.inference.public_status()
    for gpu in status.get("online_gpus") or []:
        for model in gpu.get("models") or []:
            key = str(model)
            counts[key] = counts.get(key, 0) + 1
    return counts


def list_openai_models(store) -> Dict[str, Any]:
    catalog: Dict[str, Dict[str, Any]] = {}
    local_status = store.inference.public_status()
    local_price = int(local_status.get("price_per_1k_wei") or 0)
    local_workers = _local_model_workers(store)
    local_router = store.federation.router_id
    for model_id, workers in local_workers.items():
        _add_model(
            catalog,
            model_id,
            router_id=local_router,
            price=local_price,
            workers=workers,
        )
    for peer in store.federation.list_peers().get("peers") or []:
        peer_price = int(peer.get("price_per_1k_wei") or 0)
        peer_workers = int(peer.get("online_workers") or 0)
        for model in peer.get("models") or []:
            _add_model(
                catalog,
                str(model),
                router_id=str(peer.get("router_id") or ""),
                price=peer_price,
                workers=peer_workers,
            )
    created = int(time.time())
    data = []
    for model_id in sorted(catalog):
        bucket = catalog[model_id]
        prices = bucket["prices"] or [0]
        data.append(
            {
                "id": model_id,
                "object": "model",
                "created": created,
                "owned_by": OWNED_BY,
                "scdo_meta": {
                    "routers": list(bucket["routers"]),
                    "min_price_per_1k_wei": min(prices),
                    "online_workers": int(bucket["online_workers"]),
                },
            }
        )
    return {"object": "list", "data": data}


def parse_chat_request(body: Mapping[str, Any]) -> Dict[str, Any]:
    if not isinstance(body, Mapping):
        raise OpenAIGatewayError(400, "JSON body must be an object")
    model_id, lora_id = split_model_and_lora(body.get("model"))
    messages = body.get("messages")
    if not isinstance(messages, list) or not messages:
        raise OpenAIGatewayError(400, "messages must be a non-empty array")
    cleaned: List[Dict[str, Any]] = []
    for item in messages:
        if not isinstance(item, dict):
            raise OpenAIGatewayError(400, "each message must be an object")
        role = item.get("role")
        if not isinstance(role, str) or not role.strip():
            raise OpenAIGatewayError(400, "each message needs a role")
        cleaned.append(dict(item))
    stream = body.get("stream", False)
    if stream not in (True, False):
        raise OpenAIGatewayError(400, "stream must be a boolean")
    include_usage = False
    options = body.get("stream_options")
    if options is not None:
        if not isinstance(options, dict):
            raise OpenAIGatewayError(400, "stream_options must be an object")
        include_usage = bool(options.get("include_usage"))
    voucher = body.get("scdo_voucher")
    if voucher is not None and not isinstance(voucher, dict):
        raise OpenAIGatewayError(400, "scdo_voucher must be an object or null")
    payload: Dict[str, Any] = {"messages": cleaned, "model": model_id}
    temperature = _as_optional_float(body.get("temperature"), "temperature")
    top_p = _as_optional_float(body.get("top_p"), "top_p")
    if temperature is not None:
        payload["temperature"] = temperature
    if top_p is not None:
        payload["top_p"] = top_p
    max_tokens = _as_int(body.get("max_tokens"), "max_tokens", default=DEFAULT_MAX_TOKENS, minimum=1)
    payload["max_tokens"] = max_tokens
    return {
        "model_id": model_id,
        "lora_id": lora_id,
        "messages": cleaned,
        "openai_payload": payload,
        "max_tokens": max_tokens,
        "stream": bool(stream),
        "include_usage": include_usage,
        "voucher": voucher,
        "budget_cap_wei": _as_int(
            body.get("scdo_budget_cap_wei"), "scdo_budget_cap_wei", default=0, minimum=0
        ),
        "max_hops": _as_int(body.get("scdo_max_hops"), "scdo_max_hops", default=DEFAULT_MAX_HOPS, minimum=1),
        "display_model": model_id if not lora_id else (model_id + ":" + lora_id),
    }


def _output_text(invoke_payload: Mapping[str, Any]) -> str:
    result = invoke_payload.get("result")
    if isinstance(result, Mapping) and isinstance(result.get("output_text"), str):
        return result["output_text"]
    if isinstance(invoke_payload.get("output_text"), str):
        return invoke_payload["output_text"]
    return ""


def _safe_token(raw: Any) -> Optional[str]:
    if raw in (None, ""):
        return None
    text = str(raw)
    try:
        return parse_model_id(text)
    except FederationError:
        cleaned = "".join(ch for ch in text if ch.isalnum() or ch in "._:-")
        return cleaned[:128] or None


def build_chat_completion(
    invoke_payload: Mapping[str, Any],
    request: Mapping[str, Any],
) -> Dict[str, Any]:
    job_id = str(invoke_payload.get("job_id") or secrets.token_hex(8))
    job_id = "".join(ch for ch in job_id if ch.isalnum() or ch in "._-") or secrets.token_hex(8)
    output_text = _output_text(invoke_payload)
    result = invoke_payload.get("result") if isinstance(invoke_payload.get("result"), Mapping) else {}
    usage = _usage_from_result(result, request["messages"], output_text)
    created = int(time.time())
    return {
        "id": "chatcmpl-" + job_id,
        "object": "chat.completion",
        "created": created,
        "model": request["display_model"],
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": output_text},
                "finish_reason": "stop",
            }
        ],
        "usage": usage,
        "scdo_routing": {
            "routed_via": _safe_token(invoke_payload.get("routed_via")),
            "hop_count": invoke_payload.get("hop_count"),
            "trace_id": _safe_token(invoke_payload.get("trace_id")),
        },
    }


def _delta_chunks(text: str) -> List[str]:
    if not text:
        return []
    chunks: List[str] = []
    buf = ""
    for char in text:
        buf += char
        if char.isspace() or len(buf) >= 12:
            chunks.append(buf)
            buf = ""
    if buf:
        chunks.append(buf)
    return chunks


def _sse_frame(payload: Mapping[str, Any]) -> bytes:
    encoded = json.dumps(payload, ensure_ascii=True, separators=(",", ":"))
    return ("data: " + encoded + "\n\n").encode("utf-8")


def build_sse_body(completion: Mapping[str, Any], *, include_usage: bool) -> bytes:
    created = int(completion["created"])
    chunk_base = {
        "id": completion["id"],
        "object": "chat.completion.chunk",
        "created": created,
        "model": completion["model"],
    }
    frames = [
        _sse_frame(
            {
                **chunk_base,
                "choices": [
                    {
                        "index": 0,
                        "delta": {"role": "assistant"},
                        "finish_reason": None,
                    }
                ],
            }
        )
    ]
    content = ""
    choices = completion.get("choices") or []
    if choices and isinstance(choices[0], Mapping):
        message = choices[0].get("message") or {}
        if isinstance(message, Mapping) and isinstance(message.get("content"), str):
            content = message["content"]
    for piece in _delta_chunks(content):
        frames.append(
            _sse_frame(
                {
                    **chunk_base,
                    "choices": [
                        {
                            "index": 0,
                            "delta": {"content": piece},
                            "finish_reason": None,
                        }
                    ],
                }
            )
        )
    final_chunk: Dict[str, Any] = {
        **chunk_base,
        "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
    }
    if include_usage:
        final_chunk["usage"] = completion.get("usage")
    frames.append(_sse_frame(final_chunk))
    frames.append(b"data: [DONE]\n\n")
    return b"".join(frames)


def _map_invoke_failure(status: int, payload: Mapping[str, Any]) -> OpenAIGatewayError:
    message = "chat completion failed"
    if isinstance(payload, Mapping):
        err = payload.get("error")
        if isinstance(err, str) and err.strip():
            message = err.strip()
        elif payload.get("status"):
            message = "inference job status is " + str(payload.get("status"))
    if status in (400, 401, 402, 404, 503):
        return OpenAIGatewayError(status, message)
    if status == 202:
        return OpenAIGatewayError(503, "no worker completed the chat request")
    if status >= 500:
        return OpenAIGatewayError(503, message)
    return OpenAIGatewayError(400, message)


def invoke_chat(
    store,
    request: Mapping[str, Any],
    *,
    caller_wallet: Optional[str] = None,
    auth_token: Optional[str] = None,
) -> Dict[str, Any]:
    trace_id = "tr_" + secrets.token_hex(8)
    body = {
        "model_id": request["model_id"],
        "lora_id": request["lora_id"],
        "openai_payload": request["openai_payload"],
        "max_tokens": request["max_tokens"],
        "trace_id": trace_id,
        "hop_count": 0,
        "max_hops": request["max_hops"],
        "visited_routers": [],
        "budget_cap_wei": request["budget_cap_wei"],
        "voucher": request["voucher"],
    }
    try:
        status, payload = dispatch_invoke(
            store,
            body,
            caller_wallet=caller_wallet,
            auth_token=auth_token,
        )
    except FederationError as exc:
        raise OpenAIGatewayError(exc.code if exc.code in ERROR_TYPES else 503, exc.msg) from exc
    except InferenceError as exc:
        mapped = exc.code if exc.code in ERROR_TYPES else (503 if exc.code >= 500 else 400)
        raise OpenAIGatewayError(mapped, exc.msg) from exc
    except VoucherError as exc:
        mapped = exc.code if exc.code in ERROR_TYPES else 400
        raise OpenAIGatewayError(mapped, exc.msg) from exc
    if status != 200 or not isinstance(payload, dict) or payload.get("status") != "completed":
        raise _map_invoke_failure(int(status), payload if isinstance(payload, dict) else {})
    return payload


def _bearer_token(handler) -> Optional[str]:
    header = handler.headers.get("Authorization") or ""
    if header.lower().startswith("bearer "):
        token = header.split(None, 1)[1].strip()
        return token or None
    return None


def _send_openai_error(handler, exc: OpenAIGatewayError) -> bool:
    return handler._send(exc.code, exc.envelope())


def _authenticate_chat(handler, store, auth, worker_identity) -> Tuple[Dict[str, Any], Optional[str]]:
    if auth.required:
        ident, _bound = worker_identity({})
    else:
        ident = {}
    return ident, _bearer_token(handler)


def route_openai(
    handler,
    store,
    auth,
    method: str,
    path: str,
    *,
    worker_identity,
) -> Optional[bool]:
    if path != "/v1" and not path.startswith("/v1/"):
        return None
    try:
        if method == "GET" and path == "/v1/models":
            return handler._send(200, list_openai_models(store))
        if method == "POST" and path == "/v1/chat/completions":
            ident, token = _authenticate_chat(handler, store, auth, worker_identity)
            request = parse_chat_request(handler._body())
            invoked = invoke_chat(
                store,
                request,
                caller_wallet=ident.get("payout_address"),
                auth_token=token,
            )
            completion = build_chat_completion(invoked, request)
            if request["stream"]:
                return handler._send_event_stream(
                    build_sse_body(completion, include_usage=request["include_usage"])
                )
            return handler._send(200, completion)
        raise OpenAIGatewayError(404, "unknown OpenAI-compatible endpoint")
    except OpenAIGatewayError as exc:
        return _send_openai_error(handler, exc)
    except AuthError as exc:
        return _send_openai_error(handler, OpenAIGatewayError(exc.code, exc.msg))
    except FederationError as exc:
        code = exc.code if exc.code in ERROR_TYPES else 400
        return _send_openai_error(handler, OpenAIGatewayError(code, exc.msg))
    except InferenceError as exc:
        code = exc.code if exc.code in ERROR_TYPES else 400
        return _send_openai_error(handler, OpenAIGatewayError(code, exc.msg))
    except VoucherError as exc:
        code = exc.code if exc.code in ERROR_TYPES else 400
        return _send_openai_error(handler, OpenAIGatewayError(code, exc.msg))
    except Exception as exc:
        from app import ApiError  # local import avoids a cycle at module load

        if isinstance(exc, ApiError):
            code = exc.code if exc.code in ERROR_TYPES else 400
            return _send_openai_error(handler, OpenAIGatewayError(code, exc.msg))
        raise
