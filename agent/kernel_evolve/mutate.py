"""Propose kernel mutations and screen them before TRAIN."""
from __future__ import annotations

import ast
import hashlib
import re
from typing import Any, Dict, Optional

from .client import DEFAULT_MODEL, PROVIDER, TokenFactoryClient
from .errors import KernelEvolveError
from .prompts import diagnosis_prompt, mutation_prompt, system_prompt
from . import telemetry

_FENCE = re.compile(r"```(?:python|py|triton)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
_UNSAFE_MODULES = frozenset({
    "os",
    "sys",
    "subprocess",
    "socket",
    "urllib",
    "requests",
    "pathlib",
    "ctypes",
    "shutil",
    "http",
    "http.client",
    "multiprocessing",
    "pickle",
})
_UNSAFE_CALLS = frozenset({"eval", "exec", "open", "__import__", "compile"})
_CPU_BLOCKED_MODULES = frozenset({"torch", "triton", "numpy", "cupy", "cuda"})


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def parse_candidate(text: str) -> str:
    match = _FENCE.search(text or "")
    source = match.group(1) if match else (text or "")
    source = source.strip() + "\n"
    if "def run(" not in source and "def custom_kernel(" not in source:
        raise KernelEvolveError("candidate must define run() or custom_kernel()")
    return source


def screen_candidate(
    source: str,
    *,
    round_index: Optional[int] = None,
    cpu_eval: bool = False,
) -> None:
    """Reject candidates that import process, file, or network helpers."""
    with telemetry.tool_span(
        name="ast_screen",
        arguments={
            "source_sha256": sha256_text(source or ""),
            "source_chars": len(source or ""),
            "cpu_eval": bool(cpu_eval),
        },
        round_index=round_index,
    ) as span:
        try:
            _screen_candidate_body(source, cpu_eval=cpu_eval)
        except KernelEvolveError as exc:
            telemetry.finish_tool_span(
                span,
                {"ok": False, "error": str(exc)},
                failed=True,
                error_type=type(exc).__name__,
                error_message=str(exc),
            )
            raise
        telemetry.finish_tool_span(span, {"ok": True})


def _screen_candidate_body(source: str, *, cpu_eval: bool = False) -> None:
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        raise KernelEvolveError(f"candidate is not valid Python: {exc}") from exc
    blocked = set(_UNSAFE_MODULES)
    if cpu_eval:
        blocked.update(_CPU_BLOCKED_MODULES)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if alias.name in blocked or root in blocked:
                    raise KernelEvolveError(f"candidate imports unsafe module {alias.name}")
        elif isinstance(node, ast.ImportFrom):
            module = node.module or ""
            root = module.split(".")[0]
            if module in blocked or root in blocked:
                raise KernelEvolveError(f"candidate imports unsafe module {module}")
        elif isinstance(node, ast.Call):
            name = ""
            if isinstance(node.func, ast.Name):
                name = node.func.id
            elif isinstance(node.func, ast.Attribute):
                name = node.func.attr
            if name in _UNSAFE_CALLS:
                raise KernelEvolveError(f"candidate calls unsafe builtin {name}")


def propose(
    client: TokenFactoryClient,
    parent_source: str,
    history_summary: str,
    *,
    diagnosis: str = "",
    feedback_png: Optional[bytes] = None,
    screen: bool = True,
    round_index: Optional[int] = None,
    max_tokens: Optional[int] = None,
    cpu_eval: bool = False,
) -> Dict[str, Any]:
    prompt = mutation_prompt(parent_source, history_summary, diagnosis, cpu_eval=cpu_eval)
    messages = [
        {"role": "system", "content": system_prompt(cpu_eval=cpu_eval)},
        {"role": "user", "content": prompt},
    ]
    with telemetry.chat_span(
        step="propose",
        model=client.model or DEFAULT_MODEL,
        messages=messages,
        image_png=feedback_png,
        round_index=round_index,
        history_chars=len(history_summary or ""),
        max_tokens=max_tokens if max_tokens is not None else client.request_max_tokens,
    ) as span:
        response = client.complete(messages, image_png=feedback_png, max_tokens=max_tokens)
        text = ""
        try:
            text = client.message_text(response)
        finally:
            telemetry.finish_chat_span(span, response, text)
    source = parse_candidate(text)
    if screen:
        screen_candidate(source, round_index=round_index, cpu_eval=cpu_eval)
    return {
        "source": source,
        "raw": text,
        "prompt": prompt,
        "prompt_sha256": sha256_text(prompt),
        "candidate_sha256": sha256_text(source),
        "model": client.model or DEFAULT_MODEL,
        "provider": PROVIDER,
        "vision": feedback_png is not None,
        "payload": client.build_payload(messages, image_png=feedback_png, max_tokens=max_tokens),
    }


def diagnose(
    client: TokenFactoryClient,
    history_summary: str,
    feedback_png: bytes,
    *,
    round_index: Optional[int] = None,
    max_tokens: Optional[int] = None,
    cpu_eval: bool = False,
) -> Dict[str, Any]:
    prompt = diagnosis_prompt(history_summary)
    messages = [
        {"role": "system", "content": system_prompt(cpu_eval=cpu_eval)},
        {"role": "user", "content": prompt},
    ]
    payload = client.build_payload(messages, image_png=feedback_png, max_tokens=max_tokens)
    if not any(
        isinstance(part, dict) and part.get("type") == "image_url"
        for part in (payload["messages"][-1].get("content") or [])
    ):
        raise KernelEvolveError("vision diagnosis must attach the chart image")
    with telemetry.chat_span(
        step="diagnose",
        model=client.model or DEFAULT_MODEL,
        messages=messages,
        image_png=feedback_png,
        round_index=round_index,
        history_chars=len(history_summary or ""),
        max_tokens=max_tokens if max_tokens is not None else client.request_max_tokens,
    ) as span:
        response = client.complete(messages, image_png=feedback_png, max_tokens=max_tokens)
        text = ""
        try:
            text = client.message_text(response)
        finally:
            telemetry.finish_chat_span(span, response, text)
    return {
        "summary": text.strip(),
        "prompt_sha256": sha256_text(prompt),
        "model": client.model,
        "provider": PROVIDER,
        "payload": payload,
    }
