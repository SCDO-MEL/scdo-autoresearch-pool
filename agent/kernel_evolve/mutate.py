"""Propose kernel mutations and screen them before TRAIN."""
from __future__ import annotations

import ast
import hashlib
import re
from typing import Any, Dict, Optional

from .client import DEFAULT_MODEL, PROVIDER, TokenFactoryClient
from .errors import KernelEvolveError
from .prompts import SYSTEM_PROMPT, diagnosis_prompt, mutation_prompt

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


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def parse_candidate(text: str) -> str:
    match = _FENCE.search(text or "")
    source = match.group(1) if match else (text or "")
    source = source.strip() + "\n"
    if "def run(" not in source and "def custom_kernel(" not in source:
        raise KernelEvolveError("candidate must define run() or custom_kernel()")
    return source


def screen_candidate(source: str) -> None:
    """Reject candidates that import process, file, or network helpers."""
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        raise KernelEvolveError(f"candidate is not valid Python: {exc}") from exc
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if alias.name in _UNSAFE_MODULES or root in _UNSAFE_MODULES:
                    raise KernelEvolveError(f"candidate imports unsafe module {alias.name}")
        elif isinstance(node, ast.ImportFrom):
            module = node.module or ""
            root = module.split(".")[0]
            if module in _UNSAFE_MODULES or root in _UNSAFE_MODULES:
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
) -> Dict[str, Any]:
    prompt = mutation_prompt(parent_source, history_summary, diagnosis)
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": prompt},
    ]
    response = client.complete(messages, image_png=feedback_png)
    text = client.message_text(response)
    source = parse_candidate(text)
    screen_candidate(source)
    return {
        "source": source,
        "raw": text,
        "prompt": prompt,
        "prompt_sha256": sha256_text(prompt),
        "candidate_sha256": sha256_text(source),
        "model": client.model or DEFAULT_MODEL,
        "provider": PROVIDER,
        "vision": feedback_png is not None,
        "payload": client.build_payload(messages, image_png=feedback_png),
    }


def diagnose(
    client: TokenFactoryClient,
    history_summary: str,
    feedback_png: bytes,
) -> Dict[str, Any]:
    prompt = diagnosis_prompt(history_summary)
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": prompt},
    ]
    payload = client.build_payload(messages, image_png=feedback_png)
    if not any(
        isinstance(part, dict) and part.get("type") == "image_url"
        for part in (payload["messages"][-1].get("content") or [])
    ):
        raise KernelEvolveError("vision diagnosis must attach the chart image")
    response = client.complete(messages, image_png=feedback_png)
    text = client.message_text(response)
    return {
        "summary": text.strip(),
        "prompt_sha256": sha256_text(prompt),
        "model": client.model,
        "provider": PROVIDER,
        "payload": payload,
    }
