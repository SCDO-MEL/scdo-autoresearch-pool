"""Local demo UI for a kernel-evolution artifact bundle.

The server is the Python standard library. It generates a dry-run bundle when
no directory is given, and it never calls Nebius. Provenance shown in the page
comes from ``load_bundle``, which ignores any badge stored in the files.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import tempfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Optional
from urllib.parse import unquote, urlparse

from .bundle import load_bundle
from .errors import KernelEvolveError
from .loop import run_dry_run
from .paths import confine_directory

_INDEX = os.path.join(os.path.dirname(os.path.abspath(__file__)), "demo_index.html")


def _html_escape(value: object) -> str:
    text = "" if value is None else str(value)
    return (
        text.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )


def render_index(view: dict) -> str:
    with open(_INDEX, "r", encoding="utf-8") as handle:
        html = handle.read()
    provenance = str(view.get("provenance") or "SIMULATED DRY-RUN")
    css = "live" if provenance.startswith("LIVE") else "dry"
    speed = view.get("best_speedup")
    try:
        speed_text = f"{float(speed):.2f}×"
    except (TypeError, ValueError):
        speed_text = "n/a"
    qualifier = (
        "hardware-verified"
        if provenance.startswith("LIVE")
        else "simulated — not a GPU measurement"
    )
    blob = json.dumps(view, ensure_ascii=True).replace("<", "\\u003c")
    replacements = {
        "{{PROVENANCE}}": _html_escape(provenance),
        "{{PROVENANCE_CLASS}}": css,
        "{{DETAIL}}": _html_escape(view.get("provenance_detail") or ""),
        "{{MODEL}}": _html_escape(view.get("model") or ""),
        "{{PROVIDER}}": _html_escape(view.get("provider") or ""),
        "{{BASE}}": _html_escape(view.get("token_factory_base") or ""),
        "{{BEST}}": _html_escape(speed_text),
        "{{BEST_QUALIFIER}}": _html_escape(qualifier),
        "{{NETWORK}}": _html_escape(view.get("network_calls")),
        "{{MODE}}": _html_escape(view.get("mode") or ""),
        "{{ENTITY}}": _html_escape(view.get("entity") or "9Y9 Pty Ltd"),
        "{{BUNDLE_JSON}}": blob,
    }
    for key, value in replacements.items():
        html = html.replace(key, value)
    return html


_CHART_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,80}\.(?:png|svg)\Z")


def safe_chart(directory: str, name: str) -> Optional[str]:
    """Resolve a chart that already exists inside the bundle directory.

    The request string is compared to directory entries and is never joined
    onto a path, so a traversal or an encoded ``..`` cannot escape the bundle.
    """
    if not isinstance(name, str) or _CHART_NAME.fullmatch(name) is None:
        return None
    root = os.path.realpath(directory)
    try:
        entries = os.listdir(root)
    except OSError:
        return None
    prefix = root + os.sep
    for entry in entries:
        if entry != name or _CHART_NAME.fullmatch(entry) is None:
            continue
        candidate = os.path.realpath(os.path.join(root, entry))
        if not candidate.startswith(prefix) or not os.path.isfile(candidate):
            continue
        return candidate
    return None


class DemoApp:
    def __init__(self, directory: str) -> None:
        self.directory = confine_directory(
            directory, label="artifact directory", must_exist=True
        )
        self.view = load_bundle(self.directory)

    def index(self) -> bytes:
        return render_index(self.view).encode("utf-8")

    def bundle_json(self) -> bytes:
        return json.dumps(self.view).encode("utf-8")


def make_handler(app: DemoApp):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args) -> None:
            return

        def _send(self, status: int, body: bytes, content_type: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:  # noqa: N802
            path = unquote(urlparse(self.path).path)
            if path in ("/", "/index.html"):
                self._send(200, app.index(), "text/html; charset=utf-8")
                return
            if path == "/api/bundle":
                self._send(200, app.bundle_json(), "application/json; charset=utf-8")
                return
            if path == "/api/health":
                body = json.dumps({
                    "ok": True,
                    "provenance": app.view.get("provenance"),
                    "network_calls": app.view.get("network_calls"),
                    "hardware_verified": app.view.get("hardware_verified"),
                }).encode("utf-8")
                self._send(200, body, "application/json; charset=utf-8")
                return
            if path.startswith("/charts/"):
                chart = safe_chart(app.directory, path[len("/charts/"):])
                if chart is None:
                    self._send(404, b"not found\n", "text/plain; charset=utf-8")
                    return
                with open(chart, "rb") as handle:
                    payload = handle.read()
                kind = "image/png" if chart.endswith(".png") else "image/svg+xml"
                self._send(200, payload, kind)
                return
            self._send(404, b"not found\n", "text/plain; charset=utf-8")

    return Handler


def make_server(host: str, port: int, directory: str) -> ThreadingHTTPServer:
    app = DemoApp(directory)
    server = ThreadingHTTPServer((host, port), make_handler(app))
    server.daemon_threads = True
    return server


def generate_dry_run_bundle(directory: str) -> str:
    """Write a deterministic dry-run bundle. No network and no GPU spend."""
    directory = confine_directory(directory, label="artifact directory")
    os.makedirs(directory, exist_ok=True)
    directory = confine_directory(directory, label="artifact directory", must_exist=True)
    run_dry_run(directory, max_iterations=2)
    from .bundle import export_public_bundle

    export_public_bundle(directory)
    return directory


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Judge-facing Verified GPU Kernel Evolution demo (zero credits by default)"
    )
    parser.add_argument(
        "--artifact-dir",
        help="serve this lineage bundle; omit to generate a dry-run bundle",
    )
    parser.add_argument(
        "--generate-dry-run",
        action="store_true",
        help="write a fresh zero-credit dry-run bundle into --artifact-dir (or a temp dir)",
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args(list(argv) if argv is not None else None)
    try:
        if args.generate_dry_run or not args.artifact_dir:
            directory = args.artifact_dir or tempfile.mkdtemp(prefix="scdo-kernel-evolve-ui-")
            directory = confine_directory(directory, label="artifact directory")
            generate_dry_run_bundle(directory)
            print(f"generated SIMULATED DRY-RUN bundle: {directory}", flush=True)
        else:
            directory = confine_directory(
                args.artifact_dir, label="artifact directory", must_exist=True
            )
            if not os.path.isfile(os.path.join(directory, "lineage.json")):
                raise KernelEvolveError(f"no lineage.json in {directory}")
        view = load_bundle(directory)
    except KernelEvolveError as exc:
        print(f"error: {exc}", flush=True)
        return 2
    server = make_server(args.host, args.port, directory)
    bound_host, bound_port = server.server_address[:2]
    print(
        f"demo UI {view['provenance']}  http://{bound_host}:{bound_port}/  "
        f"network_calls={view['network_calls']}",
        flush=True,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("stopped", flush=True)
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
