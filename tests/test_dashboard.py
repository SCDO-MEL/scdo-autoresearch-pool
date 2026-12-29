"""Read-only coordinator dashboard, CSP hashes, and unchanged JSON routes."""
from __future__ import annotations

import base64
import hashlib
import json
import os
import re
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "coordinator"))
sys.path.insert(0, os.path.join(ROOT, "tests"))

import app as coord  # noqa: E402
from coord_harness import LiveCoordinator, exchange  # noqa: E402
from dashboard import DASHBOARD_CSP, DASHBOARD_HTML  # noqa: E402

NGINX = os.path.join(ROOT, "deploy", "nginx", "scdo-coordinator.conf")
FORBIDDEN_DOM = ("innerHTML", "insertAdjacentHTML", "eval(", "new Function")
TOKENISH = (
    "COORD_ADMIN_TOKEN",
    "COORD_WORKER_TOKEN",
    "COORD_WORKER_TOKENS",
    "Bearer ",
)
JSON_CSP = "default-src 'none'; frame-ancestors 'none'"


def _inline_block(html: str, tag: str) -> str:
    match = re.search(rf"<{tag}>(.*?)</{tag}>", html, flags=re.DOTALL)
    if not match:
        raise AssertionError(f"missing inline {tag} block")
    return match.group(1)


def _csp_hash(block: str) -> str:
    digest = hashlib.sha256(block.encode("utf-8")).digest()
    return "sha256-" + base64.b64encode(digest).decode("ascii")


def _header(headers, name):
    for key, value in headers.items():
        if key.lower() == name.lower():
            return value
    return None


class DashboardHttpTests(unittest.TestCase):
    def setUp(self):
        self.live = LiveCoordinator(coord, prefix="dash-").start()

    def tearDown(self):
        self.live.stop()

    def _get(self, path):
        return exchange(self.live.base, "GET", path, parse_json=False, timeout=10)

    def _assert_dashboard(self, path):
        status, headers, body = self._get(path)
        self.assertEqual(status, 200)
        self.assertEqual(_header(headers, "Content-Type"), "text/html; charset=utf-8")
        html = body.decode("utf-8")
        self.assertIn("<svg", html)
        self.assertIn("/api/v1/diloco/status", html)
        self.assertIn("/api/v1/eval/status", html)
        self.assertIn("Eval Bounty Track", html)
        self.assertIn("0x976f49FC6BEFc4ceEFEF501c8eBBD72C93e1f87B", html)
        self.assertIn("https://scdoscan.io/", html)
        self.assertIn("https://github.com/SCDO-MEL/scdo-autoresearch-pool", html)
        csp = _header(headers, "Content-Security-Policy")
        self.assertEqual(csp, DASHBOARD_CSP)
        self.assertIn("default-src 'none'", csp)
        self.assertIn("connect-src 'self'", csp)
        self.assertIn("img-src 'self' data:", csp)
        self.assertIn("frame-ancestors 'none'", csp)
        style_hash = _csp_hash(_inline_block(html, "style"))
        script_hash = _csp_hash(_inline_block(html, "script"))
        self.assertIn(f"style-src '{style_hash}'", csp)
        self.assertIn(f"script-src '{script_hash}'", csp)
        self.assertNotIn("<script src=", html.lower())
        self.assertNotIn("<link ", html.lower())
        self.assertIsNone(re.search(r"""<(script|link)[^>]+(src|href)=['"]https?://""", html, re.I))
        for needle in FORBIDDEN_DOM:
            self.assertNotIn(needle, html)
        for needle in TOKENISH:
            self.assertNotIn(needle, html)
        self.assertIn("textContent", html)
        self.assertIn("createElement", html)
        return html

    def test_root_and_dashboard_serve_html(self):
        root = self._assert_dashboard("/")
        dash = self._assert_dashboard("/dashboard")
        self.assertEqual(root, dash)
        self.assertEqual(root, DASHBOARD_HTML)

    def test_post_dashboard_does_not_return_html(self):
        status, headers, body = exchange(
            self.live.base, "POST", "/dashboard", raw_body=b"{}", parse_json=False, timeout=10
        )
        content_type = (_header(headers, "Content-Type") or "").lower()
        self.assertNotIn("text/html", content_type)
        self.assertNotEqual(status, 200)
        parsed = json.loads(body.decode("utf-8"))
        self.assertIn("error", parsed)

    def test_json_and_admin_routes_keep_strict_csp(self):
        checks = (
            ("/healthz", 200),
            ("/api/v1/diloco/status", 200),
            ("/api/v1/eval/status", 200),
            ("/api/v1/admin/diloco/rounds", 404),
        )
        for path, expected in checks:
            status, headers, body = self._get(path)
            self.assertEqual(status, expected, path)
            self.assertEqual(_header(headers, "Content-Security-Policy"), JSON_CSP)
            if path == "/healthz":
                self.assertEqual(json.loads(body.decode("utf-8")), {"ok": True})
                self.assertIn("application/json", _header(headers, "Content-Type") or "")
            elif path == "/api/v1/diloco/status":
                payload = json.loads(body.decode("utf-8"))
                self.assertIn("global_val_loss_progression", payload)
            elif path == "/api/v1/eval/status":
                payload = json.loads(body.decode("utf-8"))
                self.assertIn("eval_bounty_mode", payload)
                self.assertIn("recent_tasks", payload)
            else:
                self.assertNotIn(b"<html", body.lower())

    def test_nginx_proxies_dashboard_get_only(self):
        with open(NGINX, encoding="utf-8") as fh:
            text = fh.read()
        self.assertIn("location = /dashboard", text)
        self.assertIn("location / {", text)
        self.assertIn("return 404;", text)
        block = text.split("location = /dashboard", 1)[1].split("location", 1)[0]
        self.assertIn("limit_except GET", block)
        self.assertIn("proxy_pass http://scdo_coordinator;", block)


if __name__ == "__main__":
    unittest.main()
