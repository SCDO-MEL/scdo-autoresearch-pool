"""Read-only coordinator dashboard, CSP hashes, and unchanged JSON routes."""
from __future__ import annotations

import base64
import hashlib
import json
import os
import random
import re
import shutil
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "coordinator"))

import app as coord  # noqa: E402
from dashboard import DASHBOARD_CSP, DASHBOARD_HTML  # noqa: E402

NGINX = os.path.join(ROOT, "deploy", "nginx", "scdo-coordinator.conf")
FORBIDDEN_DOM = ("innerHTML", "insertAdjacentHTML", "eval(", "new Function")
TOKENISH = (
    "COORD_ADMIN_TOKEN",
    "COORD_WORKER_TOKEN",
    "COORD_WORKER_TOKENS",
    "Bearer ",
)


def _inline_block(html: str, tag: str) -> str:
    match = re.search(rf"<{tag}>(.*?)</{tag}>", html, flags=re.DOTALL)
    if not match:
        raise AssertionError(f"missing inline {tag} block")
    return match.group(1)


def _csp_hash(block: str) -> str:
    digest = hashlib.sha256(block.encode("utf-8")).digest()
    return "sha256-" + base64.b64encode(digest).decode("ascii")


def fetch(base, method, path, data=None):
    req = urllib.request.Request(base + path, data=data, method=method)
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            return resp.status, dict(resp.headers), resp.read()
    except urllib.error.HTTPError as exc:
        return exc.code, dict(exc.headers), exc.read()


class DashboardHttpTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        store = coord.Store(os.path.join(self.tmp, "t.sqlite3"), rng=random.Random(1))
        self.httpd = coord.serve("127.0.0.1", 0, None, store=store)
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"

    def tearDown(self):
        self.httpd.shutdown()
        self.httpd.server_close()
        self.httpd.store.close()
        shutil.rmtree(self.tmp)

    def _assert_dashboard(self, path):
        status, headers, body = fetch(self.base, "GET", path)
        self.assertEqual(status, 200)
        content_type = headers.get("Content-Type") or headers.get("Content-type")
        self.assertEqual(content_type, "text/html; charset=utf-8")
        html = body.decode("utf-8")
        self.assertIn("<svg", html)
        self.assertIn("/api/v1/diloco/status", html)
        self.assertIn("0x976f49FC6BEFc4ceEFEF501c8eBBD72C93e1f87B", html)
        self.assertIn("https://scdoscan.io/", html)
        self.assertIn("https://github.com/SCDO-MEL/scdo-autoresearch-pool", html)
        csp = headers.get("Content-Security-Policy") or headers.get("Content-security-policy")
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
        status, headers, body = fetch(self.base, "POST", "/dashboard", data=b"{}")
        content_type = (headers.get("Content-Type") or headers.get("Content-type") or "").lower()
        self.assertNotIn("text/html", content_type)
        self.assertNotEqual(status, 200)
        parsed = json.loads(body.decode("utf-8"))
        self.assertIn("error", parsed)

    def test_json_and_admin_routes_keep_strict_csp(self):
        status, headers, body = fetch(self.base, "GET", "/healthz")
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(body.decode("utf-8")), {"ok": True})
        csp = headers.get("Content-Security-Policy") or headers.get("Content-security-policy")
        self.assertEqual(csp, "default-src 'none'; frame-ancestors 'none'")
        self.assertIn("application/json", headers.get("Content-Type") or "")

        status, headers, body = fetch(self.base, "GET", "/api/v1/diloco/status")
        self.assertEqual(status, 200)
        payload = json.loads(body.decode("utf-8"))
        self.assertIn("global_val_loss_progression", payload)
        csp = headers.get("Content-Security-Policy") or headers.get("Content-security-policy")
        self.assertEqual(csp, "default-src 'none'; frame-ancestors 'none'")

        status, headers, body = fetch(self.base, "GET", "/api/v1/admin/diloco/rounds")
        self.assertEqual(status, 404)
        csp = headers.get("Content-Security-Policy") or headers.get("Content-security-policy")
        self.assertEqual(csp, "default-src 'none'; frame-ancestors 'none'")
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
