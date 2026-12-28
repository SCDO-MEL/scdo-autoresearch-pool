"""HTTPS worker ingress template and docs stay production-safe."""
from __future__ import annotations

import os
import re
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NGINX = os.path.join(ROOT, "deploy", "nginx", "scdo-coordinator.conf")
DOCS = os.path.join(ROOT, "docs", "WORKER_INGRESS.md")
TOKENISH = re.compile(r"\b[0-9a-fA-F]{64}\b")


class WorkerIngressTemplateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with open(NGINX, encoding="utf-8") as fh:
            cls.nginx = fh.read()
        with open(DOCS, encoding="utf-8") as fh:
            cls.docs = fh.read()

    def test_nginx_keeps_coordinator_on_loopback(self):
        text = self.nginx
        self.assertIn("server 127.0.0.1:8788;", text)
        self.assertIn("Never publish COORD_PORT", text)
        self.assertIn("COORD_ADMIN_TOKEN", text)
        self.assertIn("COORD_WORKER_TOKENS", text)
        self.assertIn("client_max_body_size 1m;", text)
        self.assertIn("proxy_read_timeout 60s;", text)
        self.assertIn("location = /api/v1/workers/register", text)
        self.assertIn("location = /api/v1/workers/lease", text)
        self.assertIn("location = /api/v1/auth/challenge", text)
        self.assertIn("location = /api/v1/auth/enroll", text)
        self.assertIn("location = /api/v1/wallet/challenge", text)
        self.assertIn("location = /api/v1/wallet/register", text)
        self.assertIn("location ^~ /api/v1/admin/", text)
        self.assertIn("return 404;", text)
        self.assertIn("limit_except GET", text)
        self.assertIn("limit_except POST", text)
        self.assertNotIn("listen 8788", text)
        self.assertNotIn("0.0.0.0:8788", text)
        self.assertIsNone(TOKENISH.search(text))

    def test_docs_warn_and_show_worker_calls(self):
        text = self.docs
        self.assertIn("Never expose port `8788`", text)
        self.assertIn("COORD_ADMIN_TOKEN", text)
        self.assertIn("COORD_WORKER_TOKENS", text)
        self.assertIn("X-Forwarded-For", text)
        self.assertIn("/api/v1/workers/register", text)
        self.assertIn("/api/v1/workers/lease", text)
        self.assertIn("/api/v1/auth/challenge", text)
        self.assertIn("/api/v1/auth/enroll", text)
        self.assertIn("/api/v1/admin/tokens/revoke", text)
        self.assertIn("https://scdo.com.au/autoresearch-pool", text)
        self.assertIn("personal_sign", text)
        self.assertIn("Authorization: Bearer ${COORD_WORKER_TOKEN}", text)
        self.assertIsNone(TOKENISH.search(text))


if __name__ == "__main__":
    unittest.main()
