"""Contract checks for the Nosana GHCR publish workflow."""
from __future__ import annotations

import os
import re
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WORKFLOW = os.path.join(ROOT, ".github", "workflows", "publish-nosana-images.yml")

PINNED_ACTIONS = {
    "actions/checkout": "3d3c42e5aac5ba805825da76410c181273ba90b1",
    "docker/setup-buildx-action": "f87e5991a6d7451dcb8d9637bfbc97413f497069",
    "docker/build-push-action": "c3c9e263c25d99ce0380d002d59b67737d91b0dc",
    "docker/login-action": "8aa5831fb8d48d8f76594c7ddde61ae58019f550",
    "docker/metadata-action": "dc802804100637a589fabce1cb79ff13a1411302",
    "actions/attest-build-provenance": "4d101475d8b20a2381f78447822ac1eab6504dd8",
}

USES_RE = re.compile(r"^\s*uses:\s*([^\s#]+)", re.MULTILINE)
SHA_RE = re.compile(r"^[^@]+@[0-9a-f]{40}$")


class PublishNosanaWorkflowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with open(WORKFLOW, encoding="utf-8") as handle:
            cls.text = handle.read()

    def test_third_party_actions_are_pinned_to_full_commit_shas(self):
        uses = USES_RE.findall(self.text)
        self.assertTrue(uses)
        for item in uses:
            self.assertRegex(item, SHA_RE, item)
            name, sha = item.split("@", 1)
            self.assertIn(name, PINNED_ACTIONS, name)
            self.assertEqual(sha, PINNED_ACTIONS[name], name)

    def test_least_privilege_and_checkout_hardening(self):
        self.assertIn("permissions:\n  contents: read\n", self.text)
        self.assertGreaterEqual(self.text.count("persist-credentials: false"), 2)
        self.assertIn("packages: write", self.text)
        self.assertIn("id-token: write", self.text)
        self.assertIn("attestations: write", self.text)
        self.assertIn("github.event_name != 'pull_request'", self.text)

    def test_publishes_lowercase_ghcr_image_names(self):
        self.assertIn("ghcr.io/scdo-mel/scdo-autoresearch-worker-cpu", self.text)
        self.assertIn("ghcr.io/scdo-mel/scdo-autoresearch-worker-gpu", self.text)
        self.assertIn("worker/nosana/Dockerfile.cpu", self.text)
        self.assertIn("worker/nosana/Dockerfile", self.text)
        self.assertIn("python3 -m nosana --help", self.text)
        self.assertIn("SCDO_SIMULATE=1", self.text)
        self.assertIn("type=gha", self.text)
        self.assertIn("/opt/campaigns/gpu_bench/evaluator.py", self.text)
        self.assertIn("/opt/tests/fixtures/kernelbench_eval.py", self.text)


if __name__ == "__main__":
    unittest.main()
