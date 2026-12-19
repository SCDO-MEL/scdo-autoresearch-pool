"""Nemotron kernel-evolution agent: parsing, vision payloads, lineage, dry-run."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "worker"))

from agent.kernel_evolve.client import (  # noqa: E402
    DEFAULT_MODEL,
    TOKEN_FACTORY_BASE,
    TokenFactoryClient,
)
from agent.kernel_evolve.dryrun import (  # noqa: E402
    IMPROVED_KERNEL,
    MISMATCH_KERNEL,
    SEED_KERNEL,
    UNSAFE_KERNEL,
    DryRunNemotron,
)
from agent.kernel_evolve.errors import KernelEvolveError  # noqa: E402
from agent.kernel_evolve.loop import EvolutionLoop, run_dry_run  # noqa: E402
from agent.kernel_evolve.mutate import parse_candidate, screen_candidate  # noqa: E402
from agent.kernel_evolve.render import render_png, render_svg, chart_model  # noqa: E402

DEMO = os.path.join(ROOT, "examples", "nebius_kernel_evolve_demo.py")


class ClientAndMutationTests(unittest.TestCase):
    def test_base_url_is_token_factory_only(self):
        client = TokenFactoryClient(dry_run=True, stub=DryRunNemotron())
        self.assertEqual(client.base_url, "https://api.tokenfactory.nebius.com/v1/")
        self.assertEqual(TOKEN_FACTORY_BASE, "https://api.tokenfactory.nebius.com/v1/")
        self.assertEqual(client.model, "nvidia/Nemotron-3.5-Super-VL")
        self.assertEqual(DEFAULT_MODEL, "nvidia/Nemotron-3.5-Super-VL")
        with self.assertRaises(KernelEvolveError):
            TokenFactoryClient(base_url="https://openrouter.example/v1/", dry_run=True, stub=DryRunNemotron())

    def test_vision_payload_attaches_png_without_network(self):
        stub = DryRunNemotron()
        client = TokenFactoryClient(dry_run=True, stub=stub)
        png = render_png(chart_model([], {
            "metric_value": 1.0,
            "correct": True,
            "status": "ok",
            "cases": [{
                "spec": "batch_size=1,hidden_size=4096",
                "correct": True,
                "speedup": 1.0,
                "reference_median_ms": 0.04,
                "candidate_median_ms": 0.04,
            }],
        }))
        self.assertTrue(png.startswith(b"\x89PNG"))

        def boom(*_args, **_kwargs):
            raise AssertionError("dry-run client opened the network")

        with patch("urllib.request.urlopen", boom), patch("socket.create_connection", boom):
            payload = client.build_payload(
                [{"role": "user", "content": "Read the attached latency chart."}],
                image_png=png,
            )
            response = client.complete(payload["messages"], image_png=png)
        parts = payload["messages"][0]["content"]
        self.assertEqual(parts[0]["type"], "text")
        self.assertEqual(parts[1]["type"], "image_url")
        self.assertTrue(parts[1]["image_url"]["url"].startswith("data:image/png;base64,"))
        self.assertEqual(payload["model"], DEFAULT_MODEL)
        self.assertTrue(stub.saw_image)
        self.assertIn("Chart diagnosis", client.message_text(response))
        blob = json.dumps(payload)
        self.assertNotIn("NEBIUS_API_KEY", blob)

    def test_parse_and_static_screen(self):
        source = parse_candidate("```python\n" + IMPROVED_KERNEL + "```\nrationale")
        self.assertIn("def run(", source)
        screen_candidate(source)
        with self.assertRaises(KernelEvolveError):
            screen_candidate(UNSAFE_KERNEL)
        with self.assertRaises(KernelEvolveError):
            parse_candidate("no kernel here")

    def test_svg_chart_contains_case_labels(self):
        svg = render_svg(chart_model([], {
            "metric_value": 1.35,
            "correct": True,
            "status": "ok",
            "timing_backend": "dry-run",
            "hardware_verified": False,
            "cases": [{
                "spec": "batch_size=32,hidden_size=4096",
                "correct": True,
                "speedup": 1.35,
                "reference_median_ms": 0.21,
                "candidate_median_ms": 0.15,
            }],
        }))
        self.assertIn("<svg", svg)
        self.assertIn("batch_size=32,hidden_size=4096", svg)
        self.assertIn("dry-run", svg)


class LoopTests(unittest.TestCase):
    def test_dry_run_records_verified_and_mismatch(self):
        def boom(*_args, **_kwargs):
            raise AssertionError("evolution dry-run left the process")

        with tempfile.TemporaryDirectory() as tmp:
            with patch("subprocess.run", boom), patch("socket.create_connection", boom), patch("urllib.request.urlopen", boom):
                report = run_dry_run(tmp, max_iterations=2)
            self.assertEqual(report["mode"], "dry-run")
            self.assertEqual(report["network_calls"], 0)
            self.assertEqual(report["model"], DEFAULT_MODEL)
            self.assertEqual(report["provider"], "Nebius Token Factory")
            verdicts = [row["verdict"] for row in report["rounds"]]
            self.assertIn("VERIFIED", verdicts)
            self.assertIn("MISMATCH", verdicts)
            verified = next(row for row in report["rounds"] if row["verdict"] == "VERIFIED")
            mismatch = next(row for row in report["rounds"] if row["verdict"] == "MISMATCH")
            self.assertTrue(verified["accepted"])
            self.assertFalse(mismatch["accepted"])
            self.assertGreater(report["best_speedup"], 1.0)
            self.assertIn("SCDO_DRY_RUN_IMPROVED", report["best_source"])
            self.assertNotIn("SCDO_DRY_RUN_MISMATCH", report["best_source"])
            self.assertTrue(verified["vision"])
            self.assertTrue(verified["diagnosis"])
            self.assertEqual(verified["train_receipt"]["timing_backend"], "dry-run")
            self.assertFalse(verified["train_receipt"]["hardware_verified"])
            self.assertNotEqual(
                verified["train_receipt"]["node_id"],
                verified["verify_receipt"]["node_id"],
            )
            lineage_path = os.path.join(tmp, "lineage.json")
            with open(lineage_path, encoding="utf-8") as handle:
                lineage = json.load(handle)
            blob = json.dumps(lineage)
            self.assertNotIn("NEBIUS_API_KEY", blob)
            self.assertNotIn("Bearer ", blob)
            self.assertIn("candidate_source", lineage["rounds"][0])
            self.assertTrue(os.path.isfile(os.path.join(tmp, "round-1-train.png")))
            self.assertTrue(os.path.isfile(os.path.join(tmp, "round-1-train.svg")))

    def test_budget_caps_stop_the_loop(self):
        with tempfile.TemporaryDirectory() as tmp:
            loop = EvolutionLoop(output_dir=tmp, dry_run=True, max_iterations=2, max_tokens=1)
            with self.assertRaises(KernelEvolveError) as ctx:
                loop.run()
            self.assertIn("token budget", str(ctx.exception))

            loop = EvolutionLoop(output_dir=tmp, dry_run=True, max_iterations=2, max_gpu_jobs=0)
            with self.assertRaises(KernelEvolveError) as ctx:
                loop.run()
            self.assertIn("GPU job budget", str(ctx.exception))

    def test_live_mode_requires_env_key_and_does_not_log_it(self):
        with tempfile.TemporaryDirectory() as tmp:
            with patch.dict(os.environ, {"NEBIUS_API_KEY": ""}, clear=False):
                os.environ.pop("NEBIUS_API_KEY", None)
                with self.assertRaises(KernelEvolveError) as ctx:
                    EvolutionLoop(output_dir=tmp, dry_run=False)
                self.assertIn("NEBIUS_API_KEY", str(ctx.exception))

    def test_demo_script(self):
        proc = subprocess.run(
            [sys.executable, DEMO, "--json"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            timeout=60,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr + proc.stdout)
        report = json.loads(proc.stdout)
        self.assertEqual(report["mode"], "dry-run")
        self.assertEqual(report["network_calls"], 0)
        verdicts = [row["verdict"] for row in report["rounds"]]
        self.assertEqual(verdicts[0], "VERIFIED")
        self.assertEqual(verdicts[1], "MISMATCH")
        blob = json.dumps(report)
        self.assertNotIn("127.0.0.1", blob)
        self.assertNotIn("localhost", blob)
        self.assertNotIn("NEBIUS_API_KEY", blob)

    def test_seed_and_mismatch_markers(self):
        self.assertIn("def run(", SEED_KERNEL)
        self.assertIn("SCDO_DRY_RUN_MISMATCH", MISMATCH_KERNEL)
        screen_candidate(SEED_KERNEL)


if __name__ == "__main__":
    unittest.main()
