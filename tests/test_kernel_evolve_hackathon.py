"""Hackathon demo UI, provenance, budget caps, preflight, and public export."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import patch
from urllib.request import urlopen

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "worker"))

from agent.kernel_evolve.budget import (  # noqa: E402
    BudgetGuard,
    estimate_inference_usd,
    estimate_job_usd,
)
from agent.kernel_evolve.bundle import export_public_bundle, load_bundle  # noqa: E402
from agent.kernel_evolve.demo_ui import generate_dry_run_bundle, make_server, safe_chart  # noqa: E402
from agent.kernel_evolve.dryrun import SEED_KERNEL, UNSAFE_KERNEL  # noqa: E402
from agent.kernel_evolve.errors import BudgetExceeded, KernelEvolveError  # noqa: E402
from agent.kernel_evolve.harness import main as harness_main  # noqa: E402
from agent.kernel_evolve.harness import run_smoke_test  # noqa: E402
from agent.kernel_evolve.loop import EvolutionLoop  # noqa: E402
from agent.kernel_evolve.mutate import sha256_text  # noqa: E402
from agent.kernel_evolve.paths import confine_directory  # noqa: E402
from agent.kernel_evolve.preflight import run_preflight  # noqa: E402
from agent.kernel_evolve.provenance import (  # noqa: E402
    LIVE_HARDWARE_VERIFIED,
    SIMULATED_DRY_RUN,
    lineage_provenance,
)
from agent.kernel_evolve.redact import redact_text  # noqa: E402

HARNESS = os.path.join(ROOT, "examples", "nebius_hackathon_harness.py")
UI = os.path.join(ROOT, "examples", "nebius_kernel_evolve_ui.py")
SENTINEL = "super-secret-token-xyz"


def _hardware_receipt(job_id: str, metric: float = 1.2) -> dict:
    return {
        "schema": "scdo-nebius-receipt/v1",
        "status": "ok",
        "metric_value": metric,
        "speedup": metric,
        "metric_name": "speedup",
        "steps_completed": 1,
        "fixed_steps": 1,
        "seed": 42,
        "diff_sha256": "a" * 64,
        "dry_run": False,
        "hardware_verified": True,
        "timing_backend": "cuda-event",
        "result_class": "measured",
        "gpu_name": "unit-test-fixture",
        "node_id": job_id,
        "job_kind": "TRAIN" if "train" in job_id else "VERIFY",
        "nebius_job_id": job_id,
        "correct": True,
    }


def _live_lineage() -> dict:
    train = _hardware_receipt("job-train-fixture", 1.2)
    verify = _hardware_receipt("job-verify-fixture", 1.2)
    verify["job_kind"] = "VERIFY"
    return {
        "schema": "scdo-kernel-evolve-lineage/v1",
        "mode": "live",
        "network_calls": 2,
        "dry_run_receipts_are_simulated": False,
        "model": "nvidia/Nemotron-3.5-Super-VL",
        "provider": "Nebius Token Factory",
        "token_factory_base": "https://api.tokenfactory.nebius.com/v1/",
        "seed_source": SEED_KERNEL,
        "seed_sha256": sha256_text(SEED_KERNEL),
        "best_speedup": 1.2,
        "rounds": [{
            "round": 1,
            "verdict": "VERIFIED",
            "accepted": True,
            "candidate_source": SEED_KERNEL,
            "candidate_sha256": sha256_text(SEED_KERNEL),
            "model": "nvidia/Nemotron-3.5-Super-VL",
            "provider": "Nebius Token Factory",
            "diagnosis": "Shapes held.",
            "vision": True,
            "train_receipt": train,
            "verify_receipt": verify,
            "reason": "fixture",
        }],
    }


class _FakeResponse:
    def __init__(self, payload: str) -> None:
        self._payload = payload.encode("utf-8")

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False

    def read(self) -> bytes:
        return self._payload


class _FakeWorker:
    def __init__(self) -> None:
        self.dispatches = 0

    def dispatch(self, job, *, node_id):
        self.dispatches += 1
        receipt = {
            "schema": "scdo-nebius-receipt/v1",
            "status": "ok",
            "metric_value": 1.0,
            "speedup": 1.0,
            "metric_name": "speedup",
            "steps_completed": job["fixed_steps"],
            "fixed_steps": job["fixed_steps"],
            "seed": job["seed"],
            "diff_sha256": "b" * 64,
            "dry_run": False,
            "hardware_verified": False,
            "timing_backend": "unavailable",
            "result_class": "unmeasured",
            "gpu_name": "unit-test-fixture",
            "node_id": node_id,
            "job_kind": job["kind"],
            "correct": True,
        }
        return SimpleNamespace(
            receipt=receipt,
            nebius_job_id=f"job-{self.dispatches}",
            network=True,
            mode="live",
        )


class ProvenanceTests(unittest.TestCase):
    def test_dry_run_bundle_is_simulated_even_if_flag_is_forced(self):
        with tempfile.TemporaryDirectory() as tmp:
            generate_dry_run_bundle(tmp)
            view = load_bundle(tmp)
            self.assertEqual(view["provenance"], SIMULATED_DRY_RUN)
            self.assertFalse(view["hardware_verified"])
            self.assertEqual(view["network_calls"], 0)
            self.assertIn("VERIFIED", [row["verdict"] for row in view["rounds"]])
            self.assertIn("MISMATCH", [row["verdict"] for row in view["rounds"]])
            for row in view["rounds"]:
                self.assertEqual(row["provenance"], SIMULATED_DRY_RUN)
                for receipt in (row["train_receipt"], row["verify_receipt"]):
                    if receipt:
                        self.assertFalse(receipt["hardware_verified"])
                        self.assertNotEqual(receipt.get("timing_backend"), "cuda-event")

            with open(os.path.join(tmp, "lineage.json"), encoding="utf-8") as handle:
                lineage = json.load(handle)
            lineage["provenance"] = LIVE_HARDWARE_VERIFIED
            for row in lineage["rounds"]:
                for key in ("train_receipt", "verify_receipt"):
                    if isinstance(row.get(key), dict):
                        row[key]["hardware_verified"] = True
            with open(os.path.join(tmp, "lineage.json"), "w", encoding="utf-8") as handle:
                json.dump(lineage, handle)
            reloaded = load_bundle(tmp)
            self.assertEqual(reloaded["provenance"], SIMULATED_DRY_RUN)
            self.assertFalse(reloaded["hardware_verified"])
            for row in reloaded["rounds"]:
                if row.get("train_receipt"):
                    self.assertFalse(row["train_receipt"]["hardware_verified"])
                    self.assertTrue(row["train_receipt"].get("provenance_corrected"))

    def test_live_label_requires_every_hardware_signal(self):
        lineage = _live_lineage()
        self.assertEqual(lineage_provenance(lineage), LIVE_HARDWARE_VERIFIED)
        with tempfile.TemporaryDirectory() as tmp:
            with open(os.path.join(tmp, "lineage.json"), "w", encoding="utf-8") as handle:
                json.dump(lineage, handle)
            view = load_bundle(tmp)
            self.assertEqual(view["provenance"], LIVE_HARDWARE_VERIFIED)
            self.assertTrue(view["hardware_verified"])
            self.assertTrue(view["rounds"][0]["train_receipt"]["hardware_verified"])

        broken = _live_lineage()
        broken["network_calls"] = 0
        self.assertEqual(lineage_provenance(broken), SIMULATED_DRY_RUN)
        broken = _live_lineage()
        broken["mode"] = "dry-run"
        self.assertEqual(lineage_provenance(broken), SIMULATED_DRY_RUN)
        broken = _live_lineage()
        broken["mode"] = "live-inference"
        self.assertEqual(lineage_provenance(broken), SIMULATED_DRY_RUN)
        broken = _live_lineage()
        broken["rounds"][0]["verify_receipt"]["dry_run"] = True
        broken["rounds"][0]["verify_receipt"]["timing_backend"] = "dry-run"
        self.assertEqual(lineage_provenance(broken), SIMULATED_DRY_RUN)
        broken = _live_lineage()
        broken["dry_run_receipts_are_simulated"] = True
        self.assertEqual(lineage_provenance(broken), SIMULATED_DRY_RUN)


class RedactionAndExportTests(unittest.TestCase):
    def test_secrets_endpoints_and_restricted_benchmarks_are_omitted(self):
        self.assertEqual(
            redact_text("Authorization: Bearer " + SENTINEL),
            "Authorization: Bearer [redacted]",
        )
        self.assertNotIn(SENTINEL, redact_text("NEBIUS_API_KEY=" + SENTINEL))
        self.assertIn("[redacted-endpoint]", redact_text("see http://127.0.0.1:8787/secret"))
        self.assertIn("tokenfactory.nebius.com", redact_text("https://api.tokenfactory.nebius.com/v1/"))
        self.assertIn("restricted benchmark", redact_text("SOL-ExecBench problem body " + ("x" * 40)))
        self.assertIn("restricted benchmark", redact_text("copied from GPU MODE reference-kernels"))

        with tempfile.TemporaryDirectory() as tmp:
            generate_dry_run_bundle(tmp)
            with open(os.path.join(tmp, "lineage.json"), encoding="utf-8") as handle:
                lineage = json.load(handle)
            lineage["rounds"][0]["diagnosis"] = (
                "Bearer " + SENTINEL + " leaked and http://10.1.2.3:9000/internal"
            )
            lineage["rounds"][0]["candidate_source"] = (
                "SOL-ExecBench dump\n" + lineage["rounds"][0]["candidate_source"]
            )
            lineage["rounds"][0]["train_receipt"]["note"] = "NEBIUS_API_KEY=" + SENTINEL
            with open(os.path.join(tmp, "lineage.json"), "w", encoding="utf-8") as handle:
                json.dump(lineage, handle)
            exported = export_public_bundle(tmp)
            with open(os.path.join(tmp, "lineage.json"), encoding="utf-8") as handle:
                blob = handle.read()
            self.assertNotIn(SENTINEL, blob)
            self.assertNotIn("SOL-ExecBench", blob)
            self.assertNotIn("10.1.2.3", blob)
            self.assertNotIn("Bearer " + SENTINEL, blob)
            with open(os.path.join(tmp, "receipts", "round-1-train.json"), encoding="utf-8") as handle:
                receipt = json.load(handle)
            self.assertNotIn(SENTINEL, json.dumps(receipt))
            self.assertFalse(receipt["hardware_verified"])
            self.assertFalse(exported["manifest"]["restricted_benchmarks_included"])
            self.assertEqual(exported["provenance"], SIMULATED_DRY_RUN)
            view = load_bundle(tmp)
            self.assertIn("restricted benchmark", view["rounds"][0]["candidate_source"])
            self.assertIn("restricted benchmark", view["rounds"][0]["diff"])

    def test_unsafe_candidate_fails_the_static_gate(self):
        from agent.kernel_evolve.bundle import safety_report

        report = safety_report(UNSAFE_KERNEL)
        self.assertEqual(report["status"], "fail")
        self.assertIn("unsafe", report["detail"])


class BudgetAndPreflightTests(unittest.TestCase):
    def test_estimates_and_caps_stop_before_work(self):
        self.assertGreater(estimate_inference_usd(4000, 1500), 0)
        self.assertAlmostEqual(estimate_job_usd(3600), 1.82, places=6)
        guard = BudgetGuard(budget_usd=0.001)
        with self.assertRaises(BudgetExceeded):
            guard.reserve_inference()
        guard = BudgetGuard(max_inference_calls=0, budget_usd=5)
        with self.assertRaises(BudgetExceeded):
            guard.reserve_inference()
        guard = BudgetGuard(max_cloud_jobs=0, budget_usd=5)
        with self.assertRaises(BudgetExceeded):
            guard.reserve_cloud_job()

    def test_evolution_honours_round_call_and_job_caps_without_network(self):
        def boom(*_args, **_kwargs):
            raise AssertionError("budgeted dry-run touched the network")

        with patch("urllib.request.urlopen", boom), patch("socket.create_connection", boom):
            with tempfile.TemporaryDirectory() as tmp:
                guard = BudgetGuard(max_rounds=2, max_inference_calls=8, max_cloud_jobs=4, budget_usd=0.001)
                loop = EvolutionLoop(output_dir=tmp, dry_run=True, max_iterations=2, budget=guard)
                report = loop.run()
                self.assertIn("USD budget", report["stopped_reason"])
                self.assertEqual(report["network_calls"], 0)
                self.assertEqual(report["rounds"], [])
                self.assertEqual(loop.client.calls, 0)
                self.assertTrue(os.path.isfile(os.path.join(tmp, "lineage.json")))

            with tempfile.TemporaryDirectory() as tmp:
                guard = BudgetGuard(max_rounds=2, max_inference_calls=8, max_cloud_jobs=1, budget_usd=5)
                loop = EvolutionLoop(output_dir=tmp, dry_run=True, max_iterations=2, budget=guard)
                calls = {"n": 0}
                original = loop.worker.run

                def counting(job, *, node_id):
                    calls["n"] += 1
                    return original(job, node_id=node_id)

                loop.worker.run = counting
                report = loop.run()
                self.assertEqual(calls["n"], 1)
                self.assertEqual(report["rounds"][0]["verdict"], "STOPPED")
                self.assertIsNone(report["rounds"][0]["verify_receipt"])
                self.assertFalse(report["rounds"][0]["accepted"])
                self.assertIn("cloud job cap", report["stopped_reason"])

            with tempfile.TemporaryDirectory() as tmp:
                guard = BudgetGuard(max_rounds=2, max_inference_calls=2, max_cloud_jobs=4, budget_usd=5)
                loop = EvolutionLoop(output_dir=tmp, dry_run=True, max_iterations=2, budget=guard)
                report = loop.run()
                self.assertEqual(loop.client.calls, 2)
                self.assertEqual([row["round"] for row in report["rounds"]], [1])
                self.assertEqual(report["rounds"][0]["verdict"], "VERIFIED")
                self.assertIn("inference call cap", report["stopped_reason"])

            with tempfile.TemporaryDirectory() as tmp:
                guard = BudgetGuard(max_rounds=1, max_inference_calls=8, max_cloud_jobs=4, budget_usd=5)
                loop = EvolutionLoop(output_dir=tmp, dry_run=True, max_iterations=2, budget=guard)
                report = loop.run()
                self.assertEqual([row["round"] for row in report["rounds"]], [1])
                self.assertIn("round cap", report["stopped_reason"])
                self.assertEqual(report["network_calls"], 0)

    def test_existing_token_and_gpu_caps_still_raise(self):
        with tempfile.TemporaryDirectory() as tmp:
            loop = EvolutionLoop(output_dir=tmp, dry_run=True, max_iterations=2, max_tokens=1)
            with self.assertRaises(KernelEvolveError) as ctx:
                loop.run()
            self.assertIn("token budget", str(ctx.exception))
            loop = EvolutionLoop(output_dir=tmp, dry_run=True, max_iterations=2, max_gpu_jobs=0)
            with self.assertRaises(KernelEvolveError) as ctx:
                loop.run()
            self.assertIn("GPU job budget", str(ctx.exception))

    def test_preflight_hides_secrets_and_fails_closed(self):
        report = run_preflight({}, which=lambda _name: None, home="/tmp/does-not-exist-scdo")
        blob = json.dumps(report)
        self.assertFalse(report["ok"])
        self.assertEqual(report["network_calls"], 0)
        self.assertFalse(report["credits_spent"])
        self.assertIn("NEBIUS_API_KEY", blob)
        self.assertIn("never prints", blob)
        self.assertNotIn(SENTINEL, blob)

        with tempfile.TemporaryDirectory() as tmp:
            profile = os.path.join(tmp, "config.yaml")
            with open(profile, "w", encoding="utf-8") as handle:
                handle.write("profile: unit\n" + SENTINEL + "\n")
            env = {
                "NEBIUS_API_KEY": SENTINEL,
                "NEBIUS_DRY_RUN": "0",
                "NEBIUS_GPU": "l40s",
                "NEBIUS_CONFIG": profile,
                "HOME": tmp,
            }
            ready = run_preflight(env, which=lambda name: "/usr/bin/nebius" if name == "nebius" else None, home=tmp)
            ready_blob = json.dumps(ready)
            self.assertTrue(ready["ok"], ready_blob)
            self.assertNotIn(SENTINEL, ready_blob)
            self.assertIn("value hidden", ready_blob)
            self.assertIn("Contents were not read", ready_blob)

            missing_cli = run_preflight(env, which=lambda _name: None, home=tmp)
            self.assertFalse(missing_cli["ok"])
            self.assertIn("docs.nebius.com/cli/install", json.dumps(missing_cli))
            self.assertNotIn(SENTINEL, json.dumps(missing_cli))


class HarnessTests(unittest.TestCase):
    def test_dry_run_harness_exports_a_simulated_bundle(self):
        def boom(*_args, **_kwargs):
            raise AssertionError("dry-run harness made a network call")

        with tempfile.TemporaryDirectory() as tmp:
            with patch("urllib.request.urlopen", boom), patch("socket.create_connection", boom), patch("subprocess.run", boom):
                code = harness_main([
                    "--dry-run",
                    "--output-dir", tmp,
                    "--json",
                    "--max-rounds", "2",
                    "--max-inference-calls", "8",
                    "--max-cloud-jobs", "4",
                    "--budget-usd", "5",
                ])
            self.assertEqual(code, 0)
            view = load_bundle(tmp)
            self.assertEqual(view["provenance"], SIMULATED_DRY_RUN)
            self.assertFalse(view["hardware_verified"])
            self.assertEqual(view["provider"], "Nebius Token Factory")
            self.assertEqual(view["model"], "nvidia/Nemotron-3.5-Super-VL")
            self.assertEqual(view["token_factory_base"], "https://api.tokenfactory.nebius.com/v1/")
            verdicts = [row["verdict"] for row in view["rounds"]]
            self.assertEqual(verdicts[0], "VERIFIED")
            self.assertEqual(verdicts[1], "MISMATCH")
            self.assertEqual(view["rounds"][0]["safety"]["status"], "pass")
            self.assertTrue(view["rounds"][0]["diff"])
            self.assertTrue(os.path.isfile(os.path.join(tmp, "receipts", "round-1-train.json")))
            self.assertTrue(os.path.isfile(os.path.join(tmp, "receipts", "round-2-verify.json")))
            with open(os.path.join(tmp, "lineage.json"), encoding="utf-8") as handle:
                blob = handle.read()
            self.assertNotIn("NEBIUS_API_KEY", blob)
            self.assertNotIn("GPU MODE", blob)
            self.assertNotIn("SOL-ExecBench", blob)
            for row in view["rounds"]:
                for receipt in (row["train_receipt"], row["verify_receipt"]):
                    self.assertFalse(receipt["hardware_verified"])
                    self.assertTrue(receipt.get("nebius_job_id"))
                    self.assertIn("seed", receipt)
                    self.assertIn("steps_completed", receipt)

    def test_dry_run_smoke_is_one_call_and_one_pair(self):
        def boom(*_args, **_kwargs):
            raise AssertionError("dry-run smoke made a network call")

        with tempfile.TemporaryDirectory() as tmp:
            with patch("urllib.request.urlopen", boom), patch("socket.create_connection", boom):
                report = run_smoke_test(
                    output_dir=tmp,
                    dry_run=True,
                    budget=BudgetGuard(),
                )
            self.assertEqual(report["inference_calls"], 1)
            self.assertEqual(report["cloud_jobs"], 2)
            self.assertEqual(report["network_calls"], 0)
            self.assertEqual(report["provenance"], SIMULATED_DRY_RUN)
            self.assertFalse(report["hardware_verified"])
            self.assertFalse(report["credits_spent"])
            self.assertIn("Chart diagnosis", report["diagnosis"])
            with open(os.path.join(tmp, "receipts", "round-1-train.json"), encoding="utf-8") as handle:
                train = json.load(handle)
            with open(os.path.join(tmp, "receipts", "round-1-verify.json"), encoding="utf-8") as handle:
                verify = json.load(handle)
            self.assertFalse(train["hardware_verified"])
            self.assertFalse(verify["hardware_verified"])
            self.assertNotEqual(train["nebius_job_id"], verify["nebius_job_id"])
            self.assertEqual(train["seed"], verify["seed"])
            self.assertEqual(train["steps_completed"], verify["steps_completed"])

    def test_live_smoke_shape_uses_one_token_factory_call_and_hides_the_key(self):
        calls = []

        def fake_urlopen(request, timeout=60):
            calls.append(request)
            body = json.loads(request.data.decode("utf-8"))
            self.assertEqual(body["model"], "nvidia/Nemotron-3.5-Super-VL")
            self.assertEqual(request.full_url, "https://api.tokenfactory.nebius.com/v1/chat/completions")
            parts = body["messages"][-1]["content"]
            self.assertTrue(any(part.get("type") == "image_url" for part in parts))
            payload = {
                "choices": [{"message": {"role": "assistant", "content": "Chart looks flat."}}],
                "usage": {"prompt_tokens": 12, "completion_tokens": 4},
            }
            return _FakeResponse(json.dumps(payload))

        with tempfile.TemporaryDirectory() as tmp:
            profile = os.path.join(tmp, "config.yaml")
            with open(profile, "w", encoding="utf-8") as handle:
                handle.write("profile: unit\n")
            env = {
                "NEBIUS_API_KEY": SENTINEL,
                "NEBIUS_DRY_RUN": "0",
                "NEBIUS_GPU": "l40s",
                "NEBIUS_CONFIG": profile,
                "HOME": tmp,
            }
            worker = _FakeWorker()
            out = os.path.join(tmp, "out")
            with patch.dict(os.environ, env, clear=False), patch("urllib.request.urlopen", fake_urlopen):
                report = run_smoke_test(
                    output_dir=out,
                    dry_run=False,
                    budget=BudgetGuard(budget_usd=5),
                    environ=env,
                    which=lambda name: "/usr/bin/nebius" if name == "nebius" else None,
                    home=tmp,
                    worker=worker,
                )
            self.assertEqual(len(calls), 1)
            self.assertEqual(worker.dispatches, 2)
            self.assertEqual(report["inference_calls"], 1)
            self.assertEqual(report["cloud_jobs"], 2)
            self.assertEqual(report["provenance"], SIMULATED_DRY_RUN)
            self.assertFalse(report["hardware_verified"])
            blob = ""
            for dirpath, _dirs, files in os.walk(out):
                for name in files:
                    if not name.endswith((".json", ".svg", ".txt", ".md")):
                        continue
                    with open(os.path.join(dirpath, name), encoding="utf-8", errors="replace") as handle:
                        blob += handle.read()
            self.assertNotIn(SENTINEL, blob)
            self.assertNotIn("Bearer", blob)

    def test_live_smoke_stops_at_preflight_without_a_socket(self):
        def boom(*_args, **_kwargs):
            raise AssertionError("failed preflight still called the network")

        with tempfile.TemporaryDirectory() as tmp:
            with patch("urllib.request.urlopen", boom), patch("socket.create_connection", boom):
                with self.assertRaises(KernelEvolveError) as ctx:
                    run_smoke_test(output_dir=tmp, dry_run=False, environ={}, which=lambda _name: None, home=tmp)
            self.assertIn("preflight failed", str(ctx.exception))
            self.assertNotIn(SENTINEL, str(ctx.exception))

    def test_harness_cli_preflight_does_not_echo_the_key(self):
        env = os.environ.copy()
        env["NEBIUS_API_KEY"] = SENTINEL
        env["NEBIUS_DRY_RUN"] = "1"
        proc = subprocess.run(
            [sys.executable, HARNESS, "--preflight"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            timeout=30,
            env=env,
        )
        combined = proc.stdout + proc.stderr
        self.assertNotEqual(proc.returncode, 0)
        self.assertNotIn(SENTINEL, combined)
        self.assertIn("NEBIUS_API_KEY", combined)
        self.assertIn("ready: no", combined)


class DemoUiTests(unittest.TestCase):
    def _serve(self, directory: str):
        server = make_server("127.0.0.1", 0, directory)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        return server

    def test_dry_run_ui_serves_the_explorer_and_blocks_traversal(self):
        with tempfile.TemporaryDirectory() as tmp:
            generate_dry_run_bundle(tmp)
            server = self._serve(tmp)
            try:
                port = server.server_address[1]
                base = f"http://127.0.0.1:{port}"
                with urlopen(base + "/", timeout=5) as response:
                    html = response.read().decode("utf-8")
                self.assertIn("Why Verified GPU Kernel Evolution matters", html)
                self.assertIn('data-provenance="SIMULATED DRY-RUN"', html)
                self.assertNotIn('data-provenance="LIVE HARDWARE-VERIFIED"', html)
                self.assertIn("Nebius Token Factory", html)
                self.assertIn("nvidia/Nemotron-3.5-Super-VL", html)
                self.assertIn("https://api.tokenfactory.nebius.com/v1/", html)
                self.assertIn("9Y9 Pty Ltd", html)
                with urlopen(base + "/api/bundle", timeout=5) as response:
                    view = json.loads(response.read().decode("utf-8"))
                self.assertEqual(view["provenance"], SIMULATED_DRY_RUN)
                self.assertFalse(view["hardware_verified"])
                self.assertEqual(view["rounds"][0]["verdict"], "VERIFIED")
                self.assertEqual(view["rounds"][1]["verdict"], "MISMATCH")
                self.assertEqual(view["rounds"][0]["safety"]["status"], "pass")
                chart = view["rounds"][0]["chart"]
                self.assertTrue(chart)
                with urlopen(base + "/charts/" + chart, timeout=5) as response:
                    png = response.read()
                self.assertTrue(png.startswith(b"\x89PNG"))
                with urlopen(base + "/api/health", timeout=5) as response:
                    health = json.loads(response.read().decode("utf-8"))
                self.assertEqual(health["provenance"], SIMULATED_DRY_RUN)
                try:
                    urlopen(base + "/charts/../../lineage.json", timeout=5)
                    self.fail("traversal should not be served")
                except Exception as exc:
                    self.assertIn("404", str(exc))
            finally:
                server.shutdown()
                server.server_close()

    def test_ui_flips_the_badge_only_for_a_hardware_bundle(self):
        with tempfile.TemporaryDirectory() as tmp:
            with open(os.path.join(tmp, "lineage.json"), "w", encoding="utf-8") as handle:
                json.dump(_live_lineage(), handle)
            server = self._serve(tmp)
            try:
                port = server.server_address[1]
                with urlopen(f"http://127.0.0.1:{port}/", timeout=5) as response:
                    html = response.read().decode("utf-8")
                self.assertIn('data-provenance="LIVE HARDWARE-VERIFIED"', html)
                self.assertNotIn('data-provenance="SIMULATED DRY-RUN"', html)
                with urlopen(f"http://127.0.0.1:{port}/api/bundle", timeout=5) as response:
                    view = json.loads(response.read().decode("utf-8"))
                self.assertEqual(view["provenance"], LIVE_HARDWARE_VERIFIED)
                self.assertTrue(view["hardware_verified"])
            finally:
                server.shutdown()
                server.server_close()

    def test_chart_lookup_uses_directory_entries_only(self):
        with tempfile.TemporaryDirectory() as parent:
            bundle = os.path.join(parent, "bundle")
            os.makedirs(bundle)
            png = os.path.join(bundle, "round-0.png")
            with open(png, "wb") as handle:
                handle.write(b"\x89PNG\r\n\x1a\n")
            outside = os.path.join(parent, "secret.txt")
            with open(outside, "w", encoding="utf-8") as handle:
                handle.write("nope")
            found = safe_chart(bundle, "round-0.png")
            self.assertEqual(os.path.realpath(found), os.path.realpath(png))
            self.assertIsNone(safe_chart(bundle, "../secret.txt"))
            self.assertIsNone(safe_chart(bundle, "..%2Fsecret.txt"))
            self.assertIsNone(safe_chart(bundle, "/etc/passwd"))
            self.assertIsNone(safe_chart(bundle, "round-0.png/../../secret.txt"))
            os.symlink(outside, os.path.join(bundle, "escape.png"))
            self.assertIsNone(safe_chart(bundle, "escape.png"))

    def test_example_entrypoints_exist(self):
        self.assertTrue(os.path.isfile(HARNESS))
        self.assertTrue(os.path.isfile(UI))

    def test_archived_live_bundle_still_loads(self):
        bundle = os.path.join(ROOT, "examples", "live-l40s-bundle")
        view = load_bundle(bundle)
        self.assertEqual(view["provenance"], LIVE_HARDWARE_VERIFIED)
        self.assertTrue(view["hardware_verified"])
        self.assertEqual(view["best_speedup"], 2.6175)
        self.assertEqual(len(view["rounds"]), 111)


class PathConfinementTests(unittest.TestCase):
    def test_confine_accepts_repo_and_temp_directories(self):
        repo_bundle = os.path.join(ROOT, "examples", "live-l40s-bundle")
        self.assertEqual(
            os.path.realpath(confine_directory(repo_bundle, must_exist=True)),
            os.path.realpath(repo_bundle),
        )
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(
                os.path.realpath(confine_directory(tmp, must_exist=True)),
                os.path.realpath(tmp),
            )

    def test_confine_rejects_escape_and_root_paths(self):
        with self.assertRaises(KernelEvolveError):
            confine_directory("/etc")
        with self.assertRaises(KernelEvolveError):
            confine_directory(os.sep)
        with self.assertRaises(KernelEvolveError):
            confine_directory("bad\x00dir")
        with tempfile.TemporaryDirectory() as tmp:
            outside = os.path.join(tmp, "..", "..", "etc")
            # A traversal that resolves outside the trusted roots is rejected
            # even when the starting point itself is allowed.
            if not os.path.realpath(outside).startswith(os.path.realpath(tmp) + os.sep):
                with self.assertRaises(KernelEvolveError):
                    confine_directory(outside)

    def test_cli_rejects_output_dir_outside_trusted_roots(self):
        code = harness_main(["--dry-run", "--output-dir", "/etc", "--json"])
        self.assertEqual(code, 2)


if __name__ == "__main__":
    unittest.main()
