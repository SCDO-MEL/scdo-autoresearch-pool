"""Unit tests for the GPU MODE and SOL-ExecBench kernelbench evaluators.

Fixtures under tests/fixtures/kernelbench are synthetic. They are not copies of
gpu-mode/reference-kernels or the NVIDIA SOL-ExecBench dataset.
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "worker"))
sys.path.insert(0, str(ROOT / "coordinator"))

import app as coord  # noqa: E402
from campaigns.kernelbench.gpumode_eval import evaluate as gpumode_evaluate  # noqa: E402
from campaigns.kernelbench.gpumode_eval import main as gpumode_main  # noqa: E402
from campaigns.kernelbench.problems import (  # noqa: E402
    GPUMODE_COMMIT,
    SOLEXEC_COMMIT,
    SOLEXEC_PROBLEMS,
    missing_gpumode_message,
    missing_solexec_message,
    parse_task_cases,
)
from campaigns.kernelbench.receipt import (  # noqa: E402
    REQUIRED_RECEIPT_KEYS,
    REQUIRED_TIMING_KEYS,
    aggregate_case_timings,
    build_receipt,
    empty_timing,
    geomean,
    hardware_names_match,
    mean,
    median,
    probe_hardware,
)
from campaigns.kernelbench.solexec_eval import evaluate as solexec_evaluate  # noqa: E402
from campaigns.kernelbench.solexec_eval import main as solexec_main  # noqa: E402
from campaigns.kernelbench.solexec_eval import parse_trace_payload, summarize_traces  # noqa: E402
from tracks.kernelbench import KernelBenchAdapter  # noqa: E402

FIX = ROOT / "tests" / "fixtures" / "kernelbench"
GPUMODE_ROOT = FIX / "gpumode"
GRAY_OK = GPUMODE_ROOT / "problems" / "pmpp_v3" / "grayscale_py" / "submission_ok.py"
VEC_OK = GPUMODE_ROOT / "problems" / "pmpp_v3" / "vectoradd_py" / "submission_ok.py"
SOL_DIR = FIX / "solexec" / "synthetic_rmsnorm"
SOL_OK = FIX / "solexec" / "solution_ok.py"
SOL_BAD = FIX / "solexec" / "solution_bad.py"
SOL_JSON = FIX / "solexec" / "solution_ok.json"
SOL_DPS = FIX / "solexec" / "solution_dps.json"
SOL_CUDA = FIX / "solexec" / "solution_cuda.json"
FAKE_CLI = FIX / "solexec" / "fake_cli.py"
TRACE_FILE = FIX / "solexec" / "trace_passed.json"
CAMPAIGNS = [
    ROOT / "campaigns" / "kernelbench" / "scdo-kb-gpumode-grayscale-v3.json",
    ROOT / "campaigns" / "kernelbench" / "scdo-kb-gpumode-vectoradd-v3.json",
    ROOT / "campaigns" / "kernelbench" / "scdo-kb-solexec-rmsnorm-h4096.json",
]


def _receipt_from_stdout(stdout: str) -> dict:
    for line in reversed(stdout.splitlines()):
        if line.startswith("SCDO_RECEIPT: "):
            return json.loads(line[len("SCDO_RECEIPT: "):])
    raise AssertionError("no SCDO_RECEIPT line:\n" + stdout)


def _clean_env(**extra):
    env = os.environ.copy()
    for key in (
        "GPUMODE_REPO_DIR",
        "SOLEXEC_DIR",
        "SOLEXEC_BIN",
        "SCDO_PROBLEM_DIR",
        "SCDO_KB_PROBLEM",
        "SCDO_KB_MOCK",
        "SCDO_KB_CPU_FALLBACK",
        "SCDO_KB_TRACE_FILE",
        "SCDO_FAKE_CLI_MARKER",
    ):
        env.pop(key, None)
    env.update(extra)
    env["SCDO_KB_WARMUP"] = extra.get("SCDO_KB_WARMUP", "1")
    env["SCDO_KB_ITERS"] = extra.get("SCDO_KB_ITERS", "2")
    return env


class StatsAndTraceTests(unittest.TestCase):
    def test_median_mean_geomean(self):
        self.assertEqual(median([1, 3, 2]), 2)
        self.assertEqual(median([1, 2, 3, 4]), 2.5)
        self.assertEqual(mean([1, 2, 3, 4]), 2.5)
        self.assertEqual(round(geomean([2.0, 8.0]), 6), 4.0)

    def test_case_speedup_geomean(self):
        summary = aggregate_case_timings([
            {
                "correct": True,
                "speedup": 2.0,
                "reference_median_ms": 2.0,
                "reference_mean_ms": 2.0,
                "candidate_median_ms": 1.0,
                "candidate_mean_ms": 1.0,
            },
            {
                "correct": True,
                "speedup": 8.0,
                "reference_median_ms": 16.0,
                "reference_mean_ms": 16.0,
                "candidate_median_ms": 2.0,
                "candidate_mean_ms": 2.0,
            },
        ])
        self.assertEqual(round(summary["speedup"], 6), 4.0)
        self.assertEqual(round(summary["candidate_median_ms"], 6), round(geomean([1.0, 2.0]), 6))

    def test_trace_geomean_and_rejection(self):
        traces = json.loads(TRACE_FILE.read_text(encoding="utf-8"))
        summary = summarize_traces(traces)
        self.assertTrue(summary["correct"])
        self.assertEqual(round(summary["speedup"], 6), 4.0)
        self.assertEqual(summary["trace_hardware"], "NVIDIA_H100")
        self.assertEqual(round(summary["sol_score"], 6), 0.5)
        self.assertEqual(summary["timing"]["median_ms"], 1.5)

        hacked = json.loads(json.dumps(traces))
        hacked[1]["evaluation"]["status"] = "REWARD_HACK"
        hacked[1]["evaluation"]["performance"] = None
        rejected = summarize_traces(hacked)
        self.assertFalse(rejected["correct"])
        self.assertEqual(rejected["speedup"], 0.0)
        self.assertIn("REWARD_HACK", rejected["error"])

        missing = [{
            "evaluation": {
                "status": "PASSED",
                "performance": {"latency_ms": 1.0},
                "environment": {"hardware": "NVIDIA_H100"},
            }
        }]
        no_factor = summarize_traces(missing)
        self.assertFalse(no_factor["correct"])
        self.assertEqual(no_factor["speedup"], 0.0)
        self.assertIn("speedup_factor", no_factor["error"])
        self.assertIn("benchmark_reference", no_factor["error"])

        numerical = summarize_traces([{
            "evaluation": {"status": "INCORRECT_NUMERICAL", "performance": None}
        }])
        self.assertFalse(numerical["correct"])
        self.assertEqual(numerical["speedup"], 0.0)

    def test_noisy_trace_payload(self):
        payload = "compiling synthetic trace\n" + TRACE_FILE.read_text(encoding="utf-8")
        traces = parse_trace_payload(payload)
        self.assertEqual(len(traces), 2)
        self.assertEqual(summarize_traces(traces)["speedup"], 4.0)

    def test_task_yml_parser(self):
        text = (GPUMODE_ROOT / "problems" / "pmpp_v3" / "grayscale_py" / "task.yml").read_text(encoding="utf-8")
        parsed = parse_task_cases(text)
        self.assertEqual(parsed["tests"][0], {"size": 4, "seed": 11})
        self.assertEqual(len(parsed["benchmarks"]), 2)
        upstream_shape = 'tests:\n - {"size": 128, "seed": 1001}\nbenchmarks:\n - {"size": 512, "seed": 7}\n'
        parsed = parse_task_cases(upstream_shape)
        self.assertEqual(parsed["tests"], [{"size": 128, "seed": 1001}])
        self.assertEqual(parsed["benchmarks"], [{"size": 512, "seed": 7}])

    def test_hardware_name_match_rejects_spoof(self):
        self.assertTrue(hardware_names_match("NVIDIA GeForce RTX 3060", "NVIDIA_RTX_3060"))
        self.assertTrue(hardware_names_match("NVIDIA H100 80GB HBM3", "NVIDIA_H100"))
        self.assertFalse(hardware_names_match("NVIDIA GeForce RTX 3060", "NVIDIA_H100"))
        self.assertFalse(hardware_names_match("", "NVIDIA_H100"))
        self.assertFalse(hardware_names_match("NVIDIA A100", "NVIDIA_H100"))

    def test_mock_backend_cannot_claim_a_gpu(self):
        receipt = build_receipt(
            evaluator="gpumode",
            problem="grayscale_v3",
            upstream_repo="gpu-mode/reference-kernels",
            upstream_commit_pin=GPUMODE_COMMIT,
            content_hash="abc",
            correct=True,
            speedup=3.0,
            timing_backend="cpu-mock",
            gpu_name="NVIDIA GeForce RTX 3060",
            cuda_available=True,
            trace_hardware="NVIDIA_H100",
            timing=empty_timing(1, 2),
        )
        self.assertEqual(receipt["gpu_name"], "cpu-mock")
        self.assertFalse(receipt["hardware_verified"])
        self.assertEqual(receipt["speedup"], 3.0)
        self.assertIsNone(receipt["sol_score"])

        traced = build_receipt(
            evaluator="solexec",
            problem="rmsnorm_h4096",
            upstream_repo="NVIDIA/SOL-ExecBench",
            upstream_commit_pin=SOLEXEC_COMMIT,
            content_hash="abc",
            correct=True,
            speedup=4.0,
            timing_backend="sol-execbench",
            gpu_name="NVIDIA_H100",
            cuda_available=True,
            trace_file=True,
            trace_hardware="NVIDIA_H100",
            timing=empty_timing(10, 50),
        )
        self.assertEqual(traced["gpu_name"], "sol-trace-file")
        self.assertEqual(traced["timing_backend"], "sol-trace-file")
        self.assertFalse(traced["hardware_verified"])

        cuda = build_receipt(
            evaluator="gpumode",
            problem="grayscale_v3",
            upstream_repo="gpu-mode/reference-kernels",
            upstream_commit_pin=GPUMODE_COMMIT,
            content_hash="abc",
            correct=True,
            speedup=1.25,
            timing_backend="cuda-events",
            gpu_name="NVIDIA GeForce RTX 3060",
            cuda_available=True,
            timing=empty_timing(10, 20),
        )
        self.assertTrue(cuda["hardware_verified"])
        self.assertEqual(cuda["gpu_name"], "NVIDIA GeForce RTX 3060")
        self.assertEqual(cuda["timing_backend"], "cuda-events")

        matched = build_receipt(
            evaluator="solexec",
            problem="rmsnorm_h4096",
            upstream_repo="NVIDIA/SOL-ExecBench",
            upstream_commit_pin=SOLEXEC_COMMIT,
            content_hash="abc",
            correct=True,
            speedup=1.5,
            timing_backend="sol-execbench",
            gpu_name="NVIDIA GeForce RTX 3060",
            cuda_available=True,
            trace_hardware="NVIDIA_RTX_3060",
            timing=empty_timing(10, 50),
        )
        self.assertTrue(matched["hardware_verified"])
        self.assertEqual(matched["gpu_name"], "NVIDIA GeForce RTX 3060")

    def test_non_positive_speedup_is_rejected(self):
        receipt = build_receipt(
            evaluator="gpumode",
            problem="grayscale_v3",
            upstream_repo="gpu-mode/reference-kernels",
            upstream_commit_pin=GPUMODE_COMMIT,
            content_hash="abc",
            correct=True,
            speedup=0.0,
            timing_backend="cuda-events",
            gpu_name="NVIDIA GeForce RTX 3060",
            cuda_available=True,
            timing=empty_timing(1, 2),
        )
        self.assertFalse(receipt["correct"])
        self.assertEqual(receipt["speedup"], 0.0)
        self.assertFalse(receipt["hardware_verified"])


class GpuModeEvaluatorTests(unittest.TestCase):
    def test_mock_grayscale_receipt_schema(self):
        receipt = gpumode_evaluate(
            str(GRAY_OK),
            problem="grayscale_v3",
            problem_dir=str(GPUMODE_ROOT),
            mock=True,
            warmup=1,
            iterations=3,
            seed=42,
        )
        for key in REQUIRED_RECEIPT_KEYS:
            self.assertIn(key, receipt)
        for key in REQUIRED_TIMING_KEYS:
            self.assertIn(key, receipt["timing"])
        self.assertTrue(receipt["correct"], receipt)
        self.assertGreater(receipt["speedup"], 0.0)
        self.assertEqual(receipt["metric_value"], receipt["speedup"])
        self.assertEqual(receipt["score"], receipt["speedup"])
        self.assertEqual(receipt["score_kind"], "speedup")
        self.assertIsNone(receipt["sol_score"])
        self.assertEqual(receipt["content_hash"], hashlib.sha256(GRAY_OK.read_bytes()).hexdigest())
        self.assertEqual(receipt["candidate_sha256"], receipt["content_hash"])
        self.assertEqual(receipt["problem"], "grayscale_v3")
        self.assertEqual(receipt["upstream_commit_pin"], GPUMODE_COMMIT)
        self.assertIsNone(receipt["upstream_commit"])
        self.assertFalse(receipt["hardware_verified"])
        self.assertEqual(receipt["timing_backend"], "cpu-mock")
        self.assertEqual(receipt["gpu_name"], "cpu-mock")
        self.assertNotEqual(receipt["gpu_name"], "NVIDIA GeForce RTX 3060")
        self.assertEqual(receipt["timing"]["warmup"], 1)
        self.assertEqual(receipt["timing"]["iterations"], 3)
        self.assertIsNotNone(receipt["timing"]["median_ms"])
        self.assertIsNotNone(receipt["timing"]["mean_ms"])
        self.assertGreater(receipt["timing"]["reference_median_ms"], 0.0)
        self.assertEqual(receipt["seed"], 42)
        self.assertIsNone(receipt["error"])

    def test_vectoradd_and_correctness_rejection(self):
        good = gpumode_evaluate(
            str(VEC_OK),
            problem="vectoradd_v3",
            problem_dir=str(GPUMODE_ROOT),
            mock=True,
            warmup=1,
            iterations=2,
        )
        self.assertTrue(good["correct"], good)
        self.assertGreater(good["speedup"], 0.0)
        self.assertFalse(good["hardware_verified"])

        bad_text = "def custom_kernel(data):\n    return [0.0 for _ in data['a']]\n"
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "submission.py"
            path.write_text(bad_text, encoding="utf-8")
            bad = gpumode_evaluate(
                str(path),
                problem="vectoradd_v3",
                problem_dir=str(GPUMODE_ROOT),
                mock=True,
                warmup=1,
                iterations=2,
            )
        self.assertFalse(bad["correct"])
        self.assertEqual(bad["speedup"], 0.0)
        self.assertEqual(bad["metric_value"], 0.0)
        self.assertFalse(bad["hardware_verified"])
        self.assertIn("correctness", bad["error"])

        boom = "def custom_kernel(data):\n    raise RuntimeError('boom')\n"
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "submission.py"
            path.write_text(boom, encoding="utf-8")
            crashed = gpumode_evaluate(
                str(path),
                problem="grayscale_v3",
                problem_dir=str(GPUMODE_ROOT),
                mock=True,
                warmup=0,
                iterations=1,
            )
        self.assertFalse(crashed["correct"])
        self.assertEqual(crashed["speedup"], 0.0)
        self.assertIn("boom", crashed["error"])

    def test_missing_repo_instructions(self):
        message = missing_gpumode_message("grayscale_v3")
        self.assertIn("GPUMODE_REPO_DIR", message)
        self.assertIn(GPUMODE_COMMIT, message)
        self.assertIn("does not register", message)
        receipt = gpumode_evaluate(
            str(GRAY_OK),
            problem="grayscale_v3",
            problem_dir=None,
            repo_dir=None,
            mock=True,
        )
        self.assertFalse(receipt["correct"])
        self.assertEqual(receipt["speedup"], 0.0)
        self.assertFalse(receipt["hardware_verified"])
        self.assertIn("GPUMODE_REPO_DIR", receipt["error"])
        self.assertIn("5b8c7e99", receipt["error"])

    def test_cli_mock_and_missing_dir(self):
        import subprocess
        env = _clean_env()
        proc = subprocess.run(
            [sys.executable, str(ROOT / "campaigns" / "kernelbench" / "gpumode_eval.py"),
             str(GRAY_OK), "--problem", "grayscale_v3", "--problem-dir", str(GPUMODE_ROOT),
             "--mock", "--warmup", "1", "--iters", "2", "--seed", "7"],
            capture_output=True, text=True, encoding="utf-8", errors="replace", env=env, timeout=60,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr + proc.stdout)
        receipt = _receipt_from_stdout(proc.stdout)
        self.assertTrue(receipt["correct"])
        self.assertEqual(receipt["gpu_name"], "cpu-mock")
        self.assertFalse(receipt["hardware_verified"])
        self.assertEqual(receipt["seed"], 7)

        missing = subprocess.run(
            [sys.executable, str(ROOT / "campaigns" / "kernelbench" / "gpumode_eval.py"), str(GRAY_OK)],
            capture_output=True, text=True, encoding="utf-8", errors="replace", env=env, timeout=30,
        )
        self.assertEqual(missing.returncode, 2, missing.stderr + missing.stdout)
        failed = _receipt_from_stdout(missing.stdout)
        self.assertFalse(failed["hardware_verified"])
        self.assertIn("GPUMODE_REPO_DIR", failed["error"])
        code = gpumode_main([str(GRAY_OK), "--problem-dir", str(GPUMODE_ROOT), "--mock", "--warmup", "1", "--iters", "1"])
        self.assertEqual(code, 0)


class SolExecEvaluatorTests(unittest.TestCase):
    def test_mock_python_and_json_and_dps(self):
        receipt = solexec_evaluate(
            str(SOL_OK),
            problem="synthetic_rmsnorm",
            problem_dir=str(SOL_DIR),
            mock=True,
            warmup=1,
            iterations=2,
            seed=42,
        )
        for key in REQUIRED_RECEIPT_KEYS:
            self.assertIn(key, receipt)
        self.assertTrue(receipt["correct"], receipt)
        self.assertGreater(receipt["speedup"], 0.0)
        self.assertEqual(receipt["content_hash"], hashlib.sha256(SOL_OK.read_bytes()).hexdigest())
        self.assertFalse(receipt["hardware_verified"])
        self.assertEqual(receipt["timing_backend"], "cpu-mock")
        self.assertEqual(receipt["gpu_name"], "cpu-mock")
        self.assertIsNone(receipt["sol_score"])
        self.assertEqual(receipt["definition"], "synthetic_rmsnorm")
        self.assertEqual(receipt["timing"]["warmup"], 1)
        self.assertEqual(receipt["timing"]["iterations"], 2)
        self.assertIsNotNone(receipt["timing"]["median_ms"])
        self.assertIsNotNone(receipt["timing"]["mean_ms"])

        as_json = solexec_evaluate(
            str(SOL_JSON),
            problem="rmsnorm_h4096",
            problem_dir=str(SOL_DIR),
            mock=True,
            warmup=1,
            iterations=2,
        )
        self.assertTrue(as_json["correct"], as_json)
        self.assertEqual(as_json["problem"], "rmsnorm_h4096")
        self.assertFalse(as_json["hardware_verified"])

        dps = solexec_evaluate(
            str(SOL_DPS),
            problem="synthetic_rmsnorm",
            problem_dir=str(SOL_DIR),
            mock=True,
            warmup=1,
            iterations=2,
        )
        self.assertTrue(dps["correct"], dps)
        self.assertEqual(dps["timing_backend"], "cpu-mock")

    def test_correctness_rejection_and_cuda_source(self):
        bad = solexec_evaluate(
            str(SOL_BAD),
            problem="synthetic_rmsnorm",
            problem_dir=str(SOL_DIR),
            mock=True,
            warmup=1,
            iterations=2,
        )
        self.assertFalse(bad["correct"])
        self.assertEqual(bad["speedup"], 0.0)
        self.assertFalse(bad["hardware_verified"])
        self.assertIn("correctness", bad["error"])

        cuda = solexec_evaluate(
            str(SOL_CUDA),
            problem="synthetic_rmsnorm",
            problem_dir=str(SOL_DIR),
            mock=True,
            warmup=1,
            iterations=1,
        )
        self.assertFalse(cuda["correct"])
        self.assertEqual(cuda["speedup"], 0.0)
        self.assertFalse(cuda["hardware_verified"])
        self.assertEqual(cuda["gpu_name"], "cpu-mock")
        self.assertIn("sol-execbench CLI", cuda["error"])
        self.assertNotIn("NVIDIA_H100", cuda["gpu_name"] or "")

    def test_missing_checkout_and_trace_file(self):
        self.assertEqual(SOLEXEC_PROBLEMS["rmsnorm_h4096"], "examples/triton/rmsnorm")
        message = missing_solexec_message("rmsnorm_h4096")
        self.assertIn("SOLEXEC_DIR", message)
        self.assertIn(SOLEXEC_COMMIT, message)
        self.assertIn("HuggingFace", message)
        self.assertIn("does not submit", message)
        missing = solexec_evaluate(str(SOL_OK), problem="rmsnorm_h4096", problem_dir=None, repo_dir=None, mock=True)
        self.assertFalse(missing["correct"])
        self.assertFalse(missing["hardware_verified"])
        self.assertIn("08f66938", missing["error"])

        traced = solexec_evaluate(
            str(SOL_OK),
            problem="rmsnorm_h4096",
            trace_file=str(TRACE_FILE),
            warmup=10,
            iterations=50,
        )
        self.assertTrue(traced["correct"], traced)
        self.assertEqual(traced["speedup"], 4.0)
        self.assertEqual(traced["timing"]["median_ms"], 1.5)
        self.assertEqual(traced["timing"]["mean_ms"], 1.5)
        self.assertEqual(traced["trace_hardware"], "NVIDIA_H100")
        self.assertEqual(traced["gpu_name"], "sol-trace-file")
        self.assertEqual(traced["timing_backend"], "sol-trace-file")
        self.assertFalse(traced["hardware_verified"])
        self.assertEqual(traced["sol_score"], 0.5)
        self.assertNotEqual(traced["gpu_name"], "NVIDIA_H100")

    def test_cli_paths(self):
        import subprocess
        env = _clean_env()
        proc = subprocess.run(
            [sys.executable, str(ROOT / "campaigns" / "kernelbench" / "solexec_eval.py"),
             str(SOL_BAD), "--problem-dir", str(SOL_DIR), "--problem", "synthetic_rmsnorm",
             "--mock", "--warmup", "1", "--iters", "1"],
            capture_output=True, text=True, encoding="utf-8", errors="replace", env=env, timeout=60,
        )
        self.assertEqual(proc.returncode, 1, proc.stderr + proc.stdout)
        bad = _receipt_from_stdout(proc.stdout)
        self.assertFalse(bad["correct"])
        self.assertEqual(bad["speedup"], 0.0)

        missing = subprocess.run(
            [sys.executable, str(ROOT / "campaigns" / "kernelbench" / "solexec_eval.py"), str(SOL_OK)],
            capture_output=True, text=True, encoding="utf-8", errors="replace", env=env, timeout=30,
        )
        self.assertEqual(missing.returncode, 2)
        self.assertIn("SOLEXEC_DIR", _receipt_from_stdout(missing.stdout)["error"])

        with tempfile.TemporaryDirectory() as tmp:
            marker = Path(tmp) / "called"
            mock_env = _clean_env(
                SOLEXEC_BIN=str(FAKE_CLI),
                SCDO_FAKE_CLI_MARKER=str(marker),
                PATH=tmp,
            )
            mocked = subprocess.run(
                [sys.executable, str(ROOT / "campaigns" / "kernelbench" / "solexec_eval.py"),
                 str(SOL_OK), "--problem-dir", str(SOL_DIR), "--mock", "--warmup", "1", "--iters", "1"],
                capture_output=True, text=True, encoding="utf-8", errors="replace", env=mock_env, timeout=60,
            )
            self.assertEqual(mocked.returncode, 0, mocked.stderr + mocked.stdout)
            self.assertFalse(marker.exists())
            self.assertEqual(_receipt_from_stdout(mocked.stdout)["timing_backend"], "cpu-mock")

            called = subprocess.run(
                [sys.executable, str(ROOT / "campaigns" / "kernelbench" / "solexec_eval.py"),
                 str(SOL_OK), "--problem-dir", str(SOL_DIR), "--problem", "rmsnorm_h4096"],
                capture_output=True, text=True, encoding="utf-8", errors="replace", env=mock_env, timeout=60,
            )
            self.assertEqual(called.returncode, 0, called.stderr + called.stdout)
            self.assertTrue(marker.exists())
            cli_receipt = _receipt_from_stdout(called.stdout)
            self.assertEqual(cli_receipt["speedup"], 4.0)
            self.assertEqual(cli_receipt["timing_backend"], "sol-execbench")
            self.assertEqual(cli_receipt["trace_hardware"], "NVIDIA_H100")
            self.assertEqual(cli_receipt["timing"]["median_ms"], 1.5)
            local = probe_hardware()
            local_name = local.get("gpu_name") or local.get("detected_gpu_name") or ""
            if hardware_names_match(local_name, "NVIDIA_H100") and (local.get("cuda_available") or local.get("detected_gpu_name")):
                self.assertTrue(cli_receipt["hardware_verified"])
                self.assertEqual(cli_receipt["gpu_name"], local_name)
            else:
                self.assertFalse(cli_receipt["hardware_verified"])
                self.assertNotEqual(cli_receipt["gpu_name"], "NVIDIA_H100")
                self.assertEqual(cli_receipt["gpu_name"], "sol-execbench-unverified")

        fallback_env = _clean_env(PATH=tempfile.mkdtemp())
        fallback = subprocess.run(
            [sys.executable, str(ROOT / "campaigns" / "kernelbench" / "solexec_eval.py"),
             str(SOL_OK), "--problem-dir", str(SOL_DIR), "--cpu-fallback", "--warmup", "1", "--iters", "2"],
            capture_output=True, text=True, encoding="utf-8", errors="replace", env=fallback_env, timeout=60,
        )
        self.assertEqual(fallback.returncode, 0, fallback.stderr + fallback.stdout)
        fb = _receipt_from_stdout(fallback.stdout)
        self.assertTrue(fb["correct"])
        self.assertEqual(fb["timing_backend"], "cpu-fallback")
        self.assertEqual(fb["gpu_name"], "cpu-fallback")
        self.assertFalse(fb["hardware_verified"])
        self.assertEqual(solexec_main([
            str(SOL_OK), "--problem-dir", str(SOL_DIR), "--mock", "--warmup", "1", "--iters", "1",
        ]), 0)


class CampaignAndAdapterTests(unittest.TestCase):
    def test_campaign_configs_register(self):
        names = set()
        for path in CAMPAIGNS:
            body = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(body["audit_rate"], 1.0)
            self.assertEqual(body["eps"], 0.1)
            self.assertGreaterEqual(body["eps"], 0.05)
            self.assertNotEqual(body["eps"], 1e-6)
            guidance = body["track_config"]["timing_eps_guidance"]
            self.assertIn("1e-6", guidance)
            self.assertIn("Do not use", guidance)
            self.assertIn("absolute", guidance.lower())
            self.assertEqual(body["track"], "kernelbench")
            self.assertEqual(body["metric_direction"], "maximize")
            names.add(body["name"])
            store = coord.Store(":memory:", rng=random.Random(0))
            try:
                created = store.create_campaign(body)
            finally:
                store.close()
            self.assertEqual(created["audit_rate"], 1.0)
            self.assertEqual(created["eps"], 0.1)
            self.assertEqual(created["track_config"]["problem"], body["track_config"]["problem"])
            self.assertTrue(created["track_config"]["raw_file"])
        self.assertEqual(len(names), 3)

    def test_adapter_mock_verify_and_reject(self):
        adapter = KernelBenchAdapter()
        src = GRAY_OK.read_text(encoding="utf-8")
        job = {
            "id": 11,
            "kind": "TRAIN",
            "diff": src,
            "diff_sha256": hashlib.sha256(src.encode()).hexdigest(),
            "fixed_steps": 1,
            "seed": 42,
            "track": "kernelbench",
            "metric_name": "speedup",
            "metric_direction": "maximize",
            "track_config": {
                "target_file": "submission.py",
                "evaluator": "campaigns/kernelbench/gpumode_eval.py",
                "raw_file": True,
                "timeout": 60,
                "problem": "grayscale_v3",
                "problem_dir": str(GPUMODE_ROOT),
                "env": {"SCDO_KB_MOCK": "1", "SCDO_KB_WARMUP": "1", "SCDO_KB_ITERS": "2"},
            },
        }
        previous = os.getcwd()
        tmp = tempfile.mkdtemp()
        os.chdir(tmp)
        try:
            receipt = adapter.run(job, {
                "python": sys.executable, "dry_run": False, "timeout": 60,
                "allow_host_evaluator": True,
            })
        finally:
            os.chdir(previous)
        self.assertEqual(receipt["status"], "ok", receipt)
        self.assertTrue(receipt["correct"])
        self.assertGreater(receipt["speedup"], 0.0)
        self.assertEqual(receipt["problem"], "grayscale_v3")
        self.assertFalse(receipt["hardware_verified"])
        self.assertEqual(receipt["timing_backend"], "cpu-mock")
        self.assertEqual(receipt["gpu_name"], "cpu-mock")
        self.assertEqual(receipt["content_hash"], hashlib.sha256(src.encode()).hexdigest())
        self.assertEqual(receipt["track"], "kernelbench")
        self.assertEqual(receipt["metric_name"], "speedup")
        self.assertFalse(receipt.get("dry_run"))

        wrong = GRAY_OK.read_text(encoding="utf-8")
        bad_job = dict(job)
        bad_job["id"] = 12
        bad_job["diff"] = wrong
        bad_job["track_config"] = dict(job["track_config"])
        bad_job["track_config"]["problem"] = "vectoradd_v3"
        rejected = adapter.run(bad_job, {
            "python": sys.executable, "dry_run": False, "timeout": 60,
            "allow_host_evaluator": True,
        })
        self.assertEqual(rejected["status"], "failed", rejected)
        self.assertFalse(rejected["correct"])
        self.assertEqual(rejected["speedup"], 0.0)
        self.assertEqual(rejected["metric_value"], 0.0)

        sol_src = SOL_OK.read_text(encoding="utf-8")
        sol_job = {
            "id": 13,
            "kind": "VERIFY",
            "diff": sol_src,
            "diff_sha256": hashlib.sha256(sol_src.encode()).hexdigest(),
            "fixed_steps": 1,
            "seed": 42,
            "track": "kernelbench",
            "metric_name": "speedup",
            "metric_direction": "maximize",
            "track_config": {
                "target_file": "solution.py",
                "evaluator": "campaigns/kernelbench/solexec_eval.py",
                "raw_file": True,
                "timeout": 60,
                "problem": "rmsnorm_h4096",
                "problem_dir": str(SOL_DIR),
                "env": {"SCDO_KB_MOCK": "1", "SCDO_KB_WARMUP": "1", "SCDO_KB_ITERS": "2"},
            },
        }
        sol_receipt = adapter.run(sol_job, {
            "python": sys.executable, "dry_run": False, "timeout": 60,
            "allow_host_evaluator": True,
        })
        self.assertEqual(sol_receipt["status"], "ok", sol_receipt)
        self.assertTrue(sol_receipt["correct"])
        self.assertEqual(sol_receipt["problem"], "rmsnorm_h4096")
        self.assertEqual(sol_receipt["definition"], "synthetic_rmsnorm")
        self.assertFalse(sol_receipt["hardware_verified"])
        self.assertEqual(sol_receipt["candidate_sha256"], hashlib.sha256(sol_src.encode()).hexdigest())

    def test_sources_do_not_vendor_upstream_problems(self):
        banned = (
            "make_match_reference",
            "DeterministicContext",
            "POPCORN_FD",
            "huggingface.co/datasets/nvidia/SOL-ExecBench",
            "inv_rms",
        )
        roots = [ROOT / "campaigns" / "kernelbench", FIX]
        blobs = []
        for root in roots:
            for path in root.rglob("*"):
                if path.suffix.lower() in {".py", ".md", ".json", ".yml", ".yaml", ".jsonl"}:
                    blobs.append(path.read_text(encoding="utf-8"))
        text = "\n".join(blobs)
        for token in banned:
            self.assertNotIn(token, text)
        self.assertIn(GPUMODE_COMMIT, (ROOT / "campaigns" / "kernelbench" / "problems.py").read_text(encoding="utf-8"))
        self.assertIn(SOLEXEC_COMMIT, (ROOT / "campaigns" / "kernelbench" / "problems.py").read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
