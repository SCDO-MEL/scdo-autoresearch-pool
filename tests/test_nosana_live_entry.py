"""Live Nosana container entry: SCDO_LIVE execution, hash checks, refusal."""
from __future__ import annotations

import base64
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "worker"))

from nosana.jobdef import build_job_definition  # noqa: E402
from nosana.schema import validate_job_definition  # noqa: E402
from nosana.simulate import extract_results  # noqa: E402

ENTRY = os.path.join(ROOT, "worker", "nosana_entry.py")
KB_EVAL = os.path.join(ROOT, "tests", "fixtures", "kernelbench_eval.py")
OE_EVAL = os.path.join(ROOT, "tests", "fixtures", "openevolve_eval.py")
DOCKERFILE = os.path.join(ROOT, "worker", "nosana", "Dockerfile")
DOCKERFILE_KB = os.path.join(ROOT, "worker", "nosana", "Dockerfile.kernelbench")
DOCKERFILE_CPU = os.path.join(ROOT, "worker", "nosana", "Dockerfile.cpu")
PINNED_PYTORCH_FROM = re.compile(
    r"^FROM pytorch/pytorch:[^\s@]+@sha256:[0-9a-f]{64}$",
    re.MULTILINE,
)

UPSTREAM_TRAIN_SNIPPET = """from prepare import MAX_SEQ_LEN, TIME_BUDGET, Tokenizer, make_dataloader, evaluate_bpb
torch.manual_seed(42)
torch.cuda.manual_seed(42)
step = 0
while True:
    progress = min(total_training_time / TIME_BUDGET, 1.0)
    step += 1
    if step > 10 and total_training_time >= TIME_BUDGET:
        break
"""


def _job(track="kernelbench", **overrides):
    body = {
        "id": 4,
        "campaign_id": 2,
        "kind": "TRAIN",
        "track": track,
        "diff": "def kernel(x):\n    return [v * v for v in x]\n",
        "fixed_steps": 1,
        "seed": 42,
        "dataset_hash": "ds-live",
        "timeout_seconds": 60,
        "track_config": {},
    }
    body.update(overrides)
    return body


def _run_entry(env, timeout=30):
    merged = {"PATH": os.environ.get("PATH", ""), "PYTHONPATH": os.path.join(ROOT, "worker")}
    merged.update(env)
    return subprocess.run(
        [sys.executable, ENTRY],
        env=merged,
        capture_output=True,
        text=True,
        timeout=timeout,
    )


class LiveEntryTests(unittest.TestCase):
    def test_refuses_when_neither_live_nor_simulate(self):
        definition = build_job_definition(_job())
        env = dict(definition["ops"][0]["args"]["env"])
        refused = _run_entry(env)
        self.assertEqual(refused.returncode, 2, refused.stderr)
        self.assertIn("SCDO_SIMULATE", refused.stderr)
        self.assertIn("SCDO_LIVE", refused.stderr)
        self.assertEqual(refused.stdout, "")

    def test_simulate_still_emits_dry_run_receipt(self):
        definition = build_job_definition(_job())
        env = dict(definition["ops"][0]["args"]["env"])
        env["SCDO_SIMULATE"] = "1"
        env["SCDO_NODE_ID"] = "sim-node"
        ran = _run_entry(env)
        self.assertEqual(ran.returncode, 0, ran.stderr)
        extracted = extract_results(ran.stdout, definition["ops"][0]["results"])
        receipt = json.loads(extracted["scdo_receipt"])
        self.assertTrue(receipt["dry_run"])
        self.assertEqual(receipt["backend"], "nosana")

    def test_job_definition_never_sets_live_or_simulate(self):
        definition = build_job_definition(_job(track="openevolve", diff="def solve(n):\n    return n * (n - 1) // 2\n"))
        blob = json.dumps(definition)
        self.assertNotIn("SCDO_SIMULATE", blob)
        self.assertNotIn("SCDO_LIVE", blob)
        env = definition["ops"][0]["args"]["env"]
        self.assertIn("SCDO_TRACK_CONFIG", env)
        self.assertIn("SCDO_TRACK_CONFIG_B64", env)
        self.assertNotIn("SCDO_LIVE", env)

    def test_live_kernelbench_runs_adapter_and_prints_parseable_logs(self):
        job = _job(track_config={
            "raw_file": True,
            "evaluator": KB_EVAL,
            "target_file": "kernel.py",
        })
        definition = build_job_definition(job)
        env = dict(definition["ops"][0]["args"]["env"])
        env["SCDO_LIVE"] = "1"
        env["SCDO_NODE_ID"] = "live-kb-node"
        env["WORKER_ALLOW_HOST_EVALUATOR"] = "1"
        ran = _run_entry(env)
        self.assertEqual(ran.returncode, 0, ran.stderr + ran.stdout)
        extracted = extract_results(ran.stdout, definition["ops"][0]["results"])
        receipt = json.loads(extracted["scdo_receipt"])
        self.assertEqual(receipt["status"], "ok")
        self.assertFalse(receipt["dry_run"])
        self.assertEqual(receipt["backend"], "nosana")
        self.assertEqual(receipt["node_id"], "live-kb-node")
        self.assertEqual(receipt["diff_sha256"], env["SCDO_DIFF_SHA256"])
        self.assertGreater(float(receipt["metric_value"]), 0.0)

    def test_live_openevolve_runs_adapter(self):
        job = _job(
            track="openevolve",
            diff="def solve(n):\n    return n * (n - 1) // 2\n",
            track_config={
                "raw_file": True,
                "evaluator": OE_EVAL,
                "target_file": "program.py",
            },
        )
        definition = build_job_definition(job)
        env = dict(definition["ops"][0]["args"]["env"])
        env["SCDO_LIVE"] = "1"
        env["SCDO_NODE_ID"] = "live-oe-node"
        env["WORKER_ALLOW_HOST_EVALUATOR"] = "1"
        ran = _run_entry(env)
        self.assertEqual(ran.returncode, 0, ran.stderr + ran.stdout)
        receipt = json.loads(extract_results(ran.stdout, definition["ops"][0]["results"])["scdo_receipt"])
        self.assertFalse(receipt["dry_run"])
        self.assertEqual(receipt["track"], "openevolve")
        self.assertEqual(receipt["steps_completed"], 1)

    def test_live_kernelbench_refuses_without_host_evaluator_opt_in(self):
        job = _job(track_config={
            "raw_file": True,
            "evaluator": KB_EVAL,
            "target_file": "kernel.py",
        })
        definition = build_job_definition(job)
        env = dict(definition["ops"][0]["args"]["env"])
        env["SCDO_LIVE"] = "1"
        env["SCDO_NODE_ID"] = "live-kb-node"
        ran = _run_entry(env)
        self.assertEqual(ran.returncode, 1, ran.stdout)
        self.assertIn("WORKER_ALLOW_HOST_EVALUATOR", ran.stderr)
        self.assertEqual(ran.stdout, "")

    def test_live_rejects_hash_mismatch(self):
        definition = build_job_definition(_job())
        env = dict(definition["ops"][0]["args"]["env"])
        env["SCDO_LIVE"] = "1"
        env["SCDO_DIFF_B64"] = base64.b64encode(b"tampered").decode("ascii")
        ran = _run_entry(env)
        self.assertEqual(ran.returncode, 1, ran.stdout)
        self.assertIn("SCDO_DIFF_SHA256", ran.stderr)
        self.assertEqual(ran.stdout, "")

    def test_live_autoresearch_uses_fixed_step_runner_dry_switch(self):
        with tempfile.TemporaryDirectory() as tmp:
            with open(os.path.join(tmp, "train.py"), "w", encoding="utf-8") as handle:
                handle.write(UPSTREAM_TRAIN_SNIPPET)
            job = _job(
                track="autoresearch",
                diff="",
                fixed_steps=16,
                dataset_hash="ds-ar",
            )
            definition = build_job_definition(job)
            env = dict(definition["ops"][0]["args"]["env"])
            env["SCDO_LIVE"] = "1"
            env["AUTORESEARCH_REPO"] = tmp
            env["AUTORESEARCH_DRY_RUN"] = "1"
            env["SCDO_NODE_ID"] = "live-ar-node"
            ran = _run_entry(env, timeout=60)
            self.assertEqual(ran.returncode, 0, ran.stderr + ran.stdout)
            receipt = json.loads(extract_results(ran.stdout, definition["ops"][0]["results"])["scdo_receipt"])
            self.assertFalse(receipt["dry_run"])
            self.assertEqual(receipt["steps_completed"], 16)
            self.assertEqual(receipt["node_id"], "live-ar-node")
            self.assertAlmostEqual(float(receipt["metric_value"]), 0.9979)

    def test_live_autoresearch_native_requires_unsandboxed_opt_in(self):
        with tempfile.TemporaryDirectory() as tmp:
            with open(os.path.join(tmp, "train.py"), "w", encoding="utf-8") as handle:
                handle.write(UPSTREAM_TRAIN_SNIPPET)
            job = _job(
                track="autoresearch",
                diff="",
                fixed_steps=16,
                dataset_hash="ds-ar",
            )
            definition = build_job_definition(job)
            env = dict(definition["ops"][0]["args"]["env"])
            env["SCDO_LIVE"] = "1"
            env["AUTORESEARCH_REPO"] = tmp
            env["SCDO_NODE_ID"] = "live-ar-node"
            ran = _run_entry(env, timeout=30)
            self.assertEqual(ran.returncode, 1, ran.stdout)
            self.assertIn("WORKER_ALLOW_UNSANDBOXED", ran.stderr)
            self.assertEqual(ran.stdout, "")

    def test_schema_rejects_live_flag_in_posted_json(self):
        definition = build_job_definition(_job())
        definition["ops"][0]["args"]["env"]["SCDO_LIVE"] = "1"
        definition["global"]["env"]["SCDO_LIVE"] = "1"
        with self.assertRaises(Exception) as ctx:
            validate_job_definition(definition)
        self.assertIn("SCDO_LIVE", str(ctx.exception))


class DockerfileContractTests(unittest.TestCase):
    def _read(self, path):
        with open(path, encoding="utf-8") as handle:
            return handle.read()

    def test_dockerfiles_pin_base_bake_live_and_omit_secrets(self):
        for path in (DOCKERFILE, DOCKERFILE_KB):
            text = self._read(path)
            from_lines = [
                line.strip()
                for line in text.splitlines()
                if line.startswith("FROM ")
            ]
            self.assertEqual(len(from_lines), 1, path)
            self.assertRegex(from_lines[0], PINNED_PYTORCH_FROM, path)
            self.assertIn("SCDO_LIVE=1", text)
            self.assertIn("WORKER_ALLOW_HOST_EVALUATOR=1", text)
            self.assertIn("WORKER_ALLOW_UNSANDBOXED=1", text)
            self.assertNotIn("SCDO_SIMULATE=1", text)
            self.assertNotIn("ENV SCDO_SIMULATE", text)
            self.assertNotIn("NOSANA_WALLET", text)
            self.assertNotIn("PRIVATE KEY", text)
            self.assertIn("nosana_entry.py", text)
            self.assertIn("PYTHONPATH=/opt/scdo", text)
        gpu = self._read(DOCKERFILE)
        self.assertIn("/opt/tests/fixtures/openevolve_eval.py", gpu)
        self.assertIn("/opt/tests/fixtures/kernelbench_eval.py", gpu)
        self.assertIn("/opt/campaigns/gpu_bench/evaluator.py", gpu)
        kb = self._read(DOCKERFILE_KB)
        self.assertIn("campaigns/kernelbench", kb)
        self.assertNotIn("reference-kernels", kb.split("COPY")[-1] if "COPY" in kb else kb)

    def test_cpu_smoke_dockerfile_pins_base_and_omits_live_and_secrets(self):
        text = self._read(DOCKERFILE_CPU)
        self.assertIn(
            "FROM python:3.12-slim-bookworm@sha256:632b142d1919e68b62ff253ce73cec78dc0ea7ae7809f096f50e36311ac3d0b2",
            text,
        )
        self.assertIn("PYTHONPATH=/opt/scdo", text)
        self.assertIn("nosana_entry.py", text)
        self.assertNotIn("SCDO_LIVE=1", text)
        self.assertNotIn("ENV SCDO_SIMULATE", text)
        self.assertNotIn("NOSANA_WALLET", text)
        self.assertNotIn("PRIVATE KEY", text)
        self.assertNotIn("pytorch/pytorch", text)
        self.assertIn("/opt/tests/fixtures/openevolve_eval.py", text)
        self.assertIn("/opt/tests/fixtures/kernelbench_eval.py", text)
        self.assertIn("/opt/campaigns/gpu_bench/evaluator.py", text)


if __name__ == "__main__":
    unittest.main()
