"""Nosana v1.0.1: evaluator packaging, 8 GB gpu-bench preset, live receipts."""
from __future__ import annotations

import base64
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "coordinator"))
sys.path.insert(0, os.path.join(ROOT, "worker"))

from nosana.config import NosanaConfig  # noqa: E402
from nosana.jobdef import assert_independent, build_job_definition  # noqa: E402
from nosana.launcher import LaunchRequest, launch  # noqa: E402
from nosana.presets import list_presets, load_preset  # noqa: E402
from nosana.schema import validate_job_definition  # noqa: E402
from nosana.simulate import extract_results  # noqa: E402
from tracks.isolation import resolve_evaluator  # noqa: E402

DOCKERFILES = {
    "gpu": os.path.join(ROOT, "worker", "nosana", "Dockerfile"),
    "cpu": os.path.join(ROOT, "worker", "nosana", "Dockerfile.cpu"),
    "kernelbench": os.path.join(ROOT, "worker", "nosana", "Dockerfile.kernelbench"),
}
GPU_BENCH_EVAL = os.path.join(ROOT, "campaigns", "gpu_bench", "evaluator.py")
ENTRY = os.path.join(ROOT, "worker", "nosana_entry.py")
PUBLISHED_GPU_IMAGE = (
    "ghcr.io/scdo-mel/scdo-autoresearch-worker-gpu@"
    "sha256:3555b6ff347b9774d43da8b4a10bcd0a3f3ec03eaacbf2baaa56483821e36b96"
)
COPY_RE = re.compile(r"^COPY\s+(\S+)\s+(\S+)\s*$")


def _parse_copies(dockerfile: str) -> list:
    copies = []
    with open(dockerfile, encoding="utf-8") as handle:
        for line in handle:
            stripped = line.strip()
            match = COPY_RE.match(stripped)
            if match:
                copies.append((match.group(1), match.group(2)))
    return copies


def _container_has_evaluator(copies: list, evaluator: str) -> bool:
    """True when a COPY places the evaluator where the in-image adapter looks."""
    expected = {
        "/opt/" + evaluator,
        "/opt/scdo/" + evaluator,
    }
    copied = {dest for src, dest in copies if src.replace("\\", "/") == evaluator}
    return bool(copied & expected)


SAMPLE_KERNEL = '''def rmsnorm(x, weight, eps=1e-6):
    try:
        import torch
        if hasattr(x, "pow"):
            variance = x.pow(2).mean(dim=-1, keepdim=True)
            return x * torch.rsqrt(variance + eps) * weight
    except Exception:
        pass
    out = []
    width = len(weight)
    for row in x:
        ms = sum(float(v) * float(v) for v in row) / float(width)
        scale = (ms + eps) ** -0.5
        out.append([float(row[i]) * scale * float(weight[i]) for i in range(width)])
    return out
'''


class PresetPackagingTests(unittest.TestCase):
    def test_every_preset_evaluator_is_copied_into_gpu_and_cpu_images(self):
        gpu_copies = _parse_copies(DOCKERFILES["gpu"])
        cpu_copies = _parse_copies(DOCKERFILES["cpu"])
        self.assertTrue(gpu_copies)
        self.assertTrue(cpu_copies)
        for name in list_presets():
            preset = load_preset(name)
            track_cfg = preset["campaign"].get("track_config") or {}
            evaluator = track_cfg.get("evaluator")
            with self.subTest(preset=name, evaluator=evaluator):
                if not evaluator:
                    # Classic autoresearch uses AUTORESEARCH_REPO/train.py, not
                    # a bundled evaluator. Live GPU demo uses gpu-bench.
                    self.assertEqual(preset["track"], "autoresearch")
                    continue
                host_path = os.path.join(ROOT, evaluator)
                self.assertTrue(os.path.isfile(host_path), host_path)
                self.assertEqual(resolve_evaluator(evaluator), os.path.realpath(host_path))
                self.assertTrue(
                    _container_has_evaluator(gpu_copies, evaluator),
                    f"{name} evaluator {evaluator} is not copied into the GPU image",
                )
                self.assertTrue(
                    _container_has_evaluator(cpu_copies, evaluator),
                    f"{name} evaluator {evaluator} is not copied into the CPU image",
                )

    def test_gpu_bench_preset_requests_8gb_and_keeps_published_digest(self):
        preset = load_preset("gpu-bench")
        self.assertEqual(preset["track"], "kernelbench")
        self.assertEqual(preset["campaign"]["track_config"]["required_vram"], 8)
        self.assertEqual(preset["campaign"]["track_config"]["evaluator"], "campaigns/gpu_bench/evaluator.py")
        self.assertEqual(preset["image"], PUBLISHED_GPU_IMAGE)
        self.assertEqual(preset["campaign"]["track_config"]["timeout"], 1200)
        self.assertNotIn("NOSANA_WALLET", json.dumps(preset))

    def test_container_layout_resolves_preset_evaluators(self):
        with tempfile.TemporaryDirectory() as tmp:
            opt = os.path.join(tmp, "opt")
            scdo = os.path.join(opt, "scdo")
            shutil.copytree(os.path.join(ROOT, "worker"), scdo)
            copies = _parse_copies(DOCKERFILES["gpu"])
            for src, dest in copies:
                if src.startswith("worker"):
                    continue
                src_path = os.path.join(ROOT, src)
                # Map image dest /opt/... onto the temp tree.
                if not dest.startswith("/opt/"):
                    continue
                rel = dest[len("/opt/"):]
                target = os.path.join(opt, rel)
                os.makedirs(os.path.dirname(target), exist_ok=True)
                shutil.copy2(src_path, target)
            env = os.environ.copy()
            env["PYTHONPATH"] = scdo
            for name in list_presets():
                preset = load_preset(name)
                evaluator = (preset["campaign"].get("track_config") or {}).get("evaluator")
                if not evaluator:
                    continue
                with self.subTest(preset=name):
                    proc = subprocess.run(
                        [
                            sys.executable, "-c",
                            "from tracks.isolation import resolve_evaluator; "
                            f"print(resolve_evaluator({evaluator!r}))",
                        ],
                        cwd=tmp,
                        env=env,
                        capture_output=True,
                        text=True,
                        timeout=15,
                    )
                    self.assertEqual(proc.returncode, 0, proc.stderr + proc.stdout)
                    resolved = proc.stdout.strip()
                    self.assertTrue(os.path.isfile(resolved), resolved)
                    self.assertTrue(
                        resolved.startswith(opt + os.sep),
                        f"{resolved} is not inside the simulated container layout",
                    )


class GpuBenchEvaluatorTests(unittest.TestCase):
    def _run_eval(self, source: str, seed: int = 42):
        with tempfile.TemporaryDirectory() as tmp:
            kernel = os.path.join(tmp, "kernel.py")
            with open(kernel, "w", encoding="utf-8") as handle:
                handle.write(source)
            env = os.environ.copy()
            env["SCDO_SEED"] = str(seed)
            env["HF_HUB_OFFLINE"] = "1"
            proc = subprocess.run(
                [sys.executable, GPU_BENCH_EVAL, kernel],
                env=env,
                capture_output=True,
                text=True,
                timeout=60,
            )
            return proc

    def test_evaluator_emits_deterministic_receipt(self):
        first = self._run_eval(SAMPLE_KERNEL)
        second = self._run_eval(SAMPLE_KERNEL)
        self.assertEqual(first.returncode, 0, first.stderr + first.stdout)
        self.assertEqual(second.returncode, 0, second.stderr + second.stdout)
        rec1 = json.loads([line for line in first.stdout.splitlines() if line.startswith("SCDO_RECEIPT:")][0].split("SCDO_RECEIPT:", 1)[1])
        rec2 = json.loads([line for line in second.stdout.splitlines() if line.startswith("SCDO_RECEIPT:")][0].split("SCDO_RECEIPT:", 1)[1])
        self.assertEqual(rec1["status"], "ok")
        self.assertTrue(rec1["correct"])
        self.assertEqual(rec1["speedup"], 1.0)
        self.assertEqual(rec1["metric_value"], rec2["metric_value"])
        self.assertEqual(rec1["checksum"], rec2["checksum"])
        self.assertEqual(rec1["content_hash"], rec2["content_hash"])
        self.assertEqual(rec1["required_vram"], 8)
        self.assertTrue(rec1["offline"])
        self.assertIn(rec1["backend"], ("cuda", "cpu-torch", "cpu-python"))

    def test_incorrect_kernel_fails(self):
        proc = self._run_eval("def rmsnorm(x, weight, eps=1e-6):\n    return x\n")
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("SCDO_RECEIPT:", proc.stdout)

    def test_live_train_and_independent_verify_match(self):
        preset = load_preset("gpu-bench")
        diff = preset["sample_diff"]
        track_config = dict(preset["campaign"]["track_config"])
        train_job = {
            "id": 11,
            "campaign_id": 3,
            "kind": "TRAIN",
            "track": "kernelbench",
            "diff": diff,
            "fixed_steps": 1,
            "seed": 42,
            "dataset_hash": preset["campaign"]["dataset_hash"],
            "timeout_seconds": 1200,
            "metric_name": "speedup",
            "metric_direction": "maximize",
            "track_config": track_config,
        }
        verify_job = dict(train_job)
        verify_job["id"] = 12
        verify_job["kind"] = "VERIFY"
        train_def = build_job_definition(train_job)
        verify_def = build_job_definition(verify_job)
        validate_job_definition(train_def)
        validate_job_definition(verify_def)
        assert_independent(train_def, verify_def)
        self.assertEqual(train_def["meta"]["system_resources"]["required_vram"], 8)
        self.assertEqual(verify_def["meta"]["system_resources"]["required_vram"], 8)
        self.assertTrue(train_def["ops"][0]["args"]["gpu"])
        blob = json.dumps(train_def)
        self.assertNotIn("SCDO_LIVE", blob)
        self.assertNotIn("SCDO_SIMULATE", blob)
        self.assertNotIn("NOSANA_WALLET", blob)
        self.assertEqual(train_def["ops"][0]["args"]["env"]["HF_HUB_OFFLINE"], "1")
        env = train_def["ops"][0]["args"]["env"]
        cfg = json.loads(env["SCDO_TRACK_CONFIG"])
        self.assertEqual(cfg["evaluator"], "campaigns/gpu_bench/evaluator.py")
        self.assertEqual(cfg["timeout"], 1200)
        decoded = json.loads(base64.b64decode(env["SCDO_TRACK_CONFIG_B64"]).decode("utf-8"))
        self.assertEqual(decoded, cfg)
        self.assertNotIn("shm_size", train_def["ops"][0]["args"])

        receipts = []
        for definition, node in ((train_def, "train-node"), (verify_def, "verify-node")):
            env = {
                "PATH": os.environ.get("PATH", ""),
                "PYTHONPATH": os.path.join(ROOT, "worker"),
                "WORKER_ALLOW_HOST_EVALUATOR": "1",
            }
            env.update(definition["ops"][0]["args"]["env"])
            env["SCDO_LIVE"] = "1"
            env["SCDO_NODE_ID"] = node
            ran = subprocess.run(
                [sys.executable, ENTRY],
                env=env,
                capture_output=True,
                text=True,
                timeout=60,
            )
            self.assertEqual(ran.returncode, 0, ran.stderr + ran.stdout)
            extracted = extract_results(ran.stdout, definition["ops"][0]["results"])
            receipt = json.loads(extracted["scdo_receipt"])
            self.assertEqual(receipt["status"], "ok")
            self.assertFalse(receipt["dry_run"])
            self.assertEqual(receipt["backend"], "nosana")
            self.assertEqual(receipt["node_id"], node)
            receipts.append(receipt)
        self.assertEqual(receipts[0]["metric_value"], receipts[1]["metric_value"])
        self.assertEqual(receipts[0]["diff_sha256"], receipts[1]["diff_sha256"])
        self.assertEqual(receipts[0]["job_kind"], "TRAIN")
        self.assertEqual(receipts[1]["job_kind"], "VERIFY")
        self.assertAlmostEqual(float(receipts[0]["metric_value"]), 1.0)


class LaunchAndLiveDefinitionTests(unittest.TestCase):
    def test_local_dry_run_launch_gpu_bench(self):
        with tempfile.TemporaryDirectory() as tmp:
            report = launch(LaunchRequest(
                preset="gpu-bench",
                local=True,
                usage_dir=tmp,
                db_path=os.path.join(tmp, "coordinator.sqlite3"),
            ))
            self.assertTrue(report["dry_run"])
            self.assertEqual(report["network_calls"], 0)
            self.assertEqual(report["preset"]["id"], "gpu-bench")
            self.assertEqual(report["verdict"], "VERIFIED")
            self.assertTrue(report["local_coordinator"])

    def test_cli_local_dry_run_and_live_job_definition(self):
        env = os.environ.copy()
        env["PYTHONPATH"] = os.path.join(ROOT, "worker")
        env.pop("NOSANA_DRY_RUN", None)
        proc = subprocess.run(
            [
                sys.executable, "-m", "nosana", "launch",
                "--local", "--preset", "gpu-bench", "--dry-run", "--json",
            ],
            cwd=ROOT,
            env=env,
            capture_output=True,
            text=True,
            timeout=60,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr + proc.stdout)
        report = json.loads(proc.stdout)
        self.assertEqual(report["mode"], "dry-run")
        self.assertEqual(report["network_calls"], 0)
        self.assertTrue(report["local_coordinator"])
        self.assertEqual(report["verdict"], "VERIFIED")

        preset = load_preset("gpu-bench")
        live_job = {
            "id": 1,
            "campaign_id": 1,
            "kind": "TRAIN",
            "track": preset["track"],
            "diff": preset["sample_diff"],
            "fixed_steps": preset["campaign"]["fixed_steps"],
            "seed": preset["campaign"]["seed"],
            "dataset_hash": preset["campaign"]["dataset_hash"],
            "timeout_seconds": preset["timeout_seconds"],
            "metric_name": preset["campaign"]["metric_name"],
            "metric_direction": preset["campaign"]["metric_direction"],
            "track_config": preset["campaign"]["track_config"],
        }
        definition = build_job_definition(live_job, NosanaConfig(image=preset["image"]))
        validate_job_definition(definition)
        self.assertEqual(definition["ops"][0]["args"]["image"], PUBLISHED_GPU_IMAGE)
        self.assertEqual(definition["meta"]["system_resources"]["required_vram"], 8)
        self.assertEqual(definition["ops"][0]["args"]["cmd"], ["python", "/opt/scdo/nosana_entry.py"])
        posted = json.dumps(definition)
        self.assertNotIn("SCDO_LIVE", posted)
        self.assertNotIn("SCDO_SIMULATE", posted)
        self.assertNotIn("PRIVATE KEY", posted)
        self.assertIn("campaigns/gpu_bench/evaluator.py", posted)


if __name__ == "__main__":
    unittest.main()
