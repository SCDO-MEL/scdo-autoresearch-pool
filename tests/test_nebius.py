"""Nebius GPU worker backend: job specs, dry-run, and coordinator fit.

Covers schema generation, TRAIN + independent VERIFY in dry-run/mock mode,
secret rejection, track compatibility, CLI dispatch (no network), and
error handling.
"""
from __future__ import annotations

import base64
import copy
import hashlib
import json
import os
import random
import subprocess
import sys
import tempfile
import unittest
from dataclasses import replace
from unittest.mock import patch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "coordinator"))
sys.path.insert(0, os.path.join(ROOT, "worker"))

import app as coord  # noqa: E402
from tracks import ALL_TRACKS  # noqa: E402

from nebius import (  # noqa: E402
    NebiusBackend,
    NebiusConfig,
    assert_independent,
    build_job_spec,
    compare_receipts,
    config_from_env,
)
from nebius.cli import main  # noqa: E402
from nebius.cli_dispatch import CliNebiusDispatcher, build_create_argv  # noqa: E402
from nebius.config import validate_config_path  # noqa: E402
from nebius.demo import run_demo  # noqa: E402
from nebius.errors import NebiusError  # noqa: E402
from nebius.mock import MockNebiusCloud  # noqa: E402
from nebius.profiles import PROFILES  # noqa: E402
from nebius.schema import validate_job_spec  # noqa: E402
from nebius.simulate import extract_receipt  # noqa: E402

ENTRY = os.path.join(ROOT, "worker", "nebius_entry.py")
DEMO = os.path.join(ROOT, "examples", "nebius_dry_run_demo.py")
NOSANA_DEMO = os.path.join(ROOT, "examples", "nosana_dry_run_demo.py")


def _job(track="autoresearch", kind="TRAIN", job_id=1, **overrides):
    body = {
        "id": job_id,
        "campaign_id": 7,
        "kind": kind,
        "track": track,
        "diff": "--- a/train.py\n+++ b/train.py\n@@ -1 +1 @@\n-old\n+new\n",
        "fixed_steps": 300 if str(track).startswith("autoresearch") else 1,
        "seed": 42,
        "dataset_hash": f"ds-{track}",
        "timeout_seconds": 3600,
        "track_config": {},
    }
    body.update(overrides)
    return body


def _clean_env():
    kept = {key: value for key, value in os.environ.items() if not key.startswith("NEBIUS_")}
    return patch.dict(os.environ, kept, clear=True)


class SchemaAndBuilderTests(unittest.TestCase):
    def test_train_spec_matches_serverless_job_schema(self):
        spec = build_job_spec(_job(), NebiusConfig(dry_run=True))
        validate_job_spec(spec)
        self.assertEqual(spec["version"], "0.1")
        self.assertTrue(spec["name"].startswith("scdo-train-1-"))
        self.assertEqual(spec["image"], "docker.io/scdo/autoresearch-worker:v1")
        self.assertEqual(spec["container_command"], "python")
        self.assertEqual(spec["args"], "/opt/scdo/nebius_entry.py")
        self.assertEqual(spec["gpu"], "l40s")
        self.assertNotIn("cpu", spec)
        self.assertEqual(spec["timeout"], "1h")
        self.assertEqual(spec["meta"]["scdo"]["kind"], "TRAIN")
        self.assertEqual(spec["meta"]["scdo"]["schema"], "scdo-nebius-job/v1")
        self.assertTrue(spec["meta"]["scdo"]["independent"])
        self.assertNotIn("SCDO_SIMULATE", spec["env"])
        blob = json.dumps(spec)
        self.assertNotIn("NEBIUS_API_KEY", blob)
        self.assertNotIn("API_KEY", blob)

    def test_seed_steps_timeout_and_hash_are_preserved(self):
        diff = "λ delta\n"
        spec = build_job_spec(_job(diff=diff, seed=7, fixed_steps=128, timeout_seconds=90))
        scdo = spec["meta"]["scdo"]
        env = spec["env"]
        expected = hashlib.sha256(diff.encode("utf-8")).hexdigest()
        self.assertEqual(scdo["seed"], 7)
        self.assertEqual(scdo["fixed_steps"], 128)
        self.assertEqual(scdo["timeout_seconds"], 90)
        self.assertEqual(spec["timeout"], "5m")
        self.assertEqual(scdo["diff_sha256"], expected)
        self.assertEqual(env["SEED"], "7")
        self.assertEqual(base64.b64decode(env["SCDO_DIFF_B64"]).decode("utf-8"), diff)
        self.assertEqual(spec, build_job_spec(_job(diff=diff, seed=7, fixed_steps=128, timeout_seconds=90)))

    def test_verify_is_independent_replay(self):
        train_spec = build_job_spec(_job(kind="TRAIN", job_id=3))
        verify_spec = build_job_spec(_job(kind="VERIFY", job_id=9))
        assert_independent(train_spec, verify_spec)
        self.assertEqual(train_spec["env"]["SCDO_KIND"], "TRAIN")
        self.assertEqual(verify_spec["env"]["SCDO_KIND"], "VERIFY")
        self.assertNotEqual(train_spec["name"], verify_spec["name"])
        self.assertEqual(train_spec["meta"]["scdo"]["diff_sha256"], verify_spec["meta"]["scdo"]["diff_sha256"])
        blob = json.dumps({"train": train_spec, "verify": verify_spec})
        self.assertNotIn("depends_on", blob)
        self.assertNotIn("parent_job", blob)
        with self.assertRaises(NebiusError):
            assert_independent(train_spec, train_spec)

    def test_mlx_uses_cpu_selector(self):
        spec = build_job_spec(_job(track="autoresearch-mlx"))
        self.assertNotIn("gpu", spec)
        self.assertEqual(spec["cpu"], "amd:4")

    def test_profiles_cover_registered_tracks(self):
        self.assertEqual(set(PROFILES), set(ALL_TRACKS))
        backend = NebiusBackend(NebiusConfig(dry_run=True))
        for track in ALL_TRACKS:
            with self.subTest(track=track):
                train = _job(track=track, kind="TRAIN", job_id=1)
                verify = _job(track=track, kind="VERIFY", job_id=2)
                outcome = backend.run_round_trip(train, verify)
                self.assertEqual(outcome["verdict"], "VERIFIED")
                self.assertEqual(outcome["network_calls"], 0)
                self.assertFalse(outcome["train"].network)
                self.assertFalse(outcome["verify"].network)
                self.assertEqual(outcome["train"].receipt["track"], track)
                self.assertEqual(
                    outcome["train"].receipt["artifact_sha256"],
                    outcome["verify"].receipt["artifact_sha256"],
                )
                self.assertNotEqual(outcome["train"].receipt["node_id"], outcome["verify"].receipt["node_id"])
                self.assertTrue(outcome["train"].receipt["dry_run"])
                self.assertFalse(outcome["train"].receipt["hardware_verified"])
                self.assertEqual(outcome["train"].receipt["timing_backend"], "dry-run")
                self.assertEqual(outcome["train"].receipt["result_class"], "simulated")
                if track == "kernelbench":
                    self.assertIn("speedup", outcome["train"].receipt)
                    self.assertIsNone(outcome["train"].receipt["sol_score"])


class DryRunRoundTripTests(unittest.TestCase):
    def test_receipt_log_round_trip(self):
        spec = build_job_spec(_job())
        result = MockNebiusCloud("node-a").run(spec)
        receipt = extract_receipt(result.logs)
        self.assertEqual(receipt["status"], "ok")
        self.assertEqual(receipt["backend"], "nebius")
        self.assertTrue(receipt["dry_run"])
        self.assertIn("SCDO_RECEIPT:", result.logs)

    def test_mismatch_failed_and_verified(self):
        backend = NebiusBackend(NebiusConfig(dry_run=True))
        outcome = backend.run_round_trip(_job(kind="TRAIN", job_id=1), _job(kind="VERIFY", job_id=2))
        self.assertEqual(outcome["verdict"], "VERIFIED")
        forged = dict(outcome["verify"].receipt)
        forged["metric_value"] = float(forged["metric_value"]) + 0.5
        forged["val_bpb"] = forged["metric_value"]
        self.assertEqual(compare_receipts(outcome["train"].receipt, forged, 0.002), "MISMATCH")
        self.assertEqual(compare_receipts(outcome["train"].receipt, forged, 1.0), "VERIFIED")
        failed = dict(outcome["verify"].receipt)
        failed["status"] = "failed"
        self.assertEqual(compare_receipts(outcome["train"].receipt, failed, 0.1), "FAILED")
        self.assertEqual(compare_receipts(None, outcome["verify"].receipt, 0.1), "FAILED")
        with self.assertRaises(NebiusError):
            backend.run_round_trip(_job(kind="TRAIN", job_id=1), _job(kind="VERIFY", job_id=2, seed=99))

    def test_entry_script_matches_spec_and_refuses_live_fake(self):
        spec = build_job_spec(_job(track="kernelbench", fixed_steps=1))
        env = dict(spec["env"])
        env["PATH"] = os.environ.get("PATH", "")
        refused = subprocess.run(
            [sys.executable, ENTRY],
            env=env,
            capture_output=True,
            text=True,
            timeout=30,
        )
        self.assertEqual(refused.returncode, 2, refused.stderr)
        self.assertIn("SCDO_SIMULATE", refused.stderr)
        self.assertEqual(refused.stdout, "")

        env["SCDO_SIMULATE"] = "1"
        env["SCDO_NODE_ID"] = "entry-test"
        ran = subprocess.run(
            [sys.executable, ENTRY],
            env=env,
            capture_output=True,
            text=True,
            timeout=30,
        )
        self.assertEqual(ran.returncode, 0, ran.stderr)
        extracted = extract_receipt(ran.stdout)
        mock = MockNebiusCloud("entry-test").run(spec)
        self.assertEqual(extracted["artifact_sha256"], mock.receipt["artifact_sha256"])
        self.assertFalse(extracted["hardware_verified"])

    def test_dry_run_does_not_touch_network_or_subprocess(self):
        def boom(*_args, **_kwargs):
            raise AssertionError("dry-run tried to leave the process")

        backend = NebiusBackend(NebiusConfig(dry_run=True))
        with patch("subprocess.run", boom), patch("socket.create_connection", boom), patch("urllib.request.urlopen", boom):
            result = backend.dispatch(_job(), node_id="local")
            report = run_demo(["openevolve"])
        self.assertEqual(result.mode, "dry-run")
        self.assertFalse(result.network)
        self.assertIsNone(result.argv)
        self.assertEqual(report["network_calls"], 0)
        self.assertEqual(report["tracks"][0]["verdict"], "VERIFIED")

    def test_import_makes_no_network_or_cli_call(self):
        def boom(*_args, **_kwargs):
            raise AssertionError("import tried to leave the process")

        with patch("subprocess.run", boom), patch("socket.create_connection", boom), patch("urllib.request.urlopen", boom):
            import importlib
            import nebius
            importlib.reload(nebius)
            self.assertTrue(nebius.NebiusConfig().dry_run)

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
        self.assertEqual({row["track"] for row in report["tracks"]}, set(ALL_TRACKS))
        blob = json.dumps(report)
        self.assertNotIn("127.0.0.1", blob)
        self.assertNotIn("192.168.", blob)
        self.assertNotIn("localhost", blob)
        kernel = next(row for row in report["tracks"] if row["track"] == "kernelbench")
        self.assertEqual(kernel["train"]["gpu"], "l40s")
        self.assertFalse(kernel["train"]["hardware_verified"])
        self.assertNotEqual(kernel["train"]["name"], kernel["verify"]["name"])
        self.assertEqual(kernel["train"]["metric_value"], kernel["verify"]["metric_value"])
        self.assertTrue(all(row["verdict"] == "VERIFIED" and row["independent"] for row in report["tracks"]))

    def test_nosana_demo_still_runs(self):
        proc = subprocess.run(
            [sys.executable, NOSANA_DEMO, "--json"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            timeout=60,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr + proc.stdout)
        report = json.loads(proc.stdout)
        self.assertEqual(report["network_calls"], 0)
        self.assertTrue(all(row["verdict"] == "VERIFIED" for row in report["tracks"]))


class ErrorHandlingTests(unittest.TestCase):
    def test_rejects_bad_jobs(self):
        cases = [
            (_job(track="not-a-track"), "unknown track"),
            (_job(kind="train"), "kind"),
            (_job(seed=None), "seed"),
            (_job(fixed_steps=0), "fixed_steps"),
            (_job(timeout_seconds=0), "timeout"),
            (_job(dataset_hash=""), "dataset_hash"),
            (_job(diff_sha256="0" * 64), "diff_sha256"),
            (_job(id=-1), "job id"),
            (_job(track_config={"extra_env": {"API_TOKEN": "x"}}), "API_TOKEN"),
            (_job(track_config={"extra_env": {"NEBIUS_API_KEY": "x"}}), "API_KEY"),
            (_job(track_config={"image": "http://127.0.0.1/worker:v1"}), "private"),
            (_job(track_config={"image": "http://10.1.2.3/worker:v1"}), "private"),
        ]
        for job, needle in cases:
            with self.subTest(needle=needle, kind=job.get("kind"), track=job.get("track")):
                with self.assertRaises(NebiusError) as ctx:
                    build_job_spec(job)
                self.assertIn(needle, str(ctx.exception))

    def test_validator_rejects_corrupt_specs(self):
        spec = build_job_spec(_job())
        bad_version = copy.deepcopy(spec)
        bad_version["version"] = "9"
        with self.assertRaises(NebiusError):
            validate_job_spec(bad_version)

        numeric_env = copy.deepcopy(spec)
        numeric_env["env"]["SEED"] = 42
        with self.assertRaises(NebiusError):
            validate_job_spec(numeric_env)

        tampered = copy.deepcopy(spec)
        tampered["env"]["SCDO_DIFF_B64"] = base64.b64encode(b"tampered-diff").decode("ascii")
        with self.assertRaises(NebiusError) as ctx:
            validate_job_spec(tampered)
        self.assertIn("SCDO_DIFF_B64", str(ctx.exception))

        simulated = copy.deepcopy(spec)
        simulated["env"]["SCDO_SIMULATE"] = "1"
        with self.assertRaises(NebiusError) as ctx:
            validate_job_spec(simulated)
        self.assertIn("SCDO_SIMULATE", str(ctx.exception))

        secret = copy.deepcopy(spec)
        secret["env"]["API_KEY"] = "should-not-be-here"
        with self.assertRaises(NebiusError) as ctx:
            validate_job_spec(secret)
        self.assertIn("secret", str(ctx.exception))

    def test_config_defaults_and_refuses_inline_credentials(self):
        self.assertTrue(config_from_env({}).dry_run)
        self.assertEqual(config_from_env({}).gpu, "l40s")
        with self.assertRaises(NebiusError):
            config_from_env({"NEBIUS_IAM_TOKEN": "inline-token"})
        with self.assertRaises(NebiusError):
            config_from_env({"NEBIUS_SERVICE_ACCOUNT_JSON": '{"type":"service_account"}'})
        with self.assertRaises(NebiusError):
            config_from_env({"NEBIUS_PRIVATE_KEY": "not-a-real-key"})
        with self.assertRaises(NebiusError):
            validate_config_path("-----BEGIN PRIVATE KEY-----\nabc")
        with self.assertRaises(NebiusError):
            config_from_env({"NEBIUS_DRY_RUN": "maybe"})
        with self.assertRaises(NebiusError):
            config_from_env({"NEBIUS_GPU": "not-a-gpu"})
        with self.assertRaises(NebiusError):
            config_from_env({"NEBIUS_TIMEOUT_SECONDS": "0"})
        cfg = config_from_env({
            "NEBIUS_DRY_RUN": "0",
            "NEBIUS_GPU": "l40s",
            "NEBIUS_PROJECT_ID": "project-example",
            "NEBIUS_CONFIG": os.path.join("profiles", "config.yaml"),
            "NEBIUS_TIMEOUT_SECONDS": "120",
            "NEBIUS_API_KEY": "should-be-ignored-by-worker",
        })
        self.assertFalse(cfg.dry_run)
        self.assertEqual(cfg.gpu, "l40s")
        self.assertEqual(cfg.project_id, "project-example")
        self.assertFalse(hasattr(cfg, "api_key"))
        self.assertNotIn("should-be-ignored-by-worker", json.dumps(cfg.__dict__))


class CliDispatchTests(unittest.TestCase):
    def _spec(self):
        return build_job_spec(_job(timeout_seconds=90, track="kernelbench", fixed_steps=1))

    def test_live_argv_matches_documented_create_shape(self):
        spec = self._spec()
        cfg = NebiusConfig(
            dry_run=False,
            gpu="l40s",
            project_id="project-example",
            cli="nebius",
            timeout_seconds=3600,
        )
        argv = build_create_argv(spec, cfg)
        self.assertEqual(argv[:4], ["nebius", "ai", "job", "create"])
        self.assertEqual(argv[argv.index("--name") + 1], spec["name"])
        self.assertEqual(argv[argv.index("--image") + 1], spec["image"])
        self.assertEqual(argv[argv.index("--container-command") + 1], "python")
        self.assertEqual(argv[argv.index("--args") + 1], "/opt/scdo/nebius_entry.py")
        self.assertEqual(argv[argv.index("--gpu") + 1], "l40s")
        self.assertEqual(argv[argv.index("--timeout") + 1], "5m")
        self.assertEqual(argv[argv.index("--parent-id") + 1], "project-example")
        self.assertEqual(argv[argv.index("--format") + 1], "json")
        self.assertIn("--async", argv)
        self.assertNotIn("--platform", argv)
        self.assertNotIn("--registry-password", argv)
        env_flags = [argv[i + 1] for i, part in enumerate(argv) if part == "--env"]
        self.assertTrue(any(item.startswith("SCDO_KIND=TRAIN") for item in env_flags))
        self.assertFalse(any("SCDO_SIMULATE" in item for item in env_flags))
        self.assertFalse(any("API_KEY" in item for item in env_flags))

    def test_stub_post_and_dry_run_refusal(self):
        spec = self._spec()
        calls = {"n": 0, "argv": None}

        def fake_run(argv, **_kwargs):
            calls["n"] += 1
            calls["argv"] = list(argv)
            stdout = json.dumps({"resource_id": "aijob-posted-1", "status": "QUEUED"})
            return subprocess.CompletedProcess(argv, 0, stdout=stdout, stderr="")

        cfg = NebiusConfig(dry_run=False, gpu="l40s", cli="nebius")
        result = CliNebiusDispatcher().post(spec, cfg, runner=fake_run)
        self.assertEqual(result.nebius_job_id, "aijob-posted-1")
        self.assertEqual(result.state, "QUEUED")
        self.assertTrue(result.network)
        self.assertIsNone(result.receipt)
        self.assertEqual(calls["argv"][:4], ["nebius", "ai", "job", "create"])

        with self.assertRaises(NebiusError):
            CliNebiusDispatcher().post(spec, replace(cfg, dry_run=True), runner=fake_run)
        self.assertEqual(calls["n"], 1)

    def test_cli_failure_redacts_key_material(self):
        def fake_run(argv, **_kwargs):
            err = (
                "create failed\n"
                "-----BEGIN PRIVATE KEY-----\nSECRETDATA\n-----END PRIVATE KEY-----\n"
                "Authorization: Bearer tok_live_secret\n"
            )
            return subprocess.CompletedProcess(argv, 1, stdout="", stderr=err)

        cfg = NebiusConfig(dry_run=False, cli="nebius")
        with self.assertRaises(NebiusError) as ctx:
            CliNebiusDispatcher().post(self._spec(), cfg, runner=fake_run)
        text = str(ctx.exception)
        self.assertIn("create failed", text)
        self.assertNotIn("SECRETDATA", text)
        self.assertNotIn("BEGIN PRIVATE", text)
        self.assertNotIn("tok_live_secret", text)

        def missing(argv, **_kwargs):
            raise FileNotFoundError(argv[0])

        with self.assertRaises(NebiusError) as ctx:
            CliNebiusDispatcher().post(self._spec(), cfg, runner=missing)
        self.assertIn("not found", str(ctx.exception))

    def test_cli_build_validate_and_dry_post(self):
        with _clean_env(), tempfile.TemporaryDirectory() as tmp:
            out = os.path.join(tmp, "job.json")
            code = main([
                "build",
                "--track", "kernelbench",
                "--kind", "TRAIN",
                "--seed", "7",
                "--fixed-steps", "1",
                "--dataset-hash", "kb-ds",
                "--diff", "def kernel(x):\n    return x\n",
                "--timeout", "90",
                "-o", out,
            ])
            self.assertEqual(code, 0)
            with open(out, encoding="utf-8") as handle:
                spec = json.load(handle)
            self.assertEqual(spec["meta"]["scdo"]["seed"], 7)
            self.assertEqual(spec["gpu"], "l40s")
            self.assertEqual(main(["validate", "--file", out]), 0)
            self.assertEqual(main(["post", "--file", out]), 2)
            broken = os.path.join(tmp, "broken.json")
            with open(broken, "w", encoding="utf-8") as handle:
                handle.write("{not json")
            self.assertEqual(main(["validate", "--file", broken]), 2)
        self.assertEqual(main(["demo", "--track", "openevolve"]), 0)


class CoordinatorIntegrationTests(unittest.TestCase):
    def test_dry_run_receipt_verifies_on_coordinator(self):
        store = coord.Store(":memory:", rng=random.Random(0))
        backend = NebiusBackend(NebiusConfig(dry_run=True))
        try:
            specs = (
                ("autoresearch", 1.0, 32),
                ("autoresearch-mlx", 1.0, 32),
                ("kernelbench", 0.0, 1),
                ("openevolve", 0.0, 1),
            )
            for track, baseline, steps in specs:
                with self.subTest(track=track):
                    campaign = store.create_campaign({
                        "name": f"nebius-{track}",
                        "track": track,
                        "fixed_steps": steps,
                        "seed": 42,
                        "dataset_hash": f"ds-{track}",
                        "baseline_val_bpb": baseline,
                        "audit_rate": 0.0,
                        "eps": 1e-6,
                    })
                    store.create_job({
                        "campaign_id": campaign["id"],
                        "diff": f"candidate-{track}\n",
                    })
                    leased = store.lease({
                        "worker_id": f"{track}-train",
                        "operator": f"op-{track}-a",
                        "tracks": [track],
                    })
                    job = leased["job"]
                    self.assertEqual(job["kind"], "TRAIN")
                    train = backend.dispatch(job, node_id=f"{track}-train-node")
                    self.assertFalse(train.network)
                    posted = store.submit_result(job["id"], {
                        "worker_id": f"{track}-train",
                        "receipt": train.receipt,
                    })
                    self.assertEqual(posted["status"], "VERIFYING", posted)
                    verified = store.lease({
                        "worker_id": f"{track}-verify",
                        "operator": f"op-{track}-b",
                        "tracks": [track],
                    })
                    vjob = verified["job"]
                    self.assertEqual(vjob["kind"], "VERIFY")
                    assert_independent(backend.build(job), backend.build(vjob))
                    verify = backend.dispatch(vjob, node_id=f"{track}-verify-node")
                    done = store.submit_result(vjob["id"], {
                        "worker_id": f"{track}-verify",
                        "receipt": verify.receipt,
                    })
                    self.assertEqual(done["status"], "VERIFIED", done)
        finally:
            store.close()


if __name__ == "__main__":
    unittest.main()
