"""Nosana GPU worker backend: job definitions, dry-run, and coordinator fit.

Covers schema generation, TRAIN + independent VERIFY in dry-run/mock mode,
track compatibility, CLI dispatch (no network), and error handling.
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

from nosana import (  # noqa: E402
    NosanaBackend,
    NosanaConfig,
    assert_independent,
    build_job_definition,
    compare_receipts,
    config_from_env,
)
from nosana.cli import main  # noqa: E402
from nosana.cli_dispatch import CliNosanaDispatcher  # noqa: E402
from nosana.config import validate_wallet_path  # noqa: E402
from nosana.demo import run_demo  # noqa: E402
from nosana.errors import NosanaError  # noqa: E402
from nosana.mock import MockNosanaMarket  # noqa: E402
from nosana.profiles import PROFILES  # noqa: E402
from nosana.schema import validate_job_definition  # noqa: E402
from nosana.simulate import extract_results  # noqa: E402

ENTRY = os.path.join(ROOT, "worker", "nosana_entry.py")
DEMO = os.path.join(ROOT, "examples", "nosana_dry_run_demo.py")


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
    kept = {key: value for key, value in os.environ.items() if not key.startswith("NOSANA_")}
    return patch.dict(os.environ, kept, clear=True)


class SchemaAndBuilderTests(unittest.TestCase):
    def test_train_definition_matches_container_run_schema(self):
        job = _job(track_config={
            "hf_repo": "karpathy/climbmix-400b-shuffle",
            "expose": 8080,
        })
        definition = build_job_definition(job, NosanaConfig(dry_run=True))
        validate_job_definition(definition)
        self.assertEqual(definition["version"], "0.1")
        self.assertEqual(definition["type"], "container")
        self.assertEqual(len(definition["ops"]), 1)
        op = definition["ops"][0]
        self.assertEqual(op["type"], "container/run")
        self.assertEqual(op["id"], "scdo-train-1")
        args = op["args"]
        self.assertEqual(args["image"], "docker.io/scdo/autoresearch-worker:v1")
        self.assertEqual(args["cmd"], ["python", "/opt/scdo/nosana_entry.py"])
        self.assertTrue(args["gpu"])
        self.assertNotIn("shm_size", args)
        self.assertIn("SCDO_TRACK_CONFIG_B64", args["env"])
        self.assertEqual(args["expose"], 8080)
        self.assertEqual(args["resources"][0]["type"], "HF")
        self.assertEqual(args["resources"][0]["repo"], "karpathy/climbmix-400b-shuffle")
        self.assertTrue(args["resources"][0]["target"].startswith("/"))
        for key in ("scdo_receipt", "metric_value", "steps_completed", "diff_sha256", "artifact_sha256"):
            self.assertIn(key, op["results"])
            self.assertIn("regex", op["results"][key])
        self.assertEqual(definition["meta"]["system_resources"]["required_vram"], 12)
        self.assertEqual(definition["meta"]["system_resources"]["required_ram"], 24)
        self.assertEqual(definition["meta"]["scdo"]["kind"], "TRAIN")
        self.assertEqual(definition["global"]["image"], args["image"])
        self.assertEqual(definition["global"]["gpu"], args["gpu"])
        self.assertEqual(definition["global"]["env"], args["env"])
        self.assertEqual(definition["global"]["work_dir"], "/workspace")
        self.assertNotIn("SCDO_SIMULATE", args["env"])
        self.assertNotIn("IAM", json.dumps(definition))

    def test_seed_steps_timeout_and_hash_are_preserved(self):
        diff = "λ delta\n"
        job = _job(diff=diff, seed=7, fixed_steps=128, timeout_seconds=90)
        definition = build_job_definition(job)
        scdo = definition["meta"]["scdo"]
        env = definition["ops"][0]["args"]["env"]
        expected = hashlib.sha256(diff.encode("utf-8")).hexdigest()
        self.assertEqual(scdo["seed"], 7)
        self.assertEqual(scdo["fixed_steps"], 128)
        self.assertEqual(scdo["timeout_seconds"], 90)
        self.assertEqual(scdo["diff_sha256"], expected)
        self.assertEqual(env["SEED"], "7")
        self.assertEqual(env["SCDO_SEED"], "7")
        self.assertEqual(env["FIXED_STEPS"], "128")
        self.assertEqual(env["SCDO_TIMEOUT_SECONDS"], "90")
        self.assertEqual(env["SCDO_DIFF_SHA256"], expected)
        self.assertEqual(base64.b64decode(env["SCDO_DIFF_B64"]).decode("utf-8"), diff)
        again = build_job_definition(job)
        self.assertEqual(definition, again)

    def test_verify_is_independent_replay(self):
        train_job = _job(kind="TRAIN", job_id=3, track_config={"expose": 8080, "hf_repo": "karpathy/climbmix-400b-shuffle"})
        verify_job = _job(kind="VERIFY", job_id=9, track_config={"expose": 8080, "hf_repo": "karpathy/climbmix-400b-shuffle"})
        train_def = build_job_definition(train_job)
        verify_def = build_job_definition(verify_job)
        assert_independent(train_def, verify_def)
        self.assertEqual(train_def["ops"][0]["args"]["env"]["SCDO_KIND"], "TRAIN")
        self.assertEqual(verify_def["ops"][0]["args"]["env"]["SCDO_KIND"], "VERIFY")
        self.assertNotEqual(train_def["ops"][0]["id"], verify_def["ops"][0]["id"])
        self.assertEqual(train_def["meta"]["scdo"]["diff_sha256"], verify_def["meta"]["scdo"]["diff_sha256"])
        self.assertEqual(train_def["meta"]["scdo"]["seed"], verify_def["meta"]["scdo"]["seed"])
        self.assertNotIn("depends_on", json.dumps(train_def))
        self.assertNotIn("depends_on", json.dumps(verify_def))
        merged = copy.deepcopy(train_def)
        merged["ops"].append(copy.deepcopy(verify_def["ops"][0]))
        with self.assertRaises(NosanaError):
            assert_independent(merged, verify_def)

    def test_resources_optional_and_empty_without_repo(self):
        definition = build_job_definition(_job(track="openevolve"))
        self.assertEqual(definition["ops"][0]["args"]["resources"], [])
        self.assertNotIn("expose", definition["ops"][0]["args"])
        self.assertTrue(definition["ops"][0]["args"]["gpu"])

    def test_profiles_cover_registered_tracks(self):
        self.assertEqual(set(PROFILES), set(ALL_TRACKS))
        backend = NosanaBackend(NosanaConfig(dry_run=True))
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
                self.assertEqual(bool(outcome["train"].definition["ops"][0]["args"]["gpu"]), PROFILES[track]["gpu"])
                metric_name = PROFILES[track]["metric_name"]
                self.assertEqual(outcome["train"].receipt["metric_name"], metric_name)
                self.assertIn("val_bpb", outcome["train"].receipt)
                self.assertIn("metric_value", outcome["train"].receipt)


class DryRunRoundTripTests(unittest.TestCase):
    def test_results_regex_round_trip(self):
        definition = build_job_definition(_job())
        result = MockNosanaMarket("node-a").run(definition)
        extracted = extract_results(result.logs, definition["ops"][0]["results"])
        self.assertEqual(extracted["metric_value"], f"{result.receipt['metric_value']:.6f}")
        self.assertEqual(int(extracted["steps_completed"]), result.receipt["steps_completed"])
        self.assertEqual(extracted["diff_sha256"], result.receipt["diff_sha256"])
        self.assertEqual(extracted["artifact_sha256"], result.receipt["artifact_sha256"])
        receipt = json.loads(extracted["scdo_receipt"])
        self.assertEqual(receipt["status"], "ok")
        self.assertEqual(receipt["backend"], "nosana")
        self.assertTrue(receipt["dry_run"])

    def test_mismatch_when_metric_moves_outside_eps(self):
        backend = NosanaBackend(NosanaConfig(dry_run=True))
        outcome = backend.run_round_trip(_job(kind="TRAIN", job_id=1), _job(kind="VERIFY", job_id=2))
        self.assertEqual(outcome["verdict"], "VERIFIED")
        forged = dict(outcome["verify"].receipt)
        forged["metric_value"] = float(forged["metric_value"]) + 0.5
        forged["val_bpb"] = forged["metric_value"]
        self.assertEqual(compare_receipts(outcome["train"].receipt, forged, 0.002), "MISMATCH")
        self.assertEqual(compare_receipts(outcome["train"].receipt, forged, 1.0), "VERIFIED")
        with self.assertRaises(NosanaError):
            backend.run_round_trip(_job(kind="TRAIN", job_id=1), _job(kind="VERIFY", job_id=2, seed=99))

    def test_entry_script_matches_definition_and_refuses_live_fake(self):
        definition = build_job_definition(_job(track="kernelbench", fixed_steps=1))
        env = dict(definition["ops"][0]["args"]["env"])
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
        extracted = extract_results(ran.stdout, definition["ops"][0]["results"])
        mock = MockNosanaMarket("entry-test").run(definition)
        self.assertEqual(extracted["metric_value"], f"{mock.receipt['metric_value']:.6f}")
        self.assertEqual(extracted["artifact_sha256"], mock.receipt["artifact_sha256"])

    def test_dry_run_does_not_touch_network_or_subprocess(self):
        def boom(*_args, **_kwargs):
            raise AssertionError("dry-run tried to leave the process")

        backend = NosanaBackend(NosanaConfig(dry_run=True))
        with patch("subprocess.run", boom), patch("socket.create_connection", boom), patch("urllib.request.urlopen", boom):
            result = backend.dispatch(_job(), node_id="local")
            report = run_demo(["openevolve"])
        self.assertEqual(result.mode, "dry-run")
        self.assertFalse(result.network)
        self.assertIsNone(result.argv)
        self.assertEqual(report["network_calls"], 0)
        self.assertEqual(report["tracks"][0]["verdict"], "VERIFIED")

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
        autoresearch = next(row for row in report["tracks"] if row["track"] == "autoresearch")
        op = autoresearch["train"]["definition"]["ops"][0]
        self.assertEqual(op["args"]["expose"], 8080)
        self.assertEqual(op["args"]["resources"][0]["repo"], "karpathy/climbmix-400b-shuffle")
        self.assertNotEqual(autoresearch["train"]["op_id"], autoresearch["verify"]["op_id"])
        self.assertEqual(autoresearch["train"]["metric_value"], autoresearch["verify"]["metric_value"])
        self.assertNotEqual(autoresearch["train"]["node_id"], autoresearch["verify"]["node_id"])
        self.assertTrue(all(row["verdict"] == "VERIFIED" and row["independent"] for row in report["tracks"]))


class ErrorHandlingTests(unittest.TestCase):
    def test_rejects_bad_jobs(self):
        cases = [
            (_job(track="not-a-track"), "unknown track"),
            (_job(kind="train"), "kind"),
            (_job(seed=None), "seed"),
            (_job(fixed_steps=0), "fixed_steps"),
            (_job(timeout_seconds=0), "timeout"),
            (_job(dataset_hash=""), "dataset_hash"),
            (_job(dataset_hash=None), "dataset_hash"),
            (_job(diff_sha256="0" * 64), "diff_sha256"),
            (_job(id=-1), "job id"),
            (_job(track_config={"extra_env": {"API_TOKEN": "x"}}), "API_TOKEN"),
            (_job(track_config={"image": "http://127.0.0.1/worker:v1"}), "private"),
            (_job(track_config={"image": "http://10.1.2.3/worker:v1"}), "private"),
            (_job(track_config={"expose": 0}), "expose"),
            (_job(track_config={"gpu": True, "required_vram": 0}), "required_vram"),
            (_job(track="autoresearch-mlx", track_config={"required_vram": 8}), "required_vram"),
            (_job(track_config={"resources": [{
                "type": "S3",
                "url": "s3://bucket/prefix",
                "target": "/data",
                "IAM": {"SECRET_ACCESS_KEY": "hidden"},
            }]}), "credentials"),
            (_job(track_config={"resources": [{
                "type": "S3",
                "url": "https://user:pass@storage.example/data",
                "target": "/data",
            }]}), "credentials"),
            (_job(track_config={"hf_repo": "http://192.168.0.5/repo"}), "repo"),
        ]
        for job, needle in cases:
            with self.subTest(needle=needle, kind=job.get("kind"), track=job.get("track")):
                with self.assertRaises(NosanaError) as ctx:
                    build_job_definition(job)
                self.assertIn(needle, str(ctx.exception))

    def test_validator_rejects_corrupt_definitions(self):
        definition = build_job_definition(_job())
        bad_version = copy.deepcopy(definition)
        bad_version["version"] = "9"
        with self.assertRaises(NosanaError):
            validate_job_definition(bad_version)

        duplicate = copy.deepcopy(definition)
        duplicate["meta"].pop("scdo")
        duplicate["ops"].append(copy.deepcopy(duplicate["ops"][0]))
        with self.assertRaises(NosanaError) as ctx:
            validate_job_definition(duplicate)
        self.assertIn("duplicate", str(ctx.exception))

        numeric_env = copy.deepcopy(definition)
        numeric_env["ops"][0]["args"]["env"]["SEED"] = 42
        numeric_env["global"]["env"]["SEED"] = 42
        with self.assertRaises(NosanaError):
            validate_job_definition(numeric_env)

        tampered = copy.deepcopy(definition)
        bad_b64 = base64.b64encode(b"tampered-diff").decode("ascii")
        tampered["ops"][0]["args"]["env"]["SCDO_DIFF_B64"] = bad_b64
        tampered["global"]["env"]["SCDO_DIFF_B64"] = bad_b64
        with self.assertRaises(NosanaError) as ctx:
            validate_job_definition(tampered)
        self.assertIn("SCDO_DIFF_B64", str(ctx.exception))
        with self.assertRaises(NosanaError):
            MockNosanaMarket().run(tampered)

        simulated = copy.deepcopy(definition)
        simulated["ops"][0]["args"]["env"]["SCDO_SIMULATE"] = "1"
        simulated["global"]["env"]["SCDO_SIMULATE"] = "1"
        with self.assertRaises(NosanaError) as ctx:
            validate_job_definition(simulated)
        self.assertIn("SCDO_SIMULATE", str(ctx.exception))

    def test_config_rejects_secrets_and_bad_flags(self):
        with self.assertRaises(NosanaError):
            config_from_env({"NOSANA_PRIVATE_KEY": "not-a-real-key"})
        with self.assertRaises(NosanaError):
            config_from_env({"NOSANA_WALLET": "-----BEGIN PRIVATE KEY-----\nabc"})
        with self.assertRaises(NosanaError):
            config_from_env({"NOSANA_WALLET": "[" + "1," * 40 + "]"})
        with self.assertRaises(NosanaError):
            validate_wallet_path("A" * 64)
        with self.assertRaises(NosanaError):
            config_from_env({"NOSANA_DRY_RUN": "maybe"})
        with self.assertRaises(NosanaError):
            config_from_env({"NOSANA_NETWORK": "testnet"})
        with self.assertRaises(NosanaError):
            config_from_env({"NOSANA_TIMEOUT_SECONDS": "0"})
        cfg = config_from_env({
            "NOSANA_DRY_RUN": "0",
            "NOSANA_MARKET": "nvidia-3060",
            "NOSANA_NETWORK": "devnet",
            "NOSANA_WALLET": os.path.join("wallets", "nosana_key.json"),
            "NOSANA_TIMEOUT_SECONDS": "120",
        })
        self.assertFalse(cfg.dry_run)
        self.assertEqual(cfg.market, "nvidia-3060")
        self.assertEqual(cfg.wallet, os.path.join("wallets", "nosana_key.json"))
        self.assertTrue(config_from_env({}).dry_run)


class CliDispatchTests(unittest.TestCase):
    def _definition(self):
        return build_job_definition(_job(timeout_seconds=90))

    def test_live_argv_and_stub_post(self):
        definition = self._definition()
        calls = {"n": 0, "argv": None, "body": None}

        def fake_run(argv, **_kwargs):
            calls["n"] += 1
            calls["argv"] = list(argv)
            path = argv[argv.index("--file") + 1]
            with open(path, encoding="utf-8") as handle:
                calls["body"] = json.load(handle)
            stdout = json.dumps({"job": "posted-1", "status": "QUEUED"})
            return subprocess.CompletedProcess(argv, 0, stdout=stdout, stderr="")

        cfg = NosanaConfig(
            dry_run=False,
            market="nvidia-3060",
            network="devnet",
            wallet=os.path.join("wallets", "nosana_key.json"),
            cli="nosana",
            timeout_seconds=3600,
        )
        result = CliNosanaDispatcher().post(definition, cfg, runner=fake_run)
        self.assertEqual(result.nosana_job_id, "posted-1")
        self.assertEqual(result.state, "QUEUED")
        self.assertTrue(result.network)
        self.assertIsNone(result.receipt)
        argv = calls["argv"]
        self.assertEqual(argv[:3], ["nosana", "job", "post"])
        self.assertEqual(argv[argv.index("--market") + 1], "nvidia-3060")
        self.assertEqual(argv[argv.index("--timeout") + 1], "2")
        self.assertEqual(argv[argv.index("--network") + 1], "devnet")
        self.assertEqual(argv[argv.index("--wallet") + 1], os.path.join("wallets", "nosana_key.json"))
        self.assertEqual(argv[argv.index("--format") + 1], "json")
        self.assertNotIn("SCDO_SIMULATE", json.dumps(calls["body"]))
        self.assertEqual(calls["body"]["meta"]["scdo"]["timeout_seconds"], 90)
        self.assertFalse(os.path.exists(argv[argv.index("--file") + 1]))

        with self.assertRaises(NosanaError):
            CliNosanaDispatcher().post(definition, replace(cfg, dry_run=True), runner=fake_run)
        with self.assertRaises(NosanaError) as ctx:
            CliNosanaDispatcher().post(definition, replace(cfg, market=None), runner=fake_run)
        self.assertIn("NOSANA_MARKET", str(ctx.exception))
        self.assertEqual(calls["n"], 1)

    def test_cli_failure_redacts_key_material(self):
        def fake_run(argv, **_kwargs):
            err = (
                "post failed\n"
                "-----BEGIN PRIVATE KEY-----\nSECRETDATA\n-----END PRIVATE KEY-----\n"
            )
            return subprocess.CompletedProcess(argv, 1, stdout="", stderr=err)

        cfg = NosanaConfig(
            dry_run=False,
            market="nvidia-3060",
            cli="nosana",
            wallet=os.path.join("wallets", "nosana_key.json"),
        )
        with self.assertRaises(NosanaError) as ctx:
            CliNosanaDispatcher().post(self._definition(), cfg, runner=fake_run)
        text = str(ctx.exception)
        self.assertIn("post failed", text)
        self.assertNotIn("SECRETDATA", text)
        self.assertNotIn("BEGIN PRIVATE", text)

        def missing(argv, **_kwargs):
            raise FileNotFoundError(argv[0])

        with self.assertRaises(NosanaError) as ctx:
            CliNosanaDispatcher().post(self._definition(), cfg, runner=missing)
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
                "--expose", "8080",
                "--hf-repo", "scdo/fixtures",
                "-o", out,
            ])
            self.assertEqual(code, 0)
            with open(out, encoding="utf-8") as handle:
                definition = json.load(handle)
            self.assertEqual(definition["ops"][0]["args"]["expose"], 8080)
            self.assertEqual(definition["meta"]["scdo"]["seed"], 7)
            self.assertEqual(definition["meta"]["scdo"]["timeout_seconds"], 90)
            self.assertEqual(definition["ops"][0]["args"]["resources"][0]["repo"], "scdo/fixtures")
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
        backend = NosanaBackend(NosanaConfig(dry_run=True))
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
                        "name": f"nosana-{track}",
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
                    self.assertEqual(job["track"], track)
                    train = backend.dispatch(job, node_id=f"{track}-train-node")
                    self.assertFalse(train.network)
                    self.assertEqual(train.receipt["diff_sha256"], job["diff_sha256"])
                    self.assertEqual(train.receipt["steps_completed"], steps)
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
                    self.assertEqual(vjob["seed"], job["seed"])
                    self.assertEqual(vjob["diff_sha256"], job["diff_sha256"])
                    self.assertNotEqual(vjob["id"], job["id"])
                    assert_independent(backend.build(job), backend.build(vjob))
                    verify = backend.dispatch(vjob, node_id=f"{track}-verify-node")
                    self.assertEqual(
                        train.receipt["artifact_sha256"],
                        verify.receipt["artifact_sha256"],
                    )
                    done = store.submit_result(vjob["id"], {
                        "worker_id": f"{track}-verify",
                        "receipt": verify.receipt,
                    })
                    self.assertEqual(done["status"], "VERIFIED", done)
        finally:
            store.close()

    def test_independent_verify_catches_inflated_claim(self):
        store = coord.Store(":memory:", rng=random.Random(1))
        backend = NosanaBackend(NosanaConfig(dry_run=True))
        try:
            campaign = store.create_campaign({
                "name": "nosana-kb-mismatch",
                "track": "kernelbench",
                "fixed_steps": 1,
                "seed": 42,
                "dataset_hash": "kb",
                "baseline_val_bpb": 0.0,
                "audit_rate": 0.0,
                "eps": 1e-6,
            })
            diff = "def kernel(x):\n    return [v * v for v in x]\n"
            store.create_job({"campaign_id": campaign["id"], "diff": diff})
            leased = store.lease({
                "worker_id": "claimer",
                "operator": "op-a",
                "tracks": ["kernelbench"],
            })
            job = leased["job"]
            posted = store.submit_result(job["id"], {
                "worker_id": "claimer",
                "receipt": {
                    "metric_value": 99.0,
                    "val_bpb": 99.0,
                    "steps_completed": 1,
                    "status": "ok",
                    "diff_sha256": job["diff_sha256"],
                },
            })
            self.assertEqual(posted["status"], "VERIFYING")
            vlease = store.lease({
                "worker_id": "verifier",
                "operator": "op-b",
                "tracks": ["kernelbench"],
            })
            verify = backend.dispatch(vlease["job"], node_id="honest-node")
            self.assertLess(verify.receipt["metric_value"], 10.0)
            done = store.submit_result(vlease["job"]["id"], {
                "worker_id": "verifier",
                "receipt": verify.receipt,
            })
            self.assertEqual(done["status"], "MISMATCH", done)
        finally:
            store.close()


if __name__ == "__main__":
    unittest.main()
