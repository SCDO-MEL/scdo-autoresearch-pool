"""Nosana mainnet + @nosana/cli 1.0.133 compatibility: schema, JSON, RPC, IPFS."""
from __future__ import annotations

import base64
import json
import os
import subprocess
import sys
import unittest
from unittest.mock import patch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "worker"))

from nosana.cli_dispatch import CliNosanaDispatcher, build_post_argv  # noqa: E402
from nosana.cli_json import parse_cli_json  # noqa: E402
from nosana.config import NosanaConfig, config_from_env  # noqa: E402
from nosana.errors import NosanaError  # noqa: E402
from nosana.jobdef import build_job_definition  # noqa: E402
from nosana.live import _track_config  # noqa: E402
from nosana.presets import load_preset  # noqa: E402
from nosana.results import logs_from_job_api, logs_from_result  # noqa: E402
from nosana.schema import validate_job_definition  # noqa: E402
from nosana.solana import job_address_from_transaction, resolve_job_from_signature  # noqa: E402
from nosana.status import CliJobClient  # noqa: E402

ENTRY = os.path.join(ROOT, "worker", "nosana_entry.py")
GPU_DIGEST = (
    "ghcr.io/scdo-mel/scdo-autoresearch-worker-gpu@"
    "sha256:3555b6ff347b9774d43da8b4a10bcd0a3f3ec03eaacbf2baaa56483821e36b96"
)
JOB_ADDRESS = "3EoRckgRhgvKzMHx75BRzAm24wQecthxH4QySiS1WWuR"
TX_SIG = "5" * 88
NOS_PROGRAM = "nosJhNRqr2bc9g1nfGDcXXTXvYUmxD4cVwy2pMWhrYM"


def _job(**overrides):
    body = {
        "id": 1,
        "campaign_id": 1,
        "kind": "TRAIN",
        "track": "kernelbench",
        "diff": "def kernel(x):\n    return x\n",
        "fixed_steps": 1,
        "seed": 42,
        "dataset_hash": "gpu-bench-preset-v1",
        "timeout_seconds": 1200,
        "track_config": {
            "evaluator": "campaigns/gpu_bench/evaluator.py",
            "raw_file": True,
            "target_file": "kernel.py",
            "timeout": 1200,
        },
    }
    body.update(overrides)
    return body


def _live_cfg(**overrides):
    cfg = NosanaConfig(
        dry_run=False,
        market="nvidia-3060",
        network="mainnet",
        wallet=os.path.join("wallets", "nosana_key.json"),
        cli="nosana",
    )
    return cfg if not overrides else NosanaConfig(**{**cfg.__dict__, **overrides})


class TrackConfigTransportTests(unittest.TestCase):
    def test_live_decodes_b64_and_raw_json(self):
        payload = {"evaluator": "campaigns/gpu_bench/evaluator.py", "timeout": 1200}
        raw = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        b64 = base64.b64encode(raw.encode("utf-8")).decode("ascii")
        self.assertEqual(_track_config({"SCDO_TRACK_CONFIG_B64": b64}), payload)
        self.assertEqual(_track_config({"SCDO_TRACK_CONFIG": raw}), payload)
        mangled = "{evaluator:campaigns/gpu_bench/evaluator.py}"
        self.assertEqual(
            _track_config({
                "SCDO_TRACK_CONFIG": mangled,
                "SCDO_TRACK_CONFIG_B64": b64,
            }),
            payload,
        )

    def test_entry_accepts_b64_when_raw_json_is_mangled(self):
        preset = load_preset("gpu-bench")
        definition = build_job_definition(_job(diff=preset["sample_diff"]))
        env = dict(definition["ops"][0]["args"]["env"])
        env["SCDO_TRACK_CONFIG"] = "{not json"
        env["SCDO_SIMULATE"] = "1"
        env["SCDO_NODE_ID"] = "b64-node"
        env["PATH"] = os.environ.get("PATH", "")
        env["PYTHONPATH"] = os.path.join(ROOT, "worker")
        ran = subprocess.run(
            [sys.executable, ENTRY],
            env=env,
            capture_output=True,
            text=True,
            timeout=30,
        )
        # Simulate path does not read track config; live path does.
        self.assertEqual(ran.returncode, 0, ran.stderr)
        env["SCDO_SIMULATE"] = ""
        env.pop("SCDO_SIMULATE")
        env["SCDO_LIVE"] = "1"
        env["WORKER_ALLOW_HOST_EVALUATOR"] = "1"
        live = subprocess.run(
            [sys.executable, ENTRY],
            env=env,
            capture_output=True,
            text=True,
            timeout=60,
        )
        self.assertEqual(live.returncode, 0, live.stderr + live.stdout)
        self.assertIn("SCDO_RECEIPT:", live.stdout)

    def test_raw_json_still_works_without_b64(self):
        parsed = _track_config({
            "SCDO_TRACK_CONFIG": '{"evaluator":"campaigns/gpu_bench/evaluator.py"}',
        })
        self.assertEqual(parsed["evaluator"], "campaigns/gpu_bench/evaluator.py")
        with self.assertRaises(NosanaError) as ctx:
            _track_config({"SCDO_TRACK_CONFIG": "{not json"})
        self.assertIn("SCDO_TRACK_CONFIG is not JSON", str(ctx.exception))


class JobDefinitionCompatTests(unittest.TestCase):
    def test_job_def_omits_shm_size_and_sets_b64(self):
        definition = build_job_definition(_job())
        validate_job_definition(definition)
        args = definition["ops"][0]["args"]
        self.assertNotIn("shm_size", args)
        env = args["env"]
        self.assertIn("SCDO_TRACK_CONFIG_B64", env)
        decoded = json.loads(base64.b64decode(env["SCDO_TRACK_CONFIG_B64"]).decode("utf-8"))
        self.assertEqual(decoded["evaluator"], "campaigns/gpu_bench/evaluator.py")
        self.assertEqual(json.loads(env["SCDO_TRACK_CONFIG"]), decoded)

    def test_shm_size_remains_opt_in(self):
        definition = build_job_definition(_job(track_config={"shm_size": "1g"}))
        self.assertEqual(definition["ops"][0]["args"]["shm_size"], "1g")
        validate_job_definition(definition)

    def test_gpu_bench_preset_digest_and_timeout(self):
        preset = load_preset("gpu-bench")
        self.assertEqual(preset["image"], GPU_DIGEST)
        self.assertEqual(preset["campaign"]["track_config"]["timeout"], 1200)
        definition = build_job_definition({
            "id": 1,
            "campaign_id": 1,
            "kind": "TRAIN",
            "track": preset["track"],
            "diff": preset["sample_diff"],
            "fixed_steps": 1,
            "seed": 42,
            "dataset_hash": preset["campaign"]["dataset_hash"],
            "track_config": preset["campaign"]["track_config"],
        }, NosanaConfig(image=preset["image"]))
        self.assertEqual(definition["ops"][0]["args"]["image"], GPU_DIGEST)
        self.assertEqual(definition["meta"]["scdo"]["timeout_seconds"], 1200)
        self.assertNotIn("shm_size", definition["ops"][0]["args"])


class CliJsonAndPostTests(unittest.TestCase):
    def test_noisy_stdout_json_parser(self):
        stdout = (
            "Using default solana RPC\n"
            "retrieving job...\n"
            "✔ posted\n"
            + json.dumps({"job": JOB_ADDRESS, "status": "QUEUED"})
            + "\n"
            "done\n"
        )
        payload = parse_cli_json(stdout)
        self.assertEqual(payload["job"], JOB_ADDRESS)
        pretty = (
            "Using default solana RPC\n"
            "{\n"
            '  "job": "%s",\n'
            '  "status": "RUNNING"\n'
            "}\n"
            "retrieving job...\n"
        ) % JOB_ADDRESS
        parsed = parse_cli_json(pretty)
        self.assertEqual(parsed["status"], "RUNNING")

    def test_post_argv_passes_rpc_when_configured(self):
        cfg = _live_cfg(rpc_url="https://rpc.example/solana")
        argv = build_post_argv("/tmp/job.json", cfg, 1200)
        self.assertEqual(argv[argv.index("--rpc") + 1], "https://rpc.example/solana")
        self.assertEqual(argv[argv.index("--format") + 1], "json")
        env_cfg = config_from_env({"NOSANA_RPC_URL": "https://rpc.example/solana"})
        self.assertEqual(env_cfg.rpc_url, "https://rpc.example/solana")

    def test_post_parses_noisy_json_with_job_address(self):
        def fake_run(argv, **_kwargs):
            stdout = (
                "Using default solana RPC\n"
                + json.dumps({"job": JOB_ADDRESS, "status": "QUEUED"})
                + "\n"
            )
            return subprocess.CompletedProcess(argv, 0, stdout=stdout, stderr="")

        result = CliNosanaDispatcher().post(
            build_job_definition(_job()),
            _live_cfg(),
            runner=fake_run,
        )
        self.assertEqual(result.nosana_job_id, JOB_ADDRESS)

    def test_transaction_id_falls_back_to_get_transaction(self):
        calls = {"rpc": 0}

        def fake_run(argv, **_kwargs):
            stdout = (
                "Using default solana RPC\n"
                + json.dumps({"transaction_id": TX_SIG})
                + "\n"
            )
            return subprocess.CompletedProcess(argv, 0, stdout=stdout, stderr="")

        def resolver(signature, rpc_url):
            calls["rpc"] += 1
            self.assertEqual(signature, TX_SIG)
            self.assertTrue(rpc_url)
            return JOB_ADDRESS

        result = CliNosanaDispatcher().post(
            build_job_definition(_job()),
            _live_cfg(),
            runner=fake_run,
            rpc_resolver=resolver,
        )
        self.assertEqual(result.nosana_job_id, JOB_ADDRESS)
        self.assertEqual(calls["rpc"], 1)

    def test_non_tty_crash_recovers_job_from_transaction(self):
        def fake_run(argv, **_kwargs):
            stderr = "TypeError: this.stdout.moveCursor is not a function\nclearLine\n"
            stdout = json.dumps({"transaction_id": TX_SIG})
            return subprocess.CompletedProcess(argv, 1, stdout=stdout, stderr=stderr)

        result = CliNosanaDispatcher().post(
            build_job_definition(_job()),
            _live_cfg(),
            runner=fake_run,
            rpc_resolver=lambda _sig, _rpc: JOB_ADDRESS,
        )
        self.assertEqual(result.nosana_job_id, JOB_ADDRESS)
        self.assertEqual(result.state, "QUEUED")


class SolanaFallbackTests(unittest.TestCase):
    def test_job_address_is_first_account_of_nosj_instruction(self):
        result = {
            "transaction": {
                "message": {
                    "accountKeys": [
                        {"pubkey": "Payer1111111111111111111111111111111111111"},
                        {"pubkey": JOB_ADDRESS},
                    ],
                    "instructions": [
                        {
                            "programId": "11111111111111111111111111111111",
                            "accounts": ["Payer1111111111111111111111111111111111111"],
                        },
                        {
                            "programId": NOS_PROGRAM,
                            "accounts": [JOB_ADDRESS, "Market111111111111111111111111111111111"],
                        },
                    ],
                }
            },
            "meta": {"innerInstructions": []},
        }
        self.assertEqual(job_address_from_transaction(result), JOB_ADDRESS)

    def test_resolve_job_from_signature_uses_get_transaction(self):
        seen = {}

        def rpc_call(method, payload):
            seen["method"] = method
            seen["params"] = payload["params"]
            return {
                "transaction": {
                    "message": {
                        "instructions": [
                            {"programId": NOS_PROGRAM, "accounts": [JOB_ADDRESS]},
                        ]
                    }
                }
            }

        job = resolve_job_from_signature(
            TX_SIG,
            "https://rpc.example",
            rpc_call=rpc_call,
            attempts=1,
        )
        self.assertEqual(job, JOB_ADDRESS)
        self.assertEqual(seen["method"], "getTransaction")
        self.assertEqual(seen["params"][0], TX_SIG)
        self.assertEqual(seen["params"][1]["encoding"], "jsonParsed")


class ResultRetrievalFallbackTests(unittest.TestCase):
    def _result_doc(self):
        return {
            "opStates": [
                {
                    "logs": [
                        {"log": "SCDO_METRIC: 1.000000\n", "type": "stdout"},
                        {"log": "SCDO_STEPS: 1\n", "type": "stdout"},
                        {"log": "SCDO_DIFF_SHA256: " + ("a" * 64) + "\n", "type": "stdout"},
                        {"log": "SCDO_ARTIFACT_SHA256: " + ("b" * 64) + "\n", "type": "stdout"},
                        {"log": 'SCDO_RECEIPT: {"status":"ok"}\n', "type": "stdout"},
                    ]
                }
            ]
        }

    def test_logs_from_opstate_lines(self):
        text = logs_from_result(self._result_doc())
        self.assertIn("SCDO_RECEIPT:", text)
        self.assertIn("SCDO_METRIC: 1.000000", text)

    def test_api_and_ipfs_fallback(self):
        cid = "QmX2TRonE21LbtCXZR1tawnL3XJn7gS6HMDmirBJJ9kukP"
        record = {"address": JOB_ADDRESS, "ipfsResult": cid, "jobResult": {"opStates": [{"logs": []}]}}
        result = self._result_doc()
        hits = []

        def getter(url):
            hits.append(url)
            if url.endswith("/jobs/" + JOB_ADDRESS) or url.endswith(JOB_ADDRESS):
                return json.dumps(record).encode("utf-8")
            if cid in url and "nosana.mypinata.cloud" in url:
                raise NosanaError("gateway down")
            if cid in url:
                return json.dumps(result).encode("utf-8")
            raise NosanaError("unexpected url " + url)

        logs = logs_from_job_api(JOB_ADDRESS, getter=getter)
        self.assertIn("SCDO_RECEIPT:", logs)
        self.assertTrue(any(JOB_ADDRESS in url for url in hits))
        self.assertTrue(any(cid in url for url in hits))

    def test_cli_logs_falls_back_when_job_logs_is_missing(self):
        cid = "QmX2TRonE21LbtCXZR1tawnL3XJn7gS6HMDmirBJJ9kukP"
        result = self._result_doc()

        def runner(argv, **_kwargs):
            if "logs" in argv:
                return subprocess.CompletedProcess(
                    argv, 1, stdout="", stderr="error: unknown command 'logs'"
                )
            if "download" in argv:
                self.assertNotIn("--wallet", argv)
                return subprocess.CompletedProcess(
                    argv, 1, stdout="", stderr="error: unknown option '--wallet'"
                )
            if "get" in argv:
                stdout = (
                    "Using default solana RPC\n"
                    "retrieving job...\n"
                    + json.dumps({
                        "job": JOB_ADDRESS,
                        "status": "COMPLETED",
                        "ipfsResult": cid,
                    })
                )
                return subprocess.CompletedProcess(argv, 0, stdout=stdout, stderr="")
            return subprocess.CompletedProcess(argv, 1, stdout="", stderr="unexpected")

        def api_logs(job_id):
            self.assertEqual(job_id, JOB_ADDRESS)
            return logs_from_result(result)

        client = CliJobClient(
            _live_cfg(),
            runner=runner,
            api_logs=api_logs,
        )
        text = client.logs(JOB_ADDRESS)
        self.assertIn("SCDO_RECEIPT:", text)
        status = client.get(JOB_ADDRESS)
        self.assertEqual(status.state, "COMPLETED")


class NetworkGuardTests(unittest.TestCase):
    def test_dry_run_default_does_not_need_rpc(self):
        with patch.dict(os.environ, {}, clear=False):
            cfg = config_from_env({})
        self.assertTrue(cfg.dry_run)
        self.assertIsNone(cfg.rpc_url)


if __name__ == "__main__":
    unittest.main()
