"""Milestone 3: presets, one-command launcher, and public leaderboard export."""
from __future__ import annotations

import glob
import json
import os
import re
import secrets
import subprocess
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "coordinator"))
sys.path.insert(0, os.path.join(ROOT, "worker"))

import app as coord  # noqa: E402
from auth import AuthConfig  # noqa: E402
from nosana.cli import main  # noqa: E402
from nosana.errors import NosanaError  # noqa: E402
from nosana.launcher import LaunchRequest, launch, resolve_live_config  # noqa: E402
from nosana.leaderboard import (  # noqa: E402
    build_leaderboard,
    export_leaderboard,
    load_from_sqlite,
    render_html,
    render_markdown,
)
from nosana.presets import BUILTIN_PRESETS, list_presets, load_preset, validate_preset  # noqa: E402

EXPORT_TOOL = os.path.join(ROOT, "tools", "export_leaderboard.py")
PRESET_GLOB = os.path.join(ROOT, "worker", "nosana", "presets", "*.json")
GPU_IMAGE_PIN = re.compile(
    r"^ghcr\.io/scdo-mel/scdo-autoresearch-worker-gpu@sha256:[0-9a-f]{64}$"
)
PUBLISHED_GPU_IMAGE = (
    "ghcr.io/scdo-mel/scdo-autoresearch-worker-gpu@"
    "sha256:3555b6ff347b9774d43da8b4a10bcd0a3f3ec03eaacbf2baaa56483821e36b96"
)
PLACEHOLDER_DIGEST = re.compile(r"(<digest>|placeholder|0{64}|f{64})", re.I)


class PresetTests(unittest.TestCase):
    def test_builtin_presets_are_versioned_and_complete(self):
        self.assertEqual(set(list_presets()), set(BUILTIN_PRESETS))
        for name in BUILTIN_PRESETS:
            preset = load_preset(name)
            self.assertEqual(preset["schema"], "scdo-nosana-preset/v1")
            self.assertEqual(preset["id"], name)
            self.assertIn(preset["version"], ("1.0.0", "1.0.1"))
            self.assertEqual(preset["campaign"]["track"], preset["track"])
            self.assertIn("max_jobs", preset["budget"])
            blob = json.dumps(preset)
            self.assertNotIn("NOSANA_WALLET", blob)
            self.assertNotIn("PRIVATE KEY", blob)
            self.assertNotIn("COORD_ADMIN_TOKEN", blob)

    def test_every_preset_pins_immutable_gpu_digest(self):
        paths = sorted(glob.glob(PRESET_GLOB))
        self.assertGreaterEqual(len(paths), 4)
        self.assertEqual(
            {os.path.splitext(os.path.basename(path))[0] for path in paths},
            set(BUILTIN_PRESETS),
        )
        for path in paths:
            with self.subTest(preset=os.path.basename(path)):
                with open(path, encoding="utf-8") as handle:
                    payload = json.load(handle)
                image = payload.get("image")
                self.assertIsInstance(image, str)
                self.assertRegex(image, GPU_IMAGE_PIN)
                self.assertEqual(image, PUBLISHED_GPU_IMAGE)
                self.assertNotIn(":latest", image)
                self.assertIsNone(PLACEHOLDER_DIGEST.search(image))
                self.assertNotEqual(image, "null")
                loaded = load_preset(payload["id"])
                self.assertEqual(loaded["image"], PUBLISHED_GPU_IMAGE)
                self.assertEqual(loaded["schema"], "scdo-nosana-preset/v1")

    def test_unknown_preset_is_rejected(self):
        with self.assertRaises(NosanaError):
            load_preset("not-a-real-preset")

    def test_secret_keys_are_rejected(self):
        preset = load_preset("autoresearch")
        bad = dict(preset)
        bad["wallet_token"] = "nope"
        with self.assertRaises(NosanaError):
            validate_preset(bad)


class LauncherTests(unittest.TestCase):
    def test_dry_run_launch_all_presets(self):
        for name in BUILTIN_PRESETS:
            with self.subTest(preset=name):
                with tempfile.TemporaryDirectory() as tmp:
                    report = launch(LaunchRequest(
                        preset=name,
                        local=True,
                        usage_dir=tmp,
                        db_path=os.path.join(tmp, "coordinator.sqlite3"),
                    ))
                    self.assertTrue(report["dry_run"])
                    self.assertEqual(report["network_calls"], 0)
                    self.assertEqual(report["preset"]["id"], name)
                    self.assertEqual(report["verdict"], "VERIFIED")
                    self.assertTrue(report["train"]["receipt"]["dry_run"])
                    self.assertEqual(report["train"]["receipt"]["backend"], "nosana")
                    self.assertTrue(os.path.isfile(report["db_path"]))

    def test_cli_launch_dry_run_flag_all_presets(self):
        env = os.environ.copy()
        env["PYTHONPATH"] = os.path.join(ROOT, "worker")
        env.pop("NOSANA_DRY_RUN", None)
        for name in BUILTIN_PRESETS:
            with self.subTest(preset=name):
                proc = subprocess.run(
                    [
                        sys.executable, "-m", "nosana", "launch",
                        "--preset", name, "--dry-run",
                    ],
                    cwd=ROOT,
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=60,
                )
                self.assertEqual(proc.returncode, 0, proc.stderr + proc.stdout)
                self.assertIn("mode=dry-run", proc.stdout)
                self.assertIn("network_calls=0", proc.stdout)
                self.assertNotIn("error:", proc.stderr)

    def test_cli_dry_run_flag_overrides_live_env(self):
        env = os.environ.copy()
        env["PYTHONPATH"] = os.path.join(ROOT, "worker")
        env["NOSANA_DRY_RUN"] = "0"
        env.pop("NOSANA_MARKET", None)
        env.pop("NOSANA_WALLET", None)
        proc = subprocess.run(
            [
                sys.executable, "-m", "nosana", "launch",
                "--preset", "autoresearch", "--dry-run",
            ],
            cwd=ROOT,
            env=env,
            capture_output=True,
            text=True,
            timeout=60,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr + proc.stdout)
        self.assertIn("mode=dry-run", proc.stdout)
        self.assertIn("network_calls=0", proc.stdout)

    def test_cli_launch_dry_run_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            code = main([
                "launch", "--preset", "kernelbench", "--local",
                "--usage-dir", tmp, "--db", os.path.join(tmp, "c.sqlite3"), "--json",
            ])
            self.assertEqual(code, 0)

    def test_live_guard_refuses_without_market_and_wallet(self):
        with patch.dict(os.environ, {"NOSANA_DRY_RUN": "0"}, clear=False):
            os.environ.pop("NOSANA_MARKET", None)
            os.environ.pop("NOSANA_WALLET", None)
            with self.assertRaises(NosanaError) as ctx:
                resolve_live_config(dry_run=False)
            self.assertIn("NOSANA_MARKET", str(ctx.exception))
        with patch.dict(os.environ, {
            "NOSANA_DRY_RUN": "0",
            "NOSANA_MARKET": "nvidia-3060",
        }, clear=False):
            os.environ.pop("NOSANA_WALLET", None)
            with self.assertRaises(NosanaError) as ctx:
                resolve_live_config(dry_run=False, market="nvidia-3060")
            self.assertIn("NOSANA_WALLET", str(ctx.exception))

    def test_launch_live_refuses_before_dispatch(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(NosanaError):
                launch(LaunchRequest(
                    preset="autoresearch",
                    local=True,
                    usage_dir=tmp,
                    dry_run=False,
                    market=None,
                ))

    def test_budget_cap_refuses_verify(self):
        with tempfile.TemporaryDirectory() as tmp:
            report = launch(LaunchRequest(
                preset="openevolve",
                local=True,
                usage_dir=tmp,
                db_path=os.path.join(tmp, "coordinator.sqlite3"),
                max_jobs=1,
            ))
            self.assertTrue(report["train"]["receipt"]["status"] == "ok")
            self.assertTrue(report["verify"].get("refused") or report.get("refused"))
            self.assertIn("max_jobs", json.dumps(report["verify"]))

    def test_auth_headers_register_and_run(self):
        tmp = tempfile.mkdtemp()
        admin = secrets.token_hex(16)
        train_tok = secrets.token_hex(16)
        verify_tok = secrets.token_hex(16)
        auth = AuthConfig(
            admin_token=admin,
            worker_tokens={
                train_tok: {"worker_id": "nosana-launch-train", "operator": "launch-train"},
                verify_tok: {"worker_id": "nosana-launch-verify", "operator": "launch-verify"},
            },
        )
        store = coord.Store(os.path.join(tmp, "auth.sqlite3"))
        httpd = coord.serve("127.0.0.1", 0, None, store=store, auth=auth)
        thread = threading.Thread(target=httpd.serve_forever, daemon=True)
        thread.start()
        base = f"http://127.0.0.1:{httpd.server_address[1]}"
        try:
            with self.assertRaises(NosanaError):
                launch(LaunchRequest(
                    preset="autoresearch",
                    coord_url=base,
                    local=False,
                    usage_dir=tmp,
                ))
            report = launch(LaunchRequest(
                preset="autoresearch",
                coord_url=base,
                local=False,
                usage_dir=tmp,
                admin_token=admin,
                worker_token=train_tok,
                verify_worker_token=verify_tok,
            ))
            self.assertEqual(report["verdict"], "VERIFIED")
            self.assertEqual(report["network_calls"], 0)
            self.assertFalse(report["local_coordinator"])
        finally:
            httpd.shutdown()
            httpd.server_close()
            store.close()


class LeaderboardExportTests(unittest.TestCase):
    def _launch(self, tmp, preset="kernelbench"):
        return launch(LaunchRequest(
            preset=preset,
            local=True,
            usage_dir=tmp,
            db_path=os.path.join(tmp, "coordinator.sqlite3"),
        ))

    def test_export_json_markdown_html_from_sqlite_and_http(self):
        with tempfile.TemporaryDirectory() as tmp:
            report = self._launch(tmp)
            out = os.path.join(tmp, "public")
            result = export_leaderboard(
                campaign_id=report["campaign_id"],
                db_path=report["db_path"],
                usage_path=report["usage_path"],
                out_dir=out,
            )
            board = result["leaderboard"]
            self.assertEqual(board["schema"], "scdo-leaderboard/v1")
            self.assertGreaterEqual(board["entry_count"], 1)
            entry = board["entries"][0]
            for key in (
                "submission_id", "track", "metric_value", "verdict", "hardware_verified",
                "backend", "nosana_job_id", "train_node_id", "verify_node_id",
                "independent_host", "dry_run",
            ):
                self.assertIn(key, entry)
            self.assertEqual(entry["verdict"], "VERIFIED")
            self.assertTrue(entry["dry_run"])
            self.assertFalse(entry["hardware_verified"])
            self.assertEqual(entry["backend"], "nosana")
            self.assertIsNotNone(board["usage"])
            with open(result["paths"]["markdown"], encoding="utf-8") as handle:
                md = handle.read()
            with open(result["paths"]["html"], encoding="utf-8") as handle:
                html = handle.read()
            with open(result["paths"]["json"], encoding="utf-8") as handle:
                payload = json.load(handle)
            self.assertIn("dry_run: true", md)
            self.assertIn("dry_run: true", html)
            self.assertNotIn("cdn.", html.lower())
            self.assertNotIn("https://", html)
            self.assertEqual(payload["entries"][0]["submission_id"], entry["submission_id"])

            http_board = load_from_sqlite(report["db_path"], report["campaign_id"])
            self.assertEqual(http_board["source"], "sqlite")

    def test_html_escapes_untrusted_fields(self):
        payload = {
            "campaign": {
                "id": 1,
                "name": "<script>alert(1)</script>",
                "track": "kernelbench",
                "metric_name": "speedup",
                "metric_direction": "maximize",
            },
            "track": "kernelbench",
            "metric_name": "speedup",
            "metric_direction": "maximize",
            "source": "fixture",
            "entries": [{
                "submission_id": 1,
                "track": "kernelbench",
                "metric_value": 1.23,
                "status": "VERIFIED",
                "verdict": "VERIFIED",
                "backend": "nosana",
                "nosana_job_id": "<img src=x onerror=alert(1)>",
                "train_node_id": "train",
                "verify_node_id": "verify",
                "independent_host": True,
                "hardware_verified": False,
                "dry_run": True,
            }],
        }
        board = build_leaderboard(payload)
        html = render_html(board)
        md = render_markdown(board)
        self.assertNotIn("<script>alert(1)</script>", html)
        self.assertIn("&lt;script&gt;alert(1)&lt;/script&gt;", html)
        self.assertNotIn("<img src=x onerror=alert(1)>", html)
        self.assertIn("&lt;img src=x onerror=alert(1)&gt;", html)
        self.assertIn("dry_run", md)

    def test_cli_and_tool_export(self):
        with tempfile.TemporaryDirectory() as tmp:
            report = self._launch(tmp, preset="autoresearch")
            out = os.path.join(tmp, "cli-out")
            code = main([
                "leaderboard", "--campaign", str(report["campaign_id"]),
                "--db", report["db_path"], "--usage", report["usage_path"],
                "--out-dir", out,
            ])
            self.assertEqual(code, 0)
            self.assertTrue(os.path.isfile(os.path.join(out, "leaderboard.html")))
            tool_out = os.path.join(tmp, "tool-out")
            import subprocess
            proc = subprocess.run(
                [sys.executable, EXPORT_TOOL, "--campaign", str(report["campaign_id"]),
                 "--db", report["db_path"], "--out-dir", tool_out],
                cwd=ROOT, capture_output=True, text=True, timeout=30,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr + proc.stdout)
            self.assertTrue(os.path.isfile(os.path.join(tool_out, "leaderboard.json")))

    def test_mismatch_and_pending_are_labelled(self):
        payload = {
            "campaign": {"id": 2, "name": "mix", "track": "openevolve",
                         "metric_name": "score", "metric_direction": "maximize"},
            "track": "openevolve",
            "metric_direction": "maximize",
            "entries": [
                {"submission_id": 1, "status": "PENDING", "metric_value": 1.0, "dry_run": True},
                {"submission_id": 2, "status": "MISMATCH", "metric_value": 9.0, "dry_run": False,
                 "hardware_verified": True, "backend": "nosana"},
                {"submission_id": 3, "status": "VERIFIED", "metric_value": 3.0, "dry_run": False,
                 "hardware_verified": True, "backend": "nosana"},
            ],
        }
        board = build_leaderboard(payload)
        verdicts = [row["verdict"] for row in board["entries"]]
        self.assertEqual(verdicts[0], "VERIFIED")
        self.assertIn("MISMATCH", verdicts)
        self.assertIn("PENDING", verdicts)
        self.assertFalse(board["dry_run"])
        self.assertEqual(board["live_hardware_verified_entries"], 1)


if __name__ == "__main__":
    unittest.main()
