"""Canonical contribution-ledger hashing and dry-run snapshot CLI."""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))

import record_pool_snapshot as snap  # noqa: E402

LEDGER = os.path.join(ROOT, "tests", "fixtures", "pool_ledger_campaign1.json")
EMPTY = os.path.join(ROOT, "tests", "fixtures", "pool_ledger_empty.json")
POOL = os.path.join(ROOT, "tests", "fixtures", "pool_payouts_campaign1.json")
DEPLOYMENT = os.path.join(
    ROOT, "contracts", "deployments", "shard0-5680-pool-contribution-registry.json"
)
CLI = os.path.join(ROOT, "tools", "record_pool_snapshot.py")


def run_cli(args, cwd=None):
    return subprocess.run(
        [sys.executable, CLI, *args],
        cwd=cwd or ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=20,
    )


class CanonicalLedgerHashTests(unittest.TestCase):
    def test_hash_is_sha256_of_canonical_json_and_ignores_created_at(self):
        with open(LEDGER, encoding="utf-8") as fh:
            payload = json.load(fh)
        ledger = snap.extract_ledger(payload, campaign_id=1)
        digest = snap.ledger_hash(ledger)
        expected = "0x" + hashlib.sha256(snap.canonical_ledger_bytes(ledger)).hexdigest()
        self.assertEqual(digest, expected)
        self.assertTrue(digest.startswith("0x"))
        self.assertEqual(len(digest), 66)

        shuffled = {
            "summary": payload["summary"],
            "entries": list(reversed(payload["entries"])),
            "campaign_id": 1,
        }
        shuffled["entries"][0] = dict(shuffled["entries"][0], created_at=1.0)
        again = snap.extract_ledger(shuffled, campaign_id=1)
        self.assertEqual(snap.ledger_hash(again), digest)
        self.assertNotIn("created_at", again["entries"][0])

    def test_hash_changes_when_credited_units_change(self):
        with open(LEDGER, encoding="utf-8") as fh:
            payload = json.load(fh)
        base = snap.ledger_hash(snap.extract_ledger(payload, campaign_id=1))
        payload["entries"][0]["credit_units"] = 49
        payload["summary"]["totals"]["credited_units"] = 49
        payload["summary"]["workers"][0]["credited_units"] = 49
        changed = snap.ledger_hash(snap.extract_ledger(payload, campaign_id=1))
        self.assertNotEqual(base, changed)

    def test_campaign1_fixture_totals(self):
        ledger = snap.extract_ledger(snap.load_json_file(LEDGER), campaign_id=1)
        self.assertEqual(snap.total_credits(ledger), 50)
        self.assertEqual(snap.credited_worker_count(ledger), 1)


class EmptyCreditRefusalTests(unittest.TestCase):
    def test_build_plan_refuses_zero_credits(self):
        ledger = snap.extract_ledger(snap.load_json_file(EMPTY), campaign_id=1)
        deployment = snap.load_deployment_record(DEPLOYMENT)
        with self.assertRaises(snap.SnapshotError) as ctx:
            snap.build_plan(ledger=ledger, deployment=deployment)
        self.assertIn("totalCredits == 0", str(ctx.exception))

    def test_cli_refuses_empty_credits_and_does_not_broadcast(self):
        proc = run_cli(["--campaign-id", "1", "--ledger", EMPTY, "--json"])
        self.assertEqual(proc.returncode, 2, proc.stderr + proc.stdout)
        self.assertIn("totalCredits == 0", proc.stderr)
        self.assertNotIn("recordSnapshot", proc.stdout)


class DryRunCliTests(unittest.TestCase):
    def test_dry_run_json_prepares_calldata_without_broadcast(self):
        proc = run_cli(["--campaign-id", "1", "--ledger", LEDGER, "--json"])
        self.assertEqual(proc.returncode, 0, proc.stderr + proc.stdout)
        plan = json.loads(proc.stdout)
        self.assertEqual(plan["mode"], "dry-run")
        self.assertFalse(plan["broadcast"])
        self.assertEqual(plan["campaignId"], 1)
        self.assertEqual(plan["totalCredits"], 50)
        self.assertEqual(plan["workerCount"], 1)
        self.assertEqual(plan["chainId"], 5680)
        self.assertEqual(
            plan["contract"]["address"],
            "0x976f49fc6befc4ceefef501c8ebbd72c93e1f87b",
        )
        self.assertTrue(plan["recordSnapshot"]["calldata"].startswith("0xe0aa10d5"))
        self.assertIsNone(plan["recordCredits"])
        self.assertIn("Dry-run only", plan["note"])
        self.assertNotIn("private", proc.stdout.lower())

        ledger = snap.extract_ledger(snap.load_json_file(LEDGER), campaign_id=1)
        self.assertEqual(plan["ledgerHash"], snap.ledger_hash(ledger))
        expected = snap.encode_record_snapshot(1, plan["ledgerHash"], 50, 1)
        self.assertEqual(plan["recordSnapshot"]["calldata"], expected)

    def test_dry_run_human_output_and_optional_credits(self):
        proc = run_cli(
            [
                "--campaign-id",
                "1",
                "--ledger",
                LEDGER,
                "--record-credits",
                "--pool",
                POOL,
            ]
        )
        self.assertEqual(proc.returncode, 0, proc.stderr + proc.stdout)
        self.assertIn("mode          : dry-run", proc.stdout)
        self.assertIn("broadcast     : False", proc.stdout)
        self.assertIn("totalCredits  : 50", proc.stdout)
        self.assertIn("recordSnapshot:", proc.stdout)
        self.assertIn("recordCredits :", proc.stdout)
        self.assertIn("0x302a51f26b9844ff8053aec4eff9ba219e7f0ee3", proc.stdout)
        self.assertIn("No transaction was signed or broadcast", proc.stdout)

    def test_broadcast_requires_key_file_and_never_prints_key_material(self):
        proc = run_cli(["--campaign-id", "1", "--ledger", LEDGER, "--broadcast"])
        self.assertEqual(proc.returncode, 2)
        self.assertIn("--broadcast requires --key-file", proc.stderr)

        marker = "not-a-private-key-material"
        tmp = tempfile.mkdtemp()
        key_path = os.path.join(tmp, "resolver.key")
        try:
            with open(key_path, "w", encoding="utf-8") as fh:
                fh.write(marker)
            proc = run_cli(
                [
                    "--campaign-id",
                    "1",
                    "--ledger",
                    LEDGER,
                    "--broadcast",
                    "--key-file",
                    key_path,
                    "--rpc",
                    "http://127.0.0.1:1",
                ]
            )
            combined = proc.stdout + proc.stderr
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn("key file must contain a 32-byte hex private key", proc.stderr)
            self.assertNotIn(marker, combined)
        finally:
            os.remove(key_path)
            os.rmdir(tmp)


class DeploymentMetadataTests(unittest.TestCase):
    def test_load_shard0_registry_deployment(self):
        record = snap.load_deployment_record(DEPLOYMENT)
        self.assertEqual(record["chainId"], 5680)
        self.assertEqual(record["contractName"], "PoolContributionRegistry")
        self.assertEqual(
            record["contractAddress"],
            "0x976f49fc6befc4ceefef501c8ebbd72c93e1f87b",
        )
        self.assertEqual(record["owner"], "0x302A51F26b9844fF8053AEC4Eff9bA219e7F0ee3")
        self.assertEqual(record["resolver"], "0x302A51F26b9844fF8053AEC4Eff9bA219e7F0ee3")
        snapshot = record["initialSnapshot"]
        self.assertEqual(snapshot["snapshotId"], 0)
        self.assertEqual(snapshot["campaignId"], 1)
        self.assertEqual(
            snapshot["ledgerHash"],
            "0x1412dfc3b227defb7825049422bc32d68846586863e5f5502399b5fb6499b9bf",
        )
        self.assertEqual(snapshot["totalCredits"], 50)
        self.assertEqual(snapshot["workerCount"], 1)
        self.assertEqual(
            snapshot["txHash"],
            "0xa0027c64aa75fb579b4b70af5eae385b0ceec72df367cc46113b1781377583e2",
        )
        self.assertEqual(snapshot["blockNumber"], 600542)
        snapshot1 = record["snapshot1"]
        self.assertEqual(snapshot1["snapshotId"], 1)
        self.assertEqual(snapshot1["campaignId"], 1)
        self.assertEqual(snapshot1["totalCredits"], 100)
        self.assertEqual(snapshot1["workerCount"], 2)
        self.assertEqual(
            snapshot1["ledgerHash"],
            "0xdf7d517562b8ee6fa6609ced19f4c43b5baa8c63b54923d263ed94f63a13f714",
        )
        self.assertEqual(
            snapshot1["txHash"],
            "0x4605fca33596348aeb6333dce7d52cdcfaf11c5e878a8c5d25670072a4596012",
        )
        self.assertEqual(snapshot1["blockNumber"], 601980)
        self.assertEqual(record["verified"]["snapshotCount()"], 2)
        self.assertEqual(record["blockNumber"], 595194)
        self.assertEqual(
            record["deployTxHash"],
            "0xe6603dccda5d3beac7b433a174760b0dc435553cef04e4913844cdeb69aad074",
        )

    def test_missing_deployment_file_errors(self):
        with self.assertRaises(snap.SnapshotError):
            snap.load_deployment_record(os.path.join(ROOT, "contracts", "deployments", "missing.json"))

    def test_cli_paths_stay_inside_trusted_roots(self):
        confined = snap.confine_input_file(LEDGER, label="JSON file")
        self.assertEqual(os.path.realpath(confined), os.path.realpath(LEDGER))
        with self.assertRaises(snap.SnapshotError):
            snap.confine_input_file("/etc/hosts", label="JSON file")
        with self.assertRaises(snap.SnapshotError):
            snap.confine_input_file("bad\x00ledger.json", label="JSON file")
        proc = run_cli(["--campaign-id", "1", "--ledger", "/etc/hosts", "--json"])
        self.assertEqual(proc.returncode, 2, proc.stderr + proc.stdout)
        self.assertIn("must stay under", proc.stderr)


if __name__ == "__main__":
    unittest.main()
