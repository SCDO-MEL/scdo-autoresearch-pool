#!/usr/bin/env python3
"""Local EVM tests for PoolRewardDistributor.sol (SCDO Shard0, chain id 5680)."""
from __future__ import annotations

import unittest
from pathlib import Path

import solcx
from eth_tester import EthereumTester, PyEVMBackend
from web3 import Web3
from web3.providers.eth_tester import EthereumTesterProvider

HERE = Path(__file__).resolve().parent
CONTRACTS = HERE.parent if (HERE.parent / "PoolRewardDistributor.sol").exists() else HERE
DIST_SOL = CONTRACTS / "PoolRewardDistributor.sol"
REG_SOL = CONTRACTS / "PoolContributionRegistry.sol"
CHAIN_ID = 5680
SOLC = "0.8.24"
ZERO_ADDR = "0x0000000000000000000000000000000000000000"


def compile_pair():
    try:
        solcx.set_solc_version(SOLC)
    except Exception:
        solcx.install_solc(SOLC)
        solcx.set_solc_version(SOLC)
    compiled = {}
    for path, name in (
        (REG_SOL, "PoolContributionRegistry"),
        (DIST_SOL, "PoolRewardDistributor"),
    ):
        artifacts = solcx.compile_files(
            [str(path)],
            output_values=["abi", "bin"],
            solc_version=SOLC,
            optimize=True,
            optimize_runs=200,
            evm_version="paris",
        )
        match = next(item for key, item in artifacts.items() if key.endswith(":" + name))
        compiled[name] = (match["abi"], match["bin"])
    return compiled


COMPILED = None


def artifacts():
    global COMPILED
    if COMPILED is None:
        COMPILED = compile_pair()
    return COMPILED


def shard0_tester(chain_id):
    backend = PyEVMBackend()
    backend.chain.chain_id = int(chain_id)
    tester = EthereumTester(backend=backend)
    w3 = Web3(EthereumTesterProvider(tester))
    return tester, w3


class PoolRewardDistributorTests(unittest.TestCase):
    compiled = None

    @classmethod
    def setUpClass(cls):
        cls.compiled = artifacts()

    def setUp(self):
        self._boot(CHAIN_ID)

    def _boot(self, chain_id):
        self.tester, self.w3 = shard0_tester(chain_id)
        accounts = list(self.w3.eth.accounts)
        self.owner, self.resolver, self.funder, self.stranger = accounts[:4]
        self.worker_a, self.worker_b = accounts[4], accounts[5]
        self.registry = None
        self.distributor = None

    def deploy(self, resolver=None, registry=None):
        resolver = self.resolver if resolver is None else resolver
        reg_abi, reg_bin = self.compiled["PoolContributionRegistry"]
        Registry = self.w3.eth.contract(abi=reg_abi, bytecode=reg_bin)
        receipt = self.w3.eth.wait_for_transaction_receipt(
            Registry.constructor(self.resolver).transact({"from": self.owner})
        )
        self.assertEqual(receipt.status, 1)
        self.registry = self.w3.eth.contract(address=receipt.contractAddress, abi=reg_abi)
        dist_abi, dist_bin = self.compiled["PoolRewardDistributor"]
        Dist = self.w3.eth.contract(abi=dist_abi, bytecode=dist_bin)
        target = self.registry.address if registry is None else registry
        receipt = self.w3.eth.wait_for_transaction_receipt(
            Dist.constructor(resolver, target).transact({"from": self.owner})
        )
        self.assertEqual(receipt.status, 1)
        self.distributor = self.w3.eth.contract(address=receipt.contractAddress, abi=dist_abi)
        return self.distributor

    def send(self, fn, sender, value=0):
        tx = fn.transact({"from": sender, "value": value})
        receipt = self.w3.eth.wait_for_transaction_receipt(tx)
        self.assertEqual(receipt.status, 1)
        return receipt

    def future_deadline(self, ahead=3600):
        return int(self.w3.eth.get_block("latest")["timestamp"]) + int(ahead)

    def record_snapshot(self, campaign_id, total_credits, worker_count):
        receipt = self.send(
            self.registry.functions.recordSnapshot(
                campaign_id, b"\x14" * 32, total_credits, worker_count
            ),
            self.resolver,
        )
        self.assertEqual(receipt.status, 1)
        return self.registry.functions.snapshotCount().call() - 1

    def travel(self, seconds):
        now = self.w3.eth.get_block("latest")["timestamp"]
        self.tester.time_travel(now + int(seconds))
        self.tester.mine_block()

    def gas_paid(self, receipt):
        tx = self.w3.eth.get_transaction(receipt.transactionHash)
        price = getattr(receipt, "effectiveGasPrice", None) or tx.gasPrice
        return int(receipt.gasUsed) * int(price)

    def funded_pool(self, campaign_id=1, reward=9, credits=3, workers=2):
        pool = self.deploy()
        self.send(pool.functions.createPool(campaign_id, self.future_deadline()), self.funder, reward)
        snapshot = self.record_snapshot(campaign_id, credits, workers)
        return pool, snapshot

    def test_abi_exposes_payout_lifecycle(self):
        abi, bytecode = self.compiled["PoolRewardDistributor"]
        functions = {entry.get("name") for entry in abi if entry.get("type") == "function"}
        events = {entry.get("name") for entry in abi if entry.get("type") == "event"}
        for name in (
            "createPool",
            "topUpPool",
            "finalizePool",
            "claim",
            "reclaimUnclaimed",
            "getPool",
            "entitlementOf",
            "owner",
            "resolver",
            "registry",
        ):
            self.assertIn(name, functions)
        for name in (
            "PoolCreated",
            "PoolToppedUp",
            "PoolFinalized",
            "RewardClaimed",
            "UnclaimedReclaimed",
        ):
            self.assertIn(name, events)
        self.assertGreater(len(bytecode), 100)

    def test_constructor_rejects_wrong_chain_and_zero_registry(self):
        self._boot(1)
        with self.assertRaises(Exception):
            self.deploy()
        self._boot(CHAIN_ID)
        with self.assertRaises(Exception):
            self.deploy(registry=ZERO_ADDR)

    def test_constructor_stores_owner_resolver_registry(self):
        pool = self.deploy()
        self.assertEqual(pool.functions.owner().call(), self.owner)
        self.assertEqual(pool.functions.resolver().call(), self.resolver)
        self.assertEqual(pool.functions.registry().call(), self.registry.address)
        self.assertEqual(pool.functions.SCDO_SHARD0_CHAIN_ID().call(), 5680)

    def test_create_pool_requires_value_and_future_deadline(self):
        pool = self.deploy()
        deadline = self.future_deadline()
        with self.assertRaises(Exception):
            pool.functions.createPool(1, deadline).transact({"from": self.funder, "value": 0})
        now = int(self.w3.eth.get_block("latest")["timestamp"])
        with self.assertRaises(Exception):
            pool.functions.createPool(1, now).transact({"from": self.funder, "value": 1000})
        receipt = self.send(pool.functions.createPool(1, deadline), self.funder, 1000)
        created = pool.events.PoolCreated().process_receipt(receipt)[0]["args"]
        self.assertEqual(created["campaignId"], 1)
        self.assertEqual(created["amount"], 1000)
        stored = pool.functions.getPool(1).call()
        self.assertEqual(stored[0], self.funder)
        self.assertEqual(stored[2], 1000)
        self.assertEqual(stored[3], 1000)
        with self.assertRaises(Exception):
            pool.functions.createPool(1, deadline).transact({"from": self.funder, "value": 1})

    def test_top_up_only_before_finalize(self):
        pool = self.deploy()
        with self.assertRaises(Exception):
            pool.functions.topUpPool(1).transact({"from": self.funder, "value": 5})
        self.send(pool.functions.createPool(1, self.future_deadline()), self.funder, 100)
        self.send(pool.functions.topUpPool(1), self.stranger, 50)
        self.assertEqual(pool.functions.getPool(1).call()[2], 150)
        snapshot = self.record_snapshot(1, 3, 2)
        self.send(
            pool.functions.finalizePool(1, snapshot, [self.worker_a, self.worker_b], [1, 2]),
            self.resolver,
        )
        with self.assertRaises(Exception):
            pool.functions.topUpPool(1).transact({"from": self.funder, "value": 1})

    def test_prorata_lifecycle_leaves_rounding_dust(self):
        pool = self.deploy()
        self.send(pool.functions.createPool(7, self.future_deadline()), self.funder, 10)
        snapshot = self.record_snapshot(7, 3, 2)
        receipt = self.send(
            pool.functions.finalizePool(7, snapshot, [self.worker_a, self.worker_b], [1, 2]),
            self.owner,
        )
        finalized = pool.events.PoolFinalized().process_receipt(receipt)[0]["args"]
        self.assertEqual(finalized["totalCredits"], 3)
        self.assertEqual(pool.functions.entitlementOf(7, self.worker_a).call(), 3)
        self.assertEqual(pool.functions.entitlementOf(7, self.worker_b).call(), 6)

        before_a = self.w3.eth.get_balance(self.worker_a)
        receipt = self.send(pool.functions.claim(7), self.worker_a)
        self.assertEqual(
            self.w3.eth.get_balance(self.worker_a),
            before_a + 3 - self.gas_paid(receipt),
        )
        claimed = pool.events.RewardClaimed().process_receipt(receipt)[0]["args"]
        self.assertEqual(claimed["amount"], 3)

        before_b = self.w3.eth.get_balance(self.worker_b)
        receipt = self.send(pool.functions.claim(7), self.worker_b)
        self.assertEqual(
            self.w3.eth.get_balance(self.worker_b),
            before_b + 6 - self.gas_paid(receipt),
        )
        stored = pool.functions.getPool(7).call()
        self.assertEqual(stored[3], 1)
        self.assertEqual(stored[6], 9)
        self.assertEqual(self.w3.eth.get_balance(pool.address), 1)

    def test_double_claim_and_uncredited_claim_rejected(self):
        pool, snapshot = self.funded_pool()
        self.send(
            pool.functions.finalizePool(1, snapshot, [self.worker_a, self.worker_b], [1, 2]),
            self.resolver,
        )
        self.send(pool.functions.claim(1), self.worker_a)
        with self.assertRaises(Exception):
            pool.functions.claim(1).transact({"from": self.worker_a})
        with self.assertRaises(Exception):
            pool.functions.claim(1).transact({"from": self.stranger})
        with self.assertRaises(Exception):
            pool.functions.claim(99).transact({"from": self.worker_a})

    def test_unauthorized_finalize_rejected(self):
        pool, snapshot = self.funded_pool()
        args = (1, snapshot, [self.worker_a, self.worker_b], [1, 2])
        with self.assertRaises(Exception):
            pool.functions.finalizePool(*args).transact({"from": self.stranger})
        with self.assertRaises(Exception):
            pool.functions.finalizePool(*args).transact({"from": self.funder})
        self.send(pool.functions.finalizePool(*args), self.resolver)
        with self.assertRaises(Exception):
            pool.functions.finalizePool(*args).transact({"from": self.resolver})

    def test_finalize_rejects_snapshot_mismatch_and_bad_credit_rows(self):
        pool = self.deploy()
        self.send(pool.functions.createPool(1, self.future_deadline()), self.funder, 9)
        snap_ok = self.record_snapshot(1, 3, 2)
        snap_other = self.record_snapshot(2, 3, 2)
        snap_zero = self.record_snapshot(1, 0, 0)
        bad_calls = (
            (1, snap_other, [self.worker_a, self.worker_b], [1, 2]),
            (1, snap_zero, [self.worker_a], [1]),
            (1, 99, [self.worker_a, self.worker_b], [1, 2]),
            (1, snap_ok, [self.worker_a, self.worker_b], [1]),
            (1, snap_ok, [ZERO_ADDR, self.worker_b], [1, 2]),
            (1, snap_ok, [self.worker_a, self.worker_a], [1, 2]),
            (1, snap_ok, [self.worker_a, self.worker_b], [1, 1]),
            (1, snap_ok, [self.worker_a, self.worker_b], [0, 3]),
            (1, snap_ok, [self.worker_a], [3]),
        )
        for call in bad_calls:
            with self.assertRaises(Exception):
                pool.functions.finalizePool(*call).transact({"from": self.resolver})

    def test_reclaim_unclaimed_after_deadline(self):
        pool = self.deploy()
        deadline = self.future_deadline(100)
        self.send(pool.functions.createPool(1, deadline), self.funder, 10)
        snapshot = self.record_snapshot(1, 3, 2)
        self.send(
            pool.functions.finalizePool(1, snapshot, [self.worker_a, self.worker_b], [1, 2]),
            self.resolver,
        )
        self.send(pool.functions.claim(1), self.worker_a)
        with self.assertRaises(Exception):
            pool.functions.reclaimUnclaimed(1, self.funder).transact({"from": self.funder})
        with self.assertRaises(Exception):
            pool.functions.reclaimUnclaimed(1, self.funder).transact({"from": self.stranger})
        self.travel(101)
        with self.assertRaises(Exception):
            pool.functions.reclaimUnclaimed(1, ZERO_ADDR).transact({"from": self.funder})
        before = self.w3.eth.get_balance(self.funder)
        receipt = self.send(pool.functions.reclaimUnclaimed(1, self.funder), self.owner)
        self.assertEqual(self.w3.eth.get_balance(self.funder), before + 7)
        swept = pool.events.UnclaimedReclaimed().process_receipt(receipt)[0]["args"]
        self.assertEqual(swept["amount"], 7)
        stored = pool.functions.getPool(1).call()
        self.assertEqual(stored[3], 0)
        self.assertTrue(stored[8])
        with self.assertRaises(Exception):
            pool.functions.claim(1).transact({"from": self.worker_b})
        with self.assertRaises(Exception):
            pool.functions.reclaimUnclaimed(1, self.funder).transact({"from": self.funder})
        self.assertEqual(self.w3.eth.get_balance(pool.address), 0)

    def test_source_targets_shard0(self):
        text = DIST_SOL.read_text()
        self.assertIn("pragma solidity ^0.8.20;", text)
        self.assertIn("SCDO_SHARD0_CHAIN_ID = 5680", text)
        self.assertIn("immutable registry", text)
        self.assertNotIn("tx.origin", text)


if __name__ == "__main__":
    unittest.main(verbosity=2)
