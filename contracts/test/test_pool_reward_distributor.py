#!/usr/bin/env python3
"""Automated unit tests for PoolRewardDistributor.sol on a local EVM with chain_id=5680."""
from __future__ import annotations

import sys
from pathlib import Path

from eth_tester import EthereumTester, PyEVMBackend
from web3 import Web3
from web3.providers.eth_tester import EthereumTesterProvider
import solcx

ROOT = Path(__file__).resolve().parents[1]
DIST_PATH = ROOT / "PoolRewardDistributor.sol"
REG_PATH = ROOT / "PoolContributionRegistry.sol"
if not DIST_PATH.exists():
    DIST_PATH = ROOT / "contracts" / "PoolRewardDistributor.sol"
    REG_PATH = ROOT / "contracts" / "PoolContributionRegistry.sol"

CHAIN_ID = 5680
SOLC_VERSION = "0.8.24"
ZERO = "0x0000000000000000000000000000000000000000"


def _ensure_solc():
    try:
        solcx.set_solc_version(SOLC_VERSION)
    except Exception:
        solcx.install_solc(SOLC_VERSION)
        solcx.set_solc_version(SOLC_VERSION)


def compile_named(path: Path, name: str):
    _ensure_solc()
    out = solcx.compile_source(
        path.read_text(),
        output_values=["abi", "bin"],
        solc_version=SOLC_VERSION,
        optimize=True,
        optimize_runs=200,
        evm_version="paris",
    )
    key = [k for k in out if k.endswith(":" + name)][0]
    return out[key]["abi"], out[key]["bin"]


def make_backend(chain_id: int = CHAIN_ID) -> PyEVMBackend:
    backend = PyEVMBackend()
    type(backend.chain).chain_id = int(chain_id)
    return backend


class Harness:
    def __init__(self, chain_id: int = CHAIN_ID):
        self.backend = make_backend(chain_id)
        self.tester = EthereumTester(backend=self.backend)
        self.w3 = Web3(EthereumTesterProvider(self.tester))
        self.accounts = self.w3.eth.accounts
        self.owner = self.accounts[0]
        self.resolver = self.accounts[1]
        self.funder = self.accounts[2]
        self.stranger = self.accounts[3]
        self.worker_a = self.accounts[4]
        self.worker_b = self.accounts[5]
        self.worker_c = self.accounts[6]
        self.reg_abi, self.reg_bin = compile_named(REG_PATH, "PoolContributionRegistry")
        self.dist_abi, self.dist_bin = compile_named(DIST_PATH, "PoolRewardDistributor")
        self.registry = None
        self.contract = None

    def deploy(self, resolver=None, registry=None):
        resolver = resolver or self.resolver
        Registry = self.w3.eth.contract(abi=self.reg_abi, bytecode=self.reg_bin)
        tx = Registry.constructor(self.resolver).transact({"from": self.owner})
        rcpt = self.w3.eth.wait_for_transaction_receipt(tx)
        assert rcpt.status == 1, rcpt
        self.registry = self.w3.eth.contract(address=rcpt.contractAddress, abi=self.reg_abi)
        registry = registry or self.registry.address
        Dist = self.w3.eth.contract(abi=self.dist_abi, bytecode=self.dist_bin)
        tx = Dist.constructor(resolver, registry).transact({"from": self.owner})
        rcpt = self.w3.eth.wait_for_transaction_receipt(tx)
        assert rcpt.status == 1, rcpt
        self.contract = self.w3.eth.contract(address=rcpt.contractAddress, abi=self.dist_abi)
        return self.contract

    def mine_time(self, seconds: int):
        now = self.w3.eth.get_block("latest")["timestamp"]
        self.tester.time_travel(now + int(seconds))
        self.tester.mine_block()

    def deadline(self, seconds_ahead: int = 3600) -> int:
        return int(self.w3.eth.get_block("latest")["timestamp"]) + int(seconds_ahead)

    def record_snapshot(self, campaign_id: int, total_credits: int, worker_count: int, ledger=None):
        ledger = ledger or (b"\x14" * 32)
        tx = self.registry.functions.recordSnapshot(
            campaign_id, ledger, total_credits, worker_count
        ).transact({"from": self.resolver})
        rcpt = self.w3.eth.wait_for_transaction_receipt(tx)
        assert rcpt.status == 1, rcpt
        return self.registry.functions.snapshotCount().call() - 1

    def bal(self, addr):
        return self.w3.eth.get_balance(addr)

    def tx_cost(self, rcpt):
        gas_price = rcpt.effectiveGasPrice if hasattr(rcpt, "effectiveGasPrice") else self.w3.eth.get_transaction(rcpt.transactionHash).gasPrice
        return int(rcpt.gasUsed) * int(gas_price)


PASSES = []
FAILS = []


def test(name):
    def deco(fn):
        def runner():
            try:
                fn()
                PASSES.append(name)
                print(f"PASS  {name}")
            except Exception as e:
                FAILS.append((name, e))
                print(f"FAIL  {name}: {e!r}")

        return runner

    return deco


def expect_revert(fn):
    try:
        fn()
    except Exception as e:
        msg = str(e).lower()
        if "revert" in msg or "execution" in msg or "vm error" in msg or "failed" in msg:
            return
        raise
    raise AssertionError("expected revert, but call succeeded")


@test("compilation produces ABI with the payout lifecycle functions")
def t_compile_abi():
    abi, bytecode = compile_named(DIST_PATH, "PoolRewardDistributor")
    names = {item.get("name") for item in abi if item.get("type") == "function"}
    for required in (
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
        assert required in names, required
    assert bytecode and len(bytecode) > 100
    events = {item.get("name") for item in abi if item.get("type") == "event"}
    for required in ("PoolCreated", "PoolToppedUp", "PoolFinalized", "RewardClaimed", "UnclaimedReclaimed"):
        assert required in events, required


@test("constructor rejects wrong chainid and zero registry")
def t_ctor_guards():
    h = Harness(chain_id=1)
    expect_revert(lambda: h.deploy())
    h = Harness()
    expect_revert(lambda: h.deploy(registry=ZERO))


@test("constructor stores immutable owner, resolver, and registry")
def t_ctor_ok():
    h = Harness()
    c = h.deploy()
    assert c.functions.owner().call() == h.owner
    assert c.functions.resolver().call() == h.resolver
    assert c.functions.registry().call() == h.registry.address
    assert c.functions.SCDO_SHARD0_CHAIN_ID().call() == 5680


@test("createPool requires value and a future deadline")
def t_create_pool_guards():
    h = Harness()
    c = h.deploy()
    deadline = h.deadline()
    expect_revert(lambda: c.functions.createPool(1, deadline).transact({"from": h.funder, "value": 0}))
    past = int(h.w3.eth.get_block("latest")["timestamp"])
    expect_revert(lambda: c.functions.createPool(1, past).transact({"from": h.funder, "value": 1000}))
    tx = c.functions.createPool(1, deadline).transact({"from": h.funder, "value": 1000})
    rcpt = h.w3.eth.wait_for_transaction_receipt(tx)
    logs = c.events.PoolCreated().process_receipt(rcpt)
    assert logs[0]["args"]["campaignId"] == 1
    assert logs[0]["args"]["amount"] == 1000
    pool = c.functions.getPool(1).call()
    assert pool[0] == h.funder
    assert pool[2] == 1000
    assert pool[3] == 1000
    expect_revert(lambda: c.functions.createPool(1, deadline).transact({"from": h.funder, "value": 1}))


@test("topUpPool adds funds only before finalization")
def t_top_up():
    h = Harness()
    c = h.deploy()
    deadline = h.deadline()
    expect_revert(lambda: c.functions.topUpPool(1).transact({"from": h.funder, "value": 5}))
    c.functions.createPool(1, deadline).transact({"from": h.funder, "value": 100})
    h.w3.eth.wait_for_transaction_receipt(
        c.functions.topUpPool(1).transact({"from": h.stranger, "value": 50})
    )
    pool = c.functions.getPool(1).call()
    assert pool[2] == 150
    snap = h.record_snapshot(1, 3, 2)
    c.functions.finalizePool(1, snap, [h.worker_a, h.worker_b], [1, 2]).transact({"from": h.resolver})
    expect_revert(lambda: c.functions.topUpPool(1).transact({"from": h.funder, "value": 1}))


@test("full pro-rata lifecycle pays each worker and leaves rounding dust")
def t_prorata_lifecycle_and_dust():
    h = Harness()
    c = h.deploy()
    deadline = h.deadline()
    reward = 10
    c.functions.createPool(7, deadline).transact({"from": h.funder, "value": reward})
    snap = h.record_snapshot(7, 3, 2)
    tx = c.functions.finalizePool(7, snap, [h.worker_a, h.worker_b], [1, 2]).transact({"from": h.owner})
    rcpt = h.w3.eth.wait_for_transaction_receipt(tx)
    logs = c.events.PoolFinalized().process_receipt(rcpt)
    assert logs[0]["args"]["totalCredits"] == 3
    assert c.functions.entitlementOf(7, h.worker_a).call() == 3  # 10 * 1 / 3
    assert c.functions.entitlementOf(7, h.worker_b).call() == 6  # 10 * 2 / 3

    before_a = h.bal(h.worker_a)
    tx = c.functions.claim(7).transact({"from": h.worker_a})
    rcpt = h.w3.eth.wait_for_transaction_receipt(tx)
    assert h.bal(h.worker_a) == before_a + 3 - h.tx_cost(rcpt)
    logs = c.events.RewardClaimed().process_receipt(rcpt)
    assert logs[0]["args"]["amount"] == 3

    before_b = h.bal(h.worker_b)
    tx = c.functions.claim(7).transact({"from": h.worker_b})
    rcpt = h.w3.eth.wait_for_transaction_receipt(tx)
    assert h.bal(h.worker_b) == before_b + 6 - h.tx_cost(rcpt)

    pool = c.functions.getPool(7).call()
    assert pool[3] == 1  # remaining dust
    assert pool[6] == 9  # allocated
    assert h.bal(c.address) == 1


@test("double-claim and uncredited claim are rejected")
def t_double_claim():
    h = Harness()
    c = h.deploy()
    c.functions.createPool(1, h.deadline()).transact({"from": h.funder, "value": 9})
    snap = h.record_snapshot(1, 3, 2)
    c.functions.finalizePool(1, snap, [h.worker_a, h.worker_b], [1, 2]).transact({"from": h.resolver})
    c.functions.claim(1).transact({"from": h.worker_a})
    expect_revert(lambda: c.functions.claim(1).transact({"from": h.worker_a}))
    expect_revert(lambda: c.functions.claim(1).transact({"from": h.stranger}))
    expect_revert(lambda: c.functions.claim(99).transact({"from": h.worker_a}))


@test("unauthorized finalize is rejected")
def t_unauthorized_finalize():
    h = Harness()
    c = h.deploy()
    c.functions.createPool(1, h.deadline()).transact({"from": h.funder, "value": 9})
    snap = h.record_snapshot(1, 3, 2)
    expect_revert(
        lambda: c.functions.finalizePool(1, snap, [h.worker_a, h.worker_b], [1, 2]).transact(
            {"from": h.stranger}
        )
    )
    expect_revert(
        lambda: c.functions.finalizePool(1, snap, [h.worker_a, h.worker_b], [1, 2]).transact(
            {"from": h.funder}
        )
    )
    tx = c.functions.finalizePool(1, snap, [h.worker_a, h.worker_b], [1, 2]).transact({"from": h.resolver})
    assert h.w3.eth.wait_for_transaction_receipt(tx).status == 1
    expect_revert(
        lambda: c.functions.finalizePool(1, snap, [h.worker_a, h.worker_b], [1, 2]).transact(
            {"from": h.resolver}
        )
    )


@test("finalize rejects snapshot mismatch, zero addresses, duplicates, and bad sums")
def t_finalize_validation():
    h = Harness()
    c = h.deploy()
    c.functions.createPool(1, h.deadline()).transact({"from": h.funder, "value": 9})
    snap_ok = h.record_snapshot(1, 3, 2)
    snap_other = h.record_snapshot(2, 3, 2)
    snap_zero = h.record_snapshot(1, 0, 0)

    expect_revert(
        lambda: c.functions.finalizePool(1, snap_other, [h.worker_a, h.worker_b], [1, 2]).transact(
            {"from": h.resolver}
        )
    )
    expect_revert(
        lambda: c.functions.finalizePool(1, snap_zero, [h.worker_a], [1]).transact({"from": h.resolver})
    )
    expect_revert(
        lambda: c.functions.finalizePool(1, 99, [h.worker_a, h.worker_b], [1, 2]).transact(
            {"from": h.resolver}
        )
    )
    expect_revert(
        lambda: c.functions.finalizePool(1, snap_ok, [h.worker_a, h.worker_b], [1]).transact(
            {"from": h.resolver}
        )
    )
    expect_revert(
        lambda: c.functions.finalizePool(1, snap_ok, [ZERO, h.worker_b], [1, 2]).transact(
            {"from": h.resolver}
        )
    )
    expect_revert(
        lambda: c.functions.finalizePool(1, snap_ok, [h.worker_a, h.worker_a], [1, 2]).transact(
            {"from": h.resolver}
        )
    )
    expect_revert(
        lambda: c.functions.finalizePool(1, snap_ok, [h.worker_a, h.worker_b], [1, 1]).transact(
            {"from": h.resolver}
        )
    )
    expect_revert(
        lambda: c.functions.finalizePool(1, snap_ok, [h.worker_a, h.worker_b], [0, 3]).transact(
            {"from": h.resolver}
        )
    )
    expect_revert(
        lambda: c.functions.finalizePool(1, snap_ok, [h.worker_a], [3]).transact({"from": h.resolver})
    )


@test("reclaimUnclaimed sweeps dust only after the deadline")
def t_deadline_reclaim():
    h = Harness()
    c = h.deploy()
    deadline = h.deadline(100)
    c.functions.createPool(1, deadline).transact({"from": h.funder, "value": 10})
    snap = h.record_snapshot(1, 3, 2)
    c.functions.finalizePool(1, snap, [h.worker_a, h.worker_b], [1, 2]).transact({"from": h.resolver})
    c.functions.claim(1).transact({"from": h.worker_a})
    expect_revert(
        lambda: c.functions.reclaimUnclaimed(1, h.funder).transact({"from": h.funder})
    )
    expect_revert(
        lambda: c.functions.reclaimUnclaimed(1, h.funder).transact({"from": h.stranger})
    )
    h.mine_time(101)
    expect_revert(
        lambda: c.functions.reclaimUnclaimed(1, ZERO).transact({"from": h.funder})
    )
    before = h.bal(h.funder)
    # worker_b never claimed: remaining = 10 - 3 = 7
    tx = c.functions.reclaimUnclaimed(1, h.funder).transact({"from": h.owner})
    rcpt = h.w3.eth.wait_for_transaction_receipt(tx)
    assert h.bal(h.funder) == before + 7
    logs = c.events.UnclaimedReclaimed().process_receipt(rcpt)
    assert logs[0]["args"]["amount"] == 7
    pool = c.functions.getPool(1).call()
    assert pool[3] == 0
    assert pool[8] is True
    expect_revert(lambda: c.functions.claim(1).transact({"from": h.worker_b}))
    expect_revert(lambda: c.functions.reclaimUnclaimed(1, h.funder).transact({"from": h.funder}))
    assert h.bal(c.address) == 0


@test("source targets Shard0 and documents pull-based settlement")
def t_source_notes():
    text = DIST_PATH.read_text()
    assert "pragma solidity ^0.8.20;" in text
    assert "SCDO_SHARD0_CHAIN_ID = 5680" in text
    assert "immutable registry" in text
    assert "tx.origin" not in text
    assert "PoolRewardDistributor" in text


def main():
    tests = [
        t_compile_abi,
        t_ctor_guards,
        t_ctor_ok,
        t_create_pool_guards,
        t_top_up,
        t_prorata_lifecycle_and_dust,
        t_double_claim,
        t_unauthorized_finalize,
        t_finalize_validation,
        t_deadline_reclaim,
        t_source_notes,
    ]
    print(f"Running {len(tests)} tests against {DIST_PATH} ...")
    for t in tests:
        t()
    print()
    print(f"RESULT: {len(PASSES)} passed, {len(FAILS)} failed")
    for name, err in FAILS:
        print(f"  - {name}: {err}")
    return 0 if not FAILS else 1


if __name__ == "__main__":
    sys.exit(main())
