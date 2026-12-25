#!/usr/bin/env python3
"""Automated unit tests for PoolContributionRegistry.sol on a local EVM with chain_id=5680."""
from __future__ import annotations

import sys
from pathlib import Path

from eth_tester import EthereumTester, PyEVMBackend
from web3 import Web3
from web3.providers.eth_tester import EthereumTesterProvider
import solcx

ROOT = Path(__file__).resolve().parents[1]
SOL_PATH = ROOT / "PoolContributionRegistry.sol"
if not SOL_PATH.exists():
    SOL_PATH = ROOT / "contracts" / "PoolContributionRegistry.sol"

CHAIN_ID = 5680
SOLC_VERSION = "0.8.24"


def compile_contract():
    try:
        solcx.set_solc_version(SOLC_VERSION)
    except Exception:
        solcx.install_solc(SOLC_VERSION)
        solcx.set_solc_version(SOLC_VERSION)

    source = SOL_PATH.read_text()
    out = solcx.compile_source(
        source,
        output_values=["abi", "bin"],
        solc_version=SOLC_VERSION,
        optimize=True,
        optimize_runs=200,
        evm_version="paris",
    )
    key = [k for k in out if k.endswith(":PoolContributionRegistry")][0]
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
        self.stranger = self.accounts[2]
        self.payout = self.accounts[3]
        self.abi, self.bytecode = compile_contract()
        self.contract = None

    def deploy(self, resolver=None):
        resolver = resolver or self.resolver
        Contract = self.w3.eth.contract(abi=self.abi, bytecode=self.bytecode)
        tx = Contract.constructor(resolver).transact({"from": self.owner})
        rcpt = self.w3.eth.wait_for_transaction_receipt(tx)
        assert rcpt.status == 1, rcpt
        self.contract = self.w3.eth.contract(address=rcpt.contractAddress, abi=self.abi)
        return self.contract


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


@test("constructor rejects wrong chainid")
def t_ctor_wrong_chain():
    h = Harness(chain_id=1)
    expect_revert(lambda: h.deploy())


@test("constructor accepts chainid 5680 and stores owner/resolver")
def t_ctor_ok():
    h = Harness()
    c = h.deploy()
    assert c.functions.owner().call() == h.owner
    assert c.functions.resolver().call() == h.resolver
    assert c.functions.SCDO_SHARD0_CHAIN_ID().call() == 5680
    assert c.functions.snapshotCount().call() == 0


@test("resolver records snapshot and credits; stranger cannot")
def t_record_snapshot_and_credits():
    h = Harness()
    c = h.deploy()
    ledger = b"\x14" * 32
    expect_revert(
        lambda: c.functions.recordSnapshot(1, ledger, 50, 1).transact({"from": h.stranger})
    )
    tx = c.functions.recordSnapshot(1, ledger, 50, 1).transact({"from": h.resolver})
    rcpt = h.w3.eth.wait_for_transaction_receipt(tx)
    logs = c.events.SnapshotRecorded().process_receipt(rcpt)
    assert logs[0]["args"]["snapshotId"] == 0
    assert logs[0]["args"]["campaignId"] == 1
    assert logs[0]["args"]["totalCredits"] == 50
    snap = c.functions.getSnapshot(0).call()
    assert snap[0] == 1
    assert snap[1] == ledger
    assert snap[2] == 50
    assert snap[3] == 1
    assert c.functions.snapshotCount().call() == 1

    expect_revert(
        lambda: c.functions.recordCredits(1, [h.payout], [50]).transact({"from": h.stranger})
    )
    expect_revert(
        lambda: c.functions.recordCredits(1, [h.payout], [50, 1]).transact({"from": h.resolver})
    )
    tx = c.functions.recordCredits(1, [h.payout], [50]).transact({"from": h.owner})
    h.w3.eth.wait_for_transaction_receipt(tx)
    assert c.functions.credits(1, h.payout).call() == 50


@test("source is the deployed registry, not a draft")
def t_source_title():
    text = SOL_PATH.read_text()
    assert "deployed on SCDO Shard0 mainnet" in text
    assert "DRAFT for cost estimation only" not in text
    assert "Holds no funds: no payable functions." in text


def main():
    tests = [
        t_ctor_wrong_chain,
        t_ctor_ok,
        t_record_snapshot_and_credits,
        t_source_title,
    ]
    print(f"Running {len(tests)} tests against {SOL_PATH} ...")
    for t in tests:
        t()
    print()
    print(f"RESULT: {len(PASSES)} passed, {len(FAILS)} failed")
    for name, err in FAILS:
        print(f"  - {name}: {err}")
    return 0 if not FAILS else 1


if __name__ == "__main__":
    sys.exit(main())
