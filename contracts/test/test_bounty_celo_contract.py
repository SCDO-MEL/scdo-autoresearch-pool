#!/usr/bin/env python3
"""Automated unit tests for AutoresearchBountyCelo.sol on a local EVM.

Runs the original 11 AutoresearchBounty tests (logic identical) against
Celo Sepolia (11142220) and Celo Mainnet (42220), plus Celo-specific chain-guard tests.
Usage: python contracts/test/test_bounty_celo_contract.py
"""
from __future__ import annotations

import sys
from pathlib import Path

from eth_tester import EthereumTester, PyEVMBackend
from eth_utils import to_wei
from web3 import Web3
from web3.providers.eth_tester import EthereumTesterProvider
import solcx

ROOT = Path(__file__).resolve().parents[1]
SOL_PATH = ROOT / "AutoresearchBountyCelo.sol"
if not SOL_PATH.exists():
    SOL_PATH = ROOT / "contracts" / "AutoresearchBountyCelo.sol"

CHAIN_ID = 11142220  # default local chain for the shared tests; main() also runs 42220
SEPOLIA = 11142220
MAINNET = 42220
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
    )
    key = [k for k in out if k.endswith(":AutoresearchBountyCelo")][0]
    return out[key]["abi"], out[key]["bin"]


def make_backend(chain_id: int = CHAIN_ID) -> PyEVMBackend:
    """PyEVMBackend hardcodes tester chain_id; override class attr so block.chainid matches."""
    backend = PyEVMBackend()
    type(backend.chain).chain_id = int(chain_id)
    return backend


class Harness:
    def __init__(self, chain_id: int = CHAIN_ID):
        self.chain_id = chain_id
        self.backend = make_backend(chain_id)
        self.tester = EthereumTester(backend=self.backend)
        self.w3 = Web3(EthereumTesterProvider(self.tester))
        assert self.w3.is_connected()
        self.accounts = self.w3.eth.accounts
        self.owner = self.accounts[0]
        self.resolver = self.accounts[1]
        self.creator = self.accounts[2]
        self.worker = self.accounts[3]
        self.worker2 = self.accounts[4]
        self.challenger = self.accounts[5]
        self.abi, self.bytecode = compile_contract()
        self.contract = None

    def deploy(self, resolver=None):
        resolver = resolver or self.resolver
        Contract = self.w3.eth.contract(abi=self.abi, bytecode=self.bytecode)
        tx = Contract.constructor(resolver, getattr(self, "expected_chain_id", self.chain_id)).transact({"from": self.owner})
        rcpt = self.w3.eth.wait_for_transaction_receipt(tx)
        assert rcpt.status == 1, rcpt
        self.contract = self.w3.eth.contract(address=rcpt.contractAddress, abi=self.abi)
        return self.contract

    def mine_time(self, seconds: int):
        now = self.w3.eth.get_block("latest")["timestamp"]
        self.tester.time_travel(now + int(seconds))
        self.tester.mine_block()

    def bal(self, addr):
        return self.w3.eth.get_balance(addr)

    def pending(self, addr):
        return self.contract.functions.pendingWithdrawals(addr).call()

    def create_default(self, *, reward=None, stake=None, window=100, timeout=300, deadline_offset=1000, target=0):
        now = self.w3.eth.get_block("latest")["timestamp"]
        stake = stake if stake is not None else to_wei(1, "ether")
        reward = reward if reward is not None else to_wei(10, "ether")
        tx = self.contract.functions.createCampaign(
            b"\xaa" * 32,
            target,
            50,
            stake,
            window,
            timeout,
            now + deadline_offset,
        ).transact({"from": self.creator, "value": reward})
        self.w3.eth.wait_for_transaction_receipt(tx)
        return stake, reward

    def submit(self, worker, val, stake):
        tx = self.contract.functions.submitResult(0, val, b"\xbb" * 32, b"\xcc" * 32).transact(
            {"from": worker, "value": stake}
        )
        rcpt = self.w3.eth.wait_for_transaction_receipt(tx)
        logs = self.contract.events.ResultSubmitted().process_receipt(rcpt)
        return logs[0]["args"]["submissionId"]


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


def expect_revert(fn, *substrs):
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


@test("constructor accepts matching Celo chainid")
def t_ctor_ok():
    h = Harness()
    c = h.deploy()
    assert c.functions.owner().call() == h.owner
    assert c.functions.resolver().call() == h.resolver
    assert c.functions.EXPECTED_CHAIN_ID().call() == h.chain_id
    assert c.functions.CELO_MAINNET_CHAIN_ID().call() == MAINNET
    assert c.functions.CELO_SEPOLIA_CHAIN_ID().call() == SEPOLIA


@test("constructor rejects expectedChainId that differs from block.chainid (Sepolia artifact on mainnet and vice versa)")
def t_ctor_mismatch():
    for actual, expected in ((MAINNET, SEPOLIA), (SEPOLIA, MAINNET)):
        h = Harness(chain_id=actual)
        h.expected_chain_id = expected
        expect_revert(lambda: h.deploy())


@test("constructor rejects unsupported expectedChainId even if it equals block.chainid (e.g. 5680, 1)")
def t_ctor_unsupported():
    for cid in (5680, 1, 44787):
        h = Harness(chain_id=cid)
        expect_revert(lambda: h.deploy())


@test("constructor rejects expectedChainId = 0")
def t_ctor_zero():
    h = Harness(chain_id=SEPOLIA)
    h.expected_chain_id = 0
    expect_revert(lambda: h.deploy())


@test("input validation: workerStake/challengeWindow/fixedSteps/msg.value/deadline")
def t_input_validation():
    h = Harness()
    c = h.deploy()
    now = h.w3.eth.get_block("latest")["timestamp"]
    base_args = [b"\x11" * 32, 0, 50, to_wei(1, "ether"), 100, 200, now + 1000]

    def create(args=None, value=to_wei(10, "ether")):
        a = list(base_args if args is None else args)
        c.functions.createCampaign(*a).transact({"from": h.creator, "value": value})

    expect_revert(lambda: create(value=0))
    args = list(base_args); args[2] = 0
    expect_revert(lambda: create(args))
    args = list(base_args); args[3] = 0
    expect_revert(lambda: create(args))
    args = list(base_args); args[4] = 0
    expect_revert(lambda: create(args))
    args = list(base_args); args[5] = 0
    expect_revert(lambda: create(args))
    args = list(base_args); args[6] = now - 1
    expect_revert(lambda: create(args))


@test("fake low score cannot claim without resolver verification")
def t_fake_no_auto_claim():
    h = Harness()
    c = h.deploy()
    stake, _ = h.create_default(reward=to_wei(50, "ether"), window=100, timeout=300, deadline_offset=500, target=2_000_000)
    sid = h.submit(h.worker, 1, stake)
    h.mine_time(700)
    expect_revert(lambda: c.functions.claimReward(sid).transact({"from": h.worker}))
    sub = c.functions.getSubmission(sid).call()
    assert sub[8] == 1, f"expected Pending(1), got {sub[8]}"


@test("valid challenge slashes worker; invalid challenge forfeits challenger stake to pool")
def t_challenge_slash_paths():
    h = Harness()
    c = h.deploy()
    stake, _ = h.create_default(reward=to_wei(20, "ether"), window=1000, timeout=5000, deadline_offset=10_000)

    sid1 = h.submit(h.worker, 1_500_000, stake)
    c.functions.challengeResult(sid1, b"\x03" * 32).transact({"from": h.challenger, "value": stake})
    before = h.pending(h.challenger)
    c.functions.resolveChallenge(sid1, False).transact({"from": h.resolver})
    assert h.pending(h.challenger) == before + 2 * stake
    assert c.functions.getSubmission(sid1).call()[8] == 4

    sid2 = h.submit(h.worker2, 1_400_000, stake)
    pool_before = c.functions.getCampaign(0).call()[8]
    c.functions.challengeResult(sid2, b"\x06" * 32).transact({"from": h.challenger, "value": stake})
    c.functions.resolveChallenge(sid2, True).transact({"from": h.resolver})
    camp = c.functions.getCampaign(0).call()
    assert camp[8] == pool_before + stake
    assert c.functions.getSubmission(sid2).call()[8] == 3
    assert camp[9] == sid2


@test("challenge timeout refunds both stakes if resolver unresponsive")
def t_challenge_timeout():
    h = Harness()
    c = h.deploy()
    stake, _ = h.create_default(window=100, timeout=200, deadline_offset=10_000)
    sid = h.submit(h.worker, 1_200_000, stake)
    c.functions.challengeResult(sid, b"\x13" * 32).transact({"from": h.challenger, "value": stake})
    expect_revert(lambda: c.functions.timeoutChallenge(sid).transact({"from": h.worker}))
    h.mine_time(201)
    w_before, ch_before = h.pending(h.worker), h.pending(h.challenger)
    c.functions.timeoutChallenge(sid).transact({"from": h.worker})
    assert h.pending(h.worker) == w_before + stake
    assert h.pending(h.challenger) == ch_before + stake
    assert c.functions.getSubmission(sid).call()[8] == 6


@test("claim timing race blocked: worse cannot steal while better still pending/challenged")
def t_claim_race_blocked():
    h = Harness()
    c = h.deploy()
    # Long window so we can challenge better before verifying worse.
    stake, reward = h.create_default(reward=to_wei(30, "ether"), window=500, timeout=800, deadline_offset=300)

    sid_worse = h.submit(h.worker, 2_000_000, stake)
    sid_better = h.submit(h.worker2, 1_000_000, stake)

    # Challenge the better score while its window is still open.
    c.functions.challengeResult(sid_better, b"\x25" * 32).transact({"from": h.challenger, "value": stake})

    # Advance past challenge window so worse can be verified.
    h.mine_time(501)
    c.functions.verifySubmission(sid_worse).transact({"from": h.resolver})

    # Open claim gate: deadline_offset(300) + window(500) => need >800s from campaign start.
    h.mine_time(400)
    # Better still Challenged => unsettled blocks worse from claiming.
    expect_revert(lambda: c.functions.claimReward(sid_worse).transact({"from": h.worker}))

    c.functions.resolveChallenge(sid_better, True).transact({"from": h.resolver})
    expect_revert(lambda: c.functions.claimReward(sid_worse).transact({"from": h.worker}))
    c.functions.claimReward(sid_better).transact({"from": h.worker2})
    camp = c.functions.getCampaign(0).call()
    assert camp[13] is True
    assert h.pending(h.worker2) >= reward


@test("campaign deadline + refund returns funds to creator when target unmet")
def t_deadline_refund():
    h = Harness()
    c = h.deploy()
    stake, reward = h.create_default(
        reward=to_wei(40, "ether"), window=50, timeout=100, deadline_offset=200, target=100_000
    )
    sid = h.submit(h.worker, 1_500_000, stake)
    h.mine_time(51)
    c.functions.verifySubmission(sid).transact({"from": h.resolver})
    expect_revert(lambda: c.functions.refundExpiredCampaign(0).transact({"from": h.creator}))
    h.mine_time(200)
    before = h.pending(h.creator)
    c.functions.refundExpiredCampaign(0).transact({"from": h.creator})
    assert h.pending(h.creator) == before + reward
    camp = c.functions.getCampaign(0).call()
    assert camp[13] is True and camp[14] is True


@test("pull withdraw clears balance before transfer")
def t_withdraw():
    h = Harness()
    c = h.deploy()
    stake, reward = h.create_default(reward=to_wei(15, "ether"), window=50, timeout=100, deadline_offset=100)
    sid = h.submit(h.worker, 900_000, stake)
    h.mine_time(51)
    c.functions.verifySubmission(sid).transact({"from": h.resolver})
    h.mine_time(200)
    c.functions.claimReward(sid).transact({"from": h.worker})
    pending = h.pending(h.worker)
    assert pending == reward + stake
    bal0 = h.bal(h.worker)
    c.functions.withdraw().transact({"from": h.worker})
    assert h.pending(h.worker) == 0
    assert h.bal(h.worker) >= bal0
    expect_revert(lambda: c.functions.withdraw().transact({"from": h.worker}))


@test("transferOwnership and setResolver access control + events")
def t_access_control():
    h = Harness()
    c = h.deploy()
    zero = "0x0000000000000000000000000000000000000000"
    expect_revert(lambda: c.functions.setResolver(h.worker).transact({"from": h.worker}))
    expect_revert(lambda: c.functions.transferOwnership(h.worker).transact({"from": h.worker}))
    expect_revert(lambda: c.functions.transferOwnership(zero).transact({"from": h.owner}))
    expect_revert(lambda: c.functions.setResolver(zero).transact({"from": h.owner}))

    tx = c.functions.setResolver(h.worker).transact({"from": h.owner})
    logs = c.events.ResolverUpdated().process_receipt(h.w3.eth.wait_for_transaction_receipt(tx))
    assert logs[0]["args"]["newResolver"] == h.worker
    assert c.functions.resolver().call() == h.worker

    tx = c.functions.transferOwnership(h.creator).transact({"from": h.owner})
    logs = c.events.OwnershipTransferred().process_receipt(h.w3.eth.wait_for_transaction_receipt(tx))
    assert logs[0]["args"]["newOwner"] == h.creator
    assert c.functions.owner().call() == h.creator


@test("verifySubmission then claim happy path")
def t_verify_then_claim():
    h = Harness()
    c = h.deploy()
    stake, reward = h.create_default(
        reward=to_wei(25, "ether"), window=80, timeout=200, deadline_offset=200, target=2_000_000
    )
    sid = h.submit(h.worker, 1_100_000, stake)
    expect_revert(lambda: c.functions.verifySubmission(sid).transact({"from": h.resolver}))
    h.mine_time(81)
    tx = c.functions.verifySubmission(sid).transact({"from": h.resolver})
    ev = c.events.SubmissionVerified().process_receipt(h.w3.eth.wait_for_transaction_receipt(tx))
    assert ev[0]["args"]["submissionId"] == sid
    h.mine_time(250)
    c.functions.claimReward(sid).transact({"from": h.worker})
    assert h.pending(h.worker) == reward + stake


def main():
    tests = [
        t_ctor_wrong_chain,
        t_ctor_ok,
        t_input_validation,
        t_fake_no_auto_claim,
        t_challenge_slash_paths,
        t_challenge_timeout,
        t_claim_race_blocked,
        t_deadline_refund,
        t_withdraw,
        t_access_control,
        t_verify_then_claim,
        t_ctor_mismatch,
        t_ctor_unsupported,
        t_ctor_zero,
    ]
    total_fail = 0
    total_pass = 0
    for cid in (SEPOLIA, MAINNET):
        globals()["CHAIN_ID"] = cid
        Harness.__init__.__defaults__ = (cid,)
        PASSES.clear(); FAILS.clear()
        print(f"Running {len(tests)} tests against {SOL_PATH} on local chain_id={cid} ...")
        for t in tests:
            t()
        print(f"RESULT chain {cid}: {len(PASSES)} passed, {len(FAILS)} failed")
        for name, err in FAILS:
            print(f"  - {name}: {err}")
        total_fail += len(FAILS); total_pass += len(PASSES)
        print()
    print(f"TOTAL: {total_pass} passed, {total_fail} failed")
    FAILS[:] = [1] * total_fail
    for name, err in FAILS:
        print(f"  - {name}: {err}")
    return 0 if not FAILS else 1


if __name__ == "__main__":
    sys.exit(main())
