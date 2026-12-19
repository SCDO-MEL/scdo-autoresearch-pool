#!/usr/bin/env python3
"""Minimal E2E lifecycle demo for AutoresearchBountyCelo on Celo.

Flow: createCampaign -> submitResult x2 -> verifySubmission x2 -> claimReward (best)
      -> reclaimStake (non-winner) -> withdraw x2.

Dry-run is the DEFAULT: runs the whole flow on a local EVM with the target chain id
(time is advanced locally). --broadcast executes on the selected live network and waits
real wall-clock time for the challenge window / claim gate, so keep windows short.
Celo mainnet broadcast additionally requires --confirm-mainnet-owner-approval and
CELO_MAINNET_OWNER_APPROVED=yes.

Examples:
  python contracts/demo_celo_e2e.py --network sepolia
  python contracts/demo_celo_e2e.py --network sepolia --broadcast --contract 0x...
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import celo_common as cc  # noqa: E402

WEI = 10**18


def h32(s: str) -> bytes:
    return hashlib.sha256(s.encode()).digest()


class LocalSim:
    def __init__(self, net):
        from eth_tester import EthereumTester, PyEVMBackend
        from web3 import Web3
        from web3.providers.eth_tester import EthereumTesterProvider

        backend = PyEVMBackend()
        type(backend.chain).chain_id = net["chain_id"]
        self.tester = EthereumTester(backend=backend)
        self.w3 = Web3(EthereumTesterProvider(self.tester))
        self.accts = self.w3.eth.accounts

    def now(self):
        return self.w3.eth.get_block("latest")["timestamp"]

    def advance(self, target_ts):
        if self.now() < target_ts:
            self.tester.time_travel(int(target_ts))
            self.tester.mine_block()

    def send(self, fn, sender, value, label):
        rcpt = self.w3.eth.wait_for_transaction_receipt(fn.transact({"from": sender, "value": value}))
        assert rcpt.status == 1, label
        print(f"  [{label}] gasUsed={rcpt.gasUsed}")
        return rcpt


def dry_run(net, args):
    abi, bytecode = cc.compile_contract()
    sim = LocalSim(net)
    w3 = sim.w3
    owner, creator, w1, w2 = sim.accts[0], sim.accts[1], sim.accts[2], sim.accts[3]
    C = w3.eth.contract(abi=abi, bytecode=bytecode)
    rcpt = sim.send(C.constructor(owner, net["chain_id"]), owner, 0, "deploy")
    c = w3.eth.contract(address=rcpt.contractAddress, abi=abi)
    run_flow_local(sim, c, creator, owner, w1, w2, args)
    print("DRY-RUN OK (local EVM, nothing broadcast)")


def run_flow_local(sim, c, creator, resolver, w1, w2, args):
    reward = int(args.reward_celo * WEI)
    stake = int(args.stake_celo * WEI)
    now = sim.now()
    deadline = now + args.deadline_secs
    sim.send(c.functions.createCampaign(h32("baseline"), 0, 300, stake, args.window_secs, args.timeout_secs, deadline), creator, reward, "createCampaign")
    cid = c.functions.campaignCount().call() - 1
    r1 = sim.send(c.functions.submitResult(cid, 990000, h32("diff1"), h32("receipt1")), w1, stake, "submitResult worker1")
    s1 = c.events.ResultSubmitted().process_receipt(r1)[0]["args"]["submissionId"]
    r2 = sim.send(c.functions.submitResult(cid, 995000, h32("diff2"), h32("receipt2")), w2, stake, "submitResult worker2")
    s2 = c.events.ResultSubmitted().process_receipt(r2)[0]["args"]["submissionId"]
    t_sub = max(c.functions.getSubmission(s1).call()[6], c.functions.getSubmission(s2).call()[6])
    sim.advance(t_sub + args.window_secs + 1)
    sim.send(c.functions.verifySubmission(s1), resolver, 0, "verifySubmission #1")
    sim.send(c.functions.verifySubmission(s2), resolver, 0, "verifySubmission #2")
    sim.advance(deadline + args.window_secs + 1)
    sim.send(c.functions.claimReward(s1), w1, 0, "claimReward worker1 (best)")
    sim.send(c.functions.reclaimStake(s2), w2, 0, "reclaimStake worker2")
    p1, p2 = c.functions.pendingWithdrawals(w1).call(), c.functions.pendingWithdrawals(w2).call()
    assert p1 == reward + stake, (p1, reward, stake)
    assert p2 == stake, (p2, stake)
    sim.send(c.functions.withdraw(), w1, 0, "withdraw worker1")
    sim.send(c.functions.withdraw(), w2, 0, "withdraw worker2")
    camp = c.functions.getCampaign(cid).call()
    print(f"  campaign {cid}: bestSubmissionId={camp[9]} closed={camp[13]} rewardPool={camp[8]}")
    print(f"  pending after withdraw: w1={c.functions.pendingWithdrawals(w1).call()} w2={c.functions.pendingWithdrawals(w2).call()}")


def wait_until_chain_time(w3, ts, label):
    while True:
        now = w3.eth.get_block("latest")["timestamp"]
        if now > ts:
            return
        left = ts - now + 2
        print(f"  waiting {left}s for {label} (chain time {now} -> {ts + 1}) ...", flush=True)
        time.sleep(min(left, 15))


def live(net, args):
    from eth_account import Account

    cc.check_broadcast_allowed(net, args.confirm_mainnet_owner_approval)
    keys = cc.load_keys(args.keys_file)
    roles = {r: Account.from_key(keys[r]["private_key"]) for r in ("deployer", "creator", "worker1", "worker2")}
    resolver = roles["deployer"]  # resolver == deployer/owner in this demo
    w3 = cc.connect(net, args.rpc)
    abi = cc.compile_contract()[0]
    c = w3.eth.contract(address=w3.to_checksum_address(args.contract), abi=abi)
    assert c.functions.EXPECTED_CHAIN_ID().call() == net["chain_id"]
    reward = int(args.reward_celo * WEI)
    stake = int(args.stake_celo * WEI)
    log = {"network": net["name"], "chainId": net["chain_id"], "contractAddress": c.address,
           "rewardWei": reward, "stakeWei": stake, "windowSecs": args.window_secs,
           "deadlineSecs": args.deadline_secs, "txs": [], "fundingTxs": []}

    def send(role, fn, value, label):
        acct = roles[role]
        tx = cc.build_tx(w3, fn, acct.address, value)
        info = cc.send_tx(w3, acct, tx, label)
        info["explorer"] = f"{net['explorer']}/tx/{info['txHash']}"
        log["txs"].append(info)
        return info, w3.eth.get_transaction_receipt(info["txHash"])

    # Top up role accounts for stake + gas if needed (from deployer).
    need = {"creator": reward + WEI // 50, "worker1": stake + WEI // 50, "worker2": stake + WEI // 50}
    for role, amount in need.items():
        bal = w3.eth.get_balance(roles[role].address)
        if bal < amount:
            topup = amount - bal
            d = roles["deployer"]
            tx = {"from": d.address, "to": roles[role].address, "value": topup,
                  "nonce": w3.eth.get_transaction_count(d.address, "pending"), "chainId": net["chain_id"],
                  "gas": 100000, **cc.fee_fields(w3)}
            info = cc.send_tx(w3, d, tx, f"fund {role}")
            info["explorer"] = f"{net['explorer']}/tx/{info['txHash']}"
            info["valueWei"] = topup
            log["fundingTxs"].append(info)

    now = w3.eth.get_block("latest")["timestamp"]
    deadline = now + args.deadline_secs
    send("creator", c.functions.createCampaign(h32("baseline"), 0, 300, stake, args.window_secs, args.timeout_secs, deadline), reward, "createCampaign")
    cid = c.functions.campaignCount().call() - 1
    log["campaignId"] = cid
    _, r1 = send("worker1", c.functions.submitResult(cid, 990000, h32("diff1"), h32("receipt1")), stake, "submitResult worker1")
    s1 = c.events.ResultSubmitted().process_receipt(r1)[0]["args"]["submissionId"]
    _, r2 = send("worker2", c.functions.submitResult(cid, 995000, h32("diff2"), h32("receipt2")), stake, "submitResult worker2")
    s2 = c.events.ResultSubmitted().process_receipt(r2)[0]["args"]["submissionId"]
    log["submissionIds"] = [s1, s2]
    t_sub = max(c.functions.getSubmission(s1).call()[6], c.functions.getSubmission(s2).call()[6])
    wait_until_chain_time(w3, t_sub + args.window_secs, "challenge window end")
    send("deployer", c.functions.verifySubmission(s1), 0, "verifySubmission #1")
    send("deployer", c.functions.verifySubmission(s2), 0, "verifySubmission #2")
    wait_until_chain_time(w3, deadline + args.window_secs, "claim gate")
    send("worker1", c.functions.claimReward(s1), 0, "claimReward worker1 (best)")
    send("worker2", c.functions.reclaimStake(s2), 0, "reclaimStake worker2")
    log["pendingBeforeWithdraw"] = {"worker1": c.functions.pendingWithdrawals(roles["worker1"].address).call(),
                                    "worker2": c.functions.pendingWithdrawals(roles["worker2"].address).call()}
    send("worker1", c.functions.withdraw(), 0, "withdraw worker1")
    send("worker2", c.functions.withdraw(), 0, "withdraw worker2")
    camp = c.functions.getCampaign(cid).call()
    log["finalState"] = {
        "bestSubmissionId": camp[9], "bestValBpbScaled": camp[10], "closed": camp[13], "rewardPool": camp[8],
        "submission1Status": c.functions.getSubmission(s1).call()[8],
        "submission2Status": c.functions.getSubmission(s2).call()[8],
        "pendingAfterWithdraw": {"worker1": c.functions.pendingWithdrawals(roles["worker1"].address).call(),
                                 "worker2": c.functions.pendingWithdrawals(roles["worker2"].address).call()},
        "contractBalanceWei": w3.eth.get_balance(c.address),
        "campaignCount": c.functions.campaignCount().call(),
        "submissionCount": c.functions.submissionCount().call(),
    }
    all_tx = log["fundingTxs"] + log["txs"]
    log["totals"] = {"txCount": len(all_tx), "gasUsed": sum(t["gasUsed"] for t in all_tx),
                     "feeWei": sum(t["feeWei"] for t in all_tx),
                     "demoFlowGasUsed": sum(t["gasUsed"] for t in log["txs"]),
                     "demoFlowFeeWei": sum(t["feeWei"] for t in log["txs"])}
    out = Path(args.out) if args.out else cc.HERE / "deployments" / f"celo-{args.network}-e2e.json"
    out.write_text(json.dumps(log, indent=2, default=str))
    print(json.dumps(log["finalState"], indent=2, default=str))
    print(json.dumps(log["totals"], indent=2))
    print(f"Record written to {out}")


def main():
    p = argparse.ArgumentParser(description="E2E demo for AutoresearchBountyCelo (dry-run by default)")
    p.add_argument("--network", choices=sorted(cc.NETWORKS), required=True)
    p.add_argument("--rpc", default=None)
    p.add_argument("--contract", default="")
    p.add_argument("--keys-file", default=None)
    p.add_argument("--reward-celo", type=float, default=0.05)
    p.add_argument("--stake-celo", type=float, default=0.01)
    p.add_argument("--window-secs", type=int, default=60)
    p.add_argument("--timeout-secs", type=int, default=600)
    p.add_argument("--deadline-secs", type=int, default=150)
    p.add_argument("--out", default="")
    p.add_argument("--broadcast", action="store_true")
    p.add_argument("--confirm-mainnet-owner-approval", action="store_true")
    args = p.parse_args()
    net = cc.NETWORKS[args.network]
    if args.broadcast:
        if not args.contract:
            raise SystemExit("ERROR: --contract is required with --broadcast")
        live(net, args)
    else:
        dry_run(net, args)


if __name__ == "__main__":
    main()
