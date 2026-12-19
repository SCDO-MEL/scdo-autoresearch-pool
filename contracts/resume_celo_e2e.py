#!/usr/bin/env python3
"""Resume the Celo Sepolia E2E demo on an EXISTING campaign (campaign 0) after an RPC read-lag
made demo_celo_e2e.py compute campaignId = -1 right after createCampaign. Sepolia only."""
import json, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import celo_common as cc
from demo_celo_e2e import h32, wait_until_chain_time
from eth_account import Account

net = cc.NETWORKS["sepolia"]
assert not net["mainnet"]
w3 = cc.connect(net)
keys = cc.load_keys()
roles = {r: Account.from_key(keys[r]["private_key"]) for r in ("deployer", "creator", "worker1", "worker2")}
abi = json.load(open(cc.ARTIFACT_DIR / "AutoresearchBountyCelo.abi.json"))
c = w3.eth.contract(address=w3.to_checksum_address("0xFaCc13d6BA6d8997d54a7ddAB5b54432B463b973"), abi=abi)
cid = 0
stake = int(0.002 * 1e18)
log = {"network": net["name"], "chainId": net["chain_id"], "contractAddress": c.address, "campaignId": cid, "txs": []}

def send(role, fn, value, label):
    acct = roles[role]
    last = None
    for attempt in range(5):
        try:
            tx = cc.build_tx(w3, fn, acct.address, value)
            break
        except Exception as e:  # RPC read lag right after previous tx
            last = e
            print(f"  build retry {attempt+1} for {label}: {type(e).__name__}")
            time.sleep(4)
    else:
        raise last
    info = cc.send_tx(w3, acct, tx, label)
    info["explorer"] = f"{net['explorer']}/tx/{info['txHash']}"
    log["txs"].append(info)
    return info

def read(fn, tries=8):
    for i in range(tries):
        v = fn.call()
        if v:
            return v
        time.sleep(3)
    return v

camp = c.functions.getCampaign(cid).call()
window = camp[5]
deadline = camp[7]
s1, s2 = 1, 2
assert c.functions.submissionCount().call() == 2, "expected the two earlier submissions"
t_sub = max(c.functions.getSubmission(s1).call()[6], c.functions.getSubmission(s2).call()[6])
wait_until_chain_time(w3, t_sub + window, "challenge window end")
send("deployer", c.functions.verifySubmission(s1), 0, "verifySubmission #1")
send("deployer", c.functions.verifySubmission(s2), 0, "verifySubmission #2")
wait_until_chain_time(w3, deadline + window, "claim gate")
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
json.dump(log, open(cc.HERE / "deployments" / "celo-sepolia-e2e-resume.json", "w"), indent=2, default=str)
print(json.dumps(log["finalState"], indent=2, default=str))
