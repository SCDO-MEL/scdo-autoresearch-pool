"""Shard0 PoolRewardDistributor deployment metadata and Campaign 1 receipts."""
from __future__ import annotations

import json
import os
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEPLOYMENT = os.path.join(
    ROOT, "contracts", "deployments", "shard0-5680-pool-reward-distributor.json"
)


class PoolRewardDistributorDeploymentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with open(DEPLOYMENT, encoding="utf-8") as fh:
            cls.record = json.load(fh)

    def test_verified_shard0_deployment(self):
        record = self.record
        self.assertEqual(record["chainId"], 5680)
        self.assertEqual(record["contractName"], "PoolRewardDistributor")
        self.assertEqual(
            record["contractAddress"],
            "0xeF2c28670C7aD62DdA5f866af0Bd81Ab6dEd3a56",
        )
        self.assertEqual(
            record["deployTxHash"],
            "0x77d6061b76ef4ec1209a3d5c793cee92987aaa79e906b07c239a49fab3ea16cc",
        )
        self.assertEqual(record["blockNumber"], 605564)
        self.assertEqual(record["gasUsed"], 1185712)
        self.assertEqual(record["solcVersion"], "0.8.24")
        self.assertEqual(record["evmVersion"], "paris")
        self.assertEqual(record["optimizer"], {"enabled": True, "runs": 200})
        self.assertEqual(record["owner"], "0x302A51F26b9844fF8053AEC4Eff9bA219e7F0ee3")
        self.assertEqual(record["resolver"], "0x302A51F26b9844fF8053AEC4Eff9bA219e7F0ee3")
        self.assertEqual(record["registry"], "0x976f49FC6BEFc4ceEFEF501c8eBBD72C93e1f87B")
        self.assertTrue(record["holdsFunds"])
        verified = record["verified"]
        self.assertEqual(verified["registry()"], record["registry"])
        self.assertEqual(verified["SCDO_SHARD0_CHAIN_ID()"], 5680)
        self.assertEqual(verified["balanceWei"], 0)

    def test_campaign1_payout_receipts(self):
        payout = self.record["campaign1Payout"]
        self.assertEqual(payout["campaignId"], 1)
        self.assertEqual(payout["snapshotIndex"], 1)
        self.assertEqual(payout["totalCredits"], 100)
        self.assertEqual(payout["workerCount"], 2)
        self.assertEqual(payout["totalRewardWei"], 2 * 10**15)
        self.assertEqual(payout["remainingWei"], 0)
        self.assertTrue(payout["finalized"])
        workers = {row["workerId"]: row for row in payout["workers"]}
        self.assertEqual(workers["scdo-asus-rtx3060"]["credits"], 50)
        self.assertEqual(
            workers["scdo-asus-rtx3060"]["payoutAddress"],
            "0x302A51F26b9844fF8053AEC4Eff9bA219e7F0ee3",
        )
        self.assertTrue(workers["scdo-asus-rtx3060"]["claimed"])
        self.assertEqual(workers["scdo-msi-rtx5060"]["credits"], 50)
        self.assertEqual(
            workers["scdo-msi-rtx5060"]["payoutAddress"],
            "0xEa61B55F25Dc862D4CcB985BB4b9147A0202E7b1",
        )
        self.assertTrue(workers["scdo-msi-rtx5060"]["claimed"])
        self.assertEqual(
            payout["createPool"]["txHash"],
            "0x5bf747b6ef7460f20a7877323bd4d4fc4b7fae3cb26e331cd4be274f74400f12",
        )
        self.assertEqual(payout["createPool"]["blockNumber"], 606166)
        self.assertEqual(payout["createPool"]["gasUsed"], 112746)
        self.assertEqual(
            payout["finalizePool"]["txHash"],
            "0x154ada055a6eb19fb6da4cdd44a11d2a28161ae9087ff56bc037eeb69f3e0808",
        )
        self.assertEqual(payout["finalizePool"]["blockNumber"], 606172)
        self.assertEqual(payout["finalizePool"]["gasUsed"], 160464)
        claims = {row["workerId"]: row for row in payout["claims"]}
        self.assertEqual(
            claims["scdo-asus-rtx3060"]["txHash"],
            "0xd63f89e3c2743fcf91b3add708b7ceb9d56fe72399411ebbe47c16232dca1abd",
        )
        self.assertEqual(claims["scdo-asus-rtx3060"]["gasUsed"], 93590)
        self.assertEqual(
            claims["scdo-msi-rtx5060"]["txHash"],
            "0x860028402195dca5f0369a5b02a49acb1c11e162fd7ca4ba9ec8cdea82741395",
        )
        self.assertEqual(claims["scdo-msi-rtx5060"]["blockNumber"], 606176)
        self.assertEqual(claims["scdo-msi-rtx5060"]["gasUsed"], 71690)


if __name__ == "__main__":
    unittest.main()
