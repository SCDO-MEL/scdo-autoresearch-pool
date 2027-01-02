#!/usr/bin/env python3
"""Local EVM tests for SCDOComputeEscrow.sol (SCDO Shard0, chain id 5680)."""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

import solcx
from eth_tester import EthereumTester, PyEVMBackend
from eth_utils import to_wei
from web3 import Web3
from web3.providers.eth_tester import EthereumTesterProvider

HERE = Path(__file__).resolve().parent
CONTRACTS = HERE.parent if (HERE.parent / "SCDOComputeEscrow.sol").exists() else HERE
ROOT = CONTRACTS.parent
SOL_PATH = CONTRACTS / "SCDOComputeEscrow.sol"
CHAIN_ID = 5680
SOLC = "0.8.24"
DUMMY_ESCROW = "0x0000000000000000000000000000000000005680"

sys.path.insert(0, str(ROOT / "coordinator"))
from escrow_settle import encode_claim_voucher_calldata  # noqa: E402
from ethsig import private_key_to_address  # noqa: E402
from keccak import keccak256  # noqa: E402
from vouchers import (  # noqa: E402
    sign_voucher,
    voucher_eip191_digest,
    voucher_struct_hash,
)

# Public secp256k1 test scalars. Not production secrets.
PAYER_KEY = (1).to_bytes(32, "big")
PAYEE_KEY = (2).to_bytes(32, "big")
STRANGER_KEY = (3).to_bytes(32, "big")
GOLDEN_PATH = ROOT / "tests" / "fixtures" / "voucher_golden_vectors.json"
GOLDEN = json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))
GOLDEN_VECTOR_1, GOLDEN_VECTOR_2 = GOLDEN["vectors"]


def compile_contract():
    try:
        solcx.set_solc_version(SOLC)
    except Exception:
        solcx.install_solc(SOLC)
        solcx.set_solc_version(SOLC)
    artifacts = solcx.compile_files(
        [str(SOL_PATH)],
        output_values=["abi", "bin"],
        solc_version=SOLC,
        optimize=True,
        optimize_runs=200,
        evm_version="paris",
    )
    match = next(item for key, item in artifacts.items() if key.endswith(":SCDOComputeEscrow"))
    return match["abi"], match["bin"]


COMPILED = None


def artifacts():
    global COMPILED
    if COMPILED is None:
        COMPILED = compile_contract()
    return COMPILED


def shard0_tester(chain_id):
    backend = PyEVMBackend()
    backend.chain.chain_id = int(chain_id)
    tester = EthereumTester(backend=backend)
    w3 = Web3(EthereumTesterProvider(tester))
    return tester, w3


class ComputeEscrowTests(unittest.TestCase):
    compiled = None

    @classmethod
    def setUpClass(cls):
        cls.compiled = artifacts()
        cls.payer = Web3.to_checksum_address(private_key_to_address(PAYER_KEY))
        cls.payee = Web3.to_checksum_address(private_key_to_address(PAYEE_KEY))
        cls.stranger = Web3.to_checksum_address(private_key_to_address(STRANGER_KEY))

    def setUp(self):
        self.tester, self.w3 = shard0_tester(CHAIN_ID)
        self.owner = self.w3.eth.accounts[0]
        abi, bytecode = self.compiled
        factory = self.w3.eth.contract(abi=abi, bytecode=bytecode)
        tx = factory.constructor(3600).transact({"from": self.owner})
        receipt = self.w3.eth.wait_for_transaction_receipt(tx)
        self.escrow = self.w3.eth.contract(address=receipt.contractAddress, abi=abi)
        self._fund(self.payer, to_wei(5, "ether"))
        self._fund(self.payee, to_wei(1, "ether"))
        self._fund(self.stranger, to_wei(1, "ether"))

    def _fund(self, address, amount):
        tx = self.w3.eth.send_transaction(
            {"from": self.owner, "to": address, "value": amount}
        )
        self.w3.eth.wait_for_transaction_receipt(tx)

    def _deposit(self, payer, amount):
        tx = self.escrow.functions.deposit().transact({"from": payer, "value": amount})
        return self.w3.eth.wait_for_transaction_receipt(tx)

    def _fields(self, **overrides):
        latest = self.w3.eth.get_block("latest")
        data = {
            "chain_id": CHAIN_ID,
            "escrow_contract": self.escrow.address.lower(),
            "channel_id": "0x" + "ab" * 32,
            "payer": self.payer.lower(),
            "payee": self.payee.lower(),
            "nonce": 1,
            "cumulative_amount_wei": 1000,
            "expires_at": int(latest.timestamp) + 3600,
        }
        data.update(overrides)
        return data

    def _sign(self, fields, key=PAYER_KEY):
        return sign_voucher(key, fields)

    def _claim(self, fields, signature, sender=None):
        tx = self.escrow.functions.claimVoucher(
            fields["channel_id"],
            Web3.to_checksum_address(fields["payer"]),
            Web3.to_checksum_address(fields["payee"]),
            int(fields["nonce"]),
            int(fields["cumulative_amount_wei"]),
            int(fields["expires_at"]),
            signature,
        ).transact({"from": sender or self.payer})
        return self.w3.eth.wait_for_transaction_receipt(tx)

    def test_golden_vectors_match_python_digest(self):
        self.assertEqual(private_key_to_address(PAYER_KEY), GOLDEN["vectors"][0]["payer"])
        self.assertEqual(private_key_to_address(PAYEE_KEY), GOLDEN["vectors"][0]["payee"])
        for item in GOLDEN["vectors"]:
            digest_fields = [
                item["chain_id"],
                item["escrow_contract"],
                item["channel_id"],
                item["payer"],
                item["payee"],
                item["nonce"],
                item["cumulative_amount_wei"],
                item["expires_at"],
            ]
            struct_hash = voucher_struct_hash(
                chain_id=digest_fields[0],
                escrow_contract=digest_fields[1],
                channel_id=digest_fields[2],
                payer=digest_fields[3],
                payee=digest_fields[4],
                nonce=digest_fields[5],
                cumulative_amount_wei=digest_fields[6],
                expires_at=digest_fields[7],
            )
            self.assertEqual(struct_hash.hex(), item["struct_hash"][2:])
            self.assertEqual(voucher_eip191_digest(struct_hash).hex(), item["digest"][2:])
            self.assertEqual(sign_voucher(PAYER_KEY, item), item["signature"])
            packed = bytearray(b"SCDO_COMPUTE_VOUCHER_V2")
            packed.extend(int(item["chain_id"]).to_bytes(32, "big"))
            packed.extend(bytes.fromhex(item["escrow_contract"][2:]))
            packed.extend(bytes.fromhex(item["channel_id"][2:]))
            packed.extend(bytes.fromhex(item["payer"][2:]))
            packed.extend(bytes.fromhex(item["payee"][2:]))
            packed.extend(int(item["nonce"]).to_bytes(8, "big"))
            packed.extend(int(item["cumulative_amount_wei"]).to_bytes(32, "big"))
            packed.extend(int(item["expires_at"]).to_bytes(8, "big"))
            self.assertEqual(self.w3.keccak(bytes(packed)).hex(), item["struct_hash"][2:])

    def test_deposit_credits_balance(self):
        receipt = self._deposit(self.payer, 5000)
        self.assertEqual(receipt.status, 1)
        self.assertEqual(self.escrow.functions.balances(self.payer).call(), 5000)

    def test_valid_voucher_claim_and_incremental_delta(self):
        self._deposit(self.payer, 10000)
        first = self._fields(nonce=1, cumulative_amount_wei=1000)
        self._claim(first, self._sign(first))
        self.assertEqual(self.escrow.functions.pendingPayouts(self.payee).call(), 1000)
        self.assertEqual(self.escrow.functions.balances(self.payer).call(), 9000)
        second = self._fields(nonce=2, cumulative_amount_wei=2500)
        self._claim(second, self._sign(second))
        self.assertEqual(self.escrow.functions.pendingPayouts(self.payee).call(), 2500)
        self.assertEqual(self.escrow.functions.balances(self.payer).call(), 7500)
        tx = self.escrow.functions.withdrawPayout().transact({"from": self.payee})
        self.w3.eth.wait_for_transaction_receipt(tx)
        self.assertEqual(self.escrow.functions.pendingPayouts(self.payee).call(), 0)
        self.assertEqual(
            self.escrow.functions.claimedAmount(first["channel_id"]).call(), 2500
        )

    def test_replay_and_lower_nonce_rejected(self):
        self._deposit(self.payer, 10000)
        first = self._fields(nonce=2, cumulative_amount_wei=2000)
        self._claim(first, self._sign(first))
        replay = self._fields(nonce=2, cumulative_amount_wei=3000)
        with self.assertRaises(Exception):
            self._claim(replay, self._sign(replay))
        lower = self._fields(nonce=1, cumulative_amount_wei=4000)
        with self.assertRaises(Exception):
            self._claim(lower, self._sign(lower))

    def test_expired_voucher_rejected(self):
        self._deposit(self.payer, 10000)
        latest = self.w3.eth.get_block("latest")
        expired = self._fields(expires_at=int(latest.timestamp) - 1)
        with self.assertRaises(Exception):
            self._claim(expired, self._sign(expired))

    def test_forged_signature_rejected(self):
        self._deposit(self.payer, 10000)
        fields = self._fields()
        forged = self._sign(fields, key=STRANGER_KEY)
        with self.assertRaises(Exception):
            self._claim(fields, forged)

    def test_timelocked_withdrawal_protects_inflight_claim(self):
        self._deposit(self.payer, 5000)
        tx = self.escrow.functions.requestWithdraw(2000).transact({"from": self.payer})
        self.w3.eth.wait_for_transaction_receipt(tx)
        self.assertEqual(self.escrow.functions.balances(self.payer).call(), 3000)
        fields = self._fields(cumulative_amount_wei=1000)
        self._claim(fields, self._sign(fields))
        self.assertEqual(self.escrow.functions.balances(self.payer).call(), 2000)
        with self.assertRaises(Exception):
            self.escrow.functions.executeWithdraw().transact({"from": self.payer})
        self.tester.time_travel(self.w3.eth.get_block("latest").timestamp + 3601)
        self.tester.mine_block()
        tx = self.escrow.functions.executeWithdraw().transact({"from": self.payer})
        self.w3.eth.wait_for_transaction_receipt(tx)
        self.assertEqual(self.escrow.functions.pendingWithdrawals(self.payer).call(), 0)
        self.assertEqual(self.escrow.functions.balances(self.payer).call(), 2000)

    def test_python_claim_calldata_executes_on_escrow(self):
        self._deposit(self.payer, 10000)
        fields = self._fields()
        signature = self._sign(fields)
        payload = dict(fields)
        payload["signature"] = signature
        data = encode_claim_voucher_calldata(payload)
        selector = keccak256(
            b"claimVoucher(bytes32,address,address,uint64,uint256,uint64,bytes)"
        )[:4].hex()
        self.assertTrue(data.startswith("0x" + selector))
        tx = self.w3.eth.send_transaction(
            {
                "from": self.payee,
                "to": self.escrow.address,
                "data": data,
            }
        )
        receipt = self.w3.eth.wait_for_transaction_receipt(tx)
        self.assertEqual(receipt.status, 1)
        self.assertEqual(self.escrow.functions.pendingPayouts(self.payee).call(), 1000)
        self.assertEqual(
            self.escrow.functions.claimedAmount(fields["channel_id"]).call(), 1000
        )
        self.assertEqual(self.escrow.functions.withdrawDelay().call(), 3600)
        self.assertEqual(self.escrow.functions.SCDO_SHARD0_CHAIN_ID().call(), 5680)


if __name__ == "__main__":
    unittest.main(verbosity=2)
