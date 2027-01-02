#!/usr/bin/env python3
"""Local EVM tests for SCDOComputeEscrow.sol (SCDO Shard0, chain id 5680)."""
from __future__ import annotations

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
from ethsig import private_key_to_address  # noqa: E402
from vouchers import (  # noqa: E402
    sign_voucher,
    voucher_eip191_digest,
    voucher_struct_hash,
)

# Public secp256k1 test scalars. Not production secrets.
PAYER_KEY = (1).to_bytes(32, "big")
PAYEE_KEY = (2).to_bytes(32, "big")
STRANGER_KEY = (3).to_bytes(32, "big")

GOLDEN_VECTOR_1 = {
    "chain_id": 5680,
    "escrow_contract": DUMMY_ESCROW,
    "channel_id": "0x" + "11" * 32,
    "payer": "0x7e5f4552091a69125d5dfcb7b8c2659029395bdf",
    "payee": "0x2b5ad5c4795c026514f8317c7a215e218dccd6cf",
    "nonce": 1,
    "cumulative_amount_wei": 1000,
    "expires_at": 2000000000,
    "struct_hash": "0x44dda5e7a322bdca56f1251dd188ad5a7ebff4e930eddfbbe37daefb076c669d",
    "digest": "0x93819d0492b292f1cb87dbc174ec885514334f179f924b0f852c3da80ccf1665",
    "signature": (
        "0x546bc0591eff9515b3a70eb25b6267f5fa43909c3e5e574665891019407eeed4"
        "409a83f152689660a0d652608b8e2922a9d50d26dfe919106f755af2dded3f1b1c"
    ),
}
GOLDEN_VECTOR_2 = {
    "chain_id": 5680,
    "escrow_contract": DUMMY_ESCROW,
    "channel_id": "0x" + "22" * 32,
    "payer": "0x7e5f4552091a69125d5dfcb7b8c2659029395bdf",
    "payee": "0x2b5ad5c4795c026514f8317c7a215e218dccd6cf",
    "nonce": 2,
    "cumulative_amount_wei": 2500,
    "expires_at": 2000003600,
    "struct_hash": "0x423fe4c02e1b14c31bfd23628defb6fa3e24378fc8c9552f8be0addd1010b510",
    "digest": "0xcc163041429ab301ab7ffe386ce86b84a2d23fac6057709cb4f9f3e3e204eb19",
    "signature": (
        "0xaaf1f628e632eb5ec9ab41bdae61314d4e8455af0d2cbffcd90ba9607acd0ca8"
        "0edb8001eba4155aee906704c05efc3e1b7d80fff4e907e66617221d3208e2b11c"
    ),
}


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
        self.assertEqual(private_key_to_address(PAYER_KEY), GOLDEN_VECTOR_1["payer"])
        self.assertEqual(private_key_to_address(PAYEE_KEY), GOLDEN_VECTOR_1["payee"])
        for vector in (GOLDEN_VECTOR_1, GOLDEN_VECTOR_2):
            struct_hash = voucher_struct_hash(
                chain_id=vector["chain_id"],
                escrow_contract=vector["escrow_contract"],
                channel_id=vector["channel_id"],
                payer=vector["payer"],
                payee=vector["payee"],
                nonce=vector["nonce"],
                cumulative_amount_wei=vector["cumulative_amount_wei"],
                expires_at=vector["expires_at"],
            )
            digest = voucher_eip191_digest(struct_hash)
            self.assertEqual("0x" + struct_hash.hex(), vector["struct_hash"])
            self.assertEqual("0x" + digest.hex(), vector["digest"])
            self.assertEqual(sign_voucher(PAYER_KEY, vector), vector["signature"])
            packed = (
                b"SCDO_COMPUTE_VOUCHER_V2"
                + int(vector["chain_id"]).to_bytes(32, "big")
                + bytes.fromhex(vector["escrow_contract"][2:])
                + bytes.fromhex(vector["channel_id"][2:])
                + bytes.fromhex(vector["payer"][2:])
                + bytes.fromhex(vector["payee"][2:])
                + int(vector["nonce"]).to_bytes(8, "big")
                + int(vector["cumulative_amount_wei"]).to_bytes(32, "big")
                + int(vector["expires_at"]).to_bytes(8, "big")
            )
            self.assertEqual("0x" + self.w3.keccak(packed).hex(), vector["struct_hash"])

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


if __name__ == "__main__":
    unittest.main(verbosity=2)
