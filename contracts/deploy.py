#!/usr/bin/env python3
"""
Deploy AutoresearchBounty.sol to SCDO Shard0 (chain id 5680).

Safety defaults:
  * --dry-run is the DEFAULT. No transaction is broadcast unless you pass --broadcast.
  * Refuses to broadcast unless the connected node's chain id is exactly 5680.
  * Never stores private keys; reads DEPLOYER_PRIVATE_KEY from the environment only when broadcasting.
  * Compiles with evm_version="paris": SCDO Shard0 does not support PUSH0 (Shanghai+).
  * Broadcasts a legacy (type-0) transaction with gasPrice = eth_gasPrice; the gas limit is
    eth_estimateGas * 1.25.

Examples:
  python contracts/deploy.py
  python contracts/deploy.py --rpc https://shard0.example --resolver 0xabc...
  DEPLOYER_PRIVATE_KEY=0x... python contracts/deploy.py --rpc https://... --broadcast --resolver 0x...
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import solcx

ROOT = Path(__file__).resolve().parent
SOL_PATH = ROOT / "AutoresearchBounty.sol"
ARTIFACT_DIR = ROOT / "out"
CHAIN_ID = 5680
SOLC_VERSION = "0.8.24"
EVM_VERSION = "paris"  # Shard0 rejects PUSH0 emitted by shanghai and later
GAS_HEADROOM = 1.25


def compile_artifacts():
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
        evm_version=EVM_VERSION,
    )
    key = [k for k in out if k.endswith(":AutoresearchBounty")][0]
    abi, bytecode = out[key]["abi"], out[key]["bin"]
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    (ARTIFACT_DIR / "AutoresearchBounty.abi.json").write_text(json.dumps(abi, indent=2))
    (ARTIFACT_DIR / "AutoresearchBounty.bin").write_text(bytecode)
    return abi, bytecode


def dry_run(abi, bytecode, resolver: str):
    from eth_tester import EthereumTester, PyEVMBackend
    from web3 import Web3
    from web3.providers.eth_tester import EthereumTesterProvider

    backend = PyEVMBackend()
    type(backend.chain).chain_id = CHAIN_ID
    w3 = Web3(EthereumTesterProvider(EthereumTester(backend=backend)))
    acct = w3.eth.accounts[0]
    resolver_addr = resolver or acct
    Contract = w3.eth.contract(abi=abi, bytecode=bytecode)
    tx = Contract.constructor(resolver_addr).transact({"from": acct})
    rcpt = w3.eth.wait_for_transaction_receipt(tx)
    assert rcpt.status == 1
    c = w3.eth.contract(address=rcpt.contractAddress, abi=abi)
    print("DRY-RUN OK")
    print(f"  chain_id     : {CHAIN_ID} (block.chainid patched on local tester)")
    print(f"  owner        : {c.functions.owner().call()}")
    print(f"  resolver     : {c.functions.resolver().call()}")
    print(f"  address      : {rcpt.contractAddress}")
    print(f"  gas_used     : {rcpt.gasUsed}")
    print(f"  bytecode_len : {len(bytecode) // 2} bytes")
    print("No transaction was broadcast. Pass --broadcast to deploy for real.")


def broadcast(abi, bytecode, rpc: str, resolver: str):
    from eth_account import Account
    from web3 import Web3

    pk = os.environ.get("DEPLOYER_PRIVATE_KEY")
    if not pk:
        print("ERROR: set DEPLOYER_PRIVATE_KEY in the environment for --broadcast", file=sys.stderr)
        sys.exit(2)
    if not rpc:
        print("ERROR: --rpc is required with --broadcast", file=sys.stderr)
        sys.exit(2)
    if not resolver:
        print("ERROR: --resolver is required with --broadcast", file=sys.stderr)
        sys.exit(2)

    w3 = Web3(Web3.HTTPProvider(rpc))
    if not w3.is_connected():
        print(f"ERROR: cannot connect to RPC {rpc}", file=sys.stderr)
        sys.exit(2)
    chain_id = w3.eth.chain_id
    if chain_id != CHAIN_ID:
        print(
            f"ERROR: refusing to broadcast: connected chain_id={chain_id}, expected {CHAIN_ID} (SCDO Shard0)",
            file=sys.stderr,
        )
        sys.exit(2)

    acct = Account.from_key(pk)
    Contract = w3.eth.contract(abi=abi, bytecode=bytecode)
    construct = Contract.constructor(w3.to_checksum_address(resolver))
    gas_price = w3.eth.gas_price
    try:
        estimated = construct.estimate_gas({"from": acct.address})
    except Exception as e:  # noqa: BLE001
        print(f"ERROR: eth_estimateGas failed, not broadcasting: {e}", file=sys.stderr)
        sys.exit(2)
    gas_limit = int(estimated * GAS_HEADROOM)
    print(f"estimated gas: {estimated}, gas limit ({GAS_HEADROOM}x): {gas_limit}, gasPrice: {gas_price} wei")
    tx = construct.build_transaction(
        {
            "from": acct.address,
            "nonce": w3.eth.get_transaction_count(acct.address),
            "chainId": CHAIN_ID,
            "gas": gas_limit,
            "gasPrice": gas_price,  # legacy type-0 tx (no EIP-1559 fields)
        }
    )
    signed = acct.sign_transaction(tx)
    tx_hash = w3.eth.send_raw_transaction(signed.raw_transaction)
    print(f"Broadcast tx: {tx_hash.hex()}")
    rcpt = w3.eth.wait_for_transaction_receipt(tx_hash)
    print(f"Deployed at : {rcpt.contractAddress}")
    print(f"block       : {rcpt.blockNumber}")
    print(f"gas_used    : {rcpt.gasUsed}")
    print(f"status      : {rcpt.status}")


def main():
    p = argparse.ArgumentParser(description="Deploy AutoresearchBounty to SCDO Shard0 (5680)")
    p.add_argument("--rpc", default="", help="Shard0 JSON-RPC URL (required with --broadcast)")
    p.add_argument("--resolver", default="", help="Resolver address (defaults to deployer in dry-run)")
    p.add_argument(
        "--broadcast",
        action="store_true",
        help="Actually send the deploy tx. Default is dry-run only.",
    )
    args = p.parse_args()

    print(f"Compiling {SOL_PATH} with solc {SOLC_VERSION} (evm_version={EVM_VERSION}) ...")
    abi, bytecode = compile_artifacts()
    print(f"Artifacts written to {ARTIFACT_DIR}/")

    if args.broadcast:
        print("WARNING: --broadcast requested. Deploying to chain 5680.")
        broadcast(abi, bytecode, args.rpc, args.resolver)
    else:
        dry_run(abi, bytecode, args.resolver)


if __name__ == "__main__":
    main()
