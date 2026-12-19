#!/usr/bin/env python3
"""Deploy AutoresearchBountyCelo.sol to Celo Sepolia (11142220) or Celo Mainnet (42220).

Dry-run is the DEFAULT (local EVM simulation, no network transaction).
Broadcast requires --broadcast; Celo mainnet broadcast additionally requires
--confirm-mainnet-owner-approval and CELO_MAINNET_OWNER_APPROVED=yes.

Examples:
  python contracts/deploy_celo.py --network sepolia
  python contracts/deploy_celo.py --network mainnet
  python contracts/deploy_celo.py --network sepolia --broadcast --resolver 0x...
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import celo_common as cc  # noqa: E402


def dry_run(abi, bytecode, net, resolver):
    from eth_tester import EthereumTester, PyEVMBackend
    from web3 import Web3
    from web3.providers.eth_tester import EthereumTesterProvider

    backend = PyEVMBackend()
    type(backend.chain).chain_id = net["chain_id"]
    w3 = Web3(EthereumTesterProvider(EthereumTester(backend=backend)))
    acct = w3.eth.accounts[0]
    resolver_addr = resolver or acct
    C = w3.eth.contract(abi=abi, bytecode=bytecode)
    rcpt = w3.eth.wait_for_transaction_receipt(
        C.constructor(resolver_addr, net["chain_id"]).transact({"from": acct})
    )
    assert rcpt.status == 1
    c = w3.eth.contract(address=rcpt.contractAddress, abi=abi)
    print("DRY-RUN OK (local EVM, nothing broadcast)")
    print(f"  network      : {net['name']} (chain id {net['chain_id']})")
    print(f"  owner        : {c.functions.owner().call()}")
    print(f"  resolver     : {c.functions.resolver().call()}")
    print(f"  expectedChain: {c.functions.EXPECTED_CHAIN_ID().call()}")
    print(f"  address      : {rcpt.contractAddress}")
    print(f"  gas_used     : {rcpt.gasUsed}")
    print(f"  bytecode_len : {len(bytecode) // 2} bytes")
    # Wrong-chain guard check: same bytecode must revert on the other Celo chain.
    other = 42220 if net["chain_id"] == 11142220 else 11142220
    b2 = PyEVMBackend()
    type(b2.chain).chain_id = other
    w2 = Web3(EthereumTesterProvider(EthereumTester(backend=b2)))
    try:
        w2.eth.wait_for_transaction_receipt(
            w2.eth.contract(abi=abi, bytecode=bytecode).constructor(w2.eth.accounts[0], net["chain_id"]).transact({"from": w2.eth.accounts[0]})
        )
        print(f"  guard check  : FAILED (deploy on chain {other} succeeded unexpectedly)")
    except Exception:
        print(f"  guard check  : OK (deployment with expectedChainId={net['chain_id']} reverts on chain {other})")


def broadcast(abi, bytecode, net, args):
    from eth_account import Account

    cc.check_broadcast_allowed(net, args.confirm_mainnet_owner_approval)
    keys = cc.load_keys(args.keys_file)
    dep = keys[args.deployer_role]
    acct = Account.from_key(dep["private_key"])
    resolver = args.resolver or keys.get("resolver", {}).get("address") or acct.address
    w3 = cc.connect(net, args.rpc)
    C = w3.eth.contract(abi=abi, bytecode=bytecode)
    tx = cc.build_tx(w3, C.constructor(w3.to_checksum_address(resolver), net["chain_id"]), acct.address)
    print(f"Broadcasting deployment to {net['name']} from {acct.address}; resolver {resolver}; gas limit {tx['gas']}")
    info = cc.send_tx(w3, acct, tx, "deploy")
    addr = info["contractAddress"]
    c = w3.eth.contract(address=addr, abi=abi)
    record = {
        "network": net["name"],
        "chainId": net["chain_id"],
        "contractName": cc.CONTRACT_NAME,
        "contractAddress": addr,
        "deployTxHash": info["txHash"],
        "blockNumber": info["blockNumber"],
        "gasUsed": info["gasUsed"],
        "effectiveGasPriceWei": info["effectiveGasPriceWei"],
        "feeWei": info["feeWei"],
        "deployer": acct.address,
        "owner": c.functions.owner().call(),
        "resolver": c.functions.resolver().call(),
        "EXPECTED_CHAIN_ID": c.functions.EXPECTED_CHAIN_ID().call(),
        "solcVersion": cc.SOLC_VERSION,
        "evmVersion": args.evm_version,
        "optimizer": {"enabled": True, "runs": 200},
        "explorer": f"{net['explorer']}/address/{addr}",
        "deployTxExplorer": f"{net['explorer']}/tx/{info['txHash']}",
    }
    out = Path(args.out) if args.out else cc.HERE / "deployments" / f"celo-{args.network}-{net['chain_id']}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(record, indent=2))
    print(f"Deployed at {addr}\nRecord written to {out}")


def main():
    p = argparse.ArgumentParser(description="Deploy AutoresearchBountyCelo to Celo (dry-run by default)")
    p.add_argument("--network", choices=sorted(cc.NETWORKS), required=True)
    p.add_argument("--rpc", default=None)
    p.add_argument("--resolver", default="")
    p.add_argument("--keys-file", default=None)
    p.add_argument("--deployer-role", default="deployer")
    p.add_argument("--evm-version", default="cancun")
    p.add_argument("--out", default="")
    p.add_argument("--broadcast", action="store_true", help="Actually send the deployment tx (default: dry-run)")
    p.add_argument("--confirm-mainnet-owner-approval", action="store_true")
    args = p.parse_args()
    net = cc.NETWORKS[args.network]
    print(f"Compiling {cc.SOL_PATH.name} with solc {cc.SOLC_VERSION} (evm_version={args.evm_version}) ...")
    abi, bytecode = cc.compile_contract(args.evm_version)
    if args.broadcast:
        broadcast(abi, bytecode, net, args)
    else:
        dry_run(abi, bytecode, net, args.resolver)


if __name__ == "__main__":
    main()
