"""Shared helpers for Celo deployment / E2E scripts (AutoresearchBountyCelo).

Safety:
  * Dry-run is the DEFAULT everywhere. Nothing is broadcast unless --broadcast is passed.
  * Celo mainnet (42220) broadcast additionally requires --confirm-mainnet-owner-approval
    AND env CELO_MAINNET_OWNER_APPROVED=yes (owner approval gate).
  * Private keys are read from a chmod-600 JSON file or env var and are never printed.
"""
from __future__ import annotations

import json
import os
import stat
import sys
from pathlib import Path

import solcx

HERE = Path(__file__).resolve().parent
SOL_PATH = HERE / "AutoresearchBountyCelo.sol"
ARTIFACT_DIR = HERE / "out"
SOLC_VERSION = "0.8.24"
CONTRACT_NAME = "AutoresearchBountyCelo"

NETWORKS = {
    "sepolia": {
        "name": "Celo Sepolia",
        "chain_id": 11142220,
        "rpc": "https://forno.celo-sepolia.celo-testnet.org",
        "explorer": "https://celo-sepolia.blockscout.com",
        "mainnet": False,
    },
    "mainnet": {
        "name": "Celo Mainnet",
        "chain_id": 42220,
        "rpc": "https://forno.celo.org",
        "explorer": "https://celo.blockscout.com",
        "mainnet": True,
    },
}

DEFAULT_KEYS_FILE = HERE.parent.parent / ".sepolia-wallets.json"  # /workspace/celo-prezenti-research/.sepolia-wallets.json


def compile_contract(evm_version: str = "cancun"):
    try:
        solcx.set_solc_version(SOLC_VERSION)
    except Exception:
        solcx.install_solc(SOLC_VERSION)
        solcx.set_solc_version(SOLC_VERSION)
    out = solcx.compile_source(
        SOL_PATH.read_text(),
        output_values=["abi", "bin"],
        solc_version=SOLC_VERSION,
        optimize=True,
        optimize_runs=200,
        evm_version=evm_version,
    )
    key = [k for k in out if k.endswith(":" + CONTRACT_NAME)][0]
    abi, bytecode = out[key]["abi"], out[key]["bin"]
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    (ARTIFACT_DIR / f"{CONTRACT_NAME}.abi.json").write_text(json.dumps(abi, indent=2))
    (ARTIFACT_DIR / f"{CONTRACT_NAME}.bin").write_text(bytecode)
    return abi, bytecode


def load_keys(keys_file: Path | str | None = None) -> dict:
    """Return {role: {"address":..., "private_key":...}}. Never print the result."""
    path = Path(keys_file) if keys_file else DEFAULT_KEYS_FILE
    if not path.exists():
        raise SystemExit(f"ERROR: keys file not found: {path}")
    mode = stat.S_IMODE(path.stat().st_mode)
    if mode & 0o077:
        raise SystemExit(f"ERROR: keys file {path} permissions {oct(mode)} are too open; chmod 600 first")
    return json.loads(path.read_text())["accounts"]


def check_broadcast_allowed(net: dict, confirm_mainnet: bool):
    if net["mainnet"]:
        if not confirm_mainnet or os.environ.get("CELO_MAINNET_OWNER_APPROVED") != "yes":
            raise SystemExit(
                "ERROR: refusing Celo MAINNET broadcast. Requires --confirm-mainnet-owner-approval "
                "and CELO_MAINNET_OWNER_APPROVED=yes after explicit owner approval."
            )


def connect(net: dict, rpc: str | None = None):
    from web3 import Web3

    w3 = Web3(Web3.HTTPProvider(rpc or net["rpc"], request_kwargs={"timeout": 30}))
    if not w3.is_connected():
        raise SystemExit(f"ERROR: cannot connect to RPC {rpc or net['rpc']}")
    cid = w3.eth.chain_id
    if cid != net["chain_id"]:
        raise SystemExit(f"ERROR: RPC chain_id={cid}, expected {net['chain_id']} ({net['name']})")
    return w3


def fee_fields(w3) -> dict:
    """EIP-1559 fields when the chain supports them, otherwise legacy gasPrice."""
    latest = w3.eth.get_block("latest")
    base = latest.get("baseFeePerGas")
    if base is None:
        return {"gasPrice": w3.eth.gas_price}
    try:
        prio = w3.eth.max_priority_fee
    except Exception:
        prio = w3.to_wei(1, "gwei")
    return {"maxFeePerGas": int(base * 2 + prio), "maxPriorityFeePerGas": int(prio)}


def send_tx(w3, acct, tx, label: str) -> dict:
    signed = acct.sign_transaction(tx)
    raw = getattr(signed, "raw_transaction", None) or signed.rawTransaction
    h = w3.eth.send_raw_transaction(raw)
    rcpt = w3.eth.wait_for_transaction_receipt(h, timeout=180)
    info = {
        "label": label,
        "txHash": h.hex() if hasattr(h, "hex") else str(h),
        "status": rcpt.status,
        "blockNumber": rcpt.blockNumber,
        "gasUsed": rcpt.gasUsed,
        "effectiveGasPriceWei": rcpt.effectiveGasPrice,
        "feeWei": rcpt.gasUsed * rcpt.effectiveGasPrice,
        "from": acct.address,
    }
    if rcpt.contractAddress:
        info["contractAddress"] = rcpt.contractAddress
    if not info["txHash"].startswith("0x"):
        info["txHash"] = "0x" + info["txHash"]
    print(f"  [{label}] {info['txHash']} status={rcpt.status} gasUsed={rcpt.gasUsed} fee={info['feeWei']/1e18:.8f} CELO")
    if rcpt.status != 1:
        raise SystemExit(f"ERROR: transaction {label} failed")
    return info


def build_tx(w3, fn, sender: str, value: int = 0, chain_id: int | None = None) -> dict:
    tx = fn.build_transaction(
        {
            "from": sender,
            "nonce": w3.eth.get_transaction_count(sender, "pending"),
            "chainId": chain_id or w3.eth.chain_id,
            "value": value,
            **fee_fields(w3),
        }
    )
    est = w3.eth.estimate_gas({k: v for k, v in tx.items() if k in ("from", "to", "data", "value")})
    tx["gas"] = int(est * 1.25)
    return tx
