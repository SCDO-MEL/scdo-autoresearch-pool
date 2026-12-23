"""Provenance labels for kernel-evolution artifacts.

The badge is recomputed from metadata every time a bundle is loaded.
A stored label is ignored. Simulated receipts are never reported as
hardware results, even if ``hardware_verified`` was edited to true.
"""
from __future__ import annotations

from typing import Any, Mapping, Optional

SIMULATED_DRY_RUN = "SIMULATED DRY-RUN"
LIVE_HARDWARE_VERIFIED = "LIVE HARDWARE-VERIFIED"

_LIVE_MODES = frozenset({"live", "live-smoke"})
_SIMULATED_BACKENDS = frozenset({"dry-run", "cpu-mock", "cpu-fallback", "simulated"})


def is_simulated_receipt(receipt: Optional[Mapping[str, Any]]) -> bool:
    """True when the receipt itself says the measurement was not on a GPU."""
    if not isinstance(receipt, Mapping):
        return True
    if receipt.get("dry_run") is True:
        return True
    result_class = str(receipt.get("result_class") or "").lower()
    if result_class == "simulated":
        return True
    backend = str(receipt.get("timing_backend") or "").lower()
    if backend in _SIMULATED_BACKENDS:
        return True
    gpu_name = str(receipt.get("gpu_name") or "").lower()
    if "dry-run" in gpu_name or gpu_name.startswith("cpu"):
        return True
    return False


def receipt_is_hardware(receipt: Optional[Mapping[str, Any]]) -> bool:
    """True only when every hardware signal agrees.

    ``hardware_verified: true`` is not enough. A dry-run backend, a simulated
    result class, or a missing flag keeps the receipt off the live badge.
    """
    if not isinstance(receipt, Mapping):
        return False
    if receipt.get("hardware_verified") is not True:
        return False
    if is_simulated_receipt(receipt):
        return False
    return True


def bundle_allows_live(lineage: Mapping[str, Any]) -> bool:
    """False for dry-run, live-inference-only, and zero-network bundles."""
    if lineage.get("dry_run_receipts_are_simulated") is True:
        return False
    mode = str(lineage.get("mode") or "")
    if mode not in _LIVE_MODES:
        return False
    try:
        network_calls = int(lineage.get("network_calls") or 0)
    except (TypeError, ValueError):
        return False
    return network_calls > 0


def _receipts(lineage: Mapping[str, Any]):
    for row in lineage.get("rounds") or []:
        if not isinstance(row, Mapping):
            continue
        for key in ("train_receipt", "verify_receipt"):
            receipt = row.get(key)
            if isinstance(receipt, Mapping):
                yield receipt


def lineage_provenance(lineage: Mapping[str, Any]) -> str:
    """Return the only two judge-facing badges this project uses."""
    if not bundle_allows_live(lineage):
        return SIMULATED_DRY_RUN
    receipts = list(_receipts(lineage))
    if not receipts:
        return SIMULATED_DRY_RUN
    if all(receipt_is_hardware(receipt) for receipt in receipts):
        return LIVE_HARDWARE_VERIFIED
    return SIMULATED_DRY_RUN


def round_provenance(row: Mapping[str, Any], lineage: Mapping[str, Any]) -> str:
    if not bundle_allows_live(lineage):
        return SIMULATED_DRY_RUN
    receipts = []
    for key in ("train_receipt", "verify_receipt"):
        receipt = row.get(key)
        if isinstance(receipt, Mapping):
            receipts.append(receipt)
    if receipts and all(receipt_is_hardware(receipt) for receipt in receipts):
        return LIVE_HARDWARE_VERIFIED
    return SIMULATED_DRY_RUN


def provenance_detail(lineage: Mapping[str, Any], label: str) -> str:
    mode = str(lineage.get("mode") or "unknown")
    try:
        network_calls = int(lineage.get("network_calls") or 0)
    except (TypeError, ValueError):
        network_calls = 0
    if label == LIVE_HARDWARE_VERIFIED:
        return (
            "LIVE HARDWARE-VERIFIED. Mode is "
            f"{mode}, network_calls is {network_calls}, and every stored receipt "
            "has hardware_verified set with a non-simulated timing backend. "
            "Quote a speedup only together with its TRAIN and VERIFY job IDs."
        )
    if mode in _LIVE_MODES or mode == "live-inference":
        return (
            "SIMULATED DRY-RUN. This bundle records live orchestration "
            f"(mode {mode}, network_calls {network_calls}), but the receipts are "
            "not hardware-verified. The badge stays on the simulated side so a "
            "partial or failed measurement is not shown as a GPU result."
        )
    return (
        "SIMULATED DRY-RUN. These figures were produced locally with "
        "hardware_verified false and timing_backend dry-run. They are not "
        "Nebius GPU measurements and must not be quoted as live speedups."
    )


def correct_hardware_flag(receipt: Optional[Mapping[str, Any]]) -> Optional[dict]:
    """Drop a contradictory hardware flag. Never sets the flag to true."""
    if receipt is None:
        return None
    if not isinstance(receipt, Mapping):
        return None
    updated = dict(receipt)
    if updated.get("hardware_verified") is True and not receipt_is_hardware(updated):
        updated["hardware_verified"] = False
        updated["provenance_corrected"] = True
    elif updated.get("hardware_verified") is not True:
        updated["hardware_verified"] = False
    return updated
