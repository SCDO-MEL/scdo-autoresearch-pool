"""Budget-guarded Nebius kernel-evolution harness.

Dry-run is the default for a full evolution and spends nothing. ``--smoke-test``
is the one command that talks to Nebius unless ``--dry-run`` is also set, and
even then it is capped at one Token Factory call plus one TRAIN/VERIFY pair.

Nothing in this module prints ``NEBIUS_API_KEY`` or writes it to disk.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from typing import Any, Dict, Mapping, Optional

from .budget import BudgetGuard, PriceBook
from .bundle import export_public_bundle
from .client import DEFAULT_MODEL, PROVIDER, TOKEN_FACTORY_BASE, TokenFactoryClient
from .dryrun import SEED_KERNEL, DryRunKernelWorker, DryRunNemotron
from .errors import BudgetExceeded, KernelEvolveError
from .loop import EvolutionLoop, _kernel_job, _public_receipt
from .mutate import sha256_text
from .preflight import format_preflight, run_preflight
from .paths import confine_directory, confined_file
from .provenance import SIMULATED_DRY_RUN
from .render import write_charts

_WORKER = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    "worker",
)
if _WORKER not in sys.path:
    sys.path.insert(0, _WORKER)

from nebius.adapter import compare_receipts  # noqa: E402
from nebius.errors import NebiusError  # noqa: E402
from nebius.jobdef import assert_independent  # noqa: E402


def _guard_from_args(args: argparse.Namespace) -> BudgetGuard:
    if args.max_rounds < 0 or args.max_inference_calls < 0 or args.max_cloud_jobs < 0:
        raise KernelEvolveError("caps must be >= 0")
    if args.budget_usd < 0:
        raise KernelEvolveError("budget-usd must be >= 0")
    if args.job_timeout_seconds <= 0:
        raise KernelEvolveError("job-timeout-seconds must be > 0")
    return BudgetGuard(
        max_rounds=args.max_rounds,
        max_inference_calls=args.max_inference_calls,
        max_cloud_jobs=args.max_cloud_jobs,
        budget_usd=args.budget_usd,
        job_timeout_seconds=args.job_timeout_seconds,
        prices=PriceBook(gpu_usd_per_hour=args.gpu_usd_per_hour),
    )


def _execute(worker: Any, job: Mapping[str, Any], node_id: str, *, live: bool):
    if live:
        return worker.dispatch(job, node_id=node_id)
    return worker.run(job, node_id=node_id)


def run_bounded_evolution(
    *,
    output_dir: str,
    dry_run: bool = True,
    budget: Optional[BudgetGuard] = None,
    environ: Optional[Mapping[str, str]] = None,
    which=None,
    home: Optional[str] = None,
) -> Dict[str, Any]:
    """Run the evolution loop under the hackathon caps and export a public bundle."""
    output_dir = confine_directory(output_dir, label="output directory")
    guard = budget or BudgetGuard()
    live_worker = not dry_run
    if not dry_run:
        preflight = run_preflight(environ, which=which, home=home)
        if not preflight["ok"]:
            raise KernelEvolveError(
                "preflight failed; no Token Factory call and no cloud job was started\n"
                + format_preflight(preflight)
            )
    loop = EvolutionLoop(
        output_dir=output_dir,
        dry_run=dry_run,
        live_worker=live_worker,
        max_iterations=guard.max_rounds,
        max_gpu_jobs=guard.max_cloud_jobs,
        budget=guard,
        job_timeout_seconds=guard.job_timeout_seconds,
    )
    report = loop.run()
    exported = export_public_bundle(output_dir)
    report["provenance"] = exported["provenance"]
    report["bundle_dir"] = exported["destination"]
    report["credits_spent"] = not dry_run
    return report


def run_smoke_test(
    *,
    output_dir: str,
    dry_run: bool = False,
    budget: Optional[BudgetGuard] = None,
    environ: Optional[Mapping[str, str]] = None,
    which=None,
    home: Optional[str] = None,
    worker: Any = None,
    client: Any = None,
) -> Dict[str, Any]:
    """One multimodal call plus one TRAIN/VERIFY pair, or the dry-run equivalent.

    The live path is capped at exactly one Token Factory HTTP call and exactly
    two cloud jobs. A lower cap or a budget that cannot reserve that work
    raises before the first call.
    """
    output_dir = confine_directory(output_dir, label="output directory")
    guard = budget or BudgetGuard()
    if guard.max_inference_calls < 1:
        raise BudgetExceeded(
            "inference call cap exhausted (smoke test needs 1 call)"
        )
    if guard.max_cloud_jobs < 2:
        raise BudgetExceeded(
            "cloud job cap exhausted (smoke test needs a TRAIN job and a VERIFY job)"
        )
    if not dry_run:
        preflight = run_preflight(environ, which=which, home=home)
        if not preflight["ok"]:
            raise KernelEvolveError(
                "preflight failed; smoke test made no network call\n"
                + format_preflight(preflight)
            )

    os.makedirs(output_dir, exist_ok=True)
    output_dir = confine_directory(output_dir, label="output directory", must_exist=True)
    seed_receipt = {
        "metric_value": 1.0,
        "speedup": 1.0,
        "correct": True,
        "status": "ok",
        "hardware_verified": False,
        "timing_backend": "dry-run" if dry_run else "pending",
        "dry_run": dry_run,
        "cases": [{
            "spec": "batch_size=1,hidden_size=4096",
            "correct": True,
            "speedup": 1.0,
            "reference_median_ms": 0.042,
            "candidate_median_ms": 0.042,
        }],
    }
    seed_chart = write_charts(output_dir, [], latest_receipt=seed_receipt, stem="round-0")
    seed_png = confined_file(
        output_dir, os.path.basename(seed_chart["png"]), must_exist=True, label="output directory"
    )
    with open(seed_png, "rb") as handle:
        png = handle.read()

    if client is None:
        if dry_run:
            client = TokenFactoryClient(dry_run=True, stub=DryRunNemotron())
        else:
            client = TokenFactoryClient(dry_run=False, model=DEFAULT_MODEL)
    prompt = (
        "Read the attached latency and correctness chart. "
        "Reply with one sentence a judge can read. Do not propose a new kernel."
    )
    before_calls = int(getattr(client, "calls", 0) or 0)
    guard.reserve_inference()
    response = client.complete(
        [
            {"role": "system", "content": "You diagnose GPU kernel charts."},
            {"role": "user", "content": prompt},
        ],
        image_png=png,
    )
    if int(getattr(client, "calls", 0) or 0) - before_calls != 1:
        raise KernelEvolveError("smoke test must perform exactly one inference call")
    usage = response.get("usage") or {}
    guard.commit_inference(
        int(usage.get("prompt_tokens") or 0),
        int(usage.get("completion_tokens") or 0),
        calls=1,
    )
    diagnosis = client.message_text(response).strip()

    if worker is None:
        if dry_run:
            worker = DryRunKernelWorker()
        else:
            from nebius.adapter import NebiusBackend
            from nebius.config import config_from_env

            worker = NebiusBackend(config_from_env())

    train_job = _kernel_job(
        SEED_KERNEL, "TRAIN", 1, timeout_seconds=guard.job_timeout_seconds
    )
    verify_job = _kernel_job(
        SEED_KERNEL, "VERIFY", 2, timeout_seconds=guard.job_timeout_seconds
    )
    backend = getattr(worker, "backend", None)
    if backend is not None and dry_run:
        assert_independent(backend.build(train_job), backend.build(verify_job))

    guard.reserve_cloud_job(guard.job_timeout_seconds)
    train = _execute(worker, train_job, "smoke-train", live=not dry_run)
    guard.commit_cloud_job(guard.job_timeout_seconds)
    guard.reserve_cloud_job(guard.job_timeout_seconds)
    verify = _execute(worker, verify_job, "smoke-verify", live=not dry_run)
    guard.commit_cloud_job(guard.job_timeout_seconds)

    train_receipt = _public_receipt(train)
    verify_receipt = _public_receipt(verify)
    if dry_run:
        train_receipt["hardware_verified"] = False
        verify_receipt["hardware_verified"] = False
    verdict = compare_receipts(train_receipt, verify_receipt, 0.10)
    charts = write_charts(
        output_dir, [], latest_receipt=train_receipt, stem="round-1-train"
    )
    accepted = verdict == "VERIFIED"
    lineage = {
        "schema": "scdo-kernel-evolve-lineage/v1",
        "mode": "dry-run" if dry_run else "live-smoke",
        "network_calls": 0 if dry_run else int(getattr(client, "calls", 1) or 1),
        "model": DEFAULT_MODEL,
        "provider": PROVIDER,
        "token_factory_base": TOKEN_FACTORY_BASE,
        "seed_source": SEED_KERNEL,
        "seed_sha256": sha256_text(SEED_KERNEL),
        "best_sha256": sha256_text(SEED_KERNEL),
        "best_speedup": float(verify_receipt.get("metric_value") or 0.0) if accepted else 1.0,
        "best_source": SEED_KERNEL,
        "prompt_tokens": int(getattr(client, "prompt_tokens", 0) or 0),
        "completion_tokens": int(getattr(client, "completion_tokens", 0) or 0),
        "gpu_jobs": 2,
        "smoke_test": True,
        "dry_run_receipts_are_simulated": True if dry_run else False,
        "budget": guard.snapshot(),
        "rounds": [{
            "round": 1,
            "parent_sha256": sha256_text(SEED_KERNEL),
            "candidate_source": SEED_KERNEL,
            "candidate_sha256": sha256_text(SEED_KERNEL),
            "model": DEFAULT_MODEL,
            "provider": PROVIDER,
            "token_factory_base": TOKEN_FACTORY_BASE,
            "vision": True,
            "diagnosis": diagnosis,
            "vision_chart_png": seed_chart["png"],
            "vision_cases": list((seed_chart.get("model") or {}).get("cases") or []),
            "train_receipt": train_receipt,
            "verify_receipt": verify_receipt,
            "chart_png": charts["png"],
            "chart_svg": charts["svg"],
            "verdict": verdict,
            "accepted": accepted,
            "reason": (
                "Smoke test checked one multimodal diagnosis and one "
                "TRAIN/VERIFY pair on the seed kernel. It did not request a mutation."
            ),
        }],
    }
    path = confined_file(output_dir, "lineage.json", label="output directory")
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(lineage, handle, indent=2)
        handle.write("\n")
    exported = export_public_bundle(output_dir)
    return {
        "mode": lineage["mode"],
        "provenance": exported["provenance"],
        "network_calls": lineage["network_calls"],
        "inference_calls": guard.inference_calls,
        "cloud_jobs": guard.cloud_jobs,
        "spent_usd": round(guard.spent_usd, 6),
        "verdict": verdict,
        "hardware_verified": exported["view"]["hardware_verified"],
        "model": DEFAULT_MODEL,
        "provider": PROVIDER,
        "token_factory_base": TOKEN_FACTORY_BASE,
        "bundle_dir": exported["destination"],
        "credits_spent": not dry_run,
        "diagnosis": diagnosis,
        "smoke_test": True,
    }


def _summary(report: Mapping[str, Any]) -> Dict[str, Any]:
    rounds = []
    for row in report.get("rounds") or []:
        rounds.append({
            "round": row.get("round"),
            "verdict": row.get("verdict"),
            "accepted": row.get("accepted"),
            "reason": row.get("reason"),
        })
    return {
        "mode": report.get("mode"),
        "provenance": report.get("provenance", SIMULATED_DRY_RUN),
        "network_calls": report.get("network_calls"),
        "hardware_verified": report.get("hardware_verified", False),
        "credits_spent": report.get("credits_spent", False),
        "best_speedup": report.get("best_speedup"),
        "bundle_dir": report.get("bundle_dir") or report.get("lineage_path"),
        "stopped_reason": report.get("stopped_reason"),
        "inference_calls": report.get("inference_calls"),
        "cloud_jobs": report.get("cloud_jobs") or report.get("gpu_jobs"),
        "model": report.get("model"),
        "provider": report.get("provider"),
        "rounds": rounds,
        "smoke_test": bool(report.get("smoke_test")),
    }


def format_summary(report: Mapping[str, Any]) -> str:
    summary = _summary(report)
    lines = [
        f"mode: {summary['mode']}",
        f"provenance: {summary['provenance']}",
        f"network_calls: {summary['network_calls']}",
        f"hardware_verified: {str(bool(summary['hardware_verified'])).lower()}",
        f"credits_spent: {str(bool(summary['credits_spent'])).lower()}",
        f"model: {summary['model']}  provider: {summary['provider']}",
    ]
    if summary.get("best_speedup") is not None:
        lines.append(f"best_speedup: {summary['best_speedup']}")
    if summary.get("inference_calls") is not None:
        lines.append(
            f"inference_calls: {summary['inference_calls']}  "
            f"cloud_jobs: {summary['cloud_jobs']}"
        )
    if summary.get("stopped_reason"):
        lines.append(f"stopped: {summary['stopped_reason']}")
    lines.append(f"bundle: {summary['bundle_dir']}")
    for row in summary["rounds"]:
        lines.append(
            f"  round {row['round']}: {row['verdict']}"
            f"  accepted={str(row.get('accepted')).lower()}"
            f"  {row.get('reason') or ''}"
        )
    return "\n".join(lines) + "\n"


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Budget-guarded Nebius kernel evolution. "
            "A full run is dry-run unless --live is set. "
            "--smoke-test is live unless --dry-run is also set. "
            "Defaults stay inside a small hackathon budget."
        )
    )
    parser.add_argument(
        "--preflight",
        action="store_true",
        help="check credentials and the Nebius CLI without spending credits",
    )
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="one live Nemotron VL call plus one TRAIN/VERIFY pair (add --dry-run for zero credits)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="force zero-credit execution (the default for evolution; optional on --smoke-test)",
    )
    parser.add_argument(
        "--live",
        action="store_true",
        help="spend credits: Token Factory plus Nebius AI Cloud jobs, still under the caps",
    )
    parser.add_argument("--max-rounds", type=int, default=2)
    parser.add_argument("--max-inference-calls", type=int, default=8)
    parser.add_argument("--max-cloud-jobs", type=int, default=4)
    parser.add_argument("--budget-usd", type=float, default=5.0)
    parser.add_argument("--job-timeout-seconds", type=int, default=600)
    parser.add_argument(
        "--gpu-usd-per-hour",
        type=float,
        default=1.82,
        help="ceiling used to reserve GPU time (default 1.82, L40S public list)",
    )
    parser.add_argument("--output-dir")
    parser.add_argument("--json", action="store_true")
    return parser


def main(argv=None) -> int:
    parser = _parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    if args.live and args.dry_run:
        print("error: pass only one of --live and --dry-run", file=sys.stderr)
        return 2
    try:
        guard = _guard_from_args(args)
        if args.preflight:
            report = run_preflight()
            if args.json:
                print(json.dumps(report, indent=2))
            else:
                sys.stdout.write(format_preflight(report))
            if not report["ok"] or not args.smoke_test:
                return 0 if report["ok"] else 2
        output_dir = confine_directory(
            args.output_dir or tempfile.mkdtemp(prefix="scdo-kernel-evolve-"),
            label="output directory",
        )
        if args.smoke_test:
            dry = bool(args.dry_run)
            if not dry:
                print(
                    "smoke test will make 1 Token Factory call and 2 Nebius AI Cloud jobs",
                    file=sys.stderr,
                )
            report = run_smoke_test(output_dir=output_dir, dry_run=dry, budget=guard)
        else:
            if args.preflight:
                return 0
            dry = not args.live
            if not dry:
                print(
                    "live evolution is capped at "
                    f"{guard.max_rounds} rounds, {guard.max_inference_calls} inference calls, "
                    f"{guard.max_cloud_jobs} cloud jobs, ${guard.budget_usd:.2f}",
                    file=sys.stderr,
                )
            else:
                print(
                    "dry-run evolution spends zero credits (pass --live to use Nebius)",
                    file=sys.stderr,
                )
            report = run_bounded_evolution(output_dir=output_dir, dry_run=dry, budget=guard)
    except (KernelEvolveError, BudgetExceeded, NebiusError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(_summary(report), indent=2))
    else:
        sys.stdout.write(format_summary(report))
    return 0


if __name__ == "__main__":
    sys.exit(main())
