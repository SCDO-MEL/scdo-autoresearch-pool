"""``python3 -m agent.kernel_evolve`` dry-run entry."""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile

from .errors import KernelEvolveError
from .loop import EvolutionLoop, run_dry_run
from .paths import confine_directory
from .variant import resolve_variant
from . import telemetry


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Nemotron kernel evolution (dry-run by default)")
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--output-dir")
    parser.add_argument("--iterations", type=int, default=2)
    parser.add_argument("--live-inference", action="store_true")
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--variant", choices=["before", "after"], default=None)
    parser.add_argument("--cpu-eval", action="store_true")
    args = parser.parse_args(list(argv) if argv is not None else None)
    output_dir = confine_directory(
        args.output_dir or tempfile.mkdtemp(prefix="scdo-kernel-evolve-"),
        label="output directory",
    )
    variant = resolve_variant(args.variant)
    telemetry.init_telemetry()
    max_gpu_jobs = max(8, int(args.iterations) * 2)
    try:
        if args.live or args.live_inference or args.cpu_eval or variant is not None or args.iterations != 2:
            if args.live or args.live_inference:
                worker_note = " + Nebius GPU jobs" if args.live else (
                    " (CPU eval worker)" if args.cpu_eval else " (worker stays dry-run)"
                )
                print("estimated spend: Token Factory tokens" + worker_note, file=sys.stderr)
            loop = EvolutionLoop(
                output_dir=output_dir,
                dry_run=not (args.live or args.live_inference),
                live_worker=bool(args.live),
                max_iterations=args.iterations,
                max_gpu_jobs=max_gpu_jobs,
                max_tokens=max(20000, int(args.iterations) * 4000),
                variant=variant,
                cpu_eval=bool(args.cpu_eval),
            )
            report = loop.run()
        else:
            report = run_dry_run(output_dir, max_iterations=args.iterations)
    except KernelEvolveError as exc:
        print(f"error: {exc}", file=sys.stderr)
        telemetry.flush_telemetry()
        return 2
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(f"mode: {report['mode']}  network_calls: {report['network_calls']}")
        print(f"model: {report['model']}  provider: {report['provider']}")
        print(f"best_speedup: {report['best_speedup']}  lineage: {report['lineage_path']}")
        for row in report["rounds"]:
            print(
                f"  round {row['round']}: {row['verdict']}"
                f"  accepted={str(row.get('accepted')).lower()}"
                f"  {row.get('reason', '')}"
            )
    telemetry.flush_telemetry()
    verdicts = [row.get("verdict") for row in report["rounds"]]
    require_demo_verdicts = (
        not args.cpu_eval
        and variant is None
        and not args.live
        and not args.live_inference
        and args.iterations == 2
    )
    if require_demo_verdicts and ("VERIFIED" not in verdicts or "MISMATCH" not in verdicts):
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
