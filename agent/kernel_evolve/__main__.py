"""``python3 -m agent.kernel_evolve`` dry-run entry."""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile

from .errors import KernelEvolveError
from .loop import EvolutionLoop, run_dry_run


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Nemotron kernel evolution (dry-run by default)")
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--output-dir")
    parser.add_argument("--iterations", type=int, default=2)
    parser.add_argument("--live-inference", action="store_true")
    parser.add_argument("--live", action="store_true")
    args = parser.parse_args(list(argv) if argv is not None else None)
    output_dir = args.output_dir or tempfile.mkdtemp(prefix="scdo-kernel-evolve-")
    try:
        if args.live or args.live_inference:
            print(
                "estimated spend: Token Factory tokens"
                + (" + Nebius GPU jobs" if args.live else " (worker stays dry-run)"),
                file=sys.stderr,
            )
            loop = EvolutionLoop(
                output_dir=output_dir,
                dry_run=False,
                live_worker=bool(args.live),
                max_iterations=args.iterations,
            )
            report = loop.run()
        else:
            report = run_dry_run(output_dir, max_iterations=args.iterations)
    except KernelEvolveError as exc:
        print(f"error: {exc}", file=sys.stderr)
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
    verdicts = [row.get("verdict") for row in report["rounds"]]
    if "VERIFIED" not in verdicts or "MISMATCH" not in verdicts:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
