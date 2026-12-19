#!/usr/bin/env python3
"""Export a public leaderboard from coordinator SQLite or HTTP.

    python3 tools/export_leaderboard.py --db coordinator.sqlite3 --campaign 1 --out-dir ./out
    python3 tools/export_leaderboard.py --coord-url http://127.0.0.1:8787 --campaign 1 \\
        --usage nosana-usage-1.json --out-dir ./out
"""
from __future__ import annotations

import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "worker"))

from nosana.errors import NosanaError  # noqa: E402
from nosana.leaderboard import export_leaderboard  # noqa: E402


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Export SCDO public leaderboard JSON, Markdown, and HTML")
    parser.add_argument("--campaign", type=int, required=True)
    parser.add_argument("--db", help="coordinator SQLite database")
    parser.add_argument("--coord-url", help="coordinator base URL")
    parser.add_argument("--usage", help="optional nosana-usage-<campaign>.json")
    parser.add_argument("--out-dir", default=".")
    args = parser.parse_args(argv)
    try:
        result = export_leaderboard(
            campaign_id=args.campaign,
            db_path=args.db,
            coord_url=args.coord_url or os.environ.get("COORD_URL"),
            usage_path=args.usage,
            out_dir=args.out_dir,
            worker_token=os.environ.get("COORD_WORKER_TOKEN"),
            admin_token=os.environ.get("COORD_ADMIN_TOKEN"),
        )
    except NosanaError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(json.dumps({"paths": result["paths"], "entry_count": result["leaderboard"]["entry_count"]}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
