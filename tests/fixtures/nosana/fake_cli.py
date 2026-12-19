#!/usr/bin/env python3
"""Offline stub of the Nosana CLI for bridge tests. No network, no wallet reads."""
from __future__ import annotations

import json
import os
import sys


STATE_FILE = os.environ.get("NOSANA_FAKE_STATE", "")


def _load_state():
    if STATE_FILE and os.path.isfile(STATE_FILE):
        with open(STATE_FILE, encoding="utf-8") as handle:
            return json.load(handle)
    return {
        "status": os.environ.get("NOSANA_FAKE_STATUS", "COMPLETED"),
        "node_id": os.environ.get("NOSANA_FAKE_NODE", "fake-node-1"),
        "logs": os.environ.get("NOSANA_FAKE_LOGS", ""),
        "job": os.environ.get("NOSANA_FAKE_JOB", "fake-job-1"),
        "gets": 0,
    }


def _save_state(state):
    if not STATE_FILE:
        return
    with open(STATE_FILE, "w", encoding="utf-8") as handle:
        json.dump(state, handle)


def main(argv):
    if len(argv) < 3 or argv[1] != "job":
        sys.stderr.write("usage: fake_cli.py job post|get|logs|download ...\n")
        return 2
    cmd = argv[2]
    state = _load_state()
    if cmd == "post":
        print(json.dumps({"job": state["job"], "status": "QUEUED"}))
        return 0
    if cmd == "get":
        state["gets"] = int(state.get("gets") or 0) + 1
        sequence = os.environ.get("NOSANA_FAKE_STATUS_SEQ", "")
        if sequence:
            parts = [part.strip() for part in sequence.split(",") if part.strip()]
            idx = min(state["gets"] - 1, len(parts) - 1)
            status = parts[idx]
        else:
            status = state.get("status") or "COMPLETED"
        _save_state(state)
        print(json.dumps({
            "job": argv[3] if len(argv) > 3 else state["job"],
            "status": status,
            "node_id": state.get("node_id"),
        }))
        return 0
    if cmd in ("logs", "download"):
        logs = state.get("logs") or os.environ.get("NOSANA_FAKE_LOGS", "")
        if os.environ.get("NOSANA_FAKE_LOGS_JSON") == "1":
            print(json.dumps({"logs": logs}))
        else:
            sys.stdout.write(logs)
            if logs and not logs.endswith("\n"):
                sys.stdout.write("\n")
        return 0
    sys.stderr.write(f"unknown job command {cmd}\n")
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv))
