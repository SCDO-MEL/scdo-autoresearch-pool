# scdo-autoresearch-mvp

v1 starter package for SCDO distributed GPU sharing on top of `karpathy/autoresearch`.

* `ARCHITECTURE.md` — design, upstream facts, verification and settlement flow
* `coordinator/app.py` — stdlib HTTP + SQLite coordinator
* `worker/worker.py`, `worker/run_fixed_step.py`, `worker/Dockerfile` — sandboxed fixed-step worker
* `contracts/AutoresearchBounty.sol` — SCDO Shard0 (Chain ID 5680) bounty/stake contract
* `DEPLOY_RUNBOOK.md` — deployment checklist (Melbourne coordinator, ASUS RTX 3060 worker)
* `tests/test_mvp_smoke.py` — local smoke tests
* `TRACKS.md` — multi-track plugins (`autoresearch`, `autoresearch-mlx`, `kernelbench`, `openevolve`)
* `worker/tracks/` — pluggable track adapters
* `tests/test_tracks.py` — multi-track migration, filtering, and E2E tests
* `.upstream/` — snapshot of upstream `train.py` / `prepare.py` used to validate the patch anchors

Run coordinator: `python3 coordinator/app.py`
Run tests: `python3 -m unittest discover -s tests -v`
