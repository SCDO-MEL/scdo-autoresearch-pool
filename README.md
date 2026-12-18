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
* `worker/nosana/` — Nosana GPU worker backend (job definitions, dry-run market, CLI)
* `examples/nosana_dry_run_demo.py` — TRAIN → independent VERIFY dry-run (no network, no NOS)
* `tests/test_nosana.py` — job-definition schema, dry-run round-trip, track compatibility
* `.upstream/` — snapshot of upstream `train.py` / `prepare.py` used to validate the patch anchors

Run coordinator: `python3 coordinator/app.py`
Run tests: `python3 -m unittest discover -s tests -v`
Nosana dry-run: `python3 examples/nosana_dry_run_demo.py`

## Nosana GPU worker backend

The Nosana adapter turns a leased coordinator job into a Nosana job definition and either evaluates it locally or posts it with the Nosana CLI. It follows the same job object the coordinator already leases (`kind`, `track`, `diff`, `seed`, `fixed_steps`, `dataset_hash`, `track_config`) and covers every registered track.

Dry-run is the default. It does not call the network, does not invoke the Nosana CLI, and does not need a wallet or NOS.

### TRAIN and VERIFY

Each coordinator job becomes **one** Nosana document with a single `container/run` op (schema `0.1`):

| Coordinator | Nosana job |
|---|---|
| `TRAIN` | op `scdo-train-<id>`, `SCDO_KIND=TRAIN` |
| `VERIFY` | a second document, op `scdo-verify-<id>`, `SCDO_KIND=VERIFY` |

VERIFY replays the training image, command, seed, diff, step budget, dataset hash, GPU/VRAM, timeout, resources, and `results` regexes. It does not add a second op to the TRAIN job and it does not `depends_on` the trainer, so Nosana can place it on a different GPU node. Dry-run is deterministic: the same seed and diff hash produce the same metric, so a faithful VERIFY is `VERIFIED`. Live GPU runs still go through the coordinator's existing `eps` check (`VERIFIED` or `MISMATCH`).

The op carries:

* `image`, `cmd` (`python /opt/scdo/nosana_entry.py`), `env` (seed, steps, timeout, base64 diff, metric name)
* `gpu` and `shm_size`, plus `meta.system_resources` (`required_vram`, `required_ram`)
* `resources` (Hugging Face dataset when `track_config.hf_repo` is set, otherwise `[]`)
* `expose` only when a metrics port is configured
* `results` regexes that extract `SCDO_RECEIPT`, `SCDO_METRIC`, steps, diff hash, and artifact hash from stdout

`autoresearch-mlx` is built like the other tracks but with `gpu: false`, because MLX is not an NVIDIA grid job. CUDA tracks request a GPU (`required_vram` 12 for classic autoresearch, 8 for kernelbench and openevolve).

A job definition never sets `SCDO_SIMULATE`. The in-container entry exits unless that flag is present in the process environment, so posting the JSON cannot by itself fabricate a training metric. Dry-run calls the same receipt function in-process and does not shell out. Keys, tokens, and wallet files are not written into the JSON. `NOSANA_WALLET` is a path the CLI receives; this package does not read it.

### Dry-run demo

```bash
python3 examples/nosana_dry_run_demo.py
python3 examples/nosana_dry_run_demo.py --json
python3 examples/nosana_dry_run_demo.py --track kernelbench
PYTHONPATH=worker python3 -m nosana demo
```

Build or check a definition without posting:

```bash
PYTHONPATH=worker python3 -m nosana build \
  --track autoresearch --kind TRAIN --seed 42 --fixed-steps 300 \
  --dataset-hash ds-abc --diff-file candidate.diff \
  --timeout 3600 --expose 8080 \
  --hf-repo karpathy/climbmix-400b-shuffle \
  -o train.json
PYTHONPATH=worker python3 -m nosana validate --file train.json
```

Live post (explicit opt-in; the CLI and a funded wallet stay outside this repo):

```bash
export NOSANA_DRY_RUN=0
export NOSANA_NETWORK=devnet          # or mainnet
export NOSANA_MARKET=nvidia-3060      # slug or address from `nosana market list`
export NOSANA_WALLET="$HOME/.nosana/nosana_key.json"
export NOSANA_CLI=nosana              # optional
PYTHONPATH=worker python3 -m nosana post --file train.json
```

That runs `nosana job post --file … --market … --timeout … --format json`. Timeout on the CLI is the job timeout in minutes, rounded up. `--wait` is not passed.

From Python, a leased job is `NosanaBackend(config).dispatch(job)`. `run_round_trip(train_job, verify_job)` checks independence and compares receipts. Dry-run receipts use `val_bpb` / `metric_value`, `steps_completed`, and `diff_sha256`, which is what `POST /api/v1/jobs/{id}/result` already accepts.

### Tests

```bash
python3 -m unittest discover -s tests -v
```
