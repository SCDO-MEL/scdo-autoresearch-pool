# Multi-track plugins for scdo-autoresearch-pool

The same Coordinator + Worker + Verifier pool can run four tracks side-by-side.
GPU owners join that pool by registering a worker; see `docs/GPU_SHARING.md`.
Campaigns declare a `track`, `metric_name`, `metric_direction`, and optional `track_config`.
Workers advertise `WORKER_TRACKS` so a Mac MLX node never leases a CUDA KernelBench job.

## Tracks

| track | metric | direction | typical node |
|-------|--------|-----------|--------------|
| `autoresearch` | `val_bpb` | minimize | SCDO-ASUS (CUDA) |
| `autoresearch-mlx` | `val_bpb` | minimize | SCDO-MAC (Apple Silicon) |
| `kernelbench` | `speedup` | maximize | SCDO-ASUS (CUDA) |
| `openevolve` | `score` | maximize (or minimize) | any |

Backward compatible: omitting `track` creates a classic `autoresearch` campaign. Existing SQLite DBs auto-migrate (`ALTER TABLE campaigns ADD COLUMN ...`).

Receipts accept either `val_bpb` or `metric_value` (aliased both ways). The SQLite column remains `val_bpb`.

## Worker configuration

```bash
# SCDO-ASUS (RTX 3060) — CUDA tracks
export WORKER_TRACKS=autoresearch,kernelbench,openevolve
export WORKER_NATIVE=1
export WORKER_ALLOW_UNSANDBOXED=1   # required: native mode runs candidate code on the host
export WORKER_ALLOW_HOST_EVALUATOR=1  # required for kernelbench/openevolve host evaluators
export AUTORESEARCH_REPO=/path/to/karpathy/autoresearch
export COORD_URL=http://<melbourne>:8787
export WORKER_ID=asus-3060
export WORKER_OPERATOR=ying
export WORKER_GPU_NAME='NVIDIA GeForce RTX 3060'
export WORKER_VRAM_GB=12

# SCDO-MAC — MLX only
export WORKER_TRACKS=autoresearch-mlx
export AUTORESEARCH_MLX_REPO=/path/to/autoresearch-mlx
export COORD_URL=http://<melbourne>:8787
export WORKER_ID=scdo-mac
export WORKER_OPERATOR=ying
```

Lease bodies include `tracks`; the coordinator filters QUEUED jobs by campaign track.

## Create campaigns (curl)

### 1) Classic autoresearch (unchanged)
```bash
curl -sS -X POST "$COORD/api/v1/campaigns" -H 'Content-Type: application/json' -d '{
  "name": "ar-main",
  "fixed_steps": 300,
  "seed": 42,
  "dataset_hash": "ds-abc",
  "baseline_val_bpb": 0.9979,
  "audit_rate": 0.1,
  "eps": 0.002
}'
```

### 2) autoresearch-mlx
```bash
curl -sS -X POST "$COORD/api/v1/campaigns" -H 'Content-Type: application/json' -d '{
  "name": "ar-mlx",
  "track": "autoresearch-mlx",
  "metric_name": "val_bpb",
  "metric_direction": "minimize",
  "fixed_steps": 300,
  "seed": 42,
  "dataset_hash": "ds-mlx",
  "baseline_val_bpb": 0.9979,
  "eps": 0.002,
  "track_config": {}
}'
```

### 3) KernelBench (maximize speedup)
```bash
curl -sS -X POST "$COORD/api/v1/campaigns" -H 'Content-Type: application/json' -d '{
  "name": "kb-square",
  "track": "kernelbench",
  "metric_name": "speedup",
  "metric_direction": "maximize",
  "fixed_steps": 1,
  "seed": 42,
  "dataset_hash": "kb-v1",
  "baseline_val_bpb": 1.0,
  "target_val_bpb": 2.0,
  "audit_rate": 0.0,
  "eps": 1e-6,
  "track_config": {
    "target_file": "kernel.py",
    "evaluator": "tests/fixtures/kernelbench_eval.py",
    "raw_file": true,
    "timeout": 120
  }
}'
```

`eps: 1e-6` above is only for the deterministic Python fixture in `tests/fixtures/kernelbench_eval.py`. Real GPU timing does not reproduce at that tolerance. Campaigns under `campaigns/kernelbench/` use `audit_rate: 1.0` and a starting absolute `eps` of `0.10` (the coordinator compares `|verify_speedup - train_speedup|`). See `campaigns/kernelbench/README.md` for RTX 3060 calibration, `WORKER_TRACKS=kernelbench`, and the independent verifier.

### 4) OpenEvolve (real local evaluator)
```bash
curl -sS -X POST "$COORD/api/v1/campaigns" -H 'Content-Type: application/json' -d '{
  "name": "oe-sum",
  "track": "openevolve",
  "metric_name": "score",
  "metric_direction": "maximize",
  "fixed_steps": 1,
  "seed": 7,
  "dataset_hash": "oe-v1",
  "baseline_val_bpb": 50.0,
  "audit_rate": 0.0,
  "eps": 1e-6,
  "track_config": {
    "target_file": "program.py",
    "evaluator": "tests/fixtures/openevolve_eval.py",
    "raw_file": true,
    "timeout": 60
  }
}'
```

Submit jobs as before (`POST /api/v1/jobs` with `diff` = unified diff, or raw file content when `track_config.raw_file=true`).

## Adapter layout

```
worker/tracks/
  __init__.py          # registry + TRACK_DEFAULTS
  base.py              # TrackAdapter, apply_diff, receipt helpers
  autoresearch.py      # Docker / WORKER_NATIVE fixed-step
  autoresearch_mlx.py  # MLX port
  kernelbench.py       # speedup + correctness
  openevolve.py        # score via evaluator script
```

Register a new track by adding an adapter class with `name`, implementing `run()`, and listing it in `worker/tracks/__init__.py`.

## Nosana GPU backend

`worker/nosana/` is a backend, not a fifth track. It turns a leased job on any registered track into a Nosana `container/run` job definition (one document for `TRAIN`, a second independent document for `VERIFY`). Dry-run needs no network and no NOS:

```bash
python3 examples/nosana_dry_run_demo.py
```

See the Nosana section in `README.md` for the job-definition mapping and the live CLI hook.

## Nebius GPU backend

`worker/nebius/` is a backend, not a fifth track. It turns a leased job on any registered track into a Nebius Serverless AI job spec (one document for `TRAIN`, a second independent document for `VERIFY`). Dry-run needs no network and no GPU spend:

```bash
python3 examples/nebius_dry_run_demo.py
python3 examples/nebius_kernel_evolve_demo.py
```

Kernel evolution (`agent/kernel_evolve/`) proposes `kernelbench` candidates with Nemotron 3.5 Super VL on Nebius Token Factory, then submits them through this backend. See `docs/NEBIUS.md`.
