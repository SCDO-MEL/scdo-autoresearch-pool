# Nebius AI Cloud and Token Factory

This repository can send TRAIN and independent VERIFY jobs to **Nebius AI Cloud** Serverless AI, and it can ask **NVIDIA Nemotron 3.5 Super VL** on **Nebius Token Factory** to propose the next GPU kernel. Dry-run is the default: no network, no GPU spend, simulated receipts.

Entrant for the Nebius AI Builder Hackathon: **9Y9 PTY LTD** (Australia). License: MIT.

## What uses Nebius

| Product | Role |
|---|---|
| Nebius AI Cloud Serverless AI jobs | Run one leased TRAIN job, then a second independent VERIFY job, on NVIDIA GPUs such as L40S |
| Nebius Token Factory | Direct OpenAI-compatible calls to `nvidia/Nemotron-3.5-Super-VL` at `https://api.tokenfactory.nebius.com/v1/` |

Token Factory is called directly. This package does not send inference through a third-party router.

Nemotron 3.5 Super VL proposes kernel mutations and reads a rendered latency/correctness chart (PNG) so the vision-language path does real work: it names shapes that stayed slow or failed correctness, then the next mutation is submitted to TRAIN and independent VERIFY.

## Dry-run (default)

```bash
python3 examples/nebius_dry_run_demo.py
python3 examples/nebius_kernel_evolve_demo.py
PYTHONPATH=worker python3 -m nebius demo
```

Dry-run receipts set `dry_run: true`, `hardware_verified: false`, `timing_backend: "dry-run"`, and `result_class: "simulated"`. Do not quote them as GPU measurements.

## Build and validate a job spec

```bash
PYTHONPATH=worker python3 -m nebius build \
  --track kernelbench --kind TRAIN --seed 42 --fixed-steps 1 \
  --dataset-hash kb-ds --diff-file candidate.py --timeout 600 \
  -o train.json
PYTHONPATH=worker python3 -m nebius validate --file train.json
```

Each coordinator job becomes one Nebius spec (`scdo-nebius-job/v1`). VERIFY is a second spec with the same seed, diff hash, step budget, and dataset hash. The VERIFY spec does not name the TRAIN job, so the two can land on different GPU nodes.

Job specs never contain API keys. Secret-looking environment names (`API_KEY`, `PASSWORD`, `PRIVATE_KEY`, …) are rejected.

## Live opt-in

Live GPU dispatch uses the Nebius CLI profile. This package does not read IAM tokens or service-account JSON.

```bash
export NEBIUS_DRY_RUN=0
export NEBIUS_GPU=l40s
export NEBIUS_PROJECT_ID="<project-id>"   # optional; CLI profile default otherwise
export NEBIUS_CLI=nebius
PYTHONPATH=worker python3 -m nebius post --file train.json
PYTHONPATH=worker python3 -m nebius post --file train.json --wait
```

That builds:

```text
nebius ai job create --name … --image … --container-command python \
  --args /opt/scdo/nebius_entry.py --gpu l40s --timeout 1h --async --format json
```

plus repeated `--env KEY=VALUE` flags. `--wait` polls `nebius ai job get` and `nebius ai job logs` for the `SCDO_RECEIPT:` line.

Live Nemotron inference:

```bash
export NEBIUS_API_KEY   # already in the environment; never commit it
python3 examples/nebius_kernel_evolve_demo.py --live-inference
```

`--live` also sets the worker to live GPU jobs and requires `NEBIUS_DRY_RUN=0`. Both live modes print an estimated-spend notice first.

The Token Factory key is read from the environment at call time. It is not written to lineage files.

## Cost notes

Public Nebius list prices move. At the December 2026 public page, L40S on-demand started around $1.55–$1.82 per GPU-hour, and Nemotron 3.5 Super VL on Token Factory was listed at $0.30 / 1M input tokens and $0.90 / 1M output tokens. Confirm current prices and regional GPU availability before a live run. Prefer short timeouts and delete finished jobs.

## Restricted benchmark files

GPU MODE `reference-kernels` and the NVIDIA SOL-ExecBench dataset are not vendored here and are not copied into `worker/nebius/Dockerfile`. Fetch those problem files at runtime from the pinned upstream commits in `campaigns/kernelbench/README.md`.

## Kernel evolution outputs

A dry-run evolution writes `lineage.json` plus per-round SVG/PNG charts under the output directory (a temp dir unless `--output-dir` is set). Each round records candidate source and SHA-256, model id, provider, visual diagnosis, TRAIN/VERIFY receipts, and the coordinator-style verdict (`VERIFIED`, `MISMATCH`, or `FAILED`).
