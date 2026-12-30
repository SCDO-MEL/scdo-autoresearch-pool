# Nebius AI Cloud and Token Factory

This repository can send TRAIN and independent VERIFY jobs to **Nebius AI Cloud** Serverless AI, and it can ask **NVIDIA Nemotron 3.5 Super VL** on **Nebius Token Factory** to propose the next GPU kernel. Dry-run is the default: no network, no GPU spend, simulated receipts.

Entrant for the Nebius AI Builder Hackathon: **9Y9 Pty Ltd** (Australia). License: MIT (OSI-approved). See `LICENSE`.

## What changed during the Nebius AI Builder Hackathon (after Dec 18, 2026)

On 2026-12-18 the repository already had the coordinator, workers, tracks, bounty contract, and Nosana dry-run backend. After that date the hackathon work added:

* Nebius AI Cloud Serverless AI job specs for independent `TRAIN` and `VERIFY` (`worker/nebius/`).
* NVIDIA Nemotron 3.5 Super VL on Nebius Token Factory (`agent/kernel_evolve/`).
* A zero-credit judge UI (`examples/nebius_kernel_evolve_ui.py`) and a budget-guarded live harness (`examples/nebius_hackathon_harness.py`).

Dry-run receipts stay `hardware_verified: false`. The demo badge is recomputed from artifact metadata and is either `SIMULATED DRY-RUN` or `LIVE HARDWARE-VERIFIED`.

## Best Use of NVIDIA

| Item | Value |
|---|---|
| Model version | NVIDIA Nemotron 3.5 Super VL, id `nvidia/Nemotron-3.5-Super-VL` |
| Hosting provider | Nebius Token Factory |
| API | Direct `POST https://api.tokenfactory.nebius.com/v1/chat/completions`. No third-party router. |
| Vision | A static benchmark chart image is attached as context. The live 111-round L40S campaign reused one archived chart image across later rounds. |
| Reasoning | `nvidia/Nemotron-3.5-Super-VL` proposes the next Triton kernel from prior champion code, structured L40S benchmark receipts, and compile/runtime failure diagnostics. |
| Decision | A static AST screen rejects process, file, and network helpers. Nebius AI Cloud runs `TRAIN`, then an independent `VERIFY` job with the same seed, steps, and kernel. The coordinator keeps `VERIFIED` and rejects `MISMATCH` / `FAILED`. The model does not score its own speedup. |

## What uses Nebius

| Product | Role |
|---|---|
| Nebius AI Cloud Serverless AI jobs | Run one leased TRAIN job, then a second independent VERIFY job, on NVIDIA GPUs such as L40S |
| Nebius Token Factory | Direct OpenAI-compatible calls to `nvidia/Nemotron-3.5-Super-VL` at `https://api.tokenfactory.nebius.com/v1/` |

Token Factory is called directly. This package does not send inference through a third-party router.

`nvidia/Nemotron-3.5-Super-VL` via Nebius Token Factory proposes Triton kernel mutations from prior champion code, structured L40S benchmark receipts, and compile/runtime failure diagnostics (with a static benchmark chart image attached as context). The next mutation is submitted to TRAIN and independent VERIFY.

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

A dry-run evolution writes `lineage.json` plus SVG/PNG charts under the output directory (a temp dir unless `--output-dir` is set). Each round records candidate source and SHA-256, model id, provider, mutation context, TRAIN/VERIFY receipts, and the coordinator-style verdict (`VERIFIED`, `MISMATCH`, or `FAILED`). The archived live 111-round bundle records chart PNGs for lineage rounds 1 and 2; later live rounds were generated from champion code, structured receipts, and failure diagnostics, with a static chart attached as context.

## Judge demo (zero credits)

```bash
python3 examples/nebius_kernel_evolve_ui.py
```

Open `http://127.0.0.1:8765`. The process generates a deterministic dry-run bundle and serves it with the standard-library HTTP server. No Token Factory call, no Nebius job, no GPU spend.

Load the archived 111-round live NVIDIA L40S campaign (zero credits, no network). Champion is Round 105 at VERIFY geomean 2.6175x:

```bash
python3 examples/nebius_kernel_evolve_ui.py --artifact-dir examples/live-l40s-bundle
```

Or load a bundle produced later by the harness:

```bash
python3 examples/nebius_kernel_evolve_ui.py --artifact-dir ./demo-bundle
```

The page shows, for each round: the Token Factory kernel proposal (model id and provider on the page), the static safety-gate result, the `TRAIN` and `VERIFY` receipts (job id, seed, steps, timings, `hardware_verified`), and the coordinator verdict. When a round records a chart PNG, the page shows that image. The archived 111-round live bundle includes chart PNGs for lineage rounds 1 and 2. A progression chart and lineage table mark kept speedups and rejected candidates.

The provenance badge is derived only from the bundle. `LIVE HARDWARE-VERIFIED` requires mode `live` or `live-smoke`, `network_calls > 0`, `dry_run_receipts_are_simulated` not set, and every receipt `hardware_verified` with a non-simulated timing backend. Anything else, including a dry-run file whose flag was edited to true, stays `SIMULATED DRY-RUN`.

## Budget-guarded harness

Preflight checks that `NEBIUS_API_KEY` is set, `NEBIUS_DRY_RUN=0`, the `nebius` CLI is on `PATH`, and a CLI profile file exists. It does not call the API, does not create a job, and does not print the key or the profile body.

```bash
python3 examples/nebius_hackathon_harness.py --preflight
```

Zero-credit end to end:

```bash
python3 examples/nebius_hackathon_harness.py --dry-run --output-dir ./demo-bundle
python3 examples/nebius_hackathon_harness.py --smoke-test --dry-run --output-dir ./smoke-dry-bundle
```

Live smoke (one multimodal Token Factory call to `nvidia/Nemotron-3.5-Super-VL`, then one minimal `TRAIN` and one independent `VERIFY`):

```bash
export NEBIUS_API_KEY='<your-key>'
export NEBIUS_DRY_RUN=0
python3 examples/nebius_hackathon_harness.py --smoke-test --output-dir ./smoke-bundle
```

Bounded live evolution. Defaults are `--max-rounds 2`, `--max-inference-calls 8`, `--max-cloud-jobs 4`, `--budget-usd 5`, `--job-timeout-seconds 600`. The dollar figure reserves the full timeout at $1.82 per GPU-hour (December 2026 public L40S list ceiling) plus a token reserve at $0.30 / 1M input and $0.90 / 1M output. It is a ceiling, not an invoice. Omit `--live` and the same command stays a dry-run.

```bash
python3 examples/nebius_hackathon_harness.py --live \
  --max-rounds 2 --max-inference-calls 8 --max-cloud-jobs 4 --budget-usd 5 \
  --output-dir ./live-bundle
```

The harness writes `lineage.json`, PNG/SVG charts, `receipts/round-*-train.json`, `receipts/round-*-verify.json`, and `manifest.json`. Export strips bearer tokens, API keys, private endpoints, and any GPU MODE or SOL-ExecBench body. It never sets `hardware_verified` to true. A simulated receipt that claims otherwise is corrected back to false.
