# scdo-autoresearch-pool

## Nebius AI Builder Hackathon — Judges Start Here

**Live Interactive Judge Dashboard (no sign-in, zero GPU credits):** [https://scdo-kernel-evolution.apps.grok.bot](https://scdo-kernel-evolution.apps.grok.bot)

**Local Zero-Credit Judge UI Replay:**

```bash
python3 examples/nebius_kernel_evolve_ui.py --artifact-dir examples/live-l40s-bundle
```

- **YouTube Live Demo:** [https://youtu.be/rHJg6hsSZbg](https://youtu.be/rHJg6hsSZbg)
- **Devpost Submission:** [https://devpost.com/software/scdo-autoresearch-pool-verified-gpu-kernel-evolution](https://devpost.com/software/scdo-autoresearch-pool-verified-gpu-kernel-evolution)

Verified result: 111 live NVIDIA L40S rounds on Nebius AI Cloud + `nvidia/Nemotron-3.5-Super-VL` via Nebius Token Factory produced a `2.6175x` verified geomean speedup at Round 105 (`+21.66%` vs Round 1 baseline, 97 VERIFIED / 8 UNVERIFIED rejected by `<=15%` independent gate / 6 FAILED, 17 champion states, 208 raw receipts, `$0` paid spend).

§4 disclosure: this repository was created on Dec 17, 2026. The Nebius AI Cloud backend, Token Factory Nemotron agent, 111-round live L40S campaign, 208-receipt audit bundle, local Judge UI, and public web Judge Dashboard were built during the hackathon starting Dec 19, 2026.

Actively maintained, open-source multi-GPU and distributed successor to [`karpathy/autoresearch`](https://github.com/karpathy/autoresearch).

[`karpathy/autoresearch`](https://github.com/karpathy/autoresearch) is the original MIT-licensed single-GPU seed: a 630-line `train.py` released in March 2026. That repository has had no commits since March 26, 2026. Its author joined Anthropic's pre-training team in May 2026. This project continues the same open-research mission and extends it from single-GPU experiments into an open, decentralized multi-GPU collaborative training and verification pool on SCDO.

Live public coordinator: [https://scdo.com.au/autoresearch-pool/](https://scdo.com.au/autoresearch-pool/). Admin routes stay on loopback; public HTTPS is the worker and wallet ingress.

## Single-GPU `karpathy/autoresearch` vs. `scdo-autoresearch-pool`

| | Single-GPU `karpathy/autoresearch` | `scdo-autoresearch-pool` |
|---|---|---|
| Role | Original MIT-licensed single-GPU seed | Actively maintained multi-GPU and distributed successor |
| Compute | One NVIDIA GPU | Heterogeneous consumer GPUs in a shared pool |
| Training | Local 5-minute `train.py` experiments | Independent TRAIN/VERIFY jobs, plus DiLoCo collaborative training over HTTPS |
| Models | Single-GPU nanochat-style GPT | `diloco-char-lm-v1` and `diloco-gpt-mini-v1` (PyTorch CUDA byte-level Transformer) |
| Transport | Local process | HTTPS coordinator; GPT mini uses disk-backed float16 binary blobs |
| Outer defaults | Edited in `train.py` | `diloco-gpt-mini-v1`: `outer_lr=0.3`, `outer_momentum=0.5` |
| Join path | Clone and run locally | SCDO Wallet one-click registration, or `worker/diloco_worker.py --watch --device auto` |
| Verification | Local `val_bpb` | Independent VERIFY, verified contribution credits, Shard0 snapshots |
| Settlement | None | On-chain registry and payout contracts on SCDO Shard0 Mainnet (`chainId = 5680`) |
| Upstream status | No commits since March 26, 2026 | Live coordinator, wallet onboarding, and chained multi-GPU rounds |

## Join the live pool

Public coordinator: `https://scdo.com.au/autoresearch-pool`

`diloco-gpt-mini-v1` needs PyTorch with CUDA. `--device auto` uses CUDA when `torch.cuda.is_available()`, otherwise CPU.

### SCDO Wallet one-click onboarding

SCDO Wallet (`scdowallet` 3.1.73) can mint a worker token without a pre-shared `COORD_WORKER_TOKEN`:

1. `POST /api/v1/wallet/challenge` with the payout address.
2. EIP-191 `personal_sign` the returned message.
3. `POST /api/v1/wallet/register` with the challenge id and signature.

The coordinator stores only the SHA-256 digest of the Bearer token and binds it to `payout_address`. Then start the resilient watch worker:

```bash
export COORD_URL=https://scdo.com.au/autoresearch-pool
export COORD_WORKER_TOKEN='scdo_w_...'          # token returned once by wallet register
export WORKER_PAYOUT_ADDRESS=0xYourPublicScdoAddress

python3 worker/diloco_worker.py --coord-url "$COORD_URL" --watch --device auto \
  --payout-address "$WORKER_PAYOUT_ADDRESS"
```

### Operator-issued worker token

```bash
export COORD_URL=https://scdo.com.au/autoresearch-pool
export COORD_WORKER_TOKEN='<worker-token-from-operator>'
export WORKER_ID=asus-3060
export WORKER_OPERATOR=ying

python3 worker/diloco_worker.py --coord-url "$COORD_URL" --watch --device auto
```

`--watch` polls `GET /api/v1/diloco/status` and trains each new `OPEN` round. Transient network and HTTP timeouts retry the same round (`--max-round-retries`, default `3`). Blob download and upload use a 120s timeout. Completed and failed rounds emit structured `SCDO_DILOCO` JSON lines for wallet sidecars. Protocol details: [`docs/DILOCO_TRAINING.md`](docs/DILOCO_TRAINING.md). Ingress and auth: [`docs/WORKER_INGRESS.md`](docs/WORKER_INGRESS.md).

## Verified live 4-GPU Campaign 8 (`scdo-diloco-gpt-mini-tuned`)

Four heterogeneous consumer GPUs completed 15 chained rounds (`round_index 0..14`) of `diloco-gpt-mini-v1`:

| GPU | VRAM |
|---|---|
| RTX 3060 | 12 GB |
| RTX 4060 | 8 GB |
| RTX 5060 | 8 GB |
| RTX 5060 Ti | 8 GB |

Campaign 8 has two validation-loss series. Keep them separate:

- Coordinator public [`/api/v1/diloco/status`](https://scdo.com.au/autoresearch-pool/api/v1/diloco/status) series (`2.3071` → `0.2560`): mean worker-reported `local_val_loss` from the legacy pre-PR#41 rounds.
- ASUS CUDA exact evaluation (`3.0978` → `0.2399`): independent CUDA evaluation across the Campaign 8 checkpoints.

Campaign 8 issued `2,400` total DiLoCo credits across 15 rounds. Live DiLoCo campaigns together issued `3,680` total verified pool credits.

Public status: [`https://scdo.com.au/autoresearch-pool/api/v1/diloco/status`](https://scdo.com.au/autoresearch-pool/api/v1/diloco/status). Read-only dashboard: [`https://scdo.com.au/autoresearch-pool/dashboard`](https://scdo.com.au/autoresearch-pool/dashboard) (loopback: `GET /dashboard` or `GET /`). Coordinator verification from PR #41 defaults to `shadow` mode. GPT mini workers may opt in to `int8-zlib` deltas with `DILOCO_DELTA_ENCODING=int8-zlib`; the default remains `f16-zlib`.

## On-chain contribution registry (SCDO Shard0 Mainnet, `chainId = 5680`)

| Contract | Address |
|---|---|
| `PoolContributionRegistry` | `0x976f49FC6BEFc4ceEFEF501c8eBBD72C93e1f87B` |
| `AutoresearchBounty` | `0x1DA8052a78d2fA5b7f9c9227267BD58232A54f5a` |
| `PoolRewardDistributor` | `0xeF2c28670C7aD62DdA5f866af0Bd81Ab6dEd3a56` |
| `SCDOComputeEscrow` | `0x5eEAACF0Fe11aB50343dCC5EEAf1C8cF9eD44123` |

Campaign 8 on-chain `PoolContributionRegistry` snapshot #2 is anchored at block `618120`, tx [`0xc0c812702783a806ffd398976ca8d1d61ed614fbdbcec3265bd1b7e23e63a845`](https://scdoscan.io/tx/0xc0c812702783a806ffd398976ca8d1d61ed614fbdbcec3265bd1b7e23e63a845): `2,080` credits across 4 workers. That snapshot was captured before the final 2 rounds completed, so it is lower than the `2,400` credits Campaign 8 issued in total.

**Live Interactive Judge Dashboard (no sign-in, zero GPU credit required):** [https://scdo-kernel-evolution.apps.grok.bot](https://scdo-kernel-evolution.apps.grok.bot)

Judges can explore all 111 live NVIDIA L40S rounds, 208 raw hardware receipts, per-op speedups (`2.6175x` at Round 105), 8 gate rejections / 6 failures, and live browser SHA-256 verification directly in the browser without cloning or spending GPU credits.

- Live screen-recorded English demo: [https://youtu.be/rHJg6hsSZbg](https://youtu.be/rHJg6hsSZbg)
- Devpost submission: [https://devpost.com/software/scdo-autoresearch-pool-verified-gpu-kernel-evolution](https://devpost.com/software/scdo-autoresearch-pool-verified-gpu-kernel-evolution)

Open-source multi-GPU collaborative training and verification pool on SCDO, built on the `karpathy/autoresearch` research loop.

* `ARCHITECTURE.md` — design, upstream facts, verification and settlement flow
* `docs/GPU_SHARING.md` — distributed GPU sharing model: join, lease, verify, contribution credits, simulated SCDO accounting
* `docs/DILOCO_TRAINING.md` — DiLoCo multi-miner collaborative training over HTTPS for 8–12 GB consumer GPUs
* `docs/EVAL_BOUNTY.md` — async verifiable eval-bounty track with 2-of-3 consensus
* `coordinator/app.py` — stdlib HTTP + SQLite coordinator
* `worker/diloco_worker.py` — DiLoCo miner with `--watch --device auto` and wallet sidecar events
* `worker/worker.py`, `worker/run_fixed_step.py`, `worker/Dockerfile` — sandboxed fixed-step worker
* `contracts/AutoresearchBounty.sol` — SCDO Shard0 (Chain ID 5680) bounty/stake contract
* `contracts/PoolContributionRegistry.sol` — Shard0 registry for contribution credit snapshots
* `contracts/PoolRewardDistributor.sol` — pro-rata native SCDO pool payouts against a registry snapshot
* `contracts/deployments/shard0-5680-pool-reward-distributor.json` — verified Shard0 distributor deployment and Campaign 1 payout receipts
* `contracts/SCDOComputeEscrow.sol` — native SCDO escrow for cumulative compute vouchers
* `contracts/deployments/shard0-5680-compute-escrow.json` — Shard0 compute escrow deployment record
* `docs/WORKER_INGRESS.md` — authenticated HTTPS worker ingress; keep the coordinator on loopback
* `tools/record_pool_snapshot.py` — dry-run-by-default snapshot/credits CLI
* `tools/prepare_pool_payout.py` — dry-run-only finalize/claim calldata helper
* `DEPLOY_RUNBOOK.md` — deployment checklist (Melbourne coordinator, ASUS RTX 3060 worker)
* `tests/test_mvp_smoke.py` — local smoke tests
* `TRACKS.md` — multi-track plugins (`autoresearch`, `autoresearch-mlx`, `kernelbench`, `openevolve`)
* `worker/tracks/` — pluggable track adapters
* `tests/test_tracks.py` — multi-track migration, filtering, and E2E tests
* `worker/nosana/` — Nosana GPU worker backend (job definitions, dry-run market, CLI, coordinator bridge)
* `examples/nosana_dry_run_demo.py` — TRAIN → independent VERIFY dry-run (no network, no NOS)
* `examples/nosana_bridge_dry_run_demo.py` — in-process coordinator + bridge dry-run (VERIFIED, MISMATCH, retry, budget cap)
* `docs/NOSANA.md` — Nosana live opt-in, GHCR images, bridge, budget caps, and pending live evidence
* `docs/QUICKSTART.md` — 5-minute loopback coordinator, dry-run launcher, and leaderboard export
* `CHANGELOG.md` — v0.1 through v1.0.0-rc1
* `tests/test_nosana.py` — job-definition schema, dry-run round-trip, track compatibility
* `tests/test_nosana_bridge.py` — coordinator bridge, retries, budget, independence
* `tests/test_nosana_live_entry.py` — live container entry (`SCDO_LIVE=1`) and refusal paths
* `worker/nebius/` — Nebius AI Cloud GPU worker backend (Serverless AI job specs, dry-run cloud, CLI)
* `agent/kernel_evolve/` — Nemotron 3.5 Super VL kernel-evolution agent (Token Factory, dry-run by default)
* `examples/nebius_dry_run_demo.py` — TRAIN → independent VERIFY dry-run (no network, no GPU spend)
* `examples/nebius_kernel_evolve_demo.py` — multi-round evolution dry-run with a VERIFIED keep and a MISMATCH reject
* `docs/NEBIUS.md` — Nebius AI Cloud + Token Factory setup, dry-run vs live opt-in, demo UI, budget harness
* `examples/nebius_kernel_evolve_ui.py` — zero-credit judge demo (round explorer, provenance badge)
* `examples/nebius_hackathon_harness.py` — preflight, smoke test, and capped evolution
* `tests/test_nebius.py` — Nebius job-spec schema, dry-run round-trip, secret rejection
* `tests/test_kernel_evolve.py` — mutation screen, vision payload, lineage, demo
* `tests/test_kernel_evolve_hackathon.py` — demo UI, provenance, budget caps, redaction, export
* `tests/test_kernel_evolve_sentry.py` — optional Sentry tracing, before/after variants, CPU eval
* `docs/SENTRY.md` — Sentry Agent Tracing setup, span hierarchy, and the before/after comparison runner
* `examples/sentry_agent_tracing_compare.py` — dry-run or live-inference before vs after comparison
* `.upstream/` — snapshot of upstream `train.py` / `prepare.py` used to validate the patch anchors

Run coordinator: `python3 coordinator/app.py`
Run tests: `python3 -m unittest discover -s tests -v`
Quickstart: [`docs/QUICKSTART.md`](docs/QUICKSTART.md)
GPU sharing model: [`docs/GPU_SHARING.md`](docs/GPU_SHARING.md)
DiLoCo collaborative training: [`docs/DILOCO_TRAINING.md`](docs/DILOCO_TRAINING.md)
Eval bounty track: [`docs/EVAL_BOUNTY.md`](docs/EVAL_BOUNTY.md)
Wallet compute protocol v2: [`docs/SCDO-WALLET-COMPUTE-PROTOCOL-V2.md`](docs/SCDO-WALLET-COMPUTE-PROTOCOL-V2.md)
Local pool demo: `python3 examples/gpu_pool_demo.py`

## Security and local auth

See `SECURITY.md`, `docs/THREAT_MODEL.md`, `GOVERNANCE.md`, and `CONTRIBUTING.md`.

The coordinator binds to `127.0.0.1:8787` by default. Loopback development may run without tokens. Any other bind, and any reverse-proxied ingress, requires authentication. Remote GPU contributors should use [`docs/WORKER_INGRESS.md`](docs/WORKER_INGRESS.md); never expose port `8788` or `8787` directly.

```bash
export COORD_ADMIN_TOKEN="$(python3 -c 'import secrets; print(secrets.token_hex(32))')"
export COORD_WORKER_TOKENS='{"'"$(python3 -c 'import secrets; print(secrets.token_hex(32))')"'": {"worker_id": "asus-3060", "operator": "ying"}}'
python3 coordinator/app.py
```

Workers send the matching token as `COORD_WORKER_TOKEN`. Admin calls use `Authorization: Bearer $COORD_ADMIN_TOKEN` or `X-API-Key`. Never commit these values.

SCDO Wallet users can self-enroll a GPU over HTTPS without a pre-shared worker token. See the challenge/enroll contract in [`docs/WORKER_INGRESS.md`](docs/WORKER_INGRESS.md). Public ingress: `https://scdo.com.au/autoresearch-pool`.

Host execution stays opt-in:

* `WORKER_NATIVE=1` also needs `WORKER_ALLOW_UNSANDBOXED=1`
* kernelbench / openevolve host evaluators need `WORKER_ALLOW_HOST_EVALUATOR=1`
* `track_config.evaluator` must resolve under `campaigns/` or `tests/fixtures/`

GPU pool demo: `python3 examples/gpu_pool_demo.py`
Nosana dry-run: `python3 examples/nosana_dry_run_demo.py`
Nosana bridge dry-run: `python3 examples/nosana_bridge_dry_run_demo.py`
Nosana one-command launch: `PYTHONPATH=worker python3 -m nosana launch --preset autoresearch`
Leaderboard export: `python3 tools/export_leaderboard.py --db coordinator.sqlite3 --campaign 1 --out-dir ./out`
Nebius dry-run: `python3 examples/nebius_dry_run_demo.py`
Kernel evolution dry-run: `python3 examples/nebius_kernel_evolve_demo.py`
Sentry before/after comparison: `python3 examples/sentry_agent_tracing_compare.py`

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
* `gpu`, plus `meta.system_resources` (`required_vram`, `required_ram`). `shm_size` is omitted unless `track_config.shm_size` is set, because `@nosana/cli` 1.0.133 rejects that field.
* `resources` (Hugging Face dataset when `track_config.hf_repo` is set, otherwise `[]`)
* `expose` only when a metrics port is configured
* `results` regexes that extract `SCDO_RECEIPT`, `SCDO_METRIC`, steps, diff hash, and artifact hash from stdout

`autoresearch-mlx` is built like the other tracks but with `gpu: false`, because MLX is not an NVIDIA grid job. CUDA tracks request a GPU (`required_vram` 12 for classic autoresearch, 8 for kernelbench and openevolve).

A job definition never sets `SCDO_SIMULATE` or `SCDO_LIVE`. The in-container entry exits unless `SCDO_SIMULATE=1` (local dry-run) or `SCDO_LIVE=1` (baked into the worker image) is present, so posting the JSON cannot by itself fabricate a training metric. Dry-run calls the same receipt function in-process and does not shell out. Keys, tokens, and wallet files are not written into the JSON. `NOSANA_WALLET` is a path the CLI receives; this package does not read it.

The coordinator bridge (`PYTHONPATH=worker python3 -m nosana bridge`) leases jobs, runs them dry-run by default, and submits normalized receipts. Live posting still requires `NOSANA_DRY_RUN=0`, `NOSANA_MARKET`, and `NOSANA_WALLET`. See `docs/NOSANA.md`.

Milestone 3 adds versioned presets and a one-command launcher. Dry-run remains the default:

```bash
PYTHONPATH=worker python3 -m nosana presets
PYTHONPATH=worker python3 -m nosana launch --preset autoresearch
PYTHONPATH=worker python3 -m nosana launch --preset kernelbench
PYTHONPATH=worker python3 -m nosana launch --preset openevolve
PYTHONPATH=worker python3 -m nosana launch --local --preset gpu-bench --dry-run
python3 tools/export_leaderboard.py --db coordinator.sqlite3 --campaign 1 --out-dir ./out
```

The five-minute path is in [`docs/QUICKSTART.md`](docs/QUICKSTART.md).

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

Live post (explicit opt-in; the CLI and a funded wallet stay outside this repo). Live dispatch also requires `NOSANA_WALLET`:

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

## Nebius AI Cloud GPU worker backend

The Nebius adapter turns the same leased coordinator job into one Serverless AI job spec (`scdo-nebius-job/v1`) and either evaluates it locally or creates it with `nebius ai job create`. Dry-run is the default (`NEBIUS_DRY_RUN=1`). It does not call the network, does not invoke the Nebius CLI, and does not spend GPU credits.

VERIFY is a second spec with the same seed, diff, step budget, and dataset hash. It does not name the TRAIN job, so Nebius can place it on a different GPU node. Dry-run receipts are deterministic and labelled `hardware_verified: false`, `timing_backend: "dry-run"`. Live kernelbench comparison uses the campaign absolute `eps` (starting value `0.10`).

```bash
python3 examples/nebius_dry_run_demo.py
python3 examples/nebius_dry_run_demo.py --json
PYTHONPATH=worker python3 -m nebius demo
PYTHONPATH=worker python3 -m nebius build \
  --track kernelbench --kind TRAIN --seed 42 --fixed-steps 1 \
  --dataset-hash kb-ds --diff-file candidate.py -o train.json
PYTHONPATH=worker python3 -m nebius validate --file train.json
```

Live post (explicit opt-in; CLI auth stays in the Nebius profile, not in this repo):

```bash
export NEBIUS_DRY_RUN=0
export NEBIUS_GPU=l40s
PYTHONPATH=worker python3 -m nebius post --file train.json
```

See `docs/NEBIUS.md` for Token Factory, cost notes, and the restricted-dataset rule.

## Nemotron 3.5 Super VL kernel evolution

`agent/kernel_evolve/` runs a closed loop: `nvidia/Nemotron-3.5-Super-VL` via Nebius Token Factory proposes Triton kernel mutations from prior champion code, structured L40S benchmark receipts, and compile/runtime failure diagnostics (with a static benchmark chart image attached as context). The candidate goes through Nebius TRAIN plus independent VERIFY. `MISMATCH` and `FAILED` candidates are rejected. Lineage logs record candidate source, model id `nvidia/Nemotron-3.5-Super-VL`, provider Nebius Token Factory, receipts, and verdict.

Dry-run uses a deterministic offline stub and the Nebius mock worker. Live inference reads `NEBIUS_API_KEY` from the environment only and calls `https://api.tokenfactory.nebius.com/v1/` directly.

```bash
python3 examples/nebius_kernel_evolve_demo.py
python3 examples/nebius_kernel_evolve_demo.py --json
python3 examples/nebius_kernel_evolve_ui.py
python3 examples/nebius_hackathon_harness.py --dry-run --output-dir ./demo-bundle
```

## Significant Updates Since Dec 19, 2026 (Nebius AI Builder Hackathon)

**Live Interactive Judge Dashboard (no sign-in, zero GPU credit required):** [https://scdo-kernel-evolution.apps.grok.bot](https://scdo-kernel-evolution.apps.grok.bot) — judges can explore all 111 live NVIDIA L40S rounds, 208 raw hardware receipts, per-op speedups (`2.6175x` at Round 105), 8 gate rejections / 6 failures, and live browser SHA-256 verification directly in the browser without cloning or spending GPU credits. Live screen-recorded English demo: [https://youtu.be/rHJg6hsSZbg](https://youtu.be/rHJg6hsSZbg). Devpost submission: [https://devpost.com/software/scdo-autoresearch-pool-verified-gpu-kernel-evolution](https://devpost.com/software/scdo-autoresearch-pool-verified-gpu-kernel-evolution).

This repository existed before the Nebius AI Builder Hackathon submission period. The MIT-licensed coordinator, workers, tracks, bounty contract, kernelbench evaluators, and Nosana dry-run backend were already on `main`. After 2026-12-19 the project added the work in this section for the hackathon entry by **9Y9 Pty Ltd** (Australia), still under the MIT License.

Significant updates:

* New `worker/nebius/` backend that compiles leased TRAIN and independent VERIFY jobs into Nebius AI Cloud Serverless AI specs, with dry-run as the default and an opt-in `nebius ai job create` live hook.
* New `agent/kernel_evolve/` agent that uses `nvidia/Nemotron-3.5-Super-VL` on Nebius Token Factory (direct API, no third-party router) to propose Triton kernel mutations from prior champion code, structured L40S benchmark receipts, and compile/runtime failure diagnostics (with a static benchmark chart image attached as context).
* Independent VERIFY still decides `VERIFIED` / `MISMATCH` / `FAILED`; dry-run demos show a kept improvement and a rejected mismatch without network calls.
* Documentation for Nebius products, dry-run vs live opt-in, and the existing-project changelog.
* Judge demo UI and a budget-guarded harness (commands below).

The hackathon Nebius path was added on top of the pre-existing pool scaffold (coordinator, tracks, Nosana backend, kernelbench evaluators, and contracts). Later pool releases after PR #29 also extended `coordinator/app.py` for DiLoCo training, wallet enrollment, the read-only dashboard, and the eval-bounty track. GPU MODE `reference-kernels` and the NVIDIA SOL-ExecBench dataset remain unvendored.

## What changed during the Nebius AI Builder Hackathon (after Dec 18, 2026)

Competing entity: **9Y9 Pty Ltd** (Australia). License: **MIT**, an OSI-approved open source license (`LICENSE`).

On 2026-12-18 this repository already contained the coordinator, workers, multi-track plugins, bounty contract, and Nosana dry-run backend. The hackathon delta after that date is the Nebius path:

* `worker/nebius/` submits one Nebius AI Cloud Serverless AI job for `TRAIN` and a second, independent job for `VERIFY`.
* `agent/kernel_evolve/` calls **Nebius Token Factory** directly at `https://api.tokenfactory.nebius.com/v1/` (no third-party router). The model id is `nvidia/Nemotron-3.5-Super-VL`.
* A local demo UI and a capped harness so a judge can inspect a run without spending credits, and so a live run cannot loop past a small budget.

### Best Use of NVIDIA

| Item | Value |
|---|---|
| Model | NVIDIA Nemotron 3.5 Super VL (`nvidia/Nemotron-3.5-Super-VL`) |
| Hosting provider | Nebius Token Factory |
| What the model does | Proposes the next Triton kernel from prior champion code, structured L40S benchmark receipts, and compile/runtime failure diagnostics, with a static benchmark chart image attached as context |
| What the model does not do | It does not declare the speedup. Nebius AI Cloud `TRAIN` and an independent `VERIFY` job do, and the coordinator keeps only `VERIFIED` |

### Zero-credit demo

**Live Interactive Judge Dashboard (no sign-in, zero GPU credit required):** [https://scdo-kernel-evolution.apps.grok.bot](https://scdo-kernel-evolution.apps.grok.bot) — judges can explore all 111 live NVIDIA L40S rounds, 208 raw hardware receipts, per-op speedups (`2.6175x` at Round 105), 8 gate rejections / 6 failures, and live browser SHA-256 verification directly in the browser without cloning or spending GPU credits. Live screen-recorded English demo: [https://youtu.be/rHJg6hsSZbg](https://youtu.be/rHJg6hsSZbg).

View the archived **LIVE HARDWARE-VERIFIED** 111-round NVIDIA L40S bundle (zero credits required). The campaign ran 111 live rounds (97 VERIFIED, 8 UNVERIFIED, 6 FAILED). Champion is Round 105: independent VERIFY geomean **2.6175x** (`aijob-e00k09yf8xamrf5dg9`), TRAIN geomean 2.5496x (`aijob-e00vtm7saj6ttw808m`), 6/6 correct (`max_abs_diff = 1.907e-06`), +21.66% over the Round 1 baseline of 2.1514x. Details are in [`examples/live-l40s-bundle/README.md`](examples/live-l40s-bundle/README.md).

```bash
python3 examples/nebius_kernel_evolve_ui.py --artifact-dir examples/live-l40s-bundle
# open http://127.0.0.1:8765  (badge: LIVE HARDWARE-VERIFIED, best_speedup 2.6175)
```

Or run the default simulated dry-run contrast:

```bash
python3 examples/nebius_kernel_evolve_ui.py
# open http://127.0.0.1:8765  (badge: SIMULATED DRY-RUN)
python3 examples/nebius_hackathon_harness.py --preflight
python3 examples/nebius_hackathon_harness.py --dry-run --output-dir ./demo-bundle
python3 examples/nebius_hackathon_harness.py --smoke-test --dry-run --output-dir ./smoke-dry-bundle
python3 examples/nebius_kernel_evolve_ui.py --artifact-dir ./demo-bundle
```

The page badge is either `SIMULATED DRY-RUN` or `LIVE HARDWARE-VERIFIED`, recomputed from `hardware_verified`, `network_calls`, `mode`, and the receipt timing fields. A dry-run bundle cannot be relabelled as hardware by editing one flag.

### Live harness

`--smoke-test` without `--dry-run` makes one Token Factory call and one `TRAIN`/`VERIFY` pair. A full evolution stays dry-run unless `--live` is set. Defaults are 2 rounds, 8 inference calls, 4 cloud jobs, and a $5 estimated ceiling (job timeout reserved at the public L40S list rate of $1.82/GPU-hour).

```bash
export NEBIUS_API_KEY='<your-key>'    # never commit this
export NEBIUS_DRY_RUN=0
python3 examples/nebius_hackathon_harness.py --preflight
python3 examples/nebius_hackathon_harness.py --smoke-test --output-dir ./smoke-bundle
python3 examples/nebius_hackathon_harness.py --live \
  --max-rounds 2 --max-inference-calls 8 --max-cloud-jobs 4 --budget-usd 5 \
  --output-dir ./live-bundle
python3 examples/nebius_kernel_evolve_ui.py --artifact-dir ./live-bundle
```

Exported bundles contain `lineage.json`, chart PNGs, and sanitized receipts. Tokens, private endpoints, GPU MODE files, and SOL-ExecBench files are omitted. See `docs/NEBIUS.md`.
