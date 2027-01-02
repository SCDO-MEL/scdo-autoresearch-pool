# SCDO x karpathy/autoresearch — multi-GPU collaborative training and verification pool

Status: public MIT repository. This tree is the actively maintained, open-source multi-GPU and distributed successor to [`karpathy/autoresearch`](https://github.com/karpathy/autoresearch), the original MIT-licensed single-GPU seed. The coordinator and workers in this tree are runnable. `contracts/deployments/shard0-5680.json` records an `AutoresearchBounty` deployment on SCDO Shard0 (chain id 5680). `contracts/deployments/shard0-5680-pool-contribution-registry.json` records the deployed `PoolContributionRegistry` and verified Snapshots `#0` and `#1`. `contracts/deployments/shard0-5680-pool-reward-distributor.json` records the deployed `PoolRewardDistributor` and the verified Campaign 1 `0.002 SCDO` payout test. Off-chain coordinator settlement is still operator-driven; treat the recorded owner/resolver key as a single trust root. The pool join path, contribution ledger, snapshot CLI, pro-rata payout contract, and simulated settlement report are described in [`docs/GPU_SHARING.md`](docs/GPU_SHARING.md). Live public coordinator: `https://scdo.com.au/autoresearch-pool/`.

## 1. Goal

Turn idle consumer GPUs (e.g. the home ASUS RTX 3060, later community GPUs) into a pool that runs
`karpathy/autoresearch` experiments in parallel, with results attested and rewarded on
**SCDO Shard0 (EVM, Chain ID 5680)**. The independent TRAIN/VERIFY path keeps each classic
autoresearch experiment as a single-GPU run (edit `train.py` -> train -> read `val_bpb`), so that
path has no cross-node gradient traffic.

This is a separate layer around upstream. Upstream stays unmodified on disk; the worker copies the
pinned checkout per job and patches the copy in memory.

A second training mode, DiLoCo, lets several 8–12 GB miners share one causal
LM by exchanging compressed pseudo-gradients over HTTPS. Campaign 8
(`scdo-diloco-gpt-mini-tuned`) completed 15 chained 4-GPU rounds on
`diloco-gpt-mini-v1`. See
[`docs/DILOCO_TRAINING.md`](docs/DILOCO_TRAINING.md).

## 2. What upstream actually does (verified against the repo, 2026-12-17)

| Item | Upstream reality |
|---|---|
| CLI flags | `train.py` has **none** (no argparse). Run as `uv run train.py`. Hyperparameters are constants edited in the file. |
| Time budget | `TIME_BUDGET = 300` in `prepare.py` (fixed, "do not modify"). Loop ends with `if step > 10 and total_training_time >= TIME_BUDGET: break`; the first 10 steps (compile warmup) are excluded from the clock. |
| Schedule | `progress = min(total_training_time / TIME_BUDGET, 1.0)` drives LR and weight-decay schedules. |
| Seed | Hard-coded `torch.manual_seed(42)` / `torch.cuda.manual_seed(42)`. |
| Output | Final summary block; `program.md` says to extract with `grep "^val_bpb:" run.log`. Example line: `val_bpb:          0.997900`, plus `num_steps:        953`. |
| Env | Script sets `PYTORCH_ALLOC_CONF=expandable_segments:True` and `HF_HUB_DISABLE_PROGRESS_BARS=1` itself. |
| Kernels | Loads FlashAttention-3 via the `kernels` hub at import (`kernels-community/flash-attn3` on non-Hopper GPUs such as RTX 3060) — needs network **unless pre-cached**. |
| Data | `~/.cache/autoresearch/` (shards from `karpathy/climbmix-400b-shuffle`, val shard pinned to `shard_06542`, tokenizer). |

## 3. Components

```
  proposer / agent                   SCDO Shard0 (5680)
       | POST /jobs                  AutoresearchBounty.sol
       v                                   ^  receipts / hashes
 +----------------+   lease (TRAIN/VERIFY)  |
 |  Coordinator   | <----------------------+---- Workers (Docker + GPU sandbox)
 | stdlib HTTP +  | ----------------------->     ASUS RTX 3060, later community GPUs
 | SQLite         |   receipts (val_bpb, steps, hashes)
 +----------------+
```

### 3.1 Coordinator (`coordinator/app.py`)
Zero-dependency Python (`http.server` + `sqlite3`).

| Endpoint | Purpose |
|---|---|
| `POST /api/v1/campaigns` | name, `fixed_steps`, `seed` (default 42), `dataset_hash`, optional `baseline_val_bpb`, `audit_rate` (default 0.10), `eps` (default 0.002). Admin token required when auth is enabled. |
| `POST /api/v1/jobs` | queue a TRAIN job: `campaign_id`, candidate `diff` against `train.py` ("" = baseline). Admin token required when auth is enabled. |
| `POST /api/v1/auth/challenge` | Wallet enrollment challenge: `payout_address`, `worker_id`, `operator`. Returns a 5-minute EIP-191 signing message for chain id 5680. |
| `POST /api/v1/auth/enroll` | Verifies `personal_sign`, consumes the challenge, and returns a worker token once. SQLite stores only the SHA-256 digest. |
| `POST /api/v1/admin/tokens/revoke` | Admin token required. Revokes enrolled and wallet tokens by `worker_id`, `payout_address`, and/or `token_sha256`. |
| `PUT /api/v1/inference/devices/{device_id}` | Worker token. Registers a GPU after EIP-191 consent over the canonical availability-policy hash. |
| `POST /api/v1/inference/heartbeat` | Worker token. Updates inference device state and telemetry. |
| `POST /api/v1/inference/jobs` | Admin token. Enqueues a whitelisted OpenAI-style inference job. |
| `POST /api/v1/inference/lease` | Worker token. Pulls the next matching inference job (NAT-friendly). |
| `POST /api/v1/inference/complete` | Worker token. Completes, fails, or aborts a leased inference job and credits tokens. |
| `GET /api/v1/inference/account` | Worker token. Live inference credit balance. |
| `POST /api/v1/inference/disable` | Worker token. Kill switch: revoke tokens, offline devices, re-queue leases. |
| `POST /api/v1/workers/register` | GPU owner joins the pool: `worker_id`, `operator`, `gpu_name`, optional `vram_gb`, `tracks`, public `payout_address`. Worker token binds identity when auth is enabled. Wallet-enrolled tokens also bind `payout_address`. |
| `POST /api/v1/workers/lease` | worker pulls next job; VERIFY jobs are served first. Worker token binds `worker_id` / `operator` when auth is enabled. |
| `POST /api/v1/jobs/{job_id}/result` | worker posts its receipt; only the lease holder may post |
| `GET /api/v1/pool` | registered GPUs and contribution totals |
| `GET /api/v1/leaderboard/{campaign_id}` | verified results first, then by lowest `val_bpb` |
| `GET /api/v1/contributions/{campaign_id}` | step-credit ledger for TRAIN/VERIFY work |
| `GET /api/v1/settlement/{campaign_id}` | simulated SCDO settlement intents (`broadcast: false`) |
| `GET /api/v1/verifications/pending` | open VERIFY jobs. Admin token required when auth is enabled. |
| `POST /api/v1/admin/diloco/rounds` | create a DiLoCo round. Admin token required. Public nginx returns 404 for `/api/v1/admin/`. |
| `POST /api/v1/admin/diloco/rounds/{id}/aggregate` | outer Nesterov aggregation and verified DiLoCo credits. Admin token required. |
| `GET /dashboard` | read-only HTML dashboard for public pool status |
| `GET /` | same dashboard on loopback / direct coordinator use |
| `GET /api/v1/diloco/status` | active/recent DiLoCo rounds, val_loss progression, total DiLoCo credits |
| `GET /api/v1/diloco/rounds/{id}` | round config, shards, delta receipts, checkpoint metadata |
| `POST /api/v1/diloco/rounds/{id}/join` | worker joins and receives a deterministic shard. Worker token binds identity. |
| `POST /api/v1/diloco/rounds/{id}/delta` | worker submits a compressed pseudo-gradient. Worker token binds identity. |
| `GET /api/v1/diloco/rounds/{id}/checkpoint.bin` | public compressed float16 checkpoint for `diloco-gpt-mini-v1`. |
| `POST /api/v1/diloco/rounds/{id}/delta.bin` | worker submits a binary GPT mini pseudo-gradient. Worker token binds identity. |

Leases expire (default 1 h) and are re-queued.

### 3.2 Fixed-step sandbox worker (`worker/`)
`run_fixed_step.py` rewrites three anchors of the (diffed) `train.py` **in memory**:

1. `progress = min(total_training_time / TIME_BUDGET, 1.0)` -> `progress = min(step / max(FIXED_STEPS - 1, 1), 1.0)`
2. `if step > 10 and total_training_time >= TIME_BUDGET:` -> `if step >= FIXED_STEPS:`
3. seeds 42 -> `SEED`

If a candidate diff changed the loop so an anchor is missing, the run **fails** rather than silently
falling back to the 5-minute wall clock. It parses `^val_bpb:` and `^num_steps:`, checks
`num_steps == FIXED_STEPS`, and prints `SCDO_RECEIPT: {json}` with `val_bpb`, `steps_completed`,
`diff_sha256`, `metrics_sha256`, `gpu_name`.

`worker.py` leases a job, copies the pinned repo to a temp dir, applies the diff with `patch`, and runs:

```
docker run --rm --gpus device=0 --network=none --read-only \
  --tmpfs /tmp:rw,exec,size=8g --memory 24g --memory-swap 24g --pids-limit 4096 --shm-size 1g \
  --cap-drop=ALL --security-opt no-new-privileges \
  -v <job repo>:/workspace:ro \
  -v <dataset cache>:/root/.cache/autoresearch:ro \
  -v run_fixed_step.py:/opt/scdo/run_fixed_step.py:ro \
  -e FIXED_STEPS=... -e SEED=... -e HF_HUB_OFFLINE=1 \
  scdo-autoresearch-worker:v1 python /opt/scdo/run_fixed_step.py
```

with a wall-clock timeout (default 3600 s, because fixed-step runs on slow cards take longer than
upstream's ~5 min). `WORKER_DRY_RUN=1` runs the runner locally without Docker/GPU for tests.

### 3.3 Optimistic verification + random audit
* Every TRAIN result starts as PENDING.
* If it **beats current SOTA** (best VERIFIED `val_bpb`, or the campaign baseline before anything is verified)
  **or** a random draw < `audit_rate` (default 10 %), the coordinator enqueues a **VERIFY** job carrying the
  exact same `diff`, `diff_sha256`, `fixed_steps`, `seed` and `dataset_hash`.
* The VERIFY job is never leased to the original `worker_id` nor to a worker with the same `operator` tag.
* `|verify_val_bpb - claimed_val_bpb| <= eps` -> VERIFIED, otherwise MISMATCH.
* Results that are neither SOTA nor audited become ACCEPTED (recorded, but not eligible for reward until verified).
* Receipt checks: `diff_sha256` must match the job and `steps_completed` must equal `fixed_steps`, else INVALID.

### 3.4 Settlement on SCDO Shard0 (`contracts/AutoresearchBounty.sol`)
Native SCDO, no imports, compiles with solc 0.8.28. Constructor reverts unless `block.chainid == 5680`.

1. Campaign creator calls `createCampaign(baselineHash, targetValBpbScaled, fixedSteps, workerStake, challengeWindow)` with the reward as `msg.value`.
2. Worker calls `submitResult(campaignId, valBpbScaled, diffHash, receiptHash)` with `workerStake` (val_bpb scaled by 1e6).
3. During `challengeWindow` anyone else may call `challengeResult(submissionId, verifyReceiptHash)` with the same stake.
4. The resolver (v1: authorised verifier/oracle) calls `resolveChallenge(submissionId, valid)`. Invalid -> worker stake slashed and paid to the challenger with its own stake. Valid -> challenger stake goes to the reward pool.
5. `claimReward(submissionId)` pays the best verified submission that meets the target after the window passed unchallenged or the challenge was resolved valid. Non-winning verified workers recover stake via `reclaimStake`. Payouts use pull `withdraw()`.

Off-chain coordinator decisions (VERIFIED / MISMATCH) are what the resolver signs on-chain in v1.

The bounty pays research quality. GPU owners also earn **contribution credits** (one credit per completed `fixed_step`) for valid TRAIN and VERIFY work, including jobs that do not win. A `MISMATCH` voids the trainer credits for that job. `GET /api/v1/settlement/{id}` emits a simulated accounting report and never broadcasts a transaction. See `docs/GPU_SHARING.md`.

## 4. Fairness for heterogeneous consumer GPUs
* **Fixed step budget, not wall clock.** Every GPU trains exactly `FIXED_STEPS` optimizer steps on the same data order, so a slow RTX 3060 and an H100 are scored on the same amount of training.
* **Step-based LR schedule.** Upstream's schedule follows elapsed time; left as-is, a slow GPU would spend its schedule differently. The patch makes progress a function of step.
* **Same seed and dataset hash** per campaign; receipts carry `gpu_name` for audit.
* **Batch size caveat:** `TOTAL_BATCH_SIZE = 2**19` tokens per step, with `DEVICE_BATCH_SIZE = 128`. A 12 GB RTX 3060 will likely OOM at 128; lowering `DEVICE_BATCH_SIZE` keeps tokens/step constant (gradient accumulation absorbs it) but must divide evenly. Whether bf16 FA3 kernels run on sm_86 must be confirmed in the first real smoke run.
* **Cross-GPU nondeterminism:** bf16 kernels are not bit-exact across architectures, hence `eps` tolerance (default 0.002, to be calibrated from real re-runs). Prefer verifying on the same GPU class when available.
* **Reward by verified quality, not speed:** slow GPUs are not penalised for taking longer; the timeout only bounds runaway jobs.

## 5. Known v1 limits
* Coordinator TLS is not terminated in-process. Bind to loopback for local work; remote workers should use a tunnel or the HTTPS ingress in [`docs/WORKER_INGRESS.md`](docs/WORKER_INGRESS.md) plus `COORD_ADMIN_TOKEN` / `COORD_WORKER_TOKENS`. Wallet users can self-enroll through `/api/v1/auth/challenge` and `/api/v1/auth/enroll`. Never publish port `8788` (or the default `8787`) directly.
* Loopback development can run without tokens. Non-loopback binds refuse to start without authentication.
* Resolver is a single authorised address. The recorded Shard0 deployment uses the same address for owner and resolver.
* `WORKER_NATIVE=1` and host-side kernelbench/openevolve evaluators execute candidate code with worker-user privileges and require explicit opt-in flags.
* Receipts are not signed.
* Anchor-based patching rejects candidates that rewrite the training loop; a later version can inject a budget hook instead.
* Default unit tests still use dry-run simulation of the upstream output format.
* Contribution credits stay on the coordinator ledger. `PoolContributionRegistry` can attest a snapshot hash and optional per-payout credits; it does not hold or pay funds.
* `PoolRewardDistributor` holds a native SCDO campaign pool and pays credited `payout_address` accounts pro-rata after a snapshot is finalized. The verified Shard0 deployment and Campaign 1 payout receipts are in `contracts/deployments/shard0-5680-pool-reward-distributor.json`.
* `GET /api/v1/settlement/{id}` is a local simulation. It does not submit, challenge, or claim on Shard0.
* `tools/record_pool_snapshot.py` is dry-run by default and broadcasts only with `--broadcast` and `--key-file`.
* `tools/prepare_pool_payout.py` prepares `finalizePool` / `claim` calldata and never broadcasts.
