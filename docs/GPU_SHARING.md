# Distributed GPU sharing on SCDO

This document is the operating model for `scdo-autoresearch-pool`: who
contributes GPUs, how jobs move across machines, how heterogeneous cards are
compared, how results are checked, and how SCDO accounting fits.

The coordinator, sandboxed workers, fixed-step budget, optimistic VERIFY, and
`AutoresearchBounty` contract already existed. This page ties them into one
pool and describes the join, contribution, snapshot, and pro-rata SCDO
settlement path.

## 1. Roles

| Role | What they do |
|---|---|
| Campaign operator | Creates a campaign (`fixed_steps`, seed, dataset hash, `eps`, `audit_rate`) and queues candidate jobs. |
| GPU owner | Registers a machine, leases TRAIN or VERIFY jobs, runs untrusted candidate code in the worker sandbox, posts a receipt. |
| Independent verifier | A different `worker_id` **and** a different `operator` that re-runs the same job. |
| Resolver | v1: the authorised address on `AutoresearchBounty`. Off-chain coordinator verdicts are what the resolver is expected to honour. Live settlement is operator-driven. |
| Proposer / agent | Submits a candidate diff or kernel. Does not score its own run. |

A GPU owner joins by running `worker/worker.py` against the coordinator. On
startup the worker registers capacity, then leases work:

```bash
export COORD_URL=http://127.0.0.1:8787
export WORKER_ID=asus-3060
export WORKER_OPERATOR=ying
export WORKER_TRACKS=autoresearch,kernelbench,openevolve
export WORKER_GPU_NAME='NVIDIA GeForce RTX 3060'
export WORKER_VRAM_GB=12
export WORKER_PAYOUT_ADDRESS=0xYourScdoAddress   # public address only; never a private key
export AUTORESEARCH_REPO=/path/to/karpathy/autoresearch
# Docker sandbox is the default. Host execution stays opt-in.
python3 worker/worker.py
```

Registration is `POST /api/v1/workers/register`. When coordinator auth is on,
the worker token binds `worker_id` and `operator`; a client cannot register as
someone else. `GET /api/v1/pool` lists members, advertised GPUs, and credits.

Nosana and Nebius backends are other ways to place the same leased job onto a
remote GPU. They do not change the pool rules.

## 2. How jobs are leased across machines

```
  proposer                 GPU owners                         SCDO Shard0
     | POST /jobs               | register / lease / receipt         ^
     v                          v                                    |
 +----------------+   TRAIN / VERIFY jobs                    AutoresearchBounty
 |  Coordinator   | ------------------------------------->   (live path is
 |  HTTP + SQLite | <-------------------------------------    operator-driven)
 +----------------+   contribution ledger + simulated settlement
```

1. The operator queues a TRAIN job with the candidate `diff`, campaign
   `fixed_steps`, `seed`, and `dataset_hash`.
2. Any registered worker whose `WORKER_TRACKS` include the campaign track may
   lease it. VERIFY jobs are offered first.
3. A lease expires (default 1 h) and the job is re-queued.
4. Only the lease holder may post the receipt.
5. The coordinator never leases a VERIFY job to the original trainer or to
   another worker with the same `operator` tag.

That is the sharing rule: idle consumer GPUs pull independent single-GPU
experiments. There is no cross-node gradient traffic.

## 3. Comparing heterogeneous GPUs

Wall-clock time is the wrong score. An RTX 3060 and an H100 must be judged on
the same amount of training.

* Every job runs exactly `fixed_steps` optimizer steps.
* Classic autoresearch keeps `TOTAL_BATCH_SIZE = 2**19` tokens per step.
  Gradient accumulation absorbs a smaller `DEVICE_BATCH_SIZE` on a 12 GB card.
* The learning-rate schedule is a function of step, not elapsed time.
* Campaigns pin `seed` and `dataset_hash`. Receipts must match `diff_sha256`
  and `steps_completed == fixed_steps`, otherwise the result is `INVALID`.
* Cross-GPU bf16 noise is absorbed by campaign `eps` (default `0.002` for
  `val_bpb`). Prefer verifying on the same GPU class when one is free.
* Slow cards are not penalised for taking longer. The timeout only bounds
  runaway jobs.

Contribution credits use the same unit: **one credit per completed step**. A
VERIFY job costs the same step budget as the TRAIN it checks, so verifiers are
paid in credits too.

## 4. Verification against cheating

Every TRAIN receipt starts as `PENDING`.

* If it beats current verified SOTA, hits the campaign target, or a random
  draw is below `audit_rate` (default 10%), the coordinator enqueues VERIFY
  with the identical diff, seed, steps, and dataset hash.
* `|verify_metric - claimed_metric| <= eps` → `VERIFIED`. Otherwise `MISMATCH`.
* Results that were neither SOTA nor audited become `ACCEPTED`: recorded, but
  not eligible for the research bounty until verified.
* Same-worker and same-operator VERIFY leases are refused.
* Untrusted experiment code stays in the Docker sandbox (`--network=none`,
  read-only root, dropped capabilities). `WORKER_NATIVE=1` and host
  evaluators still require explicit opt-in flags.

Credit effects:

| Outcome | Trainer credits | Verifier credits |
|---|---|---|
| `ACCEPTED` TRAIN | credited | — |
| TRAIN waiting on VERIFY | pending | — |
| `VERIFIED` | credited | credited for the VERIFY run |
| `MISMATCH` | voided | credited if the VERIFY receipt itself was valid |
| `INVALID` TRAIN or failed job | none | none |

`GET /api/v1/contributions/{campaign_id}` returns the ledger. Each entry and
each `summary.workers[]` row includes the worker's public `payout_address`
when one was registered.

## 5. SCDO settlement and contribution accounting

Two layers share the same coordinator verdicts.

**Research bounty (on-chain, already deployed).**
`AutoresearchBounty` on SCDO Shard0 (chain id 5680) at
`0x1DA8052a78d2fA5b7f9c9227267BD58232A54f5a` pays the best verified
submission that meets the optional `val_bpb` target. Workers stake native
SCDO. Challenges can slash a fake score. The resolver attests. This
repository's local demo does **not** call that contract.

**Compute contribution (off-chain ledger, attested on-chain).**
GPU owners earn step credits for valid TRAIN and VERIFY work, including jobs
that do not win the bounty. Credits are comparable across GPU classes because
the budget is steps, not seconds. A `MISMATCH` voids the trainer's credits
for that job. Payout addresses recorded at registration are public `0x`
accounts used as accounting labels.

`PoolContributionRegistry` on SCDO Shard0 (chain id 5680) records those
credit snapshots. It holds no funds and has no payable functions.
Deployment metadata lives in
`contracts/deployments/shard0-5680-pool-contribution-registry.json`.

`PoolRewardDistributor` is the matching payout contract. It holds native
SCDO, binds a funded campaign pool to one registry snapshot, and lets each
credited payout address pull `(totalReward * workerCredits) / totalCredits`.
Deployment metadata and the verified Campaign 1 payout receipts live in
`contracts/deployments/shard0-5680-pool-reward-distributor.json`. This
repository still does not sign or broadcast a transaction.

| Field | Value |
|---|---|
| Registry | `0x976f49FC6BEFc4ceEFEF501c8eBBD72C93e1f87B` |
| Distributor | `0xeF2c28670C7aD62DdA5f866af0Bd81Ab6dEd3a56` |
| Owner and resolver | `0x302A51F26b9844fF8053AEC4Eff9bA219e7F0ee3` |
| Registry deploy tx | `0xe6603dccda5d3beac7b433a174760b0dc435553cef04e4913844cdeb69aad074` (block `595194`, 2026-12-25) |
| Distributor deploy tx | `0x77d6061b76ef4ec1209a3d5c793cee92987aaa79e906b07c239a49fab3ea16cc` (block `605564`, 2026-12-26) |
| RPC | `https://scdo.com.au/rpc/0` |

Verified Snapshot `#0`:

| Field | Value |
|---|---|
| `snapshotId` | `0` |
| `campaignId` | `1` |
| `ledgerHash` | `0x1412dfc3b227defb7825049422bc32d68846586863e5f5502399b5fb6499b9bf` |
| `totalCredits` | `50` |
| `workerCount` | `1` |
| Tx | `0xa0027c64aa75fb579b4b70af5eae385b0ceec72df367cc46113b1781377583e2` (block `600542`, 2026-12-25) |

Verified Snapshot `#1` (Campaign 1 payout basis):

| Field | Value |
|---|---|
| `snapshotId` | `1` |
| `campaignId` | `1` |
| `ledgerHash` | `0xdf7d517562b8ee6fa6609ced19f4c43b5baa8c63b54923d263ed94f63a13f714` |
| `totalCredits` | `100` |
| `workerCount` | `2` |
| Tx | `0x4605fca33596348aeb6333dce7d52cdcfaf11c5e878a8c5d25670072a4596012` (block `601980`, 2026-12-25) |

Verified Campaign 1 payout test (`0.002 SCDO`):

| Step | Tx | Block |
|---|---|---|
| `createPool(1, 1798350000)` with `0.002 SCDO` | `0x5bf747b6ef7460f20a7877323bd4d4fc4b7fae3cb26e331cd4be274f74400f12` | `606166` |
| `finalizePool(1, 1, [w1, w2], [50, 50])` | `0x154ada055a6eb19fb6da4cdd44a11d2a28161ae9087ff56bc037eeb69f3e0808` | `606172` |
| Worker 1 `scdo-asus-rtx3060` `claim(1)` `0.001 SCDO` | `0xd63f89e3c2743fcf91b3add708b7ceb9d56fe72399411ebbe47c16232dca1abd` | `606173` |
| Worker 2 `scdo-msi-rtx5060` `claim(1)` `0.001 SCDO` | `0x860028402195dca5f0369a5b02a49acb1c11e162fd7ca4ba9ec8cdea82741395` | `606176` |

Worker 1 payout address is `0x302A51F26b9844fF8053AEC4Eff9bA219e7F0ee3`.
Worker 2 payout address is `0xEa61B55F25Dc862D4CcB985BB4b9147A0202E7b1`.
After both claims the distributor balance is `0 SCDO`, pool `remaining` is
`0`, and both `claimed` flags are true.

`GET /api/v1/settlement/{campaign_id}` builds a **simulated** settlement
snapshot:

* `mode: "simulated"`, `broadcast: false`, `network_calls: 0`
* `submitResult` / `verifySubmission` / `challengeResult` / `claimReward`
  intents shaped like `AutoresearchBounty` (`val_bpb` scaled by 1e6, hashes
  as `0x` + sha256)
* per-worker `creditContribution` rows

Nothing in that endpoint signs a transaction, loads a key, or talks to an
RPC. Live funding, stake, challenge, and claim stay on the existing deploy
runbook and remain operator-driven.

### Recording a contribution snapshot

`tools/record_pool_snapshot.py` turns a contribution ledger into
`recordSnapshot` calldata, and optionally `recordCredits` calldata. Dry-run
is the default: the CLI prints the canonical SHA-256 `ledgerHash`, totals,
and calldata, and does not sign or send a transaction.

Canonical `ledgerHash`:

1. Load `GET /api/v1/contributions/{campaign_id}` or a local ledger JSON with
   the same shape (`campaign_id`, `entries`, `summary`).
2. Keep the stable entry fields (`id`, `campaign_id`, `job_id`,
   `submission_id`, `worker_id`, `operator`, `kind`, `steps`,
   `credit_units`, `status`, `reason`). Drop `created_at`.
3. Sort entries and workers, emit JSON with sorted keys and no extra
   whitespace, then SHA-256 the UTF-8 bytes. Prefix the digest with `0x`.

`totalCredits` is `summary.totals.credited_units`. `workerCount` is the
number of workers with `credited_units > 0`. The CLI refuses to continue
when `totalCredits == 0`.

```bash
# Dry-run from a saved ledger (no key, no RPC write):
python3 tools/record_pool_snapshot.py --campaign-id 1 --ledger ledger.json --json

# Dry-run by fetching the live coordinator ledger:
python3 tools/record_pool_snapshot.py --campaign-id 1 --coord-url http://127.0.0.1:8787

# Also prepare per-payout recordCredits calldata:
python3 tools/record_pool_snapshot.py --campaign-id 1 --ledger ledger.json \
  --record-credits --pool pool.json
```

Broadcast is opt-in and still operator-driven. Pass **both** `--broadcast`
and `--key-file`. The key file is a 32-byte hex private key (optionally
`0x`-prefixed). Ledger, pool, deployment, and key-file paths must stay under
the working directory, this repository, the user home directory, or the
system temp directory. The CLI never prints the key, refuses a chain id other
than 5680, and still refuses `totalCredits == 0`.

```bash
python3 tools/record_pool_snapshot.py --campaign-id 1 --ledger ledger.json \
  --broadcast --key-file /path/to/resolver.key --rpc https://scdo.com.au/rpc/0
```

Do not commit key files. Snapshots `#0` and `#1` above are already on
chain; later snapshots should be dry-run and reviewed before any broadcast.

### End-to-end: GPU compute to pro-rata SCDO claim

```
  GPU TRAIN/VERIFY  ->  coordinator VERIFY policy  ->  credit ledger
        ->  PoolContributionRegistry.recordSnapshot
        ->  PoolRewardDistributor.createPool / finalizePool
        ->  worker claim() pulls native SCDO
```

1. A GPU owner registers with optional public `payout_address` and runs
   leased TRAIN/VERIFY jobs. Credits are one unit per completed step.
2. Independent VERIFY marks honest work `VERIFIED` / `ACCEPTED` and voids
   `MISMATCH` trainer credits.
3. `GET /api/v1/contributions/{campaign_id}` is the verified ledger,
   including each worker's `payout_address`.
4. `tools/record_pool_snapshot.py` hashes that ledger and prepares
   `recordSnapshot` (and optional `recordCredits`) calldata. Dry-run is
   the default.
5. After the snapshot is on `PoolContributionRegistry`, the operator funds
   `PoolRewardDistributor.createPool(campaignId, claimDeadline)` with
   native SCDO. `topUpPool` can add funds before finalization.
6. The resolver calls `finalizePool(campaignId, snapshotIndex, workers,
   credits)`. The contract checks the snapshot campaign id, non-zero
   `totalCredits`, `sum(credits) == snapshot.totalCredits`, worker count,
   zero addresses, and duplicates.
7. Each credited payout address calls `claim(campaignId)`. The contract
   marks the claim, then pays with checks-effects-interactions. There is
   no push loop and no double claim.
8. After `claimDeadline`, the funder or owner can `reclaimUnclaimed` to
   sweep unclaimed shares and rounding dust.

`tools/prepare_pool_payout.py` turns a verified ledger into
`finalizePool` / `claim` (and optional `createPool`) calldata. It is
dry-run only: it never signs, never reads a key file, and refuses
`--broadcast`.

```bash
# Dry-run payout calldata from a saved ledger + pool payouts:
python3 tools/prepare_pool_payout.py --campaign-id 1 --snapshot-index 1 \
  --ledger ledger.json --pool pool.json --json

# Dry-run from the live coordinator ledger (payout_address is on the ledger):
python3 tools/prepare_pool_payout.py --campaign-id 1 --snapshot-index 1 \
  --coord-url http://127.0.0.1:8787
```

Integer division leaves rounding dust in the pool. That dust stays until
`reclaimUnclaimed` after the deadline. Local contract tests cover the
pro-rata split, dust, double-claim rejection, unauthorized finalize,
deadline reclaim, and snapshot mismatch.

## 6. Local demo

No GPU, Docker, wallet, or chain RPC:

```bash
python3 examples/gpu_pool_demo.py
python3 examples/gpu_pool_demo.py --json
python3 -m unittest tests.test_gpu_pool -v
```

The demo starts the coordinator in-process, registers three simulated GPU
owners (RTX 3060, RTX 4090, RTX 3080) with different operators, then:

1. Runs a baseline TRAIN on the 3060 (`ACCEPTED`).
2. Runs a SOTA TRAIN on the 4090 and an independent VERIFY on the 3060
   (`VERIFIED`). The 4090 cannot lease its own VERIFY.
3. Submits an inflated claim on the 3080; independent VERIFY returns
   `MISMATCH` and voids the trainer credits.
4. Prints the pool, leaderboard, contribution ledger, and simulated SCDO
   settlement report.

To join with the real worker process in dry-run (still no GPU):

```bash
python3 coordinator/app.py
# in another shell, with a pinned autoresearch checkout:
WORKER_DRY_RUN=1 WORKER_ONCE=1 WORKER_ID=asus-3060 WORKER_OPERATOR=ying \
  WORKER_GPU_NAME='NVIDIA GeForce RTX 3060' WORKER_VRAM_GB=12 \
  AUTORESEARCH_REPO=/path/to/autoresearch COORD_URL=http://127.0.0.1:8787 \
  python3 worker/worker.py
curl -s http://127.0.0.1:8787/api/v1/pool
```

Keep the coordinator on loopback for local work. Any other bind, and any
HTTPS reverse proxy, still requires `COORD_ADMIN_TOKEN` and
`COORD_WORKER_TOKENS`. Remote contributors should follow
[`docs/WORKER_INGRESS.md`](WORKER_INGRESS.md). Never expose port `8788`
or the default `8787` directly.
