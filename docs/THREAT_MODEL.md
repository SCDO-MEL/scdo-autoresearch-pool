# Threat model

This document describes the security boundaries of `scdo-autoresearch-pool` as implemented in this repository. It is a working model for maintainers and reviewers, not a certification.

## System overview

The project coordinates distributed GPU experiments:

1. An operator creates a campaign and queues candidate jobs on the coordinator (`coordinator/app.py`).
2. Workers lease TRAIN jobs, execute candidate code, and post receipts.
3. The coordinator may enqueue an independent VERIFY job for a different worker/operator.
4. Optional settlement uses `contracts/AutoresearchBounty.sol` on SCDO Shard0 (chain id 5680). `PoolContributionRegistry` attests credit snapshots. `PoolRewardDistributor` can hold a native SCDO campaign pool and pay credited payout addresses pro-rata. Off-chain coordinator verdicts are what the v1 resolver is expected to honour.
5. `agent/kernel_evolve/` can propose kernel mutations with an LLM, then submit them through the same TRAIN/VERIFY path.

## Assets

| Asset | Why it matters |
|---|---|
| Coordinator SQLite state | Campaigns, leases, receipts, leaderboard, verification outcomes |
| Worker host and GPU | Executes untrusted candidate diffs, kernels, and programs |
| Dataset / model caches | Integrity of scored runs |
| API tokens (`COORD_ADMIN_TOKEN`, worker tokens) | Authenticate mutating coordinator calls |
| Cloud / provider credentials (`NEBIUS_API_KEY`, deployer key, wallets) | Spend and deploy authority; must stay in the environment |
| Bounty contract funds and stakes | Native SCDO held by `AutoresearchBounty` |
| Pool reward funds | Native SCDO held by `PoolRewardDistributor` after an operator funds a campaign pool |
| Evaluation integrity | VERIFY independence and anti-collusion (`worker_id` / `operator`) |

## Trust boundaries

```
  operator / admin                 worker process                    GPU / evaluator host
  (admin token)                    (worker token)                    (sandbox or host opt-in)
        |                                |                                  |
        v                                v                                  v
 +--------------+   lease/result   +-------------+   candidate code   +------------------+
 | Coordinator  | <--------------> |   Worker    | -----------------> | Docker sandbox   |
 | HTTP + SQLite|                  | adapters    |                    | or host evaluator|
 +--------------+                  +-------------+                    +------------------+
        ^
        | receipts / hashes (manual in v1)
        v
 +------------------+        +---------------------------+
 | Resolver / owner | -----> | AutoresearchBounty.sol    |
 | (single address  |        | SCDO Shard0               |
 |  in current      |        +---------------------------+
 |  deployment)     |
 +------------------+

 LLM provider (Nebius Token Factory) --> agent/kernel_evolve --> candidate screen --> TRAIN/VERIFY
```

Trusted for v1 operations: the coordinator host, configured admin/worker tokens, worker operators who opt into host execution, and the contract owner/resolver key.

Untrusted: campaign candidate payloads, leased job diffs, LLM output, evaluator stdout, and any client that can reach the coordinator without a valid token.

## Threat actors

- Unauthenticated network client who can reach the coordinator
- Malicious or compromised worker that forges receipts or identities
- Campaign creator who tries to make workers execute arbitrary host files
- Candidate author (human or model) whose code runs during TRAIN/VERIFY
- Colluding workers that share an operator and try to self-verify
- Supply-chain attacker targeting Actions, base images, or unpinned build tools
- Resolver/owner key holder, who can verify or slash on-chain submissions

## Attack surfaces, mitigations, residual risk

### 1. Coordinator HTTP API

Surface: `POST /api/v1/campaigns`, `POST /api/v1/jobs`, `POST /api/v1/workers/register`, `POST /api/v1/workers/lease`, `POST /api/v1/jobs/{id}/result`, `POST /api/v1/auth/challenge`, `POST /api/v1/auth/enroll`, `POST /api/v1/admin/tokens/revoke`, `GET /api/v1/verifications/pending`, `GET /api/v1/leaderboard/{id}`, `GET /api/v1/pool`, `GET /api/v1/contributions/{id}`, `GET /api/v1/settlement/{id}`, `GET /healthz`, `GET /dashboard` (loopback also `GET /`), DiLoCo admin routes under `/api/v1/admin/diloco/`, public `GET /api/v1/diloco/status`, `GET /api/v1/diloco/rounds/{id}`, and `GET /api/v1/diloco/rounds/{id}/checkpoint.bin`, worker `POST /api/v1/diloco/rounds/{id}/join` plus `/delta` and `/delta.bin`, eval-bounty admin `POST /api/v1/admin/eval/tasks`, worker `GET /api/v1/eval/tasks` and `POST /api/v1/eval/submit`, public `GET /api/v1/eval/status`, and M1 inference routes under `/api/v1/inference/` (device register, heartbeat, lease, complete, account, disable; admin job enqueue).

Existing mitigations:

- Default bind is `127.0.0.1:8787`.
- Non-loopback binds refuse to start unless admin and worker tokens are configured.
- When tokens are configured, mutating admin endpoints and pending-verification reads require the admin Bearer token or `X-API-Key`. Worker lease/result require a worker token.
- Worker `worker_id` and `operator` are bound server-side to the authenticated token. A client cannot spoof those fields to bypass self-review or same-operator checks.
- Tokens are stored as scrypt hashes and compared with `hmac.compare_digest`. Raw tokens are not stored in SQLite.
- Wallet enrollment challenges are single-use, expire after 5 minutes, and require an EIP-191 `personal_sign` that recovers the claimed `payout_address`. Enrolled worker tokens are stored only as SHA-256 digests. Challenge and enroll are rate-limited per client IP and payout address with a bounded in-memory window.
- Wallet-enrolled tokens bind `payout_address` at register. Public nginx returns 404 for `/api/v1/admin/`.
- Request bodies are capped (`COORD_MAX_BODY_BYTES`, default 1 MiB) and diffs are capped (`COORD_MAX_DIFF_BYTES`, default 512 KiB). Oversized payloads return HTTP 413.
- DiLoCo GPT mini binary blobs use a separate cap (`COORD_DILOCO_MAX_BLOB_BYTES`, default 32 MiB). Blob files are named with a strict 64-character hex SHA-256 digest under `<db_dir>/diloco_blobs/`; path traversal is rejected. zlib decompression is bounded to the exact float16 tensor length, or to the validated int8-zlib layout when a worker opts in.
- The public dashboard is GET-only HTML with CSP sha256 hashes for its inline script and style. It renders API fields with `textContent` and does not embed tokens. JSON routes keep `default-src 'none'; frame-ancestors 'none'`.
- SQL uses bound parameters.
- HTTP 500 responses return `{"error":"internal error"}`; exception text is logged on the server.
- Campaign `track_config.evaluator` and `track_config.env` are validated at ingest.

Residual risk:

- Loopback development mode still allows unauthenticated access when no tokens are set. Do not expose that process. A reverse proxy in front of an unauthenticated loopback coordinator would publish the API.
- There is no TLS in-process. Put the coordinator behind a tunnel or the HTTPS ingress in `docs/WORKER_INGRESS.md` for any remote worker. Never publish port `8788` or `8787` directly.
- The coordinator ignores `X-Forwarded-For`, `X-Real-IP`, and path prefixes. Authentication is the Bearer / `X-API-Key` token only.
- Receipts are not signed. A stolen worker token can submit results for that worker.
- Leaderboard, pool, contribution, simulated settlement, and DiLoCo status/round reads remain public.
- Public nginx returns `404` for `/api/v1/admin/`, so DiLoCo round creation and aggregation stay on the loopback coordinator.
- DiLoCo deltas are SHA-256 checked, size-capped, finite-checked, and L2-capped. A miner may submit once per round.
- `payout_address` is a public account label. The coordinator never accepts or stores a private key.
- Simulated settlement reports set `broadcast: false` and do not open an RPC connection.
- `tools/prepare_pool_payout.py` is dry-run only. It confines input paths and never reads a key file.
- `PoolRewardDistributor.claim` marks the worker claimed before the native SCDO transfer. `reclaimUnclaimed` is limited to the funder or owner after `claimDeadline`.
- Mutating coordinator routes other than wallet challenge/enroll are not rate-limited in-process; nginx still applies read/write limits on the HTTPS ingress.
- Anyone who can produce a valid wallet signature for a `payout_address` can mint a worker token for a chosen `worker_id` that is not reserved by `COORD_WORKER_TOKENS`. Stolen enrolled tokens can act as that worker until revoked.

### 2. Worker execution sandbox and native mode

Surface: Docker GPU runs, `WORKER_DRY_RUN=1`, and `WORKER_NATIVE=1`.

Existing mitigations:

- Default CUDA path uses Docker with `--network=none`, `--read-only`, `--cap-drop=ALL`, `no-new-privileges`, memory/pids limits, and read-only mounts.
- Dry-run never executes candidate training on a GPU.
- `WORKER_NATIVE=1` now requires `WORKER_ALLOW_UNSANDBOXED=1` and prints a host-execution warning.

Residual risk:

- Native mode still runs patched `train.py` with the worker user's privileges. Use it only for trusted candidates.
- Docker isolation depends on a correctly configured NVIDIA runtime and host kernel.
- The worker image build still needs network access to prefetch kernels; a failed prefetch now fails the build instead of being ignored.

### 3. Evaluators (`kernelbench`, `openevolve`)

Surface: `track_config.evaluator` is executed as `python <evaluator> <candidate>` on the worker host. GPU MODE evaluation loads the candidate module in-process.

Existing mitigations:

- Evaluator paths must resolve inside `campaigns/` or `tests/fixtures/` and must be `.py` files. Absolute paths outside those directories and `..` traversal are rejected by both coordinator and worker.
- Campaign `env` overrides are allowlisted (`SCDO_*`, `GPUMODE_REPO_DIR`, `SOLEXEC_DIR`) and cannot set `PATH`, `PYTHONPATH`, `LD_PRELOAD`, secret-like names, or `SCDO_SIMULATE`.
- Adapter-controlled variables such as `SCDO_TARGET` are applied after campaign env, so a campaign cannot override them.
- Host evaluator execution requires `WORKER_ALLOW_HOST_EVALUATOR=1`.

Residual risk:

- Allowlisted evaluators still execute candidate code on the host unless a future containerized evaluator path is added.
- A malicious in-repo evaluator committed by a maintainer would pass the path allowlist.
- `problem_dir` remains a worker-local path supplied by campaign config; workers should treat campaign creators as trusted for that field or pin problem directories in the worker environment (`GPUMODE_REPO_DIR`, `SOLEXEC_DIR`).

### 4. LLM-generated code checks

Surface: `agent/kernel_evolve/` sends prompts to Nebius Token Factory and screens returned Python with an AST denylist (`os`, `subprocess`, `eval`, `exec`, and similar).

Existing mitigations:

- Dry-run is the default.
- Live calls read `NEBIUS_API_KEY` from the environment and redact bearer tokens in error paths.
- Candidates must define `run()` or `custom_kernel()` and pass the AST screen before TRAIN.
- The hackathon harness caps rounds, Token Factory calls, cloud jobs, and an estimated dollar ceiling before each paid action. Preflight does not create a job.
- The demo UI binds to loopback by default, serves only chart images from the bundle directory, and recomputes the provenance badge instead of trusting a label stored in the file.

Residual risk:

- The AST screen is not a sandbox. Obfuscated imports, allowed scientific libraries, or evaluator-specific APIs can still be dangerous when executed.
- Chart images and prior receipts can carry prompt-injection content into later model calls.
- Model output is untrusted until independent VERIFY agrees.

### 5. Smart contract owner / resolver boundary

Surface: `contracts/AutoresearchBounty.sol`. Constructor requires chain id 5680. `owner` and `resolver` are separate roles. Payments use pull `withdraw()`. Challenges can time out and refund stakes. Unverified submissions cannot auto-claim.

Existing mitigations:

- Role modifiers, checks-effects-interactions on withdraw, input validation, campaign deadlines, and refund paths are covered by `contracts/test/test_bounty_contract.py`.
- `contracts/deploy.py` defaults to dry-run and reads `DEPLOYER_PRIVATE_KEY` only when broadcasting.

Residual risk:

- The recorded Shard0 deployment sets owner = resolver = deployer. A single key can verify submissions and administer the contract.
- Off-chain coordinator policy is not enforced by the contract. A dishonest resolver can mark an invalid submission verified.
- There is no on-chain verification of GPU receipts beyond hashes supplied by participants and the resolver.

### 6. Docker / CI supply chain

Surface: `worker/Dockerfile`, `worker/nebius/Dockerfile`, `worker/nosana/` Dockerfiles, GitHub Actions, and future dependency updates.

Existing mitigations:

- Worker base images are pinned by digest.
- `uv` is pinned to `0.14.0` in the autoresearch worker image.
- Kernel prefetch failures fail the image build.
- CI, CodeQL, security-scan, and Nosana image-publish workflows use least-privilege `permissions` and pin third-party Actions to commit SHAs.
- Nosana GHCR publishes happen only on `main`, `v*` tags, or `workflow_dispatch` from `main`. Pull requests build and smoke-test without registry credentials.
- Dependabot watches GitHub Actions and Docker.
- Secret scanning and push protection are enabled on the GitHub repository.

Residual risk:

- The coordinator itself is stdlib-only and has no lockfile; CI Python is whatever the runner image provides within 3.10/3.12.
- Digest pins go stale and must be updated deliberately.
- Contract tests and Slither introduce additional PyPI packages in CI.
- GitHub-hosted runners are a trusted build environment.

## Out of scope for this model

Physical GPU theft, cloud-provider compromise, and vulnerabilities in upstream training code that this repository does not modify.

## Review cadence

Revisit this model when authentication, sandboxing, evaluator isolation, or the contract resolver set changes.
