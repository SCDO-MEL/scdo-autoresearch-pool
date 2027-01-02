# Changelog

All notable changes to `scdo-autoresearch-pool` are listed here. The
project is MIT licensed. The current published release is `v1.0.1`
(tag `v1.0.1` at commit `8caaf616ae068a60c3a5ac52fd401ae9f5cd8dc9`,
GitHub release published 2026-12-20).

## Unreleased

- Add Wallet ↔ Compute Pool Protocol v2.2: OpenAI-compatible
  `GET /v1/models` and authenticated `POST /v1/chat/completions`,
  including `<model_id>:<lora_id>` parsing, federated invoke routing,
  and `text/event-stream` SSE chunks. See
  `docs/SCDO-WALLET-COMPUTE-PROTOCOL-V2.md`.
- Add Wallet ↔ Compute Pool Protocol v2.1: Shard0 `SCDOComputeEscrow`
  deployment record, stdlib on-chain escrow readout, `claimVoucher`
  calldata builder, `GET /api/v1/escrow/status`, authenticated
  `POST /api/v1/vouchers/prepare-claim`, dry-run-default
  `scripts/settle_escrow_vouchers.py`, live dashboard federation/escrow
  panel, `COORD_FEDERATION_BOOTSTRAP_PEERS` gossip, and `w4a16` LoRA
  plus token accounting on the local GPU agent.
- Resolve the real Windows user SID for the default `scdo-gpu-agent`
  named pipe (`\\.\pipe\scdo-gpu-agent-<user-sid>`) and accept both bare
  `--pipe` names and full `\\.\pipe\...` paths without double-prefixing.
- Add Wallet ↔ Compute Pool Protocol v2.0: federated router mesh,
  loop-safe `A → B → C` `POST /api/v1/inference/invoke`, EIP-191
  cumulative vouchers, multilateral netting, and
  `contracts/SCDOComputeEscrow.sol`. See
  `docs/SCDO-WALLET-COMPUTE-PROTOCOL-V2.md`.
- Fix `max_vram_mb` so it caps inference VRAM rather than rejecting a
  larger GPU. Allow a disabled device to re-bind to a new wallet worker
  after `/api/v1/inference/disable`. Fall back cleanly when
  `python3 -m venv` lacks `ensurepip`. Wake a blocked Windows named-pipe
  accept loop on agent shutdown, and add the `invoke` IPC method.
- Add M1 wallet ↔ compute-pool inference: canonical policy SHA-256,
  EIP-191 device consent, pull-based job leases, inference credits, and
  the local `scdo-gpu-agent` IPC daemon. `POST /api/v1/wallet/challenge`
  now reports `has_active_token`. `POST /api/v1/admin/tokens/revoke`
  revokes both enrolled and wallet worker tokens. See `docs/INFERENCE_M1.md`.
- Add an async verifiable eval-bounty track with 2-of-3 consensus.
  `coordinator/eval_bounty.py` stores additive `eval_tasks` /
  `eval_submissions` tables, hashes results with `canonical_eval_hash`,
  and settles `exact_hash` or `float_tol` quorums. `INVALID` infra errors
  are never scored as `0.0`. Disagreement stays `OPEN` for one extra
  replica, then `INCONCLUSIVE` with 0 credits. `EVAL_BOUNTY_MODE=shadow`
  (default) records `shadow_credits_pending` without mutating
  `contributions`; `enforce` writes `kind=EVAL` ledger rows.
  Admin create is `POST /api/v1/admin/eval/tasks`; workers use
  `GET /api/v1/eval/tasks` and `POST /api/v1/eval/submit`; public
  `GET /api/v1/eval/status` feeds a DOM-safe dashboard panel.
  `worker/eval_worker.py --demo` runs a local CPU rubric. See
  `docs/EVAL_BOUNTY.md`.
- Add a read-only public pool dashboard at `GET /dashboard` and loopback
  `GET /`. The page is self-contained HTML+SVG+JS with CSP sha256 hashes,
  fetches `/api/v1/diloco/status` relative to the current path, and
  renders API fields with `textContent`. nginx proxies `GET /dashboard`
  only. JSON routes keep `default-src 'none'; frame-ancestors 'none'`.
- Add opt-in `int8-zlib` blockwise pseudo-gradient compression
  (`DILOCO_DELTA_ENCODING=int8-zlib`, default `f16-zlib`). The
  coordinator decodes both encodings so mixed rounds still aggregate.
- Clarify Campaign 8 metrics: public status loss `2.3071` → `0.2560` is
  the legacy mean worker-reported `local_val_loss`; ASUS CUDA exact eval
  is `3.0978` → `0.2399`. Campaign 8 issued `2,400` credits; on-chain
  snapshot #2 recorded `2,080` because it was taken before the last two
  rounds finished.
- Add coordinator-side DiLoCo verification and MAD confidence gating.
  Blob rounds record `loss_source` (`coordinator_eval` or `unavailable`)
  and no longer credit self-reported local loss as `global_val_loss`.
  When coordinator eval is unavailable the checkpoint still advances and
  worker credits stay `PENDING` with reason `coordinator eval unavailable`.
  `coordinator/diloco_verify.py` scores peer cosine, norm outliers,
  duplicate payloads, and optional leave-one-out loss checks.
  `DILOCO_VERIFY_MODE=shadow` (default) stores verdicts without changing
  aggregation or credits; `enforce` drops `SUSPECT` deltas only when the
  remainder still meets `min_participants`. Submit routes still return
  HTTP 200. Round JSON adds `loss_source`, `base_val_loss`, `noise_floor`,
  `round_confidence`, `regression`, and `verify_verdict` without renaming
  existing keys. `worker/diloco_worker.py` is unchanged.
- Reposition `README.md` as the actively maintained multi-GPU and
  distributed successor to `karpathy/autoresearch`, with a comparison
  table, live-pool quickstart (`--watch --device auto` or SCDO Wallet),
  Campaign 8 4-GPU benchmark, and Shard0 contract addresses.
- Fix `worker/diloco_worker.py --watch` so a transient timeout or other
  retryable HTTP error does not count against `--max-rounds` or mark the
  round permanently attempted. The worker retries the same `OPEN` round
  up to `--max-round-retries` (default `3`), emits
  `SCDO_DILOCO: {"event":"error","round_id":...,"retry":...,"will_retry":...}`,
  and uses a 120s timeout for `checkpoint.bin` / `delta.bin` transfers.
  `--watch` returns `0` after `--max-rounds` successful submissions or a
  clean `SIGINT`/`SIGTERM`, and `1` if it stops without completing
  `--max-rounds`.
- Add wallet one-click DiLoCo worker registration
  (`POST /api/v1/wallet/challenge`, `POST /api/v1/wallet/register`) so
  SCDO Wallet can mint a Bearer token from an EIP-191 `personal_sign`
  without pasting `COORD_WORKER_TOKEN`. Challenges last 5 minutes and
  are single-use. Tokens are `scdo_w_<hex>` values stored only as
  SHA-256 digests in `wallet_worker_tokens`, bound to deterministic
  `wallet-<addr_first_10_hex>` identity and `payout_address`.
  `COORD_AUTH_REQUIRED=1` accepts static, enrolled, and wallet tokens.
  `worker/diloco_worker.py --watch` polls open rounds, skips rounds
  already attempted in-process, and emits `SCDO_DILOCO:` JSON for the
  wallet sidecar.
- Tune default outer Nesterov hyperparameters for `diloco-gpt-mini-v1` to
  `outer_lr=0.3` and `outer_momentum=0.5`. `diloco-char-lm-v1` keeps
  `0.7 / 0.9`. Explicit request-body values still override either default.
- Add `diloco-gpt-mini-v1` GPU DiLoCo training beside `diloco-char-lm-v1`:
  PyTorch causal Transformer for 8–12 GB cards, binary `checkpoint.bin` /
  `delta.bin` transport, disk blobs under `<db_dir>/diloco_blobs/`,
  `COORD_DILOCO_MAX_BLOB_BYTES` (default 32 MiB), and nginx
  `client_max_body_size 32m` on the binary delta route. JSON DiLoCo
  routes and the 1 MiB body cap stay unchanged.
- Add DiLoCo multi-miner collaborative training: coordinator round and
  aggregation engine, compressed pseudo-gradient deltas, outer Nesterov
  updates, consumer-GPU worker (`worker/diloco_worker.py`), public status
  reads for the SCDO Wallet panel, and verified `DILOCO` credits on the
  existing contribution ledger. Admin create/aggregate routes live under
  `/api/v1/admin/diloco/` and are blocked on the public nginx listener.
- Add wallet-signed worker enrollment (`POST /api/v1/auth/challenge`,
  `POST /api/v1/auth/enroll`) so SCDO Wallet users can self-enroll GPUs
  over public HTTPS without a hardcoded shared worker token. Challenges
  are EIP-191 `personal_sign` messages for chain id 5680. Enrolled tokens
  are stored only as SHA-256 digests, bind `payout_address` at register,
  and can be revoked with `POST /api/v1/admin/tokens/revoke`. Public nginx
  allows challenge/enroll and returns 404 for `/api/v1/admin/`. Static
  `COORD_WORKER_TOKENS` keep working unchanged.
- Record the verified `PoolRewardDistributor` deployment on SCDO Shard0
  (`0xeF2c28670C7aD62DdA5f866af0Bd81Ab6dEd3a56`, deploy tx
  `0x77d6061b76ef4ec1209a3d5c793cee92987aaa79e906b07c239a49fab3ea16cc`,
  block `605564`) and the live Campaign 1 `0.002 SCDO` payout test against
  Snapshot `#1` (two workers, 100 credits, both claims completed, distributor
  balance `0`). Metadata lives in
  `contracts/deployments/shard0-5680-pool-reward-distributor.json`.
- Add an authenticated HTTPS worker ingress template
  (`deploy/nginx/scdo-coordinator.conf`) and `docs/WORKER_INGRESS.md`.
  The coordinator stays on loopback (`127.0.0.1:8788` in the template).
  `COORD_ADMIN_TOKEN` and `COORD_WORKER_TOKENS` are required before the
  proxy is enabled. Port `8788` must not be published directly.
- Replace the archived 2-round NVIDIA L40S judge bundle with the verified
  111-round live campaign in `examples/live-l40s-bundle/`. Champion is Round
  105 at VERIFY geomean 2.6175x. The judge UI still loads the bundle with
  `--artifact-dir examples/live-l40s-bundle`.
- Add `PoolRewardDistributor` for pro-rata native SCDO pool payouts tied to
  `PoolContributionRegistry` snapshots, plus dry-run
  `tools/prepare_pool_payout.py` calldata. Coordinator registration keeps
  optional `payout_address` support, normalizes addresses, and returns
  those labels on `GET /api/v1/contributions/{campaign_id}`.
- Record the deployed `PoolContributionRegistry` on SCDO Shard0
  (`0x976f49FC6BEFc4ceEFEF501c8eBBD72C93e1f87B`), verified Snapshot `#0`,
  and add `tools/record_pool_snapshot.py`. The CLI hashes the contribution
  ledger, prepares `recordSnapshot` / `recordCredits` calldata, refuses
  `totalCredits == 0`, and stays dry-run unless `--broadcast` and
  `--key-file` are both set.
- Add the distributed GPU sharing pool path: worker registration, `GET /api/v1/pool`,
  step-based contribution credits, simulated SCDO settlement reports, and
  `examples/gpu_pool_demo.py`. Document the model in `docs/GPU_SHARING.md`.
  Settlement stays local (`broadcast: false`); no chain transactions are sent.
- Keep the archived NVIDIA L40S judge bundle byte-faithful and exclude those
  files from SonarQube Cloud analysis. Confine kernel-evolve artifact and
  output directories to the working tree or temp directory, and drop a
  redundant identical branch in bundle view construction.
- Add optional Sentry Agent Tracing for the kernel-evolution loop, a
  `before`/`after` variant switch, a CPU eval worker for real TRAIN/VERIFY
  tool errors, and `examples/sentry_agent_tracing_compare.py`. Tracing stays
  off unless `SENTRY_DSN` is set and `sentry-sdk>=3` is installed.
- In the `after` variant, disable runaway Nemotron thinking, raise the
  completion cap, retry truncated or empty Token Factory replies, record
  reasoning tokens, label PNG charts, and steer `--cpu-eval` proposals to
  the pure-Python RMSNorm contract. The comparison runner always writes
  partial `comparison.json` / `comparison.md` results.
- Add a zero-credit judge UI and a budget-capped Nebius harness for the
  Nemotron kernel-evolution loop. The UI labels every bundle `SIMULATED
  DRY-RUN` or `LIVE HARDWARE-VERIFIED` from receipt metadata. Preflight,
  smoke, and live evolution refuse to print API keys or to export GPU MODE
  and SOL-ExecBench bodies.
- Sync `SECURITY.md` supported versions and this changelog with the
  published `v1.0.1` release.
- Add GitHub issue forms and a pull request template, including a private
  security-report contact and a security-impact check.
- Pin Nosana CUDA Dockerfiles to
  `pytorch/pytorch:2.9.1-cuda12.8-cudnn9-runtime@sha256:7b324d212a4450795b49edba9949b7cdc72429148a64e974334bfe5774d51385`.
  The live-entry Dockerfile contract now requires a pinned `pytorch/pytorch`
  tag plus `@sha256:` digest without hardcoding the PyTorch minor version.
- Pin Nosana presets to the published `v1.0.1` GPU digest
  `ghcr.io/scdo-mel/scdo-autoresearch-worker-gpu@sha256:3555b6ff347b9774d43da8b4a10bcd0a3f3ec03eaacbf2baaa56483821e36b96`
  from `main` workflow run `50588573879` (commit `d345395`, tag
  `sha-d345395`). Matching CPU digest:
  `ghcr.io/scdo-mel/scdo-autoresearch-worker-cpu@sha256:6bc789c6f244ae74d22c41b17e5d4578c7fc067aeeb3bc3b7d533829aa053737`.
- Raise the `gpu-bench` campaign timeout from 120s to 1200s so cold CUDA
  image pulls on remote Nosana nodes can finish.
- Nosana job definitions omit `ops[].args.shm_size` by default and emit
  `SCDO_TRACK_CONFIG_B64` so `@nosana/cli` 1.0.133 schema checks and env
  quote mangling do not break live posts.
- Live CLI dispatch parses noisy `--format json` stdout, resolves a posted
  job from Solana `getTransaction` when only a `transaction_id` is
  available, passes `--rpc` when `NOSANA_RPC_URL` is set, and falls back
  to the Nosana jobs API plus IPFS gateways for logs.
- Document the verified mainnet `gpu-bench` run: TRAIN
  `3EoRckgRhgvKzMHx75BRzAm24wQecthxH4QySiS1WWuR`, VERIFY
  `CSEi6WHGFV4EcYU6gYnNiNWQBhj7mN8o7wLg42jWxqfh`, verdict `VERIFIED`.

## v1.0.1 — 2026-12-20

Published GitHub release for tag `v1.0.1`.

Live Nosana GPU jobs on 8 GB `nvidia-3060` / `nvidia-4060` nodes.

- Package every bundled preset evaluator into the Nosana GPU and CPU images
  at the paths the in-container adapter resolves (`/opt/tests/fixtures/…`
  and `/opt/campaigns/…`, with `/opt/scdo` mirrors). `v1.0.0` copied only
  `openevolve_eval.py` to `/opt/scdo/evaluators/` and omitted the
  kernelbench fixture, so live `openevolve` / `kernelbench` jobs failed
  looking under `/opt/tests/fixtures/`.
- Worker evaluator resolution now searches the checkout root, the worker
  package root, and the image prefixes `/opt` and `/opt/scdo`.
- Add the self-contained `gpu-bench` preset and
  `campaigns/gpu_bench/evaluator.py`: offline RMSNorm + matmul, 8 GB VRAM,
  CUDA when present, CPU fallback for CI, deterministic TRAIN/VERIFY
  `SCDO_RECEIPT` metrics. No Hugging Face download and no
  `~/.cache/autoresearch`.
- `python3 -m nosana launch --local --preset gpu-bench` is the standalone
  live path for 8 GB Nosana markets. The published `v1.0.1` GPU digest is
  pinned in the follow-up mainnet compatibility change.
- Classic `autoresearch` still needs a baked `karpathy/autoresearch`
  checkout at `/opt/autoresearch` and is not the 8 GB out-of-the-box live
  preset.

## v1.0.0 — 2026-12-19

Published GitHub release for tag `v1.0.0`.

- Pin Nosana track presets (`autoresearch`, `kernelbench`, `openevolve`) to
  the published GPU image
  `ghcr.io/scdo-mel/scdo-autoresearch-worker-gpu@sha256:18071f168d15eb67ccb0205e55f683360868e5761d524a5026f8f5bfb70e92d6`
  from `main` workflow run `50486769465` (commit
  `f7b4da29886cdb8c5e9b4169e85fa3a280e6a4bd`). The matching CPU digest is
  `ghcr.io/scdo-mel/scdo-autoresearch-worker-cpu@sha256:5e307fd7b68ba0c994419b1e9f4c67d2e1dfdd733a0f90b6bbf2ab0d2aafd126`.
  Verify SLSA provenance with
  `gh attestation verify oci://… --owner SCDO-MEL`.
- `python3 -m nosana launch --dry-run` forces dry-run even when
  `NOSANA_DRY_RUN=0`. Live posting still requires `NOSANA_DRY_RUN=0`
  without that flag, plus market and wallet.
- Hardened GitHub Actions workflow to build, smoke-test, attest, and publish
  Nosana worker images to `ghcr.io/scdo-mel/scdo-autoresearch-worker-cpu` and
  `ghcr.io/scdo-mel/scdo-autoresearch-worker-gpu`. Pull requests build and
  smoke-test only.

## v1.0.0-rc1 — 2026-12-19

Milestone 3 developer experience and public transparency.

- One-command Nosana launcher (`python3 -m nosana launch`) with dry-run as
  the default and live guards unchanged (`NOSANA_DRY_RUN=0`, market, wallet).
- Versioned track presets: `autoresearch`, `kernelbench`, `openevolve`.
- Public leaderboard exporter (`tools/export_leaderboard.py` and
  `python3 -m nosana leaderboard`) writing JSON, Markdown, and
  self-contained HTML with Nosana provenance fields.
- Coordinator export endpoint and stored VERIFY receipts so leaderboard
  rows can show TRAIN/VERIFY node ids and `independent_host`.
- `docs/QUICKSTART.md` for the loopback dry-run path and the live switch.
- Post-merge CI fix: live Nosana entry tests now opt in to host evaluator
  execution; the published worker images bake the container-sandbox flags.
  Host workers still require `WORKER_ALLOW_HOST_EVALUATOR=1` and
  `WORKER_ALLOW_UNSANDBOXED=1`.

## v0.4.0 — 2026-12-19

- Nosana coordinator bridge, live job status/logs, bounded retries,
  per-campaign budget caps, and independent-host VERIFY (Milestone 2).
- P0 security and governance: coordinator auth with scrypt token hashes,
  request size limits, evaluator path allowlists, env allowlisting, and
  unsandboxed / host-evaluator opt-in guards.

## v0.3.0 — 2026-12-19

- Nebius AI Cloud GPU worker backend and Nemotron kernel-evolution agent.
- Nosana GPU worker backend with dry-run TRAIN → VERIFY job definitions.

## v0.2.0 — 2026-12-18

- Multi-track plugins: `autoresearch`, `autoresearch-mlx`, `kernelbench`,
  `openevolve`.
- KernelBench evaluators for GPU MODE `pmpp_v3` and SOL-ExecBench
  (problem files stay unvendored).
- Squares-in-Squares OpenEvolve campaign, SAT verifier, and solver.

## v0.1.0 — 2026-12-17

- Initial coordinator (stdlib HTTP + SQLite), Docker/native workers,
  AutoresearchBounty contract, and SCDO Shard0 deployment record.
- MIT license.
