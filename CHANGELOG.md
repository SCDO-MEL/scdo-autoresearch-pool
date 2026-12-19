# Changelog

All notable changes to `scdo-autoresearch-pool` are listed here. The
project is MIT licensed. `v1.0.0-rc1` is a software release candidate:
the live Nosana demo video and a tagged `v1.0.0` still need funded
devnet/mainnet execution and owner sign-off.

## Unreleased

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
