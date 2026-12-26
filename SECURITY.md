# Security Policy

## Supported versions

This repository ships from the default branch `main` and the published `v1.0.1` release (tag `v1.0.1` at commit `8caaf616ae068a60c3a5ac52fd401ae9f5cd8dc9`).

| Branch / version | Supported |
|---|---|
| `v1.0.x` | Yes |
| `main` | Yes |
| Feature branches and unmerged pull requests | Best-effort only |
| Historical commits and earlier tags | No |

Security fixes land on `main` and on the current `v1.0.x` release line. Operators should run `v1.0.1` or a current checkout of `main`.

## Reporting a vulnerability

Please report suspected vulnerabilities privately. Do **not** open a public GitHub issue, pull request, or discussion for a security report.

Preferred channel:

1. Open a GitHub Security Advisory for this repository:  
   [https://github.com/SCDO-MEL/scdo-autoresearch-pool/security/advisories/new](https://github.com/SCDO-MEL/scdo-autoresearch-pool/security/advisories/new)
2. If private reporting is unavailable, contact the maintainer through the GitHub account [SCDO-MEL](https://github.com/SCDO-MEL) and ask for a private channel. Do not include exploit details in a public message.

Include, as far as you can:

- Affected component (coordinator, worker, evaluator, agent, contract, Docker/CI)
- Impact and attack scenario
- Reproduction steps or a proof of concept that stays within a local test environment
- Any suggested fix

Never send private keys, API tokens, wallet files, or production credentials.

## Response timelines

The maintainer aims to:

| Stage | Target |
|---|---|
| Acknowledge receipt | 3 business days |
| Initial severity assessment | 7 business days |
| Status update while a fix is in progress | every 14 days |
| Fix or documented mitigation for confirmed high/critical issues | 30 days, or sooner when a practical exploit is public |

These are goals for a small volunteer-maintained project, not a paid SLA.

## Scope

In scope:

- `coordinator/app.py` HTTP API, SQLite store, authentication, and verification policy
- `worker/` execution paths, including Docker sandbox mode, `WORKER_NATIVE=1`, and track adapters
- Evaluators under `campaigns/` and `tests/fixtures/`
- `agent/kernel_evolve/` LLM-generated candidate screening, Token Factory client, budget harness, and the loopback demo UI (it serves a local artifact directory and does not accept credentials)
- `contracts/AutoresearchBounty.sol`, `contracts/PoolContributionRegistry.sol`, `contracts/PoolRewardDistributor.sol`, `contracts/deploy.py`, `tools/record_pool_snapshot.py`, and `tools/prepare_pool_payout.py`
- Dockerfiles, GitHub Actions workflows, and dependency update configuration

Out of scope:

- Upstream projects this repo wraps (`karpathy/autoresearch`, GPU MODE `reference-kernels`, NVIDIA SOL-ExecBench, Nebius, Nosana)
- Findings that require a compromised host, stolen operator credentials, or physical access
- Denial of service that only affects an intentionally public, unauthenticated localhost development coordinator
- Social engineering of the maintainer

## Disclosure guidelines

- Give the maintainer a chance to investigate and ship a fix before public disclosure.
- Avoid accessing data that is not yours, disrupting other operators, or deploying attacks against systems you do not own.
- After a fix is available, coordinated disclosure is welcome. Credit will be given in the advisory unless you ask to remain anonymous.

## Safe harbor

Good-faith research that follows this policy will not be pursued as a terms-of-service violation by the maintainer. This does not authorize testing against third-party infrastructure.

## Current security posture

See `docs/THREAT_MODEL.md` for trust boundaries, existing mitigations, and residual risks. Local development may run the coordinator on loopback without tokens; any non-loopback bind, and any HTTPS ingress (`docs/WORKER_INGRESS.md`), requires `COORD_ADMIN_TOKEN` and `COORD_WORKER_TOKENS`. Wallet self-enrollment can mint additional worker tokens after an EIP-191 signature; public nginx must keep `/api/v1/admin/` blocked. Never publish the coordinator port directly.
