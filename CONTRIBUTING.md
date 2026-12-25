# Contributing

Thanks for considering a contribution to `scdo-autoresearch-pool`.

## Before you start

- Read `README.md`, `ARCHITECTURE.md`, and `docs/THREAT_MODEL.md`.
- Security reports do **not** go in public issues. Follow `SECURITY.md`.
- This project is MIT licensed. By submitting a contribution you agree it can be distributed under that license.

## Development

Requirements: Python 3.10 or newer. The coordinator and default unit tests use the standard library only.

```bash
python3 -m unittest discover -s tests -v
```

Optional contract tests:

```bash
python3 -m pip install web3 eth-tester py-solc-x py-evm
python3 contracts/test/test_bounty_contract.py
python3 contracts/test/test_pool_contribution_registry.py
python3 contracts/test/test_pool_reward_distributor.py
```

Dry-run demos (no GPU, no network spend):

```bash
python3 examples/gpu_pool_demo.py
python3 examples/nosana_dry_run_demo.py
PYTHONPATH=worker python3 -m nosana launch --preset autoresearch
python3 examples/nebius_dry_run_demo.py
python3 examples/nebius_kernel_evolve_demo.py
python3 examples/nebius_kernel_evolve_ui.py
python3 examples/nebius_hackathon_harness.py --dry-run --output-dir ./demo-bundle
```

## Pull requests

1. Fork or branch from `main`.
2. Keep changes focused. Do not mix unrelated refactors with a security fix.
3. Add or update tests for behaviour you change. Security controls need regression tests.
4. Do not commit secrets, private keys, wallet files, or `.env` files.
5. Describe the user-visible effect and any new environment variables.
6. Wait for maintainer review. Passing CI is required once workflows are enabled on `main`.

## Coding notes

- Coordinator code stays stdlib-only unless a change is discussed first.
- Do not weaken worker isolation defaults. Host execution (`WORKER_NATIVE`, host evaluators) stays opt-in.
- Campaign evaluator paths must stay inside `campaigns/` or `tests/fixtures/`.
- Never log raw API tokens or private keys.

## Conduct

Participation is covered by `CODE_OF_CONDUCT.md`.
