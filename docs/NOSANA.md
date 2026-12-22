# Nosana GPU worker backend

The Nosana adapter turns a leased coordinator job into one Nosana
`container/run` job definition. Dry-run is the default: the mock market
evaluates the definition in-process, with no Nosana CLI, no wallet, and no
NOS spend.

This document covers live opt-in, image build, the coordinator bridge,
Milestone 2 reliability/budget controls, Milestone 3 launcher/presets and
public leaderboard export, and what evidence is still pending.

## Dry-run (default)

```bash
python3 examples/nosana_dry_run_demo.py
python3 examples/nosana_bridge_dry_run_demo.py
PYTHONPATH=worker python3 -m nosana demo
```

`NOSANA_DRY_RUN` defaults to `1`. Dry-run receipts set `dry_run: true` and
`backend: "nosana"`. Do not quote them as GPU measurements.

The bridge demo starts the real coordinator on a temporary SQLite database
and drives TRAIN → independent VERIFY through `POST /api/v1/workers/lease`
and `POST /api/v1/jobs/{id}/result`.

## Job definition

```bash
PYTHONPATH=worker python3 -m nosana build \
  --track autoresearch --kind TRAIN --seed 42 --fixed-steps 300 \
  --dataset-hash ds-abc --diff-file candidate.diff \
  --timeout 3600 --expose 8080 \
  --hf-repo karpathy/climbmix-400b-shuffle \
  -o train.json
PYTHONPATH=worker python3 -m nosana validate --file train.json
```

VERIFY is a second document with the same seed, diff hash, step budget, and
dataset hash. It does not `depends_on` the TRAIN job.

Posted JSON never contains `SCDO_SIMULATE`, `SCDO_LIVE`, wallet contents, or
API keys. `NOSANA_WALLET` is a filesystem path the CLI receives; this
package does not read the file. `NOSANA_IMAGE` may override the container
image, including an `@sha256:` digest pin.

## Images

Local builds:

```bash
docker build -f worker/nosana/Dockerfile.cpu -t scdo/autoresearch-worker-cpu:v1 .
docker build -f worker/nosana/Dockerfile -t scdo/autoresearch-worker:v1 .
docker build -f worker/nosana/Dockerfile -t scdo/openevolve-worker:v1 .
docker build -f worker/nosana/Dockerfile.kernelbench -t scdo/kernelbench-worker:v1 .
```

`worker/nosana/Dockerfile.cpu` is the CI smoke-test image (`python:3.12-slim`).
It runs `python3 -m nosana --help` and a dry-run `nosana_entry.py` check.
Live GPU jobs use the CUDA image from `worker/nosana/Dockerfile`.

Both images copy bundled preset evaluators to `/opt/tests/fixtures/` and
`/opt/campaigns/gpu_bench/evaluator.py`, matching the in-container adapter
(`worker/` is installed at `/opt/scdo`, so relative paths resolve from
`/opt`). The `gpu-bench` evaluator falls back to CPU when CUDA is absent.

The CUDA Dockerfiles pin
`pytorch/pytorch:2.9.1-cuda12.8-cudnn9-runtime@sha256:7b324d212a4450795b49edba9949b7cdc72429148a64e974334bfe5774d51385`
and bake `SCDO_LIVE=1` into the image environment. `SCDO_LIVE` is not copied
into posted job JSON.

### Publish to GHCR

`.github/workflows/publish-nosana-images.yml` builds both images for
`linux/amd64`, smoke-tests the CPU image, and on `main`, `v*` tags, or
`workflow_dispatch` from `main` pushes:

* `ghcr.io/scdo-mel/scdo-autoresearch-worker-cpu`
* `ghcr.io/scdo-mel/scdo-autoresearch-worker-gpu`

Pull requests build and smoke-test only. They never log in, push, or attest.

Published tags are `sha-<shortsha>`, `latest` on `main`, and semver tags on
`v*` releases. Each push also records a SLSA build provenance attestation.
Pin live jobs to the immutable `@sha256:` digest.

The `main` publish from commit `d3453951292284db38e23b46d56cd8ace0bbbde2`
([workflow run 50588573879](https://github.com/SCDO-MEL/scdo-autoresearch-pool/actions/runs/50588573879),
tag `sha-d345395`) produced the `v1.0.1` images:

* GPU: `ghcr.io/scdo-mel/scdo-autoresearch-worker-gpu@sha256:3555b6ff347b9774d43da8b4a10bcd0a3f3ec03eaacbf2baaa56483821e36b96`
  ([SLSA attestation 84106565](https://github.com/SCDO-MEL/scdo-autoresearch-pool/attestations/84106565))
* CPU: `ghcr.io/scdo-mel/scdo-autoresearch-worker-cpu@sha256:6bc789c6f244ae74d22c41b17e5d4578c7fc067aeeb3bc3b7d533829aa053737`
  ([SLSA attestation 84106547](https://github.com/SCDO-MEL/scdo-autoresearch-pool/attestations/84106547))

Verify SLSA build provenance before a live campaign:

```bash
gh attestation verify oci://ghcr.io/scdo-mel/scdo-autoresearch-worker-gpu@sha256:3555b6ff347b9774d43da8b4a10bcd0a3f3ec03eaacbf2baaa56483821e36b96 --owner SCDO-MEL
gh attestation verify oci://ghcr.io/scdo-mel/scdo-autoresearch-worker-cpu@sha256:6bc789c6f244ae74d22c41b17e5d4578c7fc067aeeb3bc3b7d533829aa053737 --owner SCDO-MEL
```

Newly created user-owned GHCR packages default to Private. Switch each
package to Public in GitHub Packages settings before Nosana nodes can pull
them anonymously.

```bash
docker pull ghcr.io/scdo-mel/scdo-autoresearch-worker-gpu@sha256:3555b6ff347b9774d43da8b4a10bcd0a3f3ec03eaacbf2baaa56483821e36b96
export NOSANA_IMAGE=ghcr.io/scdo-mel/scdo-autoresearch-worker-gpu@sha256:3555b6ff347b9774d43da8b4a10bcd0a3f3ec03eaacbf2baaa56483821e36b96
PYTHONPATH=worker python3 -m nosana launch --preset autoresearch \
  --image ghcr.io/scdo-mel/scdo-autoresearch-worker-gpu@sha256:3555b6ff347b9774d43da8b4a10bcd0a3f3ec03eaacbf2baaa56483821e36b96
```

Built-in presets in `worker/nosana/presets/*.json` pin the published GPU
digest above in `"image"`.

Classic autoresearch still needs a pinned `karpathy/autoresearch` checkout
at `AUTORESEARCH_REPO` (default `/opt/autoresearch`). Kernelbench problem
files from GPU MODE / SOL-ExecBench stay unvendored; see
`campaigns/kernelbench/README.md`.

### Self-contained 8 GB GPU preset (`gpu-bench`)

The published `v1.0.0` GPU image could not run the original presets on a
live Nosana node: evaluator files were missing from the path the adapter
resolves (`/opt/tests/fixtures/…`), the CPU fixtures did not exercise CUDA,
and classic autoresearch expects `/opt/autoresearch/train.py`, a dataset
cache, and 12 GB VRAM.

`v1.0.1` bakes every bundled evaluator into both Nosana images at the
resolved paths and adds `gpu-bench` for the cheapest live markets
(`nvidia-3060`, `nvidia-4060`, 8 GB VRAM):

* Evaluator: `campaigns/gpu_bench/evaluator.py` (also
  `/opt/campaigns/gpu_bench/evaluator.py` in the image)
* Offline: `HF_HUB_OFFLINE=1`, no dataset download, no `~/.cache/autoresearch`
* `required_vram: 8`
* CUDA RMSNorm (hidden 4096) and a 1024×1024 matmul when `torch.cuda` is
  available; CPU fallback for CI smoke tests
* Deterministic correctness-gated `speedup` so TRAIN and independent VERIFY
  receipts match; wall-clock times are extra receipt fields

Standalone local coordinator (no public coordinator endpoint):

```bash
PYTHONPATH=worker python3 -m nosana launch --local --preset gpu-bench --dry-run
```

Live posting still requires `NOSANA_DRY_RUN=0`, `NOSANA_MARKET`, and
`NOSANA_WALLET`. Presets pin the published `v1.0.1` GPU digest. The
`gpu-bench` campaign timeout is 1200 seconds so a cold PyTorch CUDA pull
on a remote node can finish.

A live mainnet `gpu-bench` run on two independent RTX 3060 Ti nodes
completed `VERIFIED`:

* TRAIN: `3EoRckgRhgvKzMHx75BRzAm24wQecthxH4QySiS1WWuR`
* VERIFY: `CSEi6WHGFV4EcYU6gYnNiNWQBhj7mN8o7wLg42jWxqfh`

```bash
export NOSANA_DRY_RUN=0
export NOSANA_NETWORK=mainnet
export NOSANA_MARKET=nvidia-3060    # or nvidia-4060
export NOSANA_WALLET="$HOME/.nosana/nosana_key.json"
PYTHONPATH=worker python3 -m nosana launch --local --preset gpu-bench
```

The live entry (`worker/nosana_entry.py`) decodes `SCDO_DIFF_B64`, checks
`SCDO_DIFF_SHA256`, runs the existing track adapter, and prints
`SCDO_RECEIPT` / `SCDO_METRIC` lines with `dry_run: false`. With neither
`SCDO_LIVE` nor `SCDO_SIMULATE` the process exits 2.

## Live opt-in

Live posting requires all of:

* `NOSANA_DRY_RUN=0`
* `NOSANA_MARKET` (slug or address from `nosana market list`)
* `NOSANA_WALLET` (path to a keypair file)

```bash
export NOSANA_DRY_RUN=0
export NOSANA_NETWORK=devnet          # or mainnet
export NOSANA_MARKET=nvidia-3060
export NOSANA_WALLET="$HOME/.nosana/nosana_key.json"
export NOSANA_CLI=nosana
PYTHONPATH=worker python3 -m nosana post --file train.json
PYTHONPATH=worker python3 -m nosana status --job <nosana-job-id>
PYTHONPATH=worker python3 -m nosana logs --job <nosana-job-id> --definition train.json
```

`post` runs `nosana job post --file … --market … --timeout … --format json`.
`--wait` is not passed; the bridge polls `nosana job get` and collects
logs. If `NOSANA_RPC_URL` is set, every CLI invocation also passes `--rpc`.

### `@nosana/cli` 1.0.133 mainnet notes

* Job definitions omit `ops[].args.shm_size` by default. CLI 1.0.133's
  schema validator rejects that field. Set `track_config.shm_size` only
  when posting with a CLI that accepts it.
* Track config is posted as `SCDO_TRACK_CONFIG_B64` (base64 JSON) and as
  raw `SCDO_TRACK_CONFIG`. The live entry prefers the base64 value because
  Nosana env serialization can mangle JSON quotes.
* `--format json` still prints lines such as `Using default solana RPC`
  and `retrieving job...`. The dispatcher extracts the JSON object from
  that mixed stdout.
* If `job post` returns a `transaction_id` without a job address, or the
  CLI crashes on non-TTY `moveCursor` / `clearLine` after the transaction
  lands, the job account is resolved with Solana `getTransaction`
  (`jsonParsed`; first account of the `nosJ…` program instruction).
* CLI 1.0.133 has no `job logs` subcommand, and `job download <ipfs>`
  rejects `--wallet`. Log collection falls back to
  `https://api.nosana.com/jobs/<job>` (`ipfsResult`) and the gateways
  `https://nosana.mypinata.cloud/ipfs/`, `https://ipfs.nosana.io/ipfs/`,
  and `https://gateway.pinata.cloud/ipfs/`, then joins
  `opStates[].logs[].log`.
* CLI 1.0.133 still depends on `@nosana/sdk` 0.4.x. That SDK's `list`
  instruction layout can disagree with the current on-chain jobs program.
  `job post` itself succeeded on the verified mainnet run above; if a
  future CLI release still fails at list, pin a working RPC with
  `NOSANA_RPC_URL` and keep the Solana `getTransaction` fallback.

## Coordinator bridge

```bash
export COORD_URL=http://127.0.0.1:8787
export NOSANA_WORKER_ID=nosana-bridge-a
export WORKER_OPERATOR=lab-a
# optional, for a coordinator that requires worker auth (PR #10):
# export COORD_WORKER_TOKEN=...
PYTHONPATH=worker python3 -m nosana bridge --once
BRIDGE_ONCE=1 PYTHONPATH=worker python3 -m nosana bridge
```

The bridge leases with `POST /api/v1/workers/lease`, builds the job
definition, executes dry-run or live, parses logs with the definition
`results` regexes, and submits a receipt that includes `backend`,
`nosana_job_id`, `node_id`, `definition_sha256`, and `dry_run`.

Use two worker ids / operators so VERIFY is not leased to the TRAIN worker.
The bridge also records the TRAIN `node_id` and retries VERIFY up to
`NOSANA_INDEPENDENCE_RETRIES` (default 3) when Nosana places it on the same
host. If it still matches, the receipt sets `independent_host: false`.

## Budget and retries

Caps come from the environment or `NOSANA_BUDGET_FILE`:

| Variable | Default | Meaning |
|---|---|---|
| `NOSANA_MAX_JOBS` | 100 | posts per campaign |
| `NOSANA_MAX_CONCURRENT` | 2 | in-flight posts per campaign |
| `NOSANA_MAX_SPEND` | 50 | estimated NOS/credits per campaign |
| `NOSANA_MAX_RETRIES` | 3 | bounded retries after post/timeout/dropout/parse failure |
| `NOSANA_ESTIMATED_NOS_PER_JOB` | 1.0 | spend estimate recorded per post |
| `NOSANA_LEDGER` | `./nosana-ledger.sqlite3` | local usage ledger |
| `NOSANA_BUDGET_FILE` | unset | JSON `{default, campaigns}` overrides |

Example budget file:

```json
{
  "default": {"max_jobs": 20, "max_concurrent": 2, "max_spend": 10, "max_retries": 3},
  "campaigns": {"7": {"max_jobs": 8, "max_spend": 4}}
}
```

```bash
PYTHONPATH=worker python3 -m nosana usage --campaign 7
```

That writes `nosana-usage-<campaign>.json`. When a cap is reached the bridge
refuses the next post and does not call the Nosana CLI.

Retries cover post failures, node dropouts, timeouts, and unparseable logs.
A partial run is never submitted as `status: "ok"`. After retries are
exhausted the bridge posts `status: "failed"` so the coordinator's existing
VERIFY re-enqueue path can run.

## Devnet runbook (pending funded wallet)

Live devnet/mainnet execution is **not** claimed by the dry-run demos. After
a funded wallet and published images exist:

1. Publish the GHCR images with `.github/workflows/publish-nosana-images.yml`, confirm the packages are Public, and pin the GPU `@sha256:` digest from the run summary.
2. `nosana market list` on devnet; set `NOSANA_MARKET`.
3. Point `NOSANA_WALLET` at the keypair path (never commit it).
4. Start the coordinator; run two bridge workers with different
   `NOSANA_WORKER_ID` / `WORKER_OPERATOR`.
5. Confirm TRAIN and VERIFY `node_id` values differ, receipts parse, and
   `nosana-usage-<campaign>.json` stays under the caps.
6. Compare one RTX 3060 coordinator-native receipt with the Nosana VERIFY
   receipt using the campaign `eps`. That comparison benchmark is still
   pending.

## Milestone 3 launcher, presets, and leaderboard

```bash
PYTHONPATH=worker python3 -m nosana presets
PYTHONPATH=worker python3 -m nosana launch --preset autoresearch --json
python3 tools/export_leaderboard.py --db coordinator.sqlite3 --campaign 1 --out-dir ./out
```

Built-in presets (`worker/nosana/presets/`):

| Preset | Track | Metric |
|---|---|---|
| `gpu-bench` | self-contained 8 GB CUDA RMSNorm/matmul | `speedup` maximize |
| `autoresearch` | nanochat / fixed-step PyTorch training | `val_bpb` minimize |
| `kernelbench` | CUDA/Triton kernel optimization | `speedup` maximize |
| `openevolve` | evolutionary code search | `score` maximize |

`launch` is dry-run unless `NOSANA_DRY_RUN=0`. Live mode still requires
`NOSANA_MARKET` and `NOSANA_WALLET`. Optional overrides: `--campaign-id`,
`--max-jobs`, `--max-spend`, `--market`, `--image`. Campaign registration
uses `COORD_ADMIN_TOKEN`; the bridge uses `COORD_WORKER_TOKEN` and
`COORD_VERIFY_WORKER_TOKEN`.

The exporter writes `leaderboard.json`, `leaderboard.md`, and
self-contained `leaderboard.html`. Dry-run rows stay labelled
`dry_run: true` and are not hardware-verified. See `docs/QUICKSTART.md`.

The published Nosana images bake `WORKER_ALLOW_HOST_EVALUATOR=1` and
`WORKER_ALLOW_UNSANDBOXED=1` because the container is the sandbox. A host
process that runs `nosana_entry.py` still needs those flags as an explicit
opt-in. Path allowlists and env allowlisting are unchanged.

## Milestone 2 evidence

Software controls in this tree: bounded retries/timeouts/dropout handling,
per-campaign job/concurrency/spend caps, usage export, node-ID logging, and
different-host VERIFY enforcement. Collect live evidence only after the
devnet runbook above: job ids, redacted logs, node ids, usage JSON, and the
coordinator leaderboard verdict. Until then, `examples/nosana_bridge_dry_run_demo.py`
is the offline acceptance path (`network_calls: 0`).
