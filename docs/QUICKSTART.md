# Five-minute quickstart

To join the live multi-GPU pool, use the public coordinator and the DiLoCo
watch worker. PyTorch CUDA is required for `diloco-gpt-mini-v1`.

```bash
export COORD_URL=https://scdo.com.au/autoresearch-pool
export COORD_WORKER_TOKEN='<wallet-or-operator-token>'
python3 worker/diloco_worker.py --coord-url "$COORD_URL" --watch --device auto
```

SCDO Wallet can mint that token with `POST /api/v1/wallet/challenge` and
`POST /api/v1/wallet/register`. Details: [`docs/DILOCO_TRAINING.md`](DILOCO_TRAINING.md).

The rest of this page stays on loopback, uses dry-run Nosana receipts, and never needs a
wallet, GPU, or NOS. Dry-run metrics are simulated.

The distributed GPU sharing model (who joins, how leases and VERIFY work, how
contribution credits and simulated SCDO accounting fit) is in
[`docs/GPU_SHARING.md`](GPU_SHARING.md). The shortest local demonstration of
that model is:

```bash
python3 examples/gpu_pool_demo.py
```

## 1. Run the tests

```bash
python3 -m unittest discover -s tests -v
```

## 2. Launch one preset campaign

The launcher validates a versioned preset, starts a temporary loopback
coordinator when `COORD_URL` is unset, registers the campaign, submits the
sample job, and runs TRAIN plus independent VERIFY through the Nosana bridge.

```bash
PYTHONPATH=worker python3 -m nosana presets
PYTHONPATH=worker python3 -m nosana launch --preset autoresearch --json
PYTHONPATH=worker python3 -m nosana launch --preset kernelbench
PYTHONPATH=worker python3 -m nosana launch --preset openevolve
PYTHONPATH=worker python3 -m nosana launch --local --preset gpu-bench --dry-run
```

Dry-run is the default (`NOSANA_DRY_RUN` unset or `1`). The report includes
`campaign_id`, `db_path`, `usage_path`, and `verdict`.

Optional overrides:

```bash
PYTHONPATH=worker python3 -m nosana launch \
  --preset kernelbench \
  --campaign-name kb-lab \
  --max-jobs 4 \
  --max-spend 4 \
  --image ghcr.io/scdo-mel/scdo-autoresearch-worker-gpu@sha256:3555b6ff347b9774d43da8b4a10bcd0a3f3ec03eaacbf2baaa56483821e36b96
```

To register against an already running coordinator:

```bash
export COORD_URL=http://127.0.0.1:8787
export COORD_ADMIN_TOKEN=...          # required when coordinator auth is on
export COORD_WORKER_TOKEN=...         # TRAIN worker
export COORD_VERIFY_WORKER_TOKEN=...  # independent VERIFY worker
PYTHONPATH=worker python3 -m nosana launch --preset autoresearch --coord-url "$COORD_URL"
```

## 3. Export the public leaderboard

```bash
python3 tools/export_leaderboard.py \
  --db /path/from/launch/coordinator.sqlite3 \
  --campaign 1 \
  --usage /path/from/launch/nosana-usage-1.json \
  --out-dir ./out
```

Or:

```bash
PYTHONPATH=worker python3 -m nosana leaderboard \
  --db /path/from/launch/coordinator.sqlite3 \
  --campaign 1 \
  --usage /path/from/launch/nosana-usage-1.json \
  --out-dir ./out
```

That writes `out/leaderboard.json`, `out/leaderboard.md`, and a
self-contained `out/leaderboard.html`. Each entry shows `submission_id`,
`track`, `metric_value`, `verdict` (`VERIFIED` / `MISMATCH` / `PENDING`),
`hardware_verified`, `backend`, `nosana_job_id`, `train_node_id`,
`verify_node_id`, `independent_host`, and `dry_run`. Simulated rows are
labelled `dry_run: true`.

## 4. Switch to live Nosana GPU runs

Live dispatch is refused unless all of these are set:

```bash
export NOSANA_DRY_RUN=0
export NOSANA_NETWORK=devnet          # or mainnet
export NOSANA_MARKET=nvidia-3060      # from `nosana market list`
export NOSANA_WALLET="$HOME/.nosana/nosana_key.json"
export NOSANA_IMAGE=ghcr.io/scdo-mel/scdo-autoresearch-worker-gpu@sha256:3555b6ff347b9774d43da8b4a10bcd0a3f3ec03eaacbf2baaa56483821e36b96
```

Publish the images with `.github/workflows/publish-nosana-images.yml`.
That workflow builds the CPU smoke-test image and the CUDA GPU image,
smoke-tests the CPU image, and on `main` or a `v*` tag pushes
`ghcr.io/scdo-mel/scdo-autoresearch-worker-cpu` and
`ghcr.io/scdo-mel/scdo-autoresearch-worker-gpu`. Pull requests build and
smoke-test only.

The `main` publish from commit `d3453951292284db38e23b46d56cd8ace0bbbde2`
(workflow run `50588573879`) produced:

* GPU: `ghcr.io/scdo-mel/scdo-autoresearch-worker-gpu@sha256:3555b6ff347b9774d43da8b4a10bcd0a3f3ec03eaacbf2baaa56483821e36b96`
  (SLSA attestation: `https://github.com/SCDO-MEL/scdo-autoresearch-pool/attestations/84106565`)
* CPU: `ghcr.io/scdo-mel/scdo-autoresearch-worker-cpu@sha256:6bc789c6f244ae74d22c41b17e5d4578c7fc067aeeb3bc3b7d533829aa053737`
  (SLSA attestation: `https://github.com/SCDO-MEL/scdo-autoresearch-pool/attestations/84106547`)

Verify SLSA build provenance:

```bash
gh attestation verify oci://ghcr.io/scdo-mel/scdo-autoresearch-worker-gpu@sha256:3555b6ff347b9774d43da8b4a10bcd0a3f3ec03eaacbf2baaa56483821e36b96 --owner SCDO-MEL
gh attestation verify oci://ghcr.io/scdo-mel/scdo-autoresearch-worker-cpu@sha256:6bc789c6f244ae74d22c41b17e5d4578c7fc067aeeb3bc3b7d533829aa053737 --owner SCDO-MEL
```

The built-in presets already pin the GPU digest. `NOSANA_IMAGE` or
`--image` can override that pin.

```bash
docker pull ghcr.io/scdo-mel/scdo-autoresearch-worker-gpu@sha256:3555b6ff347b9774d43da8b4a10bcd0a3f3ec03eaacbf2baaa56483821e36b96
python3 coordinator/app.py
PYTHONPATH=worker python3 -m nosana launch --preset autoresearch --coord-url http://127.0.0.1:8787
```

`--market` alone does not enable live posting. See `docs/NOSANA.md` for
image build, GHCR publish, budget caps, and the pending live-evidence
checklist.

Host workers still need `WORKER_ALLOW_HOST_EVALUATOR=1` for kernelbench and
openevolve evaluators, and `WORKER_ALLOW_UNSANDBOXED=1` for native
autoresearch. Those flags are baked into the Nosana worker images because
the container is the sandbox.

For a live 8 GB Nosana `nvidia-3060` / `nvidia-4060` job, use the
self-contained `gpu-bench` preset (`docs/NOSANA.md`). It does not need a
Hugging Face download or the classic autoresearch checkout.
