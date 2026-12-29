# DiLoCo multi-miner collaborative training

DiLoCo (Distributed Low-Communication) lets several consumer GPUs train one
causal language model together without shipping a gradient on every step.
Each miner runs `H` inner AdamW or SGD steps on a local shard, then sends a
single compressed pseudo-gradient. The coordinator averages accepted deltas
and applies an outer Nesterov momentum update.

This path sits beside the existing independent TRAIN/VERIFY pool. It does
not change campaign, lease, receipt, or contribution-read behaviour.

Public HTTPS base URL (nginx strips the prefix before the loopback
coordinator):

```
https://scdo.com.au/autoresearch-pool
```

The coordinator process stays on `127.0.0.1`. See
[`WORKER_INGRESS.md`](WORKER_INGRESS.md). Never publish port `8788` or
`8787`.

## Why this fits 8–12 GB consumer GPUs

RTX 3060 / 4060 / 5060 / 5060 Ti cards cannot hold a datacentre-scale
synchronous data-parallel job. DiLoCo keeps WAN traffic to one payload per
miner per round:

| GPU | Typical VRAM | Role in this MVP |
|---|---|---|
| RTX 3060 | 12 GB | Home miner; inner loop on the assigned shard |
| RTX 4060 | 8 GB | Same protocol; smaller device batch if a larger LM is swapped in |
| RTX 5060 / 5060 Ti | 8–16 GB | Same join / delta contract |

The default model is `diloco-char-lm-v1`, a compact causal character LM
whose flattened parameter vector fits in the coordinator's 1 MiB body cap
after float16 + zlib + base64. Inner work stays on the miner. The WAN hop
is the join response (checkpoint + hyperparameters) and one delta POST.

`diloco-gpt-mini-v1` is the GPU path: a byte-level causal Transformer
(vocab 256, context 256, d_model 256, 6 layers, 4 heads, ~4.87M
parameters, ~9.3 MB float16). Checkpoints and pseudo-gradients travel as
raw `float16+zlib` bytes on dedicated `.bin` routes. JSON endpoints keep
the 1 MiB cap.

`H` (`inner_steps`) is typically 50–200. Slow cards are not penalised: a
round waits for `min_participants` accepted deltas, not for wall-clock
parity.

## Architecture

```
  SCDO Wallet / Judge Dashboard          miners (8-12 GB GPUs)
           | GET status / round                    | join / delta
           v                                       v
     HTTPS ingress  --->  coordinator (loopback)  <---  diloco_worker.py
                               | SQLite
                               | diloco_rounds / participants / deltas
                               v
                     contributions ledger (kind=DILOCO)
                               |
                               v
              PoolContributionRegistry snapshot  -->  PoolRewardDistributor
```

1. The operator creates a campaign, then opens a DiLoCo round on loopback
   with `COORD_ADMIN_TOKEN`.
2. Each miner joins with its worker token. The coordinator binds
   `worker_id` / `operator` and returns a deterministic shard, seed range,
   hyperparameters, and the current checkpoint. The preferred shard is
   `sha256(round_id:worker_id)`; if that shard is already taken, the
   coordinator probes the next free shard so concurrent miners stay distinct.
3. The miner trains `inner_steps` on that shard and submits
   `delta = theta_0 - theta_H`.
4. When `min_participants` valid deltas are stored, the coordinator
   auto-aggregates. An operator can also POST the admin aggregate route on
   loopback.
5. Accepted miners receive step credits on the existing `contributions`
   ledger (`kind=DILOCO`). Char-LM rounds stay `VERIFIED` after coordinator
   eval. Blob rounds are `VERIFIED` only when the coordinator itself
   evaluates the new checkpoint (`loss_source=coordinator_eval`). If
   PyTorch is absent, `global_val_loss` stays null, `loss_source` is
   `unavailable`, and credits are `PENDING` with reason
   `coordinator eval unavailable`. Those rows flow into
   `GET /api/v1/contributions/{campaign_id}`,
   `PoolContributionRegistry` snapshots, and `PoolRewardDistributor`
   pro-rata payouts.

Outer update (Nesterov):

```
mean_delta = average(clip(delta_i))
momentum   = outer_momentum * momentum + mean_delta
theta      = theta - outer_lr * (mean_delta + outer_momentum * momentum)
```

Default outer hyperparameters depend on the model. Omit `outer_lr` and
`outer_momentum` to use these values; an explicit request body still
overrides them.

| Model | Default `outer_lr` | Default `outer_momentum` |
|---|---|---|
| `diloco-char-lm-v1` | `0.7` | `0.9` |
| `diloco-gpt-mini-v1` | `0.3` | `0.5` |

Live 4-GPU CUDA rounds on `diloco-gpt-mini-v1` (`inner_steps=40`,
`min_participants=4`) overshot with the char-LM defaults `0.7 / 0.9`.
The tuned GPT defaults `0.3 / 0.5` kept validation loss decreasing every
round.

Campaign 8 (`scdo-diloco-gpt-mini-tuned`) completed 15 chained rounds
(`round_index 0..14`) on four heterogeneous consumer GPUs
(`RTX 3060 12 GB`, `RTX 4060 8 GB`, `RTX 5060 8 GB`, `RTX 5060 Ti 8 GB`).
Campaign 8 published two validation-loss series. They measure different
quantities and must not be mixed:

- Coordinator public `/api/v1/diloco/status` series (`2.3071` →
  `0.2560`): mean worker-reported `local_val_loss` from the legacy
  pre-PR#41 rounds.
- ASUS CUDA exact evaluation (`3.0978` → `0.2399`): independent CUDA
  evaluation across the Campaign 8 checkpoints.

Campaign 8 issued `2,400` total DiLoCo credits across 15 rounds; live
DiLoCo campaigns together issued `3,680` verified pool credits. On-chain
`PoolContributionRegistry` snapshot #2
(`0x976f49FC6BEFc4ceEFEF501c8eBBD72C93e1f87B`) at block `618120`, tx
`0xc0c812702783a806ffd398976ca8d1d61ed614fbdbcec3265bd1b7e23e63a845`
recorded `2,080` credits across 4 workers because it was captured before
the final 2 rounds completed.

PR #41 added coordinator-side verification. `DILOCO_VERIFY_MODE`
defaults to `shadow` (record only). GPT mini workers may opt in to
`int8-zlib` blockwise deltas with `DILOCO_DELTA_ENCODING=int8-zlib`;
the default remains `f16-zlib`, and mixed encodings can share a round.

Rejected deltas never enter the mean: NaN/Inf, SHA-256 mismatch, oversized
payloads, L2 norm above `max_delta_norm`, and a second submit from the same
`(round_id, worker_id)`.

## Auth and public exposure

| Route | Auth | Public nginx |
|---|---|---|
| `GET /dashboard` | none | proxied GET |
| `POST /api/v1/admin/diloco/rounds` | `COORD_ADMIN_TOKEN` | `404` (`/api/v1/admin/` is blocked) |
| `POST /api/v1/admin/diloco/rounds/{id}/aggregate` | `COORD_ADMIN_TOKEN` | `404` |
| `GET /api/v1/diloco/status` | none | proxied GET |
| `GET /api/v1/diloco/rounds/{id}` | none | proxied GET |
| `GET /api/v1/diloco/rounds/{id}/checkpoint.bin` | none (public read) | proxied GET |
| `POST /api/v1/diloco/rounds/{id}/join` | worker token | proxied POST if a credential header is present |
| `POST /api/v1/diloco/rounds/{id}/delta` | worker token | proxied POST if a credential header is present |
| `POST /api/v1/diloco/rounds/{id}/delta.bin` | worker token | proxied POST if a credential header is present |
| `POST /api/v1/wallet/challenge` | none | proxied POST |
| `POST /api/v1/wallet/register` | none | proxied POST |

Admin calls belong on the coordinator host (`http://127.0.0.1:8788`). The
public Wallet panel and Judge Dashboard only need the GET routes.

Worker tokens use `Authorization: Bearer` or `X-API-Key`, matching the rest
of the coordinator. Static `COORD_WORKER_TOKENS`, wallet-enrolled tokens
from `POST /api/v1/auth/enroll`, and one-click tokens from
`POST /api/v1/wallet/register` all work. A client cannot join or submit as
another `worker_id` or `payout_address`.

## API contract for SCDO Wallet

Prefix every path with `https://scdo.com.au/autoresearch-pool` when calling
through the public site. nginx must strip that prefix before
`127.0.0.1:8788`.

### Create a round (operator, loopback)

```bash
curl -sS -X POST http://127.0.0.1:8788/api/v1/admin/diloco/rounds \
  -H "Authorization: Bearer ${COORD_ADMIN_TOKEN}" \
  -H "Content-Type: application/json" \
  -d '{
    "campaign_id": 1,
    "round_index": 0,
    "model_id": "diloco-char-lm-v1",
    "inner_steps": 80,
    "min_participants": 2,
    "outer_lr": 0.7,
    "outer_momentum": 0.9,
    "max_delta_norm": 25.0,
    "base_checkpoint_sha256": "<optional current checkpoint hash>"
  }'
```

`round_index` must be the next integer for that campaign (starting at 0).
Only one `OPEN` round per campaign is allowed. If `base_checkpoint_sha256`
is omitted, the coordinator fills in the current global checkpoint.
If `outer_lr` or `outer_momentum` is omitted, the coordinator uses the
model defaults in the table above (`0.7 / 0.9` for `diloco-char-lm-v1`).

### Aggregate (operator, loopback)

Auto-aggregation runs when enough accepted deltas arrive. Manual trigger:

```bash
curl -sS -X POST http://127.0.0.1:8788/api/v1/admin/diloco/rounds/1/aggregate \
  -H "Authorization: Bearer ${COORD_ADMIN_TOKEN}"
```

The response records `next_checkpoint_sha256`, `global_val_loss`, and the
credits issued to accepted workers. Aggregation also stores coordinator
witness fields: per-delta `peer_cosine`, `verify_flags`, and
`verify_verdict`, plus round `loss_source`, `base_val_loss`,
`noise_floor`, `round_confidence`, `regression`, and `verify_verdict`.
`DILOCO_VERIFY_MODE` defaults to `shadow` (record only). `enforce`
excludes `SUSPECT` deltas from the mean only when the remaining count
still meets `min_participants`. Submit routes never reject a stored
delta for these checks, and a loss regression never rolls the checkpoint
back.

### Public status (Wallet / Judge Dashboard)

```bash
curl -sS https://scdo.com.au/autoresearch-pool/api/v1/diloco/status
```

Returns `active_rounds`, `recent_rounds`, participant counts,
`global_val_loss_progression`, and `total_diloco_credits`.
The coordinator also serves a read-only HTML dashboard at `GET /dashboard`
(and `GET /` on loopback). The page fetches the public status JSON and
renders API fields with `textContent`.

```bash
curl -sS https://scdo.com.au/autoresearch-pool/api/v1/diloco/rounds/1
```

Returns round config, shard assignments, delta receipts (`payload_sha256`,
`delta_l2_norm`, `local_val_loss`, `status`, `reason`), and aggregated
checkpoint metadata. Raw parameter vectors are not published on this GET.

### Wallet one-click registration (SCDO Wallet sidecar)

`scdowallet` 3.1.73 can mint a worker token without pasting
`COORD_WORKER_TOKEN`. The coordinator stays stdlib-only: EIP-191
`personal_sign` recovery uses the checked-in pure-Python Keccak-256 and
secp256k1 helpers.

1. `POST /api/v1/wallet/challenge` with `{"payout_address":"0x..."}`.
   The coordinator normalizes the 20-byte address, stores a 5-minute
   single-use challenge in `wallet_challenges`, and returns:

```json
{
  "challenge_id": "...",
  "payout_address": "0x...",
  "message": "SCDO Autoresearch Pool Worker Registration\nAddress: 0x...\nNonce: ...\nExpires: ...",
  "expires_at": "2026-12-28T00:05:00Z"
}
```

2. The wallet `personal_sign`s the exact `message` (EIP-191:
   `\x19Ethereum Signed Message:\n<len><message>`). Recovery accepts
   `v` in `{0,1}` and `{27,28}`.

3. `POST /api/v1/wallet/register` with
   `{"payout_address":"0x...","challenge_id":"...","signature":"0x..."}`.
   Optional `label` / `device_name` are ignored for identity. The
   coordinator consumes the challenge, recovers the signer, and returns
   a Bearer token once:

```json
{
  "worker_id": "wallet-<first-10-hex>",
  "operator": "wallet-<first-10-hex>",
  "payout_address": "0x...",
  "token": "scdo_w_...",
  "coord_url": "https://scdo.com.au/autoresearch-pool"
}
```

SQLite table `wallet_worker_tokens` stores only the SHA-256 digest of
the token. Re-registering the same wallet rotates the token. Challenge
and register are rate-limited per client IP and payout address. These
routes are public and must not live under `/api/v1/admin/`.

When `COORD_AUTH_REQUIRED=1`, join and submit accept static worker
tokens and active `wallet_worker_tokens`. A wallet token is bound to
its `worker_id` and `payout_address`; spoofed values return HTTP 403.

### Join and submit (miner)

```bash
export COORD_URL=https://scdo.com.au/autoresearch-pool
export COORD_WORKER_TOKEN='<worker-token-from-operator>'
export WORKER_ID=asus-3060
export WORKER_OPERATOR=ying

python3 worker/diloco_worker.py --coord-url "$COORD_URL"
```

Join:

`POST /api/v1/diloco/rounds/{round_id}/join`

```json
{"worker_id": "asus-3060", "operator": "ying"}
```

The coordinator overwrites identity from the worker token. The response
includes `shard_id`, `seed`, `seed_start`, `seed_end`, `inner_steps`,
`inner_lr`, `optimizer`, `max_delta_norm`, `base_checkpoint_sha256`, and a
compressed `checkpoint` the miner must load as `theta_0`.

Delta:

`POST /api/v1/diloco/rounds/{round_id}/delta`

```json
{
  "worker_id": "asus-3060",
  "operator": "ying",
  "steps_completed": 80,
  "local_val_loss": 2.61,
  "delta_l2_norm": 11.14,
  "delta": {
    "encoding": "f16-zlib-b64",
    "n": 2603,
    "payload_b64": "<base64 zlib float16 vector>",
    "payload_sha256": "<sha256 of the compressed bytes>"
  }
}
```

`steps_completed` must equal the round `inner_steps`. `delta_l2_norm` must
match the decoded vector. One submission is allowed per miner per round.

### `diloco-gpt-mini-v1` binary transport

Create the round with `"model_id": "diloco-gpt-mini-v1"`. If `n_shards` is
omitted, the coordinator uses `max(min_participants, 4)` so four home
miners receive four distinct shards. If `outer_lr` or `outer_momentum` is
omitted, the coordinator uses the tuned GPT defaults `0.3` and `0.5`.
Join still returns JSON, but the checkpoint field is metadata plus
`url=/api/v1/diloco/rounds/{id}/checkpoint.bin`. The miner downloads:

```bash
curl -sS -D - -o checkpoint.bin \
  "$COORD_URL/api/v1/diloco/rounds/1/checkpoint.bin"
```

The response body is compressed float16+zlib tensor bytes.
`X-Checkpoint-Sha256` matches `base_checkpoint_sha256`. After inner
training, POST `delta.bin` as `application/octet-stream`. The default
delta codec is `f16-zlib`. Set `DILOCO_DELTA_ENCODING=int8-zlib` or
`--delta-encoding int8-zlib` to upload symmetric per-block absmax int8
values with float16 scales. The coordinator accepts both encodings in
the same round.

| Header | Meaning |
|---|---|
| `X-Steps-Completed` | must equal `inner_steps` |
| `X-Local-Val-Loss` | miner validation loss |
| `X-Delta-Sha256` | SHA-256 of the compressed body |
| `X-Device` / `X-Gpu-Name` | `cuda` or `cpu`, device name |
| `X-Peak-Vram-Mb` / `X-Tokens-Per-Sec` | GPU telemetry |

Coordinator verification knobs (all optional):

| Variable | Default | Meaning |
|---|---|---|
| `DILOCO_VERIFY_MODE` | `shadow` | `shadow` records verdicts; `enforce` can drop `SUSPECT` deltas |
| `DILOCO_DELTA_ENCODING` | `f16-zlib` | GPT mini worker upload codec; `int8-zlib` is opt-in |
| `DILOCO_MIN_PEER_COSINE` | `0.0` | flag a delta whose cosine to the other-delta mean is below this |
| `DILOCO_NORM_OUTLIER_RATIO` | `5.0` | flag `delta_l2_norm > ratio * median_norm` |
| `DILOCO_REGRESSION_ABS` | `0.0` | extra absolute margin for the informational `regression` bit |

`COORD_DILOCO_MAX_BLOB_BYTES` defaults to 32 MiB. On the public site the
matching nginx setting is:

```
location ~ ^/autoresearch-pool/api/v1/diloco/ {
    client_max_body_size 32m;
}
```

The checked-in coordinator template keeps the server-wide JSON cap at
1 MiB and sets `client_max_body_size 32m;` on
`/api/v1/diloco/rounds/{id}/delta.bin` (nginx strips the public prefix
before the loopback coordinator). Blobs are stored under
`<db_dir>/diloco_blobs/<sha256>.bin`. SQLite keeps only receipts and
SHA-256 pointers.

Worker:

```bash
python3 worker/diloco_worker.py --coord-url "$COORD_URL" --device auto
```

`--device auto` (default) uses CUDA when `torch.cuda.is_available()`,
otherwise CPU with a log line. A `diloco-gpt-mini-v1` round on a machine
without PyTorch fails with a clear error.

The wallet sidecar keeps the worker alive with `--watch`:

```bash
export COORD_WORKER_TOKEN='scdo_w_...'
export WORKER_ID=wallet-f39fd6e51a
export WORKER_OPERATOR=wallet-f39fd6e51a
export WORKER_PAYOUT_ADDRESS=0xf39fd6e51aad88f6f4ce6ab8827279cfffb92266

python3 worker/diloco_worker.py --coord-url "$COORD_URL" --watch \
  --poll-interval 10 --device auto --payout-address "$WORKER_PAYOUT_ADDRESS"
```

`--poll-interval` is seconds (default `10.0`, minimum `1.0`).
`--max-rounds` defaults to `0` (unlimited) and is useful in tests.
`--max-round-retries` defaults to `3` and bounds retries of one `OPEN`
round after a transient failure. The worker polls
`GET /api/v1/diloco/status` and trains each new `OPEN` round. Only a
successful submit (`200`) or an already-submitted `409` increments the
`--max-rounds` counter. Timeouts, connection errors, HTTP 5xx, and
HTTP 408/429 leave the round eligible for the next poll while it stays
`OPEN`. After `--max-round-retries` failed attempts, or a non-retryable
4xx (`400`/`401`/`403`/`404`/`409`), the worker marks that round seen
and continues. Blob download and upload use a 120s HTTP timeout.
`--watch` returns exit code `0` after `--max-rounds` completed rounds
or a clean `SIGINT` / `SIGTERM`, and `1` if it stops without completing
`--max-rounds`. Transient HTTP errors emit a structured error line and
keep running. `SIGINT` / `SIGTERM` stop the loop so the sidecar can
shut the process down cleanly.

Each completed or failed round prints one stdout line:

```
SCDO_DILOCO: {"device":"cpu","elapsed_s":1.2,"event":"completed","local_val_loss":2.5,"peak_vram_mb":0.0,"round_id":1,"status":"submitted","submit_status":200,"tokens_per_sec":null}
```

Idle polls emit `{"event":"idle",...}` and startup emits
`{"event":"watching",...}` so the wallet UI can show live status.

## Credits

Each accepted miner receives `inner_steps` credit units when the round
aggregates. Example: two miners, `inner_steps=80`, two completed rounds →
160 credits each. Read them from:

```bash
curl -sS https://scdo.com.au/autoresearch-pool/api/v1/contributions/1
```

Snapshot and payout tools already consume this ledger. DiLoCo does not
broadcast a chain transaction.

## Local CPU smoke path

CI has no GPU and no PyTorch. The worker falls back to the stdlib causal
LM:

```bash
python3 coordinator/app.py
# create a campaign, then on another shell:
python3 - <<'PY'
# operator creates the round on loopback with COORD_ADMIN_TOKEN
PY
COORD_URL=http://127.0.0.1:8787 WORKER_ID=miner-a WORKER_OPERATOR=op-a \
  python3 worker/diloco_worker.py --round-id 1
```

When PyTorch CUDA is installed, the same worker trains the identical
parameter layout on the GPU and still submits the stdlib-compatible
delta.

## Limits

- Default model is the compact char-LM used for WAN-safe consumer rounds
  and CI. `diloco-gpt-mini-v1` uses binary blobs capped by
  `COORD_DILOCO_MAX_BLOB_BYTES` (default 32 MiB).
- Char-LM checkpoints stay in coordinator SQLite. GPT mini tensors live
  under `<db_dir>/diloco_blobs/` and are never stored as multi-MB SQLite
  blobs.
- nginx blocks `/api/v1/admin/` on the public listener. Round creation
  stays an operator action on loopback.
- Receipts remain unsigned, same as TRAIN/VERIFY. Protect worker tokens.
