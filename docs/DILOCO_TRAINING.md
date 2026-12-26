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
5. Accepted miners receive verified step credits on the existing
   `contributions` ledger (`kind=DILOCO`, `status=VERIFIED`). Those rows
   flow into `GET /api/v1/contributions/{campaign_id}`,
   `PoolContributionRegistry` snapshots, and `PoolRewardDistributor`
   pro-rata payouts.

Outer update (Nesterov):

```
mean_delta = average(clip(delta_i))
momentum   = outer_momentum * momentum + mean_delta
theta      = theta - outer_lr * (mean_delta + outer_momentum * momentum)
```

Rejected deltas never enter the mean: NaN/Inf, SHA-256 mismatch, oversized
payloads, L2 norm above `max_delta_norm`, and a second submit from the same
`(round_id, worker_id)`.

## Auth and public exposure

| Route | Auth | Public nginx |
|---|---|---|
| `POST /api/v1/admin/diloco/rounds` | `COORD_ADMIN_TOKEN` | `404` (`/api/v1/admin/` is blocked) |
| `POST /api/v1/admin/diloco/rounds/{id}/aggregate` | `COORD_ADMIN_TOKEN` | `404` |
| `GET /api/v1/diloco/status` | none | proxied GET |
| `GET /api/v1/diloco/rounds/{id}` | none | proxied GET |
| `POST /api/v1/diloco/rounds/{id}/join` | worker token | proxied POST if a credential header is present |
| `POST /api/v1/diloco/rounds/{id}/delta` | worker token | proxied POST if a credential header is present |

Admin calls belong on the coordinator host (`http://127.0.0.1:8788`). The
public Wallet panel and Judge Dashboard only need the GET routes.

Worker tokens use `Authorization: Bearer` or `X-API-Key`, matching the rest
of the coordinator. Static `COORD_WORKER_TOKENS` and wallet-enrolled tokens
from `POST /api/v1/auth/enroll` both work. A client cannot join or submit as
another `worker_id`.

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

### Aggregate (operator, loopback)

Auto-aggregation runs when enough accepted deltas arrive. Manual trigger:

```bash
curl -sS -X POST http://127.0.0.1:8788/api/v1/admin/diloco/rounds/1/aggregate \
  -H "Authorization: Bearer ${COORD_ADMIN_TOKEN}"
```

The response records `next_checkpoint_sha256`, `global_val_loss`, and the
credits issued to accepted workers.

### Public status (Wallet / Judge Dashboard)

```bash
curl -sS https://scdo.com.au/autoresearch-pool/api/v1/diloco/status
```

Returns `active_rounds`, `recent_rounds`, participant counts,
`global_val_loss_progression`, and `total_diloco_credits`.

```bash
curl -sS https://scdo.com.au/autoresearch-pool/api/v1/diloco/rounds/1
```

Returns round config, shard assignments, delta receipts (`payload_sha256`,
`delta_l2_norm`, `local_val_loss`, `status`, `reason`), and aggregated
checkpoint metadata. Raw parameter vectors are not published on this GET.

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
  and CI. A larger LM needs a matching `model_id` and a body-size review.
- Checkpoints are coordinator-local SQLite state, not an object store.
- nginx blocks `/api/v1/admin/` on the public listener. Round creation
  stays an operator action on loopback.
- Receipts remain unsigned, same as TRAIN/VERIFY. Protect worker tokens.
