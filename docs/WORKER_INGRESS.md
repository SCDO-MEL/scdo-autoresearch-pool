# Authenticated HTTPS worker ingress

Remote GPU contributors reach the coordinator through TLS. The coordinator
process itself stays on loopback and does not terminate TLS.

**Never expose port `8788` (or the default `8787`) directly.** Bind
`COORD_HOST=127.0.0.1` and publish only the nginx HTTPS listener.

The production template in this repository is
[`deploy/nginx/scdo-coordinator.conf`](../deploy/nginx/scdo-coordinator.conf).
It proxies `https://coord.example` to `127.0.0.1:8788`.

## Coordinator auth

Loopback development may omit tokens. Any reverse-proxied coordinator must
set both:

| Variable | Who uses it | What it unlocks |
|---|---|---|
| `COORD_ADMIN_TOKEN` | Campaign operator | `POST /api/v1/campaigns`, `POST /api/v1/jobs`, `GET /api/v1/verifications/pending`, `POST /api/v1/admin/tokens/revoke`, loopback `POST /api/v1/admin/diloco/rounds` and `POST /api/v1/admin/diloco/rounds/{id}/aggregate` |
| `COORD_WORKER_TOKENS` | JSON map of worker token → `{worker_id, operator}` | `POST /api/v1/workers/register`, `POST /api/v1/workers/lease`, `POST /api/v1/jobs/{id}/result`, `POST /api/v1/diloco/rounds/{id}/join`, `POST /api/v1/diloco/rounds/{id}/delta`, `POST /api/v1/diloco/rounds/{id}/delta.bin` |
| Wallet enrollment (no shared token) | SCDO Wallet `personal_sign` | `POST /api/v1/auth/challenge`, `POST /api/v1/auth/enroll` |

Workers send the matching secret as `COORD_WORKER_TOKEN`. Admin and worker
calls use `Authorization: Bearer <token>` or `X-API-Key`. When auth is on,
the coordinator binds `worker_id` and `operator` to the token; a client
cannot register or lease as someone else.

Tokens stay in the process environment. Do not commit them, write them into
nginx, or put them in worker images.

```bash
export COORD_HOST=127.0.0.1
export COORD_PORT=8788
export COORD_ADMIN_TOKEN="$(python3 -c 'import secrets; print(secrets.token_hex(32))')"
export COORD_WORKER_TOKENS='{"'"$(python3 -c 'import secrets; print(secrets.token_hex(32))')"'": {"worker_id": "external-gpu-1", "operator": "contributor"}}'
python3 coordinator/app.py
```

`COORD_AUTH_REQUIRED=1` also forces auth. Configuring either token already
enables auth; `COORD_AUTH_REQUIRED=0` cannot weaken a process that has tokens.

Wallet self-enrollment is enabled whenever coordinator auth is active.
Set `COORD_WALLET_ENROLLMENT=0` to keep only operator-issued
`COORD_WORKER_TOKENS`. Existing static worker tokens keep working unchanged.

## What the coordinator does with proxy headers and prefixes

* Authentication is the Bearer / `X-API-Key` token only.
* `X-Forwarded-For`, `X-Real-IP`, and `X-Forwarded-Proto` are ignored. nginx
  may set them for access logs; they are not an allowlist.
* Request paths are exact: `/healthz` and `/api/v1/...`. There is no
  path-prefix strip. If a public URL uses a prefix, nginx must remove it
  before `proxy_pass`.
* Bodies larger than `COORD_MAX_BODY_BYTES` (default 1 MiB) return HTTP 413.
  Candidate diffs are capped at `COORD_MAX_DIFF_BYTES` (default 512 KiB).

Public reads (`GET /healthz`, `GET /dashboard`, `/api/v1/pool`, `/leaderboard/{id}`,
`/export/{id}`, `/contributions/{id}`, `/settlement/{id}`,
`/api/v1/diloco/status`, `/api/v1/diloco/rounds/{id}`,
`/api/v1/diloco/rounds/{id}/checkpoint.bin`, `/api/v1/eval/status`,
`GET /v1/models`) stay
unauthenticated, matching the coordinator. `POST /v1/chat/completions`
requires a Worker / Wallet Bearer token. Loopback `GET /` serves the
same read-only dashboard. Public nginx still returns 404 for `/`. Wallet challenge and enroll
(`POST /api/v1/auth/challenge`, `POST /api/v1/auth/enroll`) are also public
at nginx; the coordinator rate-limits them and verifies the wallet
signature. Worker register / lease / result / DiLoCo join / delta /
eval task list / eval submit and pending VERIFY reads require a credential
header at nginx and a valid token at the coordinator. `/api/v1/admin/`
returns `404` on the public listener; DiLoCo round creation, aggregation,
eval task creation, and token revocation stay on loopback.
See [`DILOCO_TRAINING.md`](DILOCO_TRAINING.md).

## nginx

Copy [`deploy/nginx/scdo-coordinator.conf`](../deploy/nginx/scdo-coordinator.conf)
into the nginx `http` context (`conf.d` or `sites-enabled`). The file
defines `map` and `limit_req_zone` directives, so it cannot be included
from inside a `server` block. Replace `coord.example` and the certificate
paths, then reload nginx. Confirm the coordinator is listening only on
loopback:

```bash
ss -lntp | grep 8788
# expect 127.0.0.1:8788, never 0.0.0.0:8788
curl -sS https://coord.example/healthz
```

The template sets TLS 1.2+, a 1 MiB body cap, short timeouts, separate
read/write rate limits, and `limit_except` so GET routes cannot be posted
and POST routes cannot be fetched. Unknown paths return 404.
`POST /api/v1/diloco/rounds/{id}/delta.bin` raises
`client_max_body_size` to 32 MiB so `diloco-gpt-mini-v1` checkpoints fit;
JSON routes stay at 1 MiB.

## External GPU contributor

The operator issues one worker token per `worker_id` and sends it out of
band. The contributor never receives `COORD_ADMIN_TOKEN`.

Register:

```bash
export COORD_URL=https://coord.example
export COORD_WORKER_TOKEN='<worker-token-from-operator>'
export WORKER_ID=external-gpu-1
export WORKER_OPERATOR=contributor

curl -sS -X POST "$COORD_URL/api/v1/workers/register" \
  -H "Authorization: Bearer ${COORD_WORKER_TOKEN}" \
  -H "Content-Type: application/json" \
  -d '{
    "worker_id": "external-gpu-1",
    "operator": "contributor",
    "gpu_name": "NVIDIA GeForce RTX 3060",
    "vram_gb": 12,
    "tracks": ["autoresearch", "kernelbench", "openevolve"],
    "payout_address": "0xYourPublicScdoAddress"
  }'
```

Lease the next TRAIN or VERIFY job:

```bash
curl -sS -X POST "$COORD_URL/api/v1/workers/lease" \
  -H "Authorization: Bearer ${COORD_WORKER_TOKEN}" \
  -H "Content-Type: application/json" \
  -d '{
    "worker_id": "external-gpu-1",
    "operator": "contributor",
    "lease_seconds": 4200,
    "tracks": ["autoresearch", "kernelbench", "openevolve"]
  }'
```

The same worker process used on loopback talks HTTPS when `COORD_URL` is
the public ingress:

```bash
WORKER_ID=external-gpu-1 WORKER_OPERATOR=contributor \
WORKER_GPU_NAME='NVIDIA GeForce RTX 3060' WORKER_VRAM_GB=12 \
WORKER_PAYOUT_ADDRESS=0xYourPublicScdoAddress \
WORKER_TRACKS=autoresearch,kernelbench,openevolve \
COORD_URL=https://coord.example \
COORD_WORKER_TOKEN="$COORD_WORKER_TOKEN" \
AUTORESEARCH_REPO=/path/to/karpathy/autoresearch \
python3 worker/worker.py
```

`payout_address` is a public `0x` account. Never send a private key to the
coordinator.

## SCDO Wallet self-enrollment

SCDO Wallet users can enroll a GPU without a pre-shared worker token. The
public HTTPS entrypoint is `https://scdo.com.au/autoresearch-pool`. nginx
must strip that prefix before proxying to the loopback coordinator, because
the coordinator has no path-prefix support.

The wallet never receives `COORD_ADMIN_TOKEN` or a hardcoded
`COORD_WORKER_TOKENS` secret. It signs a short-lived challenge and receives
a one-time worker token.

### 1. Request a challenge

`POST /api/v1/auth/challenge`

```json
{
  "payout_address": "0xYourPublicScdoAddress",
  "worker_id": "wallet-gpu-1",
  "operator": "wallet-user"
}
```

`payout_address` must be a `0x` 20-byte hex account. Mixed-case values must
match EIP-55. `worker_id` and `operator` are 1–64 characters from
`A–Z a–z 0–9 . _ : -`.

Success `200`:

```json
{
  "challenge_id": "<opaque id>",
  "nonce": "<hex nonce>",
  "expires_at": 1770000000.0,
  "expires_at_iso": "2026-12-26T07:20:00Z",
  "chain_id": 5680,
  "message": "scdo-autoresearch-pool wants you to enroll a GPU worker.\n\nService: scdo-autoresearch-pool\nChain ID: 5680\nPayout address: 0x...\nWorker ID: wallet-gpu-1\nOperator: wallet-user\nNonce: ...\nExpires at: 2026-12-26T07:20:00Z"
}
```

The wallet must `personal_sign` the exact `message` string (EIP-191:
`"\x19Ethereum Signed Message:\n" + len(message) + message`). Challenges
expire after 5 minutes and are single-use.

### 2. Submit the signature

`POST /api/v1/auth/enroll`

```json
{
  "challenge_id": "<opaque id>",
  "payout_address": "0xYourPublicScdoAddress",
  "worker_id": "wallet-gpu-1",
  "operator": "wallet-user",
  "signature": "0x<65-byte r||s||v hex>"
}
```

Success `200` returns the raw worker token **once**:

```json
{
  "token": "<high-entropy worker token>",
  "worker_id": "wallet-gpu-1",
  "operator": "wallet-user",
  "payout_address": "0xyourpublicscdoaddress"
}
```

The coordinator stores only the SHA-256 digest of that token. Re-enrolling
the same `worker_id` rotates the token and revokes the previous one. Each
payout address may keep a small number of active tokens.

Use the returned token as `Authorization: Bearer <token>` on
`POST /api/v1/workers/register`, `/lease`, and `/jobs/{id}/result`. If
`payout_address` is omitted at register, the coordinator fills in the
enrolled wallet. A different `payout_address` is rejected with HTTP 403.

Expired, replayed, or mismatched challenges return HTTP 400 or 401.
Challenge and enroll are rate-limited per client IP and per payout address.

### 3. Operator revocation

`POST /api/v1/admin/tokens/revoke` requires `COORD_ADMIN_TOKEN` and accepts
`{"worker_id":"..."}`, `{"payout_address":"0x..."}`, and/or
`{"token_sha256":"..."}`. It revokes matching rows in both
`enrolled_worker_tokens` and `wallet_worker_tokens`. Call it on
loopback or through an SSH tunnel. The public nginx template returns 404
for `/api/v1/admin/`.

Wallet inference worker routes (`PUT /api/v1/inference/devices/{id}`,
heartbeat, lease, complete, account, disable) are proxied with a worker
Bearer token. Job enqueue stays admin-authenticated. See
[`docs/INFERENCE_M1.md`](INFERENCE_M1.md).
