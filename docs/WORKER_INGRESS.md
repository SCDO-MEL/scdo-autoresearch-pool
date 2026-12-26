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
| `COORD_ADMIN_TOKEN` | Campaign operator | `POST /api/v1/campaigns`, `POST /api/v1/jobs`, `GET /api/v1/verifications/pending`, loopback `POST /api/v1/admin/diloco/rounds` and `POST /api/v1/admin/diloco/rounds/{id}/aggregate` |
| `COORD_WORKER_TOKENS` | JSON map of worker token → `{worker_id, operator}` | `POST /api/v1/workers/register`, `POST /api/v1/workers/lease`, `POST /api/v1/jobs/{id}/result`, `POST /api/v1/diloco/rounds/{id}/join`, `POST /api/v1/diloco/rounds/{id}/delta` |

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

## What the coordinator does with proxy headers and prefixes

* Authentication is the Bearer / `X-API-Key` token only.
* `X-Forwarded-For`, `X-Real-IP`, and `X-Forwarded-Proto` are ignored. nginx
  may set them for access logs; they are not an allowlist.
* Request paths are exact: `/healthz` and `/api/v1/...`. There is no
  path-prefix strip. If a public URL uses a prefix, nginx must remove it
  before `proxy_pass`.
* Bodies larger than `COORD_MAX_BODY_BYTES` (default 1 MiB) return HTTP 413.
  Candidate diffs are capped at `COORD_MAX_DIFF_BYTES` (default 512 KiB).

Public reads (`GET /healthz`, `/api/v1/pool`, `/leaderboard/{id}`,
`/export/{id}`, `/contributions/{id}`, `/settlement/{id}`,
`/api/v1/diloco/status`, `/api/v1/diloco/rounds/{id}`) stay
unauthenticated, matching the coordinator. Mutating routes and pending
VERIFY reads require a credential header at nginx and a valid token at the
coordinator. `/api/v1/admin/` returns `404` on the public listener;
DiLoCo round creation and aggregation stay on loopback. See
[`DILOCO_TRAINING.md`](DILOCO_TRAINING.md).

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
