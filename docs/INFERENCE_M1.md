# Wallet inference pool (M1)

M1 adds a pull-based inference path beside the existing DiLoCo and
TRAIN/VERIFY APIs. The coordinator stays stdlib-only and loopback-only
behind nginx.

## Coordinator

| Endpoint | Auth | Purpose |
|---|---|---|
| `POST /api/v1/wallet/challenge` | none | Existing wallet challenge. Response now includes read-only `has_active_token`. |
| `POST /api/v1/admin/tokens/revoke` | admin | Revokes matching rows in both `enrolled_worker_tokens` and `wallet_worker_tokens`. |
| `PUT /api/v1/inference/devices/{device_id}` | worker | Register a GPU after EIP-191 consent over the canonical policy hash. A disabled device may re-bind to a new worker after `/disable`. |
| `POST /api/v1/inference/heartbeat` | worker | Update device state and telemetry. |
| `POST /api/v1/inference/jobs` | admin | Enqueue a whitelisted OpenAI-style job. |
| `POST /api/v1/inference/lease` | worker | Pull the next matching queued or expired-lease job. |
| `POST /api/v1/inference/complete` | worker | Complete, fail, or abort a leased job. |
| `GET /api/v1/inference/account` | worker | Live credit balance. M1 returns `settlements: []`. |
| `POST /api/v1/inference/disable` | worker | Kill switch: revoke tokens, mark devices offline, re-queue leases. |

Availability policies are hashed with
`json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)`
and SHA-256. Numeric policy fields must be integers.

Completed jobs credit `prompt_tokens + 4 * completion_tokens`.

## Local agent

```bash
python3 -m agent.scdo_gpu_agent --standby --socket "$XDG_RUNTIME_DIR/scdo-gpu-agent.sock"
```

The Desktop wallet talks newline-delimited JSON-RPC over the user socket
(or a Windows Named Pipe). `stop` with `"force": true` is the local kill
switch and works offline.

Manifest signing keys can be generated with
`python3 scripts/gen_manifest_keypair.py`. Private keys stay in
`secrets/` and must never be committed.
