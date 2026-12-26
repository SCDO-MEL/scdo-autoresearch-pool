# Deployment runbook — SCDO x autoresearch MVP v1

Owners: Ying Zhang and SCDO CEO. Nothing in this runbook has been executed yet.

> **MSI guard:** the home MSI is mining 3S (and holds coins). **Do not stop, restart, reconfigure or
> deploy a worker on the MSI without Ying Zhang's explicit approval.** The first worker smoke test
> uses the **ASUS RTX 3060** only.

## 0. Local verification (any machine, no GPU)
```bash
cd /workspace/scdo-autoresearch-mvp
python3 -m unittest discover -s tests -v
```

## 1. Coordinator on the Melbourne server
- [ ] Copy `scdo-autoresearch-mvp/` to the server (e.g. `/opt/scdo-autoresearch-mvp`).
- [ ] `python3 --version` >= 3.10 (stdlib only, no pip installs).
- [ ] Start bound to localhost and expose only through SSH tunnel/VPN or the HTTPS ingress in `docs/WORKER_INGRESS.md`:
      `COORD_HOST=127.0.0.1 COORD_PORT=8788 COORD_DB=/var/lib/scdo-ar/coordinator.sqlite3 python3 coordinator/app.py`
      (run under systemd for restarts). Never publish port `8788` or the default `8787`.
- [ ] Before any non-loopback bind or reverse proxy, set `COORD_ADMIN_TOKEN` and `COORD_WORKER_TOKENS`. Workers set `COORD_WORKER_TOKEN`. Tokens stay in the environment, never in git.
- [ ] `curl http://127.0.0.1:8787/healthz` -> `{"ok": true}`.

## 2. Pin upstream and prepare data
- [ ] `git clone https://github.com/karpathy/autoresearch && cd autoresearch && git rev-parse HEAD` — record the SHA; all workers use the same SHA.
- [ ] `uv sync && uv run prepare.py` (downloads shards + trains tokenizer into `~/.cache/autoresearch`).
- [ ] Compute the dataset manifest hash (same function the worker uses):
      `python3 -c "import sys; sys.path.insert(0,'<mvp>/worker'); import worker; print(worker.dataset_manifest_hash('$HOME/.cache/autoresearch'))"`
- [ ] Create the campaign:
```bash
curl -s -X POST http://127.0.0.1:8787/api/v1/campaigns -H 'Content-Type: application/json' \
  -H "Authorization: Bearer ${COORD_ADMIN_TOKEN:-}" \
  -d '{"name":"scdo-mvp-1","fixed_steps":300,"seed":42,"dataset_hash":"<HASH>","audit_rate":0.10,"eps":0.002}'
```
  Pick `fixed_steps` after timing one baseline run on the RTX 3060.

## 3. Worker image and first smoke test on ASUS RTX 3060
- [ ] Confirm `nvidia-smi` and NVIDIA Container Toolkit (`docker run --rm --gpus all ... nvidia-smi`).
- [ ] Build from the pinned checkout: `docker build -f <mvp>/worker/Dockerfile -t scdo-autoresearch-worker:v1 .`
- [ ] Dry run of the plumbing without GPU:
      `WORKER_DRY_RUN=1 WORKER_ONCE=1 AUTORESEARCH_REPO=<checkout> COORD_URL=http://127.0.0.1:8787 python3 worker/worker.py`
- [ ] Queue the baseline job: `curl -X POST .../api/v1/jobs -d '{"campaign_id":1,"diff":""}'`
- [ ] Real run:
```bash
WORKER_ID=asus-3060 WORKER_OPERATOR=ying AUTORESEARCH_REPO=<checkout> \
DATASET_CACHE=$HOME/.cache/autoresearch DATASET_HASH=<HASH> \
COORD_URL=http://<coordinator-tunnel>:8787 WORKER_ONCE=1 python3 worker/worker.py
```
- [ ] Check: receipt `status: ok`, `steps_completed == fixed_steps`, no OOM. If OOM, the baseline `DEVICE_BATCH_SIZE` (128) must be lowered by a campaign-level baseline diff.
- [ ] Check that the FA3 kernel (`kernels-community/flash-attn3`) loads offline on sm_86; if not, bake/adjust the image.
- [ ] Record baseline `val_bpb` and set it on the campaign (recreate campaign with `baseline_val_bpb`).

## 4. Verification path
- [ ] Add a second worker with a different `WORKER_OPERATOR` (another GPU Ying approves; not the MSI unless approved).
- [ ] Submit a job that beats baseline; confirm `GET /api/v1/verifications/pending` shows a VERIFY job and the second worker completes it.
- [ ] Re-run the same job several times to calibrate `eps`.

## 5. Contract on SCDO Shard0 (Chain ID 5680)
- [ ] Compile: `solc contracts/AutoresearchBounty.sol` (verified locally with 0.8.28, no warnings).
- [ ] Confirm the RPC chain ID is 5680 (constructor enforces it).
- [ ] Deploy with the resolver address; creator funds `createCampaign` with native SCDO.
- [ ] Test submit / challenge / resolve / claim with small amounts before any public campaign.

## 6. Handoff checklist for SCDO CEO
- [ ] Coordinator host, port, DB path, tunnel method.
- [ ] Pinned upstream SHA, dataset hash, campaign id, `fixed_steps`, `seed`.
- [ ] Worker IDs / operator tags and which GPUs are approved.
- [ ] Contract address and resolver address once deployed.


## 3b. Native GPU worker mode (no Docker / no WSL)
For hosts like SCDO-ASUS (Windows + RTX 3060) without Docker/WSL:

After uv sync + prepare.py in the pinned autoresearch checkout, run the worker with:
  WORKER_NATIVE=1
  WORKER_ALLOW_UNSANDBOXED=1   # required opt-in: candidate train.py runs on the host
  WORKER_PYTHON=<autoresearch>/.venv/Scripts/python.exe
  WORKER_ONCE=1
  WORKER_ID=asus-3060
  WORKER_OPERATOR=ying
  AUTORESEARCH_REPO=<autoresearch>
  DATASET_CACHE=%USERPROFILE%/.cache/autoresearch
  DATASET_HASH=<HASH>
  COORD_URL=http://127.0.0.1:18788
  SCDO_DISABLE_COMPILE=1
  SCDO_ATTN_BACKEND=sdpa
  SCDO_DEVICE_BATCH_SIZE=16

Docker mode remains the default when WORKER_NATIVE is unset.
