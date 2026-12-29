# Async verifiable eval-bounty track

This track pays workers for **replicated, deterministic evaluation** rather
than training. It is inspired by `prime-rl` / `verifiers`, and is sized for
heterogeneous consumer GPU and CPU pools: each task is leased independently,
results are hashed, and the coordinator settles only after a 2-of-3 quorum.

The coordinator implementation lives in `coordinator/eval_bounty.py`. Tables
`eval_tasks` and `eval_submissions` are additive; existing `rounds`,
`diloco_*`, and `contributions` schemas stay unchanged.

## Architecture

```
  admin                     workers (GPU or CPU)
    | POST /api/v1/admin/eval/tasks
    v
 +------------------+   GET  /api/v1/eval/tasks
 | Coordinator      | <------------------------ eval_worker.py --demo
 | SQLite + hashes  | ------------------------> POST /api/v1/eval/submit
 +------------------+
    |
    +--> GET /api/v1/eval/status   (public, no secrets)
    +--> GET /dashboard            (Eval Bounty Track panel)
```

1. An operator creates a task with a JSON manifest. The coordinator stores
   `manifest_sha256 = SHA-256(canonical JSON)`.
2. Workers list `OPEN` tasks they have not submitted, run the rubric, and
   submit `VALID` or `INVALID`.
3. After each submission the coordinator recomputes anti-cheat flags and
   2-of-3 consensus.
4. Public status and the dashboard show counts, verdicts, mode, and `EVAL`
   credit totals.

`canonical_eval_hash(payload)` is SHA-256 over canonical JSON (sorted keys,
compact separators). Replaying the same payload always yields the same hash.

## Consensus rules

Defaults: `quorum_k = 3`, `quorum_m = 2`, `max_replicas = 4` (one extra
replica after the first disagreement), `tol_eps = 1e-6`.

| Rubric | `CONSENSUS_OK` when |
|---|---|
| `exact_hash` | at least `quorum_m` distinct `VALID` workers submit the same `result_hash` |
| `float_tol` | at least `quorum_m` distinct `VALID` workers agree on `score` within `tol_eps` (`math.isclose` / `abs(a-b) <= tol_eps`, never float `==`). The cluster median is stored as `canonical_score`. |

`INVALID` submissions (infra, OOM, timeout) are stored with
`result_status = INVALID` and a null score. They are **never** treated as
numeric `0.0` and **never** counted toward disagreement.

If `quorum_k` valid submissions disagree, the task stays `OPEN` so one extra
replica can submit, up to `max_replicas`. Persistent disagreement at
`max_replicas` marks the task `INCONCLUSIVE` with `verdict = inconclusive`
and awards **0** credits.

## Anti-cheat

- A submission whose `manifest_sha256` does not match the task is rejected.
- Distinct workers that share an `operator` are flagged
  `same_operator_cluster` and `SUSPECT`.
- The same non-deterministic `evidence_sha256` reused by distinct workers is
  flagged `duplicate_evidence` and `SUSPECT`. Demo workers bind evidence to
  `worker_id` so independent replicas of a deterministic rubric stay distinct.
- Verdict vocabulary matches coordinator verification: `OK`, `SUSPECT`,
  `inconclusive`.

Agreeing workers with `SUSPECT` flags do not receive `enforce` credits.

## `shadow` vs `enforce`

`EVAL_BOUNTY_MODE` defaults to `shadow`, matching the safe rollout used by
`DILOCO_VERIFY_MODE`.

| Mode | On `CONSENSUS_OK` |
|---|---|
| `shadow` | Record the consensus outcome and `shadow_credits_pending`. Do **not** insert `contributions` rows. |
| `enforce` | Write `kind = EVAL` credit rows for agreeing `OK` workers. Those rows flow into `PoolContributionRegistry` snapshots. |

`INCONCLUSIVE` always awards 0 credits.

## HTTP API

| Method | Path | Auth |
|---|---|---|
| `POST` | `/api/v1/admin/eval/tasks` | admin token |
| `GET` | `/api/v1/eval/tasks` | worker token when `COORD_AUTH_REQUIRED=1` |
| `POST` | `/api/v1/eval/submit` | worker token when `COORD_AUTH_REQUIRED=1` |
| `GET` | `/api/v1/eval/status` | public read-only; CSP `default-src 'none'; frame-ancestors 'none'` |

Admin create stays on loopback. Public nginx returns 404 for `/api/v1/admin/`.

## Quickstart (no GPU)

```bash
python3 coordinator/app.py --host 127.0.0.1 --port 8787 --db /tmp/eval-coord.sqlite3
```

Create a task:

```bash
curl -sS -X POST http://127.0.0.1:8787/api/v1/admin/eval/tasks \
  -H "Content-Type: application/json" \
  -d '{"task_id":"demo-1","track":"eval","rubric_kind":"exact_hash","manifest":{"prompt":"hash-me","seed":42},"credit_reward":10}'
```

Run three demo workers (loopback, auth optional):

```bash
python3 worker/eval_worker.py --demo --coord-url http://127.0.0.1:8787 --worker-id eval-a --operator op-a
python3 worker/eval_worker.py --demo --coord-url http://127.0.0.1:8787 --worker-id eval-b --operator op-b
python3 worker/eval_worker.py --demo --coord-url http://127.0.0.1:8787 --worker-id eval-c --operator op-c
```

Inspect settlement:

```bash
curl -sS http://127.0.0.1:8787/api/v1/eval/status
python3 worker/eval_worker.py --local-rubric
```

The dashboard panel **Eval Bounty Track** reads `/api/v1/eval/status` and
renders fields with `textContent`.
