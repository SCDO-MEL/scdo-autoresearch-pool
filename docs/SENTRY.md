# Sentry Agent Tracing for kernel evolution

This optional path instruments `agent/kernel_evolve` with Sentry Agent Tracing
(`sentry-sdk>=3`). Dry-run, unit tests, and the default demo stay stdlib-only
when `SENTRY_DSN` is unset or `sentry-sdk` is not installed.

## Install

```bash
python3 -m pip install -r requirements-sentry.txt
```

Read the DSN from the environment. Never commit a DSN or API key.

```bash
export SENTRY_DSN          # required to emit traces
export SENTRY_ENV=before-fix   # optional, e.g. before-fix / after-fix
export SENTRY_RELEASE      # optional
```

`agent.kernel_evolve.telemetry` initializes with `traces_sample_rate=1.0` and
`data_collection={"gen_ai": {"inputs": True, "outputs": True}}`. `before_send`
and `before_send_span` redact API keys and DSNs and replace raw base64 image
blobs with `image_sha256` / `image_bytes` metadata. Each run sets
`sentry_sdk.ai.set_conversation_id(run_id)` and flushes with
`sentry_sdk.flush(timeout=10.0)` before exit.

## Span hierarchy

```text
invoke_agent kernel_evolve
  invoke_agent kernel_evolve round N
    chat nvidia/Nemotron-3.5-Super-VL          # diagnose
    chat nvidia/Nemotron-3.5-Super-VL          # propose
    execute_tool ast_screen
    execute_tool train_kernel
    execute_tool verify_kernel
    execute_tool coordinator_verdict
```

Chat spans carry standard `gen_ai.*` attributes plus
`kernel_evolve.step`, `kernel_evolve.round`, `kernel_evolve.image_attached`,
`kernel_evolve.image_sha256`, `kernel_evolve.image_bytes`, and
`kernel_evolve.history_chars`. Failed tools set span status `error` and
`error.type`.

## Before vs after

The default loop is unchanged. Opt in with `--variant before|after` or
`KERNEL_EVOLVE_VARIANT`.

| Variant | Behavior |
|---|---|
| default / `before` | Feedback PNG on both `diagnose` and `propose`; uncapped history; AST screen inside `propose` with no retry; chat payload omits `max_tokens` |
| `after` | PNG only on `diagnose`; history capped to the last 3 rounds plus best-so-far; AST screen is a separate tool with one error-feedback retry; `max_tokens=4096` with a retry at `8192` if the completion is truncated or empty; Nemotron thinking disabled via `chat_template_kwargs.enable_thinking=false` unless `KERNEL_EVOLVE_ENABLE_THINKING=1` |

`--cpu-eval` runs candidates on CPU through
`campaigns/kernelbench/solexec_eval.py --mock` against
`tests/fixtures/kernelbench/solexec/synthetic_rmsnorm`. Broken kernels then
produce real `train_kernel` / `verify_kernel` failures. The default
`--live-inference` path still uses `DryRunKernelWorker`, which scores unknown
candidates from a code hash and can report `status=ok` without executing them.

In `before` + `--cpu-eval`, the original GPU/Triton prompt stays in place, so
live proposals that import `torch` or `triton` fail the CPU harness. In
`after` + `--cpu-eval`, the propose prompt switches to the pure-Python
`run(hidden_states, weight)` contract and `ast_screen` rejects `torch` /
`triton` so the one-shot AST retry can repair the candidate before TRAIN.

Chat spans record `kernel_evolve.reasoning_tokens` and
`gen_ai.usage.reasoning.output_tokens` from
`usage.completion_tokens_details.reasoning_tokens` when Token Factory reports
them.

## Comparison runner

```bash
python3 examples/sentry_agent_tracing_compare.py --iterations 8
python3 examples/sentry_agent_tracing_compare.py --live-inference --iterations 8 --cpu-eval
python3 examples/sentry_agent_tracing_compare.py --variant after --iterations 8 --cpu-eval
```

Each variant starts a fresh Sentry trace (`sentry_sdk.traces.new_trace()` on
sentry-sdk 3.1.0) so before and after do not share one process-wide trace id.
`--variant before|after` runs a single side with the comparison runner's
200,000 token budget.

The runner writes `comparison.json` and `comparison.md` and prints a table of
tokens, duplicate image attachments, latency, tool errors, verified count, and
Sentry conversation IDs.

Token Factory calls stay pinned to `https://api.tokenfactory.nebius.com/v1/`.
