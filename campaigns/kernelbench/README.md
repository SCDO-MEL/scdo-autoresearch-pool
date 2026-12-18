# KernelBench campaigns

Local evaluators for the `kernelbench` track. They time a candidate against a reference and print one `SCDO_RECEIPT` line for `worker/tracks/kernelbench.py`.

Two starters are wired up:

| Campaign | Problem | Evaluator | Baseline |
|---|---|---|---|
| `scdo-kb-gpumode-grayscale-v3` | GPU MODE `grayscale_v3` | `gpumode_eval.py` | PyTorch reference speedup 1.0 |
| `scdo-kb-gpumode-vectoradd-v3` | GPU MODE `vectoradd_v3` | `gpumode_eval.py` | PyTorch reference speedup 1.0 |
| `scdo-kb-solexec-rmsnorm-h4096` | SOL-ExecBench `examples/triton/rmsnorm` | `solexec_eval.py` | Reference `run()` speedup 1.0 |

`audit_rate` is `1.0`, so every TRAIN result is queued for VERIFY. `eps` is `0.10`.

## What is not in this repository

GPU MODE `reference-kernels` is under the Researcher Reciprocity License. The SOL-ExecBench HuggingFace dataset is under the NVIDIA Evaluation Dataset License (internal evaluation only; do not redistribute it or use it for training). This package does not vendor those problem files, workloads, or datasets. Clone them locally and pass a path. The evaluators do not register accounts and do not submit to either leaderboard.

Pinned checkouts:

* GPU MODE: <https://github.com/gpu-mode/reference-kernels> at `5b8c7e99bf1fb04d20f23cd30e6da324330c33df`
* SOL-ExecBench (Apache-2.0 code, including `examples/triton/rmsnorm`): <https://github.com/NVIDIA/SOL-ExecBench> at `08f66938bcca823a4406c7b0fc6ce546d3731aa7`

Attribute GPU Mode and `reference-kernels` if you redistribute their files. Official leaderboard numbers are B200 / H100 / A100 / L4 (GPU MODE) or locked-clock B200 (SOL-ExecBench). A local RTX 3060 receipt is a different measurement. `sol_score` stays null unless the CLI trace already contains one. This package does not compute the B200 SOL Score.

## Worker

```bash
export WORKER_TRACKS=kernelbench
export WORKER_ID=asus-3060
export WORKER_OPERATOR=ying
export GPUMODE_REPO_DIR="$HOME/src/reference-kernels"
export SOLEXEC_DIR="$HOME/src/SOL-ExecBench"
# Do not set SCDO_KB_MOCK on a CUDA worker.
```

Run the worker from a checkout of this repo so `track_config.evaluator` resolves. The adapter turns that relative path into an absolute path before it starts the job workdir. `track_config.problem` is exported as `SCDO_KB_PROBLEM`.

Register a campaign by posting one of the JSON files to `POST /api/v1/campaigns`. `raw_file: true` means the job `diff` is the full `submission.py` or `solution.json`, not a unified diff.

GPU MODE candidates define `custom_kernel(data)` and return a plain materialized tensor. SOL-ExecBench candidates are a `solution.json` (`spec.entry_point`, `sources[]`) or a Python file with `run()`. Triton and CUDA sources are timed by the `sol-execbench` CLI. `--mock` only executes Python `run()`.

## Receipts

Every run prints `SCDO_RECEIPT:` JSON (`schema` `scdo-kernelbench-receipt/v1`) with:

* `correct`, `speedup`, `metric_value`, `score` (the score is the speedup, not a SOL Score)
* `content_hash` and `candidate_sha256` (SHA-256 of the candidate bytes)
* `gpu_name`, `compute_cap`, `driver`, `cuda`, `torch`
* `timing.warmup`, `timing.iterations`, median and mean latency in milliseconds
* `hardware_verified` and `timing_backend`

`hardware_verified` is true only when this process recorded CUDA events, or a local `sol-execbench` run reported a GPU name that matches the device visible here. `--mock` forces `timing_backend=cpu-mock` and `gpu_name=cpu-mock`. CPU fallback uses `cpu-fallback`. A `--trace-file` is `sol-trace-file`. Those three never copy a trace's GPU name into `gpu_name` and never set `hardware_verified`.

Defaults are 10 warmup and 20 timed iterations for GPU MODE, and 10 / 50 for the SOL CLI (the published SOL-ExecBench defaults). Override with `--warmup` / `--iters` or `SCDO_KB_WARMUP` / `SCDO_KB_ITERS`. Speedup is the geometric mean of per-case `reference_median / candidate_median`, with reference and candidate samples alternated in one process. Non-positive latencies fail the run instead of inventing a ratio.

## RTX 3060 calibration

`coordinator/app.py` verifies with an absolute comparison: `|verify_speedup - train_speedup| <= eps`. It is not a relative percentage. `eps: 1e-6` matches the old hash fixture and will MISMATCH real GPU noise.

SOL-ExecBench documents about 5% run-to-run variance with locked clocks, and up to 10% for small kernels. An unlocked RTX 3060 12GB (`sm_86`) is at least that wide. `0.10` is a starting absolute ceiling for speedups near 1. It is not a measured calibration.

On the verifier GPU, time the same candidate at least 10 times, take the largest absolute deviation from the median speedup, and set `eps` to twice that deviation. Raise it again if a large speedup still MISMATCHes: 10% relative at speedup 5 is an absolute gap of 0.5, which does not fit in 0.10. Keep `audit_rate` at 1.0 until that number is stable.

`gpumode_eval.py` reads `problems/pmpp_v3/<problem>/task.yml` from `GPUMODE_REPO_DIR`. The published benchmark shapes go up to 16384. The campaign timeout is 300s for the PMPP starters and 600s for rmsnorm. Official `pmpp_v3` generators allocate CUDA tensors, so `--mock` cannot time them. Omit `--mock` on the 3060.

```bash
python campaigns/kernelbench/gpumode_eval.py submission.py --problem grayscale_v3
python campaigns/kernelbench/solexec_eval.py solution.json --problem rmsnorm_h4096
```

`SOLEXEC_BIN` overrides the `sol-execbench` executable. The CLI is invoked with `benchmark_reference: true`. cuTile and FP8/NVFP4 problems are out of scope for `sm_86`; start with `examples/triton/rmsnorm`. Confirm the driver is new enough for the SOL-ExecBench image you actually run (upstream asks for 580+). A failure to launch the CLI falls back to the Python harness only for a Python `run()`, and that receipt stays `hardware_verified: false`.

## Independent VERIFY

VERIFY is leased only to a different `WORKER_ID` and a different `WORKER_OPERATOR` than the TRAIN result. A second process on the same RTX 3060 satisfies that check and is still the same card. Say so anywhere the receipt is quoted. Prefer a second CUDA machine. Do not use the home MSI machine as that verifier.

`hardware_verified: false` means the pool did not see a local CUDA measurement. Do not quote those speedups as RTX 3060 or B200 results.
