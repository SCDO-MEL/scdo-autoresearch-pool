#!/usr/bin/env python3
"""Fixed-step runner for karpathy/autoresearch (wrapper/patcher, does not modify upstream files on disk).

Why: upstream train.py has NO CLI flags. It imports TIME_BUDGET from prepare.py
(TIME_BUDGET = 300 s) and stops with

    if step > 10 and total_training_time >= TIME_BUDGET:
        break

and the LR / weight-decay schedules use progress = min(total_training_time / TIME_BUDGET, 1.0).
A wall-clock budget makes an RTX 3060 and an H100 incomparable. This runner rewrites, in memory:

  1. progress = min(total_training_time / TIME_BUDGET, 1.0)
       -> progress = min(step / max(FIXED_STEPS - 1, 1), 1.0)      (same schedule shape, step-based)
  2. if step > 10 and total_training_time >= TIME_BUDGET: break
       -> if step >= FIXED_STEPS: break                             (exactly FIXED_STEPS optimizer steps;
                                                                     step is incremented just before the check)
  3. torch.manual_seed(42) / torch.cuda.manual_seed(42)
       -> seeded from SEED                                          (reproducible re-runs for verification)

If any anchor is missing (a candidate diff changed the loop), the run FAILS instead of silently
falling back to the time budget.

Environment:
  AUTORESEARCH_DIR   repo checkout containing train.py + prepare.py (default: cwd)
  FIXED_STEPS        optimizer steps to run (required, > 0)
  SEED               default 42 (upstream default)
  DIFF_FILE          optional candidate diff file (only hashed here; worker applies it beforehand)
  RECEIPT_OUT        optional path to write the JSON receipt
  AUTORESEARCH_DRY_RUN=1  simulate output without torch/GPU (tests only)

Output of upstream (parsed exactly, program.md: grep "^val_bpb:" run.log):
  val_bpb:          0.997900
  num_steps:        953
"""
import hashlib
import json
import os
import re
import runpy
import subprocess
import sys
import time

VAL_BPB_RE = re.compile(r"^val_bpb:\s+([0-9]*\.?[0-9]+)\s*$", re.M)
NUM_STEPS_RE = re.compile(r"^num_steps:\s+(\d+)\s*$", re.M)
TRAIN_SECS_RE = re.compile(r"^training_seconds:\s+([0-9.]+)\s*$", re.M)
PEAK_VRAM_RE = re.compile(r"^peak_vram_mb:\s+([0-9.]+)\s*$", re.M)

PROGRESS_ANCHOR = "progress = min(total_training_time / TIME_BUDGET, 1.0)"
STOP_ANCHOR = "if step > 10 and total_training_time >= TIME_BUDGET:"
SEED_ANCHORS = ("torch.manual_seed(42)", "torch.cuda.manual_seed(42)")


class PatchError(RuntimeError):
    pass


def parse_summary(text: str) -> dict:
    """Parse the upstream final summary block."""
    m = VAL_BPB_RE.search(text)
    if not m:
        raise ValueError("no '^val_bpb:' line in output")
    out = {"val_bpb": float(m.group(1))}
    for key, rx, cast in (("num_steps", NUM_STEPS_RE, int), ("training_seconds", TRAIN_SECS_RE, float),
                          ("peak_vram_mb", PEAK_VRAM_RE, float)):
        mm = rx.search(text)
        if mm:
            out[key] = cast(mm.group(1))
    return out


def patch_train_source(src: str, fixed_steps: int, seed: int) -> str:
    if fixed_steps <= 0:
        raise PatchError("FIXED_STEPS must be > 0")
    if PROGRESS_ANCHOR not in src:
        raise PatchError("progress anchor not found: candidate changed the schedule; refusing time-budget fallback")
    if STOP_ANCHOR not in src:
        raise PatchError("stop-condition anchor not found: candidate changed the loop; refusing time-budget fallback")
    src = src.replace(PROGRESS_ANCHOR,
                      f"progress = min(step / max({fixed_steps} - 1, 1), 1.0)  # SCDO fixed-step budget")
    # keep original indentation of the stop line; body 'break' stays
    src = src.replace(STOP_ANCHOR, f"if step >= {fixed_steps}:  # SCDO fixed-step budget")
    for a in SEED_ANCHORS:
        if a in src:
            src = src.replace(a, a.replace("42", str(seed)))
    return src


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def gpu_name():
    try:
        import torch  # noqa
        if torch.cuda.is_available():
            return torch.cuda.get_device_name(0)
    except Exception:
        pass
    try:
        return subprocess.check_output(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                                       text=True, timeout=10).strip().splitlines()[0]
    except Exception:
        return "unknown"


class _Tee:
    def __init__(self, stream):
        self.stream, self.buf = stream, []

    def write(self, s):
        self.buf.append(s)
        return self.stream.write(s)

    def flush(self):
        self.stream.flush()

    def text(self):
        return "".join(self.buf)


def dry_run_output(fixed_steps, seed):
    # Mimics the upstream summary format exactly (program.md example values).
    val = 0.997900 - (seed % 7) * 1e-6
    return (f"Time budget: 300s\n\n---\nval_bpb:          {val:.6f}\ntraining_seconds: 300.1\n"
            f"total_seconds:    325.9\npeak_vram_mb:     45060.2\nmfu_percent:      39.80\n"
            f"total_tokens_M:   499.6\nnum_steps:        {fixed_steps}\nnum_params_M:     50.3\ndepth:            8\n")


def main():
    fixed_steps = int(os.environ.get("FIXED_STEPS", "0"))
    seed = int(os.environ.get("SEED", "42"))
    repo = os.path.abspath(os.environ.get("AUTORESEARCH_DIR", os.getcwd()))
    train_py = os.path.join(repo, "train.py")
    dry = os.environ.get("AUTORESEARCH_DRY_RUN") == "1"
    t0 = time.time()
    status, err, output = "ok", None, ""

    diff_file = os.environ.get("DIFF_FILE")
    if diff_file and os.path.exists(diff_file):
        diff_sha = sha256_file(diff_file)
    else:
        diff_sha = hashlib.sha256(b"").hexdigest()

    try:
        if fixed_steps <= 0:
            raise PatchError("FIXED_STEPS env var is required and must be > 0")
        with open(train_py, encoding="utf-8") as f:
            src = f.read()
        patched = patch_train_source(src, fixed_steps, seed)
        if dry:
            output = dry_run_output(fixed_steps, seed)
            print(output, end="")
        else:
            sys.path.insert(0, repo)
            os.chdir(repo)
            tee_out, tee_err = _Tee(sys.stdout), _Tee(sys.stderr)
            old_argv = sys.argv
            sys.argv = [train_py]
            code = compile(patched, train_py, "exec")
            g = {"__name__": "__main__", "__file__": train_py}
            sys.stdout, sys.stderr = tee_out, tee_err
            try:
                exec(code, g)
            finally:
                sys.stdout, sys.stderr = old_out_err(tee_out, tee_err)
                sys.argv = old_argv
            output = tee_out.text() + "\n" + tee_err.text()
    except SystemExit as e:
        if e.code not in (0, None):
            status, err = "failed", f"train.py exited with {e.code}"
        try:
            output = tee_out.text() + "\n" + tee_err.text()  # type: ignore[name-defined]
        except Exception:
            pass
    except Exception as e:
        status, err = "failed", f"{type(e).__name__}: {e}"

    receipt = {
        "schema": "scdo-autoresearch-receipt/v1",
        "status": status,
        "error": err,
        "fixed_steps": fixed_steps,
        "seed": seed,
        "diff_sha256": diff_sha,
        "train_py_sha256": sha256_file(train_py) if os.path.exists(train_py) else None,
        "gpu_name": "dry-run" if dry else gpu_name(),
        "wall_seconds": round(time.time() - t0, 3),
        "dry_run": dry,
    }
    try:
        summary = parse_summary(output)
        receipt.update(val_bpb=summary["val_bpb"], steps_completed=summary.get("num_steps"),
                       training_seconds=summary.get("training_seconds"), peak_vram_mb=summary.get("peak_vram_mb"))
        if status == "ok" and summary.get("num_steps") is not None and summary["num_steps"] != fixed_steps:
            receipt["status"] = "failed"
            receipt["error"] = f"num_steps {summary['num_steps']} != FIXED_STEPS {fixed_steps}"
    except ValueError as e:
        receipt.update(val_bpb=None, steps_completed=None)
        if receipt["status"] == "ok":
            receipt["status"], receipt["error"] = "failed", str(e)

    metrics = {k: receipt.get(k) for k in ("val_bpb", "steps_completed", "fixed_steps", "seed", "diff_sha256")}
    receipt["metrics_sha256"] = hashlib.sha256(json.dumps(metrics, sort_keys=True).encode()).hexdigest()

    line = json.dumps(receipt, sort_keys=True)
    print("SCDO_RECEIPT: " + line, flush=True)
    out = os.environ.get("RECEIPT_OUT")
    if out:
        with open(out, "w") as f:
            f.write(line + "\n")
    return 0 if receipt["status"] == "ok" else 1


def old_out_err(tee_out, tee_err):
    return tee_out.stream, tee_err.stream


if __name__ == "__main__":
    sys.exit(main())
