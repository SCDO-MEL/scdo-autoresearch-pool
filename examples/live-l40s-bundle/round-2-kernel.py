#!/usr/bin/env python3
"""SCDO Nebius live GPU smoke benchmark: RMSNorm + fused SiLU-mul, CUDA event timing."""
import json, os, platform, statistics, sys, time

T0 = time.time()
import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl
    HAS_TRITON = True
except Exception as exc:  # pragma: no cover
    triton = None
    HAS_TRITON = False
    TRITON_ERR = repr(exc)

SEED = int(os.environ.get("SCDO_SEED", os.environ.get("SEED", "42")))
JOB_KIND = os.environ.get("SCDO_JOB_KIND", os.environ.get("SCDO_KIND", "TRAIN")).upper()
EPS = 1e-6

print(f"[scdo] job_kind={JOB_KIND} seed={SEED} python={platform.python_version()}", flush=True)
print(f"[scdo] torch={torch.__version__} torch_cuda={torch.version.cuda} triton={getattr(triton, '__version__', None)}", flush=True)
if not torch.cuda.is_available():
    print("SCDO_RECEIPT:" + json.dumps({"hardware_verified": False, "dry_run": False, "job_kind": JOB_KIND,
                                        "error": "torch.cuda.is_available() is False", "correctness_pass": False}))
    sys.exit(2)
dev = torch.device("cuda:0")
gpu_name = torch.cuda.get_device_name(0)
props = torch.cuda.get_device_properties(0)
print(f"[scdo] cuda_available=True gpu={gpu_name} cc={props.major}.{props.minor} mem_gib={props.total_memory/2**30:.1f}", flush=True)
try:
    print("[scdo] nvidia-smi: " + os.popen("nvidia-smi --query-gpu=name,driver_version,uuid --format=csv,noheader 2>/dev/null").read().strip().split("\n")[0].rsplit(", ", 1)[0], flush=True)
except Exception:
    pass

# ---------------- Triton candidate kernels (Nemotron 3.5 Super VL Round 2, chatcmpl-b26976d32a30308c) ----------------
import torch
import triton
import triton.language as tl

EPS = 1e-6


@triton.jit
def _rmsnorm_kernel(X, W, Y, stride, N, eps, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < N

    x = tl.load(X + row * stride + cols, mask=mask, other=0.0).to(tl.float32)
    var = tl.sum(x * x, axis=0) / N
    rstd = tl.math.rsqrt(var + eps)

    w = tl.load(W + cols, mask=mask, other=0.0).to(tl.float32)
    y = x * rstd * w
    tl.store(Y + row * stride + cols, y.to(Y.dtype.element_ty), mask=mask)


@triton.jit
def _silu_mul_kernel(A, B, Y, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements

    a = tl.load(A + offs, mask=mask).to(tl.float32)
    b = tl.load(B + offs, mask=mask).to(tl.float32)

    y = a * tl.sigmoid(a) * b
    tl.store(Y + offs, y.to(Y.dtype.element_ty), mask=mask)


def triton_rmsnorm(x, w):
    M, N = x.shape
    y = torch.empty_like(x)
    BLOCK = triton.next_power_of_2(N)
    if BLOCK > 8192:
        BLOCK = 8192
    num_warps = 4 if BLOCK <= 2048 else (8 if BLOCK <= 8192 else 16)
    _rmsnorm_kernel[(M,)](
        x, w, y, x.stride(0), N, EPS,
        BLOCK=BLOCK, num_warps=num_warps, num_stages=2,
    )
    return y


def triton_silu_mul(a, b):
    y = torch.empty_like(a)
    n = a.numel()
    if n <= 4096:
        BLOCK = 128
        num_warps = 2
    elif n <= 65536:
        BLOCK = 256
        num_warps = 4
    else:
        BLOCK = 1024
        num_warps = 4

    grid = (triton.cdiv(n, BLOCK),)
    _silu_mul_kernel[grid](
        a, b, y, n,
        BLOCK=BLOCK, num_warps=num_warps, num_stages=2,
    )
    return y


def ref_rmsnorm(x, w):
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + EPS) * w.float()).to(x.dtype)


def ref_silu_mul(a, b):
    return F.silu(a) * b


def bench(fn, warmup=10, iters=50, repeats=5):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    samples = []
    for _ in range(repeats):
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        for _ in range(iters):
            fn()
        e.record()
        torch.cuda.synchronize()
        samples.append(s.elapsed_time(e) / iters)
    return statistics.median(samples)


SHAPES = [
    {"name": "decode_bs1", "rows": 1, "hidden": 4096},
    {"name": "prefill_bs1_seq2048", "rows": 2048, "hidden": 4096},
    {"name": "prefill_bs8_seq2048", "rows": 16384, "hidden": 4096},
]

torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)
results = []
all_correct = True
backend_used = set()

for sh in SHAPES:
    M, N = sh["rows"], sh["hidden"]
    g = torch.Generator(device=dev).manual_seed(SEED)
    x = torch.randn(M, N, device=dev, dtype=torch.float32, generator=g)
    w = torch.randn(N, device=dev, dtype=torch.float32, generator=g)
    a = torch.randn(M, N, device=dev, dtype=torch.float32, generator=g)
    b = torch.randn(M, N, device=dev, dtype=torch.float32, generator=g)
    entry = {"shape": sh["name"], "rows": M, "hidden": N, "dtype": "float32", "ops": {}}

    for op in ("rmsnorm", "silu_mul"):
        if op == "rmsnorm":
            ref_fn = lambda: ref_rmsnorm(x, w)
            ref_name = "pytorch_eager_rmsnorm_fp32"
            if HAS_TRITON:
                cand_fn = lambda: triton_rmsnorm(x, w)
                cand_name = "triton_fused_rmsnorm"
            else:
                cand_fn = torch.compile(lambda: ref_rmsnorm(x, w))
                cand_name = "torch_compile_rmsnorm"
        else:
            ref_fn = lambda: ref_silu_mul(a, b)
            ref_name = "pytorch_eager_silu_mul"
            if HAS_TRITON:
                cand_fn = lambda: triton_silu_mul(a, b)
                cand_name = "triton_fused_silu_mul"
            else:
                cand_fn = torch.compile(lambda: ref_silu_mul(a, b))
                cand_name = "torch_compile_silu_mul"
        backend_used.add(cand_name.split("_")[0] if not cand_name.startswith("torch_compile") else "torch_compile")
        ref_out = ref_fn()
        cand_out = cand_fn()
        torch.cuda.synchronize()
        max_abs = (ref_out.float() - cand_out.float()).abs().max().item()
        ok = bool(max_abs < 1e-3) or bool(torch.allclose(ref_out.float(), cand_out.float(), atol=1e-2, rtol=1e-2))
        strict_ok = bool(max_abs < 1e-3)
        ref_ms = bench(ref_fn)
        cand_ms = bench(cand_fn)
        speedup = ref_ms / cand_ms if cand_ms > 0 else None
        all_correct = all_correct and strict_ok
        entry["ops"][op] = {
            "reference": ref_name, "candidate": cand_name,
            "reference_ms": round(ref_ms, 6), "candidate_ms": round(cand_ms, 6),
            "speedup": round(speedup, 4), "max_abs_diff": max_abs,
            "correctness_pass": strict_ok,
        }
        print(f"[scdo] {sh['name']:>20} {op:<9} ref={ref_ms:.4f} ms cand={cand_ms:.4f} ms speedup={speedup:.2f}x max_abs_diff={max_abs:.3e} pass={strict_ok}", flush=True)
    results.append(entry)

speedups = [v["speedup"] for r in results for v in r["ops"].values()]
geo = 1.0
for s in speedups:
    geo *= s
geo = geo ** (1.0 / len(speedups))

receipt = {
    "schema": "scdo.nebius.live-evolve-r2.v1",
    "round": 2,
    "generator_model": "nvidia/Nemotron-3.5-Super-VL",
    "generator_response_id": "chatcmpl-b26976d32a30308c",
    "dtype": "float32",
    "hardware_verified": True,
    "dry_run": False,
    "timing_backend": "cuda_events",
    "job_kind": JOB_KIND,
    "seed": SEED,
    "gpu_name": gpu_name,
    "compute_capability": f"{props.major}.{props.minor}",
    "torch_version": torch.__version__,
    "torch_cuda_version": torch.version.cuda,
    "triton_version": getattr(triton, "__version__", None),
    "candidate_backend": "triton" if HAS_TRITON else "torch_compile",
    "results": results,
    "geomean_speedup": round(geo, 4),
    "correctness_pass": bool(all_correct),
    "correctness_threshold": "max_abs_diff < 1e-3",
    "script_wall_seconds": round(time.time() - T0, 3),
}
print("SCDO_RECEIPT:" + json.dumps(receipt, sort_keys=True), flush=True)
sys.exit(0 if all_correct else 3)
