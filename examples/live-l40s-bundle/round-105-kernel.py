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

# ---------------- Triton candidate kernels (Nemotron 3.5 Super VL Round 105, chatcmpl-87d196d64e8e7e74) ----------------
import torch
import triton
import triton.language as tl

EPS = 1e-6
_GRID_1 = (1,)
_GRID_1024 = (1024,)
_GRID_2048 = (2048,)
_GRID_8192 = (8192,)
_GRID_16384 = (16384,)


@triton.jit
def _rmsnorm_1x4096_kernel(X, W, Y):
    cols = tl.arange(0, 4096)
    x = tl.load(X + cols, eviction_policy="evict_last").to(tl.float32)
    var = tl.sum(x * x, axis=0) * (1.0 / 4096.0)
    rstd = tl.math.rsqrt(var + 1e-6)
    w = tl.load(W + cols, eviction_policy="evict_last").to(tl.float32)
    y = x * rstd * w
    tl.store(Y + cols, y.to(Y.dtype.element_ty), eviction_policy="evict_last")


@triton.jit
def _rmsnorm_4096_kernel(X, W, Y, stride):
    row = tl.program_id(0)
    cols = tl.arange(0, 4096)
    x = tl.load(X + row * stride + cols).to(tl.float32)
    var = tl.sum(x * x, axis=0) * (1.0 / 4096.0)
    rstd = tl.math.rsqrt(var + 1e-6)
    w = tl.load(W + cols).to(tl.float32)
    y = x * rstd * w
    tl.store(Y + row * stride + cols, y.to(Y.dtype.element_ty))


@triton.jit
def _rmsnorm_4096_2row_kernel(X, W, Y):
    pid = tl.program_id(0)
    cols = tl.arange(0, 4096)

    w = tl.load(W + cols).to(tl.float32)

    row0_offs = pid * 8192 + cols
    x0 = tl.load(X + row0_offs).to(tl.float32)
    var0 = tl.sum(x0 * x0, axis=0) * (1.0 / 4096.0)
    rstd0 = tl.math.rsqrt(var0 + 1e-6)
    y0 = x0 * rstd0 * w
    tl.store(Y + row0_offs, y0.to(Y.dtype.element_ty))

    row1_offs = pid * 8192 + 4096 + cols
    x1 = tl.load(X + row1_offs).to(tl.float32)
    var1 = tl.sum(x1 * x1, axis=0) * (1.0 / 4096.0)
    rstd1 = tl.math.rsqrt(var1 + 1e-6)
    y1 = x1 * rstd1 * w
    tl.store(Y + row1_offs, y1.to(Y.dtype.element_ty))


@triton.jit
def _rmsnorm_4096_16384_kernel(X, W, Y):
    row = tl.program_id(0)
    cols = tl.arange(0, 4096)
    row_offs = row * 4096 + cols

    x = tl.load(X + row_offs, eviction_policy="evict_first").to(tl.float32)
    var = tl.sum(x * x, axis=0) * (1.0 / 4096.0)
    rstd = tl.math.rsqrt(var + 1e-6)

    w = tl.load(W + cols, eviction_policy="evict_last").to(tl.float32)
    y = x * rstd * w
    tl.store(Y + row_offs, y.to(Y.dtype.element_ty), eviction_policy="evict_first")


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
def _silu_mul_4096_kernel(A, B, Y):
    offs = tl.arange(0, 4096)
    a = tl.load(A + offs, eviction_policy="evict_last").to(tl.float32)
    b = tl.load(B + offs, eviction_policy="evict_last").to(tl.float32)
    ab = a * b
    inv = 1.0 / (1.0 + tl.exp2(-a * 1.4426950408889634))
    y = ab * inv
    tl.store(Y + offs, y.to(Y.dtype.element_ty), eviction_policy="evict_last")


@triton.jit
def _silu_mul_small_kernel(A, B, Y, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    base = pid * BLOCK
    offs = base + tl.arange(0, BLOCK)
    mask = offs < n_elements

    a = tl.load(A + offs, mask=mask, other=0.0).to(tl.float32)
    b = tl.load(B + offs, mask=mask, other=0.0).to(tl.float32)

    s = 1.0 / (1.0 + tl.exp2(-a * 1.4426950408889634))
    y = a * s * b

    tl.store(Y + offs, y.to(Y.dtype.element_ty), mask=mask)


@triton.jit
def _silu_mul_prefill_exact_kernel(A, B, Y):
    pid = tl.program_id(0)
    offs = pid * 4096 + tl.arange(0, 1024) * 4
    elem_offs = offs[:, None] + tl.arange(0, 4)[None, :]
    a = tl.load(A + elem_offs).to(tl.float32)
    b = tl.load(B + elem_offs).to(tl.float32)
    s = 1.0 / (1.0 + tl.exp2(-a * 1.4426950408889634))
    y = a * s * b
    tl.store(Y + elem_offs, y.to(Y.dtype.element_ty))


@triton.jit
def _silu_mul_prefill_exact_8192_kernel(A, B, Y):
    pid = tl.program_id(0)
    offs = pid * 8192 + tl.arange(0, 8192)
    a = tl.load(A + offs, eviction_policy="evict_last").to(tl.float32)
    b = tl.load(B + offs, eviction_policy="evict_last").to(tl.float32)
    ab = a * b
    inv = 1.0 / (1.0 + tl.exp2(-a * 1.4426950408889634))
    y = ab * inv
    tl.store(Y + offs, y.to(Y.dtype.element_ty), eviction_policy="evict_first")


@triton.jit
def _silu_mul_prefill_exact_4096_kernel(A, B, Y):
    pid = tl.program_id(0)
    offs = pid * 4096 + tl.arange(0, 4096)
    a = tl.load(A + offs, eviction_policy="evict_last").to(tl.float32)
    b = tl.load(B + offs, eviction_policy="evict_last").to(tl.float32)
    ab = a * b
    inv = 1.0 / (1.0 + tl.exp2(-a * 1.4426950408889634))
    y = ab * inv
    tl.store(Y + offs, y.to(Y.dtype.element_ty), eviction_policy="evict_first")


@triton.jit
def _silu_mul_kernel(A, B, Y, n_elements, BLOCK: tl.constexpr, VEC: tl.constexpr, IS_EXACT: tl.constexpr, EVICT_FIRST: tl.constexpr):
    pid = tl.program_id(0)
    base = pid * BLOCK * VEC
    offs = base + tl.arange(0, BLOCK) * VEC
    elem_offs = offs[:, None] + tl.arange(0, VEC)[None, :]
    mask = elem_offs < n_elements

    if IS_EXACT:
        if EVICT_FIRST:
            a = tl.load(A + elem_offs, eviction_policy="evict_first").to(tl.float32)
            b = tl.load(B + elem_offs, eviction_policy="evict_first").to(tl.float32)
        else:
            a = tl.load(A + elem_offs).to(tl.float32)
            b = tl.load(B + elem_offs).to(tl.float32)
    else:
        if EVICT_FIRST:
            a = tl.load(A + elem_offs, mask=mask, eviction_policy="evict_first").to(tl.float32)
            b = tl.load(B + elem_offs, mask=mask, eviction_policy="evict_first").to(tl.float32)
        else:
            a = tl.load(A + elem_offs, mask=mask).to(tl.float32)
            b = tl.load(B + elem_offs, mask=mask).to(tl.float32)

    s = 1.0 / (1.0 + tl.exp2(-a * 1.4426950408889634))
    y = a * s * b

    if IS_EXACT:
        if EVICT_FIRST:
            tl.store(Y + elem_offs, y.to(Y.dtype.element_ty), eviction_policy="evict_first")
        else:
            tl.store(Y + elem_offs, y.to(Y.dtype.element_ty))
    else:
        if EVICT_FIRST:
            tl.store(Y + elem_offs, y.to(Y.dtype.element_ty), mask=mask, eviction_policy="evict_first")
        else:
            tl.store(Y + elem_offs, y.to(Y.dtype.element_ty), mask=mask)


@triton.jit
def _silu_mul_prefill_large_kernel(A, B, Y):
    pid = tl.program_id(0)
    offs = pid * 4096 + tl.arange(0, 4096)
    a = tl.load(A + offs, eviction_policy="evict_first").to(tl.float32)
    b = tl.load(B + offs, eviction_policy="evict_first").to(tl.float32)
    ab = a * b
    inv = 1.0 / (1.0 + tl.exp2(-a * 1.4426950408889634))
    y = ab * inv
    tl.store(Y + offs, y.to(Y.dtype.element_ty), eviction_policy="evict_first")


@triton.jit
def _silu_mul_prefill_large_2x4096_kernel(A, B, Y):
    pid = tl.program_id(0)
    base = pid * 8192
    offs0 = base + tl.arange(0, 4096)
    a0 = tl.load(A + offs0, eviction_policy="evict_first").to(tl.float32)
    b0 = tl.load(B + offs0, eviction_policy="evict_first").to(tl.float32)
    ab0 = a0 * b0
    inv0 = 1.0 / (1.0 + tl.exp2(-a0 * 1.4426950408889634))
    y0 = ab0 * inv0
    tl.store(Y + offs0, y0.to(Y.dtype.element_ty), eviction_policy="evict_first")

    offs1 = offs0 + 4096
    a1 = tl.load(A + offs1, eviction_policy="evict_first").to(tl.float32)
    b1 = tl.load(B + offs1, eviction_policy="evict_first").to(tl.float32)
    ab1 = a1 * b1
    inv1 = 1.0 / (1.0 + tl.exp2(-a1 * 1.4426950408889634))
    y1 = ab1 * inv1
    tl.store(Y + offs1, y1.to(Y.dtype.element_ty), eviction_policy="evict_first")


_RMS_1 = _rmsnorm_1x4096_kernel[_GRID_1]
_SILU_1 = _silu_mul_4096_kernel[_GRID_1]
_RMS_2ROW_1024 = _rmsnorm_4096_2row_kernel[_GRID_1024]
_SILU_1024 = _silu_mul_prefill_exact_8192_kernel[_GRID_1024]
_SILU_2048 = _silu_mul_prefill_exact_4096_kernel[_GRID_2048]
_RMS_16384 = _rmsnorm_4096_16384_kernel[_GRID_16384]
_SILU_16384 = _silu_mul_prefill_large_kernel[_GRID_16384]
_SILU_8192 = _silu_mul_prefill_large_2x4096_kernel[_GRID_8192]


def triton_rmsnorm(x, w):
    M, N = x.shape
    y = torch.empty_like(x)

    if N == 4096:
        if M == 1:
            _RMS_1(x, w, y)
        elif M == 2048:
            _RMS_2ROW_1024(x, w, y)
        elif M == 16384:
            _RMS_16384(x, w, y, num_warps=32, num_stages=2)
        elif M <= 4096:
            _rmsnorm_4096_kernel[(M,)](x, w, y, x.stride(0))
        else:
            _rmsnorm_4096_kernel[(M,)](x, w, y, x.stride(0), num_warps=8, num_stages=2)
    else:
        BLOCK = min(triton.next_power_of_2(N), 4096)
        if M == 1:
            num_warps = 8 if BLOCK > 2048 else 4
            _rmsnorm_kernel[(1,)](
                x, w, y, x.stride(0), N, EPS,
                BLOCK=BLOCK, num_warps=num_warps,
            )
        else:
            num_warps = 4 if BLOCK <= 2048 else 8
            _rmsnorm_kernel[(M,)](
                x, w, y, x.stride(0), N, EPS,
                BLOCK=BLOCK, num_warps=num_warps, num_stages=2,
            )
    return y


def triton_silu_mul(a, b):
    y = torch.empty_like(a)
    n = a.numel()

    if n == 4096:
        _SILU_1(a, b, y)
    elif n < 4096:
        BLOCK = 4096
        _silu_mul_small_kernel[(1,)](
            a, b, y, n, BLOCK=BLOCK,
            num_warps=4,
        )
    elif n == 8388608:
        _SILU_2048(a, b, y)
    elif n == 67108864:
        _SILU_16384(a, b, y, num_warps=32, num_stages=1)
    elif n > 16 * 1024 * 1024 and n % 4096 == 0:
        _silu_mul_prefill_large_kernel[(n // 4096,)](a, b, y, num_warps=32)
    elif n <= 16 * 1024 * 1024 and n % 4096 == 0:
        _silu_mul_prefill_exact_kernel[(n // 4096,)](a, b, y)
    elif n <= 16 * 1024 * 1024:
        BLOCK = 1024
        VEC = 4
        grid = (triton.cdiv(n, BLOCK * VEC),)
        num_warps = 4
        IS_EXACT = (n % (BLOCK * VEC) == 0)
        EVICT_FIRST = False
        _silu_mul_kernel[grid](
            a, b, y, n, BLOCK=BLOCK, VEC=VEC, IS_EXACT=IS_EXACT, EVICT_FIRST=EVICT_FIRST,
            num_warps=num_warps, num_stages=2,
        )
    else:
        BLOCK = 1024
        VEC = 4
        grid = (triton.cdiv(n, BLOCK * VEC),)
        num_warps = 32
        IS_EXACT = (n % (BLOCK * VEC) == 0)
        EVICT_FIRST = True
        _silu_mul_kernel[grid](
            a, b, y, n, BLOCK=BLOCK, VEC=VEC, IS_EXACT=IS_EXACT, EVICT_FIRST=EVICT_FIRST,
            num_warps=num_warps,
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
    "schema": "scdo.nebius.live-evolve-r105.v1",
    "round": 105,
    "generator_model": "nvidia/Nemotron-3.5-Super-VL",
    "generator_response_id": "chatcmpl-87d196d64e8e7e74",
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
