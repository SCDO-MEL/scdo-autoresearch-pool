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
