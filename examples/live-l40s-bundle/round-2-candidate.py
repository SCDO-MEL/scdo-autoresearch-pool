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
