"""Small batches of packed ternary projections for SGLang decode."""
import triton
import triton.language as tl
from trit_gemv import _scale, _sum


@triton.jit
def _batch(x, q, s, g, r, y, N: tl.constexpr, K: tl.constexpr, B: tl.constexpr):
    group = tl.program_id(0)
    row = group * 5
    lane = tl.arange(0, 512)
    acc = ()
    for i in tl.static_range(5 * B):
        acc += (tl.full((512,), 0., tl.float32),)
    for step in tl.range(K // 512):
        col = step * 512 + lane
        values = ()
        for t in tl.static_range(B):
            values += (tl.load(x + t * K + col, eviction_policy="evict_last").to(tl.float32),)
        byte = tl.load(q + group * K + col, eviction_policy="evict_first").to(tl.int32)
        updated = ()
        for j in tl.static_range(5):
            quotient = (byte * 171) >> 9
            digit = byte - quotient * 3 - 1
            byte = quotient
            w = digit.to(tl.float32) * _scale(s, g, r, tl.minimum(row + j, N - 1), col, K)
            for t in tl.static_range(B):
                updated += (acc[j * B + t] + w * values[t],)
        acc = updated
    for j in tl.static_range(5):
        for t in tl.static_range(B):
            tl.store(y + t * N + row + j, _sum(acc[j * B + t]), mask=row + j < N)


def project(x, q, s, g, r):
    n, k = s.shape[0], x.shape[-1]
    count = x.numel() // k
    if not 1 <= count <= 4 or q.shape != (triton.cdiv(n, 5), k) or k % 512:
        raise ValueError("Expected 1 to 4 inputs and five-row groups")
    y = x.new_empty((*x.shape[:-1], n))
    _batch[(q.size(0),)](x.contiguous(), q, s, g, r, y, n, k, count, num_warps=2)
    return y


@triton.jit
def _head(x, q, scale, y, N: tl.constexpr, K: tl.constexpr, B: tl.constexpr):
    row = tl.program_id(0)
    lane = tl.arange(0, 512)
    acc = ()
    for i in tl.static_range(B):
        acc += (tl.full((512,), 0., tl.float32),)
    for step in tl.range(K // 512):
        col = step * 512 + lane
        b = tl.load(q + row * (K // 2) + col // 2).to(tl.int32)
        z = (b >> (4 * (col % 2))) & 15
        s = tl.load(scale + row * (K // 64) + col // 64).to(tl.float32)
        w = (z.to(tl.float32) - 7.5) * s
        updated = ()
        for t in tl.static_range(B):
            updated += (acc[t] + w * tl.load(x + t * K + col).to(tl.float32),)
        acc = updated
    for t in tl.static_range(B):
        tl.store(y + t * N + row, _sum(acc[t]))


def head(x, q, scale):
    n, k = scale.shape[0], x.shape[-1]
    count = x.numel() // k
    if not 1 <= count <= 4 or q.shape != (n, k // 2) or scale.shape != (n, k // 64) or k % 512:
        raise ValueError("Unexpected output projection")
    y = x.new_empty((*x.shape[:-1], n))
    _head[(n,)](x.contiguous(), q, scale, y, n, k, count, num_warps=2)
    return y
