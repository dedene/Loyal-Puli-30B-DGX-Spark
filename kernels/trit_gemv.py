"""Pack five output rows into one byte per column and share loads of x."""
import torch
import triton
import triton.language as tl


@triton.jit
def _digit(byte, pos):
    # ceil(2**16 / 3**pos) is exact after shifting for every uint8 input.
    mul = tl.where(pos == 0, 65536, tl.where(pos == 1, 21846, tl.where(
        pos == 2, 7282, tl.where(pos == 3, 2428, 810))))
    value = (byte * mul) >> 16
    return value - 3 * ((value * 171) >> 9)


@triton.jit
def _pack(q, out, N: tl.constexpr, K: tl.constexpr):
    group = tl.program_id(0)
    col = tl.program_id(1) * 512 + tl.arange(0, 512)
    bits = tl.full((512,), 0, tl.int32)
    for j in tl.static_range(5):
        row = group * 5 + (4 - j)
        i = row * K + col
        byte = tl.load(q + i // 5, mask=row < N, other=0).to(tl.int32)
        bits = bits * 3 + _digit(byte, i % 5)
    tl.store(out + group * K + col, bits)


def pack(q, shape):
    n, k = shape
    if (n <= 0 or k <= 0 or k % 512 or q.dtype != torch.uint8 or not q.is_contiguous()
            or q.numel() != (n * k + 4) // 5 or n * k > 2**31 - 1):
        raise ValueError("Unexpected packed matrix")
    out = q.new_empty((triton.cdiv(n, 5), k))
    _pack[(out.size(0), k // 512)](q, out, n, k)
    return out


@triton.jit
def _scale(s, g, r, row, col, K: tl.constexpr):
    code = tl.load(s + row * (K // 128) + col // 128).to(tl.float32)
    b = tl.load(g + row * (K // 64) + col // 64).to(tl.int32)
    gi = (b >> ((col // 16 % 4) * 2)) & 3
    lo = tl.where((gi & 1) == 0, .62, .86)
    hi = tl.where((gi & 1) == 0, 1.12, 1.48)
    scale = tl.exp2((code - 128.) / 24.) * tl.load(r + row).to(tl.float32)
    return tl.where(gi < 2, lo, hi) * scale


@triton.jit
def _sum(a):
    # Recreate the four-warp reduction with two warps: 4 values per
    # logical thread, 32 threads per logical warp, then 4 partial sums.
    # Explicit pairings matter: (0+2)+(1+3) for each group of four.
    parts = tl.reshape(a, (4, 16, 2, 2, 2))
    thread = tl.sum(tl.sum(parts, axis=3), axis=3)
    warp = tl.sum(tl.sum(thread, axis=1), axis=1)
    return tl.sum(tl.sum(tl.reshape(warp, (2, 2)), axis=0), axis=0)


@triton.jit
def _decode(x, q, s, g, r, y, N: tl.constexpr, K: tl.constexpr):
    group = tl.program_id(0)
    row = group * 5
    lane = tl.arange(0, 512)
    a0 = tl.full((512,), 0., tl.float32)
    a1 = tl.full((512,), 0., tl.float32)
    a2 = tl.full((512,), 0., tl.float32)
    a3 = tl.full((512,), 0., tl.float32)
    a4 = tl.full((512,), 0., tl.float32)
    for step in tl.range(K // 512):
        col = step * 512 + lane
        v = tl.load(x + col, eviction_policy="evict_last").to(tl.float32)
        b = tl.load(q + group * K + col, eviction_policy="evict_first").to(tl.int32)
        b1 = (b * 171) >> 9
        b2 = (b1 * 171) >> 9
        b3 = (b2 * 171) >> 9
        b4 = (b3 * 171) >> 9
        a0 += (b - b1 * 3 - 1).to(tl.float32) * _scale(s, g, r, row, col, K) * v
        a1 += (b1 - b2 * 3 - 1).to(tl.float32) * _scale(s, g, r, tl.minimum(row + 1, N - 1), col, K) * v
        a2 += (b2 - b3 * 3 - 1).to(tl.float32) * _scale(s, g, r, tl.minimum(row + 2, N - 1), col, K) * v
        a3 += (b3 - b4 * 3 - 1).to(tl.float32) * _scale(s, g, r, tl.minimum(row + 3, N - 1), col, K) * v
        a4 += (b4 - 1).to(tl.float32) * _scale(s, g, r, tl.minimum(row + 4, N - 1), col, K) * v
    tl.store(y + row, _sum(a0))
    tl.store(y + row + 1, _sum(a1), mask=row + 1 < N)
    tl.store(y + row + 2, _sum(a2), mask=row + 2 < N)
    tl.store(y + row + 3, _sum(a3), mask=row + 3 < N)
    tl.store(y + row + 4, _sum(a4), mask=row + 4 < N)


@triton.jit
def _expand(q, s, g, r, w, K: tl.constexpr):
    row = tl.program_id(0)
    col = tl.program_id(1) * 512 + tl.arange(0, 512)
    byte = tl.load(q + row // 5 * K + col).to(tl.int32)
    z = _digit(byte, row % 5) - 1
    tl.store(w + row * K + col, z.to(tl.float32) * _scale(s, g, r, row, col, K))


def linear(x, q, s, g, r):
    n, k = s.shape[0], x.shape[-1]
    if q.shape != (triton.cdiv(n, 5), k) or k % 512:
        raise ValueError("Expected five-row groups")
    if x.numel() == k:
        y = x.new_empty((*x.shape[:-1], n))
        _decode[(q.size(0),)](x.contiguous(), q, s, g, r, y, n, k, num_warps=2)
        return y
    w = x.new_empty((n, k))
    _expand[(n, k // 512)](q, s, g, r, w, k)
    return torch.nn.functional.linear(x, w)
