"""Small batches of packed ternary projections for SGLang decode."""
import triton
import triton.language as tl
from trit_gemv import _scale, _sum


def tiles(count):
    # Keep neighbouring programs on the same weights. Increasing B above
    # four in the original two-warp kernel would need >160 registers per thread.
    if count in (1, 2, 3, 4):
        return 1
    if count in (6, 8, 9, 12, 16, 18, 24, 32):
        return count // (4 if count % 4 == 0 else 3)
    raise ValueError(f"Unsupported packed row count: {count}")


@triton.jit
def _batch(x, q, s, g, r, y, N: tl.constexpr, K: tl.constexpr, B: tl.constexpr,
           TILES: tl.constexpr):
    group = tl.program_id(0) // TILES
    first = (tl.program_id(0) % TILES) * B
    x = x + first * K
    y = y + first * N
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


def project(x, q, s, g, r, *, warps=2, single_tile=False):
    n, k = s.shape[0], x.shape[-1]
    count = x.numel() // k
    groups = tiles(count)
    if single_tile:
        if count > 4 and warps < 8:
            raise ValueError("Wide ternary tiles require eight warps")
        groups = 1
    if q.shape != (triton.cdiv(n, 5), k) or k % 512:
        raise ValueError("Expected five-row groups")
    y = x.new_empty((*x.shape[:-1], n))
    batch = count // groups
    _batch[(q.size(0) * groups,)](x.contiguous(), q, s, g, r, y, n, k,
                                  batch, groups, num_warps=warps if batch >= 3 else 2)
    return y


@triton.jit
def _head(x, q, scale, y, N: tl.constexpr, K: tl.constexpr, B: tl.constexpr,
          TILES: tl.constexpr, PAIRS: tl.constexpr):
    row = tl.program_id(0) // TILES
    first = (tl.program_id(0) % TILES) * B
    x = x + first * K
    y = y + first * N
    lane = tl.arange(0, 512)
    acc = ()
    for i in tl.static_range(B):
        acc += (tl.full((512,), 0., tl.float32),)
    for step in tl.range(K // 512):
        col = step * 512 + lane
        if PAIRS:
            offset = step * 256 + tl.arange(0, 256)
            b = tl.load(q + row * (K // 2) + offset).to(tl.int32)
            z = tl.interleave(b & 15, b >> 4)
        else:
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


def head(x, q, scale, *, warps=2, pairs=False, single_tile=False):
    n, k = scale.shape[0], x.shape[-1]
    count = x.numel() // k
    groups = tiles(count)
    if single_tile:
        # The head has one accumulator per token instead of five. Larger
        # tiles may therefore fit without spilling. Profile this separately.
        groups = 1
    if q.shape != (n, k // 2) or scale.shape != (n, k // 64) or k % 512:
        raise ValueError("Unexpected output projection")
    y = x.new_empty((*x.shape[:-1], n))
    _head[(n * groups,)](x.contiguous(), q, scale, y, n, k, count // groups, groups, pairs,
                         num_warps=warps)
    return y
