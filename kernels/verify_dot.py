"""Experimental tl.dot kernels sharing a weight tile across 4..32 tokens.

Uses trit_gemv.pack five-row grouping and the same scales as trit_gemv._scale,
and nibble-packed 4-bit weights for lm_head. Intended for DFlash verification
experiments (M=4..32); FP32 accumulation order and BF16 weight tiles differ from
single-token packed_ops._mv (no bit-exactness claimed).
"""

from __future__ import annotations

import sys

import torch
import triton
import triton.language as tl

_DOT_CONFIGS = [
    triton.Config({"BLOCK_N": 16, "BLOCK_K": 128}, num_warps=4, num_stages=2),
    triton.Config({"BLOCK_N": 16, "BLOCK_K": 128}, num_warps=4, num_stages=3),
    triton.Config({"BLOCK_N": 32, "BLOCK_K": 64}, num_warps=4, num_stages=2),
    triton.Config({"BLOCK_N": 32, "BLOCK_K": 128}, num_warps=4, num_stages=2),
    triton.Config({"BLOCK_N": 32, "BLOCK_K": 128}, num_warps=4, num_stages=3),
    triton.Config({"BLOCK_N": 64, "BLOCK_K": 64}, num_warps=4, num_stages=2),
]


@triton.jit
def _dot(x, w, acc, RESIDUAL: tl.constexpr):
    # x is already BF16. Only the reconstructed FP32 weights need splitting.
    hi = w.to(tl.bfloat16)
    acc = tl.dot(x, tl.trans(hi), acc)
    if RESIDUAL:
        lo = (w - hi.to(tl.float32)).to(tl.bfloat16)
        acc = tl.dot(x, tl.trans(lo), acc)
    return acc


# Tune the narrow reference first and reuse its K tile for the wide trial.
@triton.autotune(configs=_DOT_CONFIGS, key=["N", "K", "RESIDUAL"])
@triton.jit
def _project_dot_kernel(
    x_ptr,
    q_ptr,
    s_ptr,
    g_ptr,
    r_ptr,
    y_ptr,
    M,
    N: tl.constexpr,
    K: tl.constexpr,
    RESIDUAL: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_n = tl.program_id(0)
    m = tl.arange(0, BLOCK_M)
    m_mask = m < M

    row = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    n_mask = row < N
    row_safe = tl.minimum(row, N - 1)
    row_i64 = row_safe.to(tl.int64)

    # Precompute group index and exact base-3 reciprocal multiplier outside the K loop.
    group = row_i64 // 5
    pos = row_safe % 5
    mul = tl.where(
        pos == 0,
        65536,
        tl.where(pos == 1, 21846, tl.where(pos == 2, 7282, tl.where(pos == 3, 2428, 810))),
    )

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    k_offs = tl.arange(0, BLOCK_K)
    m_i64 = m.to(tl.int64)
    tl.static_assert(BLOCK_K == 64 or BLOCK_K == 128)
    base = tl.load(r_ptr + row_i64).to(tl.float32)

    for step in tl.range(K // BLOCK_K):
        col = step * BLOCK_K + k_offs
        x_tile = tl.load(
            x_ptr + m_i64[:, None] * K + col[None, :],
            mask=m_mask[:, None],
            other=0.0,
            eviction_policy="evict_last",
        )
        byte = tl.load(
            q_ptr + group[:, None] * K + col[None, :],
            eviction_policy="evict_first",
        ).to(tl.int32)
        val = (byte * mul[:, None]) >> 16
        z = val - 3 * ((val * 171) >> 9) - 1
        # A K tile never straddles a 128-column scale group. Broadcast
        # from one code per output row instead of evaluating exp2 per weight.
        code = tl.load(s_ptr + row_i64 * (K // 128) + step * BLOCK_K // 128).to(tl.float32)
        scale = tl.exp2((code - 128.) / 24.) * base
        gains = tl.load(g_ptr + row_i64[:, None] * (K // 64) + col[None, :] // 64).to(tl.int32)
        gi = (gains >> ((col[None, :] // 16 % 4) * 2)) & 3
        lo = tl.where((gi & 1) == 0, .62, .86)
        hi = tl.where((gi & 1) == 0, 1.12, 1.48)
        w = z.to(tl.float32) * (tl.where(gi < 2, lo, hi) * scale[:, None])
        acc = _dot(x_tile, w, acc, RESIDUAL)

    tl.store(
        y_ptr + m_i64[:, None] * N + row.to(tl.int64)[None, :],
        acc.to(tl.bfloat16),
        mask=m_mask[:, None] & n_mask[None, :],
    )


def project(x, q, s, g, r, *, residual=False, wide_mlp=False):
    """Ternary tl.dot projection for 4..32 post-rotation BF16 tokens."""
    n, k = s.shape[0], x.shape[-1]
    m = x.numel() // k
    if not 4 <= m <= 32 or x.dtype != torch.bfloat16 or q.shape != (triton.cdiv(n, 5), k) or k % 512:
        raise ValueError("Expected 4..32 BF16 tokens, five-row packed q, and K % 512 == 0")
    x_2d = x.contiguous().reshape(m, k)
    y = x.new_empty((*x.shape[:-1], n))
    if wide_mlp and m > 16:
        if residual or m not in (18, 24, 32):
            raise ValueError("Wide MLP tiles require single-dot DFlash-6 or DFlash-8 verification")
        # Same launch as the offline sweep, bypassing the narrow autotune cache.
        _project_dot_kernel.fn[(triton.cdiv(n, 64),)](
            x_2d, q, s, g, r, y.reshape(m, n), m, n, k, False, 32, 64, 128,
            num_warps=8, num_stages=2,
        )
        return y
    grid = lambda meta: (triton.cdiv(n, meta["BLOCK_N"]),)
    _project_dot_kernel[grid](x_2d, q, s, g, r, y.reshape(m, n), m, n, k, residual, 16 if m <= 16 else 32)
    return y


# Share the chosen K tile across head widths. A different K tile can change
# the accumulation order of the low and high nibbles.
@triton.autotune(configs=_DOT_CONFIGS, key=["N", "K", "RESIDUAL"])
@triton.jit
def _head_dot_kernel(
    x_ptr,
    q_ptr,
    scale_ptr,
    y_ptr,
    M,
    N: tl.constexpr,
    K: tl.constexpr,
    RESIDUAL: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    HALF_K: tl.constexpr = BLOCK_K // 2
    pid_n = tl.program_id(0)
    m = tl.arange(0, BLOCK_M)
    m_mask = m < M

    row = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    n_mask = row < N
    row_safe = tl.minimum(row, N - 1)
    row_i64 = row_safe.to(tl.int64)
    m_i64 = m.to(tl.int64)

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    k_offs = tl.arange(0, BLOCK_K)
    b_offs = tl.arange(0, HALF_K)

    for step in tl.range(K // BLOCK_K):
        col = step * BLOCK_K + k_offs
        x_raw = tl.load(
            x_ptr + m_i64[:, None] * K + col[None, :],
            mask=m_mask[:, None],
            other=0.0,
            eviction_policy="evict_last",
        )
        x_lo, x_hi = tl.split(tl.reshape(x_raw, (BLOCK_M, HALF_K, 2)))

        b_col = step * HALF_K + b_offs
        byte = tl.load(
            q_ptr + row_i64[:, None] * (K // 2) + b_col[None, :],
            eviction_policy="evict_first",
        ).to(tl.int32)
        sc = tl.load(
            scale_ptr + row_i64[:, None] * (K // 64) + (b_col >> 5)[None, :],
            eviction_policy="evict_first",
        ).to(tl.float32)

        w_lo = ((byte & 15).to(tl.float32) - 7.5) * sc
        w_hi = (((byte >> 4) & 15).to(tl.float32) - 7.5) * sc
        acc = _dot(x_lo, w_lo, acc, RESIDUAL)
        acc = _dot(x_hi, w_hi, acc, RESIDUAL)

    tl.store(
        y_ptr + m_i64[:, None] * N + row.to(tl.int64)[None, :],
        acc.to(tl.bfloat16),
        mask=m_mask[:, None] & n_mask[None, :],
    )


def head(x, q, scale, *, residual=False):
    """Four-bit tl.dot output projection for 4..32 post-rotation BF16 tokens."""
    n, k = scale.shape[0], x.shape[-1]
    m = x.numel() // k
    if (
        not 4 <= m <= 32
        or x.dtype != torch.bfloat16
        or q.shape != (n, k // 2)
        or scale.shape != (n, k // 64)
        or k % 512
    ):
        raise ValueError("Expected 4..32 BF16 tokens, 4-bit head weights, and K % 512 == 0")
    x_2d = x.contiguous().reshape(m, k)
    y = x.new_empty((*x.shape[:-1], n))
    grid = lambda meta: (triton.cdiv(n, meta["BLOCK_N"]),)
    _head_dot_kernel[grid](x_2d, q, scale, y.reshape(m, n), m, n, k, residual, 16 if m <= 16 else 32)
    return y


def _metrics(actual: torch.Tensor, ref: torch.Tensor) -> str:
    diff = actual.float() - ref.float()
    rel_l2 = (diff.norm() / ref.float().norm()).item()
    max_abs = diff.abs().max().item()
    exact = (actual == ref).float().mean().item()
    return f"rel_l2={rel_l2:.3e} max_abs={max_abs:.4g} exact={exact:.4f}"


def trial_tiles(name, weights, k, is_head):
    """Time isolated alternatives without mutating the serving autotuner."""
    from profile_verify import graph_us

    n = weights[1].size(0)
    kernel = _head_dot_kernel if is_head else _project_dot_kernel
    fn = head if is_head else project
    for m in (4, 16, 24, 32):
        x = torch.randn((m, k), device="cuda", dtype=torch.bfloat16)
        base, ref = graph_us(lambda: fn(x, *weights))
        if not torch.isfinite(ref).all():
            raise RuntimeError(f"Nonfinite {name} reference")
        # Preserve the selected K width to keep nibble accumulation order.
        cfg = kernel.best_config
        bk = cfg.kwargs["BLOCK_K"]
        bm = 16 if m <= 16 else 32
        print(f"control {name} M={m} Ktile={bk} Ntile={cfg.kwargs['BLOCK_N']} "
              f"warps={cfg.num_warps} stages={cfg.num_stages} us={base:.2f}")
        y = torch.empty_like(ref)
        for bn in ((32, 64, 128) if is_head else (16, 32, 64)):
            for warps in (2, 4, 8):
                def run():
                    kernel.fn[(triton.cdiv(n, bn),)](
                        x, *weights, y, m, n, k, False, bm, bn, bk,
                        num_warps=warps, num_stages=2,
                    )
                    return y

                y.fill_(float("nan"))
                try:
                    elapsed, out = graph_us(run)
                except triton.runtime.errors.OutOfResources:
                    print(f"skip {name} M={m} Ntile={bn} warps={warps} resource limit")
                    continue
                print(f"candidate {name} M={m} Ntile={bn} warps={warps} "
                      f"us={elapsed:.2f} exact={torch.equal(out, ref)}")


def _bench_one(name: str, matrix, fn, packed_bytes: int, is_head: bool) -> None:
    import packed_ops
    from verify import median_us

    n, k = matrix.s.shape[0], matrix.d.numel()
    w_bf16 = torch.empty((n, k), device="cuda", dtype=torch.bfloat16)
    packed_ops._expand[(n * k // 512,)](
        matrix.q,
        matrix.s,
        matrix.s if is_head else matrix.g,
        matrix.s if is_head else matrix.r,
        w_bf16,
        k,
        is_head,
        512,
    )

    print(f"\n=== {name} (N={n}, K={k}, packed={packed_bytes / 1e6:.2f} MB) ===")
    for m in (4, 8, 12, 16):
        x = torch.randn((m, k), device="cuda", dtype=torch.bfloat16)
        out = fn(x)
        if not torch.isfinite(out).all():
            raise RuntimeError(f"Non-finite output for {name} M={m}")
        ref_packed = torch.stack(
            [packed_ops.linear(row, matrix.q, matrix.s, matrix.g, matrix.r) for row in x]
        )
        ref_bf16 = torch.nn.functional.linear(x, w_bf16)
        us_dot = median_us(lambda: fn(x))
        us_bf16 = median_us(lambda: torch.nn.functional.linear(x, w_bf16))
        gbps = packed_bytes / us_dot / 1000.0
        print(
            f"M={m:2d}: dot={us_dot:6.1f} us ({gbps:5.1f} GB/s)  bf16={us_bf16:6.1f} us | "
            f"vs_packed({_metrics(out, ref_packed)}) | vs_bf16({_metrics(out, ref_bf16)})"
        )


@torch.inference_mode()
def main() -> None:
    import chat
    from trit_gemv import pack

    print(torch.cuda.get_device_name(), torch.__version__, "triton", triton.__version__)
    torch.manual_seed(20261223)

    scales = chat.load_file(chat.here / "scales.st")
    layer0 = chat.layer(0, scales, "cuda")
    sweep = sys.argv[1:] == ["--tiles"]
    for name in ("mlp.up_proj", "mlp.down_proj"):
        mat = chat.Matrix(layer0, name + ".weight")
        n, k = mat.s.shape[0], mat.d.numel()
        grouped = pack(mat.q, (n, k))
        if sweep:
            trial_tiles(name, (grouped, mat.s, mat.g, mat.r), k, False)
            continue
        nbytes = sum(t.nbytes for t in (grouped, mat.s, mat.g, mat.r))
        _bench_one(name, mat, lambda x, q=grouped, m=mat: project(x, q, m.s, m.g, m.r), nbytes, False)

    head_tensors = chat.load_file(chat.here / "head.st", device="cuda")
    head_mat = chat.Matrix(head_tensors, "lm_head.weight")
    if sweep:
        return trial_tiles("lm_head", (head_mat.q, head_mat.s), head_mat.d.numel(), True)
    head_bytes = head_mat.q.nbytes + head_mat.s.nbytes
    _bench_one(
        "lm_head",
        head_mat,
        lambda x, m=head_mat: head(x, m.q, m.s),
        head_bytes,
        True,
    )


if __name__ == "__main__":
    if sys.argv[1:] == ["--tiles"]:
        with torch.cuda.stream(torch.cuda.Stream()):
            main()
    else:
        main()
