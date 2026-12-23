"""Compare the packed GPU kernels on real layers. No network or weight writes."""
import statistics

import torch
import triton
import triton.language as tl

import chat
import packed_ops
import trit_gemv
import norm


@triton.jit
def _read(x, out):
    i = tl.program_id(0)
    value = tl.load(x + i * 2048 + tl.arange(0, 2048))
    tl.store(out + i, tl.sum(value, 0))


def bandwidth():
    x = torch.randn(256 * 1024 * 1024, device="cuda")
    out = x.new_empty((x.numel() // 2048,))
    us = median_us(lambda: _read[(out.numel(),)](x, out, num_warps=4))
    print(f"1 GiB streaming reduction: {x.nbytes / us / 1000:.2f} GB/s")


def median_us(fn):
    for _ in range(5):
        fn()
    samples = []
    for _ in range(7):
        start, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
        start.record()
        for _ in range(25):
            fn()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end) * 1000 / 25)
    return round(statistics.median(samples), 2)


def compare(label, actual, expected):
    err = (actual.float() - expected.float()).norm() / expected.float().norm()
    exact = (actual == expected).float().mean().item()
    print(f"  {label} exact={exact:.6f} relative_l2={float(err):.6g}")
    return torch.equal(actual, expected)


def check_norms():
    for layer, shape in [
        (norm.MuseGlimmerTextCenteredRMSNorm(6656), (1, 1, 6656)),
        (norm.MuseGlimmerRMSNorm(128, with_scale=False), (1, 32, 1, 128)),
        (norm.MuseGlimmerRMSNorm(128, with_scale=False), (1, 2, 1, 128)),
    ]:
        layer = layer.cuda().bfloat16()
        if hasattr(layer, "weight"):
            layer.weight.normal_()
        original = layer.forward
        norm.fuse(layer)
        for exponent in (-12, -6, 0, 6):
            for _ in range(32):
                x = torch.randn(shape, dtype=torch.bfloat16, device="cuda") * (2.0 ** exponent)
                torch.testing.assert_close(layer(x), original(x), rtol=0, atol=0)
        print("Exact RMSNorm", shape)


@torch.inference_mode()
def main():
    print(torch.cuda.get_device_name(), torch.__version__)
    torch.manual_seed(20261223)
    bandwidth()
    failed = set()
    scales = chat.load_file(chat.here / "scales.st")
    for idx, part in [(0, "mlp.up_proj"), (20, "mlp.down_proj"),
                      (51, "self_attn.q_proj"), (25, "self_attn.o_proj")]:
        layer = chat.layer(idx, scales, "cuda")
        a = chat.Matrix(layer, part + ".weight")
        n, k = a.s.size(0), a.d.numel()
        print(idx, part, n, k)
        data = (a.q, a.s, a.g, a.r)
        direct = (trit_gemv.pack(a.q, (n, k)), *data[1:])
        x = torch.randn((1, 1, k), device="cuda", dtype=torch.bfloat16)
        for _ in range(16):
            x.normal_()
            expected = packed_ops.linear(x, *data)
            actual = trit_gemv.linear(x, *direct)
            if not torch.equal(actual, expected):
                compare("decode", actual, expected)
                failed.add(part)
        prompt = torch.randn((1, 5, k), device="cuda", dtype=torch.bfloat16)
        if not compare("prefill", trit_gemv.linear(prompt, *direct), packed_ops.linear(prompt, *data)):
            failed.add(part)
        stock = median_us(lambda: packed_ops.linear(x, *data))
        us = median_us(lambda: trit_gemv.linear(x, *direct))
        gbps = sum(v.nbytes for v in direct) / us / 1000
        print(f"stock {stock} us, direct {us} us, {gbps:.1f} effective GB/s")
    check_norms()
    if failed:
        raise AssertionError(f"Differences from stock: {sorted(failed)}")


if __name__ == "__main__":
    main()
