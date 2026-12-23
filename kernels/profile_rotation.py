"""Offline only. Compare fused FWHT to the API's FP32 matmul and BF16 cast."""
import torch
import triton
import triton.language as tl


@triton.jit
def _rotate(x, d, out, K: tl.constexpr):
    offset = tl.program_id(0) * 512 + tl.arange(0, 512)
    v = tl.load(x + offset).to(tl.float32) * tl.load(d + offset % K).to(tl.float32)
    # One butterfly, then rotate the low index bit to the high end. After
    # nine stages the natural 512-column order is restored.
    for _ in tl.static_range(9):
        a, b = tl.split(tl.reshape(v, (256, 2)))
        v = tl.reshape(tl.trans(tl.join(a + b, a - b)), (512,))
    normalized = v * 0.04419417382415922  # 1 / sqrt(512)
    tl.store(out + offset, normalized)


def fused(x, d, warps):
    k = d.numel()
    if not k or k % 512 or x.shape[-1] != k or not (x.is_contiguous() and d.is_contiguous()):
        raise ValueError("Expected contiguous 512-column groups")
    out = torch.empty_like(x, dtype=torch.bfloat16)
    _rotate[(x.numel() // 512,)](x, d, out, k, num_warps=warps)
    return out


@torch.inference_mode()
def main():
    import chat
    from profile_verify import graph_us
    from puli_sglang import rot
    from verify_dot import _metrics

    torch.manual_seed(234)
    tensors = chat.layer(0, chat.load_file(chat.here / "scales.st"), "cuda")
    scales = [tensors[name + ".weight.d"] for name in
              ("self_attn.q_proj", "self_attn.gate_proj", "self_attn.o_proj",
               "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj")]
    for rows in (1, 2, 4, 8, 12, 16):
        pairs = [(torch.randn((rows, d.numel()), device="cuda", dtype=torch.bfloat16), d)
                 for d in scales]
        base, ref = graph_us(lambda: [rot(x * d).bfloat16() for x, d in pairs])
        for warps in (1, 2, 4):
            elapsed, actual = graph_us(lambda: [fused(x, d, warps) for x, d in pairs])
            if not all(torch.isfinite(y).all() for y in actual):
                raise ValueError("Nonfinite FWHT")
            print(f"rows={rows} warps={warps} matmul_us={base:.2f} fused_us={elapsed:.2f} "
                  f"saved_ms_52_layers={(base - elapsed) * .052:.3f}",
                  _metrics(torch.cat(actual, -1), torch.cat(ref, -1)))


if __name__ == "__main__":
    with torch.cuda.stream(torch.cuda.Stream()):
        main()
