"""Compare the SGLang projection kernels with independent packed decodes."""
import torch

import chat
import packed_ops
from batch import head, project
from trit_gemv import pack
from verify import median_us


def check(matrix, name, fn):
    k = matrix.d.numel()
    for b in (1, 2, 3, 4):
        for _ in range(4):
            x = torch.randn((b, k), device="cuda", dtype=torch.bfloat16)
            ref = torch.stack([packed_ops.linear(row, matrix.q, matrix.s, matrix.g, matrix.r)
                               for row in x])
            torch.testing.assert_close(fn(x), ref, atol=0, rtol=0)
        print(name, b, median_us(lambda: fn(x)), "us")


@torch.inference_mode()
def main():
    torch.manual_seed(234)
    tensors = chat.load_file(chat.here / "head.st", device="cuda")
    output = chat.Matrix(tensors, "lm_head.weight")
    check(output, "lm_head", lambda x: head(x, output.q, output.s))
    scales = chat.load_file(chat.here / "scales.st")
    layer = chat.layer(0, scales, "cuda")
    for name in ("mlp.up_proj", "mlp.down_proj", "self_attn.q_proj", "self_attn.o_proj"):
        a = chat.Matrix(layer, name + ".weight")
        grouped = (pack(a.q, (a.s.size(0), a.d.numel())), a.s, a.g, a.r)
        check(a, name, lambda x, args=grouped: project(x, *args))


if __name__ == "__main__":
    main()
