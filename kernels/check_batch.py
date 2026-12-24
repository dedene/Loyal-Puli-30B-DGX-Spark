"""Compare the SGLang projection kernels with independent packed decodes."""
import argparse
from functools import partial

import torch

import chat
import packed_ops
from batch import head, project
from trit_gemv import pack
from verify import median_us


def profile(name, fn, x, ref):
    b = x.size(0)

    def measure(**kwargs):
        run = partial(fn, x, **kwargs)
        print(name, b, kwargs, "exact", torch.equal(run(), ref), median_us(run), "us")

    for w in (2, 4, 8):
        measure(warps=w)
    if name == "lm_head":
        for w in (2, 4):
            if b > 4:
                measure(warps=w, single_tile=True)
            measure(warps=w, single_tile=True, pairs=True)
    elif b > 4:
        measure(warps=8, single_tile=True)


def check(matrix, name, fn, sizes, args):
    k = matrix.d.numel()
    warps = 2 if name == "lm_head" else args.warps
    for b in sizes:
        for _ in range(1 if args.verify_block or args.profile else 4):
            x = torch.randn((b, k), device="cuda", dtype=torch.bfloat16)
            ref = torch.stack([packed_ops.linear(row, matrix.q, matrix.s, matrix.g, matrix.r)
                               for row in x])
            if not args.profile:
                torch.testing.assert_close(fn(x, warps=warps), ref, atol=0, rtol=0)
        if args.profile:
            profile(name, fn, x, ref)
        elif not args.verify_block:
            print(name, b, median_us(partial(fn, x, warps=warps)), "us")
    if not args.profile:
        print(f"{name} exact for {sizes}")


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--verify-block", type=int, choices=(1, 2, 3, 4, 6, 8))
    mode.add_argument("--profile", action="store_true")
    parser.add_argument("--warps", type=int, choices=(2, 4, 8), default=2)
    args = parser.parse_args()
    block = args.verify_block
    sizes = (1, 2, 3, 4, 6, 8, 9, 12, 16) if not block else tuple(i * block for i in range(1, 5))
    if args.profile:
        sizes = (3, 4, 8, 16)
    torch.manual_seed(234)
    tensors = chat.load_file(chat.here / "head.st", device="cuda")
    output = chat.Matrix(tensors, "lm_head.weight")
    check(output, "lm_head", partial(head, q=output.q, scale=output.s), sizes, args)
    scales = chat.load_file(chat.here / "scales.st")
    layer = chat.layer(0, scales, "cuda")
    for name in ("mlp.up_proj", "mlp.down_proj", "self_attn.q_proj", "self_attn.o_proj",
                 "self_attn.gate_proj", "mlp.gate_proj"):
        if args.profile and name.endswith(".gate_proj"):
            continue
        a = chat.Matrix(layer, name + ".weight")
        grouped = pack(a.q, (a.s.size(0), a.d.numel()))
        check(a, name, partial(project, q=grouped, s=a.s, g=a.g, r=a.r), sizes, args)


if __name__ == "__main__":
    main()
