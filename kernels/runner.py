"""Install a process-local Matrix implementation before loading the checkpoint."""
import os

import torch
import chat
import packed_ops
import trit_gemv

OriginalMatrix = chat.Matrix
original_load = chat.load


def load():
    from norm import optimize
    model, head = original_load()
    optimize(model)
    return model, head


class PackedMatrix(OriginalMatrix):
    def __init__(self, tensors, key):
        super().__init__(tensors, key)
        if self.g is not None:
            self.q = trit_gemv.pack(self.q, (self.s.size(0), self.d.numel()))
        elif self.q.dtype == torch.int8:
            # Stock converts a few value projections on every step. Cache the
            # identical BF16 matrix. Other non-ternary projections stay packed.
            weight = self.q.float().reshape(-1, 64) * self.s.float().reshape(-1, 1)
            self.q = weight.view_as(self.q).bfloat16()

    def forward(self, x):
        # BF16 * FP16 promotes to FP32, avoiding two conversion kernels.
        if x.dtype == torch.bfloat16 and self.d.dtype == torch.float16:
            scaled = x * self.d
        else:
            scaled = x.float() * self.d.float()
        z = chat.rot(scaled).to(x.dtype)
        if self.g is not None:
            return trit_gemv.linear(z, self.q, self.s, self.g, self.r)
        if self.q.dtype == torch.bfloat16:
            return torch.nn.functional.linear(z, self.q)
        return packed_ops.linear(z, self.q, self.s, self.g, self.r)


def install(mode):
    chat.load = load if mode == "direct" else original_load
    chat.Matrix = {"stock": OriginalMatrix, "direct": PackedMatrix}[mode]


if __name__ == "__main__":
    import sys

    install(os.environ["PULI_KERNEL"])
    if sys.argv[1:] == ["--check"]:
        from check import main
        raise SystemExit(main())
    chat.main()
