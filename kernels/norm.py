"""Fuse the elementwise stages of Glimmer RMSNorm around the original mean."""
import torch
import triton
import triton.language as tl
from transformers.models.muse_glimmer.modeling_muse_glimmer import (
    MuseGlimmerRMSNorm, MuseGlimmerTextCenteredRMSNorm,
)


@triton.jit
def _square(x, y, length):
    i = tl.program_id(0) * 512 + tl.arange(0, 512)
    v = tl.load(x + i, mask=i < length, other=0).to(tl.float32)
    tl.store(y + i, v * v, mask=i < length)


@triton.jit
def _finish(x, mean, weight, y, eps, K: tl.constexpr, CENTER: tl.constexpr):
    row = tl.program_id(0)
    col = tl.program_id(1) * 128 + tl.arange(0, 128)
    i = row * K + col
    z = tl.load(x + i).to(tl.float32) * tl.rsqrt(tl.load(mean + row) + eps)
    if weight is not None:
        w = tl.load(weight + col).to(tl.float32)
        if CENTER:
            w = 1.0 + w
        z *= w
    tl.store(y + i, z)


def fuse(layer):
    original = layer.forward
    center = isinstance(layer, MuseGlimmerTextCenteredRMSNorm)

    def forward(x):
        k = x.shape[-1]
        if x.dtype != torch.bfloat16 or not x.is_contiguous() or k % 128 or x.numel() > 6656:
            return original(x)
        sq = torch.empty_like(x, dtype=torch.float32)
        _square[(triton.cdiv(x.numel(), 512),)](x, sq, x.numel())
        mean = sq.mean(-1, keepdim=True)
        y = torch.empty_like(x)
        _finish[(x.numel() // k, k // 128)](x, mean, getattr(layer, "weight", None), y, layer.eps, k, center)
        return y

    layer.forward = forward


def optimize(model):
    for layer in model.modules():
        if isinstance(layer, (MuseGlimmerRMSNorm, MuseGlimmerTextCenteredRMSNorm)):
            fuse(layer)
