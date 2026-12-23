"""Five-row Puli decode for the pinned SGLang target on one Spark."""
import math
from functools import lru_cache
from pathlib import Path

import torch
from safetensors.torch import load_file

import trit_gemv
from batch import project

ROOT = Path("/packed")


@lru_cache(maxsize=1)
def transform(device):
    # SGLang builds the model with BF16 as its default tensor dtype.
    # Loyal's activation rotation must be constructed in FP32.
    m = torch.ones((1, 1), dtype=torch.float32, device=device)
    for _ in range(9):
        m = torch.cat((torch.cat((m, m), 1), torch.cat((m, -m), 1)), 0)
    return m / math.sqrt(512)


def rot(x):
    return (x.reshape(-1, 512) @ transform(x.device)).view_as(x)


def packed(tensors, name):
    key = name + ".weight."
    q, d, s, g, r = (tensors[key + part] for part in ("q", "d", "s", "g", "r"))
    n, k = s.shape[0], d.numel()
    if s.shape != (n, k // 128) or g.shape != (n, k // 64) or r.shape != (n, 1):
        raise ValueError(f"Unexpected metadata for {name}")
    grouped = trit_gemv.pack(q, (n, k))

    def apply(x):
        z = rot(x * d).bfloat16()
        if z.size(0) == 1:
            return trit_gemv.linear(z, grouped, s, g, r)
        return project(z, grouped, s, g, r)

    return apply, n


def replace(module, tensors, *names, kv=0):
    original = module.forward
    projections = [packed(tensors, name) for name in names]
    size = sum(n for _, n in projections)
    if module.weight.size(0) != size + kv or module.weight.dtype != torch.bfloat16:
        raise ValueError(f"Unexpected SGLang projection for {names}")

    def forward(x):
        if not 1 <= x.size(0) <= 4:
            return original(x)
        pieces = [fn(x) for fn, _ in projections]
        if kv:
            pieces.append(torch.nn.functional.linear(x, module.weight[size:]))
        return (pieces[0] if len(pieces) == 1 else torch.cat(pieces, -1)), None

    module.forward = forward


@torch.no_grad()
def attach(model):
    if len(model.layers) != 52:
        raise ValueError("Expected the pinned Puli 30B target")
    scales = load_file(ROOT / "scales.st")
    transform(torch.device("cuda", torch.cuda.current_device()))
    for i, block in enumerate(model.layers):
        tensors = load_file(ROOT / f"layer-{i:02}.st", device="cuda")
        tensors.update({k.split(".", 1)[1]: v.cuda() for k, v in scales.items()
                        if k.startswith(f"{i}.")})
        a = block.self_attn
        replace(a.qkv_proj, tensors, "self_attn.q_proj", kv=2 * a.kv_size)
        replace(a.output_gate_proj, tensors, "self_attn.gate_proj")
        replace(a.o_proj, tensors, "self_attn.o_proj")
        replace(block.mlp.gate_up_proj, tensors, "mlp.gate_proj", "mlp.up_proj")
        replace(block.mlp.down_proj, tensors, "mlp.down_proj")
    print("Puli packed decode ready: 52 layers, 312 ternary projections", flush=True)


def attach_head(target):
    """Use Loyal's four-bit output projection for up to four independent logits."""
    from batch import head

    weights = load_file(ROOT / "head.st", device="cuda")
    q, d, s = (weights["lm_head.weight." + key] for key in ("q", "d", "s"))
    original = target.logits_processor._compute_lm_head
    if target.lm_head.weight.shape[0] < q.shape[0]:
        raise ValueError("Incompatible SGLang vocabulary")

    def compute(hidden_states, lm_head, embedding_bias=None, *, out=None):
        count = hidden_states.shape[0]
        if not 1 <= count <= 4 or embedding_bias is not None or lm_head is not target.lm_head:
            return original(hidden_states, lm_head, embedding_bias, out=out)
        x = rot(hidden_states.bfloat16() * d).bfloat16()
        result = head(x, q, s)
        padding = lm_head.weight.shape[0] - q.shape[0]
        if padding:
            result = torch.nn.functional.pad(result, (0, padding), value=-float("inf"))
        if out is not None and out.shape == result.shape:
            return out.copy_(result)
        return result

    target.logits_processor._compute_lm_head = compute
    print("Puli packed output ready: 4-bit LM head", flush=True)
