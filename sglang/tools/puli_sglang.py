"""Five-row Puli decode for the pinned SGLang target on one Spark."""
import math
import os
from contextvars import ContextVar
from functools import lru_cache, wraps
from pathlib import Path

import torch
from safetensors.torch import load_file

import trit_gemv
from batch import project

ROOT = Path("/packed")
WARPS = int(os.environ.get("PULI_WARPS", "2"))
FWHT = os.environ.get("PULI_FWHT") == "1"
DOT_MIN_ROWS = int(os.environ.get("PULI_DOT_MIN_ROWS", "0"))
WIDE_MLP = os.environ.get("PULI_WIDE_MLP") == "1"
ACTIVE_ROWS = ContextVar("puli_active_rows", default=0)


def enable_verify(target):
    """Keep long prompt batches on BF16 even when their size matches a graph."""
    if os.environ.get("SPEC") != "dflash" and not DOT_MIN_ROWS:
        return
    block = int(os.environ.get("DRAFT_TOKENS", "4"))
    original = target.forward
    seen = set()

    @wraps(original)
    def forward(input_ids, positions, forward_batch, *args, **kwargs):
        verifying = forward_batch.forward_mode.is_target_verify()
        decoding = DOT_MIN_ROWS == 4 and forward_batch.forward_mode.is_decode()
        rows = positions.numel() if verifying or decoding else 0
        if decoding and rows not in (1, 2, 3, 4):
            raise ValueError(f"Unexpected decode shape: {rows} rows")
        if verifying:
            if rows not in (block, 2 * block, 3 * block, 4 * block):
                raise ValueError(f"Unexpected DFlash target shape: {rows} rows")
        if rows and (verifying, rows) not in seen:
            if verifying:
                print(f"Puli packed target verification: {rows} rows", flush=True)
            if DOT_MIN_ROWS and rows >= DOT_MIN_ROWS:
                print(f"Puli dot dispatch: {rows} rows", flush=True)
            seen.add((verifying, rows))
        token = ACTIVE_ROWS.set(rows)
        try:
            return original(input_ids, positions, forward_batch, *args, **kwargs)
        finally:
            ACTIVE_ROWS.reset(token)

    target.forward = forward


def use_packed(count):
    rows = ACTIVE_ROWS.get()
    if rows and count != rows:
        raise ValueError(f"Expected {rows} active rows, received {count}")
    return bool(rows) or 1 <= count <= 4


def use_dot():
    return bool(DOT_MIN_ROWS) and ACTIVE_ROWS.get() >= DOT_MIN_ROWS


def graph_sizes():
    if os.environ.get("SPEC") == "dflash":
        block = int(os.environ.get("DRAFT_TOKENS", "4"))
        return tuple(block * slots for slots in (4, 3, 2, 1))
    return (4,)


@torch.no_grad()
def warm_dot(d, weights, *, output=False, wide_name=None):
    """Autotune here, in the target process, before SGLang captures graphs."""
    import verify_dot
    from batch import head

    fn = verify_dot.head if output else verify_dot.project
    reference = head if output else project
    sizes = graph_sizes()
    x = torch.arange(sizes[0] * d.numel(), device=d.device, dtype=torch.float32)
    z = rotate((x * 0.017).sin().view(sizes[0], -1).bfloat16(), d)
    if sizes[0] > 16:
        # Build the reference from two already calibrated 12- or 16-row
        # products. Compare every position, including the second half.
        full = torch.cat([fn(part, *weights) for part in z.chunk(2)], dim=0)
    else:
        full = fn(z, *weights)
    for rows in sizes:
        if rows < DOT_MIN_ROWS:
            continue
        actual = fn(z[:rows], *weights)
        if not torch.equal(actual, full[:rows]):
            raise RuntimeError(f"Dot prefix mismatch at {rows} rows")
        if wide_name and rows > 16:
            candidate = verify_dot.project(z[:rows], *weights, wide_mlp=True)
            if not torch.equal(candidate, actual):
                raise RuntimeError(f"Wide MLP mismatch for {wide_name} at {rows} rows")
            print(f"Puli wide MLP checked {rows} rows, {wide_name}", flush=True)
        ref = reference(z[:rows], *weights).float()
        error = (actual.float() - ref).norm() / ref.norm()
        if not error.item() < 0.004:
            raise RuntimeError(f"Dot projection error for {rows} rows: {error.item()}")
    if sizes[0] > 16:
        print(f"Puli wide dot checked {sizes[0]} rows, width {d.numel()}, head {output}", flush=True)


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


def rotate(x, d):
    if FWHT:
        from profile_rotation import fused
        return fused(x.contiguous(), d, 2)
    return rot(x * d).bfloat16()


@torch.no_grad()
def check_rotation(d):
    # Compile before graph capture. No global RNG changes during model load.
    sizes = sorted({1, 2, 3, 4, 8, 12, 16, *graph_sizes()})
    x = torch.arange(sizes[-1] * d.numel(), device=d.device, dtype=torch.float32)
    x = (x * 0.017).sin().view(sizes[-1], -1).bfloat16()
    for rows in sizes:
        ref = rot(x[:rows] * d).bfloat16().float()
        y = rotate(x[:rows], d).float()
        error = (ref - y).norm() / ref.norm()
        if not error.item() < 0.0002:
            raise RuntimeError(f"FWHT error for {rows} rows: {error.item()}")


def packed(tensors, name, warm):
    key = name + ".weight."
    q, d, s, g, r = (tensors[key + part] for part in ("q", "d", "s", "g", "r"))
    n, k = s.shape[0], d.numel()
    if s.shape != (n, k // 128) or g.shape != (n, k // 64) or r.shape != (n, 1):
        raise ValueError(f"Unexpected metadata for {name}")
    grouped = trit_gemv.pack(q, (n, k))
    wide = WIDE_MLP and name in ("mlp.up_proj", "mlp.gate_proj", "mlp.down_proj")
    if DOT_MIN_ROWS and warm:
        warm_dot(d, (grouped, s, g, r), wide_name=name if wide else None)

    def apply(x):
        z = rotate(x, d)
        if z.size(0) == 1:
            return trit_gemv.linear(z, grouped, s, g, r)
        if use_dot():
            import verify_dot
            return verify_dot.project(z, grouped, s, g, r, wide_mlp=wide)
        return project(z, grouped, s, g, r, warps=WARPS)

    return apply, n


def replace(module, tensors, *names, kv=0, warm=False):
    original = module.forward
    projections = [packed(tensors, name, warm) for name in names]
    size = sum(n for _, n in projections)
    if module.weight.size(0) != size + kv or module.weight.dtype != torch.bfloat16:
        raise ValueError(f"Unexpected SGLang projection for {names}")

    def forward(x):
        if not use_packed(x.size(0)):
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
    if os.environ.get("PULI_FUSED_NORM") == "1":
        from patch_norm import check
        check(model)
    scales = load_file(ROOT / "scales.st")
    transform(torch.device("cuda", torch.cuda.current_device()))
    for i, block in enumerate(model.layers):
        tensors = load_file(ROOT / f"layer-{i:02}.st", device="cuda")
        tensors.update({k.split(".", 1)[1]: v.cuda() for k, v in scales.items()
                        if k.startswith(f"{i}.")})
        if FWHT and i == 0:
            for name in ("self_attn.q_proj", "self_attn.gate_proj", "self_attn.o_proj",
                         "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"):
                check_rotation(tensors[name + ".weight.d"])
        a = block.self_attn
        replace(a.qkv_proj, tensors, "self_attn.q_proj", kv=2 * a.kv_size, warm=i == 0)
        replace(a.output_gate_proj, tensors, "self_attn.gate_proj", warm=i == 0)
        replace(a.o_proj, tensors, "self_attn.o_proj", warm=i == 0)
        replace(block.mlp.gate_up_proj, tensors, "mlp.gate_proj", "mlp.up_proj", warm=i == 0)
        replace(block.mlp.down_proj, tensors, "mlp.down_proj", warm=i == 0)
    print(f"Puli packed decode ready: 52 layers, 312 ternary projections, up to {WARPS} warps", flush=True)


def attach_head(target):
    """Use Loyal's four-bit output projection for decode and target verification."""
    from batch import head

    weights = load_file(ROOT / "head.st", device="cuda")
    q, d, s = (weights["lm_head.weight." + key] for key in ("q", "d", "s"))
    if FWHT:
        check_rotation(d)
        print("Puli experimental FWHT enabled for packed projections and head", flush=True)
    if DOT_MIN_ROWS:
        warm_dot(d, (q, s), output=True)
    original = target.logits_processor._compute_lm_head
    if target.lm_head.weight.shape[0] < q.shape[0]:
        raise ValueError("Incompatible SGLang vocabulary")

    def compute(hidden_states, lm_head, embedding_bias=None, *, out=None):
        count = hidden_states.shape[0]
        if embedding_bias is not None or lm_head is not target.lm_head or not use_packed(count):
            return original(hidden_states, lm_head, embedding_bias, out=out)
        x = rotate(hidden_states.bfloat16(), d)
        if use_dot():
            import verify_dot
            result = verify_dot.head(x, q, s)
        else:
            result = head(x, q, s)
        padding = lm_head.weight.shape[0] - q.shape[0]
        if padding:
            result = torch.nn.functional.pad(result, (0, padding), value=-float("inf"))
        if out is not None and out.shape == result.shape:
            return out.copy_(result)
        return result

    target.logits_processor._compute_lm_head = compute
    enable_verify(target)
    print("Puli packed output ready: 4-bit LM head", flush=True)
