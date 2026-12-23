"""Offline numerical checks for two Tensor Core candidates. No server changes."""
from functools import partial

import torch

import batch
import chat
import packed_ops
import verify_dot
from runner import PackedMatrix
from streaming import Stream
from verify import median_us


class ReplayMatrix(PackedMatrix):
    mode = "packed"

    def __init__(self, tensors, key):
        super().__init__(tensors, key)
        self.output = key == "lm_head.weight"
        self.stock_q = tensors[key + ".q"]
        self.expanded = None

    def project(self, z, *, mode=None):
        mode = self.mode if mode is None else mode
        params = (z, self.q, self.s)
        if not self.output:
            params += (self.g, self.r)
        if mode == "packed":
            return (batch.head if self.output else batch.project)(*params)
        if mode == "expanded":
            # Match the stock CLI's multi-token BF16 expansion, retaining
            # each weight across chunks in this offline process only.
            if self.expanded is None:
                n, k = self.s.size(0), z.size(-1)
                self.expanded = z.new_empty((n, k))
                packed_ops._expand[(n * k // 512,)](
                    self.stock_q, self.s, self.s if self.output else self.g,
                    self.s if self.output else self.r, self.expanded, k, self.output, 512)
            return torch.nn.functional.linear(z, self.expanded)
        dot = verify_dot.head if self.output else verify_dot.project
        if mode not in ("residual", "dot"):
            raise ValueError(f"Unknown matrix mode {mode}")
        return dot(*params, residual=mode == "residual")

    def forward(self, x):
        if self.g is None and not self.output:
            return super().forward(x)
        return self.project(chat.rot(x * self.d).bfloat16())


def layer_checks():
    layer = chat.layer(0, chat.load_file(chat.here / "scales.st"), "cuda")
    head = chat.load_file(chat.here / "head.st", device="cuda")
    for name in ("mlp.up_proj", "mlp.down_proj", "self_attn.q_proj",
                 "self_attn.o_proj", "self_attn.gate_proj", "mlp.gate_proj", "lm_head"):
        tensors = head if name == "lm_head" else layer
        key = name + ".weight"
        original = chat.Matrix(tensors, key)
        matrix = ReplayMatrix(tensors, key)
        x = torch.randn((16, matrix.d.numel()), device="cuda", dtype=torch.bfloat16)
        reference = torch.stack([packed_ops.linear(row, original.q, original.s, original.g, original.r)
                                 for row in x])
        for mode in ("packed", "dot", "residual"):
            matrix.mode = mode
            full = matrix.project(x)
            for rows in (4, 8, 12, 16):
                fn = partial(matrix.project, x[:rows])
                actual = fn()
                if mode == "packed":
                    torch.testing.assert_close(actual, reference[:rows], rtol=0, atol=0)
                if not torch.isfinite(actual).all():
                    raise ValueError(f"Nonfinite {name} {mode} {rows}")
                print(name, mode, rows, median_us(fn), "us", "same_prefix",
                      torch.equal(full[:rows], actual), verify_dot._metrics(actual, reference[:rows]))


def sequences(tokenizer):
    templates = (
        "Op dag {i} verwerkt het team de aanvragen van klanten in Gent. "
        "Een medewerker controleert het adres en stuurt een ontvangstbevestiging. ",
        "def transform_{i}(items):\n    return sorted(item for item in items if item > {i})\n",
        'Controleer bestelling 00428 en pakket {i}.\n'
        '{"name":"lookup_order","arguments":{"order_id":"00428","package":{i}}}\n',
        "Calculate the total for {i} boxes with 17 pieces each, then subtract 8. "
        "Compute the remainder after division by 11.\n",
    )
    for template in templates:
        text = "".join(template.replace("{i}", str(i)) for i in range(32))
        ids = tokenizer.encode(text, add_special_tokens=False)
        if len(ids) < 257:
            raise ValueError("Short replay sequence")
        yield torch.tensor([ids[:257]], device="cuda")


def normalize_tokens(norm, hidden):
    # Stream._step normalizes a single position. A reduction over a matrix
    # can use a different FP32 addition order, even for the same final row.
    return torch.cat([norm(row) for row in hidden.split(1, dim=1)], dim=1)


def replay(model, head, ids, rows, mode):
    ReplayMatrix.mode = mode
    stream = Stream(model, head, ids.size(1))
    # Stream returns only the final position. Reconstruct the last residual
    # from both operands and check the returned position before scoring all.
    last = model.layers[-1]
    parts = []
    before = last.pre_feedforward_layernorm.register_forward_pre_hook(
        lambda module, inputs: parts.append(inputs[0]))
    after = last.post_feedforward_layernorm.register_forward_hook(
        lambda module, inputs, out: parts.append(out))
    norm_input = model.norm.register_forward_pre_hook(
        lambda module, inputs: parts.append(inputs[0]))
    try:
        logits = []
        for chunk in ids[:, :-1].split(rows, dim=1):
            parts.clear()
            final = stream._step(chunk)
            residual, update, final_input = parts
            reconstructed = residual + update
            torch.testing.assert_close(reconstructed[:, -1:], final_input, atol=0, rtol=0)
            hidden = normalize_tokens(model.norm, reconstructed)
            torch.testing.assert_close(hidden[:, -1:], final, atol=0, rtol=0)
            logits.append(head(hidden).squeeze(0))
        return torch.cat(logits)
    finally:
        before.remove()
        after.remove()
        norm_input.remove()


def metrics(ref, candidate, labels):
    a = ref.float().log_softmax(-1)
    b = candidate.float().log_softmax(-1)
    chosen = candidate.argmax(-1)
    delta = (a - b).gather(1, labels[:, None]).flatten()
    kl = (a.exp() * (a - b)).sum(-1)
    gap = a.amax(-1) - a.gather(1, chosen[:, None]).flatten()
    flips = ref.argmax(-1) != chosen
    result = torch.stack((delta, kl, gap, flips.float()))
    if not torch.isfinite(result).all():
        raise ValueError("Nonfinite replay metrics")
    return result.cpu()


@torch.inference_mode()
def main():
    torch.manual_seed(234)
    layer_checks()
    chat.Matrix = ReplayMatrix
    model, head = chat.load()
    tokenizer = chat.AutoTokenizer.from_pretrained(chat.here, local_files_only=True)
    for rows in (4, 16):
        results = {(reference, mode): [] for reference in ("packed", "expanded")
                   for mode in ("dot", "residual")}
        for ids in sequences(tokenizer):
            ref = replay(model, head, ids, rows, "packed")
            expanded = replay(model, head, ids, rows, "expanded")
            for mode in ("dot", "residual"):
                candidate = replay(model, head, ids, rows, mode)
                for name, baseline in (("packed", ref), ("expanded", expanded)):
                    results[name, mode].append(metrics(baseline, candidate, ids[0, 1:]))
        for (reference, mode), samples in results.items():
            delta, kl, gap, flips = torch.cat(samples, dim=1)
            print(f"replay {mode} reference={reference} rows={rows} positions={delta.numel()} "
                  f"delta_nll={delta.mean():.7g} mean_kl={kl.mean():.7g} "
                  f"max_gap={gap.max():.7g} flips={int(flips.sum())}")


if __name__ == "__main__":
    main()
