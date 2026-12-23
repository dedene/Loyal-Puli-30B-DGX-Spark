"""Estimate packed projection cost from layer zero and the real output head.

Runs offline before SGLang starts. No attention, KV lookup, sampling or drafter
is timed here. Input activations and the BF16 KV projection weights are synthetic.
"""
import statistics

import torch

import batch
import chat
import trit_gemv
from puli_sglang import rot


def graph_us(fn):
    """Time replay on the current non-default stream, excluding JIT and capture."""
    for _ in range(3):
        fn()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        output = fn()
    graph.replay()
    samples = []
    for _ in range(5):
        start, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
        start.record()
        for _ in range(10):
            graph.replay()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end) * 100)
    return statistics.median(samples), output


def compare(rows, matrices, output, kv):
    def random(width):
        return torch.randn((rows, width), device="cuda", dtype=torch.bfloat16)

    xs = [random(m.d.numel()) for m in matrices]
    hidden = random(output.d.numel())

    def rotate():
        return [rot(x * m.d).bfloat16() for x, m in zip(xs, matrices)]

    def join(parts, key_value):
        q, gate, o, left, right, down = parts
        return torch.cat((q, key_value), -1), gate, o, torch.cat((left, right), -1), down

    parts = [random(m.s.size(0)) for m in matrices]
    key_value = random(kv.size(0))
    rotation, _ = graph_us(rotate)
    copies, _ = graph_us(lambda: join(parts, key_value))
    print(f"rows={rows} layer rotation_us={rotation:.2f} cat_us={copies:.2f}")

    def layer(wide):
        result = []
        for z, m in zip(rotate(), matrices):
            weights = (m.q, m.s, m.g, m.r)
            if rows == 1:
                result.append(trit_gemv.linear(z, *weights))
            else:
                result.append(batch.project(z, *weights, warps=8 if wide else 4, single_tile=wide))
        return join(result, torch.nn.functional.linear(xs[0], kv))

    def head(wide):
        x = rot(hidden * output.d).bfloat16()
        return batch.head(x, output.q, output.s, warps=4 if wide else 2,
                          pairs=wide, single_tile=wide)

    for wide in (False, True):
        layer_us, ys = graph_us(lambda: layer(wide))
        head_us, logits = graph_us(lambda: head(wide))
        if not wide:
            baseline, reference = ys, logits
        same_layer = all(torch.equal(y, ref) for y, ref in zip(ys, baseline))
        same_head = torch.equal(logits, reference)
        estimate = (52 * layer_us + head_us) / 1000
        print(f"rows={rows} wide={wide} layer_us={layer_us:.2f} head_us={head_us:.2f} "
              f"projection_estimate_ms={estimate:.2f} same_layer={same_layer} same_head={same_head}")


@torch.inference_mode()
def main():
    torch.manual_seed(234)
    tensors = chat.layer(0, chat.load_file(chat.here / "scales.st"), "cuda")
    matrices = []
    for name in ("self_attn.q_proj", "self_attn.gate_proj", "self_attn.o_proj",
                 "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"):
        m = chat.Matrix(tensors, name + ".weight")
        m.q = trit_gemv.pack(m.q, (m.s.size(0), m.d.numel()))
        matrices.append(m)
    kv_width = sum(tensors[f"self_attn.{k}_proj.weight.s"].size(0) for k in ("k", "v"))
    kv = torch.randn((kv_width, matrices[0].d.numel()), device="cuda", dtype=torch.bfloat16)
    output = chat.Matrix(chat.load_file(chat.here / "head.st", device="cuda"), "lm_head.weight")
    for rows in (1, 2, 3, 4, 6, 8, 9, 12, 16):
        compare(rows, matrices, output, kv)


if __name__ == "__main__":
    with torch.cuda.stream(torch.cuda.Stream()):
        main()
