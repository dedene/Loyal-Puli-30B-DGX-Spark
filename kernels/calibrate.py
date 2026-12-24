"""Compare offline candidates with the packed path and unpack.py export."""
from collections import defaultdict
from pathlib import Path
import sys

import torch
import chat
from profile_rotation import fused
from replay_dot import ReplayMatrix, layer_checks, metrics, replay, sequences


EXPORT = Path("/weights/4050012f-bf16")


class DiagnosticMatrix(ReplayMatrix):
    def forward(self, x):
        if self.mode == "export":
            return torch.nn.functional.linear(x, self.export_weight)
        if self.mode in ("fwht", "fwht_dot") and (self.g is not None or self.output):
            return self.project(fused(x.contiguous(), self.d, 2))
        return super().forward(x)

    def project(self, z):
        mode = self.mode
        if mode == "head":
            mode = "dot" if self.output else "packed"
        elif mode in ("fwht", "fwht_dot"):
            mode = "packed" if mode == "fwht" else "dot"
        return super().project(z, mode=mode)


def attach_export(model, head):
    # The export folds the activation rotation into each BF16 weight. It
    # differs from packed_ops._expand, which still expects rotated inputs.
    count = 0
    for i, layer in enumerate(model.layers):
        weights = chat.load_file(EXPORT / f"l{i}.safetensors", device="cuda")
        for name, module in layer.named_modules():
            if isinstance(module, DiagnosticMatrix):
                weight = weights[f"model.language_model.layers.{i}.{name}.weight"]
                if weight.shape != (module.s.size(0), module.d.numel()) or weight.dtype != torch.bfloat16:
                    raise ValueError(f"Unexpected export matrix {i} {name}")
                module.export_weight = weight
                count += 1
    head.export_weight = chat.load_file(EXPORT / "head.safetensors", device="cuda")["lm_head.weight"]
    if count != 52 * 8 or head.export_weight.shape != (head.s.size(0), head.d.numel()):
        raise ValueError(f"Incomplete export ({count} matrices)")
    print(f"Loaded {count} exported projections and output head")


def compare(ref, candidate, labels):
    values = metrics(ref, candidate, labels)
    # Inspect BF16 spacing at the original winning logit, before log_softmax.
    top = ref.float().amax(-1)
    runner = ref.float().gather(1, candidate.argmax(-1)[:, None]).flatten()
    spacing = torch.exp2(torch.floor(torch.log2(top.abs().clamp_min(2.**-126))) - 7)
    ulps = (top - runner) / spacing
    if not torch.isfinite(ulps).all():
        raise ValueError("Nonfinite logit spacing")
    return torch.cat((values, ulps.cpu()[None]))


def summarize(results):
    for (reference, candidate), samples in results.items():
        delta, kl, gap, flips, ulps = torch.cat(samples, dim=1)
        print(f"compare {reference} -> {candidate} positions={delta.numel()} "
              f"delta_nll={delta.mean():.7g} mean_kl={kl.mean():.7g} "
              f"max_gap={gap.max():.7g} max_gap_ulp={ulps.max():.5g} flips={int(flips.sum())}")


def routing_checks(model, head, tokenizer):
    """Check proposed dispatch boundaries before enabling any dot path."""
    results = defaultdict(list)
    for index, ids in enumerate(sequences(tokenizer)):
        for rows in (1, 4, 8, 12):
            # Do not silently use a 4-row tail in a 12-row experiment.
            n = ((ids.size(1) - 1) // rows) * rows
            sample = ids[:, :n + 1]
            labels = sample[0, 1:]
            mode = "fwht" if rows == 1 else "fwht_dot"
            candidate = replay(model, head, sample, rows, mode)
            for name in ("packed", "export"):
                ref = replay(model, head, sample, rows, name)
                results[f"{name}{rows}", f"{mode}{rows}"].append(compare(ref, candidate, labels))
        print(f"routing sequence {index+1}/4 complete")
    summarize(results)


@torch.inference_mode()
def main():
    torch.manual_seed(234)
    layer_checks()
    chat.Matrix = DiagnosticMatrix
    model, head = chat.load()
    attach_export(model, head)
    tokenizer = chat.AutoTokenizer.from_pretrained(chat.here, local_files_only=True)
    if sys.argv[1:] == ["--routes"]:
        return routing_checks(model, head, tokenizer)
    results = defaultdict(list)
    for index, ids in enumerate(sequences(tokenizer)):
        labels = ids[0, 1:]
        def measure(mode, rows):
            return replay(model, head, ids, rows, mode)

        # Compare actual single-token decode against block-sized controls.
        single = measure("packed", 1)
        export_single = measure("export", 1)
        results["packed1", "export1"].append(compare(single, export_single, labels))
        results["packed1", "fwht1"].append(compare(single, measure("fwht", 1), labels))
        for rows in (4, 16):
            packed, exported = measure("packed", rows), measure("export", rows)
            results["packed1", f"packed{rows}"].append(compare(single, packed, labels))
            results["export1", f"export{rows}"].append(compare(export_single, exported, labels))
            results[f"packed{rows}", f"export{rows}"].append(compare(packed, exported, labels))
            modes = ("fwht", "dot") if rows == 4 else ("fwht", "dot", "fwht_dot", "head")
            for mode in modes:
                candidate = measure(mode, rows)
                for name, ref in (("packed", packed), ("export", exported)):
                    results[f"{name}{rows}", f"{mode}{rows}"].append(compare(ref, candidate, labels))
        print(f"sequence {index+1}/4 complete")
    summarize(results)


if __name__ == "__main__":
    main()
