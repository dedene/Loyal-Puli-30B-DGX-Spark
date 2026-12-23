"""Replay fixed token IDs through the full model without sampling."""
import gc
import statistics
import time

import torch

import chat
from runner import install
from streaming import Stream


@torch.inference_mode()
def measure(mode, prompts):
    install(mode)
    torch.cuda.reset_peak_memory_stats()
    model, head = chat.load()
    loaded = torch.cuda.memory_allocated() / 1e9
    results, rates = [], []
    for ids in prompts:
        stream = Stream(model, head, ids.shape[1])
        logits = [head(stream.advance(ids[:, :64]))]
        times = []
        for i in range(64, ids.shape[1]):
            torch.cuda.synchronize()
            start = time.perf_counter()
            values = head(stream._step(ids[:, i:i+1]))
            torch.cuda.synchronize()
            times.append(time.perf_counter() - start)
            logits.append(values)
        samples = times[8:]
        rates.append(len(samples) / sum(samples))
        print(f"{mode}: {len(samples)} steps, {statistics.median(samples)*1000:.2f} ms median, "
              f"{rates[-1]:.2f} tok/s")
        results.append(torch.cat(logits, dim=1).cpu())
    print(f"{mode}: loaded {loaded:.3f} GB, peak {torch.cuda.max_memory_allocated()/1e9:.3f} GB, "
          f"median {statistics.median(rates):.2f} tok/s")
    return torch.cat(results)


if __name__ == "__main__":
    tokenizer = chat.AutoTokenizer.from_pretrained(chat.here, local_files_only=True)
    prompts = []
    for text in (
        "Controleer bestelling 00428 en leg uit hoe een thuisbatterij werkt. ",
        "def merge(items, key):\n    return sorted(items, key=key)\n",
        "Find the smallest multiple of 17 that exceeds 1923 and show your work. ",
    ):
        tokens = tokenizer.encode(text * 24)
        if len(tokens) < 136:
            raise ValueError("Insufficient replay tokens")
        prompts.append(torch.tensor([tokens[:136]], device="cuda"))
    reference = measure("stock", prompts)
    gc.collect()
    torch.cuda.empty_cache()
    result = measure("direct", prompts)
    torch.testing.assert_close(result, reference, rtol=0, atol=0)
    print(f"All {result.numel():,} logits equal at {result.size(0) * result.size(1)} positions")
