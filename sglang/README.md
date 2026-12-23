# Local benchmark API

Based on Loyal Puli 30B by [Loyal](https://loyal.ai), unpacked to BF16.

This recipe uses Loyal's official unpacker on CUDA, with SGLang's Muse Glimmer
text decoder and the original Puli tokenizer and template. BF16 is a reconstruction
of the Puli weights. It cannot recover the base model's original precision.
The 7 GB packed CLI and this server use different kernels. The server also omits
the CLI's repetition repair.

## Prerequisites

Run `bash tools/download.sh` from the parent directory. Leave another 56 GB free
for the unpacked weights. The first launch checks the packed files and restores
627 tensors. The container uses the nested configuration so SGLang can map
Loyal's vendor tensor names. Vision is disabled.

Run `bash tools/draft.sh` from this directory to fetch and verify
[Z Lab's BF16 DFlash-2 assistant](https://huggingface.co/z-lab/Muse-Glimmer-30B-DFlash2)
(5.54 GB). The four positions in each verification block include the anchor
and three guesses. Set `SPEC=none` for plain BF16 decoding.

## Run on an idle Spark

From this directory, with no other model in GPU memory:

```sh
docker compose up -d --wait
python3 tools/check.py
docker compose stop
```

The OpenAI chat endpoint is `http://127.0.0.1:8889/v1/chat/completions`.
Use model `loyal-puli`. The chat template defaults to high reasoning strength.
The benchmark uses temperature zero, four slots and the 131,072-token context.
DFlash-2 proposes candidate tokens and the BF16 target verifies them.

The server binds to loopback. During the benchmark the chain sets port 8888
and restores the previous server when finished. Requests for `local-ai` are
rejected. Keep this endpoint separate from Hermes and Anthropic products.
The API returns the credit in the X-Model-Credit header, including for streams.
See the [license](https://huggingface.co/LoyalAI/Loyal-Puli-30B/blob/main/LICENSE-NAL.txt)
and [usage policy](https://huggingface.co/LoyalAI/Loyal-Puli-30B/blob/main/USAGE_POLICY.md).

## What worked on 23 December 2026

The benchmark sets `CHECK_API=1` to run the four functional checks before the
first timed request on a fresh container. These use low reasoning to match the
CLI trial. One warm request each, including prefill and reasoning:

| Prompt | Packed CUDA | SGLang BF16 + Z Lab DFlash-2 |
|---|---:|---:|
| Dutch explanation | 167 tokens in 25.83 s | 166 tokens in 16.27 s |
| Mock order lookup | 79 tokens in 13.27 s | 80 tokens in 6.24 s |

Both kept the leading zeros in the order ID. The BF16 answer about ice got the
density units wrong and contradicted itself. The startup checks exercise API
behavior, not factual accuracy. Use the office suite for agent results.

The initial test with Meta's NVFP4 assistant and 16 positions showed no accepted
guesses across multiple decode intervals on the first code prompt. We stopped it
before a complete speed run. With Z Lab's assistant and four positions the first
code prompt yielded roughly three tokens per verification step. Both the drafter
and block size changed. The timings do not isolate their individual effects.

Target loading took 348 s on the first run and 34 s on the next with mmap off
and two loader threads. These times exclude unpacking, the drafter and graph capture.
