# Loyal Puli 30B on one DGX Spark

Powered by Loyal Puli 30B by [Loyal](https://loyal.ai).

This runs [Loyal's packed text checkpoint](https://huggingface.co/LoyalAI/Loyal-Puli-30B)
directly on the GB10 with PyTorch and Triton. The SGLang container supplies the CUDA
and Transformers environment. Each invocation loads the model once, works offline and exits.
The CLI has no HTTP listener or real tool execution. For the local benchmark API
see [SGLang with BF16 weights and DFlash-2](sglang/README.md).

## Try it

On an arm64 Spark with Docker Compose and NVIDIA GPU support, download the pinned
checkpoint once. Read the [license](https://huggingface.co/LoyalAI/Loyal-Puli-30B/blob/main/LICENSE-NAL.txt)
and [usage policy](https://huggingface.co/LoyalAI/Loyal-Puli-30B/blob/main/USAGE_POLICY.md) first.
Use a free GPU. The commands leave existing servers alone.

```sh
bash tools/download.sh
docker compose run --rm puli --check
docker compose run --rm puli 'Waarom drijft ijs op water?' --strength low --max-tokens 256
```

The check uses synthetic prompts for arithmetic, Dutch and a mock order lookup.
The last check requires the literal string `00428` in the tool arguments.
Read the Dutch answer too. The automated test only checks for the words “ijs” and “water”.

The upstream CLI defaults to low reasoning strength. It also accepts medium, high and xhigh.
Set a token limit because without one it can use the remaining 131,072-token context.
To move the cache, export `MODEL_DIR` before both commands.

## Spark trial on 23 December 2026

The original packed runner loaded 7.095 GB and peaked at 7.518 GB in PyTorch
on the GB10. These are tensor allocations, excluding CUDA runtime overhead.
With low reasoning and a 256-token limit, it returned 42 for 17 + 25 and
called the mock lookup with the correct order ID, preserving both leading zeros.
It explained buoyancy in one Dutch sentence but made several grammar errors.

The two warm requests produced 167 tokens in 25.83 s and 79 tokens in 13.27 s.
These times include prompt processing and the token counts include reasoning.
Three prompts only establish that the packed CLI works. They do not measure
general tool accuracy or sustained decode throughput.

## Reproducibility

The download pins revision `4050012f91e3fb088446b4938b4fbb3553564bc0`.
Its SHA256SUMS still lists the initial README. We fetch that document from the launch
revision and save the pinned model card as `CURRENT-CARD.md`. The current license is
`LICENSE-NAL.txt`. All 72 original checks run before inference. No weights or upstream
Python files are modified.

The MIT license covers the wrapper only. Keep the startup credit in logs. Sections 10
and 11 of Loyal's license apply to private use too. Keep this workflow independent of
Anthropic products, including automated processing of outputs.
