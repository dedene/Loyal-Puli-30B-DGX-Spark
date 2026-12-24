# Loyal Puli 30B on one DGX Spark

Powered by Loyal Puli 30B by [Loyal](https://loyal.ai).

This runs [Loyal's packed text checkpoint](https://huggingface.co/LoyalAI/Loyal-Puli-30B)
directly on the GB10 with PyTorch and Triton. The SGLang container supplies the CUDA
and Transformers environment. Each invocation loads the model once, works offline and exits.
The CLI has no HTTP listener or real tool execution. For the local benchmark API
see [SGLang with packed decode and BF16 prefill](sglang/README.md).

For four concurrent requests, use the [packed DFlash-2 preset](sglang/README.md#four-slot-packed-dflash-2).
It includes the GB10 verification kernels and uses FP8 only for the draft model.
The model weights and benchmark datasets are separate downloads.
Keep tool calls in a simulator. During evaluation the model followed instructions
embedded in untrusted content and forwarded simulated inbox data.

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

## Packed decode on GB10

The CLI defaults to `PULI_KERNEL=direct`. At load time it groups five output rows
per byte for each input column. This keeps all five base-3 digits and lets the GPU
reuse each input value across five outputs. Only the last group can need padding.
During single-token decode the kernel reads these bytes directly. It uses two
warps and explicitly pairs the partial sums in the order used by the original
four-warp kernel. Multi-token prefill still expands one matrix at a time.

The runner also caches the original BF16 conversion of the INT8 value projections
and fuses the elementwise steps around PyTorch's RMSNorm mean. It leaves the
checkpoint, rotation, attention, token selection and repetition repair intact.
The separate SGLang API can use these kernels for small batches with BF16 prefill.

On an idle Spark, run the layer tests, full-model replay or original CLI like this.

```sh
docker compose run --rm -T puli --verify-kernels
docker compose run --rm -T puli --replay
PULI_KERNEL=stock docker compose run --rm -T puli --check
```

### Measurements on 23 December 2026

The replay uses fixed Dutch, code and arithmetic token sequences. Each starts
with a 64-token prompt, then eight warm-up and 64 timed single-token steps.
The timers include the output head and GPU synchronization. They exclude loading,
prefill, sampling and text handling. All 44,248,512 logits matched exactly over
219 positions including the three prompt outputs. Repeat these tests after
changing the GPU or software versions. They cover a small set of short contexts.

| Replay | Original tok/s | Direct tok/s |
|---|---:|---:|
| Dutch | 6.81 | 23.25 |
| Code | 6.79 | 23.87 |
| Arithmetic | 6.78 | 23.79 |
| Median | 6.79 | 23.79 |

Loaded PyTorch allocations were 7.095 GB and 7.110 GB respectively. The two
large MLP projections took 129.7 and 129.5 µs for direct decode, down from
684.5 and 696.3 µs. Their effective throughput was 229 GB/s, calculated from
packed weight and scale bytes per call. A separate 1 GiB streaming read and
reduction reached 235.7 GB/s. Repeated layer measurements can benefit from
cache. These figures are estimates of useful throughput, not DRAM counters.

Reading approximately 6.45 GB of weights once per token (excluding the full
embedding table) at the [rated 273 GB/s](https://www.nvidia.com/en-us/products/workstations/dgx-spark/)
would allow about 42.3 tok/s. At the measured streaming rate that estimate is
36.5 tok/s. Both estimates ignore computation, KV traffic and launch overhead.
The full model reached 23.79 tok/s without speculative decoding.

With low reasoning and a 256-token limit, the direct CLI returned 42 and
preserved `00428` in the mock call. The Dutch and tool requests took 8.33 s
for 167 tokens and 4.94 s for 79 tokens including prefill. The Dutch sentence
still had grammar errors.

### Original packed runner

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
