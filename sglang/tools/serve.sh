#!/usr/bin/env bash
set -euo pipefail
echo "Based on Loyal Puli 30B by Loyal (https://loyal.ai), ${PULI_DECODE:-bf16} decode"
model=/weights/4050012f-bf16
[[ -f $model/COMPLETE ]] || exit 3
srt=/sgl-workspace/sglang/python/sglang/srt
case ${PULI_DECODE:-bf16} in
    packed)
        [[ $SPEC == none && $PARALLEL == 4 ]] || { echo "Packed decode requires SPEC=none PARALLEL=4" >&2; exit 2; }
        (
            cd /packed
            echo '653cf2ffb831cb5c1bd9e1bedd394858b1ea7921a18c129bcb04260bf06a5f16  SHA256SUMS' | sha256sum -c -
            sha256sum --quiet -c SHA256SUMS
        )
        python3 /tools/patch_packed.py "$srt/models/muse_glimmer.py"
        ;;
    bf16) ;;
    *) echo "Invalid PULI_DECODE" >&2; exit 2 ;;
esac
parser=$srt/function_call/muse_glimmer_detector.py
if ! grep -q '^def _may_be_string' "$parser"; then
    python3 /tools/patch_muse_parser.py "$parser"
fi
python3 /tools/patch_api.py "$srt/entrypoints/http_server.py"
args=(
    --model-path "$model" --served-model-name loyal-puli
    --host 127.0.0.1 --port "$PORT" --tp-size 1
    --context-length "$CONTEXT" --max-running-requests "$PARALLEL"
    --weight-loader-disable-mmap --model-loader-extra-config '{"num_threads":2}'
    --cuda-graph-max-bs-decode "$PARALLEL" --mem-fraction-static "$MEM_FRACTION"
    --chunked-prefill-size 8192 --kv-cache-dtype bf16
    --reasoning-parser muse --tool-call-parser muse
    --enable-cache-report --sleep-on-idle
)
case $SPEC in
    dflash|meta)
        [[ -s /assistant/model.safetensors ]] || { echo "Run tools/draft.sh first" >&2; exit 3; }
        if [[ $SPEC == meta ]]; then
            args+=(--speculative-draft-model-quantization modelopt_fp4 --fp4-gemm-backend flashinfer_cudnn)
        fi
        args+=(--speculative-algorithm DFLASH --speculative-draft-model-path /assistant
            --speculative-draft-kv-cache-dtype bf16 --speculative-num-draft-tokens "$DRAFT_TOKENS")
        ;;
    none) ;;
    *) echo "SPEC must be dflash, meta or none" >&2; exit 2 ;;
esac
exec python3 -m sglang.launch_server "${args[@]}"
