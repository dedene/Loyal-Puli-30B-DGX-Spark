#!/usr/bin/env bash
set -euo pipefail
echo "Based on Loyal Puli 30B by Loyal (https://loyal.ai), ${PULI_DECODE:-bf16} decode"
model=/weights/4050012f-bf16
[[ -f $model/COMPLETE ]] || exit 3
srt=/sgl-workspace/sglang/python/sglang/srt
if [[ ! ${PULI_WIDE_MLP:-0} =~ ^[01]$ || ( ${PULI_WIDE_MLP:-0} == 1 &&
      ( ${PULI_DECODE:-bf16} != packed || $SPEC != dflash || ! $DRAFT_TOKENS =~ ^[68]$ ||
        ${PULI_DOT_MIN_ROWS:-0} != 4 ) ) ]]; then
    echo "Wide MLP tiles require packed DFlash-6/8 with dot from four rows" >&2
    exit 2
fi
if [[ ! ${PULI_FUSED_NORM:-0} =~ ^[01]$ || ( ${PULI_FUSED_NORM:-0} == 1 && ${PULI_DECODE:-bf16} != packed ) ]]; then
    echo "PULI_FUSED_NORM must be 0 or 1 and requires packed decode when enabled" >&2
    exit 2
fi
if [[ ! ${PULI_FWHT:-0} =~ ^[01]$ || ( ${PULI_FWHT:-0} == 1 && ${PULI_DECODE:-bf16} != packed ) ]]; then
    echo "PULI_FWHT must be 0 or 1 and requires packed decode when enabled" >&2
    exit 2
fi
if [[ ${PULI_DOT_MIN_ROWS:-0} != 0 ]]; then
    if [[ ${PULI_FWHT:-0} != 1 || ${PULI_WARPS:-2} != 2 || ! $PULI_DOT_MIN_ROWS =~ ^[48]$ ||
          ( $SPEC == none && $PULI_DOT_MIN_ROWS != 4 ) ||
          ( $SPEC != none && ( $SPEC != dflash || ! $DRAFT_TOKENS =~ ^[468]$ ) ) ||
          ( $SPEC == dflash && $DRAFT_TOKENS != 4 && $PULI_DOT_MIN_ROWS != 4 ) ]]; then
        echo "Dot trial needs FWHT and two warps. Use threshold 4 for plain decode or DFlash-4/6/8, or threshold 8 for DFlash-4." >&2
        exit 2
    fi
fi
case ${PULI_DECODE:-bf16} in
    packed)
        if [[ $PARALLEL != 4 || ( $SPEC != none && ( $SPEC != dflash || ! $DRAFT_TOKENS =~ ^[23468]$ ) ) ||
              ( $SPEC == dflash && $DRAFT_TOKENS =~ ^[68]$ && ${PULI_DOT_MIN_ROWS:-0} != 4 ) ]]; then
            echo "Packed decode needs 4 slots and SPEC=none or dflash with 2/3/4 positions (6/8 require dot from 4)" >&2
            exit 2
        fi
        (
            cd /packed
            echo '653cf2ffb831cb5c1bd9e1bedd394858b1ea7921a18c129bcb04260bf06a5f16  SHA256SUMS' | sha256sum -c -
            sha256sum --quiet -c SHA256SUMS
        )
        if [[ ${PULI_PROFILE:-0} == calibrate || ${PULI_PROFILE:-0} == routes ]]; then
            log=$(mktemp "/root/.cache/puli-${PULI_PROFILE}-XXXXXXXX")
            options=()
            if [[ $PULI_PROFILE == routes ]]; then options+=(--routes); fi
            echo "Saving offline reference comparisons in $log"
            if ! PYTHONPATH=/packed:/kernels python3 -u /kernels/calibrate.py "${options[@]}" 2>&1 | tee "$log"; then
                echo "Offline calibration failed" | tee -a "$log" >&2
            fi
        fi
        if [[ ${PULI_PROFILE:-0} == tiles ]]; then
            log=$(mktemp /root/.cache/puli-tiles-XXXXXXXX)
            echo "Saving offline Tensor Core tile timings in $log"
            if ! PYTHONPATH=/packed:/kernels:/tools python3 -u /kernels/verify_dot.py --tiles 2>&1 | tee "$log"; then
                echo "Offline tile profile incomplete" | tee -a "$log" >&2
            fi
        fi
        if [[ ${PULI_PROFILE:-0} == rotation ]]; then
            log=$(mktemp /root/.cache/puli-rotation-XXXXXXXX)
            echo "Saving offline rotation timings in $log"
            if ! PYTHONPATH=/packed:/kernels:/tools python3 -u /kernels/profile_rotation.py 2>&1 | tee "$log"; then
                echo "Offline rotation profile failed" | tee -a "$log" >&2
            fi
        fi
        if [[ ${PULI_PROFILE:-0} == replay || ${PULI_PROFILE:-0} == rotation ]]; then
            log=$(mktemp /root/.cache/puli-replay-XXXXXXXX)
            echo "Saving offline projection and model checks in $log"
            # Neither experimental path serves requests. Report any replay
            # failure separately from the required checks on the control.
            if ! PYTHONPATH=/packed:/kernels python3 -u /kernels/replay_dot.py 2>&1 | tee "$log"; then
                echo "Offline replay failed" | tee -a "$log" >&2
            fi
        fi
        if [[ $SPEC == dflash || ${PULI_WARPS:-2} != 2 || ${PULI_PROFILE:-0} == 1 || ${PULI_FWHT:-0} == 1 ]]; then
            block=1
            if [[ $SPEC == dflash ]]; then block=$DRAFT_TOKENS; fi
            if [[ ${PULI_PROFILE:-0} == 1 ]]; then
                log=$(mktemp /root/.cache/puli-profile-XXXXXXXX)
                echo "Saving preflight timings in $log"
                PYTHONPATH=/packed:/kernels python3 -u /kernels/check_batch.py --profile | tee "$log"
                if ! PYTHONPATH=/packed:/kernels:/tools python3 -u /kernels/profile_verify.py 2>&1 | tee -a "$log"; then
                    echo "Projection cost profile failed" | tee -a "$log" >&2
                fi
                # This candidate rounds to BF16 tiles. Measure it in a separate
                # process only. It must never affect the target or its checks.
                if ! PYTHONPATH=/packed:/kernels python3 -u /kernels/verify_dot.py 2>&1 | tee -a "$log"; then
                    echo "Experimental dot profile failed" | tee -a "$log" >&2
                fi
            fi
            PYTHONPATH=/packed:/kernels python3 -u /kernels/check_batch.py --verify-block "$block" --warps "${PULI_WARPS:-2}"
        fi
        python3 /tools/patch_packed.py "$srt/models/muse_glimmer.py"
        if [[ ${PULI_FUSED_NORM:-0} == 1 ]]; then
            python3 /tools/patch_norm.py "$srt/models/muse_glimmer.py"
        fi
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
if [[ ${PULI_DRAFT_FP8:-0} == 1 ]]; then
    [[ ${PULI_DECODE:-bf16} == packed && $SPEC == dflash ]] || { echo "FP8 experiment needs packed + Z Lab" >&2; exit 2; }
    python3 /tools/check_draft_dtype.py "$srt/speculative/dflash_worker_v2.py"
    args+=(--speculative-draft-model-quantization fp8)
fi
if [[ ${PULI_PROFILE:-0} != 0 ]]; then
    stats=$(mktemp "/root/.cache/puli-${SPEC}-${DRAFT_TOKENS}-XXXXXXXX")
    echo "Saving decode statistics in $stats"
    # Compose replaces this container at the next setting. Retain only
    # server counters and graph sizes, excluding prompts and completions.
    # Graph capture's progress bar can precede a size marker on the same line.
    counters='^\[[^]]+\] Decode batch, #running-req:.*|Puli packed target verification: [0-9]+ rows|Puli FP8 draft: [0-9]+ FP8 weights|^Window diagnostic (start|end).*|Puli dot dispatch: [0-9]+ rows|Puli experimental FWHT enabled'
    counters+='|Puli fused norm ready, max rel_l2=[0-9.e+-]+'
    counters+='|Puli wide dot checked [0-9]+ rows, width [0-9]+, head (True|False)'
    counters+='|Puli wide MLP checked [0-9]+ rows, mlp\.[a-z_]+'
    counters+='|^Puli trace .*'
    exec > >(tee >(grep --line-buffered -oE "$counters" > "$stats")) 2>&1
fi
exec python3 -m sglang.launch_server "${args[@]}"
