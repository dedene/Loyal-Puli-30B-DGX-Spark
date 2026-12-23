#!/usr/bin/env bash
set -euo pipefail
echo 'Powered by Loyal Puli 30B by Loyal (https://loyal.ai)'
echo "Packed CUDA kernel: ${PULI_KERNEL:-direct}"
echo '653cf2ffb831cb5c1bd9e1bedd394858b1ea7921a18c129bcb04260bf06a5f16  SHA256SUMS' | sha256sum -c -
sha256sum --quiet -c SHA256SUMS
if [[ ${1:-} == --check-batch ]]; then
    exec python3 -u /kernels/check_batch.py
fi
if [[ ${1:-} == --verify-kernels ]]; then
    exec python3 -u /kernels/verify.py
fi
if [[ ${1:-} == --replay ]]; then
    exec python3 -u /kernels/replay.py
fi
if [[ ${PULI_KERNEL:-direct} != stock ]]; then
    exec python3 -u /kernels/runner.py "$@"
fi
if [[ ${1:-} == --check ]]; then
    exec python3 -u /tools/check.py
fi
exec python3 -u /model/chat.py "$@"
