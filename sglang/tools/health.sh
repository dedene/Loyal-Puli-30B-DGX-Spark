#!/usr/bin/env bash
set -euo pipefail
curl --max-time 5 -fs "http://127.0.0.1:$PORT/health" >/dev/null
if [[ ${CHECK_API:-0} == 1 && ! -e /tmp/checked-puli ]]; then
    # Gate benchmark startup on attribution, rejection of local-ai, tool parsing
    # and streaming. Run only on a fresh container, outside the timed suites.
    python3 -u /tools/check.py >/proc/1/fd/1 2>/proc/1/fd/2
    touch /tmp/checked-puli
fi
