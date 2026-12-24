#!/usr/bin/env bash
set -euo pipefail
curl --max-time 5 -fs "http://127.0.0.1:$PORT/health" >/dev/null
if [[ ${CHECK_API:-0} == 1 && ! -e /tmp/checked-puli ]]; then
    # Gate benchmark startup on attribution, rejection of local-ai, tool parsing
    # and streaming. Run only on a fresh container, outside the timed suites.
    python3 -u /tools/check.py >/proc/1/fd/1 2>/proc/1/fd/2
    if [[ ${PULI_SWA_CHECK:-0} == 1 || ${PULI_SWA_CHECK:-0} == writing ]]; then
        log=$(mktemp "/root/.cache/puli-window-${SPEC}-XXXXXXXX")
        echo "Window diagnostic start" >/proc/1/fd/1
        # A failed diagnostic is not evidence of quality. Keep it separate
        # from basic health so Compose doesn't rerun long batches on failure.
        if ! timeout 900s python3 -u /tools/check_window.py >"$log" 2>&1; then
            echo "Window diagnostic incomplete" >>"$log"
        fi
        echo "Window diagnostic end $log" >/proc/1/fd/1
    fi
    touch /tmp/checked-puli
fi
