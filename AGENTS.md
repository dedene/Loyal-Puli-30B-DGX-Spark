# Loyal Puli 30B

- Offline CLI on one DGX Spark. Keep the credit in tools/run.sh. Read the NAL sections 10 and 11 before use. Do not connect this to Anthropic products or route it through Hermes.
- The model directory contains upstream Python code. Verify it before importing. Keep the mount read-only and the container offline.
- Run `docker compose config --quiet`, `shellcheck tools/*.sh` and `python3 -m py_compile tools/check.py`. On an idle Spark run `docker compose run --rm -T puli --check`.
- Check GPU ownership before testing and restore the previous server afterwards. This CLI has no API for the kit's regular office benchmark.
