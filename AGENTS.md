# Loyal Puli 30B

- Offline CLI on one DGX Spark. Keep the credit in tools/run.sh. Read the NAL sections 10 and 11 before use. Do not connect this to Anthropic products or route it through Hermes.
- The model directory contains upstream Python code. Verify it before importing. Keep the mount read-only and the container offline.
- Run `docker compose config --quiet`, `shellcheck tools/*.sh` and `python3 -m py_compile tools/*.py kernels/*.py`. On an idle Spark run `docker compose run --rm -T puli --check`. For kernel changes also run `--verify-kernels` and `--replay`. Check exact output equality against the stock runner before comparing speed.
- Check GPU ownership before testing and restore the previous server afterwards. The kit uses the separate loopback API in `sglang/`. Preserve the model-name guard and credit on both streaming and non-streaming responses.
- Verify the API with `docker compose -f sglang/compose.yaml config --quiet`, `shellcheck sglang/tools/*.sh`, `python3 -m py_compile sglang/tools/*.py` and `python3 sglang/tools/check.py` against an idle server (default port 8889).
