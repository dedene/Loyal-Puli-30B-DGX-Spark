#!/usr/bin/env bash
set -euo pipefail
echo 'Based on Loyal Puli 30B by Loyal (https://loyal.ai), unpacked to BF16'
cd /packed
echo '653cf2ffb831cb5c1bd9e1bedd394858b1ea7921a18c129bcb04260bf06a5f16  SHA256SUMS' | sha256sum -c -
out=/weights/4050012f-bf16
if [[ ! -f $out/COMPLETE ]]; then
    sha256sum --quiet -c SHA256SUMS
    stage=$(mktemp -d /weights/stage.XXXXXXXX)
    python3 -u /packed/unpack.py "$stage/main" --device cuda
    # SGLang's vendor mapper needs the nested text config for the original
    # model.language_model.* keys. The unpacker's flat config targets vLLM.
    python3 - "$stage/main" <<'PY'
import json
import sys
from pathlib import Path
out = Path(sys.argv[1])
cfg = json.loads(Path("config.json").read_text())
cfg["language_model_only"] = True
(out / "config.json").write_text(json.dumps(cfg, indent=2))
PY
    mv -T "$stage/main" "$out"
fi
exit 0
