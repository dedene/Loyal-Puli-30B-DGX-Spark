#!/usr/bin/env bash
# Z Lab's BF16 DFlash-2, the assistant used by Loyal's MLX runner.
set -euo pipefail
dir=${DRAFT_DIR:-$HOME/.cache/loyal-puli-dflash2}
base=https://huggingface.co/z-lab/Muse-Glimmer-30B-DFlash2/resolve/b54ffdd11fa9cfe2af370012e5763d492c904128
mkdir -p "$dir"
cd "$dir"
fetch() {
    local file=$1 digest=$2
    if [[ -f $file ]] && echo "$digest  $file" | sha256sum --check --status; then
        return 0
    fi
    curl -fsSL --retry 4 --connect-timeout 15 --max-time 1200 "$base/$file" -o "$file.part"
    echo "$digest  $file.part" | sha256sum -c -
    mv "$file.part" "$file"
}
fetch config.json cb684d6f688a22619a63ea1debe7d30c139c195bf3141fd86a763763ab34b5d9
fetch model.safetensors 6613c1523c785a804f6bd6e9d523da8d198e3795fe35a935da380e6f01d0defa
exit 0
