#!/usr/bin/env bash
set -euo pipefail

rev=4050012f91e3fb088446b4938b4fbb3553564bc0
export base="https://huggingface.co/LoyalAI/Loyal-Puli-30B/resolve/$rev"
mkdir -p "${MODEL_DIR:-$HOME/.cache/loyal-puli-30b}"
cd "${MODEL_DIR:-$HOME/.cache/loyal-puli-30b}"
fetch() {
    curl -fsSL --retry 4 --connect-timeout 15 --max-time 600 "$base/$1" -o "$1.part"
    mv "$1.part" "$1"
}
export -f fetch
fetch SHA256SUMS
echo '653cf2ffb831cb5c1bd9e1bedd394858b1ea7921a18c129bcb04260bf06a5f16  SHA256SUMS' | sha256sum -c -
fetch LICENSE-NAL.txt
echo 'a9ea0204df7b1a1c83b3bdef4019e388167688846f3dfa71f941ef53f0da8db3  LICENSE-NAL.txt' | sha256sum -c -
# Loyal's chat.py checks the launch README. Keep the current card alongside it.
curl -fsSL --retry 4 "$base/README.md" -o CURRENT-CARD.md
echo 'bdabbf40dfbf68a6320190b45977e0046590b151bbe7addca483fdcdb4410441  CURRENT-CARD.md' | sha256sum -c -
# The child shell receives each digest and filename as positional arguments.
# shellcheck disable=SC2016
xargs -P 4 -n 2 bash -ec '
    if [[ ! -f "$2" ]] || ! echo "$1  $2" | sha256sum --check --status; then
        if [[ $2 == README.md ]]; then
            base="https://huggingface.co/LoyalAI/Loyal-Puli-30B/resolve/ca1e3808fc3030ea87170bb30809b558a79d85ce"
        fi
        fetch "$2"
    fi
' _ < SHA256SUMS
sha256sum -c SHA256SUMS
exit 0
