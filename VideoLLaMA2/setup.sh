#!/usr/bin/env bash
# Clone the official VideoLLaMA2 (audio_visual branch) into third_party/ and
# apply the one-line bf16 patch used in all ABC experiments.
#
#   bash VideoLLaMA2/setup.sh
#
# Set VIDEOLLAMA2_DIR to clone somewhere else (the eval scripts read the same variable).
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"
DEST="${VIDEOLLAMA2_DIR:-$ROOT/third_party/VideoLLaMA2}"
REPO="https://github.com/DAMO-NLP-SG/VideoLLaMA2.git"
COMMIT="8cedfbda23e779246112cb963416b95415448a91"   # audio_visual branch, tested with ABC
PATCH="$HERE/videollama2_bf16.patch"

if [ ! -d "$DEST/.git" ]; then
    git clone --branch audio_visual --single-branch "$REPO" "$DEST"
fi
cd "$DEST"
git checkout -q "$COMMIT"

if git apply --reverse --check "$PATCH" 2>/dev/null; then
    echo "[setup] patch already applied"
else
    git apply "$PATCH"
    echo "[setup] applied $(basename "$PATCH")"
fi
echo "[setup] VideoLLaMA2 ready at $DEST"
