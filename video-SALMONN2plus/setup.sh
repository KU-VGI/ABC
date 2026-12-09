#!/usr/bin/env bash
# Clone the official video-SALMONN 2 repository into third_party/ at the
# commit used for the ABC experiments. No patch is needed.
#
#   bash video-SALMONN2plus/setup.sh
#
# Set VIDEO_SALMONN2_DIR to clone somewhere else (the eval scripts read the same variable).
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"
DEST="${VIDEO_SALMONN2_DIR:-$ROOT/third_party/video-SALMONN-2}"
REPO="https://github.com/bytedance/video-SALMONN-2.git"
COMMIT="61faec00abe4efb5c674c2ac154deb6c11cf5a91"   # tested with ABC

if [ ! -d "$DEST/.git" ]; then
    git clone "$REPO" "$DEST"
fi
cd "$DEST"
git checkout -q "$COMMIT"
echo "[setup] video-SALMONN 2 ready at $DEST (code in $DEST/video_SALMONN2_plus)"
