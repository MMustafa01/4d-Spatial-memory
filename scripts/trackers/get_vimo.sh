#!/bin/bash
# VimoTracker-Fast for track_compare.py (methods vimo*): code (Apache-2.0) and weights (978 MB, CC BY-NC 4.0, research
# only), both pinned. Only downloads, so it may run on a Marvin login node; nothing of the downloaded code is executed.
# A rerun skips what is there.
#   git show origin/feature/tracker-comparison:scripts/trackers/get_vimo.sh | bash
set -euo pipefail
WS=${WS:-$(ws_find daaam)}
COMMIT=6116265023e1b65194713df7d4102838d75e6651
HF=https://huggingface.co/CompVis/vimo-tracker/resolve/2c36b85394ad7252591b29c30d8e29f1ba8b1af3      # = tag v0.1.0
SHA=789c795f82f7598971685e080c5ccb8e76342f1a2ee9eee8826105a45b23bee6
OUT=$WS/pyext/vimo-${COMMIT:0:7}
CK=$WS/checkpoints/vimo
mkdir -p "$CK"
if [ ! -s "$OUT/BUILD_INFO.txt" ]; then
    rm -rf "$OUT" "$OUT.partial"
    mkdir "$OUT.partial"
    git init -q "$OUT.partial/src"
    git -C "$OUT.partial/src" fetch -q --depth 1 https://github.com/CompVis/vimo-tracker.git "$COMMIT"
    git -C "$OUT.partial/src" checkout -q FETCH_HEAD
    # Only the package: the repo's top folders scripts, eval and train would be importable too otherwise.
    cp -r "$OUT.partial/src/"{vimo,LICENSE,licenses} "$OUT.partial/"
    rm -rf "$OUT.partial/src"
    echo "vimo: github.com/CompVis/vimo-tracker @ $COMMIT (package folder only), $(date -u +%FT%TZ)" \
        > "$OUT.partial/BUILD_INFO.txt"
    mv "$OUT.partial" "$OUT"
fi
W=$CK/student_tapnextpp.safetensors
if [ ! -s "$W" ]; then
    curl -fsSL --retry 3 -C - -o "$W.partial" "$HF/student_tapnextpp.safetensors"
    echo "$SHA  $W.partial" | sha256sum -c --quiet
    mv "$W.partial" "$W"
    curl -fsSL -o "$CK/NOTICE" "$HF/NOTICE"
fi
cat "$OUT/BUILD_INFO.txt"
ls -l "$OUT" "$CK"
echo "DONE"
