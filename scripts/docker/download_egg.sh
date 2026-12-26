#!/bin/bash
# Downloads the EGG dataset (Aalto; Event-Grounding Graph, RA-L 2026) into $WS/data/egg. No GPU, no account.
# 35.7 GB, 27,171 files: seven RGB-D recordings of one day (5 Hz, 800x600, poses), 80 questions (egg_qa.csv).
# Finished files are skipped, so a rerun continues a broken download.
#   scripts/docker/bg.sh scripts/docker/download_egg.sh
set -euo pipefail
. "$(dirname "$0")/common.sh"
. "$REPO_DIR/scripts/llm_profiles.sh"          # VLLM_IMAGE, which has the hf command
EGG_REPO=phuoc101/EGG-Dataset
EGG_REV=c520c5e06e7548e5c6b34abe8324543ebc1fb0ba   # main on 26 Dec 2026
DEST=$WS/data/egg
mkdir -p "$DEST" "$HF_HOME"
FREE=$(df --output=avail -BG "$DEST" | tail -1 | tr -dc 0-9)
[ "$FREE" -ge 60 ] || { echo "ERROR: only $FREE GB free in $DEST"; exit 1; }

echo "$EGG_REPO @ $EGG_REV -> $DEST ($FREE GB free), $(date)"
# Hugging Face limits requests per 5 minutes and address, and this is 27,000 files: try again after a pause.
for try in $(seq 1 12); do
    docker run --rm --init --name "egg-download-$JOB_ID" --user "$(id -u):$(id -g)" \
        -e HOME="$WS/home" -e HF_HOME -e HF_HUB_DISABLE_PROGRESS_BARS=1 -v "$WS:$WS" --entrypoint hf "$VLLM_IMAGE" \
        download "$EGG_REPO" --repo-type dataset --revision "$EGG_REV" --local-dir "$DEST" --max-workers 4 && break
    [ "$try" -lt 12 ] || { echo "ERROR: gave up after 12 tries"; exit 1; }
    echo "try $try stopped, $(date); next one in 5 min"; sleep 300
done

N=$(find "$DEST" -path "$DEST/.cache" -prune -o -type f -print | wc -l)
for b in 1 2 3 4 5 6 7; do
    echo "batch_$b: $(find "$DEST/batch_$b/color" -name '*.png' | wc -l) colour, $(find "$DEST/batch_$b/depth" -name '*.npy' | wc -l) depth"
done
[ "$N" = 27171 ] || { echo "ERROR: $N files, expected 27171"; exit 1; }
echo "$EGG_REPO $EGG_REV" > "$WS/data/egg.SOURCE"
echo "DONE, $N files, $(date)"
