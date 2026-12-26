#!/bin/bash
# Overview of the EGG recordings (video, paths, motion plots, contact sheet, event list) inside the DAAAM image;
# see scripts/egg_overview.py. CPU only. Needs download_egg.sh first.
#   scripts/docker/bg.sh scripts/docker/egg_overview.sh
# Then on the laptop:
#   rsync -av gib087:daaam_ws/overview/egg/ ~/developer/4d_Spatial/overview/egg/
set -euo pipefail
. "$(dirname "$0")/common.sh"
require_clean_repo
OUT=${OUT:-$WS/overview/egg}
test -s "$WS/data/egg.SOURCE" || { echo "ERROR: EGG is not completely downloaded (scripts/docker/download_egg.sh)"; exit 1; }
img_exec --name "egg-overview-$JOB_ID" -- python3 "$REPO_DIR/scripts/egg_overview.py" \
    --egg "$WS/data/egg" --out "$OUT" --workers "${WORKERS:-8}" "$@"
{ cat "$WS/data/egg.SOURCE"; git -C "$REPO_DIR" rev-parse HEAD; } > "$OUT/SOURCE"
ls -la "$OUT"
echo "DONE, $(date)"
