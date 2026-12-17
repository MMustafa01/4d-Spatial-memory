#!/bin/bash
# Docker counterpart of slurm/coda_segment_extract.sbatch: pulls one CODa sequence's cam0+cam1
# images and pose/timestamp/calibration files out of the zip on the TACC server (HTTP range
# requests, scripts/coda_remote_extract.py), then builds the renumbered segment folder DAAAM-ROS
# loads as a complete sequence (scripts/make_coda_segment.py; hard links, no copies).
#
#   scripts/docker/coda_extract.sh list                 # size only, writes nothing
#   scripts/docker/coda_extract.sh extract              # download + segment folder
# Overrides: SEQ=3 FRAMES=9400-11799 WORKERS=8 (defaults). The splits:
#   SEQ=3 FRAMES=9400-11799   SEQ=6 FRAMES=4164-9392   SEQ=4 FRAMES=all   SEQ=0 FRAMES=all
# FRAMES=all: whole sequence; no segment folder, the CODa root is under seq<SEQ>_raw/.
#
# The TACC server is slow at times: a failed download is retried (MAX_TRIES, default 20,
# 2 min apart); finished files are skipped, so it continues where it stopped. Long downloads:
# run it with scripts/docker/bg.sh.
#
# SKIP_DOWNLOAD=1: no TACC access, only the segment folder from files already in seq<SEQ>_raw/
# (e.g. relayed by scripts/coda_relay.sh); make_coda_segment.py refuses if a frame is missing.
#
# Output: $WS/data/coda/seq<SEQ>_raw/                 (extracted files, original names)
#         $WS/data/coda/segments/seq<SEQ>_<A>_<B>/    (CODA_ROOT for depth, bag and run)
set -euo pipefail
. "$(dirname "$0")/common.sh"
MODE=${1:-list}
SEQ=${SEQ:-3}
FRAMES=${FRAMES:-9400-11799}
MAX_TRIES=${MAX_TRIES:-20}
WORKERS=${WORKERS:-8}      # parallel range requests; TACC limits speed per connection
RAW=$WS/data/coda/seq${SEQ}_raw
SEG=$WS/data/coda/segments/seq${SEQ}_${FRAMES/-/_}
RANGE=(--frames "$FRAMES")
if [ "$FRAMES" = all ]; then RANGE=(); SEG="(none, whole sequence)"; fi

echo "host     : $(hostname -s), $(date)"
echo "repo     : $(git -C "$REPO_DIR" rev-parse --short HEAD) ($(git -C "$REPO_DIR" branch --show-current 2>/dev/null || echo detached))"
echo "mode     : $MODE   seq $SEQ   frames $FRAMES"
echo "raw      : $RAW"
echo "segment  : $SEG"

INCL=(--include "2d_rect/cam[01]/$SEQ/" --include "poses/dense_global/$SEQ\.txt\$"
      --include "timestamps/$SEQ\.txt\$" --include "calibrations/$SEQ/")
# The downloader needs only python3 + requests: use the host's if it has them (the download can
# then start before the image is built), else the image's.
if python3 -c "import requests" 2>/dev/null; then
    extract_py() { python3 -u "$REPO_DIR/scripts/coda_remote_extract.py" "$@"; }
else
    extract_py() { img_exec -- python3 -u "$REPO_DIR/scripts/coda_remote_extract.py" "$@"; }
fi
fetch() {
    local i
    if [ "${SKIP_DOWNLOAD:-0}" = 1 ]; then echo "SKIP_DOWNLOAD=1: using the files in $RAW"; return 0; fi
    for i in $(seq 1 "$MAX_TRIES"); do
        echo "[$(date +%H:%M:%S)] download, try $i of $MAX_TRIES"
        extract_py "$@" && return 0
        echo "[$(date +%H:%M:%S)] download failed; retrying in 2 min"
        sleep 120
    done
    echo "ERROR: download still failing after $MAX_TRIES tries"; return 1
}

case "$MODE" in
list)
    extract_py --seq "$SEQ" --dest "$RAW" "${RANGE[@]}" --list-only "${INCL[@]}"
    ;;
extract)
    mkdir -p "$RAW"
    if [ "$FRAMES" = all ]; then
        fetch --seq "$SEQ" --dest "$RAW" --workers "$WORKERS" "${INCL[@]}"
        for c in cam0 cam1; do echo "$c images: $(find "$RAW" -path "*/2d_rect/$c/$SEQ/*.png" | wc -l)"; done
        CAM0=$(find "$RAW" -type d -path "*/2d_rect/cam0/$SEQ" | head -1)
        echo "CODA_ROOT for this sequence: $(dirname "$(dirname "$(dirname "$CAM0")")")"
        du -sh --apparent-size "$RAW"
        echo "DONE, $(date)"; exit 0
    fi
    if [ -e "$SEG" ]; then echo "segment folder exists already: $SEG (not touching it)"; exit 1; fi
    fetch --seq "$SEQ" --dest "$RAW" --frames "$FRAMES" --workers "$WORKERS" "${INCL[@]}"
    if ! docker image inspect "$IMG" >/dev/null 2>&1; then
        echo "download done; image $IMG not built yet: rerun 'extract' once it is, to build the segment folder"
        echo "(finished files are skipped, so the rerun only reads the zip index)"; exit 0
    fi
    # The zip may hold the tree under a top folder; the CODa root is the folder holding 2d_rect/.
    CAM0=$(find "$RAW" -type d -path "*/2d_rect/cam0/$SEQ" | head -1)
    SRC=$(dirname "$(dirname "$(dirname "$CAM0")")")
    echo "CODa root of the extracted files: $SRC"
    mkdir -p "$(dirname "$SEG")"
    img_exec -- python3 "$REPO_DIR/scripts/make_coda_segment.py" \
        --src "$SRC" --seq "$SEQ" --frames "$FRAMES" --out "$SEG"
    echo
    for c in cam0 cam1; do echo "$c images: $(ls "$SEG/2d_rect/$c/$SEQ" | wc -l)"; done
    echo "timestamps: $(wc -l < "$SEG/timestamps/$SEQ.txt")"
    du -sh --apparent-size "$RAW" "$SEG"
    ;;
*) echo "mode must be list or extract"; exit 2 ;;
esac
echo "DONE, $(date)"
