#!/bin/bash
#SBATCH --job-name=coda-segment
#SBATCH --partition=intelsr_short
#SBATCH --cpus-per-task=8
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --open-mode=append
#SBATCH --requeue
#SBATCH --signal=B:USR1@300
#
# Segment of one CODa sequence for quick DAAAM runs (default: seq 3, frames 9400-11799 = the
# OC-NaVQA dev segment, see analysis/README.md). Pulls only the segment's cam0+cam1 images and the
# pose/timestamp/calibration files out of the zip on the TACC server (HTTP range requests,
# scripts/coda_remote_extract.py), then builds a renumbered folder DAAAM-ROS loads as a complete
# sequence (scripts/make_coda_segment.py; hard links, no copies).
#
#   sbatch slurm/coda_segment_extract.sbatch list      # size only, writes nothing (use --time=00:10)
#   sbatch slurm/coda_segment_extract.sbatch extract   # download + build the segment folder
# Overrides: SEQ=3 FRAMES=9400-11799 sbatch ...
# FRAMES=all: whole sequence (cameras, poses, timestamps, calibrations only); no segment folder,
# seq<SEQ>_raw/ is then the CODa root itself.
#
# Slow server: 5 min before the time limit the job requeues itself (same job ID, at most
# MAX_REQUEUE=4 times). Finished files are skipped on the next run, so it continues where it
# stopped, and a job waiting with --dependency=afterok:<this job> starts only after the last run.
#
# Output: $WS/data/coda/seq<SEQ>_raw/          (extracted files, original names)
#         $WS/data/coda/segments/seq<SEQ>_<A>_<B>/   (CODA_ROOT for depth, bag and run)

set -euo pipefail
MODE=${1:-list}
SEQ=${SEQ:-3}
FRAMES=${FRAMES:-9400-11799}
cd "$SLURM_SUBMIT_DIR"
REPO_DIR=$(git rev-parse --show-toplevel)
WS=${WS:-$(ws_find daaam)}
IMG=$(readlink -f "$WS/images/daaam.sif")
RAW=$WS/data/coda/seq${SEQ}_raw
SEG=$WS/data/coda/segments/seq${SEQ}_${FRAMES/-/_}
RANGE=(--frames "$FRAMES")
if [ "$FRAMES" = all ]; then RANGE=(); SEG="(none, whole sequence)"; fi

echo "job      : $SLURM_JOB_ID on $(hostname), $(date)"
echo "repo     : $(git -C "$REPO_DIR" rev-parse --short HEAD) ($(git -C "$REPO_DIR" branch --show-current 2>/dev/null || echo detached))"
echo "mode     : $MODE   seq $SEQ   frames $FRAMES"
echo "raw      : $RAW"
echo "segment  : $SEG"

MAX_REQUEUE=${MAX_REQUEUE:-4}
echo "run      : $((${SLURM_RESTART_COUNT:-0} + 1)) (requeues left: $((MAX_REQUEUE - ${SLURM_RESTART_COUNT:-0})))"
on_timeout() {
    echo "time limit near, $(date)"
    if [ "${SLURM_RESTART_COUNT:-0}" -lt "$MAX_REQUEUE" ]; then
        scontrol requeue "$SLURM_JOB_ID" && echo "requeued" && sleep 600   # Slurm ends this run now
    else
        echo "no requeues left"
    fi
}
trap on_timeout USR1
# Downloads run in the background + wait, so the USR1 trap fires while they run.
fetch() { apptainer exec --bind "$WS" "$IMG" python3 "$REPO_DIR/scripts/coda_remote_extract.py" "$@" & wait $!; }

# poses/dense too: sequences 8, 14 and 15 have no dense_global (the dataloader falls back to dense).
INCL=(--include "2d_rect/cam[01]/$SEQ/" --include "poses/dense(_global)?/$SEQ\.txt\$"
      --include "timestamps/$SEQ\.txt\$" --include "calibrations/$SEQ/")

case "$MODE" in
list)
    apptainer exec --bind "$WS" "$IMG" python3 "$REPO_DIR/scripts/coda_remote_extract.py" \
        --seq "$SEQ" --dest "$RAW" "${RANGE[@]}" --list-only "${INCL[@]}"
    ;;
extract)
    if [ "$FRAMES" = all ]; then
        fetch --seq "$SEQ" --dest "$RAW" --workers 8 "${INCL[@]}"
        for c in cam0 cam1; do echo "$c images: $(find "$RAW" -path "*/2d_rect/$c/$SEQ/*.png" | wc -l)"; done
        echo "timestamps: $(cat "$(find "$RAW" -path "*/timestamps/$SEQ.txt" | head -1)" | wc -l) lines"
        echo "poses: $(find "$RAW" -path "*/poses/*/$SEQ.txt" | sed 's|.*/poses/||' | tr '\n' ' ')"
        du -sh --apparent-size "$RAW"
        echo "DONE, $(date)"; exit 0
    fi
    if [ -e "$SEG" ]; then echo "segment folder exists already: $SEG (not touching it)"; exit 1; fi
    fetch --seq "$SEQ" --dest "$RAW" --frames "$FRAMES" --workers 8 "${INCL[@]}"
    # The zip may hold the tree under a top folder; the CODa root is the folder holding 2d_rect/.
    CAM0=$(find "$RAW" -type d -path "*/2d_rect/cam0/$SEQ" | head -1)
    SRC=$(dirname "$(dirname "$(dirname "$CAM0")")")
    echo "CODa root of the extracted files: $SRC"
    mkdir -p "$(dirname "$SEG")"
    apptainer exec --bind "$WS" "$IMG" python3 "$REPO_DIR/scripts/make_coda_segment.py" \
        --src "$SRC" --seq "$SEQ" --frames "$FRAMES" --out "$SEG"
    echo
    for c in cam0 cam1; do echo "$c images: $(ls "$SEG/2d_rect/$c/$SEQ" | wc -l)"; done
    echo "timestamps: $(wc -l < "$SEG/timestamps/$SEQ.txt")"
    du -sh --apparent-size "$RAW" "$SEG"
    ;;
*) echo "mode must be list or extract"; exit 2 ;;
esac
echo "DONE, $(date)"
