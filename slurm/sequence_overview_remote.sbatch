#!/bin/bash
#SBATCH --job-name=coda-overview-remote
#SBATCH --partition=intelsr_short
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x-%A_%a.out
#
# Overview video etc. (scripts/sequence_overview.py) for CODa sequences that are NOT downloaded.
# One array task per sequence. Instead of the full zip (42-119 GB each, ~1.8 TB for all 23)
# it streams only every 2nd cam0 image plus the pose and timestamp files out of the zip on
# the TACC server (scripts/coda_remote_extract.py, HTTP range requests), about 1/6 of the zip,
# onto the node's local disk, makes the overview, and deletes the images again.
# Only the overview (~100 MB per sequence) is kept, in $WS/overview/seq<N>/.
#
# Submit from the repo root on Marvin (sequence 0 is already done; %2 = at most 2 at a time,
# to be gentle with the TACC server):
#   mkdir -p logs && sbatch --array=1-22%2 slurm/sequence_overview_remote.sbatch
# Then on the laptop:
#   rsync -av marvin:/lustre/scratch/data/s08smust_hpc-daaam/overview/ ~/developer/4d_Spatial/overview/

set -euo pipefail
SEQ=${SLURM_ARRAY_TASK_ID:-${1:?give a sequence number or submit with --array}}
cd "$SLURM_SUBMIT_DIR"
REPO_DIR=$(git rev-parse --show-toplevel)
WS=${WS:-$(ws_find daaam)}
IMG=$(readlink -f "$WS/images/daaam.sif")
OUT=$WS/overview/seq$SEQ
STRIDE=2                                   # extracted frames = video frames (every 2nd)

echo "job      : ${SLURM_ARRAY_JOB_ID:-$SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID:-} on $(hostname), $(date)"
echo "repo     : $(git -C "$REPO_DIR" rev-parse --short HEAD)"
echo "sequence : $SEQ -> $OUT"
if [ -s "$OUT/overview.mp4" ]; then
    echo "overview already exists, nothing to do"; exit 0
fi

# Node-local NVMe /tmp (Apptainer binds /tmp by default); removed when the job ends.
TMPD=/tmp/${USER}_coda_${SLURM_JOB_ID}
trap 'rm -rf "$TMPD"' EXIT
mkdir -p "$TMPD"
rm -rf "$OUT.partial"
df -h /tmp | tail -1

apptainer exec --bind "$WS" "$IMG" python3 "$REPO_DIR/scripts/coda_remote_extract.py" \
    --seq "$SEQ" --dest "$TMPD/coda" --every "$STRIDE" --workers 8 \
    --include "2d_rect/cam0/$SEQ/" --include "poses/dense(_global)?/$SEQ\.txt\$" --include "timestamps/$SEQ\.txt\$"
echo

apptainer exec --bind "$WS" "$IMG" python3 "$REPO_DIR/scripts/sequence_overview.py" \
    --coda-root "$TMPD/coda" --seq "$SEQ" --out "$OUT.partial" \
    --video-stride "$STRIDE" --workers "$SLURM_CPUS_PER_TASK"
mv "$OUT.partial" "$OUT"                   # only complete overviews get the final name

echo
ls -la "$OUT"
echo "DONE, $(date)"
