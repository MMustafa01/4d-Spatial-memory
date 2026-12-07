#!/bin/bash
#SBATCH --job-name=coda-overview
#SBATCH --partition=intelsr_short
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out
#
# Overview of one CODa sequence (video, trajectory, motion plots, contact sheet) for
# choosing short segments; see scripts/sequence_overview.py. CPU only, no GPU needed.
#
# Submit from the repo root on Marvin:
#   mkdir -p logs && sbatch slurm/sequence_overview.sbatch 0
# Then on the laptop:
#   rsync -av marvin:/lustre/scratch/data/s08smust_hpc-daaam/overview/seq0/ ~/developer/4d_Spatial/overview/seq0/

set -euo pipefail
SEQ=${1:-0}
cd "$SLURM_SUBMIT_DIR"
REPO_DIR=$(git rev-parse --show-toplevel)
WS=${WS:-$(ws_find daaam)}
IMG=$(readlink -f "$WS/images/daaam.sif")
CODA_ROOT=$(cat "$WS/data/coda/CODA_ROOT_DIR.txt")
OUT=$WS/overview/seq$SEQ

echo "job      : $SLURM_JOB_ID on $(hostname), $(date)"
echo "repo     : $(git -C "$REPO_DIR" rev-parse --short HEAD)"
echo "out      : $OUT"
echo

apptainer exec --bind "$WS" "$IMG" python3 "$REPO_DIR/scripts/sequence_overview.py" \
    --coda-root "$CODA_ROOT" --seq "$SEQ" --out "$OUT" --workers "$SLURM_CPUS_PER_TASK"

echo
ls -la "$OUT"
echo "DONE, $(date). On the laptop:"
echo "  rsync -av marvin:$OUT/ ~/developer/4d_Spatial/overview/seq$SEQ/"
