#!/bin/bash
#SBATCH --job-name=compare-depth
#SBATCH --partition=intelsr_short
#SBATCH --cpus-per-task=16
#SBATCH --mem=24G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out
#
# Compares Fast-FoundationStereo's depth with FoundationStereo's and with the LiDAR on every frame of CODa
# seq 0 (scripts/compare_depth.py). CPU only; reads the depth, writes a few small files.
#
#   sbatch slurm/compare_depth.sbatch
#
# Output: $WS/ffs_test/compare_seq0_<job id>/ (summary.txt, frames.csv, over_time.png, worst_*.png)
set -euo pipefail
SEQ=0
REPO_DIR=$(git -C "$SLURM_SUBMIT_DIR" rev-parse --show-toplevel)
WS=${WS:-$(ws_find daaam)}
IMG=$(readlink -f "$WS/images/daaam.sif")
CODA_ROOT=$(cat "$WS/data/coda/CODA_ROOT_DIR.txt")
FFS=$WS/data/coda/3d_raw_ffs
OUT=$WS/ffs_test/compare_seq${SEQ}_$SLURM_JOB_ID

echo "job      : $SLURM_JOB_ID on $(hostname), $(date)"
echo "repo     : $(git -C "$REPO_DIR" rev-parse --short HEAD)"
[ -e "$FFS/INFO_seq$SEQ.txt" ] || { echo "ERROR: FFS depth of seq $SEQ is not complete"; exit 1; }
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
apptainer exec --bind "$WS" "$IMG" python3 "$REPO_DIR/scripts/compare_depth.py" \
    --coda-root "$CODA_ROOT" --seq "$SEQ" --fs "$CODA_ROOT/3d_raw_estimated" --ffs "$FFS" \
    --lidar-zip "$WS/data/coda/zips/$SEQ.zip" --out "$OUT"
echo "DONE: $OUT, $(date)"
