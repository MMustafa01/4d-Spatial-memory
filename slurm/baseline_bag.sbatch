#!/bin/bash
#SBATCH --job-name=baseline-bag
#SBATCH --partition=intelsr_short
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x-%j.out
#
# Bag of one whole CODa sequence with FFS depth and the calibration of the rectified images (no GPU):
#   1. scripts/coda_baseline_root.py build      folder $WS/data/coda/baseline/seq<N>/
#   2. slurm/build_bag.sbatch                   bag $WS/data/coda/bags/coda_<N>_ffs_rect (DAAAM-ROS's dataloader)
#   3. scripts/coda_baseline_root.py check-bag  fails the job if the bag's camera values are wrong
# Existing results are kept, so a rerun continues. Old bags are not touched.
#
# Poses: the small zips have other ones than CODa's original, so $WS/data/coda/seq<N>_raw/poses/dense_global/<N>.txt
# (from the original zip, scripts/coda_remote_extract.py) must be there first.
#
#   FOLDER_ONLY=1 sbatch slurm/baseline_bag.sbatch 3     only step 1; enough for the runs without ROS
#   sbatch slurm/baseline_bag.sbatch 3        (or all steps up to the evaluation: scripts/submit_baseline.sh 3)
set -euo pipefail
SEQ=${1:?usage: sbatch slurm/baseline_bag.sbatch <seq>}
cd "$SLURM_SUBMIT_DIR"
REPO_DIR=$(git rev-parse --show-toplevel)
export WS=${WS:-$(ws_find daaam)}
IMG=$(readlink -f "$WS/images/daaam.sif")
FFS=$WS/data/coda/3d_raw_ffs
export CODA_ROOT=$WS/data/coda/baseline/seq$SEQ BAG_DIR=$WS/data/coda/bags/coda_${SEQ}_ffs_rect
IMAGES=$WS/data/coda/zips_small/$SEQ.zip
POSES=(--poses "$WS/data/coda/seq${SEQ}_raw/poses/dense_global/$SEQ.txt")
if [ ! -s "$IMAGES" ]; then      # seq 0: extracted from the full zip, with the original poses
    IMAGES=$(cat "$WS/data/coda/CODA_ROOT_DIR.txt") POSES=()
elif [ ! -s "${POSES[1]}" ]; then
    echo "ERROR: missing ${POSES[1]} (poses of the original zip)"; exit 1
fi
[ -s "$FFS/INFO_seq$SEQ.txt" ] || { echo "ERROR: FFS depth of seq $SEQ is not complete"; exit 1; }
tool() { apptainer exec --bind "$WS" "$IMG" python3 "$REPO_DIR/scripts/coda_baseline_root.py" "$@"; }

echo "job      : $SLURM_JOB_ID on $(hostname), $(date), repo $(git rev-parse --short HEAD)"
tool build --seq "$SEQ" --images "$IMAGES" --ffs "$FFS" --out "$CODA_ROOT" "${POSES[@]}"
[ "${FOLDER_ONLY:-0}" = 0 ] || { echo "DONE (folder only), $(date)"; exit 0; }
bash slurm/build_bag.sbatch "$SEQ"
tool check-bag --seq "$SEQ" --out "$CODA_ROOT" --bag "$BAG_DIR"
echo "DONE, $(date)"
