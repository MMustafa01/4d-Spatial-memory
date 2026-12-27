#!/bin/bash
#SBATCH --job-name=ffs-depth
#SBATCH --partition=mlgpu_short
#SBATCH --gres=gpu:a40:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x-%j.out
#
# Fast-FoundationStereo depth for whole CODa sequences (scripts/ffs_depth.py), so that every DAAAM run
# uses the same depth. Seq 0 comes from the extracted PNGs, the others from the small JPEG zips.
# First: 50 seq 3 frames as JPEG and as PNG; if the depth differs too much, only seq 0 is computed.
# FoundationStereo's own depth (3d_raw_estimated) is not touched.
#
#   sbatch slurm/ffs_depth.sbatch 0 3 6 4        # submit the same line again to continue after a stop
#
# Output: $WS/data/coda/3d_raw_ffs/cam0/<seq>/ + INFO_seq<seq>.txt
# FFS code and weights: set up by slurm/ffs_test.sbatch.
set -euo pipefail
[ $# -gt 0 ] || { echo "usage: sbatch slurm/ffs_depth.sbatch <seq> [<seq> ...]"; exit 2; }
REPO_DIR=$(git -C "$SLURM_SUBMIT_DIR" rev-parse --show-toplevel)
WS=${WS:-$(ws_find daaam)}
IMG=$(readlink -f "$WS/images/daaam.sif")
CODA=$WS/data/coda
OUT=$CODA/3d_raw_ffs
FFS_DIR=$WS/src/Fast-FoundationStereo
CKPT=$WS/checkpoints/fast_foundationstereo/23-36-37/model_best_bp2_serialize.pth
export TRITON_CACHE_DIR=$WS/cache/ffs/triton TORCHINDUCTOR_CACHE_DIR=$WS/cache/ffs/inductor
mkdir -p "$OUT" "$TRITON_CACHE_DIR" "$TORCHINDUCTOR_CACHE_DIR"
PROV="$(git -C "$FFS_DIR" remote get-url origin) @ $(git -C "$FFS_DIR" rev-parse HEAD), 23-36-37 sha256 $(sha256sum "$CKPT" | cut -d' ' -f1)"

echo "job      : $SLURM_JOB_ID on $(hostname), $(date)"
echo "repo     : $(git -C "$REPO_DIR" rev-parse --short HEAD)"
echo "FFS      : $PROV"
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader

ffs() {   # PYTHONPATH: FFS's own core/ before the image's `core` (perception_models)
    apptainer exec --nv --bind "$WS" "$IMG" env PYTHONPATH="$FFS_DIR" \
        python3 -W ignore::FutureWarning "$REPO_DIR/scripts/ffs_depth.py" "$@" --ffs "$FFS_DIR" --ckpt "$CKPT" --provenance "$PROV"
}

JPEG=0; for s in "$@"; do [ "$s" = 0 ] || JPEG=1; done
JPEG_OK=1
if [ "$JPEG" = 1 ]; then
    ffs check --seq 3 --images "$CODA/zips_small/3.zip" --png-root "$CODA/seq3_raw" \
        --fs-depth "$CODA/segments/seq3_9400_11799/3d_raw_estimated/cam0/3" --fs-offset 9400 || JPEG_OK=0
fi

for s in "$@"; do
    echo; echo "=== seq $s, $(date) ==="
    if [ "$s" = 0 ]; then
        ffs depth --seq 0 --images "$(cat "$CODA/CODA_ROOT_DIR.txt")" --out "$OUT"
    elif [ "$JPEG_OK" = 1 ]; then
        ffs depth --seq "$s" --images "$CODA/zips_small/$s.zip" --out "$OUT"
    else
        echo "skipped: the JPEG check failed"
    fi
done
echo; cat "$OUT"/INFO_seq*.txt; du -sh "$OUT"
[ "$JPEG_OK" = 1 ] || { echo "STOPPED: JPEG check failed"; exit 3; }
echo "DONE, $(date)"
