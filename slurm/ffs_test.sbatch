#!/bin/bash
#SBATCH --job-name=ffs-test
#SBATCH --partition=mlgpu_devel
#SBATCH --gres=gpu:a40:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:45:00
#SBATCH --output=logs/%x-%j.out
#
# Sets up Fast-FoundationStereo (code pinned, research weights) and compares it with FoundationStereo's
# depth and the LiDAR on 50 frames of CODa seq 0 (scripts/ffs_depth_test.py). PyTorch only, no TensorRT.
# Runs in the DAAAM image, which has every package the model needs; nothing is installed.
#
#   sbatch slurm/ffs_test.sbatch
#
# Output: $WS/ffs_test/<job id>/ (summary.txt, points.csv, view_*.png, depth/)
set -euo pipefail
SEQ=0
REPO_DIR=$(git -C "$SLURM_SUBMIT_DIR" rev-parse --show-toplevel)
WS=${WS:-$(ws_find daaam)}
IMG=$(readlink -f "$WS/images/daaam.sif")
CODA_ROOT=$(cat "$WS/data/coda/CODA_ROOT_DIR.txt")
OUT=$WS/ffs_test/$SLURM_JOB_ID

FFS_REPO=https://github.com/NVlabs/Fast-FoundationStereo.git
FFS_COMMIT=476f4249561f7c79ca707326954f9255643412a6   # master on 27 Dec 2026
FFS_DIR=$WS/src/Fast-FoundationStereo
# Google Drive folder named in the FFS readme ("Research checkpoints"); 23-36-37 = the most accurate one.
WEIGHTS_URL=https://drive.google.com/drive/folders/1HuTt7UIp7gQsMiDvJwVuWmKpvFzIIMap
WEIGHTS_DIR=$WS/checkpoints/fast_foundationstereo
CKPT=$WEIGHTS_DIR/23-36-37/model_best_bp2_serialize.pth
# Compile caches on the node's local disk
export TRITON_CACHE_DIR=/tmp/$SLURM_JOB_ID/triton TORCHINDUCTOR_CACHE_DIR=/tmp/$SLURM_JOB_ID/inductor
mkdir -p "$WS/src" "$WEIGHTS_DIR" "$OUT" "$TRITON_CACHE_DIR" "$TORCHINDUCTOR_CACHE_DIR"
trap 'rm -rf "/tmp/$SLURM_JOB_ID"' EXIT

run() { apptainer exec --nv --bind "$WS" "$IMG" "$@"; }

echo "job      : $SLURM_JOB_ID on $(hostname), $(date)"
echo "repo     : $(git -C "$REPO_DIR" rev-parse --short HEAD)"
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader

[ -d "$FFS_DIR/.git" ] || git clone -q "$FFS_REPO" "$FFS_DIR"
git -C "$FFS_DIR" fetch -q origin
git -C "$FFS_DIR" checkout -q "$FFS_COMMIT"
echo "FFS code : $(git -C "$FFS_DIR" rev-parse HEAD)"

[ -s "$CKPT" ] || run gdown --folder "$WEIGHTS_URL" -O "$WEIGHTS_DIR"
if [ ! -s "$CKPT" ]; then
    echo "ERROR: $CKPT missing after the download; got:"; find "$WEIGHTS_DIR" -type f | head -20; exit 1
fi
sha256sum "$CKPT"

# PYTHONPATH: FFS's own core/ and Utils.py before the image's `core` (perception_models).
run env PYTHONPATH="$FFS_DIR" python3 "$REPO_DIR/scripts/ffs_depth_test.py" \
    --coda-root "$CODA_ROOT" --seq "$SEQ" --lidar-zip "$WS/data/coda/zips/$SEQ.zip" \
    --ffs "$FFS_DIR" --ckpt "$CKPT" --out "$OUT"
echo "DONE: $OUT, $(date)"
