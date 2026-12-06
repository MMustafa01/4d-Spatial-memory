#!/bin/bash
#SBATCH --job-name=daaam-engines
#SBATCH --partition=mlgpu_short
#SBATCH --gres=gpu:a40:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --dependency=singleton
#SBATCH --output=logs/%x-%j.out
#
# Downloads FastSAM-x.pt and builds the two TensorRT engines DAAAM's configs expect,
# using DAAAM's own export scripts inside the image:
#   checkpoints/fastsam/FastSAM-x-640x480.engine     (scripts/export_fastsam_trt.py)
#   checkpoints/reid_weights/clip_general.engine     (scripts/export_vanilla_clip_engine.py)
# Engines only work on the GPU type and TensorRT version they were built with
# (A40, tensorrt-cu12 10.13.3.9); ENGINES_INFO.txt records both.
#
# Submit from the repo root on Marvin:
#   mkdir -p logs && sbatch slurm/export_engines.sbatch

set -euo pipefail
WS=${WS:-$(ws_find daaam)}
IMG=$(readlink -f "$WS/images/daaam.sif")
CK=$WS/checkpoints
mkdir -p "$CK/fastsam" "$CK/reid_weights"

# Model caches in the workspace, not in home (later runs download several GB here).
export HF_HOME=$WS/cache/huggingface
export TORCH_HOME=$WS/cache/torch
export YOLO_CONFIG_DIR=$WS/cache/ultralytics
mkdir -p "$HF_HOME" "$TORCH_HOME" "$YOLO_CONFIG_DIR"

echo "job      : $SLURM_JOB_ID on $(hostname), $(date)"
echo "image    : $IMG"
apptainer exec "$IMG" cat /opt/build_info.txt
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
echo

# --- 1. FastSAM-x weights ---
# INSTALL.md points to the CASIA-IVA-Lab/FastSAM release, which links Google Drive.
# This is the same FastSAM-x checkpoint as distributed by Ultralytics, which is also what
# DAAAM's ultralytics.FastSAM class would fetch on its own.
PT=$CK/fastsam/FastSAM-x.pt
if [ ! -s "$PT" ]; then
    wget -q --show-progress --progress=dot:mega -O "$PT.partial" \
        https://github.com/ultralytics/assets/releases/download/v8.3.0/FastSAM-x.pt
    mv "$PT.partial" "$PT"
fi
sha256sum "$PT" | tee "$CK/fastsam/FastSAM-x.pt.sha256"
echo

# --- 2. Export both engines inside the image, with checkpoints/ bound writable ---
apptainer exec --nv \
    --bind "$CK:/opt/ros2_ws/src/daaam/checkpoints" \
    "$IMG" bash -c '
        set -euo pipefail
        cd /opt/ros2_ws/src/daaam
        echo "=== FastSAM-x -> TensorRT ==="
        python3 scripts/export_fastsam_trt.py --model_name FastSAM-x
        echo
        echo "=== CLIP ReID -> TensorRT ==="
        python3 scripts/export_vanilla_clip_engine.py
    '

# --- 3. Check and record ---
for f in fastsam/FastSAM-x-640x480.engine reid_weights/clip_general.engine; do
    test -s "$CK/$f" || { echo "ERROR: $CK/$f was not created"; exit 1; }
done
{
    echo "built:     $(date -u +%Y-%m-%dT%H:%M:%SZ) (job $SLURM_JOB_ID on $(hostname))"
    echo "gpu:       $(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader)"
    echo "image:     $(basename "$IMG")"
    echo "tensorrt:  $(apptainer exec "$IMG" pip show tensorrt-cu12 2>/dev/null | grep ^Version)"
} > "$CK/ENGINES_INFO.txt"
cat "$CK/ENGINES_INFO.txt"
ls -la "$CK/fastsam" "$CK/reid_weights"

echo
echo "DONE: engines in $CK, $(date)"
