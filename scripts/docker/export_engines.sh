#!/bin/bash
# Docker counterpart of slurm/export_engines.sbatch: FastSAM-x.pt (~140 MB download) and the two
# TensorRT engines DAAAM's configs expect, built with DAAAM's own export scripts:
#   checkpoints/fastsam/FastSAM-x-640x480.engine     (scripts/export_fastsam_trt.py)
#   checkpoints/reid_weights/clip_general.engine     (scripts/export_vanilla_clip_engine.py)
# Engines only work on the GPU type and TensorRT version they were built with; ENGINES_INFO.txt
# records both. Never copy engines between machines.
#   scripts/docker/export_engines.sh
set -euo pipefail
. "$(dirname "$0")/common.sh"
mkdir -p "$CK/fastsam" "$CK/reid_weights" "$HF_HOME" "$TORCH_HOME" "$YOLO_CONFIG_DIR"
gpu_guard

echo "host     : $(hostname -s), $(date)"
echo "image    : $IMG"
img_exec -- cat /opt/build_info.txt
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
echo

# --- 1. FastSAM-x weights (same file and source as on Marvin) ---
PT=$CK/fastsam/FastSAM-x.pt
if [ ! -s "$PT" ]; then
    img_exec -- wget -q --show-progress --progress=dot:mega -O "$PT.partial" \
        https://github.com/ultralytics/assets/releases/download/v8.3.0/FastSAM-x.pt
    mv "$PT.partial" "$PT"
fi
sha256sum "$PT" | tee "$CK/fastsam/FastSAM-x.pt.sha256"
echo

# --- 2. Export both engines, checkpoints/ mounted where DAAAM looks for it ---
img_exec --gpu --name "daaam-engines-$JOB_ID" -v "$CK:/opt/ros2_ws/src/daaam/checkpoints" -- bash -c '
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
    echo "built:     $(date -u +%Y-%m-%dT%H:%M:%SZ) (on $(hostname -s))"
    echo "gpu:       $(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader)"
    echo "image:     $IMG $(image_id)"
    echo "tensorrt:  $(img_exec -- pip show tensorrt-cu12 2>/dev/null | grep ^Version)"
} > "$CK/ENGINES_INFO.txt"
cat "$CK/ENGINES_INFO.txt"
ls -la "$CK/fastsam" "$CK/reid_weights"
echo
echo "DONE: engines in $CK, $(date)"
