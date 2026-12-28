#!/bin/bash
#SBATCH --job-name=daaam-fastsam-s
#SBATCH --partition=mlgpu_short
#SBATCH --gres=gpu:a40:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out
#
# Lookup-table plan step 0: the smaller segmenter as a sweep option. Downloads FastSAM-s.pt (Ultralytics
# assets v8.3.0, the release FastSAM-x.pt came from) and builds its 640x480 TensorRT engine with DAAAM's own
# scripts/export_fastsam_trt.py inside the image, as slurm/export_engines.sbatch did for FastSAM-x:
#   checkpoints/fastsam/FastSAM-s-640x480.engine   (use: SAM_MODEL=fastsam/FastSAM-s-640x480.engine)
# The FastSAM-x files and ENGINES_INFO.txt are not touched; this engine's record is
# ENGINES_INFO_FastSAM-s.txt. Engines only work on the GPU type and TensorRT version they were built with.
#   sbatch slurm/export_fastsam_s.sbatch   (or: git show <commit>:slurm/export_fastsam_s.sbatch | sbatch)
set -euo pipefail
WS=${WS:-$(ws_find daaam)}
IMG=$(readlink -f "$WS/images/daaam.sif")
CK=$WS/checkpoints
ENGINE=$CK/fastsam/FastSAM-s-640x480.engine
[ -s "$ENGINE" ] && [ "${FORCE:-0}" != "1" ] && { echo "already built: $ENGINE (FORCE=1 rebuilds)"; exit 0; }
export HF_HOME=$WS/cache/huggingface TORCH_HOME=$WS/cache/torch YOLO_CONFIG_DIR=$WS/cache/ultralytics
mkdir -p "$CK/fastsam" "$YOLO_CONFIG_DIR"
echo "job $SLURM_JOB_ID on $(hostname), $(date); image $IMG"
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader

PT=$CK/fastsam/FastSAM-s.pt
if [ ! -s "$PT" ]; then
    wget -q -O "$PT.partial" https://github.com/ultralytics/assets/releases/download/v8.3.0/FastSAM-s.pt
    mv "$PT.partial" "$PT"
fi
sha256sum "$PT" | tee "$PT.sha256"
ls -l "$PT"

apptainer exec --nv --bind "$CK:/opt/ros2_ws/src/daaam/checkpoints" "$IMG" bash -c '
    set -euo pipefail
    cd /opt/ros2_ws/src/daaam
    python3 scripts/export_fastsam_trt.py --model_name FastSAM-s'

test -s "$ENGINE" || { echo "ERROR: $ENGINE was not created"; exit 1; }
{
    echo "built:     $(date -u +%Y-%m-%dT%H:%M:%SZ) (job $SLURM_JOB_ID on $(hostname))"
    echo "engine:    fastsam/FastSAM-s-640x480.engine (from FastSAM-s.pt, $(cut -c1-16 "$PT.sha256"))"
    echo "gpu:       $(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader)"
    echo "image:     $(basename "$IMG")"
    echo "tensorrt:  $(apptainer exec "$IMG" pip show tensorrt-cu12 2>/dev/null | grep ^Version)"
} > "$CK/ENGINES_INFO_FastSAM-s.txt"
cat "$CK/ENGINES_INFO_FastSAM-s.txt"
ls -la "$CK/fastsam"
echo "DONE: $ENGINE, $(date)"
