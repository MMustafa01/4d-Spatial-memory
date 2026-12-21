#!/bin/bash
#SBATCH --job-name=coda-depth
#SBATCH --partition=mlgpu_short
#SBATCH --gres=gpu:a40:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --dependency=singleton
#SBATCH --output=logs/%x-%j.out
#
# Stereo depth for one CODa sequence with FoundationStereo, as in DAAAM RUNNING.md §1.5:
# the DAAAM authors' fork (nicogorlo/FoundationStereo) and its scripts/run_coda_depth_estimation.py.
# Writes <CODA_ROOT_DIR>/3d_raw_estimated/cam0/<seq>/*.png (uint16, mm), which DAAAM-ROS's
# dataloader reads with depth_source:=3d_raw_estimated.
#
# Runs inside the DAAAM image (same torch 2.8 / cu128). The image already has every package
# the script imports except open3d, which goes into a small venv on the workspace that
# reuses the image's packages (--system-site-packages) and may not change their versions.
#
# Deviations from RUNNING.md, both kept small on purpose:
#  - xformers is not installed (XFORMERS_DISABLED=1). RUNNING.md pins xformers 0.0.33,
#    which is built for a newer torch than the image's 2.8. The code falls back to standard
#    attention: same maths, slower and more GPU memory.
#  - flash-attn from requirements.txt is not installed: nothing in the code imports it.
#
# The script skips depth maps that already exist (no --overwrite), so resubmitting after a
# timeout continues where it stopped.
#
# Submit from the repo root on Marvin:
#   mkdir -p logs && sbatch slurm/depth_foundationstereo.sbatch 0
# Segment folder instead of the default CODa root:
#   CODA_ROOT=$WS/data/coda/segments/seq3_9400_11799 sbatch --time=02:00:00 slurm/depth_foundationstereo.sbatch 3

set -euo pipefail
SEQ=${1:-0}
WS=${WS:-$(ws_find daaam)}
IMG=$(readlink -f "$WS/images/daaam.sif")
CODA_ROOT=${CODA_ROOT:-$(cat "$WS/data/coda/CODA_ROOT_DIR.txt")}   # override: a segment folder (scripts/make_coda_segment.py)

FS_REPO=https://github.com/nicogorlo/FoundationStereo.git
FS_COMMIT=132a18ef5af47a27ae99f7f639f7cad3c979eb9b   # master as read on 7 Dec 2026
FS_DIR=$WS/src/FoundationStereo
VENV=$WS/envs/foundationstereo
# Model folder from the FoundationStereo readme ("Model Weights"). It holds both models;
# the script's default (and RUNNING.md's command) uses 11-33-40, the ViT-small one.
WEIGHTS_URL=https://drive.google.com/drive/folders/1VhPebc_mMxWKccrv7pdQLTvXYVcLYpsf
WEIGHTS_DIR=$WS/checkpoints/foundationstereo
CKPT=$WEIGHTS_DIR/11-33-40/model_best_bp2.pth

export TORCH_HOME=$WS/cache/torch      # torch.hub fetches the DINOv2 code here
export HF_HOME=$WS/cache/huggingface
export XFORMERS_DISABLED=1
mkdir -p "$TORCH_HOME" "$HF_HOME" "$WS/src" "$WS/envs" "$WEIGHTS_DIR"

# Every command runs in the image, with the GPU and the workspace visible inside it.
run() { apptainer exec --nv --bind "$WS" "$IMG" "$@"; }

echo "job      : $SLURM_JOB_ID on $(hostname), $(date)"
echo "image    : $IMG"
echo "coda     : $CODA_ROOT (sequence $SEQ)"
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
echo

# --- 1. FoundationStereo code, pinned ---
if [ ! -d "$FS_DIR/.git" ]; then
    git clone "$FS_REPO" "$FS_DIR"
fi
git -C "$FS_DIR" fetch -q origin
git -C "$FS_DIR" checkout -q "$FS_COMMIT"
echo "FoundationStereo @ $(git -C "$FS_DIR" rev-parse HEAD)"
# core/ and core/utils/ have no __init__.py, so Python treats them as namespace packages,
# and a regular package always wins over those: the image's perception_models (DAAAM's
# PE-Core) installs a top-level `core`. Empty __init__.py files make FoundationStereo's own
# core a regular package, and PYTHONPATH (step 4) puts it first. No code is changed.
touch "$FS_DIR/core/__init__.py" "$FS_DIR/core/utils/__init__.py"

# --- 2. venv with the two missing packages on top of the image's packages ---
# Every third-party import of the script, Utils.py, core/ and depth_anything/ was checked
# against the image (7 Dec 2026): only open3d and trimesh are missing.
if [ ! -f "$VENV/.ready" ]; then
    rm -rf "$VENV"
    # --without-pip: the image has no ensurepip; the image's pip works inside the venv.
    run python3 -m venv --system-site-packages --without-pip "$VENV"
    # Constraints = the image's exact versions, so nothing the image has gets replaced.
    run python3 -m pip freeze | grep -E '^[A-Za-z0-9_.-]+==' > "$VENV/constraints.txt"
    touch "$VENV/.ready"
fi
# No-op when already installed.
run "$VENV/bin/python" -m pip install -q --no-cache-dir -c "$VENV/constraints.txt" open3d trimesh
run "$VENV/bin/python" -c "import open3d, trimesh, torch; print('open3d', open3d.__version__, '| trimesh', trimesh.__version__, '| torch', torch.__version__)"

# --- 3. Weights (Google Drive, via gdown from the image) ---
if [ ! -s "$CKPT" ]; then
    run gdown --folder "$WEIGHTS_URL" -O "$WEIGHTS_DIR"
fi
test -s "$CKPT" || { echo "ERROR: $CKPT missing after download (Google Drive may block automated downloads; download the 11-33-40 folder by hand into $WEIGHTS_DIR)"; exit 1; }
test -s "$(dirname "$CKPT")/cfg.yaml" || { echo "ERROR: cfg.yaml missing next to $CKPT"; exit 1; }
sha256sum "$CKPT"
echo

# --- 4. Depth estimation ---
OUT=$CODA_ROOT/3d_raw_estimated/cam0/$SEQ
N_IN=$(find "$CODA_ROOT/2d_rect/cam0/$SEQ" -name '*.png' | wc -l)
# A previous job may have been killed by its time limit while writing a PNG; the script
# would skip that file as done. Drop the newest one (costs one frame, ~3 s).
NEWEST=$(ls -t "$OUT"/*.png 2>/dev/null | head -1 || true)
if [ -n "$NEWEST" ]; then
    echo "removing newest depth map (may be cut off by an earlier time limit): $(basename "$NEWEST")"
    rm -f "$NEWEST"
fi
echo "input frames: $N_IN, already done: $(find "$OUT" -name '*.png' 2>/dev/null | wc -l)"
START=$(date +%s)
# PYTHONPATH puts FoundationStereo's own core/ first: the script only appends its repo to
# sys.path, and the image's perception_models (DAAAM's PE-Core) also installs a top-level
# `core` package, which would otherwise be found first.
run bash -c "cd '$FS_DIR' && PYTHONPATH='$FS_DIR' '$VENV/bin/python' scripts/run_coda_depth_estimation.py \
    --dataset_folder '$CODA_ROOT' --sequence_id '$SEQ' --ckpt_dir '$CKPT'"
echo "depth estimation took $(( ($(date +%s) - START) / 60 )) min"

# --- 5. Check and record ---
# Every depth map must decode; unreadable ones are deleted so a resubmission redoes them.
N_BAD=$(run python3 -c "
import cv2, glob, os, sys
bad = [f for f in glob.glob(sys.argv[1] + '/*.png') if cv2.imread(f, cv2.IMREAD_UNCHANGED) is None]
for f in bad:
    print('unreadable, deleted:', f, file=sys.stderr); os.remove(f)
print(len(bad))" "$OUT")
echo "unreadable depth maps: $N_BAD"
N_OUT=$(find "$OUT" -name '*.png' | wc -l)
echo "depth maps: $N_OUT of $N_IN"
{
    echo "built:      $(date -u +%Y-%m-%dT%H:%M:%SZ) (job $SLURM_JOB_ID on $(hostname))"
    echo "gpu:        $(nvidia-smi --query-gpu=name --format=csv,noheader)"
    echo "image:      $(basename "$IMG")"
    echo "code:       $FS_REPO @ $FS_COMMIT"
    echo "checkpoint: 11-33-40/model_best_bp2.pth, sha256 $(sha256sum "$CKPT" | cut -d' ' -f1)"
    echo "xformers:   disabled"
    echo "frames:     $N_OUT of $N_IN (all decode)"
} > "$CODA_ROOT/3d_raw_estimated/INFO_seq$SEQ.txt"
cat "$CODA_ROOT/3d_raw_estimated/INFO_seq$SEQ.txt"
[ "$N_OUT" -eq "$N_IN" ] || { echo "ERROR: not all frames have depth; resubmit to continue"; exit 1; }

echo
echo "DONE: depth for CODa sequence $SEQ in $OUT, $(date)"
