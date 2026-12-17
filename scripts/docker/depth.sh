#!/bin/bash
# Docker counterpart of slurm/depth_foundationstereo.sbatch: stereo depth for one CODa sequence
# with FoundationStereo, as in DAAAM RUNNING.md §1.5 (the DAAAM authors' fork, pinned), written to
# <CODA_ROOT>/3d_raw_estimated/cam0/<seq>/*.png (uint16, mm) for depth_source:=3d_raw_estimated.
# Same deviations as the sbatch (xformers and flash-attn not installed; see its header).
# ~2.6 s per frame on an A40. Skips depth maps that exist, so a rerun continues.
#
#   CODA_ROOT=$WS/data/coda/segments/seq3_9400_11799 scripts/docker/bg.sh scripts/docker/depth.sh 3
# Whole sequence: CODA_ROOT = the folder holding 2d_rect/ (coda_extract.sh prints it).
# SETUP_ONLY=1: steps 1-3 only (code, venv, weights; no CODa data needed), e.g. while the
# CODa download is still running.
set -euo pipefail
. "$(dirname "$0")/common.sh"
SEQ=${1:?usage: CODA_ROOT=<folder> depth.sh <seq>}
SETUP_ONLY=${SETUP_ONLY:-0}
[ "$SETUP_ONLY" = 1 ] || CODA_ROOT=${CODA_ROOT:?set CODA_ROOT (segment folder, or the CODa root of a whole sequence)}

FS_REPO=https://github.com/nicogorlo/FoundationStereo.git
FS_COMMIT=132a18ef5af47a27ae99f7f639f7cad3c979eb9b   # as on Marvin (master on 7 Dec 2026)
FS_DIR=$WS/src/FoundationStereo
VENV=$WS/envs/foundationstereo
# Model folder from the FoundationStereo readme ("Model Weights"); 11-33-40 = ViT-small,
# the script's default and RUNNING.md's choice.
WEIGHTS_URL=https://drive.google.com/drive/folders/1VhPebc_mMxWKccrv7pdQLTvXYVcLYpsf
WEIGHTS_DIR=$CK/foundationstereo
CKPT=$WEIGHTS_DIR/11-33-40/model_best_bp2.pth
export XFORMERS_DISABLED=1
mkdir -p "$TORCH_HOME" "$HF_HOME" "$WS/src" "$WS/envs" "$WEIGHTS_DIR"
gpu_guard

run()     { img_exec -- "$@"; }
run_gpu() { img_exec --gpu --name "daaam-depth-$JOB_ID" -- "$@"; }

echo "host     : $(hostname -s), $(date)"
echo "image    : $IMG"
echo "coda     : ${CODA_ROOT:-(setup only)} (sequence $SEQ)"
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
echo

# --- 1. FoundationStereo code, pinned ---
[ -d "$FS_DIR/.git" ] || git clone "$FS_REPO" "$FS_DIR"
git -C "$FS_DIR" fetch -q origin
git -C "$FS_DIR" checkout -q "$FS_COMMIT"
echo "FoundationStereo @ $(git -C "$FS_DIR" rev-parse HEAD)"
# Namespace-package clash with the image's perception_models `core` (see the sbatch): empty
# __init__.py files make FoundationStereo's core a regular package. No code is changed.
touch "$FS_DIR/core/__init__.py" "$FS_DIR/core/utils/__init__.py"

# --- 2. venv with open3d + trimesh on top of the image's packages ---
if [ ! -f "$VENV/.ready" ]; then
    rm -rf "$VENV"
    run python3 -m venv --system-site-packages --without-pip "$VENV"
    run python3 -m pip freeze | grep -E '^[A-Za-z0-9_.-]+==' > "$VENV/constraints.txt"
    touch "$VENV/.ready"
fi
run "$VENV/bin/python" -m pip install -q --no-cache-dir -c "$VENV/constraints.txt" open3d trimesh
run "$VENV/bin/python" -c "import open3d, trimesh, torch; print('open3d', open3d.__version__, '| trimesh', trimesh.__version__, '| torch', torch.__version__)"

# --- 3. Weights (Google Drive, via gdown from the image) ---
[ -s "$CKPT" ] || run gdown --folder "$WEIGHTS_URL" -O "$WEIGHTS_DIR"
test -s "$CKPT" || { echo "ERROR: $CKPT missing after download (Google Drive may block automated downloads; download the 11-33-40 folder by hand into $WEIGHTS_DIR)"; exit 1; }
test -s "$(dirname "$CKPT")/cfg.yaml" || { echo "ERROR: cfg.yaml missing next to $CKPT"; exit 1; }
sha256sum "$CKPT"
echo
[ "$SETUP_ONLY" = 1 ] && { echo "SETUP_ONLY: FoundationStereo ready, $(date)"; exit 0; }

# --- 4. Depth estimation ---
OUT=$CODA_ROOT/3d_raw_estimated/cam0/$SEQ
N_IN=$(find "$CODA_ROOT/2d_rect/cam0/$SEQ" -name '*.png' | wc -l)
# An earlier run may have been stopped while writing a PNG, which the script would skip as
# done: drop the newest one (costs one frame).
NEWEST=$(ls -t "$OUT"/*.png 2>/dev/null | head -1 || true)
if [ -n "$NEWEST" ]; then
    echo "removing newest depth map (may be cut off by an earlier stop): $(basename "$NEWEST")"
    rm -f "$NEWEST"
fi
echo "input frames: $N_IN, already done: $(find "$OUT" -name '*.png' 2>/dev/null | wc -l)"
START=$(date +%s)
run_gpu bash -c "cd '$FS_DIR' && PYTHONPATH='$FS_DIR' '$VENV/bin/python' scripts/run_coda_depth_estimation.py \
    --dataset_folder '$CODA_ROOT' --sequence_id '$SEQ' --ckpt_dir '$CKPT'"
MIN=$(( ($(date +%s) - START) / 60 ))
echo "depth estimation took $MIN min"

# --- 5. Check and record ---
N_BAD=$(run python3 -c "
import cv2, glob, os, sys
bad = [f for f in glob.glob(sys.argv[1] + '/*.png') if cv2.imread(f, cv2.IMREAD_UNCHANGED) is None]
for f in bad:
    print('unreadable, deleted:', f, file=sys.stderr); os.remove(f)
print(len(bad))" "$OUT")
echo "unreadable depth maps: $N_BAD"
N_OUT=$(find "$OUT" -name '*.png' | wc -l)
echo "depth maps: $N_OUT of $N_IN"
# INFO_seq<N>.txt marks the depth as complete (build_bag and run check for it): only then.
[ "$N_OUT" -eq "$N_IN" ] || { echo "ERROR: depth incomplete; rerun to continue"; exit 1; }
{
    echo "built:      $(date -u +%Y-%m-%dT%H:%M:%SZ) (on $(hostname -s), docker)"
    echo "gpu:        $(nvidia-smi --query-gpu=name --format=csv,noheader)"
    echo "image:      $IMG $(image_id)"
    echo "code:       $FS_REPO @ $FS_COMMIT"
    echo "checkpoint: 11-33-40/model_best_bp2.pth, sha256 $(sha256sum "$CKPT" | cut -d' ' -f1)"
    echo "xformers:   disabled"
    echo "frames:     $N_OUT of $N_IN (all decode); last run $MIN min"
} > "$CODA_ROOT/3d_raw_estimated/INFO_seq$SEQ.txt"
cat "$CODA_ROOT/3d_raw_estimated/INFO_seq$SEQ.txt"
