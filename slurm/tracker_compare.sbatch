#!/bin/bash
#SBATCH --job-name=tracker-compare
#SBATCH --account=ag_ifi_blum
#SBATCH --partition=mlgpu_short
#SBATCH --gres=gpu:a40:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out
#
# Tracker comparison on a CODa clip: scripts/trackers/track_compare.py (what it measures: see its header). Default:
# sequence 4, frames 6630-7029, the longest stretch with 3D box labels. Needs slurm/tracker_setup.sbatch done, and for
# the method sam31 slurm/sam3_setup.sbatch (on feature/sam3-masklets; done 28 Dec), for vimo* scripts/trackers/
# get_vimo.sh.
# Results: $WS/runs/<date>_trackers_seq<N>_<first>+<count>_<job>/out/, written after every method and interval, so a
# timeout keeps the finished ones.
#   C=$(git rev-parse origin/feature/tracker-comparison)
#   git show $C:slurm/tracker_compare.sbatch | REPO_COMMIT=$C sbatch
# Options (env): SEQ, FIRST, COUNT, CODA_ROOT, BOXES, INTERVALS="6 12 24",
#   METHODS="botsort botsort_noreid warp dino sam1k sam21 sam31 vimo vimo_1024 vimo_fp32",
#   SAVE_LABELS=1 (every frame's masks and points for scripts/trackers/visualize.py; short clips only).
# Short trial first: COUNT=48 INTERVALS=12. Frames without 3D box labels: BOXES=none (costs and outline scores only).
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
REPO_DIR=$(git rev-parse --show-toplevel)
REPO_COMMIT=${REPO_COMMIT:-$(git -C "$REPO_DIR" rev-parse HEAD)}
WS=${WS:-$(ws_find daaam)}
IMG=$(readlink -f "$WS/images/daaam.sif")
SAM1K=$WS/pyext/sam1k-3486a2c
SAM3=$WS/pyext/sam3-8a0d491
VIMO=$WS/pyext/vimo-6116265
PYEXT=$WS/pyext/$(basename "$IMG" .sif)
CK=$WS/checkpoints
SEQ=${SEQ:-4}; FIRST=${FIRST:-6630}; COUNT=${COUNT:-400}
METHODS=${METHODS:-botsort botsort_noreid warp dino sam1k sam31}; INTERVALS=${INTERVALS:-6 12 24}
CODA_ROOT=${CODA_ROOT:-$WS/data/coda/baseline/seq$SEQ}
BOXES=${BOXES:-$WS/data/coda/seq${SEQ}_raw/3d_bbox/os1/$SEQ}
for f in "$SAM1K/BUILD_INFO.txt" "$CK/sam2/sam2.1_hiera_base_plus.pt" "$CK/fastsam/FastSAM-x-640x480.engine" \
         "$CK/reid_weights/clip_general.engine"; do
    test -s "$f" || { echo "ERROR: missing $f (slurm/tracker_setup.sbatch done?)"; exit 1; }
done
[ "$BOXES" = none ] || test -s "$BOXES/3d_bbox_os1_${SEQ}_$FIRST.json" \
    || { echo "ERROR: no labels for frame $FIRST in $BOXES (BOXES=none to run without them)"; exit 1; }
if [[ " $METHODS " == *" sam31 "* ]]; then
    ls "$SAM3/BUILD_INFO.txt" "$WS"/cache/huggingface/hub/models--facebook--sam3.1/snapshots/*/sam3.1_multiplex.pt \
        > /dev/null || { echo "ERROR: SAM 3.1 or its checkpoint is missing (slurm/sam3_setup.sbatch)"; exit 1; }
fi
if [[ " $METHODS" == *" vimo"* ]]; then
    for f in "$VIMO/BUILD_INFO.txt" "$CK/vimo/student_tapnextpp.safetensors"; do
        test -s "$f" || { echo "ERROR: missing $f (scripts/trackers/get_vimo.sh)"; exit 1; }
    done
fi
RUN_DIR=$WS/runs/$(date +%Y%m%d_%H%M)_trackers_seq${SEQ}_${FIRST}+${COUNT}_${SLURM_JOB_ID}
P=$RUN_DIR/provenance
TMP=/tmp/${USER}_trackers_${SLURM_JOB_ID}
mkdir -p "$RUN_DIR/out" "$P" "$TMP/output"
trap 'rm -rf "$TMP"; kill ${SMI_PID:-0} 2>/dev/null || true' EXIT
echo "$REPO_COMMIT" > "$P/repo_commit.txt"
for f in scripts/trackers/{track_core,track_compare,point_masks}.py slurm/tracker_compare.sbatch; do
    git -C "$REPO_DIR" show "$REPO_COMMIT:$f" > "$P/$(basename "$f")"
done
cp "$SAM1K/BUILD_INFO.txt" "$P/sam1k_BUILD_INFO.txt"
cp "$SAM3/BUILD_INFO.txt" "$P/sam3_BUILD_INFO.txt" 2>/dev/null || true
cp "$VIMO/BUILD_INFO.txt" "$P/vimo_BUILD_INFO.txt" 2>/dev/null || true
cp "$CK/ENGINES_INFO.txt" "$P/"
cp "$CODA_ROOT/FOLDER_INFO.txt" "$P/" 2>/dev/null || true
echo "job $SLURM_JOB_ID on $(hostname), $(date); repo $REPO_COMMIT; image $IMG"
echo "seq $SEQ frames $FIRST+$COUNT; methods $METHODS; intervals $INTERVALS; run dir $RUN_DIR"
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used,power.draw --format=csv -l 1 > "$RUN_DIR/gpu.csv" &
SMI_PID=$!

SAVE_LABELS=${SAVE_LABELS:-}
export WS SAM1K SAM3 VIMO SAVE_LABELS PYEXT CODA_ROOT BOXES SEQ FIRST COUNT METHODS INTERVALS P RUN_DIR TMP
export HF_HOME=$WS/cache/huggingface TORCH_HOME=$WS/cache/torch HF_HUB_OFFLINE=1
export VIMO_WEIGHTS=/opt/ros2_ws/src/daaam/checkpoints/vimo
START=$(date +%s)
set +e
apptainer exec --nv --bind "$WS" --bind "$TMP" --bind "$CK:/opt/ros2_ws/src/daaam/checkpoints" \
    --bind "$TMP/output:/opt/ros2_ws/src/daaam/output" "$IMG" bash -c '
set -euo pipefail
export PYTHONPATH=$SAM1K:$PYEXT:$SAM3:$VIMO:${PYTHONPATH:-} TMPDIR=$TMP
# SAM1K relies on this allocator setting, and it only works if set before the first use of the GPU.
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd /opt/ros2_ws/src/daaam
read -ra M <<< "$METHODS"; read -ra I <<< "$INTERVALS"
B=(); [ "$BOXES" = none ] || B=(--boxes "$BOXES")
python3 "$P/track_compare.py" "$CODA_ROOT" --seq "$SEQ" --first "$FIRST" --count "$COUNT" "${B[@]}" \
    --out "$RUN_DIR/out" --sam-checkpoint checkpoints/sam2/sam2.1_hiera_base_plus.pt \
    --methods "${M[@]}" --intervals "${I[@]}" ${SAVE_LABELS:+--save-labels}
' > "$RUN_DIR/compare.log" 2>&1
RC=$?
set -e
echo "exit code $RC, wall time $(( ($(date +%s) - START) / 60 )) min"
grep -E "annotated|FastSAM:|own masks|ms/frame|DONE|ERROR" "$RUN_DIR/compare.log" || true
[ "$RC" = 0 ] || { tail -60 "$RUN_DIR/compare.log"; exit 1; }
echo "DONE: $RUN_DIR, $(date)"
