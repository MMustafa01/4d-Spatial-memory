#!/bin/bash
#SBATCH --job-name=tracker-compare
#SBATCH --partition=mlgpu_short
#SBATCH --gres=gpu:a40:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out
#
# Tracker comparison on a CODa clip: scripts/trackers/track_compare.py (what it measures: see its header). Default:
# sequence 4, frames 6630-7029, the longest stretch with 3D box labels. Needs slurm/tracker_setup.sbatch done.
# Results: $WS/runs/<date>_trackers_seq<N>_<first>+<count>_<job>/out/, written after every method and interval, so a
# timeout keeps the finished ones.
#   C=$(git rev-parse origin/feature/tracker-comparison)
#   git show $C:slurm/tracker_compare.sbatch | REPO_COMMIT=$C sbatch
# Options (env): SEQ, FIRST, COUNT, CODA_ROOT, BOXES, METHODS="botsort warp dino sam1k sam21", INTERVALS="6 12 24".
# Short trial first: COUNT=48 INTERVALS=12.
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
REPO_DIR=$(git rev-parse --show-toplevel)
REPO_COMMIT=${REPO_COMMIT:-$(git -C "$REPO_DIR" rev-parse HEAD)}
WS=${WS:-$(ws_find daaam)}
IMG=$(readlink -f "$WS/images/daaam.sif")
SAM1K=$WS/pyext/sam1k-3486a2c
PYEXT=$WS/pyext/$(basename "$IMG" .sif)
CK=$WS/checkpoints
SEQ=${SEQ:-4}; FIRST=${FIRST:-6630}; COUNT=${COUNT:-400}
METHODS=${METHODS:-botsort warp dino sam1k}; INTERVALS=${INTERVALS:-6 12 24}
CODA_ROOT=${CODA_ROOT:-$WS/data/coda/baseline/seq$SEQ}
BOXES=${BOXES:-$WS/data/coda/seq${SEQ}_raw/3d_bbox/os1/$SEQ}
for f in "$SAM1K/BUILD_INFO.txt" "$CK/sam2/sam2.1_hiera_base_plus.pt" "$CK/fastsam/FastSAM-x-640x480.engine" \
         "$CK/reid_weights/clip_general.engine" "$BOXES/3d_bbox_os1_${SEQ}_$FIRST.json"; do
    test -s "$f" || { echo "ERROR: missing $f (slurm/tracker_setup.sbatch done?)"; exit 1; }
done
RUN_DIR=$WS/runs/$(date +%Y%m%d_%H%M)_trackers_seq${SEQ}_${FIRST}+${COUNT}_${SLURM_JOB_ID}
P=$RUN_DIR/provenance
TMP=/tmp/${USER}_trackers_${SLURM_JOB_ID}
mkdir -p "$RUN_DIR/out" "$P" "$TMP/output"
trap 'rm -rf "$TMP"; kill ${SMI_PID:-0} 2>/dev/null || true' EXIT
echo "$REPO_COMMIT" > "$P/repo_commit.txt"
for f in scripts/trackers/track_core.py scripts/trackers/track_compare.py slurm/tracker_compare.sbatch; do
    git -C "$REPO_DIR" show "$REPO_COMMIT:$f" > "$P/$(basename "$f")"
done
cp "$SAM1K/BUILD_INFO.txt" "$P/sam1k_BUILD_INFO.txt"
cp "$CK/ENGINES_INFO.txt" "$P/"
cp "$CODA_ROOT/FOLDER_INFO.txt" "$P/" 2>/dev/null || true
echo "job $SLURM_JOB_ID on $(hostname), $(date); repo $REPO_COMMIT; image $IMG"
echo "seq $SEQ frames $FIRST+$COUNT; methods $METHODS; intervals $INTERVALS; run dir $RUN_DIR"
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used,power.draw --format=csv -l 1 > "$RUN_DIR/gpu.csv" &
SMI_PID=$!

export WS SAM1K PYEXT CODA_ROOT BOXES SEQ FIRST COUNT METHODS INTERVALS P RUN_DIR TMP
export HF_HOME=$WS/cache/huggingface TORCH_HOME=$WS/cache/torch HF_HUB_OFFLINE=1
START=$(date +%s)
set +e
apptainer exec --nv --bind "$WS" --bind "$TMP" --bind "$CK:/opt/ros2_ws/src/daaam/checkpoints" \
    --bind "$TMP/output:/opt/ros2_ws/src/daaam/output" "$IMG" bash -c '
set -euo pipefail
export PYTHONPATH=$SAM1K:$PYEXT:${PYTHONPATH:-} TMPDIR=$TMP
# SAM1K relies on this allocator setting, and it only works if set before the first use of the GPU.
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd /opt/ros2_ws/src/daaam
read -ra M <<< "$METHODS"; read -ra I <<< "$INTERVALS"
python3 "$P/track_compare.py" "$CODA_ROOT" --seq "$SEQ" --first "$FIRST" --count "$COUNT" --boxes "$BOXES" \
    --out "$RUN_DIR/out" --sam-checkpoint checkpoints/sam2/sam2.1_hiera_base_plus.pt \
    --methods "${M[@]}" --intervals "${I[@]}"
' > "$RUN_DIR/compare.log" 2>&1
RC=$?
set -e
echo "exit code $RC, wall time $(( ($(date +%s) - START) / 60 )) min"
grep -E "annotated|FastSAM:|ms/frame|DONE|ERROR" "$RUN_DIR/compare.log" || true
[ "$RC" = 0 ] || { tail -60 "$RUN_DIR/compare.log"; exit 1; }
echo "DONE: $RUN_DIR, $(date)"
