#!/bin/bash
#SBATCH --job-name=daaam-run
#SBATCH --partition=mlgpu_short
#SBATCH --gres=gpu:a40:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=01:30:00
#SBATCH --dependency=singleton
#SBATCH --output=logs/%x-%j.out
#
# Reference run: unmodified DAAAM (the image's copy, commit in build_info) on one CODa
# sequence, headless. The ROS part is scripts/reference_run_inner.sh, run inside the image.
# Needs: image, engines (export_engines.sbatch), CODa + depth (download_coda, depth_foundationstereo),
# and the bag + model downloads from build_bag.sbatch (CPU), so the GPU time is only the run itself.
# 1:30 h is a first-run guess (model load + 14 min playback for seq 0 + shutdown); a time-limit
# kill loses the scene graph (DAAAM writes it at shutdown), so shorten only after a real timing.
#
# Each run gets its own folder $WS/runs/<date>_seq<N>_<jobid>/ with:
#   output/        DAAAM's output dir (dsg.json, corrections.yaml, performance_statistics.csv, logs/ ...)
#   hydra/         Hydra's log_path output
#   outputs_bag/   recorded output topics, only with RECORD_OUTPUTS=1 (off by default: with the
#                  queue fix Hydra publishes its full scene graph per frame, 478 GB in run 29640567)
#   gpu.csv        GPU utilisation/memory once per second (for GPU-seconds)
#   logs/          launch, play, record, dataloader logs
#   provenance/    commits, image build info, engine info, depth info, config snapshot
#
# Submit from the repo root on Marvin:
#   mkdir -p logs
#   BAG=$(sbatch --parsable slurm/build_bag.sbatch 0)
#   sbatch --dependency=afterok:$BAG slurm/reference_run.sbatch 0
# Slower playback (bag already built):  PLAY_RATE=0.5 sbatch slurm/reference_run.sbatch 0
# Queues raised as in DAAAM RUNNING.md:  QUEUE_FIX=1 PLAY_RATE=0.5 sbatch slurm/reference_run.sbatch 0
# Segment folder (CODA_ROOT, BAG_DIR as in build_bag.sbatch; RUN_TAG names the run dir):
#   RUN_TAG=_seg9400-11799 QUEUE_FIX=1 PLAY_RATE=<rate> sbatch --time=01:00:00 slurm/reference_run.sbatch 3
# Some frames of a whole-sequence bag (A-B, both included):
#   PLAY_FRAMES=9400-11799 QUEUE_FIX=1 CODA_ROOT=<whole sequence> sbatch --time=01:00:00 slurm/reference_run.sbatch 3
# (1:30 h covers 0.5x on seq 0: ~27 min playback; at lower rates raise --time.)

set -euo pipefail
SEQ=${1:-0}
cd "$SLURM_SUBMIT_DIR"
REPO_DIR=$(git rev-parse --show-toplevel)
cd "$REPO_DIR"
if [ -n "$(git status --porcelain)" ]; then
    echo "ERROR: uncommitted changes in $REPO_DIR (commit and push on the laptop, then git pull):"
    git status --short; exit 1
fi

WS=${WS:-$(ws_find daaam)}
IMG=$(readlink -f "$WS/images/daaam.sif")
CODA_ROOT=${CODA_ROOT:-$(cat "$WS/data/coda/CODA_ROOT_DIR.txt")}   # override: a segment folder (scripts/make_coda_segment.py)
CK=$WS/checkpoints
PLAY_RATE=${PLAY_RATE:-1}
RATE_TAG=; [ "$PLAY_RATE" = "1" ] || RATE_TAG=_rate${PLAY_RATE}
PLAY_FRAMES=${PLAY_FRAMES:-}
FRAME_TAG=; [ -z "$PLAY_FRAMES" ] || FRAME_TAG=_frames$PLAY_FRAMES
[[ "$PLAY_FRAMES" =~ ^([0-9]+-[0-9]+)?$ ]] || { echo "ERROR: PLAY_FRAMES=$PLAY_FRAMES (use A-B, e.g. 9400-11799)"; exit 1; }
# QUEUE_FIX=1: bind dev/overrides/ over the image's copies to raise the input queues as DAAAM
# RUNNING.md describes (public DAAAM-ROS b809646 keeps 10): DAAAM subscribers + synchroniser 100,
# Hydra receiver 200. Config/queue sizes only, no change to DAAAM's logic. See overrides/README.md.
QUEUE_FIX=${QUEUE_FIX:-0}
Q_TAG=; EXTRA_BINDS=()
if [ "$QUEUE_FIX" = "1" ]; then
    Q_TAG=_q100
    EXTRA_BINDS=(--bind "$REPO_DIR/overrides/daaam_node.py:/opt/ros2_ws/src/daaam_ros/src/daaam_ros/nodes/daaam_node.py"
                 --bind "$REPO_DIR/overrides/coda_dataset_input_config.yaml:/opt/ros2_ws/src/daaam_ros/config/hydra_ros_config/coda_dataset_input_config.yaml")
fi
RUN_DIR=$WS/runs/$(date +%Y%m%d_%H%M)_seq${SEQ}${RUN_TAG:-}${FRAME_TAG}${RATE_TAG}${Q_TAG}_${SLURM_JOB_ID}
BAG_DIR=${BAG_DIR:-$WS/data/coda/bags/coda_${SEQ}_with_depth}

# Inputs must exist before we hold a GPU for hours.
for f in "$CK/fastsam/FastSAM-x-640x480.engine" "$CK/reid_weights/clip_general.engine" \
         "$CODA_ROOT/3d_raw_estimated/INFO_seq$SEQ.txt" "$BAG_DIR/metadata.yaml"; do
    test -s "$f" || { echo "ERROR: missing $f (bag: run slurm/build_bag.sbatch first)"; exit 1; }
done

mkdir -p "$RUN_DIR"/{output,hydra,logs,provenance}
export HF_HOME=$WS/cache/huggingface TORCH_HOME=$WS/cache/torch XDG_CACHE_HOME=$WS/cache   # as in build_bag.sbatch
export RUN_DIR BAG_DIR CODA_ROOT SEQ PLAY_RATE PLAY_FRAMES RECORD_OUTPUTS=${RECORD_OUTPUTS:-0}
export ROS_LOG_DIR=$RUN_DIR/logs/ros
# GPU nodes are shared: own DDS domain per job (the image also limits discovery to localhost).
export ROS_DOMAIN_ID=$(( SLURM_JOB_ID % 100 + 1 ))

echo "job      : $SLURM_JOB_ID on $(hostname), $(date)"
echo "image    : $IMG"
echo "run dir  : $RUN_DIR"
echo "sequence : $SEQ, frames ${PLAY_FRAMES:-all}, playback ${PLAY_RATE}x, queue fix ${QUEUE_FIX}, ROS_DOMAIN_ID=$ROS_DOMAIN_ID"
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader

# --- Provenance ---
P=$RUN_DIR/provenance
git rev-parse HEAD > "$P/repo_commit.txt"
echo "$PLAY_RATE" > "$P/play_rate.txt"
echo "$QUEUE_FIX" > "$P/queue_fix.txt"
[ "$QUEUE_FIX" = "1" ] && cp -r "$REPO_DIR/overrides" "$P/overrides"
cp "$WS/images/$(basename "$IMG" .sif).build_info.txt" "$P/" 2>/dev/null || true
cp "$WS/images/$(basename "$IMG" .sif).repos.lock.yaml" "$P/" 2>/dev/null || true
cp "$CK/ENGINES_INFO.txt" "$P/"
cp "$CODA_ROOT/3d_raw_estimated/INFO_seq$SEQ.txt" "$P/depth_INFO.txt"
printf "CODA_ROOT=%s\nBAG_DIR=%s\n" "$CODA_ROOT" "$BAG_DIR" > "$P/data_paths.txt"
[ -f "$CODA_ROOT/SEGMENT_INFO.txt" ] && cp "$CODA_ROOT/SEGMENT_INFO.txt" "$P/"
# cp -rL: daaam_ros is a colcon symlink-install, plain cp kept links into the image (22 dangling).
# Taken with the same binds as the run, so it shows the queue settings actually used.
apptainer exec --bind "$WS" "${EXTRA_BINDS[@]}" "$IMG" bash -c 'cp -rL /opt/ros2_ws/src/daaam/config "$0/daaam_config" &&
    cp -rL "$(ros2 pkg prefix daaam_ros)/share/daaam_ros/config" "$0/daaam_ros_config" &&
    cp -rL "$(ros2 pkg prefix daaam_ros)/share/daaam_ros/launch" "$0/daaam_ros_launch" &&
    cp -L "$(ros2 pkg prefix daaam_ros)/lib/daaam_ros/daaam_node.py" "$0/daaam_node.py"' "$P"

# --- GPU log, once per second, for the whole job ---
nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used,power.draw --format=csv -l 1 > "$RUN_DIR/gpu.csv" &
SMI_PID=$!
trap 'kill $SMI_PID 2>/dev/null || true' EXIT

# --- Run (inside the image) ---
# Binds: workspace (data, caches, run dir), checkpoints and output at the paths DAAAM
# resolves relative to its package (ROOT_DIR/checkpoints, ROOT_DIR/output).
START=$(date +%s)
apptainer exec --nv \
    --bind "$WS" \
    --bind "$CK:/opt/ros2_ws/src/daaam/checkpoints" \
    --bind "$RUN_DIR/output:/opt/ros2_ws/src/daaam/output" \
    "${EXTRA_BINDS[@]}" \
    "$IMG" bash "$REPO_DIR/scripts/reference_run_inner.sh"
echo "pipeline wall time: $(( ($(date +%s) - START) / 60 )) min"

# --- Check outputs ---
echo
echo "outputs:"
find "$RUN_DIR/output" -maxdepth 3 \( -name 'dsg*.json' -o -name '*.yaml' -o -name '*.csv' \) -printf '  %8k KB  %P\n' | sort -k3
du -sh "$RUN_DIR"/* 2>/dev/null
DSG=$(find "$RUN_DIR/output" -name 'dsg.json' | head -1)
[ -n "$DSG" ] || { echo "ERROR: no dsg.json written; see $RUN_DIR/logs/launch.log"; exit 1; }

echo
echo "DONE: $RUN_DIR, $(date)"
