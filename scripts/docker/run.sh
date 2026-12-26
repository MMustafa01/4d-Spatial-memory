#!/bin/bash
# Docker counterpart of slurm/reference_run.sbatch: unmodified DAAAM (the image's copy, commit in
# build_info) on one CODa sequence or segment, or on EGG, headless, with the same knobs, run-folder layout and
# provenance. The ROS part is scripts/reference_run_inner.sh, run inside the image.
# Needs: image (build_image.sh), engines (export_engines.sh), depth (depth.sh), bag (build_bag.sh).
#
#   RUN_TAG=_seg9400-11799 QUEUE_FIX=1 \
#   CODA_ROOT=$WS/data/coda/segments/seq3_9400_11799 \
#   BAG_DIR=$WS/data/coda/bags/coda_3_seg9400-11799_with_depth \
#       scripts/docker/bg.sh scripts/docker/run.sh 3
#   PLAY_FRAMES=9400-11799 QUEUE_FIX=1 CODA_ROOT=<whole sequence> scripts/docker/bg.sh scripts/docker/run.sh 3
#   DATASET=egg QUEUE_FIX=1 scripts/docker/bg.sh scripts/docker/run.sh      # bag: build_egg_bag.sh
# Knobs as in the sbatch: PLAY_RATE (default 1), PLAY_FRAMES (A-B, both included; default: the whole bag),
# QUEUE_FIX (0/1), RUN_TAG, RECORD_OUTPUTS (default 0: Hydra publishes its full scene graph per frame,
# 478 GB in one seq-0 run).
#
# Run folder $WS/runs/<date>_seq<N><tag>_<host>-<time>/ (EGG: <date>_egg<tag>_...) with output/, hydra/, logs/, gpu.csv,
# provenance/ (as on Marvin) plus provenance/machine.txt: timings from different machines are
# not comparable, so every run records where it ran.
set -euo pipefail
. "$(dirname "$0")/common.sh"
cd "$REPO_DIR"
require_clean_repo

DATASET=${DATASET:-coda}
case "$DATASET" in
coda)
    SEQ=${1:?usage: [CODA_ROOT=...] [BAG_DIR=...] run.sh <seq>, or DATASET=egg run.sh}
    CODA_ROOT=${CODA_ROOT:?set CODA_ROOT (segment folder, or the CODa root of a whole sequence)}
    BAG_DIR=${BAG_DIR:-$WS/data/coda/bags/coda_${SEQ}_with_depth}
    INPUT_INFO=$CODA_ROOT/3d_raw_estimated/INFO_seq$SEQ.txt; INFO_NAME=depth_INFO.txt
    NAME_TAG=seq$SEQ; INPUT_CONFIG=coda_dataset_input_config.yaml; BAG_SCRIPT=build_bag.sh ;;
egg)
    [ $# -eq 0 ] || { echo "ERROR: DATASET=egg takes no sequence number"; exit 1; }
    BAG_DIR=${BAG_DIR:-$WS/data/egg_bag}
    INPUT_INFO=$BAG_DIR/SOURCE; INFO_NAME=egg_SOURCE.txt          # written when the bag is complete
    NAME_TAG=egg; INPUT_CONFIG=hm3d_dataset_input_config.yaml; BAG_SCRIPT=build_egg_bag.sh ;;
*)  echo "ERROR: DATASET=$DATASET (coda or egg)"; exit 1 ;;
esac
PLAY_FRAMES=${PLAY_FRAMES:-}
FRAME_TAG=; [ -z "$PLAY_FRAMES" ] || FRAME_TAG=_frames$PLAY_FRAMES
[[ "$PLAY_FRAMES" =~ ^([0-9]+-[0-9]+)?$ ]] || { echo "ERROR: PLAY_FRAMES=$PLAY_FRAMES (use A-B, e.g. 9400-11799)"; exit 1; }
PLAY_RATE=${PLAY_RATE:-1}
RATE_TAG=; [ "$PLAY_RATE" = "1" ] || RATE_TAG=_rate${PLAY_RATE}
# QUEUE_FIX=1: overrides/ mounted over the image's copies (queue sizes only), as in the sbatch.
QUEUE_FIX=${QUEUE_FIX:-0}
Q_TAG=; EXTRA_MOUNTS=()
if [ "$QUEUE_FIX" = "1" ]; then
    Q_TAG=_q100
    EXTRA_MOUNTS=(-v "$REPO_DIR/overrides/daaam_node.py:/opt/ros2_ws/src/daaam_ros/src/daaam_ros/nodes/daaam_node.py:ro"
                  -v "$REPO_DIR/overrides/$INPUT_CONFIG:/opt/ros2_ws/src/daaam_ros/config/hydra_ros_config/$INPUT_CONFIG:ro")
fi
RUN_DIR=$WS/runs/$(date +%Y%m%d_%H%M)_${NAME_TAG}${RUN_TAG:-}${FRAME_TAG}${RATE_TAG}${Q_TAG}_${JOB_ID}

# Inputs must exist before we hold the GPU.
for f in "$CK/fastsam/FastSAM-x-640x480.engine" "$CK/reid_weights/clip_general.engine" \
         "$INPUT_INFO" "$BAG_DIR/metadata.yaml"; do
    test -s "$f" || { echo "ERROR: missing $f (bag: run scripts/docker/$BAG_SCRIPT first)"; exit 1; }
done
gpu_guard

mkdir -p "$RUN_DIR"/{output,hydra,logs,provenance}
export RUN_DIR BAG_DIR DATASET PLAY_RATE PLAY_FRAMES RECORD_OUTPUTS=${RECORD_OUTPUTS:-0}
[ "$DATASET" != coda ] || export CODA_ROOT SEQ
export LOCAL_BAG_COPY=0        # the bag is on a local disk already
export ROS_LOG_DIR=$RUN_DIR/logs/ros
export ROS_DOMAIN_ID=$(( RANDOM % 100 + 1 ))   # shared PC: own DDS domain per run

echo "run      : $JOB_ID on $(hostname -s), $(date)"
echo "image    : $IMG $(image_id)"
echo "run dir  : $RUN_DIR"
echo "sequence : $NAME_TAG, frames ${PLAY_FRAMES:-all}, playback ${PLAY_RATE}x, queue fix ${QUEUE_FIX}, ROS_DOMAIN_ID=$ROS_DOMAIN_ID"
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader

# --- Provenance ---
P=$RUN_DIR/provenance
git rev-parse HEAD > "$P/repo_commit.txt"
echo "$PLAY_RATE" > "$P/play_rate.txt"
echo "$QUEUE_FIX" > "$P/queue_fix.txt"
[ "$QUEUE_FIX" = "1" ] && cp -r "$REPO_DIR/overrides" "$P/overrides"
machine_info > "$P/machine.txt"
NAME=$(docker image inspect -f '{{index .Config.Labels "daaam_commit"}} {{index .Config.Labels "repo_commit"}}' "$IMG" \
       | awk '{printf "daaam-%.7s-%.7s", $1, $2}')
for s in build_info.txt repos.lock.yaml docker_info.txt; do
    cp "$WS/images/$NAME.$s" "$P/" 2>/dev/null || true
done
cp "$CK/ENGINES_INFO.txt" "$P/"
cp "$INPUT_INFO" "$P/$INFO_NAME"
if [ "$DATASET" = coda ]; then
    printf "CODA_ROOT=%s\nBAG_DIR=%s\n" "$CODA_ROOT" "$BAG_DIR" > "$P/data_paths.txt"
    [ -f "$CODA_ROOT/SEGMENT_INFO.txt" ] && cp "$CODA_ROOT/SEGMENT_INFO.txt" "$P/"
else
    echo "BAG_DIR=$BAG_DIR" > "$P/data_paths.txt"
    cp "$BAG_DIR/time_map.csv" "$REPO_DIR/launch/egg_daaam_hydra.launch.yaml" "$P/"   # real time of every frame; settings
fi
# cp -rL: daaam_ros is a colcon symlink-install. Same mounts as the run, so it shows the queue
# settings actually used.
img_exec "${EXTRA_MOUNTS[@]}" -- bash -c 'cp -rL /opt/ros2_ws/src/daaam/config "$0/daaam_config" &&
    cp -rL "$(ros2 pkg prefix daaam_ros)/share/daaam_ros/config" "$0/daaam_ros_config" &&
    cp -rL "$(ros2 pkg prefix daaam_ros)/share/daaam_ros/launch" "$0/daaam_ros_launch" &&
    cp -L "$(ros2 pkg prefix daaam_ros)/lib/daaam_ros/daaam_node.py" "$0/daaam_node.py"' "$P"

# --- GPU log, once per second, for the whole run ---
nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used,power.draw --format=csv -l 1 > "$RUN_DIR/gpu.csv" &
SMI_PID=$!
CONTAINER=daaam-run-$JOB_ID
# Ctrl-C / kill of this script also stops the container (its own trap stops the launch).
trap 'kill $SMI_PID 2>/dev/null || true; docker stop -t 60 "$CONTAINER" >/dev/null 2>&1 || true' EXIT

# --- Run (inside the image) ---
# Checkpoints and output at the paths DAAAM resolves relative to its package.
START=$(date +%s)
img_exec --gpu --name "$CONTAINER" \
    -v "$CK:/opt/ros2_ws/src/daaam/checkpoints" \
    -v "$RUN_DIR/output:/opt/ros2_ws/src/daaam/output" \
    "${EXTRA_MOUNTS[@]}" \
    -- bash "$REPO_DIR/scripts/reference_run_inner.sh"
echo "pipeline wall time: $(( ($(date +%s) - START) / 60 )) min"

# --- Check outputs ---
echo
echo "outputs:"
find "$RUN_DIR/output" -maxdepth 3 \( -name 'dsg*.json' -o -name '*.yaml' -o -name '*.csv' \) -printf '  %8k KB  %P\n' | sort -k3
du -sh "$RUN_DIR"/* 2>/dev/null
DSG=$(find "$RUN_DIR/output" -name 'dsg.json' | head -1)
[ -n "$DSG" ] || { echo "ERROR: no dsg.json written; see $RUN_DIR/logs/launch.log"; exit 1; }
echo
python3 "$REPO_DIR/scripts/run_summary.py" "$RUN_DIR" || true
echo
echo "DONE: $RUN_DIR, $(date)"
