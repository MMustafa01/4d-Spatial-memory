#!/bin/bash
# Runs INSIDE the DAAAM image; started by slurm/reference_run.sbatch, which sets:
#   RUN_DIR, BAG_DIR, CODA_ROOT, SEQ, RECORD_OUTPUTS, ROS_DOMAIN_ID, ROS_LOG_DIR, PLAY_RATE
# or by slurm/build_bag.sbatch with BAG_ONLY=1 (step 1 only, no GPU).
# Optional: PLAY_FRAMES=A-B plays only these frames of the bag; DATASET=egg runs EGG instead of CODa.
# Follows DAAAM RUNNING.md §3-4 without changing DAAAM:
#   1. build the CODa bag with the dataloader (once per sequence)
#   2. ros2 launch daaam_ros coda_daaam_hydra.launch.yaml
#   3. wait until DAAAM is ready (replaces "press space" on a paused bag)
#   4. ros2 bag play --clock --qos-profile-overrides-path ...
#   5. hydra exits when the clock stops (exit_after_clock), which shuts the launch down
set -euo pipefail

TF_OVR=$RUN_DIR/tf_overrides.yaml
echo "/tf_static: {depth: 1, durability: transient_local}" > "$TF_OVR"
export ROS_STATIC_TRANSFORM_BROADCASTER_QOS_OVERRIDES=$TF_OVR

ts() { date +%H:%M:%S; }

# --- Dataset: launch file and input topics ---
HERE=$(cd "$(dirname "$0")" && pwd)   # dev/scripts
DATASET=${DATASET:-coda}
case "$DATASET" in
coda)
    LAUNCH=(daaam_ros coda_daaam_hydra.launch.yaml scene:="coda_sequence_$SEQ")
    RGB_TOPIC=/cam0/rgb_image; INFO_TOPIC=/cam0/camera_info; INPUT_NAMES='cam0|cam1' ;;
egg)
    LAUNCH=("${HERE%/*}/launch/egg_daaam_hydra.launch.yaml")
    RGB_TOPIC=/forward/color/image_raw; INFO_TOPIC=/forward/camera_info; INPUT_NAMES=forward
    [ -f "$BAG_DIR/metadata.yaml" ] || { echo "ERROR: no bag in $BAG_DIR (scripts/docker/build_egg_bag.sh)"; exit 1; } ;;
*)
    echo "ERROR: DATASET=$DATASET (coda or egg)"; exit 1 ;;
esac

# --- 1. Bag (RUNNING.md §3) ---
if [ ! -f "$BAG_DIR/metadata.yaml" ]; then
    echo "[$(ts)] building bag $BAG_DIR"
    rm -rf "$BAG_DIR"; mkdir -p "$(dirname "$BAG_DIR")"
    ros2 launch daaam_ros dataloader_coda_with_depth.launch.yaml \
        sequence:="$SEQ" dataset_path:="$CODA_ROOT" bag_path:="$BAG_DIR" \
        depth_source:=3d_raw_estimated > "$RUN_DIR/logs/dataloader.log" 2>&1 &
    DL_PID=$!
    # The dataloader node logs "Processing complete" and shuts itself down (auto_shutdown).
    # Don't rely on the launch process exiting by itself afterwards.
    for i in $(seq 1 720); do
        grep -q "Processing complete" "$RUN_DIR/logs/dataloader.log" && break
        kill -0 $DL_PID 2>/dev/null || break
        sleep 10
    done
    # The dataloader appends _YYYYmmdd_HHMMSS to bag_path: wait for that bag, then give it
    # the fixed name (renaming the folder is safe, metadata.yaml uses relative file paths).
    NEW=
    for i in $(seq 1 12); do
        NEW=$(ls -dt "${BAG_DIR}"_2*/ 2>/dev/null | head -1 || true); NEW=${NEW%/}
        [ -n "$NEW" ] && [ -f "$NEW/metadata.yaml" ] && break
        sleep 5
    done
    kill -INT $DL_PID 2>/dev/null || true; wait $DL_PID 2>/dev/null || true
    if [ -n "$NEW" ] && [ -f "$NEW/metadata.yaml" ]; then
        echo "[$(ts)] renaming $(basename "$NEW") -> $(basename "$BAG_DIR")"
        mv "$NEW" "$BAG_DIR"
    fi
    test -f "$BAG_DIR/metadata.yaml" || { echo "ERROR: bag not written, see logs/dataloader.log"; tail -40 "$RUN_DIR/logs/dataloader.log"; exit 1; }
    echo "[$(ts)] bag done"
fi
ros2 bag info "$BAG_DIR" | tee "$RUN_DIR/logs/bag_info.txt"
# slurm/build_bag.sbatch stops here (CPU job); the GPU job then finds the bag ready.
if [ "${BAG_ONLY:-0}" = "1" ]; then exit 0; fi

# --- 1b. Copy the bag to the node-local disk ---
# ros2 bag play reads the SQLite bag with small random reads; on Lustre that ran at ~100 KB/s
# and the player never started publishing (8 Dec, job 29561304). A sequential copy to the
# node's local /tmp (NVMe, bound into the container by default) avoids that.
# LOCAL_BAG_COPY=0 (Docker runner): the bag already is on a local disk; skip the copy.
PLAY_BAG=$BAG_DIR
LOCAL_BAG=/tmp/${USER}_bag_${SLURM_JOB_ID:-$$}
need_kb=$(( $(du -sk "$BAG_DIR" | cut -f1) + 5*1024*1024 ))
free_kb=$(df -Pk /tmp | awk 'NR==2 {print $4}')
if [ "${LOCAL_BAG_COPY:-1}" = "0" ]; then
    echo "[$(ts)] playing the bag in place (LOCAL_BAG_COPY=0)"
elif [ "$free_kb" -gt "$need_kb" ]; then
    echo "[$(ts)] copying bag to node-local $LOCAL_BAG ($(du -sh "$BAG_DIR" | cut -f1))"
    COPY_START=$(date +%s)
    cp -r "$BAG_DIR" "$LOCAL_BAG"
    PLAY_BAG=$LOCAL_BAG
    echo "[$(ts)] bag copied in $(( $(date +%s) - COPY_START )) s"
else
    echo "[$(ts)] WARNING: only $((free_kb/1024/1024)) GB free in /tmp; playing the bag from Lustre (may be very slow)"
fi
trap 'rm -rf "$LOCAL_BAG"' EXIT

# --- 1c. Frames to play (scripts/bag_range.py) ---
# Without PLAY_FRAMES a CODa bag is played as before; for EGG the whole bag's frame count is recorded.
PLAY_ARGS=()
if [ -n "${PLAY_FRAMES:-}" ] || [ "$DATASET" != coda ]; then
    FIND=(--topic "$RGB_TOPIC" --out "$RUN_DIR/provenance/play_range.json")
    if [ -n "${PLAY_FRAMES:-}" ]; then FIND+=(--frames "$PLAY_FRAMES"); fi
    if [ "$DATASET" = coda ]; then FIND+=(--timestamps "$CODA_ROOT/timestamps/$SEQ.txt"); fi
    RANGE=$(python3 "$HERE/bag_range.py" find "$PLAY_BAG" "${FIND[@]}")
    # --delay: otherwise the first image can go out before DAAAM is connected to the player.
    # --wait-for-all-acked: otherwise the player can exit before the last image is delivered.
    PLAY_ARGS=(--delay 5 --start-offset "${RANGE% *}" --playback-until-nsec "${RANGE#* }" --wait-for-all-acked 5000)
    echo "[$(ts)] frames to play: $(tr -d '\n' < "$RUN_DIR/provenance/play_range.json")"
fi
TFS_PID=
if [ -n "${PLAY_FRAMES:-}" ]; then
    python3 -u "$HERE/bag_range.py" tf-static "$PLAY_BAG" > "$RUN_DIR/logs/tf_static.log" 2>&1 &
    TFS_PID=$!
    trap 'kill "$TFS_PID" 2>/dev/null || true; rm -rf "$LOCAL_BAG"' EXIT
    for i in $(seq 1 30); do grep -q "^ready" "$RUN_DIR/logs/tf_static.log" && break; sleep 1; done
    grep "^ready" "$RUN_DIR/logs/tf_static.log" || { echo "ERROR: /tf_static not published"; cat "$RUN_DIR/logs/tf_static.log"; exit 1; }
fi

# --- 2. Launch DAAAM + Hydra (RUNNING.md §4, terminal 1) ---
echo "[$(ts)] launching DAAAM"
ros2 launch "${LAUNCH[@]}" log_path:="$RUN_DIR/hydra" \
    > "$RUN_DIR/logs/launch.log" 2>&1 &
LAUNCH_PID=$!
# On any early exit (error, set -e), stop the launch so it doesn't keep the container alive
# ("Terminating squashfuse_ll after timeout"). After a normal run both have already exited
# and this does nothing.
stop_launch() {
    if [ -n "${REC_PID:-}" ]; then kill -TERM "$REC_PID" 2>/dev/null || true; fi
    if [ -n "${LAG_PID:-}" ]; then kill -INT "$LAG_PID" 2>/dev/null || true; fi
    if [ -n "$TFS_PID" ]; then kill "$TFS_PID" 2>/dev/null || true; fi
    kill -0 $LAUNCH_PID 2>/dev/null || return 0
    echo "[$(ts)] stopping launch"
    kill -INT $LAUNCH_PID 2>/dev/null; sleep 20
    kill -0 $LAUNCH_PID 2>/dev/null && kill -KILL $LAUNCH_PID 2>/dev/null || true
}
trap 'stop_launch; rm -rf "$LOCAL_BAG"' EXIT

# --- 3. Wait until DAAAM is ready ---
# daaam_node creates its image subscriber only after loading all models. Hydra does NOT
# subscribe to the images yet: it first waits for one camera_info message
# (hydra_ros ros_sensors.cpp, getSingleMessage) and only then builds its image subscribers,
# so it can't be ready before the bag plays (8 Dec: waiting for 2 image subscribers deadlocked).
# Ready = daaam_node on the colour image (>=1) and hydra waiting on camera_info (>=1).
# Models are normally already downloaded by build_bag.sbatch; the 30 min limit covers a
# download here if that step failed.
sub_count() { ros2 topic info --no-daemon "$1" 2>/dev/null | sed -n 's/Subscription count: //p' || true; }
for i in $(seq 1 180); do
    kill -0 $LAUNCH_PID 2>/dev/null || { echo "ERROR: launch exited during start-up, see logs/launch.log"; tail -40 "$RUN_DIR/logs/launch.log"; exit 1; }
    n_rgb=$(sub_count $RGB_TOPIC); n_info=$(sub_count $INFO_TOPIC)
    [ "${n_rgb:-0}" -ge 1 ] && [ "${n_info:-0}" -ge 1 ] && break
    [ $((i % 30)) -eq 0 ] && echo "[$(ts)] waiting: rgb_image subscribers ${n_rgb:-0}, camera_info subscribers ${n_info:-0}"
    sleep 10
done
[ "${n_rgb:-0}" -ge 1 ] && [ "${n_info:-0}" -ge 1 ] || { echo "ERROR: DAAAM not ready after 30 min (rgb_image ${n_rgb:-0}, camera_info ${n_info:-0} subscribers)"; exit 1; }
echo "[$(ts)] DAAAM ready (rgb_image ${n_rgb} / camera_info ${n_info} subscribers); settling 30 s"
sleep 30

# --- Optional: record DAAAM's outputs for later replay/visualisation ---
# Everything except the input images and the per-frame segmentation images (large).
REC_PID=
if [ "${RECORD_OUTPUTS:-0}" = "1" ]; then
    ros2 bag record -a --use-sim-time -o "$RUN_DIR/outputs_bag" \
        --exclude-regex "^/($INPUT_NAMES|segmentation)/.*" \
        > "$RUN_DIR/logs/record.log" 2>&1 &
    REC_PID=$!
    sleep 5
fi

# --- Lag log: sim time at which each DAAAM label image arrives vs its camera stamp ---
# Hydra drops a frame once DAAAM's label is later than its queue covers (report seq0, Hydra section);
# this measures that lag directly. Header stamps only, no images stored.
LAG_PID=
python3 "$(dirname "$0")/label_lag_logger.py" "$RUN_DIR/output/label_lag.csv" \
    > "$RUN_DIR/logs/label_lag_logger.log" 2>&1 &
LAG_PID=$!

# --- 4. Play the bag at PLAY_RATE (default 1x; RUNNING.md §4, terminal 2, minus -p) ---
# 0.5x tests whether Hydra's gaps come from DAAAM falling behind the camera (report seq0, Hydra section).
echo "[$(ts)] playing bag at ${PLAY_RATE:-1}x"
PLAY_START=$(date +%s)
ros2 bag play "$PLAY_BAG" --clock --rate "${PLAY_RATE:-1}" --qos-profile-overrides-path "$TF_OVR" "${PLAY_ARGS[@]}" \
    > "$RUN_DIR/logs/play.log" 2>&1
echo "[$(ts)] bag finished after $(( $(date +%s) - PLAY_START )) s"

# --- 5. Hydra exits on the stopped clock, the launch then stops DAAAM, which saves ---
for i in $(seq 1 120); do
    kill -0 $LAUNCH_PID 2>/dev/null || break
    sleep 10
done
if kill -0 $LAUNCH_PID 2>/dev/null; then
    echo "[$(ts)] launch still running 20 min after the bag; sending SIGINT"
    kill -INT $LAUNCH_PID; sleep 120; kill -0 $LAUNCH_PID 2>/dev/null && kill -KILL $LAUNCH_PID || true
fi
wait $LAUNCH_PID || echo "[$(ts)] launch exit code $?"
# ros2 bag record catches SIGINT but did not exit on it (8 Dec, job 29561311 hung 45 min here);
# SIGTERM makes it close the bag and write metadata.yaml. Never wait without a limit.
stop_recorder() {
    [ -n "${REC_PID:-}" ] || return 0
    kill -INT "$REC_PID" 2>/dev/null || true
    for i in $(seq 1 12); do kill -0 "$REC_PID" 2>/dev/null || break; sleep 5; done
    if kill -0 "$REC_PID" 2>/dev/null; then
        echo "[$(ts)] recorder ignored SIGINT for 60 s; sending SIGTERM"
        kill -TERM "$REC_PID" 2>/dev/null || true
        for i in $(seq 1 12); do kill -0 "$REC_PID" 2>/dev/null || break; sleep 5; done
        kill -KILL "$REC_PID" 2>/dev/null || true
    fi
    wait "$REC_PID" 2>/dev/null || true
}
stop_recorder
if [ -n "${LAG_PID:-}" ]; then
    kill -INT "$LAG_PID" 2>/dev/null || true
    for i in $(seq 1 6); do kill -0 "$LAG_PID" 2>/dev/null || break; sleep 5; done
    kill -KILL "$LAG_PID" 2>/dev/null || true
    wait "$LAG_PID" 2>/dev/null || true
    echo "[$(ts)] lag log: $(( $(wc -l < "$RUN_DIR/output/label_lag.csv") - 1 )) label images"
fi
echo "[$(ts)] pipeline stopped"
