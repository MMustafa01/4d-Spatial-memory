#!/bin/bash
# Runs INSIDE the DAAAM image; started by slurm/reference_run.sbatch, which sets:
#   RUN_DIR, BAG_DIR, CODA_ROOT, SEQ, RECORD_OUTPUTS, ROS_DOMAIN_ID, ROS_LOG_DIR
# or by slurm/build_bag.sbatch with BAG_ONLY=1 (step 1 only, no GPU).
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

# --- 2. Launch DAAAM + Hydra (RUNNING.md §4, terminal 1) ---
echo "[$(ts)] launching DAAAM"
ros2 launch daaam_ros coda_daaam_hydra.launch.yaml \
    scene:="coda_sequence_$SEQ" log_path:="$RUN_DIR/hydra" \
    > "$RUN_DIR/logs/launch.log" 2>&1 &
LAUNCH_PID=$!

# --- 3. Wait until DAAAM is ready ---
# daaam_node creates its image subscriber only after loading all models, and hydra
# subscribes to the same topic, so 2 subscribers on /cam0/rgb_image = both ready.
# Models are normally already downloaded by build_bag.sbatch; the 30 min limit covers a
# download here if that step failed.
for i in $(seq 1 180); do
    kill -0 $LAUNCH_PID 2>/dev/null || { echo "ERROR: launch exited during start-up, see logs/launch.log"; tail -40 "$RUN_DIR/logs/launch.log"; exit 1; }
    n=$(ros2 topic info --no-daemon /cam0/rgb_image 2>/dev/null | sed -n 's/Subscription count: //p' || true)
    [ "${n:-0}" -ge 2 ] && break
    sleep 10
done
[ "${n:-0}" -ge 2 ] || { echo "ERROR: DAAAM not ready after 30 min"; exit 1; }
echo "[$(ts)] DAAAM ready ($n subscribers); settling 30 s"
sleep 30

# --- Optional: record DAAAM's outputs for later replay/visualisation ---
# Everything except the input images and the per-frame segmentation images (large).
REC_PID=
if [ "${RECORD_OUTPUTS:-1}" = "1" ]; then
    ros2 bag record -a --use-sim-time -o "$RUN_DIR/outputs_bag" \
        --exclude-regex '^/(cam0|cam1|segmentation)/.*' \
        > "$RUN_DIR/logs/record.log" 2>&1 &
    REC_PID=$!
    sleep 5
fi

# --- 4. Play the bag at 1x (RUNNING.md §4, terminal 2, minus -p) ---
echo "[$(ts)] playing bag"
PLAY_START=$(date +%s)
ros2 bag play "$BAG_DIR" --clock --qos-profile-overrides-path "$TF_OVR" \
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
[ -n "$REC_PID" ] && { kill -INT $REC_PID; wait $REC_PID || true; }
echo "[$(ts)] pipeline stopped"
