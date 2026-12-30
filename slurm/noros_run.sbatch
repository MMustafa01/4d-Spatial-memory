#!/bin/bash
#SBATCH --job-name=daaam-noros
#SBATCH --account=ag_ifi_blum
#SBATCH --partition=mlgpu_short
#SBATCH --gres=gpu:a40:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out
#
# No-ROS run: DAAAM's own scripts/run_pipeline.py (RUNNING.md §5) on a CODa folder. Every frame in
# order, DAAAM's process_frame then Hydra's (hydra_python), no bag, no playback clock, so no frame drops.
# Use: deterministic-input runs for comparing settings (noise check 27 Dec 2026). Not a real-time run.
# Same settings as the ROS runs: --config is the pipeline_config.yaml a ROS run wrote
# (scripts/noros/pipeline_config_coda.yaml); Hydra config coda_dataset_khronos.yaml and labels_pseudo
# from the image's daaam_ros. Differences from the ROS path: no hydra_ros input config (queues, sync
# tolerance), no ROS sinks, scene graph processed per frame (runner sets defer_dsg_processing False).
# Needs slurm/hydra_python_build.sbatch done ($WS/pyext/<image>/hydra_python).
# Files from the repo are read at REPO_COMMIT (default HEAD) with git show, so the job can be submitted
# from a fetched branch without checking it out:
#   C=$(git rev-parse origin/feature/noros-runner)
#   git show $C:slurm/noros_run.sbatch | CODA_ROOT=$WS/data/coda/segments/seq3_9400_11799 \
#       RUN_TAG=_seg9400-11799 SEQ=3 REPO_COMMIT=$C sbatch
# Since step 0 of the lookup-table plan (28 Dec 2026) it runs DAAAM through scripts/noros/run_logged.py,
# which calls run_pipeline.py's main() unchanged and adds a per-frame log (<DAAAM output>/per_frame.csv)
# and a frame stride. Sweep settings, all optional (defaults = the baseline):
#   STRIDE=2|4                         every 2nd / 4th frame
#   SAM_MODEL=fastsam/FastSAM-s-640x480.engine   another segmenter engine in checkpoints/
#   SET="tracking.with_reid=false ..."  DAAAM config overrides (run_pipeline.py --config-overrides)
#   DAM_TEMPERATURE=0                  DAM caption temperature (upstream hardcodes 0.2 with top_p 0.9 in
#                                      daaam/grounding/workers/dam_grounding.py; 0 = greedy, deterministic
#                                      captions). Done by binding a patched copy of that one file over the
#                                      image's; the patch and a diff go to provenance. Departs from upstream.
#   KHRONOS_MIN_OBS=4                  observations an object needs before Khronos adds it to the map (image's
#                                      coda_dataset_khronos.yaml: 8, counted in processed frames). Uses a copy of
#                                      that file with this one number changed; copy and diff go to provenance.
# The run fails at the end if DAAAM did not know one of the SET keys (it only prints a warning).
# Name the run with RUN_TAG (e.g. _seg9400-11799_stride2).
set -euo pipefail
SEQ=${SEQ:-${1:-0}}   # SEQ=... when the script comes on stdin (no positional args then)
cd "$SLURM_SUBMIT_DIR"
REPO_DIR=$(git rev-parse --show-toplevel)
REPO_COMMIT=${REPO_COMMIT:-$(git -C "$REPO_DIR" rev-parse HEAD)}
WS=${WS:-$(ws_find daaam)}
IMG=$(readlink -f "$WS/images/daaam.sif")
TAG=$(basename "$IMG" .sif)
PYEXT=$WS/pyext/$TAG
CODA_ROOT=${CODA_ROOT:-$(cat "$WS/data/coda/CODA_ROOT_DIR.txt")}
CK=$WS/checkpoints
RUN_DIR=$WS/runs/$(date +%Y%m%d_%H%M)_seq${SEQ}${RUN_TAG:-}_noros_${SLURM_JOB_ID}
STRIDE=${STRIDE:-1}; SAM_MODEL=${SAM_MODEL:-}; SET=${SET:-}; DAM_TEMPERATURE=${DAM_TEMPERATURE:-}
KHRONOS_MIN_OBS=${KHRONOS_MIN_OBS:-}

for f in "$PYEXT/hydra_python/__init__.py" "$CK/fastsam/FastSAM-x-640x480.engine" \
         "$CK/reid_weights/clip_general.engine" "$CODA_ROOT/3d_raw_estimated/INFO_seq$SEQ.txt"; do
    test -s "$f" || { echo "ERROR: missing $f"; exit 1; }
done
[ -z "$SAM_MODEL" ] || test -s "$CK/$SAM_MODEL" || { echo "ERROR: missing $CK/$SAM_MODEL (slurm/export_fastsam_s.sbatch)"; exit 1; }

mkdir -p "$RUN_DIR"/{output,logs,provenance}
P=$RUN_DIR/provenance
echo "$REPO_COMMIT" > "$P/repo_commit.txt"
git -C "$REPO_DIR" show "$REPO_COMMIT:scripts/noros/pipeline_config_coda.yaml" > "$P/pipeline_config_input.yaml"
git -C "$REPO_DIR" show "$REPO_COMMIT:slurm/noros_run.sbatch" > "$P/noros_run.sbatch"
git -C "$REPO_DIR" show "$REPO_COMMIT:scripts/noros/run_logged.py" > "$P/run_logged.py"
echo "noros (scripts/noros/run_logged.py -> DAAAM scripts/run_pipeline.py)" > "$P/runner.txt"
printf "STRIDE=%s\nSAM_MODEL=%s\nSET=%s\nDAM_TEMPERATURE=%s\nKHRONOS_MIN_OBS=%s\n" "$STRIDE" "$SAM_MODEL" "$SET" \
    "${DAM_TEMPERATURE:-upstream 0.2}" "${KHRONOS_MIN_OBS:-upstream 8}" > "$P/settings.txt"

DAM_BIND=()
if [ -n "$DAM_TEMPERATURE" ]; then
    # Patch DAAAM's single DAM call (temperature=0.2) in a copy of the image's file, bind it over the original.
    DAMF=/opt/ros2_ws/src/daaam/src/daaam/grounding/workers/dam_grounding.py
    apptainer exec "$IMG" cat "$DAMF" > "$P/dam_grounding_orig.py"
    N=$(grep -c "temperature=0.2," "$P/dam_grounding_orig.py" || true)
    [ "$N" = 1 ] || { echo "ERROR: expected 1 'temperature=0.2,' in $DAMF, found $N"; exit 1; }
    sed "s/temperature=0.2,/temperature=$DAM_TEMPERATURE,/" "$P/dam_grounding_orig.py" > "$P/dam_grounding_patched.py"
    diff "$P/dam_grounding_orig.py" "$P/dam_grounding_patched.py" > "$P/dam_grounding.diff" || true
    cat "$P/dam_grounding.diff"
    DAM_BIND=(--bind "$P/dam_grounding_patched.py:$DAMF")
fi
HYDRA_CFG=/opt/ros2_ws/install/daaam_ros/share/daaam_ros/config/hydra_config/coda_dataset_khronos.yaml
if [ -n "$KHRONOS_MIN_OBS" ]; then
    [[ "$KHRONOS_MIN_OBS" =~ ^[1-9][0-9]*$ ]] || { echo "ERROR: KHRONOS_MIN_OBS=$KHRONOS_MIN_OBS is not a positive number"; exit 1; }
    apptainer exec "$IMG" cat "$HYDRA_CFG" > "$P/coda_dataset_khronos_orig.yaml"
    N=$(grep -cE "^ +min_num_observations: 8$" "$P/coda_dataset_khronos_orig.yaml" || true)
    [ "$N" = 1 ] || { echo "ERROR: expected 1 'min_num_observations: 8' in $HYDRA_CFG, found $N"; exit 1; }
    HYDRA_CFG=$P/coda_dataset_khronos.yaml
    sed -E "s/^( +min_num_observations:) 8$/\1 $KHRONOS_MIN_OBS/" "$P/coda_dataset_khronos_orig.yaml" > "$HYDRA_CFG"
    diff "$P/coda_dataset_khronos_orig.yaml" "$HYDRA_CFG" | tee "$P/coda_dataset_khronos.diff" || true
fi
cp "$WS/images/$TAG.build_info.txt" "$WS/images/$TAG.repos.lock.yaml" "$P/" 2>/dev/null || true
cp "$PYEXT/BUILD_INFO.txt" "$P/hydra_python_BUILD_INFO.txt"
cp "$CK"/ENGINES_INFO*.txt "$P/"
cp "$CODA_ROOT/3d_raw_estimated/INFO_seq$SEQ.txt" "$P/depth_INFO.txt"
printf "CODA_ROOT=%s\n" "$CODA_ROOT" > "$P/data_paths.txt"
[ -f "$CODA_ROOT/SEGMENT_INFO.txt" ] && cp "$CODA_ROOT/SEGMENT_INFO.txt" "$P/"

export HF_HOME=$WS/cache/huggingface TORCH_HOME=$WS/cache/torch XDG_CACHE_HOME=$WS/cache
export RUN_DIR CODA_ROOT SEQ PYEXT P STRIDE SAM_MODEL SET DAM_TEMPERATURE HYDRA_CFG
echo "job      : $SLURM_JOB_ID on $(hostname), $(date)"
echo "image    : $IMG; repo $REPO_COMMIT"
echo "run dir  : $RUN_DIR"
echo "data     : $CODA_ROOT, seq $SEQ"
echo "settings : stride $STRIDE, sam_model ${SAM_MODEL:-config default}, overrides ${SET:-none}, dam temperature ${DAM_TEMPERATURE:-0.2 (upstream)}, khronos min observations ${KHRONOS_MIN_OBS:-8 (upstream)}"
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used,power.draw --format=csv -l 1 > "$RUN_DIR/gpu.csv" &
SMI_PID=$!
trap 'kill $SMI_PID 2>/dev/null || true' EXIT

START=$(date +%s)
set +e
apptainer exec --nv \
    --bind "$WS" \
    --bind "$CK:/opt/ros2_ws/src/daaam/checkpoints" \
    --bind "$RUN_DIR/output:/opt/ros2_ws/src/daaam/output" \
    ${DAM_BIND[@]+"${DAM_BIND[@]}"} \
    "$IMG" bash -c '
set -euo pipefail
export PYTHONPATH=$PYEXT:${PYTHONPATH:-}
SHARE=$(ros2 pkg prefix daaam_ros)/share/daaam_ros/config
cd /opt/ros2_ws/src/daaam
python3 -c "import importlib.util as u, os, re, sys; f=u.find_spec(\"daaam.grounding.workers.dam_grounding\").origin; c=re.findall(r\"temperature=[0-9.]+,\", open(f).read()); print(\"dam_grounding:\", f, c); t=os.environ.get(\"DAM_TEMPERATURE\"); sys.exit(1 if t and c != [\"temperature=%s,\" % t] else 0)" || { echo "ERROR: DAAAM does not import the patched dam_grounding.py"; exit 1; }
EXTRA=()
[ -n "$SAM_MODEL" ] && EXTRA+=(--sam-model "$SAM_MODEL")
[ -n "$SET" ] && { read -ra OVR <<< "$SET"; EXTRA+=(--config-overrides "${OVR[@]}"); }
python3 "$P/run_logged.py" --stride "$STRIDE" -- "$CODA_ROOT" \
    --config "$P/pipeline_config_input.yaml" \
    --dataset-type CodaDataset --dataset-name coda \
    --sequence "$SEQ" --camera-id cam0 --depth-source 3d_raw_estimated \
    --hydra-config-path "$HYDRA_CFG" \
    --semantic-config "$SHARE/labels_pseudo.yaml" \
    --labelspace-path "$SHARE/labels_pseudo.yaml" --labelspace-colors "$SHARE/labels_pseudo.csv" \
    --zmq-url none --no-progress --verbose "${EXTRA[@]}"' > "$RUN_DIR/logs/run_pipeline.log" 2>&1
RC=$?
set -e
echo "run_pipeline exit code $RC, wall time $(( ($(date +%s) - START) / 60 )) min"
grep -E "Frames processed|Average processing|CV average|Hydra average|Tracks created|DSG nodes|Results saved" \
    "$RUN_DIR/logs/run_pipeline.log" || true
if grep -E "Unknown config key|Invalid override" "$RUN_DIR/logs/run_pipeline.log"; then echo "ERROR: a SET key was ignored"; RC=1; fi
LOST=$(cat "$RUN_DIR"/output/coda/out_*/logs/MainProcess.log 2>/dev/null | grep -cE "Discarding prompt record|skipping this interval|not found in snapshots" || true)
echo "caption requests lost in DAAAM's queues: $LOST"; [ "$LOST" = 0 ] || echo "WARNING: fewer captions than the frames allow"
grep "run_logged\] waited" "$RUN_DIR/logs/run_pipeline.log" || true
[ "$RC" = 0 ] || { echo "ERROR: see $RUN_DIR/logs/run_pipeline.log"; tail -50 "$RUN_DIR/logs/run_pipeline.log"; exit 1; }

echo; echo "outputs:"
find "$RUN_DIR/output" -maxdepth 3 \( -name 'dsg*.json' -o -name '*.yaml' -o -name '*.csv' -o -name '*.json' \) -printf '  %8k KB  %P\n' | sort -k3
DSG=$(find "$RUN_DIR/output" -name 'dsg.json' -not -path '*hydra_output*' | head -1)
[ -n "$DSG" ] || { echo "ERROR: no dsg.json written"; exit 1; }
PF=$(find "$RUN_DIR/output" -name per_frame.csv | head -1)
[ -n "$PF" ] && echo "per-frame log: $PF ($(( $(wc -l < "$PF") - 1 )) frames)" || echo "WARNING: no per_frame.csv"
echo; echo "DONE: $RUN_DIR, $(date)"
