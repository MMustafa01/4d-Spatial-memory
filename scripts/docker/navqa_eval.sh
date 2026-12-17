#!/bin/bash
# Docker counterpart of slurm/navqa_eval.sbatch: OC-NaVQA evaluation of one finished run (DAAAM's
# post-processing, RUNNING.md section 6, and its eval_navqa.py, EVAL.md) with the LLM $MODEL.
# PAID: calls the OpenAI API (about $0.05 for the seq 3 split with 3 seeds). Same knobs and
# output layout as the sbatch (see its header): <run dir>/eval_<model>/, results in oc_navqa[_<split>]/.
#
#   QUESTIONS=analysis/results/seq3_segment/segment_questions.json SEEDS=0,1,2 \
#       scripts/docker/navqa_eval.sh $WS/runs/<run folder>
#
# Key: $WS/secrets/openai.env (OPENAI_API_KEY=..., mode 600). It is read inside the container, so
# it never appears in `docker inspect`, the command line or the log.
set -euo pipefail
. "$(dirname "$0")/common.sh"
RUN_DIR=${1:?usage: navqa_eval.sh <run dir>}
RUN_DIR=$(readlink -f "$RUN_DIR")
cd "$REPO_DIR"
require_clean_repo
MODEL=${MODEL:-gpt-5.6-luna}
SEEDS=${SEEDS:-0}
N_SAMPLES=${N_SAMPLES:-20}            # summarize_regions.py default, as in RUNNING.md
QUESTIONS=${QUESTIONS:-}              # empty: DAAAM's full OC-NaVQA question file
KEY_FILE=$WS/secrets/openai.env

OUT=$(ls -d "$RUN_DIR"/output/coda/out_* | head -1)
# Sequence from the run folder name: DAAAM's ROS node records '0' for every run (see the sbatch).
SEQ=${SEQ:-$(basename "$RUN_DIR" | sed -n 's/.*_seq\([0-9]\+\).*/\1/p')}
test -n "$SEQ" || { echo "ERROR: no _seq<N> in $RUN_DIR; give SEQ=<n>"; exit 1; }
REC_SEQ=$(sed -n "s/^\s*sequence:\s*['\"]\?\([0-9]\+\).*/\1/p" "$OUT/pipeline_config.yaml" | head -1)
EVAL_DIR=$RUN_DIR/eval_$MODEL
QA_OUT=oc_navqa; Q_ARGS=
if [ -n "$QUESTIONS" ]; then
    QUESTIONS=$(readlink -f "$QUESTIONS"); test -s "$QUESTIONS" || { echo "ERROR: no $QUESTIONS"; exit 1; }
    QA_OUT=oc_navqa_$(basename "$(dirname "$QUESTIONS")"); Q_ARGS="--questions $QUESTIONS"
fi
mkdir -p "$EVAL_DIR/logs"
for f in dsg.json corrections.yaml background_objects.yaml pipeline_config.yaml; do
    test -s "$OUT/$f" || { echo "ERROR: missing $OUT/$f"; exit 1; }
    ln -sfn "$OUT/$f" "$EVAL_DIR/$f"
done
if [ "$REC_SEQ" != "$SEQ" ]; then
    rm -f "$EVAL_DIR/pipeline_config.yaml"
    sed "0,/^\(\s*sequence:\s*\).*/s//\1'$SEQ'  # set by navqa_eval; the run recorded '$REC_SEQ' (ROS node default)/" \
        "$OUT/pipeline_config.yaml" > "$EVAL_DIR/pipeline_config.yaml"
    echo "pipeline_config.yaml: sequence $REC_SEQ -> $SEQ (copy in $EVAL_DIR)"
fi

test -s "$KEY_FILE" || { echo "ERROR: no $KEY_FILE"; exit 1; }
[ "$(stat -c %a "$KEY_FILE")" = 600 ] || { echo "ERROR: $KEY_FILE must be mode 600 (shared PC): chmod 600 $KEY_FILE"; exit 1; }
grep -q '^OPENAI_API_KEY=.' "$KEY_FILE" || { echo "ERROR: OPENAI_API_KEY not set in $KEY_FILE"; exit 1; }
gpu_guard

export EVAL_DIR MODEL SEEDS SEQ N_SAMPLES REPO_DIR QA_OUT Q_ARGS KEY_FILE
export ROS_LOG_DIR=$EVAL_DIR/logs/ros
export ROS_DOMAIN_ID=$(( RANDOM % 100 + 1 ))

echo "host     : $(hostname -s), $(date)"
echo "image    : $IMG $(image_id)"
echo "run      : $RUN_DIR (sequence $SEQ)"
echo "eval dir : $EVAL_DIR"
echo "model    : $MODEL, seeds $SEEDS"
echo "questions: ${QUESTIONS:-DAAAM full OC-NaVQA} -> $EVAL_DIR/$QA_OUT"
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
git rev-parse HEAD > "$EVAL_DIR/repo_commit_$JOB_ID.txt"

img_exec --gpu --name "daaam-navqa-$JOB_ID" \
    -v "$CK:/opt/ros2_ws/src/daaam/checkpoints" \
    -e EVAL_DIR -e MODEL -e SEEDS -e SEQ -e N_SAMPLES -e REPO_DIR -e QA_OUT -e Q_ARGS -e KEY_FILE \
    -- bash -c '
set -euo pipefail
set -a; . "$KEY_FILE"; set +a
D=/opt/ros2_ws/src/daaam
cd "$D"
step() { echo; echo "=== $1  $(date +%H:%M:%S)"; }

if [ ! -s "$EVAL_DIR/dsg_updated.json" ]; then
    step "postprocess_scene_graph (sentence-t5-xl embeddings)"
    python3 scripts/postprocess_scene_graph.py --data-dir "$EVAL_DIR" \
        --sentence-model-name sentence-transformers/sentence-t5-xl 2>&1 | tee "$EVAL_DIR/logs/postprocess.log"
fi
if [ ! -s "$EVAL_DIR/clustered_dsg.json" ]; then
    step "cluster_places"
    timeout 30m ros2 launch daaam_ros cluster_places.launch.yaml data_dir:="$EVAL_DIR" interactive:=false \
        2>&1 | tee "$EVAL_DIR/logs/cluster_places.log"
    test -s "$EVAL_DIR/clustered_dsg.json" || { echo "ERROR: cluster_places wrote no clustered_dsg.json"; exit 1; }
fi
if [ ! -s "$EVAL_DIR/clustered_dsg_with_summaries.json" ]; then
    step "summarize_regions ($MODEL)"
    python3 scripts/summarize_regions.py --data-dir "$EVAL_DIR" --model-name "$MODEL" \
        --n-samples "$N_SAMPLES" 2>&1 | tee "$EVAL_DIR/logs/summarize_regions.log"
fi
step "eval_navqa ($MODEL, seeds $SEEDS)"
python3 "$REPO_DIR/scripts/eval_navqa_model.py" --daaam-dir "$D" --model "$MODEL" --seeds "$SEEDS" $Q_ARGS \
    --out "$EVAL_DIR/$QA_OUT" "$SEQ=$EVAL_DIR/clustered_dsg_with_summaries.json" \
    2>&1 | tee -a "$EVAL_DIR/logs/eval_navqa.log"
'
echo
echo "done $(date)"
ls -la "$EVAL_DIR" "$EVAL_DIR/$QA_OUT" 2>/dev/null || true
