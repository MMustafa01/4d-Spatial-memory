#!/bin/bash
# Docker counterpart of slurm/navqa_eval.sbatch: OC-NaVQA evaluation of one finished run (DAAAM's
# post-processing, RUNNING.md section 6, and its eval_navqa.py, EVAL.md) with the LLM $MODEL.
# Same knobs and output layout as the sbatch (see its header): <run dir>/eval_<model>/, results in
# oc_navqa[_<split>]/.
#
# Local LLM (free): LLM=<profile> from scripts/llm_profiles.sh, downloaded with download_llm.sh. The job
# starts the vLLM server, checks it, asks the questions and stops it. Results: eval_<model>_<effort>/.
#   LLM=nvfp4-qad QUESTIONS=analysis/results/seq3_segment/segment_questions.json SEEDS=0,1,2 \
#       scripts/docker/navqa_eval.sh $WS/runs/<run folder>
#
# Without LLM=: OpenAI API, PAID (about $0.05 for the seq 3 split with 3 seeds).
# Key: $WS/secrets/openai.env (OPENAI_API_KEY=..., mode 600). It is read inside the container, so
# it never appears in `docker inspect`, the command line or the log. Not touched when LLM= is set.
set -euo pipefail
. "$(dirname "$0")/common.sh"
RUN_DIR=${1:?usage: navqa_eval.sh <run dir>}
RUN_DIR=$(readlink -f "$RUN_DIR")
cd "$REPO_DIR"
require_clean_repo
LLM=${LLM:-}
if [ -n "$LLM" ]; then
    . "$REPO_DIR/scripts/llm_profiles.sh"; llm_profile "$LLM"
    MODEL=$LLM_NAME; TAG=$LLM_TAG
    KEY_FILE=$WS/secrets/vllm.env     # written by serve_llm.sh
else
    MODEL=${MODEL:-gpt-5.6-luna}; TAG=$MODEL
    KEY_FILE=$WS/secrets/openai.env
fi
SEEDS=${SEEDS:-0}
N_SAMPLES=${N_SAMPLES:-20}            # summarize_regions.py default, as in RUNNING.md
QUESTIONS=${QUESTIONS:-}              # empty: DAAAM's full OC-NaVQA question file

OUT=$(ls -d "$RUN_DIR"/output/coda/out_* | head -1)
# Sequence from the run folder name: DAAAM's ROS node records '0' for every run (see the sbatch).
SEQ=${SEQ:-$(basename "$RUN_DIR" | sed -n 's/.*_seq\([0-9]\+\).*/\1/p')}
test -n "$SEQ" || { echo "ERROR: no _seq<N> in $RUN_DIR; give SEQ=<n>"; exit 1; }
REC_SEQ=$(sed -n "s/^\s*sequence:\s*['\"]\?\([0-9]\+\).*/\1/p" "$OUT/pipeline_config.yaml" | head -1)
EVAL_DIR=$RUN_DIR/eval_$TAG
QA_OUT=oc_navqa; Q_ARGS=
if [ -n "$QUESTIONS" ]; then
    QUESTIONS=$(readlink -f "$QUESTIONS"); test -s "$QUESTIONS" || { echo "ERROR: no $QUESTIONS"; exit 1; }
    QA_OUT=oc_navqa_$(basename "$(dirname "$QUESTIONS")"); Q_ARGS="--questions $QUESTIONS"
fi
QA_OUT=$QA_OUT${RUN_LABEL:+_$RUN_LABEL}   # RUN_LABEL: separate results folder, e.g. for a speed test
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

if [ -z "$LLM" ]; then
    test -s "$KEY_FILE" || { echo "ERROR: no $KEY_FILE"; exit 1; }
    [ "$(stat -c %a "$KEY_FILE")" = 600 ] || { echo "ERROR: $KEY_FILE must be mode 600 (shared PC): chmod 600 $KEY_FILE"; exit 1; }
    grep -q '^OPENAI_API_KEY=.' "$KEY_FILE" || { echo "ERROR: OPENAI_API_KEY not set in $KEY_FILE"; exit 1; }
fi
gpu_guard

export EVAL_DIR MODEL SEEDS SEQ N_SAMPLES REPO_DIR QA_OUT Q_ARGS KEY_FILE
export ROS_LOG_DIR=$EVAL_DIR/logs/ros
export ROS_DOMAIN_ID=$(( RANDOM % 100 + 1 ))

echo "host     : $(hostname -s), $(date)"
echo "image    : $IMG $(image_id)"
echo "run      : $RUN_DIR (sequence $SEQ)"
echo "eval dir : $EVAL_DIR"
echo "model    : $TAG, seeds $SEEDS"
echo "questions: ${QUESTIONS:-DAAAM full OC-NaVQA} -> $EVAL_DIR/$QA_OUT"
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
git rev-parse HEAD > "$EVAL_DIR/repo_commit_$JOB_ID.txt"

# navqa_phase "<phases>" [--gpu]
navqa_phase() {
    local phases=$1; shift
    img_exec "$@" --name "daaam-navqa-$JOB_ID" \
        -v "$CK:/opt/ros2_ws/src/daaam/checkpoints" \
        -e EVAL_DIR -e MODEL -e SEEDS -e SEQ -e N_SAMPLES -e REPO_DIR -e QA_OUT -e Q_ARGS -e KEY_FILE \
        -e PHASES="$phases" -e THINK_BUDGET="${THINK_BUDGET:-0}" -e PARALLEL_SEEDS="${PARALLEL_SEEDS:-0}" \
        -- bash "$REPO_DIR/scripts/navqa_eval_inner.sh"
}
if [ -z "$LLM" ]; then
    navqa_phase "prepare qa" --gpu
else
    # Embeddings and clusters don't depend on the LLM: take them from another eval of this run if
    # there is one, so that all LLMs answer from the same graph.
    for f in dsg_updated.json clustered_dsg.json; do
        [ -s "$EVAL_DIR/$f" ] && continue
        SRC=$(ls "$RUN_DIR"/eval_*/"$f" 2>/dev/null | head -1 || true)
        [ -n "$SRC" ] && cp "$SRC" "$EVAL_DIR/$f" && echo "$f: copied from $(basename "$(dirname "$SRC")")"
    done
    if [ ! -s "$EVAL_DIR/dsg_updated.json" ] || [ ! -s "$EVAL_DIR/clustered_dsg.json" ]; then
        navqa_phase prepare --gpu
    fi
    trap '"$REPO_DIR/scripts/docker/serve_llm.sh" stop "$EVAL_DIR/logs/vllm_server_$JOB_ID.log"' EXIT
    "$REPO_DIR/scripts/docker/serve_llm.sh" start "$LLM" | tee "$EVAL_DIR/llm_server_$JOB_ID.txt"
    # No --gpu: DAAAM's text encoders run on the CPU (one short query per tool call); the model needs the GPU.
    navqa_phase qa
fi

echo
echo "done $(date)"
ls -la "$EVAL_DIR" "$EVAL_DIR/$QA_OUT" 2>/dev/null || true
