#!/bin/bash
#SBATCH --job-name=daaam-navqa
#SBATCH --partition=mlgpu_short
#SBATCH --gres=gpu:a40:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=01:30:00
#SBATCH --output=logs/%x-%j.out
#
# OC-NaVQA evaluation of one finished run: DAAAM's post-processing (RUNNING.md section 6) and its
# eval_navqa.py (EVAL.md), with the LLM switched to $MODEL (DAAAM's default gpt-5-mini was shut down
# 11 Dec 2026). Nothing in the run's own output folder is changed: everything goes to a new folder
#   <run dir>/eval_<model>/   symlinks to the run's dsg.json, corrections.yaml, background_objects.yaml,
#                             pipeline_config.yaml; then dsg_updated.json, clustered_dsg.json,
#                             region_summaries.yaml, clustered_dsg_with_summaries.json, oc_navqa/ results
# Steps already done (output file exists) are skipped, so the same command with more seeds only runs
# the eval for the new seeds.
#
# Needs the OpenAI key in $WS/secrets/openai.env (OPENAI_API_KEY=..., mode 600). It is passed to the
# container through the environment and never printed.
#
# Submit from the repo root on Marvin:
#   mkdir -p logs
#   SEEDS=0 sbatch slurm/navqa_eval.sbatch $WS/runs/20261216_0057_seq0_q100_29640941
#   SEEDS=0,1,2 sbatch slurm/navqa_eval.sbatch $WS/runs/20261216_0057_seq0_q100_29640941
# Split run: QUESTIONS = the split's question file (analysis/qa_segment.py); results go to oc_navqa_<split>/:
#   QUESTIONS=analysis/results/seq3_segment/segment_questions.json SEEDS=0,1,2 \
#       sbatch slurm/navqa_eval.sbatch $WS/runs/20261217_1104_seq3_seg9400-11799_q100_29652401

set -euo pipefail
RUN_DIR=${1:?usage: sbatch slurm/navqa_eval.sbatch <run dir>}
RUN_DIR=$(readlink -f "$RUN_DIR")
cd "$SLURM_SUBMIT_DIR"
REPO_DIR=$(git rev-parse --show-toplevel)
cd "$REPO_DIR"
if [ -n "$(git status --porcelain)" ]; then
    echo "ERROR: uncommitted changes in $REPO_DIR (commit and push on the laptop, then git pull):"
    git status --short; exit 1
fi

WS=${WS:-$(ws_find daaam)}
IMG=$(readlink -f "$WS/images/daaam.sif")
CK=$WS/checkpoints
MODEL=${MODEL:-gpt-5.6-luna}
SEEDS=${SEEDS:-0}
N_SAMPLES=${N_SAMPLES:-20}            # summarize_regions.py default, as in RUNNING.md
QUESTIONS=${QUESTIONS:-}              # empty: DAAAM's full OC-NaVQA question file

OUT=$(ls -d "$RUN_DIR"/output/coda/out_* | head -1)
# The sequence comes from the run folder name (<date>_seq<N>...): DAAAM's ROS node never sets dataset.sequence,
# so pipeline_config.yaml records its default '0' for every ROS run. SEQ=<n> overrides.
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
# eval_navqa.py refuses a DSG whose pipeline_config.yaml records another sequence. If the recorded one is
# the ROS node's default, use a copy with the true sequence (the run's own file is not changed).
if [ "$REC_SEQ" != "$SEQ" ]; then
    rm -f "$EVAL_DIR/pipeline_config.yaml"
    sed "0,/^\(\s*sequence:\s*\).*/s//\1'$SEQ'  # set by navqa_eval.sbatch; the run recorded '$REC_SEQ' (ROS node default)/" \
        "$OUT/pipeline_config.yaml" > "$EVAL_DIR/pipeline_config.yaml"
    echo "pipeline_config.yaml: sequence $REC_SEQ -> $SEQ (copy in $EVAL_DIR)"
fi

test -s "$WS/secrets/openai.env" || { echo "ERROR: no $WS/secrets/openai.env"; exit 1; }
set -a; . "$WS/secrets/openai.env"; set +a
test -n "${OPENAI_API_KEY:-}" || { echo "ERROR: OPENAI_API_KEY not set in openai.env"; exit 1; }
export APPTAINERENV_OPENAI_API_KEY=$OPENAI_API_KEY

export HF_HOME=$WS/cache/huggingface TORCH_HOME=$WS/cache/torch XDG_CACHE_HOME=$WS/cache
export EVAL_DIR MODEL SEEDS SEQ N_SAMPLES REPO_DIR QA_OUT Q_ARGS
export ROS_LOG_DIR=$EVAL_DIR/logs/ros
export ROS_DOMAIN_ID=$(( SLURM_JOB_ID % 100 + 1 ))   # shared GPU nodes: own DDS domain per job

echo "job      : $SLURM_JOB_ID on $(hostname), $(date)"
echo "image    : $IMG"
echo "run      : $RUN_DIR (sequence $SEQ)"
echo "eval dir : $EVAL_DIR"
echo "model    : $MODEL, seeds $SEEDS"
echo "questions: ${QUESTIONS:-DAAAM full OC-NaVQA} -> $EVAL_DIR/$QA_OUT"
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
git rev-parse HEAD > "$EVAL_DIR/repo_commit_$SLURM_JOB_ID.txt"

apptainer exec --nv \
    --bind "$WS" \
    --bind "$CK:/opt/ros2_ws/src/daaam/checkpoints" \
    "$IMG" bash -c '
set -euo pipefail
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
