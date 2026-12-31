#!/bin/bash
#SBATCH --job-name=daaam-navqa
#SBATCH --account=ag_ifi_blum
#SBATCH --partition=mlgpu_short
#SBATCH --gres=gpu:a40:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x-%j.out
#
# OC-NaVQA evaluation of one finished run: DAAAM's post-processing (RUNNING.md section 6) and its
# eval_navqa.py (EVAL.md), with the LLM switched to $MODEL (DAAAM's default gpt-5-mini was shut down
# 11 Dec 2026) or to a local one with LLM=<profile>. Nothing in the run's own output folder is changed: everything goes to a new folder
#   <run dir>/eval_<model>/   symlinks to the run's dsg.json, corrections.yaml, background_objects.yaml,
#                             pipeline_config.yaml; then dsg_updated.json, clustered_dsg.json,
#                             region_summaries.yaml, clustered_dsg_with_summaries.json, oc_navqa/ results
# Steps already done (output file exists) are skipped, so the same command with more seeds only runs
# the eval for the new seeds.
#
# Local LLM (free; docs/local_llm.md): LLM=<profile> from scripts/llm_profiles.sh. One-time setup per profile:
# slurm/setup_llm.sbatch. The vLLM server runs in the background of this job, on the same GPU.
# Results: eval_<model>_<effort>/. NOT YET TESTED ON MARVIN (written 20 Dec 2026 while it was down).
#   LLM=fp8-a40 sbatch slurm/navqa_eval.sbatch $WS/runs/<run>                                       # A40, 160k context
#   LLM=bf16 sbatch --partition=sgpu_short --gres=gpu:a100:1 slurm/navqa_eval.sbatch $WS/runs/<run>  # A100
#
# Without LLM=: OpenAI API, PAID. Needs the key in $WS/secrets/openai.env (OPENAI_API_KEY=..., mode 600).
# It is read inside the container and never printed.
#
# Submit from the repo root on Marvin:
#   mkdir -p logs
#   SEEDS=0 sbatch slurm/navqa_eval.sbatch $WS/runs/20261216_0057_seq0_q100_29640941
#   SEEDS=0,1,2 sbatch slurm/navqa_eval.sbatch $WS/runs/20261216_0057_seq0_q100_29640941
# Pinned code (no checkout switch on Marvin): REPO_COMMIT=<hash> runs scripts/ and the question files from that
# commit (git archive into $WS/tmp), and the run dir can come as RUN=<dir> when the script comes on stdin:
#   C=$(git rev-parse origin/<branch>); git show $C:slurm/navqa_eval.sbatch | REPO_COMMIT=$C RUN=<run dir> \
#       LLM=fp8-a40 LLM_TEMPERATURE=0 QUESTIONS=analysis/results/seq3_segment/segment_questions.json sbatch
# LLM_TEMPERATURE=0: every LLM request (region summaries, questions) sent with temperature 0 (greedy, repeatable);
# results in eval_<model>_<effort>_t0/. Unset: no temperature sent, as DAAAM does.
# Split run: QUESTIONS = the split's question file (analysis/qa_segment.py); results go to oc_navqa_<split>/:
#   QUESTIONS=analysis/results/seq3_segment/segment_questions.json SEEDS=0,1,2 \
#       sbatch slurm/navqa_eval.sbatch $WS/runs/20261217_1104_seq3_seg9400-11799_q100_29652401

set -euo pipefail
RUN_DIR=${1:-${RUN:?usage: sbatch slurm/navqa_eval.sbatch <run dir>  (or RUN=<run dir> with the script on stdin)}}
RUN_DIR=$(readlink -f "$RUN_DIR")
cd "$SLURM_SUBMIT_DIR"
REPO_DIR=$(git rev-parse --show-toplevel)
cd "$REPO_DIR"
if [ -n "$(git status --porcelain)" ]; then
    echo "ERROR: uncommitted changes in $REPO_DIR (commit and push on the laptop, then git pull):"
    git status --short; exit 1
fi
REPO_COMMIT=${REPO_COMMIT:-}
if [ -n "$REPO_COMMIT" ]; then
    SNAP=$(ws_find daaam)/tmp/repo_${REPO_COMMIT:0:12}_$SLURM_JOB_ID
    mkdir -p "$SNAP"
    git -C "$REPO_DIR" archive "$REPO_COMMIT" scripts analysis/results | tar -x -C "$SNAP"
    echo "code     : $REPO_COMMIT (snapshot $SNAP)"
    REPO_DIR=$SNAP
fi

WS=${WS:-$(ws_find daaam)}
IMG=$(readlink -f "$WS/images/daaam.sif")
CK=$WS/checkpoints
export HF_HOME=$WS/cache/huggingface TORCH_HOME=$WS/cache/torch XDG_CACHE_HOME=$WS/cache
LLM=${LLM:-}
if [ -n "$LLM" ]; then
    VLLM_PORT=${VLLM_PORT:-$(( 20000 + SLURM_JOB_ID % 10000 ))}   # shared nodes: own port per job
    . "$REPO_DIR/scripts/llm_profiles.sh"; llm_profile "$LLM"
    MODEL=$LLM_NAME; TAG=$LLM_TAG${LLM_TEMPERATURE:+_t$LLM_TEMPERATURE}
    KEY_FILE=$WS/secrets/vllm_$SLURM_JOB_ID.env
    VLLM_SIF=$WS/images/vllm-$VLLM_VERSION.sif
    test -s "$VLLM_SIF" || { echo "ERROR: no $VLLM_SIF (sbatch slurm/setup_llm.sbatch $LLM)"; exit 1; }
else
    MODEL=${MODEL:-gpt-5.6-luna}; TAG=$MODEL
    KEY_FILE=$WS/secrets/openai.env
fi
SEEDS=${SEEDS:-0}
N_SAMPLES=${N_SAMPLES:-20}            # summarize_regions.py default, as in RUNNING.md
QUESTIONS=${QUESTIONS:-}              # empty: DAAAM's full OC-NaVQA question file

# The folder holding DAAAM's dsg.json: output/coda/out_*/ for ROS runs, one level deeper
# (out_<A>/out_<B>/) for no-ROS runs (slurm/noros_run.sbatch); Hydra's own dsg.json files are skipped.
DSG=$(find "$RUN_DIR/output/coda" -name dsg.json -not -path '*hydra_output*' | sort | head -1)
test -n "$DSG" || { echo "ERROR: no DAAAM dsg.json under $RUN_DIR/output/coda"; exit 1; }
OUT=$(dirname "$DSG")
# The sequence comes from the run folder name (<date>_seq<N>...): DAAAM's ROS node never sets dataset.sequence,
# so pipeline_config.yaml records its default '0' for every ROS run. SEQ=<n> overrides.
SEQ=${SEQ:-$(basename "$RUN_DIR" | sed -n 's/.*_seq\([0-9]\+\).*/\1/p')}
test -n "$SEQ" || { echo "ERROR: no _seq<N> in $RUN_DIR; give SEQ=<n>"; exit 1; }
REC_SEQ=$(sed -n "s/^\s*sequence:\s*['\"]\?\([0-9]\+\).*/\1/p" "$OUT/pipeline_config.yaml" | head -1)
EVAL_DIR=$RUN_DIR/eval_$TAG
QA_OUT=oc_navqa; Q_ARGS=
if [ -n "$QUESTIONS" ]; then
    [ "${QUESTIONS#/}" = "$QUESTIONS" ] && [ -s "$REPO_DIR/$QUESTIONS" ] && QUESTIONS=$REPO_DIR/$QUESTIONS   # repo-relative
    QUESTIONS=$(readlink -f "$QUESTIONS"); test -s "$QUESTIONS" || { echo "ERROR: no $QUESTIONS"; exit 1; }
    QA_OUT=oc_navqa_$(basename "$(dirname "$QUESTIONS")"); Q_ARGS="--questions $QUESTIONS"
fi
QA_OUT=$QA_OUT${RUN_LABEL:+_$RUN_LABEL}   # RUN_LABEL: separate results folder, e.g. for a speed test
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

if [ -z "$LLM" ]; then
    grep -qs '^OPENAI_API_KEY=.' "$KEY_FILE" || { echo "ERROR: no OPENAI_API_KEY in $KEY_FILE"; exit 1; }
fi

LLM_TEMPERATURE=${LLM_TEMPERATURE:-}
export EVAL_DIR MODEL SEEDS SEQ N_SAMPLES REPO_DIR QA_OUT Q_ARGS KEY_FILE LLM_TEMPERATURE
export ROS_LOG_DIR=$EVAL_DIR/logs/ros
export ROS_DOMAIN_ID=$(( SLURM_JOB_ID % 100 + 1 ))   # shared GPU nodes: own DDS domain per job

echo "job      : $SLURM_JOB_ID on $(hostname), $(date)"
echo "image    : $IMG"
echo "run      : $RUN_DIR (sequence $SEQ)"
echo "eval dir : $EVAL_DIR"
echo "model    : $TAG, seeds $SEEDS, temperature ${LLM_TEMPERATURE:-not sent}"
echo "questions: ${QUESTIONS:-DAAAM full OC-NaVQA} -> $EVAL_DIR/$QA_OUT"
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
echo "${REPO_COMMIT:-$(git rev-parse HEAD)}" > "$EVAL_DIR/repo_commit_$SLURM_JOB_ID.txt"

# navqa_phase "<phases>" [apptainer options]
navqa_phase() {
    local phases=$1; shift
    PHASES=$phases THINK_BUDGET=${THINK_BUDGET:-0} PARALLEL_SEEDS=${PARALLEL_SEEDS:-0} apptainer exec "$@" \
        --bind "$WS" \
        --bind "$CK:/opt/ros2_ws/src/daaam/checkpoints" \
        "$IMG" bash "$REPO_DIR/scripts/navqa_eval_inner.sh"
}
if [ -z "$LLM" ]; then
    navqa_phase "prepare qa" --nv
else
    # Embeddings and clusters don't depend on the LLM: take them from another eval of this run if
    # there is one, so that all LLMs answer from the same graph.
    for f in dsg_updated.json clustered_dsg.json; do
        [ -s "$EVAL_DIR/$f" ] && continue
        SRC=$(ls "$RUN_DIR"/eval_*/"$f" 2>/dev/null | head -1 || true)
        [ -n "$SRC" ] && cp "$SRC" "$EVAL_DIR/$f" && echo "$f: copied from $(basename "$(dirname "$SRC")")"
    done
    if [ ! -s "$EVAL_DIR/dsg_updated.json" ] || [ ! -s "$EVAL_DIR/clustered_dsg.json" ]; then
        navqa_phase prepare --nv
    fi

    # --- vLLM server in the background of this job ---
    SERVER_LOG=$EVAL_DIR/logs/vllm_server_$SLURM_JOB_ID.log
    llm_write_env "$KEY_FILE"
    llm_record | tee "$EVAL_DIR/llm_server_$SLURM_JOB_ID.txt"
    # PYTHONNOUSERSITE: Apptainer mounts $HOME, and packages in ~/.local would shadow the image's.
    VLLM_API_KEY=$(sed -n 's/^OPENAI_API_KEY=//p' "$KEY_FILE") HF_HUB_OFFLINE=1 \
    VLLM_NO_USAGE_STATS=1 PYTHONNOUSERSITE=1 \
        apptainer exec --nv --bind "$WS" "$VLLM_SIF" vllm serve "${VLLM_ARGS[@]}" > "$SERVER_LOG" 2>&1 &
    SERVER_PID=$!
    trap 'kill $SERVER_PID 2>/dev/null || true; wait $SERVER_PID 2>/dev/null || true; rm -f "$KEY_FILE"' EXIT
    llm_wait_ready "kill -0 $SERVER_PID 2>/dev/null" || { tail -60 "$SERVER_LOG"; exit 1; }
    # No --nv: DAAAM's text encoders run on the CPU, as on gib087; the model has the GPU to itself.
    navqa_phase qa
fi

echo
echo "done $(date)"
ls -la "$EVAL_DIR" "$EVAL_DIR/$QA_OUT" 2>/dev/null || true
