#!/bin/bash
# Runs INSIDE the DAAAM image; started by slurm/navqa_eval.sbatch and scripts/docker/navqa_eval.sh, which set:
#   EVAL_DIR, MODEL, SEEDS, SEQ, N_SAMPLES, REPO_DIR, QA_OUT, Q_ARGS
#   THINK_BUDGET   most thinking tokens per request (local LLM only, scripts/llm_profiles.sh)
#   KEY_FILE   file with OPENAI_API_KEY (and OPENAI_BASE_URL for a local server); read here, so the key
#              never shows up on a command line or in the log
#   LLM_TEMPERATURE  sampling temperature sent with every LLM request of the summaries and the questions
#              (0 = greedy, repeatable); unset: none sent (DAAAM's behaviour; vLLM then uses the model's defaults)
#   PARALLEL_SEEDS=1  one evaluation process per seed at the same time (local LLM: the server answers several
#              requests at once). Then one more call only aggregates.
#   PHASES     "prepare qa" (default) or one of them:
#                prepare  embeddings + place clustering; no LLM involved
#                qa       region summaries + questions; needs the LLM
#              A local LLM server starts between the two, so they don't compete for GPU memory.
# Finished steps (output file exists) are skipped.
set -euo pipefail
D=/opt/ros2_ws/src/daaam
cd "$D"
PHASES=${PHASES:-prepare qa}
export PYTHONUNBUFFERED=1   # show each answer in the log as it comes, not at the end
step() { echo; echo "=== $1  $(date +%H:%M:%S)"; }

if [[ " $PHASES " == *" prepare "* ]]; then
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
fi

if [[ " $PHASES " == *" qa "* ]]; then
    set -a; . "$KEY_FILE"; set +a
    if [ -n "${OPENAI_BASE_URL:-}" ]; then
        step "smoke test ($MODEL at $OPENAI_BASE_URL)"
        python3 "$REPO_DIR/scripts/smoke_llm.py" --model "$MODEL" 2>&1 | tee "$EVAL_DIR/logs/smoke_llm.log"
        # Local: no cost; a thinking model on one GPU can need more than DAAAM's 120 s per request.
        LLM_ARGS="--timeout 900 --thinking-budget ${THINK_BUDGET:-0} --final-turn --send-seed --price-in 0 --price-out 0"
        [ "${PARALLEL_SEEDS:-0}" = 1 ] || LLM_ARGS+=" --trace $EVAL_DIR/logs/llm_trace_$(date +%Y%m%d_%H%M%S).jsonl"
    fi
    SUMMARIZE=(python3 scripts/summarize_regions.py)
    if [ -n "${LLM_TEMPERATURE:-}" ]; then
        SUMMARIZE=(python3 "$REPO_DIR/scripts/llm_temperature.py" "$LLM_TEMPERATURE" scripts/summarize_regions.py)
        LLM_ARGS="${LLM_ARGS:-} --temperature $LLM_TEMPERATURE"
    fi
    if [ ! -s "$EVAL_DIR/clustered_dsg_with_summaries.json" ]; then
        step "summarize_regions ($MODEL${LLM_TEMPERATURE:+, temperature $LLM_TEMPERATURE})"
        "${SUMMARIZE[@]}" --data-dir "$EVAL_DIR" --model-name "$MODEL" \
            --n-samples "$N_SAMPLES" 2>&1 | tee "$EVAL_DIR/logs/summarize_regions.log"
    fi
    # shellcheck disable=SC2086  # word splitting wanted
    eval_navqa() {  # <seeds> [extra args]
        local seeds=$1; shift
        python3 "$REPO_DIR/scripts/eval_navqa_model.py" --daaam-dir "$D" --model "$MODEL" --seeds "$seeds" $Q_ARGS \
            ${LLM_ARGS:-} "$@" --out "$EVAL_DIR/$QA_OUT" "$SEQ=$EVAL_DIR/clustered_dsg_with_summaries.json"
    }
    if [ "${PARALLEL_SEEDS:-0}" = 1 ]; then
        step "eval_navqa ($MODEL, seeds $SEEDS, in parallel)"
        pids=()
        for s in ${SEEDS//,/ }; do
            # own log and trace per seed; the parallel outputs would interleave otherwise
            if [ -n "${LLM_ARGS:-}" ]; then trace=(--trace "$EVAL_DIR/logs/llm_trace_seed${s}_$(date +%Y%m%d_%H%M%S).jsonl"); else trace=(); fi
            eval_navqa "$s" "${trace[@]}" > "$EVAL_DIR/logs/eval_navqa_seed$s.log" 2>&1 &
            pids+=($!); echo "seed $s: pid $!, log $EVAL_DIR/logs/eval_navqa_seed$s.log"
        done
        failed=0
        for p in "${pids[@]}"; do wait "$p" || failed=1; done
        [ $failed = 0 ] || { echo "ERROR: a seed failed, see logs/eval_navqa_seed*.log"; exit 1; }
        grep -h "^\[seq" "$EVAL_DIR"/logs/eval_navqa_seed*.log | grep -E "\] \{" | tee -a "$EVAL_DIR/logs/eval_navqa.log"
        step "aggregate seeds $SEEDS"
    else
        step "eval_navqa ($MODEL, seeds $SEEDS)"
    fi
    # Sequential: answers every seed. Parallel: all seeds are done, so this only aggregates.
    eval_navqa "$SEEDS" 2>&1 | tee -a "$EVAL_DIR/logs/eval_navqa.log"
fi
