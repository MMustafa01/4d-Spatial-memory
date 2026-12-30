#!/bin/bash
#SBATCH --job-name=caption-test
#SBATCH --account=ag_ifi_blum
#SBATCH --partition=mlgpu_short
#SBATCH --gres=gpu:a40:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out
#
# Caption test: do other captioners fix the wrong captions behind the missed OC-NaVQA questions, without breaking good
# ones? 58 objects with a known answer (scripts/captions/cases.csv) + CONTROLS random ones per sequence, all from the
# finished baseline runs; no map is built and nothing in those runs is changed. Captioners:
#   dam_again_0..2  DAM-3B asked again exactly as DAAAM does (what luck alone fixes)
#   dam_video       DAM-3B-Video on 8 images, masks from SAM 2.1
#   qwen_crop, qwen_full, qwen_multi   Qwen3.8-27B-FP8 on the crop / + whole image / + crops from other moments
# Needs slurm/caption_setup.sbatch done. Results: $WS/runs/<date>_captions_<job>/set/captions/*.json, score.txt, and
# rating/index.html for the blind judgement of the random objects. Finished captioners are kept if a later one fails.
#   C=$(git rev-parse origin/feature/caption-test)
#   git show $C:slurm/caption_test.sbatch | REPO_COMMIT=$C sbatch
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
REPO_DIR=$(git rev-parse --show-toplevel)
REPO_COMMIT=${REPO_COMMIT:?give the commit, see the header}
CONTROLS=${CONTROLS:-10}
WS=${WS:-$(ws_find daaam)}
IMG=$(readlink -f "$WS/images/daaam.sif")
CK=$WS/checkpoints
SAM=$CK/sam2/sam2.1_hiera_base_plus.pt
export HF_HOME=$WS/cache/huggingface TORCH_HOME=$WS/cache/torch HF_HUB_OFFLINE=1 PYTHONNOUSERSITE=1
test -s "$SAM" || { echo "ERROR: missing $SAM"; exit 1; }
test -s "$HF_HOME/hub/models--nvidia--DAM-3B-Video/refs/main" || { echo "ERROR: run slurm/caption_setup.sbatch first"; exit 1; }

RUN_DIR=$WS/runs/$(date +%Y%m%d_%H%M)_captions_$SLURM_JOB_ID
P=$RUN_DIR/provenance SET=$RUN_DIR/set
TMP=/tmp/${USER}_captions_$SLURM_JOB_ID
mkdir -p "$SET" "$P" "$TMP/output"
trap 'rm -rf "$TMP"' EXIT
echo "$REPO_COMMIT" > "$P/repo_commit.txt"
git -C "$REPO_DIR" archive "$REPO_COMMIT" scripts/captions scripts/llm_profiles.sh slurm/caption_test.sbatch | tar x -C "$P"
CODE=$P/scripts/captions
echo "job $SLURM_JOB_ID on $(hostname), $(date); repo $REPO_COMMIT; image $IMG; run dir $RUN_DIR"
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader

daaam() {  # [apptainer options] -- <command>: run in the DAAAM image
    local opt=(); while [ "$1" != -- ]; do opt+=("$1"); shift; done; shift
    apptainer exec "${opt[@]}" --bind "$WS" --bind "$TMP" --bind "$CK:/opt/ros2_ws/src/daaam/checkpoints" \
        --bind "$TMP/output:/opt/ros2_ws/src/daaam/output" --pwd /opt/ros2_ws/src/daaam "$IMG" "$@"
}
FAILED=
step() {  # <name> <command...>: log to a file, print the last lines, carry on after a failure
    local name=$1 t=$SECONDS; shift
    if "$@" > "$RUN_DIR/$name.log" 2>&1; then echo "== $name: $((SECONDS - t)) s"; grep -E "^(seq |[0-9]+ objects|dam_|qwen_)" "$RUN_DIR/$name.log" || true
    else echo "== $name FAILED after $((SECONDS - t)) s"; tail -30 "$RUN_DIR/$name.log"; FAILED="$FAILED $name"; return 1; fi
}
step build_set daaam -- python3 "$CODE/build_set.py" --runs "$WS/runs" --raw "$WS/data/coda/baseline" --out "$SET" --controls "$CONTROLS" || exit 1
step dam_image daaam --nv -- python3 "$CODE/run_dam.py" "$SET" image || true
step track_context daaam --nv -- python3 "$CODE/track_context.py" "$SET" --checkpoint "$SAM" || exit 1
step dam_video daaam --nv -- python3 "$CODE/run_dam.py" "$SET" video || true

# --- Qwen behind a vLLM server on the same GPU, started as for the QA evaluation, but with the image encoder ---
VLLM_PORT=$(( 20000 + SLURM_JOB_ID % 10000 )); EFFORT=off
. "$P/scripts/llm_profiles.sh"; llm_profile fp8
ARGS=()
for x in "${VLLM_ARGS[@]}"; do [ "$x" = --language-model-only ] || ARGS+=("$x"); done
VLLM_ARGS=("${ARGS[@]}" --max-model-len 32768 --max-num-seqs 8)     # for repeated options the last one counts
KEY_FILE=$WS/secrets/vllm_$SLURM_JOB_ID.env
llm_write_env "$KEY_FILE"
llm_record > "$P/llm_server.txt"
VLLM_API_KEY=$(sed -n 's/^OPENAI_API_KEY=//p' "$KEY_FILE") VLLM_NO_USAGE_STATS=1 \
    apptainer exec --nv --bind "$WS" "$WS/images/vllm-$VLLM_VERSION.sif" vllm serve "${VLLM_ARGS[@]}" > "$RUN_DIR/vllm_server.log" 2>&1 &
SERVER_PID=$!
trap 'kill $SERVER_PID 2>/dev/null || true; wait $SERVER_PID 2>/dev/null || true; rm -rf "$KEY_FILE" "$TMP"' EXIT
if VLLM_START_TIMEOUT=1500 llm_wait_ready "kill -0 $SERVER_PID 2>/dev/null"; then
    step qwen daaam -- bash -c 'set -a; . "$1"; set +a; exec python3 "$2/run_vlm.py" "$3" --model "$4"' _ "$KEY_FILE" "$CODE" "$SET" "$LLM_NAME" || true
else
    tail -40 "$RUN_DIR/vllm_server.log"; FAILED="$FAILED vllm_server"
fi

HAVE=(daaam)
for c in dam_again_0 dam_video qwen_full qwen_multi; do [ -s "$SET/captions/$c.json" ] && HAVE+=("$c"); done
step rating_page daaam -- python3 "$CODE/make_rating_page.py" "$SET" --conditions "${HAVE[@]}" || true
daaam -- python3 "$CODE/score.py" "$SET" --show > "$RUN_DIR/score.txt" && sed '/^s[0-9]*_/,$d' "$RUN_DIR/score.txt"
[ -z "$FAILED" ] || { echo "FAILED:$FAILED ($RUN_DIR)"; exit 1; }
echo "DONE: $RUN_DIR, $((SECONDS / 60)) min, $(date)"
