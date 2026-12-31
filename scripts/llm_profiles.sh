# Local LLMs for the OC-NaVQA evaluation: which model, at which revision, with which vLLM flags.
# Sourced by both runners (scripts/docker/*.sh on gib087, slurm/*.sbatch on Marvin), so they serve
# the same model the same way. Explained in docs/local_llm.md.
#
#   llm_profile <profile>   sets LLM_REPO, LLM_REV, LLM_NAME, LLM_TAG and the array VLLM_ARGS
#
# To add a model: one more entry in the case below.
#
# Knobs (environment):
#   EFFORT=medium   thinking depth: off | low | medium | xhigh. Part of the results folder name.
#   THINK_BUDGET=8192  most thinking tokens per request; then the model must answer. Normal answers stay
#                   below 5000 tokens, but one in ~35 never stopped (20 Dec 2026, over 20000 tokens).
#   VLLM_PORT       port on 127.0.0.1 (default 8077; the Slurm job derives its own)
#   VLLM_EXTRA      extra `vllm serve` flags, e.g. VLLM_EXTRA="--max-model-len 32768"

# vLLM v0.35.0, pinned by digest: the Docker image and Marvin's .sif are the same software.
VLLM_VERSION=0.35.0
VLLM_IMAGE=vllm/vllm-openai@sha256:626d4b152473e627bf5e90e91e4e37a654e9e3701c27926e89acec55a6cc3c56
LLM_PROFILES="nvfp4-qad fp8 fp8-a40 bf16"

llm_profile() {
    local gpu_args thinking
    case "${1:-}" in
        nvfp4-qad)  # 4-bit, 20.0 GB: gib087 (RTX 5000 Ada, 32 GB)
            LLM_REPO=nvidia/Qwen3.8-27B-NVFP4-QAD
            LLM_REV=34ab1b382201436efdc9868de50921981585958b
            # The desktop uses ~1 GB of this GPU. Eager mode: no CUDA graphs; they gained only 2-3 % here
            # (21 Dec 2026), and vLLM's recipe reports out-of-memory with them on another 32 GB card.
            # 196608: the KV cache holds 227k tokens here; seq 6 needed more than 131072 (20 Dec 2026).
            gpu_args=(--gpu-memory-utilization 0.85 --max-model-len 196608 --enforce-eager) ;;
        fp8)        # 8-bit, 30.9 GB: Marvin sgpu (A100, 80 GB); on an A40 use fp8-a40
            LLM_REPO=Qwen/Qwen3.8-27B-FP8
            LLM_REV=c3a462cc3d38cf351f3b26cbd763469eeb74ef81
            gpu_args=(--gpu-memory-utilization 0.90 --max-model-len 262144) ;;  # the model's maximum: fits an A100 only
        fp8-a40)    # the fp8 weights within an A40 (46 GB): 27.9 GiB weights leave 11.6 GiB of KV cache at 0.90,
                    # 181k tokens; 262144 needs 16.5 GiB (job 29776249, 30 Dec 2026). 0.90 stays: DAAAM's eval loads
                    # CLIP and sentence-t5-xl onto the same GPU. Own name, so its results get their own folder.
            LLM_REPO=Qwen/Qwen3.8-27B-FP8
            LLM_REV=c3a462cc3d38cf351f3b26cbd763469eeb74ef81
            gpu_args=(--gpu-memory-utilization 0.90 --max-model-len 163840) ;;
        bf16)       # original weights, 55.6 GB: Marvin sgpu (A100, 80 GB)
            LLM_REPO=Qwen/Qwen3.8-27B
            LLM_REV=37561816e66b5b9153b1b64c10968c18c1e6f4a0
            gpu_args=(--gpu-memory-utilization 0.90 --max-model-len 262144) ;;
        *)  echo "ERROR: unknown LLM profile '${1:-}' (have: $LLM_PROFILES)" >&2; return 1 ;;
    esac
    LLM_NAME=qwen3.8-27b-$1
    EFFORT=${EFFORT:-medium}
    case "$EFFORT" in
        off)              thinking='{"enable_thinking": false}' ;;
        low|medium|xhigh) thinking="{\"reasoning_effort\": \"$EFFORT\"}" ;;
        *) echo "ERROR: EFFORT=$EFFORT (off, low, medium or xhigh)" >&2; return 1 ;;
    esac
    LLM_TAG=${LLM_NAME}_$EFFORT
    THINK_BUDGET=${THINK_BUDGET:-8192}
    [ "$EFFORT" = off ] && THINK_BUDGET=0      # 0: not sent
    # Text that ends the thinking when the budget is used up, as in Qwen's own budget examples.
    local stop='\n\nConsidering the limited time by the user, I have to give the solution based on the thinking directly now.\n</think>\n\n'
    VLLM_PORT=${VLLM_PORT:-8077}
    VLLM_ARGS=(
        "$LLM_REPO" --revision "$LLM_REV" --served-model-name "$LLM_NAME"
        --host 127.0.0.1 --port "$VLLM_PORT"            # this machine only
        --reasoning-parser qwen3                        # separate the thinking from the answer
        --enable-auto-tool-choice --tool-call-parser qwen3_coder  # turn Qwen's tool-call text into API tool calls
        --default-chat-template-kwargs "$thinking"
        --reasoning-config "{\"reasoning_start_str\": \"<think>\", \"reasoning_end_str\": \"$stop\"}"
        --override-generation-config '{"max_new_tokens": 16384}'  # backstop for requests without a budget
        --language-model-only                           # no vision encoder: the eval's tools return text
        --max-num-seqs 4                                # DAAAM asks one question at a time
        "${gpu_args[@]}"
    )
    # shellcheck disable=SC2206  # word splitting wanted
    [ -n "${VLLM_EXTRA:-}" ] && VLLM_ARGS+=($VLLM_EXTRA)
    return 0
}

# Address and one-time key of the server, in the same format as secrets/openai.env. Both machines
# are shared, so other users could reach a server without a key.
llm_write_env() {  # <file>
    ( umask 077; mkdir -p "$(dirname "$1")"
      printf 'OPENAI_BASE_URL=http://127.0.0.1:%s/v1\nOPENAI_API_KEY=%s\n' \
          "$VLLM_PORT" "$(od -An -N24 -tx1 /dev/urandom | tr -d ' \n')" > "$1" )
    chmod 600 "$1"
}

# Wait until the server answers. $1: command that fails once the server process is gone.
llm_wait_ready() {
    local start=$SECONDS
    until curl -sf -o /dev/null --max-time 5 "http://127.0.0.1:$VLLM_PORT/health"; do
        eval "$1" || { echo "ERROR: the vLLM server stopped during start-up"; return 1; }
        [ $((SECONDS - start)) -lt "${VLLM_START_TIMEOUT:-2400}" ] || { echo "ERROR: server not ready in time"; return 1; }
        sleep 5
    done
    echo "server ready after $((SECONDS - start)) s"
}

llm_record() {  # provenance of the server behind a result
    echo "profile:  $LLM_REPO @ $LLM_REV"
    echo "served:   $LLM_NAME, effort $EFFORT, thinking budget $THINK_BUDGET tokens"
    echo "vllm:     $VLLM_VERSION, $VLLM_IMAGE"
    echo "args:     ${VLLM_ARGS[*]}"
    echo "gpu:      $(nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader)"
}
