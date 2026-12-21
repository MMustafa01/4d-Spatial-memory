#!/bin/bash
# Hosts a local LLM with vLLM behind an OpenAI-compatible API on 127.0.0.1:8077.
#   scripts/docker/serve_llm.sh start nvfp4-qad   start and wait until it answers (minutes: loads 20 GB)
#   scripts/docker/serve_llm.sh status            container, GPU memory
#   scripts/docker/serve_llm.sh logs              follow the server log (Ctrl-C stops following, not the server)
#   scripts/docker/serve_llm.sh stop [log file]   stop it and free the GPU (optionally keep the log)
# scripts/docker/navqa_eval.sh with LLM=<profile> does start and stop by itself.
# Address and key for clients: $WS/secrets/vllm.env (new key at every start). See docs/local_llm.md.
set -euo pipefail
. "$(dirname "$0")/common.sh"
. "$REPO_DIR/scripts/llm_profiles.sh"
NAME=daaam-vllm            # the daaam- prefix makes gpu_guard refuse other GPU jobs while it runs
ENV_FILE=$WS/secrets/vllm.env

case "${1:-}" in
start)
    llm_profile "${2:?usage: serve_llm.sh start <profile> (one of: $LLM_PROFILES)}"
    gpu_guard
    if ss -ltnH "sport = :$VLLM_PORT" | grep -q .; then
        echo "ERROR: port $VLLM_PORT is in use; set VLLM_PORT=<other port>"; exit 1
    fi
    docker rm "$NAME" >/dev/null 2>&1 || true     # leftover of a crashed start
    llm_write_env "$ENV_FILE"
    VLLM_API_KEY=$(sed -n 's/^OPENAI_API_KEY=//p' "$ENV_FILE"); export VLLM_API_KEY
    llm_record
    # As on Marvin: our user, $WS at the same path, host network (127.0.0.1 is then the PC itself,
    # so the DAAAM container reaches it). --ipc=host: PyTorch needs more than Docker's 64 MB /dev/shm.
    # HF_HUB_OFFLINE: serve only what download_llm.sh fetched.
    docker run -d --name "$NAME" --gpus all --network host --ipc=host \
        --user "$(id -u):$(id -g)" -e HOME="$WS/home" -e HF_HOME -e XDG_CACHE_HOME -e HF_HUB_OFFLINE=1 \
        -e VLLM_API_KEY -e VLLM_NO_USAGE_STATS=1 -v "$WS:$WS" \
        "$VLLM_IMAGE" "${VLLM_ARGS[@]}" >/dev/null
    llm_wait_ready "docker ps -q --filter name=^$NAME\$ | grep -q ." \
        || { docker logs --tail 60 "$NAME"; echo "(full log: docker logs $NAME)"; exit 1; }
    echo "model '$LLM_NAME' at http://127.0.0.1:$VLLM_PORT/v1, key in $ENV_FILE"
    ;;
stop)
    [ -n "${2:-}" ] && docker logs "$NAME" > "$2" 2>&1 || true
    docker stop -t 30 "$NAME" >/dev/null 2>&1 || true
    docker rm "$NAME" >/dev/null 2>&1 || true
    rm -f "$ENV_FILE"
    echo "server stopped" ;;
status)
    docker ps -a --filter "name=^$NAME\$" --format 'table {{.Names}}\t{{.Status}}'
    nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu --format=csv ;;
logs)
    docker logs -f --tail 200 "$NAME" ;;
*)  sed -n '2,9p' "$0"; exit 1 ;;
esac
