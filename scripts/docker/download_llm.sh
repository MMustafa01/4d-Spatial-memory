#!/bin/bash
# Downloads one LLM profile (scripts/llm_profiles.sh) at its pinned revision into $WS/cache/huggingface.
# No GPU. Files already there are skipped, so a rerun continues a broken download.
#   scripts/docker/bg.sh scripts/docker/download_llm.sh nvfp4-qad      # 20.0 GB
set -euo pipefail
. "$(dirname "$0")/common.sh"
. "$REPO_DIR/scripts/llm_profiles.sh"
llm_profile "${1:?usage: download_llm.sh <profile> (one of: $LLM_PROFILES)}"
mkdir -p "$HF_HOME"
echo "$LLM_REPO @ $LLM_REV -> $HF_HOME"
docker run --rm --init --name "llm-download-$JOB_ID" --user "$(id -u):$(id -g)" \
    -e HOME="$WS/home" -e HF_HOME -v "$WS:$WS" \
    --entrypoint hf "$VLLM_IMAGE" download "$LLM_REPO" --revision "$LLM_REV"
echo "DONE, $(date)"
