#!/bin/bash
#SBATCH --job-name=daaam-setup-llm
#SBATCH --partition=intelsr_short
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x-%j.out
#
# One-time setup for local LLMs on Marvin (CPU job, no GPU; docs/local_llm.md):
#   1. the official vLLM Docker image as $WS/images/vllm-<version>.sif (about 10 GB download)
#   2. the model of one profile from scripts/llm_profiles.sh into $WS/cache/huggingface
# Finished parts are skipped, so a rerun continues a broken download.
# NOT YET TESTED ON MARVIN (written 20 Dec 2026 while it was down).
#
# Check the free space first (15 Dec 2026: Lustre nearly full, files took ~2.5x their size on disk):
#   lfs df -h /lustre/scratch
# Submit from the repo root:
#   sbatch slurm/setup_llm.sbatch fp8       # A40,  30.9 GB
#   sbatch slurm/setup_llm.sbatch bf16      # A100, 55.6 GB

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
REPO_DIR=$(git rev-parse --show-toplevel)
. "$REPO_DIR/scripts/llm_profiles.sh"
llm_profile "${1:?usage: sbatch slurm/setup_llm.sbatch <profile> (one of: $LLM_PROFILES)}"

WS=${WS:-$(ws_find daaam)}
SIF=$WS/images/vllm-$VLLM_VERSION.sif
export HF_HOME=$WS/cache/huggingface PYTHONNOUSERSITE=1
mkdir -p "$WS/images" "$HF_HOME"
echo "job      : $SLURM_JOB_ID on $(hostname), $(date)"

if [ ! -s "$SIF" ]; then
    # Same scratch choice as build.sbatch: node-local NVMe for unpacking the layers.
    export APPTAINER_CACHEDIR=${APPTAINER_CACHEDIR:-$WS/apptainer/cache}
    export APPTAINER_TMPDIR=/tmp/${USER}-vllm-${SLURM_JOB_ID}
    mkdir -p "$APPTAINER_CACHEDIR" "$APPTAINER_TMPDIR"
    trap 'rm -rf "$APPTAINER_TMPDIR"' EXIT
    # No def file: nothing is added to the image, only converted from Docker's format.
    apptainer pull --force "$SIF.partial" "docker://$VLLM_IMAGE"
    mv "$SIF.partial" "$SIF"
fi
ls -la "$SIF"

echo "model    : $LLM_REPO @ $LLM_REV"
apptainer exec --bind "$WS" "$SIF" hf download "$LLM_REPO" --revision "$LLM_REV"
echo "DONE, $(date)"
