#!/bin/bash
#SBATCH --job-name=caption-setup
#SBATCH --account=ag_ifi_blum
#SBATCH --partition=intelsr_short
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out
#
# One-time setup of the caption test (CPU job): downloads nvidia/DAM-3B-Video (7.1 GB, no login needed; NVIDIA
# Noncommercial License) into $WS/cache/huggingface. Everything else the test needs is already on Marvin.
# A rerun continues a broken download.
#   C=$(git rev-parse origin/feature/caption-test); git show $C:slurm/caption_setup.sbatch | sbatch
set -euo pipefail
WS=${WS:-$(ws_find daaam)}
export HF_HOME=$WS/cache/huggingface PYTHONNOUSERSITE=1 HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_DISABLE_TELEMETRY=1
echo "job $SLURM_JOB_ID on $(hostname), $(date)"
apptainer exec --bind "$WS" "$WS/images/vllm-0.35.0.sif" \
    hf download nvidia/DAM-3B-Video --revision 6bcfdb647af92d7fbbedc2343f1efe661caf01ab
D=$HF_HOME/hub/models--nvidia--DAM-3B-Video
# Downloading by commit leaves no "main", but DAAAM's loader asks for "main" and the test runs offline.
mkdir -p "$D/refs"
printf 6bcfdb647af92d7fbbedc2343f1efe661caf01ab > "$D/refs/main"
du -shL "$D/snapshots"
echo "DONE, $(date)"
