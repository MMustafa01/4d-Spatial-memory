#!/bin/bash
#SBATCH --job-name=mundo-weights
#SBATCH --partition=intelsr_short
#SBATCH --cpus-per-task=16
#SBATCH --mem=192G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x-%j.out
#
# Mundo renderer on Marvin, step 2 of 3 (CPU node): download the renderer's models (~144 GB, pinned revisions; a
# restarted job continues) into $WS/weights/mundo_render, then merge the Mundo LoRA into MiniMax-H3 and cut the
# result into one piece per GPU (Mundo's own mundo.render.weights, another ~66 GB).
# MiniMax-H3 has its own licence with territorial limits: https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/LICENSE
#   git show $C:slurm/mundo_weights.sbatch | REPO_COMMIT=$C sbatch --dependency=afterok:<build job>
# Options (env): GPUS (default 4).
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
REPO_DIR=$(git rev-parse --show-toplevel)
: "${REPO_COMMIT:?set REPO_COMMIT (see the header)}"
WS=${WS:-$(ws_find daaam)}
GPUS=${GPUS:-4}
MUNDO_COMMIT=$(git -C "$REPO_DIR" rev-parse "$REPO_COMMIT:Mundo")
export WS GPUS MUNDO=$WS/src/Mundo-${MUNDO_COMMIT:0:7} W=$WS/weights/mundo_render
IMG=$(readlink -f "$WS/images/mundo.sif")
mkdir -p "$W"
echo "job $SLURM_JOB_ID on $(hostname), $(date); repo $REPO_COMMIT; image $IMG; weights $W"

apptainer exec --bind "$WS" "$IMG" bash -c '
set -euo pipefail
export PYTHONPATH=$MUNDO HF_HOME=$WS/cache/huggingface HF_TOKEN_PATH=$WS/secrets/hf_token HF_HUB_DISABLE_PROGRESS_BARS=1
get() { local t=$SECONDS; hf download "$@" > /dev/null; echo "$1: $((SECONDS - t)) s"; }
get Luo-Yihang/Mundo mundo_lora.safetensors --revision cca93526cec394aac8270d16aaa6b15ed058acf5 --local-dir "$W"
get Comfy-Org/MiniMax-H3 diffusion_models/minimax_h3_ref2va_bf16.safetensors \
    vae/minimax_h3_video_vae_fp16.safetensors vae/minimax_h3_audio_vae_fp32.safetensors \
    text_encoders/qwen3vl_32b_minimax_h3_bf16.safetensors \
    --revision 7361244d1a5a44bb6d1b3e72b9b2fe3d7bba968e --local-dir "$W/MiniMax-H3"
get Qwen/Qwen3-VL-32B-Instruct --exclude "*.safetensors" \
    --revision 0cfaf48183f594c314753d30a4c4974bc75f3ccb --local-dir "$W/Qwen3-VL-32B-Instruct"
get Qwen/Qwen3-VL-8B-Instruct --revision 0c351dd01ed87e9c1b53cbc748cba10e6187ff3b --local-dir "$W/Qwen3-VL-8B-Instruct"
du -sh "$W"/* ; echo "downloads complete, $(date)"

OUT=$W/mundo_${GPUS}gpu
if [ ! -s "$OUT/meta.json" ]; then   # written last by mundo.render.weights
    python -m mundo.render.weights --base "$W/MiniMax-H3/diffusion_models/minimax_h3_ref2va_bf16.safetensors" \
        --lora "$W/mundo_lora.safetensors" --out "$OUT" --gpus "$GPUS"
fi
ls -l "$OUT"
'
echo "DONE: $W ($(du -sh "$W" | cut -f1)), $(date)"
