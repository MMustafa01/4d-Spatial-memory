#!/bin/bash
#SBATCH --job-name=mundo-render
#SBATCH --partition=mlgpu_short
#SBATCH --nodes=1
#SBATCH --gres=gpu:a40:4
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x-%j.out
#
# Mundo renderer on Marvin, step 3 of 3 (4 A40s on one node): proxy world + camera path -> realistic video.
# First Mundo's own office example as a test, then, only if that worked, our world:
#   git show $C:slurm/mundo_render.sbatch | REPO_COMMIT=$C sbatch [--dependency=afterok:<weights job>]
# Options (env): SCENE (folder with world/ and trajectory.json; default the EGG kitchen, empty = only the test),
# CHUNKS (2), HFOV (60), TEST (1; 0 skips the office test), STEPS (32), SEED (42).
# PREPARE_ONLY=1 stops before the video model: a quick test of the captioner and the split text encoder on 2 GPUs,
#   ... | REPO_COMMIT=$C PREPARE_ONLY=1 sbatch --partition=mlgpu_devel --gres=gpu:a40:2 --time=00:30:00
# Results: $WS/runs/mundo/render/<date>_<job>/{office,<scene>}/{video,proxy}.mp4
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
REPO_DIR=$(git rev-parse --show-toplevel)
: "${REPO_COMMIT:?set REPO_COMMIT (see the header)}"
WS=${WS:-$(ws_find daaam)}
SCENE=${SCENE-$WS/data/mundo/egg_kitchen_world2}
CHUNKS=${CHUNKS:-2}; HFOV=${HFOV:-60}; TEST=${TEST:-1}; STEPS=${STEPS:-32}; SEED=${SEED:-42}
MUNDO_COMMIT=$(git -C "$REPO_DIR" rev-parse "$REPO_COMMIT:Mundo")
MUNDO=$WS/src/Mundo-${MUNDO_COMMIT:0:7}
W=$WS/weights/mundo_render
IMG=$(readlink -f "$WS/images/mundo.sif")
test -s "$W/mundo_4gpu/meta.json" || { echo "ERROR: run slurm/mundo_weights.sbatch first"; exit 1; }
[ -z "$SCENE" ] || test -s "$SCENE/world/scene.json" || { echo "ERROR: no world in $SCENE"; exit 1; }

RUN_DIR=$WS/runs/mundo/render/$(date +%Y%m%d_%H%M)_${SLURM_JOB_ID}
P=$RUN_DIR/provenance
mkdir -p "$P"
XDG=/tmp/${USER}-mundo-render-${SLURM_JOB_ID}   # Mesa's scratch files; the job's own XDG_RUNTIME_DIR doesn't exist in the container
mkdir -m 700 "$XDG"
trap 'rm -rf "$XDG"; kill ${SMI_PID:-0} 2>/dev/null || true' EXIT
for f in scripts/mundo/render.py scripts/mundo/nccl_check.py slurm/mundo_render.sbatch; do
    git -C "$REPO_DIR" show "$REPO_COMMIT:$f" > "$P/$(basename "$f")"
done
printf "repo=%s\nmundo=%s\nimage=%s\nscene=%s\nchunks=%s\nhfov=%s\nsteps=%s\nseed=%s\n" \
    "$REPO_COMMIT" "$MUNDO_COMMIT" "$IMG" "$SCENE" "$CHUNKS" "$HFOV" "$STEPS" "$SEED" | tee "$P/settings.txt"
cat > "$P/mundo.json" <<JSON
{"renderer": {
  "weights": "$W/mundo_4gpu",
  "video_vae": "$W/MiniMax-H3/vae/minimax_h3_video_vae_fp16.safetensors",
  "audio_vae": "$W/MiniMax-H3/vae/minimax_h3_audio_vae_fp32.safetensors",
  "text_encoder": "$W/MiniMax-H3/text_encoders/qwen3vl_32b_minimax_h3_bf16.safetensors",
  "processor": "$W/Qwen3-VL-32B-Instruct",
  "captioner": "$W/Qwen3-VL-8B-Instruct",
  "gpus": [0, 1, 2, 3]}}
JSON
echo "job $SLURM_JOB_ID on $(hostname), $(date); run dir $RUN_DIR"
nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv,noheader
nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used,power.draw --format=csv -l 2 > "$RUN_DIR/gpu.csv" &
SMI_PID=$!

# USE_HUB_KERNELS=NO: transformers otherwise downloads and runs extra GPU code when a model is loaded.
inside() { apptainer exec --nv --bind "$WS" --bind "$XDG" \
    --env PYTHONPATH="$MUNDO",HF_HUB_OFFLINE=1,USE_HUB_KERNELS=NO,XDG_RUNTIME_DIR="$XDG" "$IMG" "$@"; }

check() { inside timeout -k 10 180 python -m torch.distributed.run --standalone --nproc_per_node="$SLURM_GPUS_ON_NODE" "$P/nccl_check.py"; }
if ! check; then
    echo "GPU-to-GPU transfers failed; trying without them (NCCL_P2P_DISABLE=1)"
    export NCCL_P2P_DISABLE=1
    check
fi

render() {   # name, then mundo's arguments
    local name=$1 t=$SECONDS rc=0; shift
    inside python "$P/render.py" render --config "$P/mundo.json" --steps "$STEPS" --seed "$SEED" \
        --out "$RUN_DIR/$name" "$@" > "$RUN_DIR/$name.log" 2>&1 || rc=$?
    echo "== $name: exit code $rc, $(( (SECONDS - t) / 60 )) min, peak GPU memory so far:" \
        "$(awk -F', ' 'NR>1 {v=$4+0; if (v>m[$2]) m[$2]=v} END {for (i in m) printf "GPU%s %d MiB  ", i, m[i]}' "$RUN_DIR/gpu.csv")"
    if [ "$rc" != 0 ]; then
        tail -30 "$RUN_DIR/$name.log"
        tail -40 "$RUN_DIR/$name"/work-*/sampler.log 2>/dev/null || true
        exit 1
    fi
    grep -E "text encoder|prepared|finished|chunks" "$RUN_DIR/$name.log" || true
}

T=$MUNDO/examples/assets/office
[ "$TEST" = 0 ] || render office --world "$T/world" --trajectory "$T/trajectory.json" --contexts "$T/contexts.json"
[ -z "$SCENE" ] || render "$(basename "$SCENE")" --world "$SCENE/world" --trajectory "$SCENE/trajectory.json" \
    --chunks "$CHUNKS" --hfov "$HFOV"
echo "DONE: $RUN_DIR, $(date)"
