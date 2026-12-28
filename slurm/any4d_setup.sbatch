#!/bin/bash
#SBATCH --job-name=any4d-setup
#SBATCH --partition=mlgpu_short
#SBATCH --gres=gpu:a40:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=01:30:00
#SBATCH --output=logs/%x-%j.out
#
# Step A of the Any4D scene-flow signal test (28 Dec 2026): install Any4D (CMU AirLab, arXiv 2512.10935,
# Apache 2.0) next to the DAAAM image and run scripts/any4d/smoke.py on 4 CODa cam0 frames.
# The image is not changed. Layout under $WS/pyext/any4d-<commit>/:
#   src/   git clone of github.com/Any-4D/Any4D at ANY4D_COMMIT (any4d/ package + configs/), on PYTHONPATH
#   site/  pip --no-deps --target: UniCeption (JayKarhade fork, branch dev/any4d, pinned commit), utils3d
#          (commit pinned by Any4D), jaxtyping + wadler-lindig. Everything else Any4D imports is already
#          in the image (hydra-core 1.3.2, omegaconf, einops, opencv, rerun-sdk, natsort, orjson; checked
#          against container/pip.lock.txt). --no-deps because Any4D pins torch~=2.6 and the image has 2.8.
# Downloads: checkpoint airlabshare/any4d-checkpoint any4d_4v_combined.pth into $WS/cache/huggingface;
# DINOv2 ViT-L code + weights via torch.hub into $WS/cache/torch (UniCeption always builds the encoder
# from torch.hub; the Any4D checkpoint then overwrites the weights). GPU nodes have internet.
# GPU job because the smoke test needs one; the install itself takes a few minutes.
#   C=$(git rev-parse origin/feature/any4d-signal)
#   git show $C:slurm/any4d_setup.sbatch | REPO_COMMIT=$C sbatch
# Options (env): CODA_ROOT, SEQ, FRAMES="0 3 6 9", FORCE=1 (reinstall).
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
REPO_DIR=$(git rev-parse --show-toplevel)
REPO_COMMIT=${REPO_COMMIT:-$(git -C "$REPO_DIR" rev-parse HEAD)}
WS=${WS:-$(ws_find daaam)}
IMG=$(readlink -f "$WS/images/daaam.sif")
ANY4D_COMMIT=${ANY4D_COMMIT:-aa9f1b0d7ecdf44a6ef8cef93387be0093bdd497}
UNICEPTION_COMMIT=${UNICEPTION_COMMIT:-fc4b1f175c141500a2150e209dba286e6b82e2cf}
UTILS3D_COMMIT=${UTILS3D_COMMIT:-3913c65d81e05e47b9f367250cf8c0f7462a0900}
OUT=$WS/pyext/any4d-${ANY4D_COMMIT:0:7}
CODA_ROOT=${CODA_ROOT:-$WS/data/coda/segments/seq3_9400_11799}
SEQ=${SEQ:-3}; FRAMES=${FRAMES:-0 3 6 9}
FRAMES_DIR=$CODA_ROOT/2d_rect/cam0/$SEQ
test -d "$FRAMES_DIR" || { echo "ERROR: no $FRAMES_DIR"; exit 1; }
RUN_DIR=$WS/runs/$(date +%Y%m%d_%H%M)_any4d_smoke_${SLURM_JOB_ID}
P=$RUN_DIR/provenance
mkdir -p "$RUN_DIR/out" "$P" "$WS/cache/huggingface" "$WS/cache/torch"
TMP=/tmp/${USER}_any4d_${SLURM_JOB_ID}; mkdir -p "$TMP"
trap 'rm -rf "$TMP"; kill ${SMI_PID:-0} 2>/dev/null || true' EXIT
echo "$REPO_COMMIT" > "$P/repo_commit.txt"
git -C "$REPO_DIR" show "$REPO_COMMIT:scripts/any4d/smoke.py" > "$P/smoke.py"
git -C "$REPO_DIR" show "$REPO_COMMIT:slurm/any4d_setup.sbatch" > "$P/any4d_setup.sbatch"
[ -f "$CODA_ROOT/SEGMENT_INFO.txt" ] && cp "$CODA_ROOT/SEGMENT_INFO.txt" "$P/"
echo "job $SLURM_JOB_ID on $(hostname), $(date); repo $REPO_COMMIT; image $IMG"
echo "any4d $ANY4D_COMMIT -> $OUT; frames $FRAMES_DIR [$FRAMES]; run dir $RUN_DIR"
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used,power.draw --format=csv -l 1 > "$RUN_DIR/gpu.csv" &
SMI_PID=$!

export WS OUT ANY4D_COMMIT UNICEPTION_COMMIT UTILS3D_COMMIT FRAMES_DIR FRAMES P RUN_DIR TMP
set +e
apptainer exec --nv --bind "$WS" --bind "$TMP" "$IMG" bash -c '
set -euo pipefail
export PIP_BREAK_SYSTEM_PACKAGES=1 PIP_NO_CACHE_DIR=1 TMPDIR=$TMP
export HF_HOME=$WS/cache/huggingface TORCH_HOME=$WS/cache/torch
if [ ! -s "$OUT/BUILD_INFO.txt" ] || [ "${FORCE:-0}" = 1 ]; then
    rm -rf "$OUT.partial"; mkdir -p "$OUT.partial"
    git clone -q https://github.com/Any-4D/Any4D "$OUT.partial/src"
    git -C "$OUT.partial/src" checkout -q "$ANY4D_COMMIT"
    pip install --quiet --no-deps --target "$OUT.partial/site" \
        "git+https://github.com/JayKarhade/UniCeption.git@$UNICEPTION_COMMIT" \
        "git+https://github.com/EasternJournalist/utils3d.git@$UTILS3D_COMMIT" \
        "jaxtyping==0.3.11" "wadler-lindig>=0.1.3"
    {
      echo "any4d: github.com/Any-4D/Any4D @ $ANY4D_COMMIT (src/, on PYTHONPATH)"
      echo "uniception: github.com/JayKarhade/UniCeption @ $UNICEPTION_COMMIT (site/)"
      echo "utils3d: github.com/EasternJournalist/utils3d @ $UTILS3D_COMMIT (site/)"
      echo "jaxtyping 0.3.11 + wadler-lindig (site/)"
      echo "installed: $(date -u +%FT%TZ) by job ${SLURM_JOB_ID:-?}, pip --no-deps --target"
      echo "image: $(basename "$(readlink -f "$WS/images/daaam.sif")")"
      echo "site: $(ls "$OUT.partial/site" | tr "\n" " ")"
    } > "$OUT.partial/BUILD_INFO.txt"
    rm -rf "$OUT"; mv "$OUT.partial" "$OUT"
else
    echo "already installed: $OUT (FORCE=1 reinstalls)"
fi
cat "$OUT/BUILD_INFO.txt"
export PYTHONPATH=$OUT/src:$OUT/site:${PYTHONPATH:-}
# Public repo; the HF token is passed only if present (read from the file, never printed).
CKPT=$(HF_TOKEN=$(cat "$WS/secrets/hf_token" 2>/dev/null || true) python3 -c "
from huggingface_hub import hf_hub_download
print(hf_hub_download(\"airlabshare/any4d-checkpoint\", \"any4d_4v_combined.pth\"))
" | tail -1)
echo "checkpoint $CKPT $(du -h "$CKPT" | cut -f1)"
read -ra F <<< "$FRAMES"
cd "$TMP"
python3 "$P/smoke.py" --src "$OUT/src" --ckpt "$CKPT" --frames-dir "$FRAMES_DIR" --frames "${F[@]}" \
    --out "$RUN_DIR/out"
' > "$RUN_DIR/smoke.log" 2>&1
RC=$?
set -e
tail -40 "$RUN_DIR/smoke.log"
echo "exit $RC; run dir $RUN_DIR; $(date)"
exit $RC
