#!/bin/bash
#SBATCH --job-name=sam3-setup
#SBATCH --partition=intelsr_short
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out
#
# Installs SAM 3.1 (facebookresearch/sam3, pinned commit, SAM License) for the offline masklet test
# (scripts/sam3/masklets.py, slurm/sam3_masklets.sbatch) into $WS/pyext/sam3-<commit>/ and downloads the
# gated checkpoint facebook/sam3.1 (sam3.1_multiplex.pt + config.json) into $WS/cache/huggingface.
# The image is not changed: the masklet job puts the folder on PYTHONPATH.
# --no-deps: the image already has torch 2.8 cu128, numpy 1.26, timm, iopath, ftfy, regex, tqdm,
# huggingface_hub (checked 28 Dec). ftfy is 6.3.1, SAM 3 pins 6.1.1 (tokenizer text cleaning only).
# model_builder.py imports pkg_resources; if the image's setuptools no longer has it, setuptools<81 goes
# into the folder too. Needs the HF token in $WS/secrets/hf_token (read here, never printed).
#   git show <commit>:slurm/sam3_setup.sbatch | REPO_COMMIT=<commit> sbatch
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
WS=${WS:-$(ws_find daaam)}
IMG=$(readlink -f "$WS/images/daaam.sif")
SAM3_COMMIT=${SAM3_COMMIT:-8a0d491a3db545df8ef4a72893a01dbb5de8a33d}
OUT=$WS/pyext/sam3-${SAM3_COMMIT:0:7}
test -s "$WS/secrets/hf_token" || { echo "ERROR: no $WS/secrets/hf_token"; exit 1; }
TMP=/tmp/${USER}_sam3_${SLURM_JOB_ID}
mkdir -p "$TMP" "$WS/cache/huggingface"
trap 'rm -rf "$TMP"' EXIT
echo "job $SLURM_JOB_ID on $(hostname), $(date); image $IMG; sam3 $SAM3_COMMIT -> $OUT"
export OUT SAM3_COMMIT TMP WS HF_HOME=$WS/cache/huggingface

apptainer exec --bind "$WS" --bind "$TMP" "$IMG" bash -c '
set -euo pipefail
export PIP_BREAK_SYSTEM_PACKAGES=1 PIP_NO_CACHE_DIR=1 TMPDIR=$TMP
if [ ! -f "$OUT/sam3/model_builder.py" ] || [ "${FORCE:-0}" = 1 ]; then
    rm -rf "$OUT.partial"
    pip install --quiet --no-deps --target "$OUT.partial" \
        "git+https://github.com/facebookresearch/sam3@$SAM3_COMMIT"
    if ! python3 -c "import pkg_resources" 2>/dev/null; then
        echo "image setuptools has no pkg_resources: adding setuptools<81"
        pip install --quiet --no-deps --target "$OUT.partial" "setuptools<81"
    fi
    rm -rf "$OUT"; mv "$OUT.partial" "$OUT"
else
    echo "already installed: $OUT (FORCE=1 reinstalls)"
fi
export PYTHONPATH=$OUT:${PYTHONPATH:-}
python3 - <<\PYEOF
import importlib
import sam3, torch
from sam3.model_builder import build_sam3_predictor, download_ckpt_from_hf
print("sam3", sam3.__file__, "torch", torch.__version__)
for m in ["timm", "numpy", "iopath", "ftfy", "regex", "huggingface_hub", "pycocotools", "pkg_resources"]:
    mod = importlib.import_module(m)
    print("  ", m, getattr(mod, "__version__", "?"))
for m in ["flash_attn_interface", "cc_torch", "xformers", "torch_generic_nms", "skimage"]:
    try:
        importlib.import_module(m)
        print("   optional", m, "yes")
    except Exception as e:
        print("   optional", m, "no", type(e).__name__)
PYEOF
# Checkpoint: token read from the file inside the container, never echoed.
HF_TOKEN=$(cat "$WS/secrets/hf_token") python3 -c "
from sam3.model_builder import download_ckpt_from_hf
import os
p = download_ckpt_from_hf(\"sam3.1\")
print(\"checkpoint\", p, round(os.path.getsize(p) / 1e9, 2), \"GB\")
"
{
  echo "sam3 commit: $SAM3_COMMIT (github.com/facebookresearch/sam3)"
  echo "installed: $(date -u +%FT%TZ) by job $SLURM_JOB_ID, pip --no-deps --target"
  echo "image: $(basename $(readlink -f $WS/images/daaam.sif))"
  echo "checkpoint: HF facebook/sam3.1 sam3.1_multiplex.pt in $HF_HOME"
  ls "$OUT" | tr "\n" " "; echo
} > "$OUT/BUILD_INFO.txt"
cat "$OUT/BUILD_INFO.txt"
'
echo "DONE $(date)"
