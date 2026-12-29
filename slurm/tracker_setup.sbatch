#!/bin/bash
#SBATCH --job-name=tracker-setup
#SBATCH --partition=intelsr_short
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out
#
# Everything slurm/tracker_compare.sbatch needs (scripts/trackers/track_compare.py). CPU only. Steps, each skipped
# if done already, so a rerun continues:
#   1. SAM 2 and SAM1K, pinned commits, pip --no-deps into $WS/pyext/sam1k-<commit>/. The image is not changed; its
#      own sam2 1.1.0 stays, the compare job puts this folder first (SAM1K is tested with this SAM 2 commit).
#   2. SAM 2.1 B+ checkpoint into $WS/checkpoints/sam2/ and DINOv3 ViT-S+ (timm copy) into $WS/cache/huggingface.
#      Both are open on Hugging Face, no token used. DINOv3 has Meta's DINOv3 License.
#   3. CODa's 3D box labels of sequence 4 (all annotated frames) out of the original zip on the TACC server by range
#      requests, into $WS/data/coda/seq4_raw/3d_bbox/os1/4/.
#   4. scripts/trackers/check_setup.py: the checks that work without a GPU, on the real clip.
#   C=$(git rev-parse origin/feature/tracker-comparison)
#   git show $C:slurm/tracker_setup.sbatch | REPO_COMMIT=$C sbatch
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
REPO_DIR=$(git rev-parse --show-toplevel)
REPO_COMMIT=${REPO_COMMIT:-$(git -C "$REPO_DIR" rev-parse HEAD)}
WS=${WS:-$(ws_find daaam)}
IMG=$(readlink -f "$WS/images/daaam.sif")
SAM2_COMMIT=c2ec8e14a185632b0a5d8b161928ceb50197eddc
SAM1K_COMMIT=3486a2c2c9d6295cbe7fa9ae49e29fa1f93f59a8
SAM_REVISION=b7320756a13354e7530a63935656d35b2f91a290
OUT=$WS/pyext/sam1k-${SAM1K_COMMIT:0:7}
PYEXT=$WS/pyext/$(basename "$IMG" .sif)
SEQ=4; FIRST=6630; COUNT=400
CODA_ROOT=$WS/data/coda/baseline/seq$SEQ
RAW=$WS/data/coda/seq${SEQ}_raw
BOXES=$RAW/3d_bbox/os1/$SEQ
test -d "$CODA_ROOT" || { echo "ERROR: no $CODA_ROOT"; exit 1; }
TMP=/tmp/${USER}_trackers_${SLURM_JOB_ID}
mkdir -p "$TMP/code" "$TMP/output" "$WS/checkpoints/sam2" "$WS/cache/huggingface"
trap 'rm -rf "$TMP"' EXIT
for f in track_core track_compare test_track_core check_setup; do
    git -C "$REPO_DIR" show "$REPO_COMMIT:scripts/trackers/$f.py" > "$TMP/code/$f.py"
done
git -C "$REPO_DIR" show "$REPO_COMMIT:scripts/coda_remote_extract.py" > "$TMP/code/coda_remote_extract.py"
echo "job $SLURM_JOB_ID on $(hostname), $(date); repo $REPO_COMMIT; image $IMG"
export WS OUT PYEXT TMP SAM2_COMMIT SAM1K_COMMIT SAM_REVISION SEQ FIRST COUNT CODA_ROOT RAW BOXES
export HF_HOME=$WS/cache/huggingface TORCH_HOME=$WS/cache/torch

apptainer exec --bind "$WS" --bind "$TMP" --bind "$TMP/output:/opt/ros2_ws/src/daaam/output" "$IMG" bash -c '
set -euo pipefail
export PIP_BREAK_SYSTEM_PACKAGES=1 PIP_NO_CACHE_DIR=1 TMPDIR=$TMP
echo "== 1 packages"
if [ ! -s "$OUT/BUILD_INFO.txt" ]; then
    rm -rf "$OUT.partial"
    # No build isolation: pip would download a second torch just to build SAM 2. Its CUDA extension is only for
    # filling holes in masks, which SAM1K switches off.
    SAM2_BUILD_CUDA=0 pip install --quiet --no-deps --no-build-isolation --target "$OUT.partial" \
        "git+https://github.com/facebookresearch/sam2@$SAM2_COMMIT" \
        "git+https://github.com/FudanCVL/SAM1K@$SAM1K_COMMIT"
    {
      echo "sam2: github.com/facebookresearch/sam2 @ $SAM2_COMMIT (no CUDA extension)"
      echo "sam1k: github.com/FudanCVL/SAM1K @ $SAM1K_COMMIT"
      echo "installed: $(date -u +%FT%TZ) by job $SLURM_JOB_ID, pip --no-deps --target"
      echo "image: $(basename "$(readlink -f "$WS/images/daaam.sif")")"
    } > "$OUT.partial/BUILD_INFO.txt"
    rm -rf "$OUT"; mv "$OUT.partial" "$OUT"
fi
cat "$OUT/BUILD_INFO.txt"
echo "== 2 weights"
python3 - <<\PYEOF
import os
from huggingface_hub import hf_hub_download
import timm
p = hf_hub_download("facebook/sam2.1-hiera-base-plus", "sam2.1_hiera_base_plus.pt", token=False,
                    revision=os.environ["SAM_REVISION"], local_dir=os.environ["WS"] + "/checkpoints/sam2")
print(p, round(os.path.getsize(p) / 1e6), "MB")
timm.create_model("vit_small_plus_patch16_dinov3.lvd1689m", pretrained=True, num_classes=0)
print("DINOv3 ViT-S+ in", os.environ["HF_HOME"])
PYEOF
echo "== 3 box labels"
python3 "$TMP/code/coda_remote_extract.py" --seq "$SEQ" --dest "$RAW" --workers 4 --include "3d_bbox/os1/$SEQ/"
echo "$(ls "$BOXES" | wc -l) files in $BOXES"
echo "== 4 checks"
export PYTHONPATH=$OUT:$PYEXT:${PYTHONPATH:-} HF_HUB_OFFLINE=1
cd /opt/ros2_ws/src/daaam
python3 "$TMP/code/test_track_core.py"
python3 "$TMP/code/check_setup.py" "$CODA_ROOT" "$BOXES" "$WS/checkpoints/sam2/sam2.1_hiera_base_plus.pt" \
    --seq "$SEQ" --first "$FIRST" --count "$COUNT"
'
echo "DONE $(date)"
