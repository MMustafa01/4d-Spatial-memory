#!/bin/bash
# Downloads the models DAAAM loads at start-up (and the eval's embedding model) into $WS/cache,
# so runs don't download on the GPU's time. No GPU. Already-downloaded models are skipped.
# First time ~15 GB: DAM-3B, OpenCLIP ViT-L-14/openai (pipeline_config.yaml), PE-Core-L14-336
# (pipeline_config_coda.yaml), sentence-t5-xl (navqa_eval post-processing).
# The same list as step 2 of slurm/build_bag.sbatch, plus sentence-t5-xl.
#   scripts/docker/bg.sh scripts/docker/download_models.sh
set -euo pipefail
. "$(dirname "$0")/common.sh"
mkdir -p "$HF_HOME" "$TORCH_HOME"
echo "host     : $(hostname -s), $(date)"
echo "cache    : $WS/cache"
START=$(date +%s)
img_exec -i -- python3 - <<'EOF'
import sys, traceback
failed = []
def step(name, fn):
    try:
        fn(); print(f"  ok      {name}", flush=True)
    except Exception:
        print(f"  FAILED  {name}", flush=True); traceback.print_exc(); failed.append(name)
from huggingface_hub import snapshot_download
step("nvidia/DAM-3B", lambda: snapshot_download("nvidia/DAM-3B"))
import open_clip
step("OpenCLIP ViT-L-14 openai", lambda: open_clip.create_model_and_transforms("ViT-L-14", pretrained="openai", device="cpu"))
def pe_core():
    import core.vision_encoder.pe as pe
    pe.CLIP.from_config("PE-Core-L14-336", pretrained=True)
step("PE-Core-L14-336", pe_core)
step("sentence-transformers/sentence-t5-xl", lambda: snapshot_download("sentence-transformers/sentence-t5-xl"))
sys.exit(1 if failed else 0)
EOF
echo "model downloads took $(( ($(date +%s) - START) / 60 )) min"
du -sh --apparent-size "$WS/cache"/* 2>/dev/null
echo "DONE, $(date)"
