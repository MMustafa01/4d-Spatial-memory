#!/bin/bash
#SBATCH --job-name=coda-bag
#SBATCH --partition=intelsr_short
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out
#
# CPU-only preparation for slurm/reference_run.sbatch, so the GPU job needs less time and
# backfills more easily:
#   1. builds the CODa bag (RUNNING.md §3) with step 1 of scripts/reference_run_inner.sh
#   2. downloads the models DAAAM loads at start-up into the workspace caches
#      (DAM-3B; OpenCLIP ViT-L-14/openai from pipeline_config.yaml; PE-Core-L14-336 from
#      pipeline_config_coda.yaml, in case that one is used)
#
# Submit from the repo root on Marvin, then the GPU run after it:
#   mkdir -p logs
#   BAG=$(sbatch --parsable slurm/build_bag.sbatch 0)
#   sbatch --dependency=afterok:$BAG slurm/reference_run.sbatch 0
# Segment: export CODA_ROOT=<segment folder> BAG_DIR=$WS/data/coda/bags/coda_3_seg9400-11799_with_depth
# before both sbatch calls (sbatch passes the environment on).

set -euo pipefail
SEQ=${1:-0}
cd "$SLURM_SUBMIT_DIR"
REPO_DIR=$(git rev-parse --show-toplevel)
WS=${WS:-$(ws_find daaam)}
IMG=$(readlink -f "$WS/images/daaam.sif")
CODA_ROOT=${CODA_ROOT:-$(cat "$WS/data/coda/CODA_ROOT_DIR.txt")}   # override: a segment folder (scripts/make_coda_segment.py)
BAG_DIR=${BAG_DIR:-$WS/data/coda/bags/coda_${SEQ}_with_depth}
RUN_DIR=$WS/data/coda/bags/build_seq${SEQ}_${SLURM_JOB_ID}   # logs of this build

test -s "$CODA_ROOT/3d_raw_estimated/INFO_seq$SEQ.txt" || { echo "ERROR: depth for sequence $SEQ not complete"; exit 1; }
mkdir -p "$RUN_DIR/logs"

export RUN_DIR BAG_DIR CODA_ROOT SEQ BAG_ONLY=1
export ROS_LOG_DIR=$RUN_DIR/logs/ros
export ROS_DOMAIN_ID=$(( SLURM_JOB_ID % 100 + 1 ))
export HF_HOME=$WS/cache/huggingface TORCH_HOME=$WS/cache/torch XDG_CACHE_HOME=$WS/cache

echo "job      : $SLURM_JOB_ID on $(hostname), $(date)"
echo "sequence : $SEQ -> $BAG_DIR"
echo

# --- 1. Bag (skipped if it already exists) ---
START=$(date +%s)
apptainer exec --bind "$WS" "$IMG" bash "$REPO_DIR/scripts/reference_run_inner.sh"
echo "bag step took $(( ($(date +%s) - START) / 60 )) min"
du -sh --apparent-size "$BAG_DIR"
echo

# --- 2. Model downloads (CPU only; nothing is run on a GPU) ---
START=$(date +%s)
apptainer exec --bind "$WS" "$IMG" python3 - <<'EOF'
import traceback
def step(name, fn):
    try:
        fn(); print(f"  ok      {name}", flush=True)
    except Exception:
        print(f"  FAILED  {name}"); traceback.print_exc()
from huggingface_hub import snapshot_download
step("nvidia/DAM-3B", lambda: snapshot_download("nvidia/DAM-3B"))
import open_clip
step("OpenCLIP ViT-L-14 openai", lambda: open_clip.create_model_and_transforms("ViT-L-14", pretrained="openai", device="cpu"))
def pe_core():
    import core.vision_encoder.pe as pe
    pe.CLIP.from_config("PE-Core-L14-336", pretrained=True)
step("PE-Core-L14-336", pe_core)
EOF
echo "model downloads took $(( ($(date +%s) - START) / 60 )) min"
du -sh --apparent-size "$WS/cache"/* 2>/dev/null

echo
echo "DONE: bag at $BAG_DIR, $(date)"
