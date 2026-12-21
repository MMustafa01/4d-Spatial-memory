#!/bin/bash
# Docker counterpart of slurm/build_bag.sbatch (no GPU):
#   1. builds the CODa bag (RUNNING.md §3) with step 1 of scripts/reference_run_inner.sh
#   2. downloads the models DAAAM loads at start-up into $WS/cache (scripts/docker/download_models.sh)
#
#   CODA_ROOT=$WS/data/coda/segments/seq3_9400_11799 \
#   BAG_DIR=$WS/data/coda/bags/coda_3_seg9400-11799_with_depth scripts/docker/build_bag.sh 3
# Default BAG_DIR: $WS/data/coda/bags/coda_<seq>_with_depth.
set -euo pipefail
. "$(dirname "$0")/common.sh"
SEQ=${1:?usage: CODA_ROOT=<folder> [BAG_DIR=<dir>] build_bag.sh <seq>}
CODA_ROOT=${CODA_ROOT:?set CODA_ROOT (segment folder, or the CODa root of a whole sequence)}
BAG_DIR=${BAG_DIR:-$WS/data/coda/bags/coda_${SEQ}_with_depth}
RUN_DIR=$WS/data/coda/bags/build_seq${SEQ}_${JOB_ID}   # logs of this build
test -s "$CODA_ROOT/3d_raw_estimated/INFO_seq$SEQ.txt" || { echo "ERROR: depth for sequence $SEQ not complete"; exit 1; }
mkdir -p "$RUN_DIR/logs"
export RUN_DIR BAG_DIR CODA_ROOT SEQ BAG_ONLY=1
export ROS_LOG_DIR=$RUN_DIR/logs/ros
export ROS_DOMAIN_ID=$(( RANDOM % 100 + 1 ))   # shared PC: own DDS domain

echo "host     : $(hostname -s), $(date)"
echo "sequence : $SEQ -> $BAG_DIR"
echo

# --- 1. Bag (skipped if it already exists) ---
START=$(date +%s)
img_exec --name "daaam-bag-$JOB_ID" -- bash "$REPO_DIR/scripts/reference_run_inner.sh"
echo "bag step took $(( ($(date +%s) - START) / 60 )) min"
du -sh --apparent-size "$BAG_DIR"
echo

# --- 2. Model downloads (CPU only; skipped if already in $WS/cache) ---
"$(dirname "$0")/download_models.sh"
echo
echo "DONE: bag at $BAG_DIR, $(date)"
