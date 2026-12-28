#!/bin/bash
#SBATCH --job-name=sam3-masklets
#SBATCH --partition=mlgpu_short
#SBATCH --gres=gpu:a40:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x-%j.out
#
# Offline SAM 3.1 masklet test (front-end models check, priority 1, 28 Dec 2026): scripts/sam3/masklets.py
# on COUNT CODa cam0 frames from FIRST, one text prompt per CODa annotation class
# (scripts/sam3/coda_classes.txt). Same A40 type as the DAAAM runs. Needs slurm/sam3_setup.sbatch done.
# Results go to $WS/runs/<date>_sam3_masklets_<job>/ (passes.csv, per_frame_cost.csv, summary.json,
# masklets/*.jsonl.gz). Default frames: the old seq 3 split (segments/seq3_9400_11799, frames 0-299 =
# CODa 9400-9699).
#   C=$(git rev-parse origin/<branch>)
#   git show $C:slurm/sam3_masklets.sbatch | REPO_COMMIT=$C sbatch [--dependency=afterok:<setup job>]
# Options (env): CODA_ROOT, SEQ, FIRST, COUNT, MAX_OBJECTS (default 64; SAM 3.1 default 16), ONLY="car person".
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
REPO_DIR=$(git rev-parse --show-toplevel)
REPO_COMMIT=${REPO_COMMIT:-$(git -C "$REPO_DIR" rev-parse HEAD)}
WS=${WS:-$(ws_find daaam)}
IMG=$(readlink -f "$WS/images/daaam.sif")
SAM3_COMMIT=${SAM3_COMMIT:-8a0d491a3db545df8ef4a72893a01dbb5de8a33d}
SAM3=$WS/pyext/sam3-${SAM3_COMMIT:0:7}
CODA_ROOT=${CODA_ROOT:-$WS/data/coda/segments/seq3_9400_11799}
SEQ=${SEQ:-3}; FIRST=${FIRST:-0}; COUNT=${COUNT:-300}; MAX_OBJECTS=${MAX_OBJECTS:-64}; ONLY=${ONLY:-}
FRAMES=$CODA_ROOT/2d_rect/cam0/$SEQ
test -s "$SAM3/BUILD_INFO.txt" || { echo "ERROR: run slurm/sam3_setup.sbatch first ($SAM3)"; exit 1; }
test -d "$FRAMES" || { echo "ERROR: no $FRAMES"; exit 1; }
RUN_DIR=$WS/runs/$(date +%Y%m%d_%H%M)_sam3_masklets_seq${SEQ}_${FIRST}+${COUNT}_${SLURM_JOB_ID}
P=$RUN_DIR/provenance
mkdir -p "$RUN_DIR/out" "$P"
TMP=/tmp/${USER}_sam3m_${SLURM_JOB_ID}; mkdir -p "$TMP"
trap 'rm -rf "$TMP"; kill ${SMI_PID:-0} 2>/dev/null || true' EXIT
echo "$REPO_COMMIT" > "$P/repo_commit.txt"
git -C "$REPO_DIR" show "$REPO_COMMIT:scripts/sam3/masklets.py" > "$P/masklets.py"
git -C "$REPO_DIR" show "$REPO_COMMIT:scripts/sam3/coda_classes.txt" > "$P/coda_classes.txt"
git -C "$REPO_DIR" show "$REPO_COMMIT:slurm/sam3_masklets.sbatch" > "$P/sam3_masklets.sbatch"
cp "$SAM3/BUILD_INFO.txt" "$P/sam3_BUILD_INFO.txt"
[ -f "$CODA_ROOT/SEGMENT_INFO.txt" ] && cp "$CODA_ROOT/SEGMENT_INFO.txt" "$P/"
printf "CODA_ROOT=%s\nSEQ=%s\nFIRST=%s\nCOUNT=%s\nMAX_OBJECTS=%s\nONLY=%s\n" \
    "$CODA_ROOT" "$SEQ" "$FIRST" "$COUNT" "$MAX_OBJECTS" "$ONLY" > "$P/settings.txt"
echo "job $SLURM_JOB_ID on $(hostname), $(date); repo $REPO_COMMIT"
echo "frames $FRAMES [$FIRST, $FIRST+$COUNT), max objects $MAX_OBJECTS; run dir $RUN_DIR"
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used,power.draw --format=csv -l 1 > "$RUN_DIR/gpu.csv" &
SMI_PID=$!

export WS SAM3 FRAMES FIRST COUNT MAX_OBJECTS ONLY P RUN_DIR TMP
START=$(date +%s)
set +e
apptainer exec --nv --bind "$WS" --bind "$TMP" "$IMG" bash -c '
set -euo pipefail
export PYTHONPATH=$SAM3:${PYTHONPATH:-} TMPDIR=$TMP HF_HOME=$WS/cache/huggingface HF_HUB_OFFLINE=1
EXTRA=(); [ -n "$ONLY" ] && { read -ra O <<< "$ONLY"; EXTRA+=(--only "${O[@]}"); }
python3 "$P/masklets.py" --frames-dir "$FRAMES" --first "$FIRST" --count "$COUNT" \
    --classes "$P/coda_classes.txt" --out "$RUN_DIR/out" --max-objects "$MAX_OBJECTS" "${EXTRA[@]}"
' > "$RUN_DIR/masklets.log" 2>&1
RC=$?
set -e
echo "exit code $RC, wall time $(( ($(date +%s) - START) / 60 )) min"
grep -vE "^\s*$" "$RUN_DIR/masklets.log" | grep -E "model built|ms/frame|DONE|Error|error" | tail -70
[ "$RC" = 0 ] || { tail -40 "$RUN_DIR/masklets.log"; exit 1; }
du -sh "$RUN_DIR/out/masklets"
echo "DONE: $RUN_DIR, $(date)"
