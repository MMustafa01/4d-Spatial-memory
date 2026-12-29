#!/bin/bash
#SBATCH --job-name=any4d-signal
#SBATCH --partition=mlgpu_short
#SBATCH --gres=gpu:a40:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=01:30:00
#SBATCH --output=logs/%x-%j.out
#
# Step B of the Any4D scene-flow signal test (28 Dec 2026): scripts/any4d/flow_signal.py over COUNT cam0 frames
# of a CODa folder, frame pairs at each gap in GAPS (default 3 and 10 frames = 0.3 s and 1 s at 10 Hz).
# Default folder: segments/seq3_9400_11799, the same frames as the stride-1 reference run 29738432 and the
# sweep runs (stride 2/4: 29746734/35, FastSAM-s). Needs slurm/any4d_setup.sbatch done (job 29748373).
# Results: $WS/runs/<date>_any4d_signal_seq<SEQ>_<job>/out/ (signal_gap<g>.csv, mag_gap<g>.npz,
# signal_info.json). Offline: HF and torch.hub caches from step A.
#   C=$(git rev-parse origin/feature/any4d-signal)
#   git show $C:slurm/any4d_signal.sbatch | REPO_COMMIT=$C sbatch
# Options (env): CODA_ROOT, SEQ, FIRST (0), COUNT (2400), GAPS ("3 10").
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
REPO_DIR=$(git rev-parse --show-toplevel)
REPO_COMMIT=${REPO_COMMIT:-$(git -C "$REPO_DIR" rev-parse HEAD)}
WS=${WS:-$(ws_find daaam)}
IMG=$(readlink -f "$WS/images/daaam.sif")
ANY4D_COMMIT=${ANY4D_COMMIT:-aa9f1b0d7ecdf44a6ef8cef93387be0093bdd497}
OUT=$WS/pyext/any4d-${ANY4D_COMMIT:0:7}
CODA_ROOT=${CODA_ROOT:-$WS/data/coda/segments/seq3_9400_11799}
SEQ=${SEQ:-3}; FIRST=${FIRST:-0}; COUNT=${COUNT:-2400}; GAPS=${GAPS:-3 10}
FRAMES_DIR=$CODA_ROOT/2d_rect/cam0/$SEQ
test -s "$OUT/BUILD_INFO.txt" || { echo "ERROR: run slurm/any4d_setup.sbatch first ($OUT)"; exit 1; }
test -d "$FRAMES_DIR" || { echo "ERROR: no $FRAMES_DIR"; exit 1; }
RUN_DIR=$WS/runs/$(date +%Y%m%d_%H%M)_any4d_signal_seq${SEQ}_${SLURM_JOB_ID}
P=$RUN_DIR/provenance
mkdir -p "$RUN_DIR/out" "$P"
TMP=/tmp/${USER}_any4ds_${SLURM_JOB_ID}; mkdir -p "$TMP"
trap 'rm -rf "$TMP"; kill ${SMI_PID:-0} 2>/dev/null || true' EXIT
echo "$REPO_COMMIT" > "$P/repo_commit.txt"
for f in scripts/any4d/flow_signal.py scripts/any4d/smoke.py slurm/any4d_signal.sbatch; do
    git -C "$REPO_DIR" show "$REPO_COMMIT:$f" > "$P/$(basename $f)"
done
cp "$OUT/BUILD_INFO.txt" "$P/any4d_BUILD_INFO.txt"
[ -f "$CODA_ROOT/SEGMENT_INFO.txt" ] && cp "$CODA_ROOT/SEGMENT_INFO.txt" "$P/"
printf "CODA_ROOT=%s\nSEQ=%s\nFIRST=%s\nCOUNT=%s\nGAPS=%s\n" "$CODA_ROOT" "$SEQ" "$FIRST" "$COUNT" "$GAPS" > "$P/settings.txt"
echo "job $SLURM_JOB_ID on $(hostname), $(date); repo $REPO_COMMIT"
echo "frames $FRAMES_DIR [$FIRST, $FIRST+$COUNT), gaps $GAPS; run dir $RUN_DIR"
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used,power.draw --format=csv -l 1 > "$RUN_DIR/gpu.csv" &
SMI_PID=$!

export WS OUT FRAMES_DIR FIRST COUNT GAPS P RUN_DIR TMP
set +e
apptainer exec --nv --bind "$WS" --bind "$TMP" "$IMG" bash -c '
set -euo pipefail
export TMPDIR=$TMP HF_HOME=$WS/cache/huggingface TORCH_HOME=$WS/cache/torch HF_HUB_OFFLINE=1
export PYTHONPATH=$OUT/src:$OUT/site:$P:${PYTHONPATH:-}
CKPT=$(python3 -c "
from huggingface_hub import hf_hub_download
print(hf_hub_download(\"airlabshare/any4d-checkpoint\", \"any4d_4v_combined.pth\"))
" | tail -1)
read -ra G <<< "$GAPS"
cd "$TMP"
python3 "$P/flow_signal.py" --src "$OUT/src" --ckpt "$CKPT" --frames-dir "$FRAMES_DIR" \
    --first "$FIRST" --count "$COUNT" --gaps "${G[@]}" --out "$RUN_DIR/out"
' > "$RUN_DIR/signal.log" 2>&1
RC=$?
set -e
tail -15 "$RUN_DIR/signal.log"
ls -la "$RUN_DIR/out"
echo "exit $RC; run dir $RUN_DIR; $(date)"
exit $RC
