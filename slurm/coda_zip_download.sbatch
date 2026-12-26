#!/bin/bash
#SBATCH --job-name=coda-zips
#SBATCH --partition=intelsr_short
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --open-mode=append
#SBATCH --requeue
#SBATCH --signal=B:USR1@300
#
# Downloads whole CODa sequences, one after the other, as the small zips TACC keeps in CODa_vslam/
# (stereo JPEGs, poses, timestamps, calibrations; see scripts/coda_zip_download.py). No GPU.
#
#   sbatch slurm/coda_zip_download.sbatch 3 6 4 16 21 22
#
# 5 min before the time limit the job requeues itself (same job ID, at most MAX_REQUEUE=30 times) and
# continues with the missing pieces. If it fails, submit it again: finished pieces and zips are kept.
# While it is queued or running, don't switch branches in this checkout: every run starts the script from it.
#
# Output: $WS/data/coda/zips_small/<seq>.zip + .sha256 (kept zipped: one file is easier to copy than 30,000)

set -euo pipefail
[ $# -gt 0 ] || { echo "usage: sbatch slurm/coda_zip_download.sbatch <seq> [<seq> ...]"; exit 2; }
cd "$SLURM_SUBMIT_DIR"
REPO_DIR=$(git rev-parse --show-toplevel)
WS=${WS:-$(ws_find daaam)}
IMG=$(readlink -f "$WS/images/daaam.sif")
DEST=$WS/data/coda/zips_small
MAX_REQUEUE=${MAX_REQUEUE:-30}

echo "job      : $SLURM_JOB_ID on $(hostname), $(date), run $((${SLURM_RESTART_COUNT:-0} + 1))"
echo "repo     : $(git -C "$REPO_DIR" rev-parse --short HEAD)"
echo "sequences: $* -> $DEST"

on_timeout() {
    echo "time limit near, $(date)"
    if [ "${SLURM_RESTART_COUNT:-0}" -lt "$MAX_REQUEUE" ]; then
        scontrol requeue "$SLURM_JOB_ID" && echo "requeued" && sleep 600   # Slurm ends this run now
    else
        echo "no requeues left"
    fi
}
trap on_timeout USR1

for s in "$@"; do
    # In the background + wait, so the trap can run while the download does.
    apptainer exec --bind "$WS" "$IMG" python3 "$REPO_DIR/scripts/coda_zip_download.py" --seq "$s" --dest "$DEST" &
    wait $!
done
ls -l "$DEST"
echo "DONE, $(date)"
