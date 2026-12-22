#!/bin/bash
# Downloads whole CODa sequences one after the other: one Slurm job per sequence, each starting
# only after the previous one finished OK (--dependency=afterok). If one fails, Slurm cancels the
# rest (--kill-on-invalid-dep), so nothing keeps hammering the TACC server.
# Each job is slurm/coda_segment_extract.sbatch in FRAMES=all mode: cam0+cam1 rectified images,
# poses, timestamps and calibrations, pulled out of the zip by HTTP range requests (8 workers).
# No LiDAR, no depth: FoundationStereo is NOT run.
#
# Run from the repo on a Marvin login node (it only submits jobs):
#   bash slurm/coda_download_chain.sh                 # sequences 7..22 without 20
#   bash slurm/coda_download_chain.sh 7 8 9           # these, in this order
#   AFTER=<jobid> bash slurm/coda_download_chain.sh 12 13   # start after an existing job
#
# Seq 20 is left out by default: its images past frame 14027 belong to seq 21 (7 Dec check).
# A failed or cancelled sequence can simply be resubmitted: finished files are skipped.
# Output: $WS/data/coda/seq<N>_raw/   Logs: logs/coda-dl-<N>-<jobid>.out
# While the chain is queued or running, don't switch branches in this checkout: every job runs
# scripts/coda_remote_extract.py from it when it starts.

set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
SEQS=("$@")
[ ${#SEQS[@]} -gt 0 ] || SEQS=(7 8 9 10 11 12 13 14 15 16 17 18 19 21 22)
mkdir -p logs
# The server can be slow (~0.65 MB/s on 22 Dec 2026: ~25 h for seq 7). Each job runs 8 h and
# requeues itself up to MAX_REQUEUE times (30 -> at most ~10 days per sequence) before it fails.
export MAX_REQUEUE=${MAX_REQUEUE:-30}
TIME=${TIME:-08:00:00}

echo "repo: $(git rev-parse --short HEAD) ($(git branch --show-current)), time $TIME, max requeues $MAX_REQUEUE"
prev=${AFTER:-}
for s in "${SEQS[@]}"; do
    dep=()
    [ -n "$prev" ] && dep=(--dependency="afterok:$prev" --kill-on-invalid-dep=yes)
    id=$(SEQ=$s FRAMES=all sbatch --parsable --job-name="coda-dl-$s" --time="$TIME" \
        "${dep[@]}" slurm/coda_segment_extract.sbatch extract)
    echo "seq $s -> job $id${prev:+ (after $prev)}"
    prev=$id
done
echo "to stop the chain: scancel <first job id>; the waiting jobs are then removed too"
