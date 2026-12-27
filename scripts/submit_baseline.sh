#!/bin/bash
# Submits the baseline of whole CODa sequences on Marvin: DAAAM without ROS (DAAAM's own scripts/run_pipeline.py,
# every frame in order), then OC-NaVQA on its scene graph. FFS depth and the calibration of the rectified images
# come from the folder $WS/data/coda/baseline/seq<N>, made by slurm/baseline_bag.sbatch (the bag itself is only
# for ROS runs).
#
#   git fetch origin && scripts/submit_baseline.sh 0 4 6 3
#
# The job scripts are those of branch feature/noros-runner, read with git show, so nothing is checked out.
# Runs: $WS/runs/<date>_seq<N>_ffsrect_noros_<job>/, scores in its eval_<model>/oc_navqa/. The evaluation asks all
# of DAAAM's questions for the sequence with $MODEL (default gpt-5.6-luna, OpenAI, PAID: ~$0.10 per seed).
# Speed on an A40 (27 Dec 2026, seq 3 segment): ~0.8-1 s per frame and 48 GB of memory for 2400 frames.
set -euo pipefail
[ $# -gt 0 ] || { echo "usage: $0 <seq> [<seq> ...]"; exit 2; }
cd "$(git -C "$(dirname "$0")" rev-parse --show-toplevel)"
WS=${WS:-$(ws_find daaam)}
SEEDS=${SEEDS:-0,1,2} MODEL=${MODEL:-gpt-5.6-luna}
C=$(git rev-parse "${NOROS_REF:-origin/feature/noros-runner}")
mkdir -p logs
for s in "$@"; do
    root=$WS/data/coda/baseline/seq$s
    [ -s "$root/FOLDER_INFO.txt" ] || { echo "ERROR: $root is not complete (sbatch slurm/baseline_bag.sbatch $s)"; exit 1; }
done
for s in "$@"; do
    run=$(git show "$C:slurm/noros_run.sbatch" | CODA_ROOT=$WS/data/coda/baseline/seq$s RUN_TAG=_ffsrect SEQ=$s \
          REPO_COMMIT=$C sbatch --parsable --time="${RUN_TIME:-08:00:00}" --mem="${RUN_MEM:-128G}")
    # The run folder's name holds a date, so it is looked up by job number when the evaluation starts.
    # --wrap ignores the #SBATCH lines of navqa_eval.sbatch: its resources are repeated here.
    qa=$(SEEDS=$SEEDS MODEL=$MODEL sbatch --parsable --job-name=daaam-navqa --partition=mlgpu_short \
         --gres=gpu:a40:1 --cpus-per-task=8 --mem=96G --time=02:00:00 --output=logs/%x-%j.out \
         --dependency="afterok:$run" --kill-on-invalid-dep=yes \
         --wrap "git show $C:slurm/navqa_eval.sbatch > /tmp/navqa_eval_\$SLURM_JOB_ID.sh && RUN_DIR=\$(ls -d $WS/runs/*_seq${s}_ffsrect_noros_$run) bash /tmp/navqa_eval_\$SLURM_JOB_ID.sh")
    echo "seq $s: run $run -> questions $qa"
done
echo "runner: $C"
