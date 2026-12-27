#!/bin/bash
# Submits the baseline of whole CODa sequences on Marvin: bag -> DAAAM run -> OC-NaVQA, each step waiting for the
# one before. FFS depth, rectified calibration, 1x playback, queue fix. A step whose predecessor failed is cancelled.
#
#   scripts/submit_baseline.sh 0 4 6 3
#
# Runs: $WS/runs/<date>_seq<N>_ffsrect_q100_<job>/, scores in its eval_<model>/oc_navqa/. The evaluation asks
# all of DAAAM's questions for the sequence with $MODEL (default gpt-5.6-luna, OpenAI, PAID: ~$0.10 per seed).
# DAAAM runs go one at a time (singleton).
set -euo pipefail
[ $# -gt 0 ] || { echo "usage: $0 <seq> [<seq> ...]"; exit 2; }
cd "$(git -C "$(dirname "$0")" rev-parse --show-toplevel)"
WS=${WS:-$(ws_find daaam)}
SEEDS=${SEEDS:-0,1,2} MODEL=${MODEL:-gpt-5.6-luna}
mkdir -p logs
for s in "$@"; do
    bag=$(sbatch --parsable slurm/baseline_bag.sbatch "$s")
    run=$(CODA_ROOT=$WS/data/coda/baseline/seq$s BAG_DIR=$WS/data/coda/bags/coda_${s}_ffs_rect \
          RUN_TAG=_ffsrect QUEUE_FIX=1 PLAY_RATE=1 \
          sbatch --parsable --time=02:00:00 --dependency="afterok:$bag,singleton" --kill-on-invalid-dep=yes \
          slurm/reference_run.sbatch "$s")
    # The run folder's name holds a date, so it is looked up by job number when the evaluation starts.
    # --wrap ignores the #SBATCH lines of navqa_eval.sbatch: its resources are repeated here.
    qa=$(SEEDS=$SEEDS MODEL=$MODEL sbatch --parsable --job-name=daaam-navqa --partition=mlgpu_short --gres=gpu:a40:1 --cpus-per-task=8 \
         --mem=96G --time=02:00:00 --output=logs/%x-%j.out --dependency="afterok:$run" --kill-on-invalid-dep=yes \
         --wrap "bash slurm/navqa_eval.sbatch \$(ls -d $WS/runs/*_seq${s}_ffsrect_*_$run)")
    echo "seq $s: bag $bag -> run $run -> questions $qa"
done
