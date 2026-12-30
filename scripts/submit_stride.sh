#!/bin/bash
# Frame-rate question on whole CODa sequences (Marvin): DAAAM on every 2nd / 4th frame, then OC-NaVQA, to compare
# with the baseline that uses every frame (runs listed in analysis/stride_qa.py). Same runner, data and questions as
# scripts/submit_baseline.sh.
#
#   scripts/submit_stride.sh                 prints the plan, submits nothing
#   GO=1 scripts/submit_stride.sh            submits all of it
#   GO=1 SEQS="3 4" STRIDES=2 scripts/submit_stride.sh
#
# DAAAM counts its thresholds in processed frames. Left alone, every 4th frame would also mean that an object has to
# stay visible 4x longer before it is kept, which is a second change. So everything counted in frames is divided by
# the stride and spans the same time as in the baseline (CODa: 10 frames per second):
#                                              baseline       stride 2    stride 4
#   observations before a caption (DAAAM)      8 = 0.8 s          4           2
#   observations before the map (Khronos)      8 = 0.8 s          4           2
#   caption window                           120 = 12 s          60          30
#   frames a lost track is kept               30 = 3 s           15           8 (7.5)
# The runs of 28 Dec (29746734/35) did not do this. Not scaled: BoT-SORT's motion model, which predicts one processed
# frame ahead (part of what a lower frame rate means), and the frames Hydra fuses into the mesh.
#
# Settings: SEQS (default all 7), STRIDES (default "2 4"), QA=0 to skip the questions, SEEDS, MODEL. The model has to be
# the baseline's (gpt-5.6-luna, OpenAI, PAID, ~$0.30 per run with 3 seeds) or the comparison means nothing.
# RUNNER and QA_REF pin the code (git refs known to the checkout, read with git show: nothing is checked out).
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
SEQS=${SEQS:-0 3 4 6 16 21 22} STRIDES=${STRIDES:-2 4} QA=${QA:-1} GO=${GO:-0}
SEEDS=${SEEDS:-0,1,2} MODEL=${MODEL:-gpt-5.6-luna}
C=$(git rev-parse "${RUNNER:-origin/feature/stride-baseline}^{commit}")
Q=$(git rev-parse "${QA_REF:-origin/feature/qa-temp0}^{commit}")
WS=${WS:-$(ws_find daaam)}

# Minutes on an A40: the baseline run with every frame, and its questions (sacct, 28-29 Dec 2026).
declare -A RUN_MIN=([0]=113 [3]=233 [4]=111 [6]=215 [16]=287 [21]=394 [22]=246)
declare -A QA_MIN=([0]=48 [3]=65 [4]=42 [6]=68 [16]=83 [21]=81 [22]=63)
declare -A SHARE=([2]=50 [4]=21)   # % of the baseline's time (seq 3 segment: 724 and 299 s of 1442 s)

for s in $SEQS; do
    [ -n "${RUN_MIN[$s]:-}" ] || { echo "ERROR: no baseline for seq $s"; exit 1; }
    [ -s "$WS/data/coda/baseline/seq$s/FOLDER_INFO.txt" ] || { echo "ERROR: $WS/data/coda/baseline/seq$s is not complete"; exit 1; }
done
for k in $STRIDES; do [ -n "${SHARE[$k]:-}" ] || { echo "ERROR: stride $k (have: ${!SHARE[*]})"; exit 1; }; done

echo "runner $C"
echo "QA     $Q, $MODEL, seeds $SEEDS$([ "$QA" = 1 ] || echo ' (skipped)')"
printf "%-4s %-6s %-9s %-10s %-8s %s\n" seq stride "run min" "limit" "QA min" settings
total=0; n=0
for k in $STRIDES; do
    obs=$(( 8 / k )) window=$(( 120 / k )) buffer=$(( (30 + k / 2) / k ))
    SET="workers.assignment_config.min_obs_per_track=$obs grounding.query_interval_frames=$window tracking.track_buffer=$buffer"
    for s in $SEQS; do
        est=$(( RUN_MIN[$s] * SHARE[$k] / 100 ))
        lim=$(( est * 3 / 2 + 30 ))              # scaled thresholds caption more objects than the measured runs did
        qa=0; [ "$QA" = 1 ] && qa=${QA_MIN[$s]}
        printf "%-4s %-6s %-9s %-10s %-8s %s\n" "$s" "$k" "$est" "$lim" "$qa" "khronos=$obs $SET"
        total=$(( total + est + qa )); n=$(( n + 1 ))
        [ "$GO" = 1 ] || continue
        mkdir -p logs
        tag=_ffsrect_stride${k}
        run=$(git show "$C:slurm/noros_run.sbatch" | CODA_ROOT=$WS/data/coda/baseline/seq$s RUN_TAG=$tag SEQ=$s STRIDE=$k \
              SET=$SET KHRONOS_MIN_OBS=$obs REPO_COMMIT=$C \
              sbatch --parsable --account=ag_ifi_blum --job-name="daaam-s$k-seq$s" --time="$lim" --mem=128G)
        echo "     run $run"
        [ "$QA" = 1 ] || continue
        # As in submit_baseline.sh: the run folder's name holds a date, so it is looked up by job number at the start;
        # --wrap ignores the #SBATCH lines of navqa_eval.sbatch, so its resources are repeated here.
        q=$(SEEDS=$SEEDS MODEL=$MODEL REPO_COMMIT=$Q sbatch --parsable --account=ag_ifi_blum --job-name="navqa-s$k-seq$s" \
            --partition=mlgpu_short --gres=gpu:a40:1 --cpus-per-task=8 --mem=96G --time=02:00:00 --output=logs/%x-%j.out \
            --dependency="afterok:$run" --kill-on-invalid-dep=yes \
            --wrap "git show $Q:slurm/navqa_eval.sbatch > /tmp/navqa_eval_\$SLURM_JOB_ID.sh && RUN=\$(ls -d $WS/runs/*_seq${s}${tag}_noros_$run) bash /tmp/navqa_eval_\$SLURM_JOB_ID.sh")
        echo "     questions $q (after $run)"
    done
done
echo "$n runs, about $(( total / 60 )) A40-hours in total$([ "$GO" = 1 ] || echo '. NOTHING SUBMITTED (GO=1 submits)')"
