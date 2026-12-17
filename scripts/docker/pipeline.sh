#!/bin/bash
# The whole chain for one CODa sequence or split on a Docker machine; stops at the first failing step.
#   0. FoundationStereo code + weights   (depth.sh with SETUP_ONLY=1; no CODa data needed)
#   1. wait for a download already running in tmux (WAIT_FOR=<tmux session>), if given
#   2. download + segment folder         (coda_extract.sh extract; finished files are skipped)
#   3. depth                             (depth.sh; ~2.6 s/frame, done depth maps are skipped)
#   4. bag + model downloads             (build_bag.sh; an existing bag is kept)
#   5. DAAAM run                         (run.sh; PLAY_RATE, QUEUE_FIX, RECORD_OUTPUTS as set)
# A rerun continues where it stopped. Run it with bg.sh:
#
#   WAIT_FOR=coda_extract-20261217-162819 QUEUE_FIX=1 \
#       scripts/docker/bg.sh scripts/docker/pipeline.sh 3 9400-11799
#   QUEUE_FIX=1 scripts/docker/bg.sh scripts/docker/pipeline.sh 4 all
# Data relayed from another machine (scripts/coda_relay.sh; no TACC access here): SKIP_DOWNLOAD=1.
set -euo pipefail
D=$(cd "$(dirname "$0")" && pwd)
. "$D/common.sh"
SEQ=${1:?usage: [WAIT_FOR=<tmux session>] pipeline.sh <seq> <A-B|all>}
FRAMES=${2:?usage: pipeline.sh <seq> <A-B|all>}
export SEQ FRAMES
step() { echo; echo "===== [$(date '+%F %H:%M')] $* ====="; }

if [ "$FRAMES" = all ]; then
    TAG=; BAG_DIR=$WS/data/coda/bags/coda_${SEQ}_with_depth
else
    TAG=_seg$FRAMES; BAG_DIR=$WS/data/coda/bags/coda_${SEQ}_seg${FRAMES}_with_depth
fi

step "0. FoundationStereo setup"
SETUP_ONLY=1 "$D/depth.sh" "$SEQ"

if [ -n "${WAIT_FOR:-}" ]; then
    step "1. waiting for tmux session $WAIT_FOR"
    while tmux has-session -t "$WAIT_FOR" 2>/dev/null; do sleep 60; done
    tail -1 "$REPO_DIR/logs/$WAIT_FOR.log" 2>/dev/null || true
fi

step "2. download + segment folder (seq $SEQ, frames $FRAMES)"
SEG=$WS/data/coda/segments/seq${SEQ}_${FRAMES/-/_}
if [ "$FRAMES" != all ] && [ -s "$SEG/SEGMENT_INFO.txt" ]; then
    echo "segment folder exists: $SEG (download step skipped)"
else
    "$D/coda_extract.sh" extract
fi
if [ "$FRAMES" = all ]; then
    CAM0=$(find "$WS/data/coda/seq${SEQ}_raw" -type d -path "*/2d_rect/cam0/$SEQ" | head -1)
    CODA_ROOT=$(dirname "$(dirname "$(dirname "$CAM0")")")
else
    CODA_ROOT=$SEG
fi
test -s "$CODA_ROOT/timestamps/$SEQ.txt" || { echo "ERROR: no CODa data at $CODA_ROOT"; exit 1; }
export CODA_ROOT BAG_DIR
echo "CODA_ROOT=$CODA_ROOT"

step "3. depth"
if [ -s "$CODA_ROOT/3d_raw_estimated/INFO_seq$SEQ.txt" ]; then
    echo "depth complete already"; cat "$CODA_ROOT/3d_raw_estimated/INFO_seq$SEQ.txt"
else
    "$D/depth.sh" "$SEQ"
fi

step "4. bag + models"
"$D/build_bag.sh" "$SEQ"

step "5. DAAAM run"
RUN_TAG=$TAG "$D/run.sh" "$SEQ"

step "pipeline done"
