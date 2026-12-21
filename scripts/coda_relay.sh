#!/bin/bash
# Relays one CODa sequence or split from the TACC server through this machine to a remote machine
# that cannot download it itself (TACC refused gib087 from 17 Dec 2026, 19:11):
#   1. lists the files the remote already has (ssh), so only the rest is downloaded
#   2. downloads the rest here (scripts/coda_remote_extract.py --skip-list; CRC-checked)
#   3. rsyncs them into the remote's seq<SEQ>_raw/ and checks every selected file there by size
# Then on the remote: SKIP_DOWNLOAD=1 scripts/docker/pipeline.sh <seq> <A-B|all>.
#
#   LOCAL=/media/$USER/SSD256/coda scripts/coda_relay.sh 3 9400-11799
#   LOCAL=/media/$USER/SSD256/coda scripts/coda_relay.sh 4 all
# Knobs: HOST (gib087), REMOTE_WS (daaam_ws, relative to the remote home), WORKERS (8; TACC limits
# speed per connection, but 32 at once got gib087 blocked), MAX_TRIES (6, 10 min apart).
# A rerun continues: finished files here and on the remote are skipped.
set -euo pipefail
SEQ=${1:?usage: LOCAL=<dir> coda_relay.sh <seq> <A-B|all>}
FRAMES=${2:?usage: LOCAL=<dir> coda_relay.sh <seq> <A-B|all>}
LOCAL=${LOCAL:?set LOCAL (download folder on this machine)}
HOST=${HOST:-gib087}
REMOTE_WS=${REMOTE_WS:-daaam_ws}
WORKERS=${WORKERS:-8}
MAX_TRIES=${MAX_TRIES:-6}
REPO_DIR=$(git -C "$(dirname "$0")" rev-parse --show-toplevel)
RAW=$LOCAL/seq${SEQ}_raw
R_RAW=$REMOTE_WS/data/coda/seq${SEQ}_raw
TAG=seq${SEQ}_${FRAMES/-/_}
MAN=$LOCAL/manifests/$TAG.txt
HAS=$LOCAL/manifests/$TAG.remote_has.txt
RANGE=(--frames "$FRAMES"); [ "$FRAMES" = all ] && RANGE=()
INCL=(--include "2d_rect/cam[01]/$SEQ/" --include "poses/dense_global/$SEQ\.txt\$"
      --include "timestamps/$SEQ\.txt\$" --include "calibrations/$SEQ/")
mkdir -p "$RAW" "$LOCAL/manifests"

echo "relay    : seq $SEQ frames $FRAMES, $(hostname -s) -> $HOST:$R_RAW, $(date)"
echo "local    : $RAW"

# --- 1. What the remote has (finished files only; downloads write *.part first) ---
ssh "$HOST" "mkdir -p $R_RAW && cd $R_RAW && find . -type f ! -name '*.part' -printf '%P\n'" > "$HAS"
echo "remote has $(wc -l < "$HAS") files"

# --- 2. Download the rest here ---
for i in $(seq 1 "$MAX_TRIES"); do
    echo "[$(date +%H:%M:%S)] download, try $i of $MAX_TRIES"
    python3 -u "$REPO_DIR/scripts/coda_remote_extract.py" --seq "$SEQ" --dest "$RAW" "${RANGE[@]}" \
        --workers "$WORKERS" --skip-list "$HAS" --manifest "$MAN" "${INCL[@]}" && break
    [ "$i" -lt "$MAX_TRIES" ] || { echo "ERROR: download still failing after $MAX_TRIES tries"; exit 1; }
    echo "[$(date +%H:%M:%S)] download failed; retrying in 10 min"; sleep 600
done

# --- 3. Copy to the remote and check it ---
START=$(date +%s)
rsync -rt --partial --exclude '*.part' --chmod=D755,F644 --info=progress2,stats1 "$RAW/" "$HOST:$R_RAW/"
echo "rsync took $(( ($(date +%s) - START) / 60 )) min"
BAD=$(ssh "$HOST" "cd $R_RAW && while read -r sz p; do [ \"\$(stat -c %s \"\$p\" 2>/dev/null)\" = \"\$sz\" ] || echo \"\$p\"; done" < "$MAN")
if [ -n "$BAD" ]; then
    echo "ERROR: $(echo "$BAD" | wc -l) of $(wc -l < "$MAN") files missing or wrong size on $HOST, first:"
    echo "$BAD" | head -5; exit 1
fi
echo "complete on $HOST: all $(wc -l < "$MAN") selected files, sizes match"
echo "next, on $HOST: SKIP_DOWNLOAD=1 QUEUE_FIX=1 scripts/docker/bg.sh scripts/docker/pipeline.sh $SEQ $FRAMES"
echo "DONE, $(date)"
