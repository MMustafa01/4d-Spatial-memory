#!/bin/bash
# Runs one of the Docker jobs in a detached tmux session with its output in a log file, so it
# survives a VPN drop or a closed laptop (the Docker counterpart of sbatch + --output).
#   scripts/docker/bg.sh <script> [args...]
#   e.g. RUN_TAG=_seg9400-11799 QUEUE_FIX=1 scripts/docker/bg.sh scripts/docker/run.sh 3
# The environment (QUEUE_FIX, CODA_ROOT, ...) is passed on. Then:
#   tail -f logs/<name>.log          follow the output
#   tmux attach -t <name>            look at it live (detach again: Ctrl-b d)
#   tmux ls                          list running jobs
set -euo pipefail
SCRIPT=${1:?usage: bg.sh <script> [args...]}; shift
REPO_DIR=$(git -C "$(dirname "$0")" rev-parse --show-toplevel)
NAME=$(basename "$SCRIPT" .sh)-$(date +%Y%m%d-%H%M%S)
LOG=$REPO_DIR/logs/$NAME.log
mkdir -p "$REPO_DIR/logs"
# Keep the caller's environment: tmux starts a fresh login shell otherwise.
ENV_FILE=$(mktemp); export -p > "$ENV_FILE"
tmux new-session -d -s "$NAME" -c "$REPO_DIR" \
    "bash -c '. \"$ENV_FILE\"; rm -f \"$ENV_FILE\"; \"$SCRIPT\" $(printf '%q ' "$@") 2>&1 | tee \"$LOG\"; echo \"exit code \${PIPESTATUS[0]}\" | tee -a \"$LOG\"'"
echo "started tmux session $NAME"
echo "log: $LOG"
