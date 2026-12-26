#!/bin/bash
# Builds the EGG bag (scripts/egg_to_bag.py) inside the DAAAM image. No GPU. ~33 GB for all seven recordings.
# Needs download_egg.sh first.
#   scripts/docker/bg.sh scripts/docker/build_egg_bag.sh
#   BAG_DIR=$HOME/daaam_ws/data/egg_bag_1 scripts/docker/build_egg_bag.sh --batches 1    # one recording, for tests
set -euo pipefail
. "$(dirname "$0")/common.sh"
require_clean_repo
BAG_DIR=${BAG_DIR:-$WS/data/egg_bag}
test -s "$WS/data/egg.SOURCE" || { echo "ERROR: EGG is not completely downloaded (scripts/docker/download_egg.sh)"; exit 1; }
img_exec --name "egg-bag-$JOB_ID" -- python3 "$REPO_DIR/scripts/egg_to_bag.py" --egg "$WS/data/egg" --out "$BAG_DIR" "$@"
{ cat "$WS/data/egg.SOURCE"; git -C "$REPO_DIR" rev-parse HEAD; echo "options: $*"; } > "$BAG_DIR/SOURCE"
du -sh --apparent-size "$BAG_DIR"
echo "DONE, $(date)"
