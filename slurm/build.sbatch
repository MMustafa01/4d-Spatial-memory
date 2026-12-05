#!/bin/bash
#SBATCH --job-name=daaam-build
#SBATCH --partition=intelsr_short
#SBATCH --cpus-per-task=32
#SBATCH --mem=192G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x-%j.out
#
# Builds the DAAAM Apptainer image on a CPU node.
# Submit from the repo root on Marvin:
#   cd ~/dev/4d-Spatial-memory && git pull && git submodule update --init
#   mkdir -p logs && sbatch slurm/build.sbatch
# Follow progress:  tail -f logs/daaam-build-<jobid>.out

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
REPO_DIR=$(git rev-parse --show-toplevel)
cd "$REPO_DIR"

# --- Refuse to build from a checkout that doesn't match a commit ---
if [ -n "$(git status --porcelain)" ]; then
    echo "ERROR: uncommitted changes in $REPO_DIR (commit and push on the laptop, then git pull):"
    git status --short
    exit 1
fi
if git submodule status | grep -q '^[-+U]'; then
    echo "ERROR: submodule not at the recorded commit; run: git submodule update --init"
    git submodule status
    exit 1
fi
REPO_COMMIT=$(git rev-parse HEAD)
DAAAM_COMMIT=$(git -C DAAAM rev-parse HEAD)

# --- Paths ---
WS=${WS:-$(ws_find daaam)}
export APPTAINER_CACHEDIR=${APPTAINER_CACHEDIR:-$WS/apptainer/cache}
# Build scratch on the node-local NVMe (fast, supports xattrs); fall back to Lustre.
LOCAL_TMP=/tmp/${USER}-build-${SLURM_JOB_ID}
mkdir -p "$LOCAL_TMP"
if [ "$(df --output=avail -BG /tmp | tail -1 | tr -dc 0-9)" -ge 100 ]; then
    export APPTAINER_TMPDIR=$LOCAL_TMP
else
    export APPTAINER_TMPDIR=$WS/apptainer/tmp/build-${SLURM_JOB_ID}
    mkdir -p "$APPTAINER_TMPDIR"
fi
trap 'rm -rf "$LOCAL_TMP"' EXIT

NAME=daaam-${DAAAM_COMMIT:0:7}-${REPO_COMMIT:0:7}
OUT=$WS/images/$NAME.sif
mkdir -p "$WS/images" "$APPTAINER_CACHEDIR"

echo "job        : $SLURM_JOB_ID on $(hostname), $(date)"
echo "repo       : $REPO_DIR @ $REPO_COMMIT"
echo "daaam      : $DAAAM_COMMIT"
echo "output     : $OUT"
echo "tmpdir     : $APPTAINER_TMPDIR ($(df -h --output=avail "$APPTAINER_TMPDIR" | tail -1) free)"
echo "apptainer  : $(apptainer --version)"
echo

# --- Build (to a .partial file, renamed only on success) ---
apptainer build --fakeroot -F \
    --build-arg REPO_DIR="$REPO_DIR" \
    --build-arg REPO_COMMIT="$REPO_COMMIT" \
    --build-arg DAAAM_COMMIT="$DAAAM_COMMIT" \
    "$OUT.partial" container/daaam.def
mv "$OUT.partial" "$OUT"
ln -sfn "$NAME.sif" "$WS/images/daaam.sif"   # daaam.sif always points to the latest build

# --- Keep the record of what is inside next to the image ---
apptainer exec "$OUT" cat /opt/build_info.txt  > "$WS/images/$NAME.build_info.txt"
apptainer exec "$OUT" cat /opt/repos.lock.yaml > "$WS/images/$NAME.repos.lock.yaml"
apptainer exec "$OUT" cat /opt/pip-freeze.txt  > "$WS/images/$NAME.pip-freeze.txt"

echo
echo "DONE: $OUT ($(du -h "$OUT" | cut -f1)), $(date)"
