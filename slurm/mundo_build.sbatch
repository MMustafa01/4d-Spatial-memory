#!/bin/bash
#SBATCH --job-name=mundo-build
#SBATCH --partition=intelsr_short
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x-%j.out
#
# Mundo renderer on Marvin, step 1 of 3 (CPU node): build container/mundo.def into $WS/images/mundo-<commit>.sif,
# fetch Mundo's code at the pinned commit into $WS/src, and test both by drawing the proxy video of Mundo's office
# example on the CPU. Doesn't touch the checkout (other jobs use it), so run from its root:
#   git fetch; C=$(git rev-parse origin/<branch>)
#   git show $C:slurm/mundo_build.sbatch | REPO_COMMIT=$C sbatch
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
REPO_DIR=$(git rev-parse --show-toplevel)
: "${REPO_COMMIT:?set REPO_COMMIT (see the header)}"
WS=${WS:-$(ws_find daaam)}
MUNDO_COMMIT=$(git -C "$REPO_DIR" rev-parse "$REPO_COMMIT:Mundo")   # the submodule commit the repo records
MUNDO=$WS/src/Mundo-${MUNDO_COMMIT:0:7}
DEF_COMMIT=$(git -C "$REPO_DIR" log -1 --format=%H "$REPO_COMMIT" -- container/mundo.def)   # last change of the recipe
NAME=mundo-${DEF_COMMIT:0:7}   # so an image that is already built is used again
OUT=$WS/images/$NAME.sif

export APPTAINER_CACHEDIR=${APPTAINER_CACHEDIR:-$WS/apptainer/cache}
LOCAL_TMP=/tmp/${USER}-mundo-build-${SLURM_JOB_ID}
mkdir -p "$LOCAL_TMP" "$WS/images" "$WS/src" "$APPTAINER_CACHEDIR"
trap 'rm -rf "$LOCAL_TMP"' EXIT
export APPTAINER_TMPDIR=$LOCAL_TMP
echo "job $SLURM_JOB_ID on $(hostname), $(date); repo $REPO_COMMIT; Mundo $MUNDO_COMMIT; $(apptainer --version)"
echo "output $OUT; tmp $(df -h --output=avail /tmp | tail -1) free"

if [ ! -d "$MUNDO" ]; then
    git clone -q https://github.com/Luo-Yihang/Mundo "$MUNDO.partial-$SLURM_JOB_ID"
    git -C "$MUNDO.partial-$SLURM_JOB_ID" checkout -q --detach "$MUNDO_COMMIT"
    mv "$MUNDO.partial-$SLURM_JOB_ID" "$MUNDO"
fi
[ "$(git -C "$MUNDO" rev-parse HEAD)" = "$MUNDO_COMMIT" ] || { echo "ERROR: $MUNDO is not at $MUNDO_COMMIT"; exit 1; }

if [ ! -s "$OUT" ]; then
    git -C "$REPO_DIR" show "$REPO_COMMIT:container/mundo.def" > "$LOCAL_TMP/mundo.def"
    apptainer build --fakeroot -F "$OUT.partial" "$LOCAL_TMP/mundo.def"
    mv "$OUT.partial" "$OUT"
fi
apptainer exec "$OUT" cat /opt/pip-freeze.txt > "$WS/images/$NAME.pip-freeze.txt"

echo "== test: proxy video of Mundo's office example (CPU)"
T=$MUNDO/examples/assets/office
mkdir -m 700 "$LOCAL_TMP/xdg"   # Mesa's scratch files; the job's own XDG_RUNTIME_DIR doesn't exist in the container
apptainer exec --bind "$WS" --bind "$LOCAL_TMP" --env PYTHONPATH="$MUNDO",XDG_RUNTIME_DIR="$LOCAL_TMP/xdg" "$OUT" \
    python -m mundo preview --world "$T/world" --trajectory "$T/trajectory.json" --out "$LOCAL_TMP/office"
ls -l "$LOCAL_TMP/office/proxy.mp4"
ln -sfn "$NAME.sif" "$WS/images/mundo.sif"
echo "DONE: $OUT ($(du -h "$OUT" | cut -f1)), $(date)"
