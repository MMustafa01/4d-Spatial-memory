#!/bin/bash
#SBATCH --job-name=coda-download
#SBATCH --partition=intelsr_short
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=06:00:00
#SBATCH --dependency=singleton
#SBATCH --output=logs/%x-%j.out
#
# Downloads one CODa sequence (default 0) into the workspace and extracts only what
# DAAAM-ROS's CODa dataloader reads: 2d_rect/cam{0,1}, calibrations, poses, timestamps.
# The zip is kept, so other folders (e.g. LiDAR) can be extracted later without re-downloading.
#
# Submit from the repo root on Marvin:
#   mkdir -p logs && sbatch slurm/download_coda.sbatch 0
#
# Sequence 0 is 44.7 GB (checked 6 Dec 2026). The URL is the one coda-devkit's
# scripts/download_split.py uses; we call wget directly because that script asks for a
# Y/N confirmation, which hangs in a batch job. wget -c resumes a partial download, so
# resubmitting after a failure continues where it stopped.

set -euo pipefail
SEQ=${1:-0}
WS=${WS:-$(ws_find daaam)}
DEST=$WS/data/coda
ZIP=$DEST/zips/$SEQ.zip
URL=https://web.corral.tacc.utexas.edu/texasrobotics/web_CODa/sequences/$SEQ.zip
mkdir -p "$DEST/zips"

echo "job      : $SLURM_JOB_ID on $(hostname), $(date)"
echo "sequence : $SEQ"
echo "url      : $URL"
echo "dest     : $DEST"
echo

# --- 1. Download (resumable) and check the size against the server's ---
EXPECTED=$(curl -sIL --max-time 30 "$URL" | grep -i '^content-length' | tail -1 | tr -dc 0-9)
echo "expected size: $EXPECTED bytes"
wget -c --progress=dot:giga -O "$ZIP" "$URL"
ACTUAL=$(stat -c %s "$ZIP")
if [ "$ACTUAL" != "$EXPECTED" ]; then
    echo "ERROR: size mismatch ($ACTUAL vs $EXPECTED). Resubmit to resume."
    exit 1
fi
echo "download OK, $(date)"
echo

# --- 2. What's in the zip: size per top-level folders ---
echo "zip contents (GB per folder, first two path levels):"
unzip -Z1 "$ZIP" >/dev/null   # fails early if the archive index cannot be read
unzip -l "$ZIP" | awk 'NR>3 && $4!="" {n=split($4,p,"/"); k=(n>2)?p[1]"/"p[2]:p[1]; s[k]+=$1}
    END {for (k in s) printf "  %8.2f  %s\n", s[k]/1e9, k}' | sort -k2
echo

# --- 3. Extract only what the dataloader and depth estimation need ---
# unzip exits 11 when a pattern matches nothing; that is fine here, checked in step 4.
rc=0
unzip -n -q "$ZIP" '*2d_rect/*' '*calibrations/*' '*poses/*' '*timestamps/*' -d "$DEST/extracted" || rc=$?
if [ "$rc" -ne 0 ] && [ "$rc" -ne 11 ]; then
    echo "ERROR: unzip failed with exit code $rc"
    exit 1
fi

# --- 4. Find the dataset root (the folder that contains 2d_rect) and check it ---
RECT=$(find "$DEST/extracted" -maxdepth 4 -type d -name 2d_rect | head -1)
if [ -z "$RECT" ]; then
    echo "ERROR: no 2d_rect folder after extraction; see the zip contents above"
    exit 1
fi
ROOT=$(dirname "$RECT")
echo "CODA_ROOT_DIR=$ROOT"
echo "$ROOT" > "$DEST/CODA_ROOT_DIR.txt"

missing=0
for p in "2d_rect/cam0/$SEQ" "2d_rect/cam1/$SEQ" "calibrations/$SEQ" "timestamps/$SEQ.txt"; do
    if [ -e "$ROOT/$p" ]; then echo "  ok      $p"; else echo "  MISSING $p"; missing=1; fi
done
if [ -d "$ROOT/poses/dense_global/" ] || [ -d "$ROOT/poses/dense/" ]; then
    echo "  ok      poses ($(ls "$ROOT/poses" | tr '\n' ' '))"
else
    echo "  MISSING poses/dense_global (or poses/dense)"; missing=1
fi
echo "  cam0 frames: $(find "$ROOT/2d_rect/cam0/$SEQ" -name '*.png' 2>/dev/null | wc -l)"
echo "  cam1 frames: $(find "$ROOT/2d_rect/cam1/$SEQ" -name '*.png' 2>/dev/null | wc -l)"
du -sh "$ROOT"
[ "$missing" -eq 0 ] || { echo "ERROR: some expected paths are missing"; exit 1; }

echo
echo "DONE: CODa sequence $SEQ at $ROOT, $(date)"
