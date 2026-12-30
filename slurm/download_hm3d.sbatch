#!/bin/bash
#SBATCH --job-name=hm3d-download
#SBATCH --partition=intelsr_short
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=06:00:00
#SBATCH --dependency=singleton
#SBATCH --output=logs/%x-%j.out
#
# Downloads the HM3D v0.2 val split (5.3 GB: habitat meshes, semantic annotations, configs)
# and unpacks the 8 homes that HOV-SG and ASHiTA evaluate on. The tars are kept.
#
#   Marvin, from the repo root:  mkdir -p logs && sbatch slurm/download_hm3d.sbatch
#   gib087:                      WS=~/daaam_ws bash slurm/download_hm3d.sbatch
#
# Needs a Matterport API token in $WS/secrets/matterport.curl (mode 600), one line:
#   user = "TOKEN_ID:TOKEN_SECRET"
# curl reads the token from that file, so it is not in the log or the process list.
#
# Result: $WS/data/hm3d/hm3d_annotated_basis.scene_dataset_config.json
#         $WS/data/hm3d/val/<scene>/<id>.{basis.glb,basis.navmesh,semantic.glb,semantic.txt}

set -euo pipefail
WS=${WS:-$(ws_find daaam)}
DEST=$WS/data/hm3d
TOKEN=$WS/secrets/matterport.curl
BASE=https://api.matterport.com/resources/habitat
TARS="hm3d-val-semantic-configs-v0.2.tar hm3d-val-semantic-annots-v0.2.tar hm3d-val-habitat-v0.2.tar"
SCENES="00824-Dd4bFSTQ8gi 00829-QaLdnwvtxbs 00843-DYehNKdT76V 00861-GLAQ4DNUx5U
        00862-LT9Jq6dN3Ea 00873-bxsVRursffK 00877-4ok3usBNeis 00890-6s7QHgap2fW"

echo "job  : ${SLURM_JOB_ID:-none} on $(hostname), $(date)"
echo "dest : $DEST"
mkdir -p "$DEST/val"
cd "$DEST"

# --- 1. Download (resumable); a tar gets its final name only when it is complete ---
for f in $TARS; do
    if [ -e "$f" ]; then echo "have $f"; continue; fi
    [ -r "$TOKEN" ] || { echo "ERROR: no token file at $TOKEN"; exit 1; }
    for try in 1 2 3 4 5; do
        rc=0
        curl -sS -L --fail -C - -K "$TOKEN" -o "$f.part" "$BASE/$f" \
            -w "  $f: http %{http_code}, %{size_download} bytes, %{time_total} s\n" || rc=$?
        [ "$rc" -eq 0 ] && break
        echo "  attempt $try failed (curl exit $rc), $(date)"
        sleep 20
    done
    [ "$rc" -eq 0 ] || { echo "ERROR: could not download $f; run again to resume"; exit 1; }
    tar tf "$f.part" > /dev/null   # reads the whole archive; fails if it is damaged
    mv "$f.part" "$f"
done
echo
sha256sum $TARS
echo

# --- 2. Unpack the config and the 8 homes ---
tar xf hm3d-val-semantic-configs-v0.2.tar hm3d_annotated_basis.scene_dataset_config.json
for f in hm3d-val-semantic-annots-v0.2.tar hm3d-val-habitat-v0.2.tar; do
    tar tf "$f" > "$f.list"
    echo "$f: $(grep -c . "$f.list") entries, first file: $(grep -v '/$' "$f.list" | head -n 1)"
    for s in $SCENES; do
        # Take files only and drop any leading folders, so every home ends up in val/<scene>/
        grep -E "(^|/)$s/[^/]+$" "$f.list" > pick.list || { echo "ERROR: $s is not in $f"; exit 1; }
        tar xf "$f" -T pick.list --transform "s|^.*$s/|val/$s/|"
    done
done
rm -f pick.list
echo

# --- 3. Check: every file is there, and every .glb is as long as its header says ---
bad=0
for s in $SCENES; do
    id=${s#*-}
    line="$s"
    for ext in basis.glb basis.navmesh semantic.glb semantic.txt; do
        p=val/$s/$id.$ext
        if [ ! -s "$p" ]; then line+=" | MISSING $ext"; bad=1; continue; fi
        if [[ $ext == *.glb ]]; then
            magic=$(head -c 4 "$p")
            len=$(od -An -tu4 -j8 -N4 "$p" | tr -d ' ')
            if [ "$magic" != glTF ] || [ "$len" != "$(stat -c %s "$p")" ]; then
                line+=" | DAMAGED $ext"; bad=1; continue
            fi
        fi
        line+=" | $ext $(du -h --apparent-size "$p" | cut -f1)"
    done
    line+=" | $(tail -n +2 "val/$s/$id.semantic.txt" 2>/dev/null | grep -c .) labelled objects"
    [ -e "val/$s/$id.glb" ] && line+=" | also $id.glb"
    echo "$line"
done
du -sh --apparent-size "$DEST" "$DEST/val"
[ "$bad" -eq 0 ] || { echo "ERROR: files are missing or damaged, see above"; exit 1; }
echo "DONE: 8 of 8 homes complete, $(date)"
