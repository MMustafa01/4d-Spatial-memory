#!/usr/bin/env bash
# Open a DAAAM/Hydra scene graph (Spark-DSG .json) in DAAAM's Rerun viewer, on the laptop.
# Usage: scripts/view_dsg.sh [path/to/dsg.json] [extra run_static_visualizer.py args]
# Default: the seq-0 reference run (job 29561311) DAAAM output, copied from Marvin.
# Venv (.venv-viewer): rerun-sdk 0.46.1, spark-dsg 1.1.3 (PyPI), daaam -e --no-deps.
# Layers are stacked in z: objects 0 m, places 20 m, rooms 40 m (change with --z-offset-*).
# Camera: first person from the first agent pose (scripts/view_dsg_firstperson.py wraps DAAAM's
# visualizer unchanged). W/A/S/D move, Q/E down/up, Shift faster, drag to look.
# VIEW_SPEED=<m/s> (default 5); VIEW_EYE=orbital for DAAAM's default orbiting camera.
set -euo pipefail
DEV="$(cd "$(dirname "$0")/.." && pwd)"
DSG="${1:-$DEV/viewer_data/seq0_29561311/dsg.json}"
shift || true
source "$DEV/.venv-viewer/bin/activate"
python -u "$DEV/scripts/view_dsg_firstperson.py" --dsg "$DSG" --spawn "$@" 2>&1 | grep --line-buffered -v REGION_DEBUG
