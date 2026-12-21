#!/bin/bash
# Mundo's proxy world on the Docker machine (gib087), CPU only. See docs/mundo.md.
#   scripts/docker/mundo.sh build      build the image mundo-lite (~5 min the first time)
#   scripts/docker/mundo.sh preview    office proxy video along the shipped camera path -> $WS/runs/mundo/office/proxy.mp4
#   scripts/docker/mundo.sh selftest   viewer checks without a browser (push the monitor, record a clip)
#   scripts/docker/mundo.sh viewer     browser viewer on 127.0.0.1:${PORT:-8080}; open it through `ssh -L`
# WORLD=<proxy world folder> picks another world (default: the office that ships with Mundo).
set -euo pipefail
IMG=${IMG:-mundo-lite:latest}
. "$(dirname "$0")/common.sh"
cd "$REPO_DIR"

WORLD=${WORLD:-$REPO_DIR/Mundo/examples/assets/office/world}
OUT=${OUT:-$WS/runs/mundo/office}
mkdir -p "$OUT"

mundo() {  # run in the image with Mundo importable; the repo is mounted read-only
    img_exec -e PYTHONPATH="$REPO_DIR/Mundo" -w "$REPO_DIR/Mundo" -- "$@"
}

case "${1:-}" in
    build)
        MUNDO_COMMIT=$(git -C Mundo rev-parse --short HEAD)
        TAG=mundo-lite:$MUNDO_COMMIT-$(git rev-parse --short HEAD)
        # the context is container/docker only: the image copies no files
        DOCKER_BUILDKIT=0 docker build -f container/docker/mundo.Dockerfile -t "$TAG" container/docker
        docker tag "$TAG" mundo-lite:latest
        docker image inspect -f '{{.Size}}' "$TAG" | awk -v t="$TAG" '{printf "%s: %.1f GB\n", t, $1/1e9}'
        ;;
    preview)
        mundo python -m mundo preview --world "$WORLD" \
            --trajectory "$REPO_DIR/Mundo/examples/assets/office/trajectory.json" --out "$OUT"
        ;;
    selftest)
        mundo python "$REPO_DIR/scripts/mundo/world_viewer.py" --world "$WORLD" --out "$OUT" --selftest
        ;;
    viewer)
        mundo python "$REPO_DIR/scripts/mundo/world_viewer.py" --world "$WORLD" --out "$OUT" --port "${PORT:-8080}"
        ;;
    *)
        sed -n '2,7p' "$0"; exit 1 ;;
esac
