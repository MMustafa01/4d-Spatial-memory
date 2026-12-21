#!/bin/bash
# Mundo's proxy world on the Docker machine (gib087): CPU for physics and viewer, GPU for shapes. See docs/mundo.md.
#   scripts/docker/mundo.sh build      build the image mundo-lite (~5 min the first time)
#   scripts/docker/mundo.sh preview    office proxy video along the shipped camera path -> $WS/runs/mundo/office/proxy.mp4
#   scripts/docker/mundo.sh selftest   viewer checks without a browser (push the monitor, record a clip)
#   scripts/docker/mundo.sh viewer     browser viewer on 127.0.0.1:${PORT:-8080}; open it through `ssh -L`
#   scripts/docker/mundo.sh build-gpu  build the image mundo-gpu: lite + torch, transformers, Claude Code CLI
#   scripts/docker/mundo.sh sam3       download SAM 3 (gated: needs $WS/secrets/hf.env) -> $WS/weights/sam3
#   scripts/docker/mundo.sh shapes     finer shapes (Mundo's Shapes step, Claude + SAM 3, GPU) for $SHAPE_OBJECTS
#                                      -> $WS/runs/mundo/shapes/<time>/refined.json
# WORLD=<proxy world folder> picks another world (default: the office that ships with Mundo).
# REFINED=<refined.json> makes selftest and viewer use those finer shapes.
set -euo pipefail
case "${1:-}" in build-gpu|sam3|shapes) IMG=${IMG:-mundo-gpu:latest} ;; *) IMG=${IMG:-mundo-lite:latest} ;; esac
. "$(dirname "$0")/common.sh"
cd "$REPO_DIR"

WORLD=${WORLD:-$REPO_DIR/Mundo/examples/assets/office/world}
OUT=${OUT:-$WS/runs/mundo/office}
mkdir -p "$OUT"

mundo() {  # run in the image with Mundo importable; the repo is mounted read-only. Options before -- go to docker.
    local opts=()
    if [[ " $* " == *" -- "* ]]; then
        while [ "$1" != "--" ]; do opts+=("$1"); shift; done
        shift
    fi
    img_exec "${opts[@]}" -e PYTHONPATH="$REPO_DIR/Mundo" -w "$REPO_DIR/Mundo" -- "$@"
}
refined=()
[ -n "${REFINED:-}" ] && refined=(--refined "$REFINED")
SAM3=$WS/weights/sam3
# id, SAM 3 noun, role (free: it moves; fixed: things bump into it); one object per line
SHAPE_OBJECTS=${SHAPE_OBJECTS:-"monitor_central|computer monitor|free
desk_left|desk|fixed
chair_left|office chair|free
bin_red|waste bin|free"}

case "${1:-}" in
    build|build-gpu)
        NAME=mundo-lite TARGET=lite
        [ "$1" = build-gpu ] && NAME=mundo-gpu TARGET=gpu
        TAG=$NAME:$(git -C Mundo rev-parse --short HEAD)-$(git rev-parse --short HEAD)
        # the context is container/docker only: the image copies no files
        DOCKER_BUILDKIT=0 docker build -f container/docker/mundo.Dockerfile --target "$TARGET" -t "$TAG" container/docker
        docker tag "$TAG" "$NAME:latest"
        docker image inspect -f '{{.Size}}' "$TAG" | awk -v t="$TAG" '{printf "%s: %.1f GB\n", t, $1/1e9}'
        ;;
    sam3)
        [ -f "$WS/secrets/hf.env" ] || { echo "ERROR: $WS/secrets/hf.env (HF_TOKEN=...) is missing"; exit 1; }
        mkdir -p "$SAM3"
        # the PyTorch .pt copy of the weights is left out: transformers reads model.safetensors
        mundo --env-file "$WS/secrets/hf.env" -- hf download facebook/sam3 --exclude "*.pt" --local-dir "$SAM3"
        du -sh "$SAM3"
        ;;
    shapes)
        [ -f "$WS/secrets/claude.env" ] || { echo "ERROR: $WS/secrets/claude.env (CLAUDE_CODE_OAUTH_TOKEN=...) is missing"; exit 1; }
        [ -f "$SAM3/config.json" ] || { echo "ERROR: SAM 3 not found in $SAM3: run '$0 sam3' first"; exit 1; }
        require_clean_repo
        gpu_guard
        RUN=$WS/runs/mundo/shapes/$(date +%Y%m%d-%H%M%S)
        mkdir -p "$RUN" "$WS/home"
        args=()
        while IFS='|' read -r id concept role; do
            [ -n "$id" ] && args+=(--object "$id" "$concept" "$role")
        done <<< "$SHAPE_OBJECTS"
        { echo "mundo:    $(git -C Mundo rev-parse HEAD)"; echo "repo:     $(git rev-parse HEAD)"; machine_info; } > "$RUN/provenance.txt"
        mundo --gpu --env-file "$WS/secrets/claude.env" -- python "$REPO_DIR/scripts/mundo/shapes.py" \
            --world "$WORLD" --out "$RUN" --sam3 "$SAM3" "${args[@]}"
        echo "viewer with these shapes: REFINED=$RUN/refined.json $0 viewer"
        ;;
    preview)
        mundo python -m mundo preview --world "$WORLD" \
            --trajectory "$REPO_DIR/Mundo/examples/assets/office/trajectory.json" --out "$OUT"
        ;;
    selftest)
        mundo python "$REPO_DIR/scripts/mundo/world_viewer.py" --world "$WORLD" --out "$OUT" --selftest "${refined[@]}"
        ;;
    viewer)
        mundo python "$REPO_DIR/scripts/mundo/world_viewer.py" --world "$WORLD" --out "$OUT" --port "${PORT:-8080}" \
            "${refined[@]}"
        ;;
    *)
        sed -n '2,12p' "$0"; exit 1 ;;
esac
