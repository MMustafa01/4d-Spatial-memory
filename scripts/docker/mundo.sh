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
#   scripts/docker/mundo.sh boxer      Boxer code (pinned) + weights -> $WS/third_party/boxer (weights in its ckpts/)
#   scripts/docker/mundo.sh pi3x       Pi3 code (pinned) + Pi3X weights (CC BY-NC 4.0) -> $WS/third_party/Pi3, $WS/weights/Pi3X
#   scripts/docker/mundo.sh recreate   Mundo's reconstruction of the office from its 48 photos, Claude as the agent
#                                      -> $WS/runs/mundo/recreate/<time>/world; CAMERAS=0: Pi3X estimates the cameras;
#                                      LOOP=paper: edit/review rounds as in the paper (default: Mundo's code, 1 round)
#   scripts/docker/mundo.sh finish     world of a recreate run ($RUN) that ran out of tool calls; see finish_run.py
#   scripts/docker/mundo.sh egg        frames of the EGG dataset ($FRAMES, default the kitchen) -> images and cameras for
#                                      recreate in $WS/data/mundo/<name>; then WORLD=<that folder> ... recreate
#   scripts/docker/mundo.sh interact   Mundo's physical interaction for INSTRUCTION="..." in $WORLD, without the video
#                                      model: Claude's actions, finer shapes, MuJoCo -> $WS/runs/mundo/interact/<time>
#                                      OVERVIEW=1: fixed camera above the room (for actions spread across it)
# WORLD=<proxy world folder> picks another world (default: the office that ships with Mundo).
# VIEWS="0 3 6 9" makes preview fly through those context views of $WORLD (default: the shipped office path);
# HFOV=<degrees> sets the preview's field of view, CHUNKS=2 makes it longer (5.2 s, 3.75 s more per further chunk).
# RUN_TAG=<text> is added to the name of a recreate run; PROMPT="..." is a request to its agent.
# REFINED=<refined.json> makes selftest and viewer use those finer shapes; extra arguments go to world_viewer.py
# (e.g. viewer --free chair_3 8 0.6 0.1 sets that object free). FREE=<free.txt of interact> sets its objects free.
set -euo pipefail
case "${1:-}" in build-gpu|sam3|shapes|boxer|pi3x|recreate|finish|interact) IMG=${IMG:-mundo-gpu:latest} ;; *) IMG=${IMG:-mundo-lite:latest} ;; esac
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
free=()
if [ -n "${FREE:-}" ]; then
    while read -r id mass friction restitution; do
        [ -n "$id" ] && free+=(--free "$id" "$mass" "$friction" "$restitution")
    done < "$FREE"
fi
SAM3=$WS/weights/sam3
BOXER=$WS/third_party/boxer BOXER_COMMIT=3fd6a70594a923dbf72d6b7585a0c05ac34b7019
PI3=$WS/third_party/Pi3 PI3_COMMIT=a65e87ee9fb84ee4fd7a15ff8d8a26d16119da99 PI3X=$WS/weights/Pi3X
clone_pinned() {  # url folder commit
    [ -d "$2/.git" ] || git clone -q "$1" "$2"
    git -C "$2" checkout -q "$3"
    echo "$2 at $(git -C "$2" rev-parse --short HEAD)"
}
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
    boxer)
        clone_pinned https://github.com/facebookresearch/boxer "$BOXER" "$BOXER_COMMIT"
        # Boxer reads OWLv2 from <source>/ckpts and Mundo points DINOv3 beside the checkpoint: one folder for all three
        mundo -- hf download facebook/boxer boxernet_hw960in2x6d768-c88128f8.ckpt \
            dinov3_vits16plus_pretrain_lvd1689m-4057cbaa.pth owlv2-base-patch16-ensemble.pt --local-dir "$BOXER/ckpts"
        du -sh "$BOXER/ckpts"
        ;;
    pi3x)
        clone_pinned https://github.com/yyfz/Pi3 "$PI3" "$PI3_COMMIT"
        mkdir -p "$PI3X"
        mundo -- hf download yyfz233/Pi3X --local-dir "$PI3X"
        du -sh "$PI3X"
        ;;
    recreate)
        [ -f "$WS/secrets/claude.env" ] || { echo "ERROR: $WS/secrets/claude.env (CLAUDE_CODE_OAUTH_TOKEN=...) is missing"; exit 1; }
        [ -f "$SAM3/config.json" ] || { echo "ERROR: SAM 3 not found in $SAM3: run '$0 sam3' first"; exit 1; }
        [ -f "$BOXER/ckpts/owlv2-base-patch16-ensemble.pt" ] || { echo "ERROR: Boxer not found: run '$0 boxer' first"; exit 1; }
        cameras=(--cameras "$WORLD/views.npz") NAME=with-cameras
        if [ "${CAMERAS:-1}" = 0 ]; then
            [ -f "$PI3X/model.safetensors" ] || { echo "ERROR: Pi3X not found: run '$0 pi3x' first"; exit 1; }
            cameras=() NAME=photos-only
        fi
        # refinement budget: {} keeps Mundo's code defaults (1 editing session). LOOP=paper: the paper's appendix,
        # 30 calls and 300 s per session, rounds until the reviewer accepts, a session changes nothing or 64 calls in
        # all; 10 sessions is the most Mundo allows and the total time is raised so neither stops the loop first
        budget='{}'
        if [ "${LOOP:-}" = paper ]; then
            budget='{"max_editor_sessions": 10, "max_editor_actions": 64, "max_session_actions": 30, "max_session_seconds": 300, "max_edit_seconds": 3600, "no_progress_patience": 1}'
            NAME=$NAME-paperloop
        fi
        NAME=$NAME${RUN_TAG:-}
        require_clean_repo
        gpu_guard
        RUN=$WS/runs/mundo/recreate/$(date +%Y%m%d-%H%M%S)-$NAME
        mkdir -p "$RUN" "$WS/home"
        # Mundo's settings file with this machine's paths (Mundo's own configs/mundo.json is left as it is)
        cat > "$RUN/mundo_config.json" <<CONFIG
{
  "reconstruction": {
    "pi3x": {"source": "$PI3", "checkpoint": "$PI3X/model.safetensors"},
    "sam3": {"checkpoint": "$SAM3"},
    "boxer": {"source": "$BOXER", "checkpoint": "$BOXER/ckpts/boxernet_hw960in2x6d768-c88128f8.ckpt"},
    "gpu": 0,
    "budget": $budget
  },
  "agent": {"backend": "claude", "model": "${AGENT_MODEL:-claude-opus-5-5}", "effort": "${AGENT_EFFORT:-medium}"}
}
CONFIG
        { echo "mundo:    $(git -C Mundo rev-parse HEAD)"; echo "repo:     $(git rev-parse HEAD)"
          echo "boxer:    $(git -C "$BOXER" rev-parse HEAD)"
          [ -d "$PI3/.git" ] && echo "pi3:      $(git -C "$PI3" rev-parse HEAD)"
          echo "world:    $WORLD"; echo "prompt:   ${PROMPT:-}"; machine_info; } > "$RUN/provenance.txt"
        mundo --gpu --env-file "$WS/secrets/claude.env" -- python "$REPO_DIR/scripts/mundo/recreate.py" \
            --images "$WORLD/images" "${cameras[@]}" --config "$RUN/mundo_config.json" --out "$RUN" \
            ${PROMPT:+--prompt "$PROMPT"}
        echo "viewer with the new world: WORLD=$RUN/world OUT=$RUN $0 viewer"
        ;;
    finish)
        mundo python "$REPO_DIR/scripts/mundo/finish_run.py" --run "${RUN:?RUN=<recreate run folder>}"
        ;;
    egg)
        require_clean_repo
        FRAMES=${FRAMES:-$REPO_DIR/scripts/mundo/egg_kitchen.txt}
        DEST=$WS/data/mundo/$(basename "$FRAMES" .txt)
        mkdir -p "$WS/data/mundo"
        mundo python "$REPO_DIR/scripts/mundo/egg_views.py" --egg "$WS/data/egg" --frames "$FRAMES" --out "$DEST"
        { echo "egg:      $(tr '\n' ' ' < "$WS/data/egg.SOURCE")"; echo "frames:   $FRAMES"
          echo "repo:     $(git rev-parse HEAD)"; } > "$DEST/SOURCE"
        echo "next: WORLD=$DEST RUN_TAG=-$(basename "$DEST") scripts/docker/bg.sh $0 recreate"
        ;;
    preview)
        trajectory=$REPO_DIR/Mundo/examples/assets/office/trajectory.json
        if [ -n "${VIEWS:-}" ]; then
            trajectory=$OUT/trajectory.json
            # shellcheck disable=SC2086  # VIEWS is a list
            mundo python "$REPO_DIR/scripts/mundo/views_trajectory.py" --world "$WORLD" --views $VIEWS \
                --chunks "${CHUNKS:-1}" --out "$trajectory"
        fi
        mundo python -m mundo preview --world "$WORLD" --trajectory "$trajectory" ${HFOV:+--hfov "$HFOV"} \
            --chunks "${CHUNKS:-1}" --out "$OUT"
        ;;
    selftest)
        mundo python "$REPO_DIR/scripts/mundo/world_viewer.py" --world "$WORLD" --out "$OUT" --selftest "${refined[@]}" "${free[@]}" "${@:2}"
        ;;
    viewer)
        mundo python "$REPO_DIR/scripts/mundo/world_viewer.py" --world "$WORLD" --out "$OUT" --port "${PORT:-8080}" \
            "${refined[@]}" "${free[@]}" "${@:2}"
        ;;
    interact)
        [ -f "$WS/secrets/claude.env" ] || { echo "ERROR: $WS/secrets/claude.env (CLAUDE_CODE_OAUTH_TOKEN=...) is missing"; exit 1; }
        [ -f "$SAM3/config.json" ] || { echo "ERROR: SAM 3 not found in $SAM3: run '$0 sam3' first"; exit 1; }
        [ -n "${INSTRUCTION:-}" ] || { echo 'ERROR: give INSTRUCTION="what should happen"'; exit 1; }
        require_clean_repo
        gpu_guard
        RUN=$WS/runs/mundo/interact/$(date +%Y%m%d-%H%M%S)
        mkdir -p "$RUN" "$WS/home"
        { echo "mundo:    $(git -C Mundo rev-parse HEAD)"; echo "repo:     $(git rev-parse HEAD)"
          echo "world:    $WORLD"; echo "instruction: $INSTRUCTION"; machine_info; } > "$RUN/provenance.txt"
        mundo --gpu --env-file "$WS/secrets/claude.env" -- python "$REPO_DIR/scripts/mundo/interact.py" \
            --world "$WORLD" --sam3 "$SAM3" --out "$RUN" --instruction "$INSTRUCTION" ${OVERVIEW:+--overview}
        echo "viewer: REFINED=$RUN/refined.json FREE=$RUN/free.txt WORLD=$WORLD OUT=$RUN $0 viewer"
        ;;
    *)
        sed -n '2,27p' "$0"; exit 1 ;;
esac
