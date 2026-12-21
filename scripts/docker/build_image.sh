#!/bin/bash
# Docker counterpart of slurm/build.sbatch: builds the DAAAM image from container/daaam.def
# (via container/docker/Dockerfile) and checks it with the def's %test.
# Downloads ~12-15 GB (ROS base image, apt, torch cu128, TensorRT, pip packages, ~17 repos).
#
# From the repo root on the Docker machine (in the background: scripts/docker/bg.sh):
#   git submodule update --init && scripts/docker/build_image.sh
# Result: image daaam:<daaam7>-<repo7>, also tagged daaam:latest, and next to it in
# $WS/images/: <name>.build_info.txt, .repos.lock.yaml, .pip-freeze.txt, .docker_info.txt
set -euo pipefail
. "$(dirname "$0")/common.sh"
cd "$REPO_DIR"

require_clean_repo
if git submodule status | grep -q '^[-+U]'; then
    echo "ERROR: submodule not at the recorded commit; run: git submodule update --init"
    git submodule status; exit 1
fi
REPO_COMMIT=$(git rev-parse HEAD)
DAAAM_COMMIT=$(git -C DAAAM rev-parse HEAD)
NAME=daaam-${DAAAM_COMMIT:0:7}-${REPO_COMMIT:0:7}
TAG=daaam:${DAAAM_COMMIT:0:7}-${REPO_COMMIT:0:7}

echo "host       : $(hostname -s), $(date)"
echo "repo       : $REPO_DIR @ $REPO_COMMIT"
echo "daaam      : $DAAAM_COMMIT"
echo "image      : $TAG"
echo "docker     : $(docker version -f '{{.Server.Version}}'), root $(docker info -f '{{.DockerRootDir}}') ($(df -h --output=avail "$(docker info -f '{{.DockerRootDir}}')" 2>/dev/null | tail -1 || echo '?') free)"
echo

START=$(date +%s)
# BuildKit if the buildx plugin is there (--progress=plain: full log, like the Slurm .out);
# otherwise the classic builder (gib087 has no buildx, Dec 2026; deprecated but needs no install).
if docker buildx version >/dev/null 2>&1; then
    BUILD=(env DOCKER_BUILDKIT=1 docker build --progress=plain)
else
    echo "no docker buildx: using the classic builder"
    BUILD=(env DOCKER_BUILDKIT=0 docker build)
fi
"${BUILD[@]}" \
    -f container/docker/Dockerfile \
    --build-arg REPO_COMMIT="$REPO_COMMIT" --build-arg DAAAM_COMMIT="$DAAAM_COMMIT" \
    --label repo_commit="$REPO_COMMIT" --label daaam_commit="$DAAAM_COMMIT" \
    -t "$TAG" .
docker tag "$TAG" daaam:latest   # daaam:latest = the newest build, like daaam.sif on Marvin
echo "build took $(( ($(date +%s) - START) / 60 )) min"
IMG=$TAG

# --- Check: GPU visible, then the def's %test ---
echo
img_exec --gpu -- nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
img_exec --gpu -- bash /opt/daaam_test.sh

# --- Keep the record of what is inside next to the image (as build.sbatch does) ---
img_exec -- cat /opt/build_info.txt  > "$WS/images/$NAME.build_info.txt"
img_exec -- cat /opt/repos.lock.yaml > "$WS/images/$NAME.repos.lock.yaml"
img_exec -- cat /opt/pip-freeze.txt  > "$WS/images/$NAME.pip-freeze.txt"
{
    echo "tag:        $TAG"
    echo "image id:   $(image_id)"
    echo "base:       osrf/ros:jazzy-desktop $(docker image inspect -f '{{index .RepoDigests 0}}' osrf/ros:jazzy-desktop 2>/dev/null || echo '?')"
    echo "built on:   $(hostname -s), $(date -u +%Y-%m-%dT%H:%M:%SZ)"
    echo "size:       $(docker image inspect -f '{{.Size}}' "$TAG" | awk '{printf "%.1f GB", $1/1e9}')"
} | tee "$WS/images/$NAME.docker_info.txt"
echo
echo "DONE: $TAG, $(date)"
