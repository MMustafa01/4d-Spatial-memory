# Shared settings for the Docker runner (scripts/docker/*.sh); sourced, not run.
# The Docker scripts do what the slurm/*.sbatch jobs do on Marvin, with the same in-image
# scripts, run-folder layout and provenance. See docs/docker.md.
#
#   WS      workspace root, same layout as Marvin's $WS (images/, checkpoints/, cache/,
#           data/coda/, runs/, src/, envs/, secrets/). Default: ~/daaam_ws.
#   IMG     Docker image (default daaam:latest, set by build_image.sh).
#   FORCE=1 skip the shared-PC GPU check.

REPO_DIR=$(git -C "$(dirname "${BASH_SOURCE[0]}")" rev-parse --show-toplevel)
WS=${WS:-$HOME/daaam_ws}
IMG=${IMG:-daaam:latest}
CK=$WS/checkpoints
mkdir -p "$WS"/{images,checkpoints,cache,data/coda,runs,home}
# Model caches in the workspace (several GB), as in the sbatch jobs.
export HF_HOME=$WS/cache/huggingface TORCH_HOME=$WS/cache/torch XDG_CACHE_HOME=$WS/cache
export YOLO_CONFIG_DIR=$WS/cache/ultralytics

# Job id stand-in for Slurm's: names run folders and picks the DDS domain.
JOB_ID=${JOB_ID:-$(hostname -s)-$(date +%Y%m%d%H%M%S)}

# img_exec [--gpu] [--name NAME] [docker run options...] -- command...
# Docker counterpart of `apptainer exec [--nv] --bind $WS IMG command`:
#   - runs as the calling user (files stay ours; Apptainer does the same);
#   - $WS mounted at the same path, so every path works inside and outside; the repo
#     read-only at its own path (Apptainer reaches it through the default $HOME bind);
#   - host network (ROS 2 DDS; discovery stays on localhost, see the def's %environment);
#   - 16 GB /dev/shm (Docker's default 64 MB breaks DDS shared memory and torch);
#   - the caller's HF/torch/ROS variables passed through.
img_exec() {
    local opts=() gpu=0 name=
    while [ $# -gt 0 ] && [ "$1" != "--" ]; do
        case "$1" in
            --gpu)  gpu=1; shift ;;
            --name) name=$2; shift 2 ;;
            *)      opts+=("$1"); shift ;;
        esac
    done
    [ "${1:-}" = "--" ] && shift
    [ "$gpu" = 1 ] && opts+=(--gpus all)
    [ -n "$name" ] && opts+=(--name "$name")
    local envs=()
    for v in HF_HOME TORCH_HOME XDG_CACHE_HOME YOLO_CONFIG_DIR ROS_DOMAIN_ID ROS_LOG_DIR \
             RUN_DIR BAG_DIR CODA_ROOT SEQ DATASET PLAY_RATE PLAY_FRAMES RECORD_OUTPUTS BAG_ONLY LOCAL_BAG_COPY \
             XFORMERS_DISABLED; do
        [ -n "${!v+x}" ] && envs+=(-e "$v")
    done
    docker run --rm --init --network host --shm-size 16g \
        --user "$(id -u):$(id -g)" -e USER="$USER" -e LOGNAME="$USER" -e HOME="$WS/home" \
        -v "$WS:$WS" -v "$REPO_DIR:$REPO_DIR:ro" -w "$WS" "${envs[@]}" "${opts[@]}" "$IMG" "$@"
}

# Shared PC: refuse to start a GPU job if another of ours is running or someone else
# holds GPU memory (more than 2 GB). FORCE=1 skips the check.
gpu_guard() {
    [ "${FORCE:-0}" = 1 ] && return 0
    local running
    running=$(docker ps --filter "name=^daaam-" --format '{{.Names}}')
    [ -z "$running" ] || { echo "ERROR: a DAAAM container is already running: $running"; exit 1; }
    local used
    used=$(nvidia-smi --query-compute-apps=used_memory --format=csv,noheader,nounits | awk '{s+=$1} END {print s+0}')
    if [ "$used" -gt 2048 ]; then
        echo "ERROR: other processes hold ${used} MiB of GPU memory (shared PC):"
        nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader
        echo "Wait, or FORCE=1 if you know it is fine."; exit 1
    fi
}

# Refuse to run from a checkout that doesn't match a commit (as the sbatch jobs do).
require_clean_repo() {
    if [ -n "$(git -C "$REPO_DIR" status --porcelain)" ]; then
        echo "ERROR: uncommitted changes in $REPO_DIR (commit and push on the laptop, then git pull):"
        git -C "$REPO_DIR" status --short; exit 1
    fi
}

image_id() { docker image inspect -f '{{.Id}}' "$IMG"; }

# Machine record for provenance: timings from different machines are never pooled.
machine_info() {
    echo "host:     $(hostname -s)"
    echo "runner:   docker"
    echo "gpu:      $(nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader)"
    echo "cpu:      $(lscpu | sed -n 's/^Model name:\s*//p') ($(nproc) threads)"
    echo "ram:      $(free -g | awk '/^Mem:/ {print $2}') GB"
    echo "image:    $IMG $(image_id)"
}
