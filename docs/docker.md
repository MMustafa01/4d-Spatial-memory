# Running DAAAM with Docker (gib087 or any NVIDIA PC)

How to build, run and evaluate the DAAAM pipeline on a single PC with Docker. This is the same pipeline as the Marvin runner, [apptainer.md](apptainer.md), started without Slurm.

## Which runner when

| | Apptainer ([apptainer.md](apptainer.md)) | Docker (this file) |
|---|---|---|
| Machine | Marvin, `mlgpu` (A40 48 GB) | gib087 (RTX 5000 Ada 32 GB) or any PC with Docker + NVIDIA |
| Image | `container/daaam.def` → `$WS/images/daaam.sif` | the same def, via `container/docker/Dockerfile` |
| Jobs | `slurm/*.sbatch`, submitted with `sbatch` | `scripts/docker/*.sh`, started with `scripts/docker/bg.sh` |
| Use when | Marvin is up and the queue moves | Marvin is down or the queue is full |

Both runners use the same in-image scripts, the same run-folder layout and the same provenance.

**Don't mix timings across machines.** Per-frame times, frames processed and lag depend on the GPU and CPU (DAAAM's tracking is CPU-bound). Compare runs only within one machine. Every Docker run writes `provenance/machine.txt`, and `scripts/run_summary.py` prints the machine of each run.

## Prerequisites
- Docker with the NVIDIA container toolkit. Check that `docker run --rm --gpus all ubuntu nvidia-smi` shows the GPU.
- Your user in the `docker` group. No sudo is needed for anything below. The `buildx` plugin is optional: without it, `build_image.sh` falls back to the classic builder (gib087 has no buildx).
- A GPU with at least 24 GB and an NVIDIA driver that supports CUDA 12.8 (gib087: driver 620.73).
- Disk: about 45 GB for the image (Docker's storage, `/var/lib/docker` on gib087). The workspace needs data + depth + bags: about 10 GB per 4-minute split before bags, and 30–60 GB per whole sequence. Keep the workspace off `/tmp`, which can be cleared at reboot.
- gib087 only: you need the CS VPN, and you log in with `ssh gib087`.

## How the Docker runner maps to Marvin
| Marvin | Docker |
|---|---|
| `$WS` (hpc-workspace) | `$WS`, default `~/daaam_ws`, with the same layout (`images/ checkpoints/ cache/ data/coda/ runs/ src/ envs/ secrets/`) |
| `apptainer exec --nv --bind $WS daaam.sif` | `img_exec --gpu` in `scripts/docker/common.sh`: `docker run --gpus all`, `$WS` and the repo mounted at the same paths, run as your user, host network, 16 GB `/dev/shm` |
| `sbatch job.sbatch` + `logs/<job>-<id>.out` | `scripts/docker/bg.sh scripts/docker/<job>.sh` (detached tmux session + `logs/<job>-<time>.log`) |
| Slurm job id | `<host>-<yyyymmddHHMMSS>` (`JOB_ID`) |
| `daaam.sif` symlink | image tag `daaam:latest` (plus `daaam:<daaam7>-<repo7>`) |

`bg.sh` usage:
- `tail -f logs/<name>.log`: follow a job's output;
- `tmux attach -t <name>`: watch it live (detach with Ctrl-b d);
- `tmux ls`: list running jobs.

A job keeps running if the SSH connection or the VPN drops.

## One-time setup
```bash
ssh -A gib087                     # -A: GitHub access through your laptop's SSH agent, for the clone only
git clone --recurse-submodules -b <branch> git@github.com:MMustafa01/4d-Spatial-memory.git ~/dev/4d-Spatial-memory
cd ~/dev/4d-Spatial-memory
```
Run every command below from the repo root. The jobs refuse to run from a checkout with uncommitted changes, just as on Marvin.

## 1. Build the image (~1–2 h; downloads ~12–15 GB)
```bash
scripts/docker/bg.sh scripts/docker/build_image.sh
```
- `container/docker/Dockerfile` starts from `osrf/ros:jazzy-desktop` and runs the def's own `%post`. `container/docker/def_section.sh` extracts it, so the def stays the single recipe for both runners.
- The container sources the def's `%environment`. At the end, the build runs the def's `%test` and `nvidia-smi` inside the image.
- The records go to `$WS/images/daaam-<daaam7>-<repo7>.{build_info.txt,repos.lock.yaml,pip-freeze.txt,docker_info.txt}`.
- The result has the same pinned inputs as the Marvin image, but it is not byte-identical: the base image and apt packages are fetched on the day of the build. `docker_info.txt` records the base image digest.

## 2. TensorRT engines (~30 min; downloads FastSAM-x.pt, ~140 MB)
```bash
scripts/docker/export_engines.sh
```
Engines are tied to the GPU type and TensorRT version. Never copy them from Marvin: rebuild them on each machine.

## 2b. Models (no GPU; first time ~15 GB)
```bash
scripts/docker/bg.sh scripts/docker/download_models.sh
```
DAM-3B, OpenCLIP ViT-L-14, PE-Core-L14-336 and sentence-t5-xl (eval) into `$WS/cache`, so runs don't download on GPU time. `build_bag.sh` calls it too (skipped once downloaded).

## Steps 3–6 in one go
Once the image, engines and models exist, `pipeline.sh` runs data, depth, bag and run for one sequence or split, in order, and stops at the first failure. A rerun continues where it stopped (finished downloads, depth maps and the bag are kept).
```bash
QUEUE_FIX=1 scripts/docker/bg.sh scripts/docker/pipeline.sh 3 9400-11799   # split
QUEUE_FIX=1 scripts/docker/bg.sh scripts/docker/pipeline.sh 4 all          # whole sequence
```
`WAIT_FOR=<tmux session>` makes it wait for a download already running. The single steps follow.

**If this machine cannot reach TACC** (it refused gib087 from 17 Dec 2026, probably after 32 parallel connections; keep `WORKERS` ≤ 8 and run one download at a time), relay the data through another machine, e.g. the laptop, and skip the download step here:
```bash
# on the laptop: download what gib087 lacks, rsync it over, check completeness
LOCAL=/media/$USER/SSD256/coda scripts/coda_relay.sh 3 9400-11799
# on gib087
SKIP_DOWNLOAD=1 QUEUE_FIX=1 scripts/docker/bg.sh scripts/docker/pipeline.sh 3 9400-11799
```

## 3. Data: CODa (downloads from the TACC server)
```bash
SEQ=3 FRAMES=9400-11799 scripts/docker/coda_extract.sh list                          # size only
SEQ=3 FRAMES=9400-11799 scripts/docker/bg.sh scripts/docker/coda_extract.sh extract  # download
```
| Split | Settings | Size (estimate) |
|---|---|---|
| seq 3 split | `SEQ=3 FRAMES=9400-11799` | 9.6 GB |
| seq 6 split | `SEQ=6 FRAMES=4164-9392` | ~19 GB |
| seq 4, whole | `SEQ=4 FRAMES=all` | ~61 GB |
| seq 0, whole | `SEQ=0 FRAMES=all` | ~30 GB |

- A split goes to `$WS/data/coda/segments/seq<N>_<A>_<B>/`, which is its `CODA_ROOT`.
- With `FRAMES=all`, the job prints the `CODA_ROOT` (under `$WS/data/coda/seq<N>_raw/`).
- The TACC server is slow at times. A failed download is retried (`MAX_TRIES`, default 20) and continues where it stopped.

## 4. Depth with FoundationStereo (GPU; about 2.6 s per frame on an A40, not yet timed here)
```bash
CODA_ROOT=$WS/data/coda/segments/seq3_9400_11799 scripts/docker/bg.sh scripts/docker/depth.sh 3
```
- The first run clones FoundationStereo (pinned commit), makes a small venv with open3d + trimesh, and fetches the weights from Google Drive with gdown. If Google blocks the download, fetch the `11-33-40` folder by hand into `$WS/checkpoints/foundationstereo/`.
- A rerun continues where the last one stopped.
- `INFO_seq<N>.txt` is written only when every frame has depth.

## 5. Bag and model downloads (no GPU; first time ~10 GB of models)
```bash
CODA_ROOT=$WS/data/coda/segments/seq3_9400_11799 \
BAG_DIR=$WS/data/coda/bags/coda_3_seg9400-11799_with_depth \
    scripts/docker/bg.sh scripts/docker/build_bag.sh 3
```

## 6. Run
```bash
RUN_TAG=_seg9400-11799 QUEUE_FIX=1 \
CODA_ROOT=$WS/data/coda/segments/seq3_9400_11799 \
BAG_DIR=$WS/data/coda/bags/coda_3_seg9400-11799_with_depth \
    scripts/docker/bg.sh scripts/docker/run.sh 3
```
- The knobs are the same as on Marvin: `PLAY_RATE` (default 1; splits run at 1×), `PLAY_FRAMES` (below), `QUEUE_FIX` (use 1), `RUN_TAG`, and `RECORD_OUTPUTS` (keep it at 0).
- The run folder is `$WS/runs/<date>_seq<N><tag>_q100_<host>-<time>/`, with the same layout as on Marvin (see [apptainer.md](apptainer.md#6-run)), plus `provenance/machine.txt`.
- Stop a run: `tmux kill-session -t <name>`, or `docker stop daaam-run-<id>`.

### Some frames of a whole sequence
```bash
PLAY_FRAMES=9400-11799 QUEUE_FIX=1 CODA_ROOT=<whole sequence> scripts/docker/bg.sh scripts/docker/run.sh 3
```
Plays CODa frames 9400 to 11799 (both included) of the whole-sequence bag; no split folder or split bag is needed. Times stay the original ones, so the question files of the splits still fit. The run folder gets `_frames9400-11799` in its name and the range in `provenance/play_range.json`. The run stops at the start if the bag's frame numbers don't match CODa's timestamps.

### EGG
```bash
scripts/docker/bg.sh scripts/docker/download_egg.sh            # 36 GB, once
scripts/docker/bg.sh scripts/docker/build_egg_bag.sh           # ~33 GB, once, no GPU
scripts/docker/bg.sh scripts/docker/egg_overview.sh            # video, paths, events, for choosing PLAY_FRAMES; no GPU
DATASET=egg QUEUE_FIX=1 scripts/docker/bg.sh scripts/docker/run.sh
```
- Settings: [launch/egg_daaam_hydra.launch.yaml](../launch/egg_daaam_hydra.launch.yaml), a copy of DAAAM's indoor (HM3D) launch file without the viewers. Changed values are marked `EGG:`.
- `PLAY_FRAMES=A-B` works too. Frame N is data row N of `time_map.csv` in the bag folder, counted from 0; that file also gives the recording and the real time of each frame.
- The run folder is `$WS/runs/<date>_egg<tag>_q100_<host>-<time>/`.

## 7. Evaluate
```bash
python3 scripts/run_summary.py $WS/runs/<run folder> [<another run> ...]
```
The run job prints the same summary at its end.

OC-NaVQA question answering with a local LLM (free; setup and explanations in [local_llm.md](local_llm.md)):
```bash
LLM=nvfp4-qad QUESTIONS=analysis/results/seq3_segment/segment_questions.json SEEDS=0,1,2 \
    scripts/docker/bg.sh scripts/docker/navqa_eval.sh $WS/runs/<run folder>
```
The same with `gpt-5.6-luna` (**paid**: OpenAI API, about $0.05 for the seq 3 split with 3 seeds):
```bash
QUESTIONS=analysis/results/seq3_segment/segment_questions.json SEEDS=0,1,2 \
    scripts/docker/bg.sh scripts/docker/navqa_eval.sh $WS/runs/<run folder>
```
- The key lives in `$WS/secrets/openai.env` (`OPENAI_API_KEY=...`). The script refuses to run unless the file is mode 600.
- The key is read inside the container, so it never shows up in `docker inspect`, `ps` or the log.
- On a shared PC, think about whether the key should be stored there at all. Anyone with root or `docker` group access can read your files.

## Shared PC etiquette (gib087)
- Before long GPU jobs, check that the PC's owner is fine with them. For gib087 this was confirmed on 17 Dec 2026.
- The GPU jobs refuse to start if another `daaam-*` container is running, or if other processes hold more than 2 GB of GPU memory. Only override that (`FORCE=1`) when you know it is fine.
- `ROS_DOMAIN_ID` is random per job, and DDS discovery stays on localhost, so your ROS topics don't mix with other users' ROS.
- Clean up big intermediate files (old bags, unused images: `docker image ls`, `docker image rm`) once you no longer need them.
