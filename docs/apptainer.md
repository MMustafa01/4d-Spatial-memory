# Running DAAAM with Apptainer on Marvin

How to build, run and evaluate the DAAAM pipeline on the Marvin cluster (Uni Bonn HPC) with Apptainer and Slurm. The other runner is [docker.md](docker.md), and the Marvin commands are collected in [marvin_cheatsheet.md](marvin_cheatsheet.md).

## Which runner when

| | Apptainer (this file) | Docker ([docker.md](docker.md)) |
|---|---|---|
| Machine | Marvin, `mlgpu` (A40 48 GB) | gib087 (RTX 5000 Ada 32 GB) or any PC with Docker + NVIDIA |
| Image | `container/daaam.def` → `$WS/images/daaam.sif` | the same def, via `container/docker/Dockerfile` |
| Jobs | `slurm/*.sbatch`, submitted with `sbatch` | `scripts/docker/*.sh`, started with `scripts/docker/bg.sh` |
| Use when | Marvin is up and the queue moves | Marvin is down or the queue is full |

Both runners use the same in-image scripts, the same run-folder layout and the same provenance.

**Don't mix timings across machines.** Per-frame times, frames processed and lag depend on the GPU and CPU (DAAAM's tracking is CPU-bound). Compare runs only within one machine. `scripts/run_summary.py` prints the machine of each run.

## One-time setup
1. Workspace (scratch space for data; it expires, see the cheatsheet): `ws_allocate daaam 90`. Then add `export WS=$(ws_find daaam)` to `~/.bashrc`.
2. Repo: `git clone --recurse-submodules git@github.com:MMustafa01/4d-Spatial-memory.git ~/dev/4d-Spatial-memory`. The `DAAAM` submodule is our fork, pinned to the commit the image is built from.
3. `mkdir -p logs` in the repo. Slurm writes each job's output to `logs/<job name>-<job id>.out`.

Submit every job **from the repo root** on the login node. Jobs refuse to run from a checkout with uncommitted changes. Commit and push on the laptop, then `git pull` on Marvin.

## 1. Build the image (~20 min, CPU job)
```bash
sbatch slurm/build.sbatch
```
- This writes `$WS/images/daaam-<daaam7>-<repo7>.sif` and points `daaam.sif` at it. Next to the image it keeps `build_info.txt`, `repos.lock.yaml` and `pip-freeze.txt`.
- The def pins everything: the DAAAM submodule, `container/repos.lock.yaml` (16 ROS repos) and `container/pip.lock.txt`. The upstream fixes are documented inside the def.
- `%test` runs at the end of the build.
- Old images are never removed automatically. Delete them by hand once a new one has proven itself (files on Lustre take about 2.5× their size on disk).

## 2. TensorRT engines (~30 min, GPU job)
```bash
sbatch slurm/export_engines.sbatch
```
- This downloads FastSAM-x.pt and builds `checkpoints/fastsam/FastSAM-x-640x480.engine` and `checkpoints/reid_weights/clip_general.engine`.
- An engine only works on the GPU type and TensorRT version it was built with (A40, tensorrt-cu12 10.13.3.9). `ENGINES_INFO.txt` records both.

## 3. Data: CODa images, poses, calibration (CPU job)
`scripts/coda_remote_extract.py` fetches only the files needed from the sequence zip on the TACC server, using HTTP range requests.
```bash
SEQ=3 FRAMES=9400-11799 sbatch --time=00:10:00 slurm/coda_segment_extract.sbatch list      # size only
SEQ=3 FRAMES=9400-11799 sbatch slurm/coda_segment_extract.sbatch extract                   # download
```
- Dev splits:

  | Split | Command settings |
  |---|---|
  | seq 3 split | `SEQ=3 FRAMES=9400-11799` |
  | seq 6 split | `SEQ=6 FRAMES=4164-9392` |
  | seq 4, whole | `SEQ=4 FRAMES=all` |
  | seq 0, whole | `SEQ=0 FRAMES=all` |

- A split goes to `$WS/data/coda/segments/seq<N>_<A>_<B>/`: renumbered from 0, with the original timestamps. That folder is the `CODA_ROOT` for the next steps.
- Whole sequences as JPEG, in the small zips (5–15 GB each): `sbatch slurm/coda_zip_download.sbatch 3 6 4 16 21 22`. They land in `$WS/data/coda/zips_small/`; a stopped download continues where it was.
- With `FRAMES=all`, the `CODA_ROOT` is the folder holding `2d_rect/` under `$WS/data/coda/seq<N>_raw/`.
- The job requeues itself before its time limit (at most `MAX_REQUEUE=4` times) and continues where it stopped.

## 4. Depth with FoundationStereo (GPU job, ~2.6 s per frame on an A40)
```bash
CODA_ROOT=$WS/data/coda/segments/seq3_9400_11799 sbatch --time=02:00:00 slurm/depth_foundationstereo.sbatch 3
```
- Output goes to `<CODA_ROOT>/3d_raw_estimated/cam0/<seq>/`. `INFO_seq<N>.txt` there marks the depth as complete.
- A resubmitted job continues where the last one stopped.
- Don't use CODa's own `3d_raw` depth: it is in a different frame.

## 5. Bag and model downloads (CPU job)
```bash
export CODA_ROOT=$WS/data/coda/segments/seq3_9400_11799
export BAG_DIR=$WS/data/coda/bags/coda_3_seg9400-11799_with_depth
BAG=$(sbatch --parsable slurm/build_bag.sbatch 3)
```
The bag doesn't depend on the GPU: build it once per split and reuse it.

## 6. Run
```bash
RUN_TAG=_seg9400-11799 QUEUE_FIX=1 sbatch --time=01:00:00 --dependency=afterok:$BAG slurm/reference_run.sbatch 3
```
| Knob | Default | Meaning |
|---|---|---|
| `PLAY_RATE` | 1 | Bag playback rate. Splits are run at 1× (real time). |
| `QUEUE_FIX` | 0 | 1 = DAAAM input queues 100, Hydra 200 (`overrides/`, as DAAAM RUNNING.md describes). Use 1. |
| `RUN_TAG` | empty | Part of the run folder name, e.g. `_seg9400-11799`. |
| `RECORD_OUTPUTS` | 0 | 1 records the output topics. It can reach hundreds of GB; keep it at 0. |
| `CODA_ROOT`, `BAG_DIR` | seq 0 | The split's data folder and bag. |

Run folder: `$WS/runs/<date>_seq<N><tag>_q100_<jobid>/`

| Path | Content |
|---|---|
| `output/coda/out_*/` | `dsg.json` (scene graph with descriptions), `corrections.yaml`, `background_objects.yaml`, `pipeline_config.yaml`, `performance_statistics.csv` |
| `output/label_lag.csv` | DAAAM's lag behind the camera, per label image |
| `hydra/` | Hydra's own output and timing CSVs |
| `gpu.csv` | GPU utilisation and memory, once per second |
| `logs/` | launch, play and dataloader logs |
| `provenance/` | commits, image build info, engines, depth info, a config snapshot with the overrides applied |

## 7. Evaluate
Key numbers, for one run or several side by side (runs on the login node; it only reads files):
```bash
python3 scripts/run_summary.py $WS/runs/<run A> $WS/runs/<run B>
```
It prints:
- frames handled by DAAAM and by Hydra (as a share of the input frames);
- label lag (mean, p95, max);
- per-stage time (mean, p95);
- GPU utilisation and peak memory;
- objects + background objects in `dsg.json`;
- the machine the run used.

OC-NaVQA question answering with a local LLM (free, not tested on Marvin yet; setup and explanations in [local_llm.md](local_llm.md)):
```bash
LLM=fp8 QUESTIONS=analysis/results/seq3_segment/segment_questions.json SEEDS=0,1,2 \
    sbatch slurm/navqa_eval.sbatch $WS/runs/<run folder>
```
The same with `gpt-5.6-luna` (**paid**: it calls the OpenAI API, about $0.05 for the seq 3 split with 3 seeds):
```bash
QUESTIONS=analysis/results/seq3_segment/segment_questions.json SEEDS=0,1,2 \
    sbatch slurm/navqa_eval.sbatch $WS/runs/<run folder>
```
- The key is read from `$WS/secrets/openai.env` (`OPENAI_API_KEY=...`, mode 600). It is never printed.
- Results go to `<run>/eval_<model>/oc_navqa_<split>/` (local LLM: `eval_<model>_<effort>/`).
- Without `LLM=`, the model is `gpt-5.6-luna`, because DAAAM's `gpt-5-mini` was shut down on 11 Dec 2026.
- The split question files are `analysis/results/{seq3_segment,seq6_segment,seq4_full}/segment_questions.json`. Leave `QUESTIONS` empty to use DAAAM's full question set.
