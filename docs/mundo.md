# Mundo: the office proxy world on gib087

[Mundo](https://github.com/Luo-Yihang/Mundo) (arXiv 2611.37932) turns photos of a place into a **proxy world**: every object is a box with a category, a pose and physical properties, stored as a scene program (`scene.json`). MuJoCo simulates it, and a video model renders the result in the look of the photos.

This setup covers the first two parts on gib087, on the CPU (finer shapes: GPU, see below):
- **Physics:** MuJoCo.
- **Proxy video:** flat colours, one colour per category.

The photoreal video model doesn't fit on gib087's 32 GB GPU (it needs ~40 GB + ~51 GB); it is planned for a Marvin A100.

Mundo is the submodule `Mundo/` (our fork, unmodified). Its office example ships as a ready-made proxy world: `Mundo/examples/assets/office/world`, built by the authors from 48 photos of ScanNet++ scene `09bced689e`.

## Commands
From the repo root on gib087 (CS VPN on). Each command takes seconds, except the first build (~5 min).

| Command | What it does | Output |
|---|---|---|
| `scripts/docker/mundo.sh build` | Builds the image `mundo-lite` (~2.7 GB): Python 3.11, Mesa 26, ffmpeg, MuJoCo, viser, no torch | image |
| `scripts/docker/mundo.sh preview` | Mundo's own `preview` along the shipped camera path | `$WS/runs/mundo/office/proxy.mp4` (124 frames, 640×480, 5.2 s) |
| `scripts/docker/mundo.sh selftest` | Viewer checks without a browser: settle, push the monitor, record a clip, reset | `PASSED`/`FAILED`, a clip in `clips/selftest/` |
| `scripts/docker/bg.sh scripts/docker/mundo.sh viewer` | The browser viewer, in a tmux session | `http://127.0.0.1:8080` on gib087 |

`WORLD=<folder>` picks another proxy world, `OUT=<folder>` another output folder, `PORT=` another port.

**Why Mesa and micromamba:**
- **Mesa** draws the proxy frames on the CPU. Mundo's video model was trained on frames drawn exactly this way.
- **micromamba** is a small conda that installs Mesa ≥ 26 inside the image. Nothing is installed on gib087 itself.

## Finer shapes (GPU, Claude)
Mundo's Shapes step (`Mundo/examples/interact/simulation.py`, `model_shapes`) replaces an object's box with 1–14 boxes, cylinders and cones:
1. SAM 3 outlines the object in the photos.
2. Claude writes the parts.
3. A tool fits them to the outlines.
4. Claude corrects them once against the photos.

`scripts/mundo/shapes.py` calls it; Mundo itself is unchanged.

| Command | What it does |
|---|---|
| `scripts/docker/mundo.sh build-gpu` | Image `mundo-gpu`: `mundo-lite` + torch 2.11 (CUDA 12.8), transformers, Claude Code CLI |
| `scripts/docker/mundo.sh sam3` | Downloads SAM 3 to `$WS/weights/sam3` (gated; uses `$WS/secrets/hf.env`) |
| `scripts/docker/bg.sh scripts/docker/mundo.sh shapes` | Runs Shapes for `$SHAPE_OBJECTS` (default: `monitor_central`, `desk_left`, `chair_left`, `bin_red`) with `$WS/secrets/claude.env`. Output: `$WS/runs/mundo/shapes/<time>/refined.json`, `agent_calls.json` (time and tokens per call) and `agent/` (every prompt, picture and answer) |
| `REFINED=<run>/refined.json scripts/docker/mundo.sh viewer` | The viewer with those shapes (`selftest` takes `REFINED` too) |

It uses the Claude quota of the token in `claude.env`: a few calls with pictures per object.

## Re-creating the office from its photos (GPU, Claude)
Mundo's reconstruction (stage (a) of the paper) builds a new `scene.json` from the 48 photos in `Mundo/examples/assets/office/world/images`:
1. Pi3X estimates cameras and depth, or the shipped `views.npz` supplies them.
2. Boxer proposes 3D boxes and SAM 3 outlines.
3. Claude plans the categories, then composes and refines the scene.

`scripts/mundo/recreate.py` runs Mundo's own stages and keeps the working folder `run/`, which Mundo removes on success. It holds the agent's prompts and answers, the proposals and the stage times.

| Command | What it does |
|---|---|
| `scripts/docker/mundo.sh boxer` | Boxer code (pinned 3fd6a70) in `$WS/third_party/boxer` and its weights (1.2 GB) in its `ckpts/` |
| `scripts/docker/mundo.sh pi3x` | Pi3 code (pinned a65e87e) and Pi3X weights (5.4 GB, **CC BY-NC 4.0: non-commercial only**) |
| `scripts/docker/bg.sh scripts/docker/mundo.sh recreate` | With the shipped cameras and depth. Output: `$WS/runs/mundo/recreate/<time>-with-cameras/world` |
| `CAMERAS=0 scripts/docker/bg.sh scripts/docker/mundo.sh recreate` | From the photos alone (Pi3X). Output: `...-photos-only/world` |
| `LOOP=paper CAMERAS=0 scripts/docker/bg.sh scripts/docker/mundo.sh recreate` | As above, with the paper's edit/review loop (rounds until the reviewer accepts, a round changes nothing, or 64 tool calls; Mundo's code default is 1 round). Output: `...-photos-only-paperloop/world` |
| `WORLD=<run>/world OUT=<run> scripts/docker/mundo.sh viewer` | The new world in the viewer. `FREE` in `world_viewer.py` names objects of the shipped world; a re-created world may name them differently |

The settings file for each run is written to `<run>/mundo_config.json` with this machine's paths. Mundo's own `configs/mundo.json` stays unchanged.

## A room of the EGG dataset (GPU, Claude)
[EGG](https://huggingface.co/datasets/phuoc101/EGG-Dataset) is a robot's RGB-D recording of a coffee room and an office with measured camera positions, so Pi3X isn't needed. `scripts/mundo/egg_kitchen.txt` lists 48 frames of recording 2 without the person; Mundo takes at most 48 views.

| Command | What it does |
|---|---|
| `scripts/docker/mundo.sh egg` | Images, cameras and depth of those frames in `$WS/data/mundo/egg_kitchen` (`FRAMES=<list>` for others) |
| `WORLD=$WS/data/mundo/egg_kitchen RUN_TAG=-egg_kitchen scripts/docker/bg.sh scripts/docker/mundo.sh recreate` | The world in `$WS/runs/mundo/recreate/<time>-with-cameras-egg_kitchen/world` |
| `WORLD=<run>/world OUT=<run> VIEWS="0 3 6 9" HFOV=60 scripts/docker/mundo.sh preview` | Proxy video along the robot's own way into the kitchen, sped up to 5.2 s |
| `... VIEWS="0 3 6 9 32 33 34 36 38" CHUNKS=2 HFOV=60 ... preview` | The same, then a turn to the big table (8.9 s) |

`RUN=<run> scripts/docker/mundo.sh finish` makes the world of a `LOOP=paper` run that stopped with "ended the editing session without inspecting the scene" (tool calls used up).

`PROMPT="..."` with `recreate` passes a request to the agent, e.g. to give the kettles their own boxes.

## Realistic video of a world (Marvin, 4 A40s)
Mundo's renderer turns the proxy video into a realistic one with the video model MiniMax-H3. **Its [licence](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/LICENSE) excludes the EU, UK, South Korea and US; read it before running this or sharing a video.**

The jobs don't touch the checkout, so other jobs can keep using it. On Marvin, from the checkout:
```
git fetch; C=$(git rev-parse origin/<branch>)
B=$(git show $C:slurm/mundo_build.sbatch   | REPO_COMMIT=$C sbatch --parsable)
W=$(git show $C:slurm/mundo_weights.sbatch | REPO_COMMIT=$C sbatch --parsable --dependency=afterok:$B)
git show $C:slurm/mundo_render.sbatch      | REPO_COMMIT=$C sbatch --dependency=afterok:$W
```

| Job | What it does |
|---|---|
| `mundo_build` (CPU) | Builds `container/mundo.def`, fetches Mundo's code, tests both with a proxy video |
| `mundo_weights` (CPU) | Downloads the models (~144 GB), merges Mundo's LoRA and cuts the video model into 4 pieces (~66 GB) |
| `mundo_render` (4 A40s) | Mundo's office example as a test, then `SCENE` (a folder with `world/` and `trajectory.json`). Output: `$WS/runs/mundo/render/<date>_<job>/<scene>/video.mp4` |

`scripts/mundo/render.py` is Mundo's `render` command with the text encoder (51.5 GB) spread over two A40s.

## Physical interaction from an instruction (GPU, Claude)

Stage (b) of the paper, without the video model: Claude reads the instruction and writes the actions (which objects
move, their mass, friction and restitution, start velocities, and the fixtures they may touch); Mundo upgrades
exactly those objects and fixtures to finer shapes and runs MuJoCo; Claude checks the result and revises it (up to 3
executions). Runs Mundo's `examples/interact/simulation.run` through `scripts/mundo/interact.py`.

| Command | What it does |
|---|---|
| `WORLD=<world> INSTRUCTION="..." scripts/docker/bg.sh scripts/docker/mundo.sh interact` | Output in `$WS/runs/mundo/interact/<time>`: `proxy.mp4`, `interaction.json`, `refined.json`, `free.txt`, `agent/` |
| `REFINED=<run>/refined.json FREE=<run>/free.txt WORLD=<world> OUT=<run> scripts/docker/mundo.sh viewer` | Viewer with Claude's shapes and its mass, friction and restitution for the objects it set free |

If Claude cannot make the instruction work in 3 executions, Mundo refuses the result; the last execution is written
anyway and `interaction.json` lists its problems.

## Open the viewer from the laptop
1. Start it on gib087: `scripts/docker/bg.sh scripts/docker/mundo.sh viewer`.
2. On the laptop: `ssh -N -L 8080:localhost:8080 gib087`, then open `http://localhost:8080`.

The tunnel forwards the laptop's port 8080 to gib087's own 127.0.0.1:8080. The viewer listens only there, so other users of the shared PC can't open it. `ssh -X` isn't needed.

## Controls
- **Click** the central monitor or a bin to push it where you clicked, along your line of sight.
- **Push (N·s):** the size of the impulse. For the 4.2 kg monitor, 6 N·s gives a start speed of ~1.4 m/s.
- **Gravity (m/s²):** 9.81 is Earth, 1.62 the Moon, 0 none.
- **Pause** and **Reset**: Reset puts everything back where it started.
- **Record 5 s clip:** keeps the next 124 frames from your current camera; push something right after clicking it. It writes `$WS/runs/mundo/office/clips/<time>/`:
  - `proxy.mp4`: the proxy video
  - `motion.npz`: poses of the free objects per frame, plus the camera
  - `spec.json`: masses, friction, gravity

## Limits
- **Objects are boxes.** The monitor tips like a solid 19 × 59 × 47 cm block, not a thin screen on a stand.
- **Mass and friction are estimates, as in the paper**, where the AI agent picks them from what an object is:
  - monitor: 4.2 kg, friction 0.75 (paper, Fig. 2)
  - bins: Mundo's guide values for a hollow plastic bin on carpet; their 1 kg mass is a guess
- **Only the central monitor and the two bins move; the rest is fixed.** Push the monitor into a chair and the chair doesn't move. This is a choice, not a limit of Mundo, but freeing the chairs doesn't work yet: the desks are solid boxes and the chairs' boxes sit 26–39 cm inside them.
- **The window-side monitor is fixed** because nothing is modelled under it; set free, it would fall.
