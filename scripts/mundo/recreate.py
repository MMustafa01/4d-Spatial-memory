"""Mundo's reconstruction (stage (a) of the paper) with its working folder kept.

  python scripts/mundo/recreate.py --images <folder of photos> --config <settings json> --out <folder> [--cameras <npz>]

Does what `python -m mundo reconstruct` does (mundo/reconstruct/pipeline.py: reconstruct) with the same stages and
settings, except one thing: Mundo removes its working folder when a run succeeds; here it stays, as out/run, so the
agent's prompts and answers (run/planning_agent, run/scene/...), the proposals of SAM 3 and Boxer, the stage times
(run/run.json) and the logs of the model processes can be read afterwards. Mundo itself is not changed.

Writes out/world (scene.json, views.json, views.npz, images/, viewer.html), what the viewer and `preview` read.
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from mundo import config
from mundo.reconstruct.pipeline import stages
from mundo.scene import Scene


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--images", required=True, help="context views: a folder of images, one image, or a video")
    p.add_argument("--config", required=True, help="settings file (as configs/mundo.json)")
    p.add_argument("--out", required=True, help="output folder; must not hold an earlier run")
    p.add_argument("--cameras", help="cameras and depth of the images (.npz); estimated with Pi3X when not given")
    p.add_argument("--prompt", help="optional request to the agent")
    args = p.parse_args()

    out = Path(args.out).resolve()
    run = out / "run"
    if run.exists():
        raise SystemExit(f"{run} exists: use a new --out folder")
    run.mkdir(parents=True)
    scene, seconds = stages(args.images, run, config.load(args.config), args.prompt, args.cameras)
    Scene.from_reconstruction(run).save(out / "world", copy_images=True)
    shutil.copyfile(run / "scene/viewer.html", out / "world/viewer.html")
    print(f"[recreate] {len(scene['objects'])} objects in {seconds:.0f}s -> {out / 'world'}", flush=True)


if __name__ == "__main__":
    main()
