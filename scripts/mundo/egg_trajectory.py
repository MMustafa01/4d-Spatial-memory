"""The robot's own camera poses in EGG as the camera path through a proxy world, to compare a video with real photos.

  python scripts/mundo/egg_trajectory.py --record $WS/data/egg/batch_1/image_odometry_data.json --frames 400 330 \
      --world <run>/world --views $WS/data/mundo/egg_kitchen/views.npz --out <new folder> [--drop 11 12 13]

Every recorded frame from the first to the second number (backwards if the second is smaller) becomes a key camera,
evenly spread over the video (124 frames for one chunk, 90 more for each further one, 24 fps). Mundo's cameras have no
roll, so the robot's (1.6 deg in EGG) is lost. All of EGG's recordings share one map; the step from that map to the
world's frame comes from the world's own photos, whose poses in the map are in --views (written by egg_views.py).

Writes what slurm/mundo_render.sbatch takes as SCENE:
  <out>/trajectory.json   the key cameras
  <out>/frames.csv        video time and frame number of each, to find the real photo again
  <out>/world             a copy of the world; without the photos in --drop (numbers as in views.json) if given.
                          Its boxes stay the same: only the video model loses those photos.
"""

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
from egg_views import camera_to_world

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--record", required=True, type=Path)
p.add_argument("--frames", required=True, type=int, nargs=2, metavar=("FIRST", "LAST"))
p.add_argument("--world", required=True, type=Path)
p.add_argument("--views", required=True, type=Path)
p.add_argument("--drop", type=int, nargs="*", default=[])
p.add_argument("--chunks", type=int, default=1, help="as for mundo render")
p.add_argument("--out", required=True, type=Path, help="folder to write; must not exist")
a = p.parse_args()
if a.out.exists():
    raise SystemExit(f"ERROR: {a.out} exists")

views = dict(np.load(a.world / "views.npz"))
to_world = views["c2w"] @ np.linalg.inv(np.load(a.views)["c2w"])
if abs(to_world - to_world[0]).max() > 1e-3:
    raise SystemExit("ERROR: --views does not belong to this world (or its photos are in another order)")

first, last = a.frames
frames = list(range(first, last + 1)) if last > first else list(range(first, last - 1, -1))
record = json.loads(a.record.read_text())
missing = [f for f in frames if record.get(str(f), {}).get("camera_odom") is None]
if missing:
    raise SystemExit(f"ERROR: no camera pose for frames {missing}")
c2w = np.stack([to_world[0] @ camera_to_world(record[str(f)]["camera_odom"]) for f in frames])
n = 124 + 90 * (a.chunks - 1)
if len(frames) > n:
    raise SystemExit(f"ERROR: {len(frames)} poses do not fit in {n} video frames")
t = np.linspace(0, (n - 1) / 24, len(frames))

names = json.loads((a.world / "views.json").read_text())
keep = [i for i in range(len(names)) if i not in a.drop]
if len(names) - len(keep) != len(set(a.drop)):
    raise SystemExit(f"ERROR: --drop has numbers outside 0-{len(names) - 1}")
shutil.copytree(a.world, a.out / "world", ignore=shutil.ignore_patterns("viewer.html"))
if a.drop:
    np.savez_compressed(a.out / "world/views.npz", **{k: v[keep] for k, v in views.items()})
    (a.out / "world/views.json").write_text(json.dumps([names[i] for i in keep], indent=1))
    for i in a.drop:
        (a.out / "world" / names[i]).unlink()
keys = [
    dict(position=T[:3, 3].tolist(), forward=T[:3, 2].tolist(), t=float(s)) for T, s in zip(c2w, t)
]
(a.out / "trajectory.json").write_text(json.dumps(keys, indent=1))
(a.out / "frames.csv").write_text("t,frame\n" + "".join(f"{s:.4f},{f}\n" for s, f in zip(t, frames)))

known = views["c2w"][keep]
gap = np.linalg.norm(c2w[:, None, :3, 3] - known[None, :, :3, 3], axis=2)
gap[np.einsum("nj,mj->nm", c2w[:, :3, 2], known[:, :3, 2]) < np.cos(np.radians(25))] = np.inf
gap = gap.min(1)
print(f"{len(frames)} poses, {np.linalg.norm(np.diff(c2w[:, :3, 3], axis=0), axis=1).sum():.2f} m in {t[-1]:.1f} s; "
      f"{len(keep)} photos, closest one looking the same way (within 25 deg): median {np.median(gap):.2f} m, "
      f"largest {gap.max():.2f} m -> {a.out}")
