"""Camera path through some of a proxy world's own context views, for `mundo preview --trajectory`.

  python scripts/mundo/views_trajectory.py --world <run>/world --views 0 3 6 9 --out <run>/trajectory.json [--chunks 2]

The views are taken from world/views.npz, so the path is in the world's frame. The key cameras are spread over the
length of the video (124 frames for one chunk, 90 more for each further one, 24 fps) in proportion to how far the
camera moves plus how far it turns, 1 radian counting as 1 metre, so it can also turn on the spot.
"""

import argparse
import json
from pathlib import Path

import numpy as np

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--world", required=True, type=Path)
p.add_argument("--views", required=True, type=int, nargs="+", help="indices of the context views, in path order")
p.add_argument("--chunks", type=int, default=1, help="as for mundo preview")
p.add_argument("--out", required=True, type=Path)
a = p.parse_args()
c2w = np.load(a.world / "views.npz")["c2w"][a.views]
seconds = (124 + 90 * (a.chunks - 1) - 1) / 24  # time of the last frame
metres = np.linalg.norm(np.diff(c2w[:, :3, 3], axis=0), axis=1)
turns = np.arccos(np.clip((c2w[1:, :3, 2] * c2w[:-1, :3, 2]).sum(1), -1, 1))
along = np.r_[0, np.cumsum(metres + turns)]
if len(along) < 2 or (np.diff(along) <= 0).any():
    raise SystemExit("ERROR: two views in a row are the same camera")
keys = [
    dict(position=T[:3, 3].round(4).tolist(), forward=T[:3, 2].round(5).tolist(), t=round(float(s * seconds), 3))
    for T, s in zip(c2w, along / along[-1])
]
a.out.write_text(json.dumps(keys, indent=1))
print(f"{len(keys)} key cameras, {metres.sum():.1f} m and {np.degrees(turns.sum()):.0f} deg in {seconds:.1f} s -> {a.out}")
