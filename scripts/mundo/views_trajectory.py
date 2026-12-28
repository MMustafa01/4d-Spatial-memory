"""Camera path through some of a proxy world's own context views, for `mundo preview --trajectory`.

  python scripts/mundo/views_trajectory.py --world <run>/world --views 0 3 6 9 --out <run>/trajectory.json

The views are taken from world/views.npz, so the path is in the world's frame. The key cameras are spread over the
length of one chunk (124 frames, 5.1 s) in proportion to the distance between them.
"""

import argparse
import json
from pathlib import Path

import numpy as np

SECONDS = 123 / 24  # time of the last frame of one chunk

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--world", required=True, type=Path)
p.add_argument("--views", required=True, type=int, nargs="+", help="indices of the context views, in path order")
p.add_argument("--out", required=True, type=Path)
a = p.parse_args()
c2w = np.load(a.world / "views.npz")["c2w"][a.views]
along = np.r_[0, np.cumsum(np.linalg.norm(np.diff(c2w[:, :3, 3], axis=0), axis=1))]
if along[-1] <= 0:
    raise SystemExit("ERROR: the views do not move")
keys = [
    dict(position=T[:3, 3].round(4).tolist(), forward=T[:3, 2].round(5).tolist(), t=round(float(s * SECONDS), 3))
    for T, s in zip(c2w, along / along[-1])
]
a.out.write_text(json.dumps(keys, indent=1))
print(f"{len(keys)} key cameras over {along[-1]:.1f} m -> {a.out}")
