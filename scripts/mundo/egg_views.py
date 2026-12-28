"""EGG frames -> what Mundo's reconstruction reads: a folder of images plus their cameras and depth.

  python scripts/mundo/egg_views.py --egg $WS/data/egg --frames scripts/mundo/egg_kitchen.txt --out $WS/data/mundo/egg_kitchen

The frames file holds the recording ("batch 2") and the frame numbers as in EGG's file names. Writes
  <out>/images/color_frame_XXXX.png   copies of the colour images
  <out>/views.npz                     c2w (N, 4, 4), K (N, 3, 3), depth (N, 600, 800) in metres, 0 where unknown;
                                      one entry per image in the order of the file names (mundo reconstruct --cameras)

Conventions as in scripts/egg_to_bag.py (branch feature/egg-dataset): camera_odom is [position, quaternion xyzw] of
the camera's optical frame in EGG's map, depth is in metres and aligned with the colour image; intrinsics from
configs/camera/astra2.yaml of github.com/aalto-intelligent-robotics/EGG.
"""

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
from PIL import Image

W, H = 800, 600
K = np.array([[693.0248413085938, 0, 409.78826904296875], [0, 693.1998291015625, 300.501953125], [0, 0, 1]])


def camera_to_world(pose):
    (x, y, z, w), T = np.asarray(pose[1], float) / np.linalg.norm(pose[1]), np.eye(4)
    T[:3, :3] = [
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ]
    T[:3, 3] = pose[0]
    return T


def read_frames(path):
    """(recording, sorted frame numbers); text after # is a comment."""
    words = " ".join(line.split("#")[0] for line in Path(path).read_text().splitlines()).split()
    if len(words) < 3 or words[0] != "batch":
        raise SystemExit(f"ERROR: {path} must start with 'batch <n>'")
    frames = [int(w) for w in words[2:]]
    if len(set(frames)) != len(frames):
        raise SystemExit(f"ERROR: {path} lists a frame twice")
    return int(words[1]), sorted(frames)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--egg", required=True, type=Path)
    p.add_argument("--frames", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path, help="folder to write; must not exist")
    a = p.parse_args()

    batch, frames = read_frames(a.frames)
    folder = a.egg / f"batch_{batch}"
    record = {int(k): v for k, v in json.loads((folder / "image_odometry_data.json").read_text()).items()}
    if a.out.exists():
        raise SystemExit(f"ERROR: {a.out} exists")
    c2w, depth, files = [], [], []
    for f in frames:
        if record[f]["camera_odom"] is None:
            raise SystemExit(f"ERROR: frame {f} has no camera pose")
        # the record holds the authors' own absolute paths; only the file names are valid here
        color = folder / "color" / Path(record[f]["color_image"]).name
        d = np.load(folder / "depth" / Path(record[f]["depth_image"]).name).astype(np.float32)
        if Image.open(color).size != (W, H) or d.shape != (H, W):
            raise SystemExit(f"ERROR: unexpected image or depth size in frame {f}")
        files.append(color), c2w.append(camera_to_world(record[f]["camera_odom"]))
        depth.append(np.where(np.isfinite(d) & (d > 0), d, 0))
    if [f.name for f in files] != sorted(f.name for f in files):
        raise SystemExit("ERROR: file names do not sort in frame order")
    (a.out / "images").mkdir(parents=True)
    for f in files:
        shutil.copyfile(f, a.out / "images" / f.name)
    depth = np.stack(depth)
    np.savez_compressed(a.out / "views.npz", c2w=np.stack(c2w), K=np.repeat(K[None], len(files), 0), depth=depth)
    print(f"{len(files)} views of recording {batch}, depth in {(depth > 0).mean():.0%} of the pixels -> {a.out}")


if __name__ == "__main__":
    main()
