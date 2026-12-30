#!/usr/bin/env python3
"""Caption test, step 1 (CPU): collect the objects to caption from the baseline runs.

  python3 build_set.py --runs $WS/runs --raw $WS/data/coda/baseline --out <set folder> [--controls 10] [--seqs 0 3 ...]

Takes the objects of cases.csv (captions known to be wrong, or right) and, per sequence, --controls randomly drawn
objects (whatever DAAAM captioned; drawn with a fixed seed). For each one the set folder gets
  items/<key>/full.png    the camera image DAAAM captioned from (the original, not DAAAM's JPEG copy)
  items/<key>/mask.png    the object's mask in it (0/255)
  items/<key>/ctx/<k>.jpg 8 images 0.4 s apart around it, one of them the same moment ("key_idx" in items.json)
and items.json lists them with DAAAM's caption. DAAAM writes all masks of an image into one file, so a later object can
cover an earlier one. The mask's size is therefore compared with the object's crop, which DAAAM saves separately. A
random object is left out if they differ; an object of cases.csv is kept with a NOTE, because those were looked at by
hand. DAAAM keeps one crop per object, from its last caption, so earlier captions of an object cannot be checked.
"""
import argparse
import csv
import json
import random
from pathlib import Path

import cv2
import numpy as np
import yaml

# The baseline: every frame, FFS depth, original CODa poses (same list as analysis/stride_qa.py on feature/stride-baseline)
BASELINE = {0: 29736356, 3: 29745736, 4: 29745732, 6: 29745734, 16: 29760873, 21: 29760871, 22: 29760875}
N_CTX, CTX_STEP = 8, 4      # images, frames between them (CODa: 10 frames/s)
CTX_BEFORE = 4              # images before the key image; the robot drives towards most objects


class Run:
    def __init__(self, runs, raw, seq):
        job = BASELINE[seq]
        found = sorted(Path(runs).glob(f"*_noros_{job}/output/coda/out_*/out_*/worker_GroundingWorker-0"))
        if len(found) != 1:
            raise SystemExit(f"ERROR: {len(found)} caption folders for sequence {seq}, job {job}")
        self.seq, self.dir, self.raw = seq, found[0], Path(raw) / f"seq{seq}"
        self.times = np.loadtxt(self.raw / "timestamps" / f"{seq}.txt", dtype=np.float64)

    def objects(self):
        """every caption of the run except those of the full image"""
        loader = getattr(yaml, "CSafeLoader", yaml.SafeLoader)
        out = []
        for f in sorted((self.dir / "grounding_annotations").glob("*.yaml")):
            d = yaml.load(f.read_text(), loader)
            frame = int(np.abs(self.times - float(d["timestamp"])).argmin())
            out += [dict(seq=self.seq, id=int(a["semantic_id"]), frame=frame, base=f.stem, caption=a["description"].strip())
                    for a in d["annotations"] if int(a["semantic_id"]) != -1 and not a["is_full_image"]]
        last = {o["id"]: o["base"] for o in out}            # the files are in time order
        return [dict(o, last=last[o["id"]] == o["base"]) for o in out]

    def image(self, frame):
        f = self.raw / "2d_rect" / "cam0" / str(self.seq) / f"2d_rect_cam0_{self.seq}_{frame}.png"
        im = cv2.imread(str(f))
        if im is None:
            raise SystemExit(f"ERROR: cannot read {f}")
        return im

    def mask(self, o):
        """the object's mask (None if there is none) and why it may be incomplete ("" if it is complete)"""
        ids = cv2.imread(str(self.dir / "grounding_images_masks_only" / f"{o['base']}.png"), cv2.IMREAD_UNCHANGED)
        if ids is None or not (ids == o["id"]).any():
            return None, "no mask"
        m = ids == o["id"]
        crop = cv2.imread(str(self.dir / "object_images" / f"{o['id']:05d}.jpg")) if o["last"] else None
        if crop is None:
            return m, "no crop of this moment to check the mask with"
        y, x = np.where(m)
        size = np.array([y.max() - y.min(), x.max() - x.min()])
        off = int(np.abs(size - crop.shape[:2]).max())
        return m, "" if off <= 2 else f"mask and crop differ by {off} px"


def write_item(run, o, mask, out):
    key = f"s{o['seq']:02d}_{o['id']:05d}_f{o['frame']}"
    d = out / "items" / key
    (d / "ctx").mkdir(parents=True, exist_ok=True)
    full = run.image(o["frame"])
    seen = cv2.imread(str(run.dir / "grounding_images_plain" / f"{o['base']}.jpg"))
    diff = float(np.abs(full.astype(int) - seen.astype(int)).mean()) if seen is not None and seen.shape == full.shape else 255.0
    if diff > 6:                    # 1-3 grey levels is JPEG noise
        raise SystemExit(f"ERROR: {key}: camera image and DAAAM's copy differ by {diff:.1f} grey levels (wrong frame?)")
    cv2.imwrite(str(d / "full.png"), full)
    cv2.imwrite(str(d / "mask.png"), mask.astype(np.uint8) * 255)
    first = min(max(o["frame"] - CTX_BEFORE * CTX_STEP, o["frame"] % CTX_STEP),
                o["frame"] + ((len(run.times) - 1 - o["frame"]) // CTX_STEP - N_CTX + 1) * CTX_STEP)
    frames = [first + k * CTX_STEP for k in range(N_CTX)]
    for k, f in enumerate(frames):
        cv2.imwrite(str(d / "ctx" / f"{k}.jpg"), full if f == o["frame"] else run.image(f), [cv2.IMWRITE_JPEG_QUALITY, 97])
    y, x = np.where(mask)
    return dict(o, key=key, ctx_frames=frames, key_idx=frames.index(o["frame"]), mask_px=int(mask.sum()),
                box=[int(x.min()), int(y.min()), int(x.max()) + 1, int(y.max()) + 1])


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", required=True)
    p.add_argument("--raw", required=True)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--cases", default=Path(__file__).with_name("cases.csv"), type=Path)
    p.add_argument("--controls", type=int, default=10, help="random objects per sequence")
    p.add_argument("--seqs", type=int, nargs="+", default=sorted(BASELINE))
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    cases = list(csv.DictReader(a.cases.open()))
    items = []
    for seq in a.seqs:
        run = Run(a.runs, a.raw, seq)
        objs = run.objects()
        at = {(o["id"], o["frame"]): o for o in objs}
        mine = [c for c in cases if int(c["seq"]) == seq]
        used = set()
        for c in mine:
            o = at.get((int(c["id"]), int(c["frame"])))
            mask, problem = run.mask(o) if o else (None, "not in the run")
            if mask is None:
                raise SystemExit(f"ERROR: case {seq}/{c['id']} f{c['frame']}: {problem}")
            if problem:
                print(f"NOTE: case {seq}/{c['id']} f{c['frame']}: {problem}")
            used.add(o["id"])
            items.append(write_item(run, dict(o, kind=c["kind"], question=c["question"], truth=c["truth"]), mask, a.out))
        random.Random(f"{a.seed}-{seq}").shuffle(objs)
        n = skipped = 0
        for o in objs:
            if n == a.controls:
                break
            if o["id"] in used:
                continue
            mask, problem = run.mask(o)
            if problem:
                skipped += 1
                continue
            used.add(o["id"])
            items.append(write_item(run, dict(o, kind="control", question="", truth=""), mask, a.out))
            n += 1
        print(f"seq {seq}: {len(objs)} captions, {len(mine)} cases, {n} controls ({skipped} left out: incomplete mask)", flush=True)
    (a.out / "items.json").write_text(json.dumps(items, indent=1))
    print(f"{len(items)} objects in {a.out}")


if __name__ == "__main__":
    main()
