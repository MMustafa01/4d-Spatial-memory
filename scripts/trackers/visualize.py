#!/usr/bin/env python3
"""Viewer for a track_compare.py run with --save-labels: a local web page with a frame slider. Laptop, numpy + OpenCV.

  /usr/bin/python3 scripts/trackers/visualize.py RUN/out --out DIR --interval 12     -> DIR/index.html

Two views, both with the number of frames since the last segmentation:
  compare   every method next to each other, plus the labelled objects and FastSAM run on that very frame
  points    left the tracked points (filled: the model says visible, ring: hidden; the tail is the way since 4 frames),
            right the masks carried with them, with the edges of FastSAM's masks of that frame in white
A colour is a track number. In the first interval all keyframe methods use the same numbers, later not.
The images are brightened for viewing (the clip is at night); the trackers saw the originals.
"""
import argparse
import colorsys
import csv
from pathlib import Path

import cv2
import numpy as np

NAMES = dict(botsort="BoT-SORT (today)", botsort_noreid="BoT-SORT without ReID", warp="Geometry only", dino="DINOv3",
             sam1k="SAM 2.1", sam31="SAM 3.1", vimo="VimoTracker-Fast", vimo_1024="VimoTracker-Fast, 1,024 points",
             vimo_fp32="VimoTracker-Fast, float32")


def colour(i):
    return tuple(round(255 * c) for c in colorsys.hsv_to_rgb(i * 0.618 % 1, 0.55 + 0.45 * (i % 3) / 2, 1)[::-1])  # BGR


def tint(img, lab, width, edges=None, names=None):
    """The image, resized, with every mask in its colour and outlined; edges: masks drawn as white lines on top."""
    size = (width, round(img.shape[0] * width / img.shape[1]))
    small = cv2.resize(img, size, interpolation=cv2.INTER_AREA)
    lab = cv2.resize(lab, size, interpolation=cv2.INTER_NEAREST)
    ids = [int(i) for i in np.unique(lab) if i]
    for i in ids:
        small[lab == i] = 0.5 * small[lab == i] + 0.5 * np.array(colour(i))
    for i in ids:
        cs, _ = cv2.findContours((lab == i).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(small, cs, -1, colour(i), 2)
        if names is not None:
            x, y, _, _ = cv2.boundingRect(max(cs, key=cv2.contourArea))
            write(small, names[i - 1], (x, max(y - 4, 40)), 0.4)
    if edges is not None:
        edges = cv2.resize(edges, size, interpolation=cv2.INTER_NEAREST)
        for i in np.unique(edges[edges > 0]):
            cs, _ = cv2.findContours((edges == i).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            cv2.drawContours(small, cs, -1, (255, 255, 255), 1)
    return small


def write(img, text, at, size=0.55):
    cv2.putText(img, text, at, cv2.FONT_HERSHEY_SIMPLEX, size, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(img, text, at, cv2.FONT_HERSHEY_SIMPLEX, size, (255, 255, 255), 1, cv2.LINE_AA)


def titled(img, text):
    bar = np.full((26, img.shape[1], 3), 30, np.uint8)
    cv2.putText(bar, text, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return np.vstack([bar, img])


def draw_points(img, width, points, t, interval):
    """Points of the clip's frame t. At a keyframe: where they are placed."""
    s = width / img.shape[1]
    small = cv2.resize(img, (width, round(img.shape[0] * s)), interpolation=cv2.INTER_AREA)
    rows = {(int(k), int(f)): j for j, (k, f) in enumerate(zip(points["keyframe"], points["frame"]))}
    k = t // interval * interval
    first = rows.get((k, k + 1))
    if first is None:
        return small
    owner = points["owner"][first]
    path = [points["start"][first]] + [points["now"][rows[k, f]] for f in range(k + 1, t + 1)]
    seen = points["visible"][rows[k, t]] if t > k else np.ones(len(owner), bool)
    px = [np.rint(p * s).astype(int) for p in path[-5:]]
    for n in np.argsort(owner > 0, kind="stable"):                       # the filling first, below the others
        c = colour(int(owner[n])) if owner[n] else (110, 110, 110)
        at = tuple(int(v) for v in px[-1][n])
        if owner[n] and seen[n]:
            cv2.polylines(small, [np.array([p[n] for p in px], np.int32)], False, c, 1, cv2.LINE_AA)
        cv2.circle(small, at, 4 if owner[n] else 2, c, -1 if seen[n] else 1, cv2.LINE_AA)
    return small


PAGE = """<!doctype html><meta charset="utf-8"><title>Tracker comparison</title>
<style>
body{margin:0;background:#16181c;color:#e8e8e8;font:15px/1.5 system-ui,sans-serif}
header{padding:12px 18px;display:flex;gap:14px;align-items:center;flex-wrap:wrap}
button{background:#2b2f36;color:inherit;border:1px solid #444;border-radius:6px;padding:5px 12px;font:inherit}
button.on{background:#3d6fd9;border-color:#3d6fd9}button:focus-visible,input:focus-visible{outline:2px solid #fff}
input{flex:1;min-width:220px}img{width:100%%;display:block}p{margin:0;padding:4px 18px 10px;color:#b9bdc4}
b{min-width:330px}</style>
<header><button id="v0" class="on">Compare approaches</button><button id="v1">Points</button>
<button id="play">Play</button><input id="s" type="range" min="0" max="%(last)d" value="0" aria-label="frame">
<b id="t"></b></header><p id="h"></p><img id="i" alt="current frame">
<script>
const first=%(first)d,n=%(interval)d,last=%(last)d,dirs=["compare","points"],
help=["Colour = track number. The approaches in the last two rows see FastSAM only at the segmentation frames and carry the outlines in between.",
"Left: filled = the model says visible, ring = hidden, grey = filling points. Right: carried outlines in colour, FastSAM on this very frame as white lines."];
let v=0,timer=0;const $=i=>document.getElementById(i),s=$("s");
function show(){const t=+s.value,g=t%%n;$("i").src=dirs[v]+"/"+(first+t)+".jpg";$("h").textContent=help[v];
$("t").textContent="Frame "+(first+t)+": "+(g?g+" frame"+(g>1?"s":"")+" after the last segmentation":"segmentation frame");
[0,1].forEach(k=>$("v"+k).classList.toggle("on",k==v))}
function step(d){s.value=(+s.value+d+last+1)%%(last+1);show()}
s.oninput=show;[0,1].forEach(k=>$("v"+k).onclick=()=>{v=k;show()});
$("play").onclick=()=>{timer?(clearInterval(timer),timer=0):timer=setInterval(()=>step(1),300);$("play").textContent=timer?"Pause":"Play"};
onkeydown=e=>{if(e.target!=s&&e.key=="ArrowRight")step(1);if(e.target!=s&&e.key=="ArrowLeft")step(-1)};
for(let t=0;t<=last;t++)dirs.forEach(d=>{new Image().src=d+"/"+(first+t)+".jpg"});show();
</script>"""


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run", type=Path, help="the run's out folder, with saved/")
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--interval", type=int, default=12)
    p.add_argument("--methods", nargs="+", default=["botsort", "vimo", "sam1k", "sam31", "dino", "warp"])
    p.add_argument("--points", default="vimo", help="method of the points view")
    p.add_argument("--gamma", type=float, default=0.6, help="below 1 brightens")
    a = p.parse_args()
    saved = a.run / "saved"
    load = lambda name: dict(np.load(saved / name))
    images = sorted(saved.glob("*.jpg"), key=lambda f: int(f.stem))
    first = int(images[0].stem)
    fast = load("labels_fastsam_1.npz")["labels"]
    objects = load("objects.npz") if (saved / "objects.npz").exists() else None
    file = lambda kind, m: f"{kind}_{m}_{1 if m.startswith('botsort') else a.interval}.npz"
    runs = {m: load(file("labels", m))["labels"] for m in a.methods if (saved / file("labels", m)).exists()}
    missing = set(a.methods) - set(runs)
    if missing:
        print("not in this run:", *sorted(missing))
    points = load(file("points", a.points)) if (saved / file("points", a.points)).exists() else None
    with open(a.run / "results.csv") as f:
        ms = {(r["method"], int(r["interval"])): float(r["segment_ms"]) + float(r["track_ms_median"])
              for r in csv.DictReader(f) if r["track_ms"]}               # median: the mean has compile pauses in it
    title = lambda m: f"{NAMES.get(m, m)}, {ms[m, 1 if m.startswith('botsort') else a.interval]:.0f} ms per frame"
    for d in ("compare", "points"):
        (a.out / d).mkdir(parents=True, exist_ok=True)
    light = (255 * (np.arange(256) / 255) ** a.gamma).astype(np.uint8)
    for t, f in enumerate(images):
        img = light[cv2.imread(str(f))]
        tiles = []
        if objects:
            tiles.append(titled(tint(img, objects["labels"][t], 640, names=list(objects["names"])),
                                "Labelled objects (3D boxes + depth)"))
        tiles.append(titled(tint(img, fast[t], 640), "FastSAM run on this frame (no tracking)"))
        tiles += [titled(tint(img, lab[t], 640), title(m)) for m, lab in runs.items()]
        while len(tiles) % 3:
            tiles.append(np.zeros_like(tiles[0]))
        rows = [np.hstack(tiles[i:i + 3]) for i in range(0, len(tiles), 3)]
        cv2.imwrite(str(a.out / "compare" / f.name), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 85])
        if points and a.points in runs:
            pair = [titled(draw_points(img, 960, points, t, a.interval), "Tracked points"),
                    titled(tint(img, runs[a.points][t], 960, edges=fast[t]),
                           "Carried outlines (colour) and FastSAM on this frame (white)")]
            cv2.imwrite(str(a.out / "points" / f.name), np.hstack(pair), [cv2.IMWRITE_JPEG_QUALITY, 85])
    (a.out / "index.html").write_text(PAGE % dict(first=first, last=len(images) - 1, interval=a.interval))
    print(f"{len(images)} frames -> {a.out / 'index.html'}")


if __name__ == "__main__":
    main()
