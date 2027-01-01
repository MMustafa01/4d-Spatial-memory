#!/usr/bin/env python3
"""Laptop test of point_masks.py: synthetic masks and known movements, no model and no GPU.

  /usr/bin/python3 scripts/trackers/test_point_masks.py
"""
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import point_masks as pm

H, W = 1024, 1224


def scene():
    """A large box (1), a person-sized one (2), a thin pole (3) and a tiny sign on top of the box (4)."""
    lab = np.zeros((H, W), np.int32)
    lab[300:700, 200:600] = 1
    lab[400:640, 800:900] = 2
    lab[100:600, 1000:1010] = 3
    lab[500:520, 300:320] = 4
    return lab


def iou(a, b):
    return (a & b).sum() / (a | b).sum()


def test_boxes():
    assert pm.boxes(scene(), np.array([1, 2, 3, 4])) == \
        [(300, 700, 200, 600), (400, 640, 800, 900), (100, 600, 1000, 1010), (500, 520, 300, 320)]


def test_place():
    lab = scene()
    p, owner = pm.place_points(lab, 512)
    assert p.shape == (512, 2) and len(owner) == 512
    x, y = p.astype(int).T
    assert (lab[y, x] == owner).all()                                    # every point on its own mask, filling on none
    assert [(owner == i).sum() for i in (1, 2, 3, 4)] == [24, 15, 4, 4]
    assert y[owner == 1].min() >= 306 and x[owner == 1].max() < 594      # away from the edge
    assert np.ptp(y[owner == 3]) > 300                                   # spread along the pole
    few, who = pm.place_points(lab, 20)                                  # not enough for all: the large ones give up
    assert len(few) == 20 and (who > 0).all() and {(who == i).sum() for i in (3, 4)} == {4}
    none, who = pm.place_points(np.zeros((H, W), np.int32), 64)
    assert len(none) == 64 and not who.any()
    full, who = pm.place_points(np.ones((H, W), np.int32), 64)           # no free pixel left for the filling
    assert len(full) == 64 and (who == 1).sum() == 24


def test_fit():
    rng = np.random.default_rng(0)
    a = rng.uniform(0, 200, (12, 2))
    M = np.array([[1.1, 0.1, 30], [-0.05, 0.9, -12]])
    b = a @ M[:, :2].T + M[:, 2]
    b[:3] += 80                                                          # three points ran off
    got, kind = pm.fit_motion(a, b)
    assert kind == "affine" and np.allclose(got, M, atol=1e-2)
    line = np.stack([np.full(8, 5.0), np.arange(8) * 50.0], 1)           # a pole: no affine movement can be known
    got, kind = pm.fit_motion(line, line + [20, 3])
    assert kind == "similar" and np.allclose(got, [[1, 0, 20], [0, 1, 3]], atol=1e-2)
    assert pm.fit_motion(a[:2], a[:2] + 7)[1] == "shift" and pm.fit_motion(a[:0], a[:0]) == (None, "none")
    assert pm.fit_motion(a[:4], a[:4] * 9)[1] == "shift"                 # grew 81 times: not believed


def test_move():
    lab = scene()
    p, owner = pm.place_points(lab, 512)
    masks = pm.Masks(lab)
    out, log = masks.move(p, p, np.ones(512, bool), owner)
    assert (out == lab).all() and [r[0] for r in log] == [1, 2, 3, 4]    # nothing moves: same label map
    now = p + np.array([40.0, -25.0])
    out, log = masks.move(p, now, np.ones(512, bool), owner)
    want = np.zeros_like(lab)
    want[:H - 25, 40:] = lab[25:, :W - 40]
    assert all(iou(out == i, want == i) > 0.95 for i in (1, 2, 4)) and iou(out == 3, want == 3) > 0.8
    seen = owner != 2                                                    # the person is hidden: no mask
    out, log = masks.move(p, now, seen, owner)
    assert not (out == 2).any() and dict((r[0], r[4]) for r in log)[2] == "none"
    out, _ = masks.move(p, p + [2000, 0], np.ones(512, bool), owner)     # everything left the image
    assert not out.any()
    centre = np.array([850, 520])
    big = (p - centre) * 1.5 + centre                                    # the camera came closer to the person
    out, _ = masks.move(p, big, np.ones(512, bool), owner)
    assert 2.0 < (out == 2).sum() / (lab == 2).sum() < 2.5


def test_speed():
    """The moving part runs on the CPU in every frame, so it must stay far below the 100 ms of a frame."""
    rng = np.random.default_rng(1)
    lab = np.zeros((H, W), np.int32)
    for i in range(1, 41):
        y, x = rng.integers(0, H - 200), rng.integers(0, W - 200)
        lab[y:y + rng.integers(20, 200), x:x + rng.integers(20, 200)] = i
    t0 = time.perf_counter()
    p, owner = pm.place_points(lab, 1024)
    masks = pm.Masks(lab)
    t1 = time.perf_counter()
    for _ in range(10):
        masks.move(p, p + 5, np.ones(1024, bool), owner)
    t2 = time.perf_counter()
    print(f"   40 masks: placing {(t1 - t0) * 1000:.1f} ms once, moving {(t2 - t1) * 100:.1f} ms per frame")
    assert t2 - t1 < 0.5


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
