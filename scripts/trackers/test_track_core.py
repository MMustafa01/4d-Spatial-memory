#!/usr/bin/env python3
"""Laptop test of track_core.py without DAAAM, a GPU or CODa data: small synthetic scenes with known answers.

  /usr/bin/python3 scripts/trackers/test_track_core.py
"""
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import track_core as tc

H, W = 120, 160
K = np.array([[100.0, 0, 80], [0, 100.0, 60], [0, 0, 1]])


def square(v, u, s=20):
    m = np.zeros((H, W), bool)
    m[v:v + s, u:u + s] = True
    return m


def test_paint_small_on_top():
    lab = tc.paint([square(10, 10, 10), square(0, 0, 60)], [1, 2], (H, W))
    assert lab[15, 15] == 1 and lab[40, 40] == 2 and lab[100, 100] == 0


def test_overlaps_and_greedy():
    a = tc.paint([square(0, 0), square(50, 50)], [7, 9], (H, W))
    b = tc.paint([square(50, 50), square(0, 10)], [1, 2], (H, W))
    ia, ib, inter, iou = tc.overlaps(a, b)
    assert list(ia) == [7, 9] and list(ib) == [1, 2]
    assert inter.tolist() == [[0, 200], [400, 0]] and np.allclose(iou, [[0, 200 / 600], [1, 0]])
    assert tc.greedy(iou, 0.3) == [(1, 0), (0, 1)] and tc.greedy(iou, 0.5) == [(1, 0)]


def test_keyframes():
    """Object A moves 2 px per frame, B appears in frame 5; 14 frames, keyframes 0, 4, 8, 12."""
    def scene(t):
        return [square(20, 10 + 2 * t)] + ([square(80, 100)] if t >= 5 else [])

    def run(propagate):
        out = {}
        tc.run_keyframed(14, 4, lambda t: (scene(t), 10.0), propagate, 0.3,
                         lambda t, lab, key, seg, trk: out.__setitem__(t, (lab, key, seg, trk)), time.perf_counter)
        assert list(out) == list(range(14))
        assert [t for t in out if out[t][1]] == [0, 4, 8, 12]
        assert all((out[t][2] == 10.0) == out[t][1] for t in out)
        return out

    def perfect(k0, k1, lab):
        ids = [int(lab[25, 12 + 2 * k0])] + ([int(lab[85, 105])] if k0 >= 5 else [])
        return [tc.paint(scene(t)[:len(ids)], ids, (H, W)) for t in range(k0 + 1, k1 + 1)], [5.0] * (k1 - k0)

    out = run(perfect)
    assert all(out[t][0][25, 12 + 2 * t] == 1 for t in out)              # A keeps its id
    assert out[6][0][85, 105] == 0 and out[8][0][85, 105] == 2           # B is only seen from the next keyframe on
    assert out[13][0][85, 105] == 2
    assert out[4][3] >= 5.0 and out[2][3] == 5.0                         # cost of the last step lands on the keyframe

    lost = run(lambda k0, k1, lab: ([np.zeros_like(lab)] * (k1 - k0), [0.0] * (k1 - k0)))
    assert [int(lost[t][0][25, 12 + 2 * t]) for t in (0, 4, 8, 12)] == [1, 2, 3, 5]   # nothing carried over: new ids


def wall_scene(cam_x, obj_x):
    """Wall at 5 m, a 0.6 m board at 3 m centred on world x = obj_x; camera at (cam_x, 0, 0) looking along z."""
    v, u = np.mgrid[0:H, 0:W]
    depth = np.full((H, W), 5.0)
    x3, y3 = (u - K[0, 2]) / K[0, 0] * 3 + cam_x, (v - K[1, 2]) / K[1, 1] * 3
    board = (np.abs(x3 - obj_x) <= 0.3) & (np.abs(y3) <= 0.3)
    depth[board] = 3.0
    return depth, board


def test_warp():
    d0, b0 = wall_scene(0.0, 0.0)
    lab = b0.astype(np.int32) * 4
    T = np.eye(4)
    T[0, 3] = 0.3                                                        # camera t stands 0.3 m to the right of k
    d1, b1 = wall_scene(0.3, 0.0)                                        # static board
    w = tc.warp_labels(lab, d0, d1, K, T, step=1)
    assert ((w == 4) & b1).sum() / ((w == 4) | b1).sum() > 0.9
    d2, b2 = wall_scene(0.3, 0.9)                                        # board moved away: must not be labelled
    w = tc.warp_labels(lab, d0, d2, K, T, step=2)
    assert w.shape == (H, W) and (w[b2] == 4).mean() < 0.05
    d1[:] = 0
    assert tc.warp_labels(lab, d0, d1, K, T).max() == 0                  # no depth, no label


def test_box_pixels():
    """os1: x forward, y left, z up; camera at the same place, looking along os1 x."""
    T_cam_os1 = np.array([[0, -1, 0, 0], [0, 0, -1, 0], [1, 0, 0, 0], [0, 0, 0, 1.0]])
    depth, board = wall_scene(0.0, 0.0)
    box = dict(cX=3.0, cY=0.0, cZ=0.0, l=0.2, w=0.6, h=0.6, r=0.0, p=0.0, y=0.0)
    px = tc.box_pixels(box, depth, K, T_cam_os1, floor=0.0)
    got = np.zeros(H * W, bool)
    got[px] = True
    assert (got.reshape(H, W) & board).sum() / (got.reshape(H, W) | board).sum() > 0.9
    turned = dict(box, l=0.6, w=0.2, y=np.pi / 2)                        # same box, axes swapped and turned by 90 deg
    assert set(tc.box_pixels(turned, depth, K, T_cam_os1, floor=0.0)) == set(px)
    assert len(tc.box_pixels(box, depth, K, T_cam_os1, floor=0.1)) < len(px)
    assert len(tc.box_pixels(dict(box, cX=2.0), depth, K, T_cam_os1)) == 0        # nothing measured there
    assert tc.box_pixels(dict(box, cX=-3.0), depth, K, T_cam_os1) is None         # behind the camera
    assert tc.box_pixels(dict(box, cX=30.0), depth, K, T_cam_os1) is None         # too far
    pose = tc.pose7_to_matrix(np.array([1, 2, 3, 0, 0, np.sin(np.pi / 4), np.cos(np.pi / 4)]))
    assert np.allclose(pose @ [1, 0, 0, 1], [1, 3, 3, 1])


def test_segment_matches():
    det = tc.paint([square(0, 0), square(50, 50)], [1, 2], (H, W))
    ids, best = tc.segment_matches(tc.paint([square(0, 0)], [9], (H, W)), det)
    assert ids.tolist() == [1, 2] and best.tolist() == [1.0, 0.0]
    ids, best = tc.segment_matches(np.zeros((H, W), np.int32), det)
    assert ids.tolist() == [1, 2] and best.tolist() == [0.0, 0.0]


def test_seen_before():
    """The camera turns 30 deg to the right; the left part of the new picture was in view before, the right not."""
    depth = np.full((H, W), 5.0)
    a = np.radians(30)
    T = np.eye(4)                                                        # camera t -> camera k
    T[:3, :3] = [[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]]
    seen = tc.seen_before(depth, K, T)
    # right edge of k: 79 px = 38.3 deg, so in t 8.3 deg = 14.6 px right of the centre
    assert seen[60, :94].all() and not seen[60, 96:].any()
    assert (tc.seen_before(np.zeros((H, W)), K, T) == seen).all()        # no depth: same for a pure turn
    T = np.eye(4)
    T[0, 3] = 2.0                                                        # 2 m to the right, wall at 5 m: 40 px
    assert tc.seen_before(depth, K, T)[60].sum() == W - 40
    assert tc.seen_before(np.zeros((H, W)), K, T).all()                  # far away: a step sideways changes nothing
    T[:3, :3] = np.diag([-1, 1, -1])
    assert not tc.seen_before(depth, K, T).any()                         # looked the other way


def test_moves():
    walk = [[0.1 * i, 0, 0] for i in range(30)]
    jump = [[2.0 if 10 <= i < 14 else 0.1, 0, 0] for i in range(30)]     # the label jumps and comes back
    assert tc.moves("Pedestrian", walk) and not tc.moves("Pole", walk) and not tc.moves("Pedestrian", jump)
    assert not tc.moves("Bike", walk[:1]) and not tc.moves("Bike", walk[:8])


def test_parts():
    """Person P (40 x 20 px) split into head and body, person Q (20 x 20). Head keeps 1; body 2 becomes 3; Q's track 5
    jumps to P's body at the end."""
    P, Q = np.zeros((H, W), bool), square(80, 100)
    P[0:40, 0:20] = True
    head, body = square(0, 0), square(20, 0)
    objects = dict(P=np.flatnonzero(P), Q=np.flatnonzero(Q))

    def run(frames, **kw):
        s = tc.PartScore(**dict(dict(share=0.7, gap=2), **kw))
        for t, (ih, ib, iq) in enumerate(frames):
            m = [(x, i) for x, i in ((head, ih), (body, ib), (Q, iq)) if i]
            s.add(t, tc.paint([x for x, _ in m], [i for _, i in m], (H, W)), objects)
        return s

    s = run([(1, 2, 5), (1, 2, 5), (1, 3, 5), (1, 5, 0)])                # pairs: 0 -> 2 and 1 -> 3
    r = s.rows()
    assert r["P"] == dict(visible=4, cover=4, tracks=4, pairs=2, outlines=4, kept=2, jumped=0, drifted=0, gone=2,
                          cover_kept=1.0)
    assert r["Q"] == dict(visible=4, cover=3, tracks=1, pairs=2, outlines=2, kept=1, jumped=1, drifted=0, gone=0,
                          cover_kept=1.0)
    t = s.summary()
    assert t["objects"] == 2 and t["cover"] == 7 / 8 and t["cover_kept"] == 0.5
    assert np.isclose(t["id_kept"], 3 / 6) and np.isclose(t["id_jumped"], 1 / 6) and np.isclose(t["id_gone"], 2 / 6)
    assert s.summary({"P"})["id_kept"] == 0.5 and s.summary(set())["id_kept"] is None

    wide = tc.PartScore(gap=1)                                           # a mask mostly beside the object is no part
    wide.add(0, tc.paint([square(0, 0)], [4], (H, W)), dict(P=objects["P"]))
    grown = np.zeros((H, W), bool)
    grown[0:40, 0:40] = True
    wide.add(1, tc.paint([grown], [4], (H, W)), dict(P=objects["P"]))
    assert wide.rows()["P"]["drifted"] == 1 and wide.rows()["P"]["cover"] == 0.5
    assert wide.table == [(0, "P", 800, 0, 400, 0), (0, "P", 800, 4, 400, 400),
                          (1, "P", 800, 0, 0, 0), (1, "P", 800, 4, 800, 1600)]
    assert run([(1, 2, 5)] * 3, min_part=500).summary()["cover"] == 0    # too small to count
    empty = run([(0, 0, 0)] * 3)                                         # no tracks at all: objects still count
    assert empty.summary()["cover"] == 0 and empty.summary()["cover_kept"] == 0 and empty.summary()["objects"] == 2


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
