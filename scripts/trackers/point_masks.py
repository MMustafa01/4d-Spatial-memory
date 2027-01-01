"""Masks carried by tracked points (track_compare.py, methods vimo*): where to place the points, and how to move a mask
with them. Needs numpy and OpenCV only, so test_point_masks.py runs on the laptop.

Points are [N, 2] (x, y) in image pixels. A label map is an [H, W] int32 image: 0 = no track, otherwise the track id.
"""
import cv2
import numpy as np


def spread(ys, xs, n, candidates=300):
    """n of the given pixels, far apart from each other (farthest-point sampling on evenly picked candidates)."""
    pick = np.linspace(0, len(ys) - 1, min(len(ys), candidates)).astype(int)
    p = np.stack([xs[pick], ys[pick]], 1).astype(np.float32)
    chosen = [int(((p - p.mean(0)) ** 2).sum(1).argmin())]               # start in the middle
    dist = ((p - p[chosen[0]]) ** 2).sum(1)
    while len(chosen) < min(n, len(p)):
        chosen.append(int(dist.argmax()))
        dist = np.minimum(dist, ((p - p[chosen[-1]]) ** 2).sum(1))
    return p[chosen]


def place_points(lab, total, area_per_point=1600, least=4, most=24, border=6):
    """Points for every track of a label map, always `total` of them, because the model influences every point by all
    others and a compiled model may compile again when their number changes.

    One point per area_per_point pixels, between least and most per track, at least `border` pixels away from the
    edge of the mask (a mask that is too thin for that is used whole). If that is more than `total`, the tracks with
    most points give some up. The rest is filled with points on pixels without a track, spread over the image.
    Returns points [total, 2] and the track id of each (0 = filling)."""
    ids, area = np.unique(lab[lab > 0], return_counts=True)
    n = np.clip(np.rint(area / area_per_point), least, most).astype(int)
    while n.sum() > total:
        n[n.argmax()] -= 1
    points, owner = [], []
    kernel = np.ones((2 * border + 1,) * 2, np.uint8)
    for i, k, box in zip(ids, n, boxes(lab, ids)):
        y0, y1, x0, x1 = box
        mask = np.pad((lab[y0:y1, x0:x1] == i).astype(np.uint8), border)
        inner = cv2.erode(mask, kernel)
        ys, xs = np.nonzero(inner if inner.any() else mask)
        p = spread(ys + y0 - border, xs + x0 - border, k) if k else np.empty((0, 2), np.float32)
        points.append(p)
        owner += [int(i)] * len(p)
    rest = total - len(owner)
    if rest:
        free = lab[::8, ::8] == 0
        ys, xs = np.nonzero(free if free.any() else np.ones_like(free))
        at = np.linspace(0, len(ys) - 1, rest).astype(int)                # repeats some if there are too few
        points.append(np.stack([xs[at] * 8, ys[at] * 8], 1).astype(np.float32))
        owner += [0] * rest
    return np.concatenate(points), np.array(owner)


def boxes(lab, ids):
    """(y0, y1, x0, x1) of every track, in one pass over the image."""
    ys, xs = np.nonzero(lab)
    at = np.searchsorted(ids, lab[ys, xs])
    lo = np.full((len(ids), 2), np.iinfo(np.int64).max)
    hi = np.zeros((len(ids), 2), np.int64)
    for k, v in enumerate((ys, xs)):
        np.minimum.at(lo[:, k], at, v)
        np.maximum.at(hi[:, k], at, v + 1)
    return [(int(lo[i, 0]), int(hi[i, 0]), int(lo[i, 1]), int(hi[i, 1])) for i in range(len(ids))]


def fit_motion(a, b, tol=8.0, thin=5.0):
    """2x3 matrix that moves the points a to b, and which kind of movement was used.

    affine: 6 or more points; similar: 3 to 5 points, or points almost on a line (a pole), which do not determine an
    affine movement; shift: 1 or 2 points, or if the fit fails or changes the area more than 4 times; none: 0 points.
    affine and similar use RANSAC: points further than tol pixels from the common movement are ignored."""
    if not len(a):
        return None, "none"
    shift = np.array([[1, 0, 0], [0, 1, 0]], float)
    shift[:, 2] = np.median(b - a, 0)
    if len(a) < 3:
        return shift, "shift"
    width = np.linalg.svd(a - a.mean(0), compute_uv=False)[-1] / np.sqrt(len(a))    # spread across the main direction
    kind = "affine" if len(a) >= 6 and width >= thin else "similar"
    fit = cv2.estimateAffine2D if kind == "affine" else cv2.estimateAffinePartial2D
    M, _ = fit(a.astype(np.float32), b.astype(np.float32), method=cv2.RANSAC, ransacReprojThreshold=tol)
    if M is None or not 0.25 <= np.linalg.det(M[:, :2]) <= 4:
        return shift, "shift"
    return M, kind


class Masks:
    """The masks of a keyframe, cut out once, to be moved into every frame after it."""

    def __init__(self, lab):
        ids, area = np.unique(lab[lab > 0], return_counts=True)
        order = np.argsort(-area)                                        # large first, so small ones stay on top
        cut = boxes(lab, ids)
        self.shape, self.parts = lab.shape, []
        for j in order:
            y0, y1, x0, x1 = cut[j]
            self.parts.append((int(ids[j]), (lab[y0:y1, x0:x1] == ids[j]).astype(np.uint8), y0, x0, int(area[j])))

    def move(self, start, now, visible, owner):
        """Label map with every mask moved along with its visible points, and one row per track for the log:
        (track, area in the keyframe, points, visible points, kind of movement)."""
        H, W = self.shape
        out, log = np.zeros(self.shape, np.int32), []
        for i, mask, y0, x0, area in self.parts:
            mine = owner == i
            use = mine & visible
            M, kind = fit_motion(start[use], now[use])
            log.append((i, area, int(mine.sum()), int(use.sum()), kind))
            if M is None:
                continue
            h, w = mask.shape
            corners = M[:, :2] @ np.array([[x0, x0 + w, x0, x0 + w], [y0, y0, y0 + h, y0 + h]], float) + M[:, 2:]
            u0, v0 = np.maximum(np.floor(corners.min(1)), 0).astype(int)
            u1, v1 = np.minimum(np.ceil(corners.max(1)) + 1, [W, H]).astype(int)
            if u0 >= u1 or v0 >= v1:
                continue                                                 # moved out of the image
            T = M.copy()                                                 # cut-out -> cut-out of the target
            T[:, 2] += M[:, :2] @ [x0, y0] - [u0, v0]
            moved = cv2.warpAffine(mask, T, (int(u1 - u0), int(v1 - v0)), flags=cv2.INTER_NEAREST)
            out[v0:v1, u0:u1][moved > 0] = i
        return out, log
