"""GPU-free part of the tracker comparison (track_compare.py): label maps, matching at keyframes, pose + depth
warping, and the scores (rules for parts of objects, new outlines and moving objects: 1 Jan 2027). Needs numpy and
scipy only, so test_track_core.py runs on the laptop.

A label map is an [H, W] int32 image: 0 = no track, otherwise the track id of the pixel.
"""
import numpy as np
from scipy.spatial.transform import Rotation


# ---------------------------------------------------------------- label maps

def paint(masks, ids, shape):
    """Label map of (overlapping) masks. Large masks first, so small objects stay visible on top of them."""
    lab = np.zeros(shape, np.int32)
    for i in sorted(range(len(masks)), key=lambda i: -int(masks[i].sum())):
        lab[masks[i]] = ids[i]
    return lab


def compact(lab):
    """ids of a label map (always starting with 0) and the map as indices into them. Like np.unique with
    return_inverse, but without sorting a million pixels: this runs inside the timed part."""
    present = np.bincount(lab.ravel()) > 0
    present[0] = True
    return np.flatnonzero(present), (np.cumsum(present) - 1)[lab]


def overlaps(a, b):
    """Pixel overlap of two label maps: ids of a, ids of b (0 excluded), intersection [A, B], IoU [A, B]."""
    ia, xa = compact(a)
    ib, xb = compact(b)
    n = np.bincount((xa * len(ib) + xb).ravel(), minlength=len(ia) * len(ib)).reshape(len(ia), len(ib))
    union = n.sum(1)[:, None] + n.sum(0)[None] - n
    ka, kb = ia > 0, ib > 0
    inter = n[ka][:, kb]
    return ia[ka], ib[kb], inter, inter / np.maximum(union[ka][:, kb], 1)


def greedy(score, thr):
    """One-to-one pairs (row, column), best score first, down to thr."""
    pairs, rows, cols = [], set(), set()
    for k in np.argsort(-score, axis=None, kind="stable"):
        r, c = np.unravel_index(k, score.shape)
        if score[r, c] < thr:
            break
        if r not in rows and c not in cols:
            pairs.append((int(r), int(c)))
            rows.add(r)
            cols.add(c)
    return pairs


# ---------------------------------------------------------------- keyframes

def run_keyframed(n, interval, detect, propagate, match_iou, on_frame, clock):
    """Segment every `interval` frames, let `propagate` carry the masks in between.

    detect(t) -> (masks, ms). propagate(k0, k1, label map of k0) -> ([label maps of k0+1 .. k1], [ms per frame]).
    At the next keyframe the propagated masks are compared with the new segments: a pair with IoU >= match_iou
    keeps the track id, other segments start a new track, other tracks end (as in TRACKGRAPH, but without its
    feature term). on_frame(t, label map, is keyframe, segment ms, track ms) is called once per frame, in order.
    """
    next_id, predicted, spent = 1, None, 0.0
    for k0 in range(0, n, interval):
        masks, seg_ms = detect(k0)
        t = clock()
        shape = masks[0].shape if len(masks) else (predicted.shape if predicted is not None else None)
        ids = [0] * len(masks)
        if predicted is not None and len(masks):
            det = paint(masks, range(1, len(masks) + 1), shape)
            old, new, _, iou = overlaps(predicted, det)
            for r, c in greedy(iou, match_iou) if iou.size else []:
                ids[new[c] - 1] = int(old[r])
        for i in range(len(ids)):
            if ids[i] == 0:
                ids[i], next_id = next_id, next_id + 1
        lab = paint(masks, ids, shape) if len(masks) else None
        match_ms = (clock() - t) * 1000
        if lab is None:
            if shape is None:
                raise RuntimeError(f"no segments in the first keyframe ({k0})")
            lab = np.zeros(shape, np.int32)
        on_frame(k0, lab, True, seg_ms, spent + match_ms)
        k1 = min(k0 + interval, n - 1)
        if k1 == k0:
            break
        labs, ms = propagate(k0, k1, lab)
        assert len(labs) == len(ms) == k1 - k0, (k0, k1, len(labs), len(ms))
        last_is_key = (k1 - k0 == interval)      # k1 is the next keyframe: only used for matching there
        for j in range(k1 - k0 - (1 if last_is_key else 0)):
            on_frame(k0 + 1 + j, labs[j], False, 0.0, ms[j])
        predicted, spent = (labs[-1], ms[-1]) if last_is_key else (None, 0.0)


# ---------------------------------------------------------------- geometry

def pose7_to_matrix(p):
    """[x, y, z, qx, qy, qz, qw] -> 4x4."""
    T = np.eye(4)
    T[:3, :3] = Rotation.from_quat(p[3:7]).as_matrix()
    T[:3, 3] = p[:3]
    return T


def backproject(depth, K, v, u):
    z = depth[v, u]
    return np.stack([(u - K[0, 2]) / K[0, 0] * z, (v - K[1, 2]) / K[1, 1] * z, z], -1)


def warp_labels(lab_k, depth_k, depth_t, K, T_k_t, tol_abs=0.2, tol_rel=0.05, step=2):
    """Label map of frame t from keyframe k with the known poses and depth, assuming nothing moves.

    Every pixel of frame t (every step-th, then enlarged) is placed in 3D with depth_t, seen from camera k
    (T_k_t: points of camera t -> camera k) and takes the label there, if the depth measured in k agrees within
    tol_abs + tol_rel * depth. No agreement (new surface, moved object) or no depth -> 0."""
    H, W = lab_k.shape
    v, u = np.mgrid[0:H:step, 0:W:step]
    p = backproject(depth_t, K, v, u) @ T_k_t[:3, :3].T + T_k_t[:3, 3]
    z = p[..., 2]
    ok = (depth_t[v, u] > 0) & (z > 0.05)
    zs = np.where(ok, z, 1.0)
    uk = np.rint(p[..., 0] / zs * K[0, 0] + K[0, 2])
    vk = np.rint(p[..., 1] / zs * K[1, 1] + K[1, 2])
    ok &= (uk >= 0) & (uk < W) & (vk >= 0) & (vk < H)
    uk, vk = np.where(ok, uk, 0).astype(int), np.where(ok, vk, 0).astype(int)
    dk = depth_k[vk, uk]
    ok &= (dk > 0) & (np.abs(dk - z) <= tol_abs + tol_rel * z)
    small = np.where(ok, lab_k[vk, uk], 0).astype(np.int32)
    return small.repeat(step, 0).repeat(step, 1)[:H, :W]


# ---------------------------------------------------------------- CODa 3D boxes

def box_pose(b):
    """4x4 box -> os1 of one CODa 3D box (Euler angles as in coda-devkit get_3dbbox_corners)."""
    T = np.eye(4)
    if "r" in b:
        T[:3, :3] = Rotation.from_euler("xyz", [b["r"], b["p"], b["y"]]).as_matrix()
    else:
        T[:3, :3] = Rotation.from_quat([b["qx"], b["qy"], b["qz"], b["qw"]]).as_matrix()
    T[:3, 3] = b["cX"], b["cY"], b["cZ"]
    return T


def box_pixels(b, depth, K, T_cam_os1, max_range=20.0, floor=0.1):
    """Pixels (flat indices) whose measured 3D point lies inside a CODa box: the visible part of the object.

    Occlusion needs no extra rule, because hidden parts have no pixels. The box grows by 5 cm + 2 % of the distance
    against depth noise; its lowest `floor` metres are cut off so that the ground does not count (boxes under 0.3 m
    keep them). Returns None if the object is behind the camera, outside the image or beyond max_range."""
    H, W = depth.shape
    T = T_cam_os1 @ box_pose(b)
    dist = np.linalg.norm(T[:3, 3])
    if dist > max_range:
        return None
    half = np.array([b["l"], b["w"], b["h"]]) / 2
    grow = 0.05 + 0.02 * dist
    signs = np.array(np.meshgrid([-1, 1], [-1, 1], [-1, 1])).reshape(3, -1).T
    c = (signs * (half + grow)) @ T[:3, :3].T + T[:3, 3]
    front = c[:, 2] > 0.1
    if not front.any():
        return None
    if front.all():
        x = c[:, 0] / c[:, 2] * K[0, 0] + K[0, 2]
        y = c[:, 1] / c[:, 2] * K[1, 1] + K[1, 2]
        u0, u1 = int(max(x.min(), 0)), int(min(x.max() + 1, W))
        v0, v1 = int(max(y.min(), 0)), int(min(y.max() + 1, H))
    else:                                        # partly behind the camera: look at the whole image
        u0, u1, v0, v1 = 0, W, 0, H
    if u0 >= u1 or v0 >= v1:
        return None
    v, u = np.mgrid[v0:v1, u0:u1]
    q = (backproject(depth, K, v, u) - T[:3, 3]) @ T[:3, :3]
    lim = half + grow
    low = -half[2] + floor if b["h"] >= 0.3 else -lim[2]
    inside = (depth[v, u] > 0) & (np.abs(q[..., 0]) <= lim[0]) & (np.abs(q[..., 1]) <= lim[1]) \
        & (q[..., 2] >= low) & (q[..., 2] <= lim[2])
    return (v[inside] * W + u[inside]).astype(np.int64)


# ---------------------------------------------------------------- scores

def seen_before(depth_t, K, T_k_t):
    """Pixels of frame t that were already inside the picture of frame k (T_k_t: points of camera t -> camera k).

    Only the field of view counts, not whether something stood in front in frame k. Pixels without depth (sky, far
    away) are treated as infinitely far, so only the turn of the camera moves them."""
    H, W = depth_t.shape
    v, u = np.mgrid[0:H, 0:W]
    far = depth_t <= 0
    p = backproject(np.where(far, 1.0, depth_t), K, v, u) @ T_k_t[:3, :3].T + np.where(far[..., None], 0, T_k_t[:3, 3])
    z = p[..., 2]
    front = z > 0.05
    z = np.where(front, z, 1.0)
    x, y = p[..., 0] / z * K[0, 0] + K[0, 2], p[..., 1] / z * K[1, 1] + K[1, 2]
    return front & (x >= 0) & (x <= W - 1) & (y >= 0) & (y <= H - 1)


def segment_matches(lab, det_lab):
    """For each of FastSAM's own segments of the same frame: its id and the best IoU any track has with it."""
    _, new, _, iou = overlaps(lab, det_lab)
    return new, iou.max(0) if iou.shape[0] else np.zeros(len(new))


# Classes of CODa's 3D boxes that can move by themselves. Everything else never counts as moving.
CAN_MOVE = {"Pedestrian", "Bike", "Motorcycle", "Scooter", "Skateboard", "Segway", "Horse", "Car", "Golf Cart",
            "Truck", "Pickup Truck", "Delivery Truck", "Service Vehicle", "Utility Vehicle", "Bus"}


def moves(cls, centres, dist=1.0, ends=5):
    """Moving object: of a class that can move, and its box centre ends more than `dist` metres from where it began
    (means of the first and last `ends` labels, because single labels jump while the robot turns)."""
    p = np.asarray(centres, float)
    n = min(ends, max(1, len(p) // 2))
    return cls in CAN_MOVE and bool(np.linalg.norm(p[-n:].mean(0) - p[:n].mean(0)) > dist)


class PartScore:
    """Which tracks lie on which annotated object, and whether they keep their number.

    FastSAM often splits an object (a person into head, backpack, jacket, trousers), so an object may have several
    tracks. A track is a part of an object if at least `share` of its pixels are the object's visible pixels
    (box_pixels) and it has at least `min_part` pixels. Identity compares frame t with frame t + gap, the same gap for
    every method, for objects visible in both. `table` holds the raw overlaps, from which the scores can be computed
    again with other thresholds (from_table)."""

    FIELDS = ("frame", "object", "object_pixels", "track", "on_object", "track_pixels")

    def __init__(self, share=0.7, gap=12, min_part=100):
        self.share, self.gap, self.min_part = share, gap, min_part
        self.table = []              # one row per frame, visible object and track touching it; track 0 = no track
        self.present = {}            # frame -> ids of all tracks in the image

    def add(self, t, lab, objects):
        """objects: {object id: flat pixel indices}."""
        flat = lab.ravel()
        area = np.bincount(flat)
        self.present[t] = set(np.flatnonzero(area).tolist()) - {0}
        for name, px in objects.items():
            if len(px):
                on = np.bincount(flat[px], minlength=len(area))
                self.table += [(t, name, len(px), int(i), int(on[i]), int(area[i]) if i else 0)
                               for i in sorted({0, *np.flatnonzero(on).tolist()})]

    def parts(self):
        """{frame: {object: (visible pixels, {track: its pixels on the object})}}; a track belongs to one object."""
        size, best = {}, {}
        for t, name, visible, i, on, area in self.table:
            size.setdefault(t, {})[name] = visible
            if i and area >= self.min_part and on >= self.share * area and on > best.get((t, i), (None, 0))[1]:
                best[t, i] = name, on
        out = {t: {k: (n, {}) for k, n in objs.items()} for t, objs in size.items()}
        for (t, i), (name, on) in best.items():
            out[t][name][1][i] = on
        return out

    def rows(self):
        """Sums per object. visible: frames; cover: share of its visible pixels under its parts, summed over frames;
        tracks: different numbers; pairs: frames t with t + gap also visible; outlines: parts at t of those pairs, of
        which kept (still on this object), jumped (now on another object), drifted (still in the image, but on no
        object), gone; cover_kept: share of its pixels at t + gap under parts that were on it at t with the same
        number, summed over pairs."""
        parts, out, used = self.parts(), {}, {}
        for t, objs in parts.items():
            later = parts.get(t + self.gap, {})
            owner = {i: k for k, (_, own) in later.items() for i in own}
            for name, (visible, own) in objs.items():
                r = out.setdefault(name, dict.fromkeys(
                    ("visible", "cover", "tracks", "pairs", "outlines", "kept", "jumped", "drifted", "gone",
                     "cover_kept"), 0))
                r["visible"] += 1
                r["cover"] += sum(own.values()) / visible
                used.setdefault(name, set()).update(own)
                if name not in later:
                    continue
                r["pairs"] += 1
                r["outlines"] += len(own)
                for i in own:
                    r["kept" if owner.get(i) == name else "jumped" if i in owner else
                      "drifted" if i in self.present[t + self.gap] else "gone"] += 1
                size, parts_later = later[name]
                r["cover_kept"] += sum(n for i, n in parts_later.items() if i in own) / size
        for name, r in out.items():
            r["tracks"] = len(used[name])
        return out

    def summary(self, names=None):
        """Over the objects in names (default all): mean cover per visible frame, mean cover_kept per pair, and the
        shares of outlines that were kept, jumped, drifted or are gone."""
        rows = [r for k, r in self.rows().items() if names is None or k in names]
        total = {f: sum(r[f] for r in rows) for f in ("visible", "cover", "pairs", "outlines", "kept", "jumped",
                                                       "drifted", "gone", "cover_kept")}
        per = lambda f, n: total[f] / total[n] if total[n] else None
        return dict(objects=len(rows), cover=per("cover", "visible"), cover_kept=per("cover_kept", "pairs"),
                    outlines=total["outlines"],
                    **{f"id_{f}": per(f, "outlines") for f in ("kept", "jumped", "drifted", "gone")})
