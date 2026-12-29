"""GPU-free part of the tracker comparison (track_compare.py): label maps, matching at keyframes, pose + depth
warping, and the scores. Needs numpy and scipy only, so test_track_core.py runs on the laptop.

A label map is an [H, W] int32 image: 0 = no track, otherwise the track id of the pixel.
"""
import numpy as np
from scipy.optimize import linear_sum_assignment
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

def segment_agreement(lab, det_lab, thr=0.5):
    """How well a label map reproduces FastSAM's own segments of the same frame: number of segments, number with
    a track at IoU >= thr, sum of the best IoUs."""
    _, new, _, iou = overlaps(lab, det_lab)
    best = iou.max(0) if iou.shape[0] else np.zeros(len(new))
    return len(new), int((best >= thr).sum()), float(best.sum())


class GroundTruthScore:
    """Follows every annotated object through the frames and records which track covers it.

    Per frame, a track and an object are paired one to one if the IoU of the track's mask with the object's
    visible pixels (box_pixels) is at least thr."""

    def __init__(self, thr=0.3):
        self.thr, self.obs = thr, {}             # object id -> [track id or 0 per frame in which it is visible]

    def add(self, lab, objects):
        """objects: {object id: flat pixel indices}."""
        names = [k for k, px in objects.items() if len(px)]
        if not names:
            return
        flat = lab.ravel()
        area = np.bincount(flat)
        found = [np.bincount(flat[objects[k]], minlength=len(area)) for k in names]
        tracks = sorted({int(t) for f in found for t in np.flatnonzero(f)} - {0})
        got = dict.fromkeys(names, 0)
        if tracks:
            iou = np.array([[f[t] / (len(objects[k]) + area[t] - f[t]) for t in tracks]
                            for k, f in zip(names, found)])
            for r, c in greedy(iou, self.thr):
                got[names[r]] = tracks[c]
        for k in names:
            self.obs.setdefault(k, []).append(got[k])

    def rows(self):
        """Per object: frames visible, frames covered by a track, track changes, number of different tracks."""
        out = {}
        for k, seq in self.obs.items():
            hit = [t for t in seq if t]
            out[k] = dict(visible=len(seq), covered=len(hit), tracks=len(set(hit)),
                          switches=sum(a != b for a, b in zip(hit, hit[1:])))
        return out

    def summary(self, names=None):
        """Totals over the objects in names (default all). id_recall: share of the visible frames in which an object
        is covered by its one assigned track (best one-to-one assignment over the clip, the recall half of IDF1)."""
        rows = {k: r for k, r in self.rows().items() if names is None or k in names}
        vis = sum(r["visible"] for r in rows.values())
        if not vis:
            return dict(objects=0, visible=0, coverage=None, switches=0, tracks_per_object=None, id_recall=None)
        tracks = sorted({t for k in rows for t in self.obs[k] if t})
        hits = 0
        if tracks:
            m = np.array([[self.obs[k].count(t) for t in tracks] for k in rows])
            hits = int(m[linear_sum_assignment(-m)].sum())
        seen = [r["tracks"] for r in rows.values() if r["tracks"]]
        return dict(objects=len(rows), visible=vis, coverage=sum(r["covered"] for r in rows.values()) / vis,
                    switches=sum(r["switches"] for r in rows.values()),
                    tracks_per_object=float(np.mean(seen)) if seen else None, id_recall=hits / vis)
