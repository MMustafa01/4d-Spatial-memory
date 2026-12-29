"""Any4D scene-flow signal over a CODa frame folder (step B of the scene-flow signal test, 28 Dec 2026).

For every frame pair (i, i+gap), i = 0, step, 2*step, ..., runs Any4D on the two cam0 images
(images-only, as in smoke.py) and writes one CSV row per pair with cheap summaries of the scene-flow
magnitude of the reference view i (allocentric: the robot's own motion is removed by the model):

  ref_frame, other_frame       frame numbers in the folder (segment frame = DAAAM source_index)
  valid_frac                   share of pixels kept: model's non-ambiguous mask and depth < MAX_DEPTH m
  mag_mean, mag_p90, mag_p99   scene-flow magnitude (m) over kept pixels
  frac_gt_<t>                  share of kept pixels with magnitude > t m (t = 0.1, 0.25, 0.5)
  blob_max_px, blobs           largest 8-connected region with magnitude > 0.25 m (pixels at model
                               resolution) and number of such regions with >= MIN_BLOB_PX pixels; thin
                               occlusion edges give small or elongated regions, people and cars large ones
  cam_trans_m, cam_rot_deg     Any4D's own relative camera motion between the two views
  infer_ms                     GPU time of the forward pass (2 views)

Also writes mag_gap<gap>.npz: magnitude maps downsampled 4x (float16), for inspecting single frames.
The question this feeds (analysis on the laptop, later): does the signal predict the windows where
cheaper perception settings (stride 2/4, FastSAM-s) lose objects against the stride-1 reference run?
"""
import argparse
import csv
import json
import os
import time

import setuptools  # noqa: F401  (distutils shim for any4d.utils.viz)
import numpy as np
import torch

from smoke import build_model, frame_files

MAX_DEPTH = 40.0     # m, as in Any4D's demo
MIN_BLOB_PX = 200    # at 518x392
FIELDS = ["ref_frame", "other_frame", "valid_frac", "mag_mean", "mag_p90", "mag_p99",
          "frac_gt_0.1", "frac_gt_0.25", "frac_gt_0.5", "blob_max_px", "blobs",
          "cam_trans_m", "cam_rot_deg", "infer_ms"]


def rel_motion(p1, p2):
    from any4d.utils.geometry import quaternion_to_rotation_matrix
    R1 = quaternion_to_rotation_matrix(p1["cam_quats"][0:1].float().cpu())[0].numpy()
    R2 = quaternion_to_rotation_matrix(p2["cam_quats"][0:1].float().cpu())[0].numpy()
    t1 = p1["cam_trans"][0].float().cpu().numpy()
    t2 = p2["cam_trans"][0].float().cpu().numpy()
    R = R1.T @ R2
    ang = float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))))
    return float(np.linalg.norm(t2 - t1)), ang


def summarise(pred1, pred2):
    import cv2
    mag = pred2["scene_flow"][0].float().norm(dim=-1).cpu().numpy()
    keep = np.ones_like(mag, dtype=bool)
    if "non_ambiguous_mask" in pred1:
        m = pred1["non_ambiguous_mask"][0].float().cpu().numpy()
        keep &= m > 0.5
    if "pts3d_cam" in pred1:
        keep &= pred1["pts3d_cam"][0, ..., 2].float().cpu().numpy() < MAX_DEPTH
    row = {"valid_frac": float(keep.mean())}
    v = mag[keep]
    if v.size:
        q = np.percentile(v, [90, 99])
        row.update(mag_mean=float(v.mean()), mag_p90=float(q[0]), mag_p99=float(q[1]))
        for t in (0.1, 0.25, 0.5):
            row[f"frac_gt_{t}"] = float((v > t).mean())
    n, lab, st, _ = cv2.connectedComponentsWithStats(((mag > 0.25) & keep).astype(np.uint8), connectivity=8)
    areas = st[1:, cv2.CC_STAT_AREA] if n > 1 else np.zeros(0, int)
    row["blob_max_px"] = int(areas.max()) if areas.size else 0
    row["blobs"] = int((areas >= MIN_BLOB_PX).sum())
    return row, mag


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--frames-dir", required=True)
    ap.add_argument("--first", type=int, default=0)
    ap.add_argument("--count", type=int, required=True, help="frames in the folder to cover")
    ap.add_argument("--gaps", type=int, nargs="+", default=[3, 10], help="pair gap(s) in frames")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    device = torch.device("cuda")
    from any4d.utils.image import load_images
    from any4d.utils.inference import loss_of_one_batch_multi_view

    model, missing, unexpected, _ = build_model(a.src, a.ckpt, device)
    assert not missing, f"missing checkpoint keys: {missing[:5]}"
    info = {"frames_dir": a.frames_dir, "first": a.first, "count": a.count, "gaps": a.gaps,
            "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__,
            "max_depth_m": MAX_DEPTH, "min_blob_px": MIN_BLOB_PX, "per_gap": {}}
    last = a.first + a.count - 1
    for gap in a.gaps:
        refs = list(range(a.first, last - gap + 1, gap))
        path = os.path.join(a.out, f"signal_gap{gap}.csv")
        maps, t0 = [], time.time()
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS)
            w.writeheader()
            for n, i in enumerate(refs):
                views = load_images(frame_files(a.frames_dir, [i, i + gap]), norm_type="dinov2",
                                    patch_size=14, compute_moge_mask=False)
                torch.cuda.synchronize(); t = time.perf_counter()
                with torch.no_grad():
                    res = loss_of_one_batch_multi_view(views, model, None, device, use_amp=True)
                torch.cuda.synchronize()
                row, mag = summarise(res["pred1"], res["pred2"])
                row.update(ref_frame=i, other_frame=i + gap, infer_ms=round((time.perf_counter() - t) * 1000, 2))
                try:   # extra columns only; a failure here must not stop the run
                    row["cam_trans_m"], row["cam_rot_deg"] = rel_motion(res["pred1"], res["pred2"])
                except Exception as e:
                    if n == 0:
                        print("rel_motion failed:", repr(e), flush=True)
                w.writerow(row)
                maps.append(mag[::4, ::4].astype(np.float16))
                if n % 100 == 0:
                    f.flush()
                    print(f"gap {gap}: {n}/{len(refs)} pairs, {time.time() - t0:.0f} s, last {row}", flush=True)
        np.savez_compressed(os.path.join(a.out, f"mag_gap{gap}.npz"), ref_frames=np.array(refs),
                            mag=np.stack(maps))
        info["per_gap"][gap] = {"pairs": len(refs), "wall_s": round(time.time() - t0, 1)}
        print(f"gap {gap}: done, {len(refs)} pairs in {time.time() - t0:.0f} s -> {path}", flush=True)
    json.dump(info, open(os.path.join(a.out, "signal_info.json"), "w"), indent=1)
    print("OK")


if __name__ == "__main__":
    main()
