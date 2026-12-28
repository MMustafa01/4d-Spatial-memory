"""Any4D smoke test on CODa frames (step A of the scene-flow signal test, 28 Dec 2026).

Loads Any4D (CMU AirLab, arXiv 2512.10935, github.com/Any-4D/Any4D @ aa9f1b0) the way its
scripts/demo_inference.py does (images-only task, any4d_4v_combined.pth), runs it on a few cam0 frames
of a CODa folder, and writes smoke.json: missing/unexpected checkpoint keys, output keys and shapes,
time per forward pass for 2 and 4 views (after a warm-up), peak GPU memory, and scene-flow magnitude
statistics per view. Also writes flow_mag_<k>.png (scene-flow magnitude of the reference view against
view k) for a visual check. No MoGe masks (the demo uses them only to clean up the visualisation).

The question for step B is whether scene flow says something about the scene (moving people, cars)
beyond the robot's own motion; this script only checks that the model runs and what it outputs.
"""
import argparse
import json
import os
import sys
import time

import setuptools  # noqa: F401  (any4d.utils.viz imports distutils; setuptools installs the shim)
import numpy as np
import torch


def frame_files(frames_dir, ks):
    by_num = {}
    for n in os.listdir(frames_dir):
        stem = os.path.splitext(n)[0]
        tail = stem.rsplit("_", 1)[-1]
        if tail.isdigit():
            by_num[int(tail)] = os.path.join(frames_dir, n)
    missing = [k for k in ks if k not in by_num]
    if missing:
        sys.exit(f"ERROR: frames {missing} not in {frames_dir}")
    return [by_num[k] for k in ks]


def build_model(src, ckpt, device):
    import hydra
    from any4d.models import init_model

    hydra.core.global_hydra.GlobalHydra.instance().clear()
    hydra.initialize_config_dir(config_dir=os.path.join(src, "configs"), version_base=None)
    cfg = hydra.compose(
        config_name="train",
        overrides=["machine=local", "model=any4d", "model.encoder.uses_torch_hub=false",
                   "model/task=images_only"],
    )
    model = init_model(cfg.model.model_str, cfg.model.model_config)
    sd = torch.load(ckpt, map_location="cpu", weights_only=False)["model"]
    res = model.load_state_dict(sd, strict=False)
    model.to(device).eval()
    return model, list(res.missing_keys), list(res.unexpected_keys), len(sd)


def shapes(d):
    out = {}
    for k, v in d.items():
        if torch.is_tensor(v):
            out[k] = list(v.shape)
        elif isinstance(v, (list, tuple)) and v and torch.is_tensor(v[0]):
            out[k] = [list(x.shape) for x in v]
        else:
            out[k] = type(v).__name__
    return out


def run(model, views, device):
    from any4d.utils.inference import loss_of_one_batch_multi_view

    torch.cuda.synchronize()
    t = time.perf_counter()
    with torch.no_grad():
        res = loss_of_one_batch_multi_view(views, model, None, device, use_amp=True)
    torch.cuda.synchronize()
    return res, time.perf_counter() - t


def stats(x):
    x = x[np.isfinite(x)]
    if x.size == 0:
        return None
    q = np.percentile(x, [10, 50, 90, 99])
    return {"p10": float(q[0]), "median": float(q[1]), "p90": float(q[2]), "p99": float(q[3]),
            "mean": float(x.mean()), "frac_gt_0.1m": float((x > 0.1).mean())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="Any4D clone (has any4d/ and configs/)")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--frames-dir", required=True)
    ap.add_argument("--frames", type=int, nargs="+", default=[0, 3, 6, 9],
                    help="frame numbers; the first is the reference view")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    device = torch.device("cuda")
    from any4d.utils.image import load_images

    rep = {"frames": a.frames, "torch": torch.__version__, "gpu": torch.cuda.get_device_name(0)}
    t = time.perf_counter()
    model, missing, unexpected, n_keys = build_model(a.src, a.ckpt, device)
    rep["load_s"] = time.perf_counter() - t
    rep["ckpt_keys"] = n_keys
    rep["missing_keys"] = {"n": len(missing), "first": missing[:20]}
    rep["unexpected_keys"] = {"n": len(unexpected), "first": unexpected[:20]}
    rep["params_M"] = sum(p.numel() for p in model.parameters()) / 1e6
    print("loaded", json.dumps({k: rep[k] for k in ["load_s", "ckpt_keys", "params_M"]}),
          "missing", len(missing), "unexpected", len(unexpected), flush=True)

    files = frame_files(a.frames_dir, a.frames)
    views = load_images(files, norm_type="dinov2", patch_size=14, compute_moge_mask=False)
    rep["input_hw"] = list(views[0]["img"].shape[-2:])
    print("input", rep["input_hw"], files[0], flush=True)

    timing = {}
    for nv in sorted({2, len(views)}):
        run(model, views[:nv], device)  # warm-up
        torch.cuda.reset_peak_memory_stats()
        ts = []
        for _ in range(a.repeats):
            res, dt = run(model, views[:nv], device)
            ts.append(dt)
        timing[f"{nv}_views"] = {"s": ts, "median_s": float(np.median(ts)),
                                 "peak_mem_GB": torch.cuda.max_memory_allocated() / 1e9}
        print(nv, "views", timing[f"{nv}_views"], flush=True)
    rep["timing"] = timing

    rep["output_keys"] = {k: shapes(v) for k, v in res.items() if k.startswith("pred")}
    flow = {}
    for i in range(2, len(views) + 1):
        p = res[f"pred{i}"]
        if "scene_flow" not in p:
            continue
        sf = p["scene_flow"][0].float().cpu().numpy()  # (H, W, 3)
        mag = np.linalg.norm(sf, axis=-1)
        flow[f"ref_vs_frame_{a.frames[i - 1]}"] = stats(mag)
        try:
            import cv2
            v = np.clip(mag / max(np.percentile(mag, 99), 1e-6), 0, 1)
            cv2.imwrite(os.path.join(a.out, f"flow_mag_{a.frames[i - 1]}.png"),
                        cv2.applyColorMap((v * 255).astype(np.uint8), cv2.COLORMAP_TURBO))
        except Exception as e:  # the png is only a convenience
            print("png failed:", e)
    rep["scene_flow_magnitude_m"] = flow
    if "pts3d_cam" in res["pred1"]:
        z = res["pred1"]["pts3d_cam"][0, ..., 2].float().cpu().numpy()
        rep["ref_depth_m"] = stats(z)
    json.dump(rep, open(os.path.join(a.out, "smoke.json"), "w"), indent=1)
    print(json.dumps(rep["scene_flow_magnitude_m"], indent=1))
    print("OK")


if __name__ == "__main__":
    main()
