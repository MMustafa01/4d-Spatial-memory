#!/usr/bin/env python3
"""Run DAAAM's static scene-graph visualizer unchanged, then switch the Rerun 3D view to a
first-person camera that starts at the robot's first pose, looking along the trajectory.

Called by view_dsg.sh; takes the same arguments as DAAAM/scripts/run_static_visualizer.py.
Controls (Rerun first-person): W/A/S/D move, Q/E down/up, Shift faster, drag to look,
double-click an entity to jump to it. Speed below is in m/s; change it in Rerun's Selection
panel (Eye controls) or with VIEW_SPEED=<m/s>. VIEW_EYE=orbital keeps DAAAM's default camera.
"""
import importlib.util
import os
import sys
import time
from pathlib import Path

import numpy as np
import rerun as rr
import rerun.blueprint as rrb

DAAAM_SCRIPT = Path(__file__).resolve().parents[1] / "DAAAM" / "scripts" / "run_static_visualizer.py"
EYE_HEIGHT = 1.0   # m above the agent pose
LOOK_AHEAD = 10    # look at the agent pose this many poses ahead


def load_daaam_script():
    spec = importlib.util.spec_from_file_location("run_static_visualizer", DAAAM_SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def agent_positions(G):
    """Agent poses (layer 2, partition 97) in node-id order."""
    for layer in G.layer_partitions:
        if layer.id == 2 and layer.partition == 97:
            nodes = sorted(layer.nodes, key=lambda n: n.id.value)
            return np.array([n.attributes.position for n in nodes])
    return np.zeros((0, 3))


def main():
    v = load_daaam_script()
    args = v.parse_arguments()
    layer_z_offsets = {   # as in DAAAM's main()
        v.OBJECTS_ID: args.z_offset_objects,
        (3, 2): args.z_offset_places,
        v.ROOMS_ID: args.z_offset_rooms,
        v.BUILDINGS_ID: args.z_offset_buildings,
        v.AGENTS_ID: args.z_offset_objects,
        10: args.z_offset_gt,
    }
    vis = v.StaticDSGVisualizer(
        args.dsg, gt_dsg_path=args.gt_dsgs, color_map_path=args.color_map,
        log_object_meshes=args.log_object_meshes, spawn=args.spawn, layer_z_offsets=layer_z_offsets,
        interlayer_edge_subsample=args.interlayer_edge_subsample,
        object_subsample_grid_size=args.object_subsample_grid_size,
        log_regions_separately=args.log_regions_separately,
    )
    vis.visualize()

    if os.environ.get("VIEW_EYE", "firstperson").lower() != "orbital":
        speed = float(os.environ.get("VIEW_SPEED", "5"))
        eye = dict(kind=rrb.Eye3DKind.FirstPerson, speed=speed, eye_up=[0, 0, 1])
        p = agent_positions(vis.dsg)
        if len(p) >= 2:
            start = p[0] + [0, 0, EYE_HEIGHT]
            target = p[min(LOOK_AHEAD, len(p) - 1)] + [0, 0, EYE_HEIGHT]
            eye.update(position=start.tolist(), look_target=target.tolist())
        rr.send_blueprint(rrb.Blueprint(rrb.Spatial3DView(origin="/world", eye_controls=rrb.EyeControls3D(**eye))))
        where = f"at the first agent pose ({len(p)} poses)" if len(p) >= 2 else "(no agent poses found)"
        print(f"First-person camera {where}, speed {speed} m/s: W/A/S/D move, Q/E down/up, Shift faster, drag to look")

    if args.spawn:
        print("\nVisualization ready. Press Ctrl+C to exit.")
        try:
            while True:
                time.sleep(1)
        except KeyboardInterrupt:
            print("\nExiting...")


if __name__ == "__main__":
    sys.exit(main())
