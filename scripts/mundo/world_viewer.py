"""Browser viewer for a Mundo proxy world: live MuJoCo physics, click an object to push it.

  python scripts/mundo/world_viewer.py --world Mundo/examples/assets/office/world --out <folder>   # viewer
  python scripts/mundo/world_viewer.py --world ... --out <folder> --selftest                       # no browser
  ... --refined <shapes out>/refined.json      finer shapes from scripts/mundo/shapes.py instead of boxes

Only the free objects move (default FREE: central monitor, both bins; --free picks others, e.g. in a re-created world
whose objects have other ids); everything else stays fixed, as in Mundo's own
simulation (mundo/simulate/dynamics.py). Their mass, friction and restitution are estimates: the monitor's are the
values in Fig. 2 of the paper, the bins' follow the guide values in examples/interact/simulation.py.

Physics, geometry and proxy frames come from Mundo's code; this file only adds the live loop, the push and the
browser. "Record" keeps the next 124 video frames (5.2 s, one Mundo chunk) of what happens, seen from the browser
camera at the moment the recording starts, and writes out/clips/<time>/proxy.mp4 and motion.npz.
The server listens on 127.0.0.1 only: open it through an SSH tunnel (docs/mundo.md).
"""

from __future__ import annotations

import argparse
import json
import threading
import time
from datetime import datetime
from pathlib import Path

import numpy as np

from mundo import CHUNK, FPS
from mundo.program.mesh import rotation_matrix, scene_geometry
from mundo.proxy.renderer import category_color
from mundo.proxy.video import encode_preview
from mundo.scene import Scene
from mundo.simulate import dynamics
from mundo.trajectory.plan import look_c2w, target_K

# id: (mass kg, friction, restitution). Monitor: paper Fig. 2. Bins: hollow plastic on carpet (guide values), 1 kg guessed.
FREE = {
    "monitor_central": (4.2, 0.75, 0.2),
    "bin_red": (1.0, 0.7, 0.5),
    "bin_blue": (1.0, 0.7, 0.5),
}
PUSH_SECONDS = 0.02  # the impulse is applied as a constant force over this time
HIDDEN = {"ceiling"}  # categories not drawn, so the room can be seen from above
START_CAMERA = ([2.25, 0.15, 1.05], [0.9, -1.2, 0.6])  # position, look-at: the start of the shipped trajectory
HFOV = 70.0  # degrees, Mundo's default


class World:
    """The proxy world in MuJoCo with the `free` objects {id: (mass, friction, restitution)} set free (default FREE).
    All access goes through `lock`."""

    def __init__(self, scene, refined=None, free=None):
        import mujoco

        self.free = dict(free or FREE)
        known = {o["id"] for o in scene.proxy["objects"]}
        unknown = sorted(set(self.free) - known)
        if unknown:
            raise SystemExit(f"not in this world: {unknown}; its objects: {sorted(known)}")
        self.mj, self.scene, self.lock = mujoco, scene, threading.RLock()
        self.spec = dict(
            moving=[dict(id=i, mass=m, friction=f, restitution=e) for i, (m, f, e) in self.free.items()],
            gravity=[0.0, 0.0, -9.81],
            refined=refined or {},  # {id: {'parts': [...]}}: Mundo's compile_model draws and collides these parts
        )
        self.model, mapping, self.edited = dynamics.compile_model(scene.proxy, self.spec)
        self.data = mujoco.MjData(self.model)
        self.bodies = {i: mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, mapping["objects"][i]) for i in self.free}
        # start as Mundo's simulate() does: out of the reconstructed overlaps, then down onto the support
        mujoco.mj_forward(self.model, self.data)
        dynamics.depenetrate(self.model, self.data, set(self.bodies.values()))
        heights = {o["id"]: float(o["scale"][2]) for o in self.edited["objects"]}
        dynamics.set_down(self.model, self.data, {b: heights[i] / 2 for i, b in self.bodies.items()})
        self.start = self.data.qpos.copy()
        self.push_steps = 0
        self.recording = None  # {'c2w', 'K', 'poses': [...]} while a clip is being recorded
        self.next_frame = 0.0

    def reset(self):
        with self.lock:
            self.data.qpos[:], self.data.qvel[:], self.data.time = self.start, 0, 0.0
            self.data.xfrc_applied[:] = 0
            self.push_steps, self.recording = 0, None
            self.mj.mj_forward(self.model, self.data)

    def set_gravity(self, g):
        with self.lock:
            self.model.opt.gravity[:] = [0, 0, -g]

    def push(self, oid, origin, direction, impulse):
        """Push object `oid` where the ray (origin, direction) hits it, along the ray: impulse in N*s.
        Returns the hit point, or None when the ray misses the object."""
        mj = self.mj
        with self.lock:
            b = self.bodies[oid]
            d = np.asarray(direction, float) / np.linalg.norm(direction)
            geom = np.zeros(1, np.int32)
            dist = mj.mj_ray(self.model, self.data, np.asarray(origin, float), d, None, 1, -1, geom)
            if dist < 0 or self.model.geom_bodyid[geom[0]] != b:
                # the clicked mesh is in front, but another geom is hit first: aim at the object's centre instead
                point = self.data.xipos[b].copy()
            else:
                point = np.asarray(origin, float) + dist * d
            force = d * impulse / PUSH_SECONDS
            self.data.xfrc_applied[b, :3] = force
            self.data.xfrc_applied[b, 3:] = np.cross(point - self.data.xipos[b], force)
            self.push_steps = max(1, round(PUSH_SECONDS / self.model.opt.timestep))
            return point

    def step(self, n):
        with self.lock:
            for _ in range(n):
                self.mj.mj_step(self.model, self.data)
                if self.push_steps:
                    self.push_steps -= 1
                    if not self.push_steps:
                        self.data.xfrc_applied[:] = 0
                if self.recording is not None and self.data.time + 1e-9 >= self.next_frame:
                    self.recording["poses"].append(self.poses())
                    self.next_frame += 1 / FPS

    def poses(self):
        """{id: {'translation', 'rotation' wxyz}} of the free objects (the form Mundo's proxy renderer takes)."""
        return {
            i: dict(translation=self.data.xpos[b].tolist(), rotation=self.data.xquat[b].tolist())
            for i, b in self.bodies.items()
        }

    def start_recording(self, c2w, K):
        with self.lock:
            self.recording = dict(c2w=np.asarray(c2w, float), K=np.asarray(K, float), poses=[])
            self.next_frame = self.data.time

    def finished_recording(self):
        """The recording once it has CHUNK frames (and recording stops), else None."""
        with self.lock:
            if self.recording is not None and len(self.recording["poses"]) >= CHUNK:
                done, self.recording = self.recording, None
                done["poses"] = done["poses"][:CHUNK]
                return done
            return None


def save_clip(world, clip, out, workers=None):
    """Proxy frames of a recorded clip -> out/proxy.mp4, and the motion and cameras -> out/motion.npz."""
    out.mkdir(parents=True, exist_ok=True)
    c2w = np.repeat(clip["c2w"][None], len(clip["poses"]), 0)
    frames, _ = dynamics.render(world.edited, clip["poses"], c2w, clip["K"], workers=workers)
    encode_preview(frames, out / "proxy.mp4")
    ids = list(world.free)
    np.savez(
        out / "motion.npz",
        c2w=c2w,
        K=clip["K"],
        fps=FPS,
        ids=np.array(ids),
        translation=np.array([[p[i]["translation"] for i in ids] for p in clip["poses"]]),
        rotation_wxyz=np.array([[p[i]["rotation"] for i in ids] for p in clip["poses"]]),
    )
    (out / "spec.json").write_text(json.dumps(dict(world.spec, gravity=world.model.opt.gravity.tolist()), indent=1))
    return frames


# ------------------------------------------------------------------ browser


def serve(world, out, host, port):
    import viser

    server = viser.ViserServer(host=host, port=port)
    server.scene.set_up_direction("+z")
    objects = {o["id"]: o for o in world.edited["objects"]}
    handles = {}  # free object id -> [mesh handles]
    for part in scene_geometry(world.edited):
        obj = objects[part.object_id]
        if part.category in HIDDEN or obj.get("category") in HIDDEN:
            continue
        color = tuple(int(round(255 * c)) for c in category_color(part.category))
        name = f"/world/{part.object_id}/{part.part_id}"
        vertices, faces = np.asarray(part.vertices, float), np.asarray(part.faces, np.int32)
        if part.object_id in world.free:  # in the body frame, so its pose can follow the simulation
            R, t = rotation_matrix(obj["rotation"]), np.asarray(obj["translation"], float)
            vertices = (vertices - t) @ R
        handle = server.scene.add_mesh_simple(name, vertices, faces, color=color, flat_shading=True)
        if part.object_id in world.free:
            handles.setdefault(part.object_id, []).append(handle)

        def clicked(event, oid=part.object_id):
            if oid not in world.free:
                status.value = f"{oid} is fixed in this version"
                return
            point = world.push(oid, event.ray_origin, event.ray_direction, strength.value)
            status.value = f"pushed {oid} with {strength.value:.1f} N·s at {np.round(point, 2).tolist()}"

        handle.on_click(clicked)

    gui = server.gui
    status = gui.add_markdown("Click the monitor or a bin to push it.")
    strength = gui.add_slider("Push (N·s)", min=0.5, max=30.0, step=0.5, initial_value=6.0)
    gravity = gui.add_slider("Gravity (m/s²)", min=0.0, max=20.0, step=0.1, initial_value=9.81)
    paused = gui.add_checkbox("Pause", initial_value=False)
    reset = gui.add_button("Reset")
    record = gui.add_button("Record 5 s clip")
    gravity.on_update(lambda _: world.set_gravity(gravity.value))

    @reset.on_click
    def _(_):
        world.reset()
        status.value = "reset"

    @record.on_click
    def _(event):
        cam = event.client.camera
        position, target = np.asarray(cam.position, float), np.asarray(cam.look_at, float)
        c2w = look_c2w(position[None], (target - position)[None])[0]
        world.start_recording(c2w, target_K(HFOV))
        status.value = "recording 5.2 s from this camera: push something now"

    @server.on_client_connect
    def _(client):
        client.camera.position, client.camera.look_at = START_CAMERA
        client.camera.up_direction = (0.0, 0.0, 1.0)

    def writer(clip):
        folder = out / "clips" / datetime.now().strftime("%Y%m%d-%H%M%S")
        status.value = "rendering the proxy clip ..."
        save_clip(world, clip, folder)
        status.value = f"clip saved: {folder}"

    print(f"viewer on http://{host}:{port}", flush=True)
    clock, shown = time.perf_counter(), 0.0
    while True:
        now = time.perf_counter()
        if not paused.value:
            behind = now - clock
            world.step(min(int(behind / world.model.opt.timestep), int(0.1 / world.model.opt.timestep)))
        clock = now
        if now - shown > 1 / 30:
            with world.lock, server.atomic():
                for oid, hs in handles.items():
                    b = world.bodies[oid]
                    for h in hs:
                        h.position, h.wxyz = world.data.xpos[b].copy(), world.data.xquat[b].copy()
            shown = now
        clip = world.finished_recording()
        if clip is not None:
            threading.Thread(target=writer, args=(clip,), daemon=True).start()
        time.sleep(0.002)


# ------------------------------------------------------------------ self-test


def selftest(world, out, workers):
    """Settle, push the central monitor, record a clip; check the results. Exit code 1 on a failed check."""
    hz = round(1 / world.model.opt.timestep)
    failures = []

    def check(ok, text):
        print(("ok    " if ok else "FAIL  ") + text, flush=True)
        if not ok:
            failures.append(text)

    n = len(world.free)
    check(world.model.njnt == n, f"only the {n} free objects can move ({world.model.njnt} joints)")
    tick = time.perf_counter()
    start = {i: (world.data.xpos[b].copy(), world.data.xmat[b].reshape(3, 3)[:, 2].copy()) for i, b in world.bodies.items()}
    world.step(hz)  # 1 s
    speeds = {i: float(np.linalg.norm(world.data.cvel[b, 3:])) for i, b in world.bodies.items()}
    check(all(v < 0.05 for v in speeds.values()), f"free objects at rest after 1 s: {np.round(list(speeds.values()), 3)}")
    # not a check of the viewer but of the world: does an untouched object stay where it was put?
    for i, b in world.bodies.items():
        drift = float(np.linalg.norm(world.data.xpos[b] - start[i][0]))
        tilt = float(np.degrees(np.arccos(np.clip(world.data.xmat[b].reshape(3, 3)[:, 2] @ start[i][1], -1, 1))))
        print(f"{'note ' if drift < 0.02 and tilt < 5 else 'WARN '} untouched for 1 s, {i} moved {drift:.2f} m and tilted {tilt:.0f}°", flush=True)
    pushed = next(iter(world.free))  # the first free object (the central monitor by default)
    b = world.bodies[pushed]
    before = world.data.xpos[b].copy()
    # push it horizontally toward where it has the most free room, watched from the other side
    room = {}
    for d in ([1.0, 0, 0], [-1.0, 0, 0], [0, 1.0, 0], [0, -1.0, 0]):
        dist = world.mj.mj_ray(world.model, world.data, before, np.array(d), None, 1, b, np.zeros(1, np.int32))
        room[tuple(d)] = dist if dist >= 0 else np.inf
    direction = np.array(max(room, key=room.get))
    camera = before - 1.5 * direction + np.array([0.0, 0.0, 0.3])
    c2w = look_c2w(camera[None], (before - camera)[None])[0]
    world.start_recording(c2w, target_K(HFOV))
    world.push(pushed, camera, before - camera, 8.0)
    sim_seconds = CHUNK / FPS + 0.1
    world.step(int(sim_seconds * hz))
    wall = time.perf_counter() - tick
    moved = float(np.linalg.norm(world.data.xpos[b] - before))
    check(moved > 0.05, f"pushed {pushed} moved {moved:.2f} m")
    lowest = min(float(world.data.xpos[bb][2]) for bb in world.bodies.values())
    check(lowest > -0.05, f"nothing fell through the floor (lowest centre {lowest:.2f} m)")
    rt = (1 + sim_seconds) / wall
    check(rt > 1.0, f"physics runs {rt:.1f}x faster than real time")
    clip = world.finished_recording()
    check(clip is not None and len(clip["poses"]) == CHUNK, f"recorded {0 if clip is None else len(clip['poses'])} poses")
    if clip is not None:
        frames = save_clip(world, clip, out / "clips" / "selftest", workers)
        check(frames.shape == (CHUNK, 480, 640, 3), f"proxy clip {frames.shape}")
        check(not np.array_equal(frames[0], frames[-1]), "first and last frame differ (the push is visible)")
    world.reset()
    check(np.allclose(world.data.qpos, world.start), "reset restores the start")
    print("SELFTEST " + ("FAILED" if failures else "PASSED"), flush=True)
    return 1 if failures else 0


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--world", required=True, help="proxy world folder")
    p.add_argument("--out", required=True, help="folder for recorded clips")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8080)
    p.add_argument("--selftest", action="store_true", help="run the checks without a browser and exit")
    p.add_argument("--workers", type=int, help="processes that draw proxy frames (default: Mundo's)")
    p.add_argument("--refined", help="refined.json of scripts/mundo/shapes.py: those objects get their finer shapes")
    p.add_argument(
        "--free",
        nargs=4,
        action="append",
        metavar=("ID", "MASS", "FRICTION", "RESTITUTION"),
        help="an object that moves (kg, friction, bounciness 0-1); repeat for more; default: " + ", ".join(FREE),
    )
    args = p.parse_args()
    refined = json.loads(Path(args.refined).read_text()) if args.refined else None
    free = {i: (float(m), float(f), float(e)) for i, m, f, e in args.free} if args.free else None
    world, out = World(Scene.load(args.world), refined, free), Path(args.out)
    if args.selftest:
        raise SystemExit(selftest(world, out, args.workers))
    serve(world, out, args.host, args.port)


if __name__ == "__main__":
    main()
