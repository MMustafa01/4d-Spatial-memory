"""Mundo's code-driven physical simulation (stage (b) of the paper), without the video model.

  python scripts/mundo/interact.py --world <proxy world> --sam3 <SAM 3 folder> --out <folder> --instruction "..."

Runs Mundo's examples/interact/simulation.run, as `python -m examples.interact` does:
  actions   the agent (Claude Code) reads the instruction and writes which objects are set free, with their mass,
            friction, restitution and start velocities, and the fixtures they may touch
  shapes    each of those objects and fixtures is upgraded from its box to finer geometry (model_shapes)
  execute   MuJoCo runs the program; the agent sees the result and accepts it or revises the actions (3 executions)
Then it stops: `python -m examples.interact` goes on to the video model, whose weights (~90 GB) are not on this
machine. Mundo itself is not changed. Two things are added:
- the last execution is recorded, so that it is written even when Mundo refuses the result or fails after it;
- --overview: a fixed camera high above the furniture instead of the one Mundo places. Mundo looks for one pose that
  frames the whole action, and finds none when the moving objects are spread across a room (it then fails with
  "Number of processes must be at least 1"); run() takes your own cameras, as `python -m examples.interact
  --trajectory` does.

Writes to out/:
  proxy.mp4          proxy frames, seen by the fixed camera Mundo places to watch the action
  interaction.json   instruction, the agent's actions of every execution, problems, simulation summary and timeline
  refined.json       finer shapes of the objects and fixtures ({id: {'parts': [...]}}), for the viewer's REFINED=
  free.txt           the objects set free, "id mass friction restitution" per line, for the viewer's FREE=
  agent/, agent_calls.json   every agent call: prompt, pictures, answer, time and tokens
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from mundo import FPS, frames_for
from mundo.agents import make_agent
from mundo.proxy.video import encode_preview
from mundo.scene import Scene
from mundo.trajectory.plan import look_c2w, target_K

from examples.interact import camera, simulation
from examples.interact.writer import Writer


def overview(scene, frames, hfov=90.0):
    """(c2w [frames, 4, 4], K): a fixed camera at 80% of the room height, 1 m behind the centre of the furniture in the
    direction the first photo looks, looking down at that centre."""
    boxes = [o for o in scene.proxy["objects"] if not simulation.is_structure(o)]
    lo = np.min([np.asarray(o["translation"]) - np.asarray(o["scale"]) / 2 for o in boxes], 0)
    hi = np.max([np.asarray(o["translation"]) + np.asarray(o["scale"]) / 2 for o in boxes], 0)
    centre = np.array([(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, 0.0])
    ceilings = [o["translation"][2] for o in scene.proxy["objects"] if o.get("category") == "ceiling"]
    forward = np.asarray(scene.c2w[0][:3, 2], float) * [1, 1, 0]
    eye = centre - forward / max(np.linalg.norm(forward), 1e-6) + [0, 0, 0.8 * (min(ceilings) if ceilings else 3.0)]
    return np.repeat(look_c2w(eye[None], (centre - eye)[None]), frames, 0), target_K(hfov)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--world", required=True, help="proxy world folder (scene.json, views.json, views.npz)")
    p.add_argument("--sam3", required=True, help="SAM 3 folder (hf download facebook/sam3)")
    p.add_argument("--out", required=True, help="output folder")
    p.add_argument("--instruction", required=True, help="what should happen, in one sentence")
    p.add_argument("--chunks", type=int, default=1, help="length: 124 frames, 90 more for each further chunk")
    p.add_argument("--overview", action="store_true", help="fixed camera above the room, not the one Mundo places")
    p.add_argument("--model", default="claude-opus-5-5")
    p.add_argument("--effort", default="medium")
    p.add_argument("--device", default="cuda:0")
    args = p.parse_args()

    scene, out = Scene.load(args.world), Path(args.out)
    if (out / "agent").exists():
        raise SystemExit(f"{out / 'agent'} exists: use a new --out folder (every agent call keeps its own record)")
    out.mkdir(parents=True, exist_ok=True)
    frames = frames_for(args.chunks)

    # record every execution: the last one is kept even when run() refuses the result
    last, execute = {}, simulation.execute

    def recorded(scene, actions, refined, duration):
        sim, problems = execute(scene, actions, refined, duration)
        last.update(sim=sim, actions=actions, problems=problems)
        return sim, problems

    simulation.execute = recorded

    agent = make_agent(out / "agent", dict(backend="claude", model=args.model, effort=args.effort))
    cameras = overview(scene, frames) if args.overview else None
    tick, refused = time.monotonic(), None
    try:
        sim, actions, (c2w, K), record = simulation.run(
            scene, args.instruction, Writer(agent), args.sam3, frames / FPS, cameras, args.device
        )
    except Exception as error:  # refused by Mundo, or failed after an execution: keep the last execution
        if not last:
            raise
        refused, sim, actions = f"{type(error).__name__}: {error}", last["sim"], last["actions"]
        record = dict(instruction=args.instruction)
        if cameras:
            c2w, K = cameras
        else:
            movers = [m["id"] for m in sim["spec"]["moving"]]
            others = [o["id"] for o in scene.proxy["objects"] if o["id"] not in movers and not simulation.is_structure(o)]
            try:
                c2w, K, _ = camera.watch(scene, sim, movers, others, frames)
            except Exception:
                c2w, K = overview(scene, frames)
    finally:
        (out / "agent_calls.json").write_text(json.dumps(agent.calls, indent=1))

    encode_preview(simulation.render(sim, c2w, K), out / "proxy.mp4")
    segments = simulation.timeline(sim, scene, c2w, frames / FPS)
    (out / "interaction.json").write_text(
        json.dumps(
            dict(record, actions=actions, problems=last["problems"], refused=refused, summary=sim["summary"], timeline=segments),
            indent=1,
            default=str,
        )
    )
    (out / "refined.json").write_text(json.dumps(sim["spec"]["refined"], indent=1))
    moving = sim["spec"]["moving"]
    (out / "free.txt").write_text("".join(f"{m['id']} {m['mass']} {m['friction']} {m['restitution']}\n" for m in moving))

    print(f"plan: {actions['plan']}", flush=True)
    print(f"set free: {', '.join(m['id'] for m in moving)}", flush=True)
    print(f"finer shapes: {', '.join(sim['spec']['refined'])}", flush=True)
    if refused:
        print(f"NOT ACCEPTED, last execution written: {refused}", flush=True)
    print(f"{len(agent.calls)} agent calls, {time.monotonic() - tick:.0f} s -> {out}", flush=True)


if __name__ == "__main__":
    main()
