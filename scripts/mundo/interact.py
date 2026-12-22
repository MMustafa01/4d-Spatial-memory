"""Mundo's code-driven physical simulation (stage (b) of the paper), without the video model.

  python scripts/mundo/interact.py --world <proxy world> --sam3 <SAM 3 folder> --out <folder> --instruction "..."

Runs Mundo's examples/interact/simulation.run, as `python -m examples.interact` does:
  actions   the agent (Claude Code) reads the instruction and writes which objects are set free, with their mass,
            friction, restitution and start velocities, and the fixtures they may touch
  shapes    each of those objects and fixtures is upgraded from its box to finer geometry (model_shapes)
  execute   MuJoCo runs the program; the agent sees the result and accepts it or revises the actions (3 executions)
Then it stops: `python -m examples.interact` goes on to the video model, whose weights (~90 GB) are not on this
machine. Mundo itself is not changed. One thing is added: the last execution is recorded, so that it is written even
when the agent cannot make the instruction work and Mundo refuses the result.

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

from mundo import FPS, frames_for
from mundo.agents import make_agent
from mundo.proxy.video import encode_preview
from mundo.scene import Scene

from examples.interact import camera, simulation
from examples.interact.writer import Writer


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--world", required=True, help="proxy world folder (scene.json, views.json, views.npz)")
    p.add_argument("--sam3", required=True, help="SAM 3 folder (hf download facebook/sam3)")
    p.add_argument("--out", required=True, help="output folder")
    p.add_argument("--instruction", required=True, help="what should happen, in one sentence")
    p.add_argument("--chunks", type=int, default=1, help="length: 124 frames, 90 more for each further chunk")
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
    tick, refused = time.monotonic(), None
    try:
        sim, actions, (c2w, K), record = simulation.run(
            scene, args.instruction, Writer(agent), args.sam3, frames / FPS, None, args.device
        )
    except RuntimeError as error:
        if not last:
            raise
        refused, sim, actions = str(error), last["sim"], last["actions"]
        record = dict(instruction=args.instruction)
        movers = [m["id"] for m in sim["spec"]["moving"]]
        others = [o["id"] for o in scene.proxy["objects"] if o["id"] not in movers and not simulation.is_structure(o)]
        c2w, K, _ = camera.watch(scene, sim, movers, others, frames)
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
        print(f"REFUSED by Mundo after the last execution: {refused}", flush=True)
    print(f"{len(agent.calls)} agent calls, {time.monotonic() - tick:.0f} s -> {out}", flush=True)


if __name__ == "__main__":
    main()
