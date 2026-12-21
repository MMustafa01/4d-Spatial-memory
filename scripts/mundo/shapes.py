"""Finer shapes for some objects of a Mundo proxy world, with Mundo's own Shapes step (examples/interact).

  python scripts/mundo/shapes.py --world Mundo/examples/assets/office/world --out <folder> \\
      --sam3 <SAM 3 folder> --object monitor_central "computer monitor" free --object desk_left desk fixed

For each object, SAM 3 outlines it in the photos, the agent (Claude Code) writes it as a few boxes, cylinders and
cones, a tool fits them to the outlines, and the agent corrects them once against the photos
(examples/interact/simulation.py: model_shapes). Nothing of Mundo is changed: this file only calls it.

Writes out/refined.json ({id: {'parts': [...]}}, what Mundo's dynamics.compile_model takes as spec['refined']; the
viewer reads it with --refined), out/agent_calls.json (time and token usage of every agent call) and keeps the
agent's prompts, pictures and answers in out/agent/.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from mundo.agents import make_agent
from mundo.scene import Scene

from examples.interact.simulation import model_shapes
from examples.interact.writer import Writer

# What an object does in the simulation, in the words Mundo's interact example gives the agent (simulation.run).
ROLES = {
    "free": "is set free: it is pushed, tipped or thrown, or other objects bump into it",
    "fixed": "stays where it is; moving objects bump into it, land on it or pass under it",
}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--world", required=True, help="proxy world folder (scene.json, views.json, views.npz)")
    p.add_argument("--out", required=True, help="output folder")
    p.add_argument("--sam3", required=True, help="SAM 3 folder (hf download facebook/sam3)")
    p.add_argument(
        "--object",
        nargs=3,
        action="append",
        required=True,
        metavar=("ID", "CONCEPT", "ROLE"),
        help="object id in scene.json, the short noun SAM 3 looks for, and free or fixed",
    )
    p.add_argument("--model", default="claude-opus-5-5")
    p.add_argument("--effort", default="medium")
    p.add_argument("--device", default="cuda:0")
    args = p.parse_args()

    scene, out = Scene.load(args.world), Path(args.out)
    known = {o["id"] for o in scene.proxy["objects"]}
    for oid, _, role in args.object:
        if oid not in known:
            raise SystemExit(f"unknown object {oid!r}; scene.json has {sorted(known)}")
        if role not in ROLES:
            raise SystemExit(f"role of {oid} must be one of {sorted(ROLES)}, not {role!r}")
    if (out / "agent").exists():
        raise SystemExit(f"{out / 'agent'} exists: use a new --out folder (every agent call keeps its own record)")
    out.mkdir(parents=True, exist_ok=True)

    agent = make_agent(out / "agent", dict(backend="claude", model=args.model, effort=args.effort))
    wanted = {oid: (concept, ROLES[role]) for oid, concept, role in args.object}
    tick = time.monotonic()
    try:
        refined = model_shapes(scene, Writer(agent), wanted, args.sam3, args.device)
    finally:
        (out / "agent_calls.json").write_text(json.dumps(agent.calls, indent=1))
    (out / "refined.json").write_text(json.dumps(refined, indent=1))
    for oid in wanted:
        parts = refined.get(oid, {}).get("parts")
        print(f"{oid}: {len(parts)} parts" if parts else f"{oid}: no shape (keeps its box)", flush=True)
    print(
        f"{len(agent.calls)} agent calls, {time.monotonic() - tick:.0f} s -> {out / 'refined.json'}",
        flush=True,
    )


if __name__ == "__main__":
    main()
