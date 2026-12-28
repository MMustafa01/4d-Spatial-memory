"""World of a recreate run that stopped with an error after at least one finished editing round.

  python scripts/mundo/finish_run.py --run <recreate run folder>

With LOOP=paper Mundo stops with "The agent ended the editing session without inspecting the scene" when the agent
has too few of its 64 tool calls left to do anything. The scene of the last round is complete and reviewed by then,
only the last step is missing. This script does that step with Mundo's own functions on the newest revision
(run/scene/editor/revision_XXX), without a new agent call, and leaves run/ as it is. Writes
  <run>/world          as recreate.py does
  <run>/finished.json  the revision used and the outcome of the last review
Not included: the invisible obstacles Mundo adds for things the agent left out (only camera planning uses them).
"""

import argparse
import json
import shutil
import tempfile
from pathlib import Path

from mundo.reconstruct.composition.compose import drop_unseen_surfaces
from mundo.reconstruct.viewer.export import export_viewer
from mundo.scene import Scene

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--run", required=True, type=Path)
out = p.parse_args().run.resolve()
scene_dir = out / "run/scene"
if (out / "world").exists():
    raise SystemExit(f"ERROR: {out / 'world'} exists")
history = json.loads((scene_dir / "review_progress.json").read_text())
last = history[-1]
revision = sorted((scene_dir / "editor").glob("revision_*"))[-1]
if int(revision.name.split("_")[1]) != last["revision"]:
    raise SystemExit(f"ERROR: the newest revision {revision.name} is not the reviewed one ({last['revision']})")
review = json.loads((scene_dir / f"interactive_review_{last['session']}/review.json").read_text())
scene = json.loads((revision / "scene.json").read_text())
drop_unseen_surfaces(scene)

with tempfile.TemporaryDirectory(dir=out) as tmp:  # what Scene.from_reconstruction reads
    tmp = Path(tmp)
    (tmp / "scene").mkdir()
    (tmp / "input").symlink_to(out / "run/input")
    (tmp / "scene/geometry.npz").symlink_to(scene_dir / "geometry.npz")
    (tmp / "scene/scene.json").write_text(json.dumps(scene))
    Scene.from_reconstruction(tmp).save(out / "world", copy_images=True)
    export_viewer(scene, out / "run/input/input.json", scene_dir / "geometry.npz", tmp / "viewer.html")
    shutil.copyfile(tmp / "viewer.html", out / "world/viewer.html")
record = dict(revision=last["revision"], rounds=len(history), calls=last["calls"], status=review["status"], issues=review["issues"])
(out / "finished.json").write_text(json.dumps(record, indent=1))
print(f"{len(scene['objects'])} objects from {revision.name}, last review: {review['status']} -> {out / 'world'}")
