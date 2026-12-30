#!/usr/bin/env python3
"""Test of the caption test's own code, without a GPU, models or data:  python3 scripts/captions/test_captions.py

Builds two small fake sequences, then runs build_set, run_vlm (against a fake server in this process), the rating page
and score, and checks what they write. track_context.py and run_dam.py need the models and are not covered.
Needs numpy, opencv, yaml, openai.
"""
import csv
import json
import os
import re
import subprocess
import sys
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import cv2
import numpy as np
import yaml

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
import build_set                                                                    # noqa: E402
import score                                                                        # noqa: E402

SEEN = []                       # number of images per request


class Fake(BaseHTTPRequestHandler):
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        content = body["messages"][0]["content"]
        SEEN.append(sum(c["type"] == "image_url" for c in content))
        assert body["temperature"] == 0 and "outlined" in content[-1]["text"]
        out = json.dumps(dict(id="x", object="chat.completion", created=0, model=body["model"], choices=[dict(
            index=0, finish_reason="stop", message=dict(role="assistant", content="An elevator door <b>."))],
            usage=dict(prompt_tokens=10, completion_tokens=5, total_tokens=15))).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(out)))
        self.end_headers()
        self.wfile.write(out)

    def log_message(self, *args):
        pass


def fake_run(tmp, seq, n_frames=60):
    """60 grey images; captions in images 2, 30 and 58; object 1 whole, 2 whole, 3 half covered by 4;
    object 2 is captioned again in image 58, which overwrites its crop with one of another size"""
    rng = np.random.default_rng(seq)
    w = tmp / f"runs/x_seq{seq}_noros_{build_set.BASELINE[seq]}/output/coda/out_1/out_2/worker_GroundingWorker-0"
    for d in ("grounding_annotations", "grounding_images_plain", "grounding_images_masks_only", "object_images"):
        (w / d).mkdir(parents=True)
    raw = tmp / f"raw/seq{seq}"
    (raw / f"2d_rect/cam0/{seq}").mkdir(parents=True)
    (raw / "timestamps").mkdir()
    times = 1000 + np.arange(n_frames) * 0.1
    np.savetxt(raw / f"timestamps/{seq}.txt", times, fmt="%.6f")
    imgs = [cv2.resize(rng.integers(0, 255, (8, 10, 3), np.uint8), (200, 160), interpolation=cv2.INTER_CUBIC) for _ in times]
    for f, im in enumerate(imgs):
        cv2.imwrite(str(raw / f"2d_rect/cam0/{seq}/2d_rect_cam0_{seq}_{f}.png"), im)
    for n, f in enumerate((2, 30, 58)):
        base, ids = f"grounding_{times[f]:.6f}_{n:06d}", np.zeros((160, 200), np.uint16)
        ids[20:60, 20:50] = 4 * n + 1
        ids[100:150, 120:190] = 4 * n + 2
        ids[20:60, 100:140] = 4 * n + 3
        ids[20:60, 120:160] = 4 * n + 4
        for k, size in ((1, (40, 30)), (2, (50, 70)), (3, (40, 40)), (4, (40, 40))):
            cv2.imwrite(str(w / f"object_images/{4 * n + k:05d}.jpg"), np.zeros((*size, 3), np.uint8))
        if f == 58:
            ids[100:130, 20:50] = 2
            cv2.imwrite(str(w / "object_images/00002.jpg"), np.zeros((30, 30, 3), np.uint8))
        cv2.imwrite(str(w / f"grounding_images_plain/{base}.jpg"), imgs[f])
        cv2.imwrite(str(w / f"grounding_images_masks_only/{base}.png"), ids)
        anns = [dict(semantic_id=-1, description="a street", is_full_image=True)]
        anns += [dict(semantic_id=4 * n + k, description=f"A grey door {k}.", is_full_image=False) for k in (1, 2, 3, 4)]
        anns += [dict(semantic_id=2, description="A grey door again.", is_full_image=False)] if f == 58 else []
        (w / f"grounding_annotations/{base}.yaml").write_text(yaml.safe_dump(dict(timestamp=float(times[f]), annotations=anns)))


def run(script, *args, **env):
    r = subprocess.run([sys.executable, str(HERE / script), *map(str, args)], capture_output=True, text=True, env={**os.environ, **env})
    assert r.returncode == 0, f"{script}: {r.stdout}{r.stderr}"
    return r.stdout


def main():
    # the word lists themselves: valid, and one line per object
    rows = list(csv.DictReader((HERE / "cases.csv").open()))
    assert len({(c["seq"], c["id"], c["frame"]) for c in rows}) == len(rows)
    for c in rows:
        assert c["kind"] in ("wrong", "right") and int(c["seq"]) in build_set.BASELINE and c["accept"], c
        re.compile(c["accept"]), re.compile(c["reject"])
    lift = next(c for c in rows if c["truth"] == "elevator door")
    assert score.is_right(lift, "Silver ELEVATOR doors") and not score.is_right(lift, "A metallic door")

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        for s in (0, 4):
            fake_run(tmp, s)
        cases = tmp / "cases.csv"
        cases.write_text("seq,id,frame,kind,question,truth,accept,reject\n0,2,2,wrong,lifts,elevator,elevator,\n"
                         "4,5,30,wrong,lifts,elevator,elevator,\n4,6,30,wrong,lifts,elevator,elevator,\n4,9,58,right,,door,door,window\n")
        out = tmp / "set"
        text = run("build_set.py", "--runs", tmp / "runs", "--raw", tmp / "raw", "--out", out, "--cases", cases,
                   "--controls", 4, "--seqs", 0, 4)
        assert text.count("NOTE") == 1 and "NOTE: case 0/2 f2: no crop of this moment" in text, text
        print(text, end="")
        items = json.loads((out / "items.json").read_text())
        assert len(items) == 12 and all(i["id"] % 4 != 3 for i in items), "covered objects must be left out"
        assert not [i for i in items if i["kind"] == "control" and (i["id"], i["frame"]) == (2, 2)], "cannot be checked"
        for i in items:
            f = i["ctx_frames"]
            assert f[i["key_idx"]] == i["frame"] and len(f) == 8 and min(f) >= 0 and max(f) < 60 and set(np.diff(f)) == {4}, i
        # stand-in for track_context.py: the object is found in the key image and in two more
        for i in items:
            (out / "items" / i["key"] / "ctx_mask").mkdir()
            m = cv2.imread(str(out / "items" / i["key"] / "mask.png"), 0)
            for k in range(8):
                cv2.imwrite(str(out / "items" / i["key"] / f"ctx_mask/{k}.png"), m if k in (i["key_idx"], (i["key_idx"] + 1) % 8, (i["key_idx"] + 2) % 8) else m * 0)
        server = HTTPServer(("127.0.0.1", 0), Fake)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        print(run("run_vlm.py", out, "--model", "fake", OPENAI_BASE_URL=f"http://127.0.0.1:{server.server_port}/v1", OPENAI_API_KEY="x"), end="")
        assert sorted(set(SEEN)) == [1, 2, 4] and len(SEEN) == 3 * 13, SEEN
        # stand-in for run_dam.py: right once in three tries for the case of sequence 0
        for s in range(3):
            caps = {i["key"]: "An elevator." if s == 0 and i["seq"] == 0 else "A grey door." for i in items}
            (out / f"captions/dam_again_{s}.json").write_text(json.dumps(dict(seconds_per_caption=1, captions=caps)))

        print(run("make_rating_page.py", out, "--conditions", "daaam", "dam_again_0", "qwen_full"), end="")
        page, key = (out / "rating/index.html").read_text(), json.loads((out / "rating/key.json").read_text())
        assert "qwen" not in page and "dam_" not in page and "elevator door &lt;b&gt;." in page
        assert page.count('class="cap"') == len(key) and page.count('class="item"') == 8
        control = [i["key"] for i in items if i["kind"] == "control"]
        # judge: DAAAM right everywhere except one object; Qwen wrong everywhere except that one
        raw = {n: "right" if ("daaam" in k["conditions"]) != (k["item"] == control[0]) else "wrong" for n, k in key.items()}
        (tmp / "ratings_raw.json").write_text(json.dumps(raw))
        print(run("make_rating_page.py", out, "--decode", tmp / "ratings_raw.json"), end="")
        text = run("score.py", out, "--cases", cases)
        assert "qwen_crop     +1.7 of 2 questions against DAM-3B asked again (0.3); needed +0.7: rule 1 passed" in text, text
        text = run("score.py", out, "--cases", cases, "--ratings", out / "ratings.json", "--show")
        assert "1 / 7 / 8" in text and "NOT WORTH IT (breaks good captions)" in text, text
        print(text[:text.index("\n\nper question")])
        assert "qwen_full" in run("score.py", out, "--cases", cases, "--seqs", 4)
    print("caption test code OK")


if __name__ == "__main__":
    main()
