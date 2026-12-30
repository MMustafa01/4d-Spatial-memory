#!/usr/bin/env python3
"""Caption test: a page to judge captions without knowing which model wrote them.

  python3 make_rating_page.py <set folder> [--conditions daaam dam_again_0 ...] [--kinds control]

Writes <set folder>/rating/: open index.html in a browser, judge, press "Save". Each object shows the image with the
outline, the enlarged crop and its captions in random order; identical captions are shown once. The page does not say
which model wrote which caption, not even in the saved file; rating/key.json knows. After saving:
  python3 make_rating_page.py <set folder> --decode ~/Downloads/ratings_raw.json    -> <set folder>/ratings.json
"""
import argparse
import html
import json
import random
from pathlib import Path

PAGE = """<!doctype html><html lang="en"><meta charset="utf-8"><title>Caption rating</title>
<style>
body{font:16px/1.45 system-ui,sans-serif;margin:0 auto;max-width:1250px;padding:16px;background:#fafafa;color:#1a1a1a}
.item{border-top:2px solid #ccc;padding:16px 0}.pics{display:flex;gap:12px;align-items:flex-start}.pics img{max-height:400px;max-width:60%}
.cap{display:flex;gap:12px;align-items:center;margin:8px 0;padding:8px;background:#fff;border:1px solid #ddd;border-radius:6px}
.cap p{margin:0;flex:1}label{white-space:nowrap;padding:4px 6px;cursor:pointer}
#bar{position:sticky;top:0;background:#fafafa;padding:10px 0;border-bottom:1px solid #ccc;z-index:1}button{font:inherit;padding:6px 14px}
</style>
<div id="bar"><b id="n"></b> <button id="save">Save</button>
<span>right = the object is named correctly and nothing important is made up. Colour or shape details do not matter.</span></div>
__ITEMS__
<script>
const KEY = "caption-rating-__ID__", A = JSON.parse(localStorage.getItem(KEY) || "{}");
const total = document.querySelectorAll(".cap").length;
const show = () => document.getElementById("n").textContent = Object.keys(A).length + " / " + total;
document.querySelectorAll("input").forEach(i => {
  if (A[i.name] === i.value) i.checked = true;
  i.onchange = () => { A[i.name] = i.value; localStorage.setItem(KEY, JSON.stringify(A)); show(); };
});
document.getElementById("save").onclick = () => {
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([JSON.stringify(A)], {type: "application/json"}));
  a.download = "ratings_raw.json"; a.click();
};
show();
</script></html>"""


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("set", type=Path)
    p.add_argument("--conditions", nargs="+", default=["daaam", "dam_again_0", "dam_video", "qwen_full", "qwen_multi"])
    p.add_argument("--kinds", nargs="+", default=["control"], help="control, wrong, right")
    p.add_argument("--decode", type=Path, help="ratings_raw.json saved by the page")
    a = p.parse_args()
    out = a.set / "rating"
    if a.decode:
        key, raw = json.loads((out / "key.json").read_text()), json.loads(a.decode.read_text())
        got = {}
        for name, answer in raw.items():
            for condition in key[name]["conditions"]:
                got.setdefault(key[name]["item"], {})[condition] = answer
        (a.set / "ratings.json").write_text(json.dumps(got, indent=1))
        print(f"{len(raw)} of {len(key)} captions judged -> {a.set / 'ratings.json'}")
        return

    import cv2                      # not needed for --decode
    from views import crop_view, full_view
    items = [i for i in json.loads((a.set / "items.json").read_text()) if i["kind"] in a.kinds]
    caps = {n: None if n == "daaam" else json.loads((a.set / "captions" / f"{n}.json").read_text())["captions"]
            for n in a.conditions}
    rng = random.Random(1)
    rng.shuffle(items)
    (out / "img").mkdir(parents=True, exist_ok=True)
    key, blocks = {}, []
    for n, it in enumerate(items):
        d = a.set / "items" / it["key"]
        img, mask = cv2.imread(str(d / "full.png")), cv2.imread(str(d / "mask.png"), cv2.IMREAD_GRAYSCALE)
        cv2.imwrite(str(out / "img" / f"{n}_full.jpg"), full_view(img, mask))
        cv2.imwrite(str(out / "img" / f"{n}_crop.jpg"), crop_view(img, mask))
        by_text = {}
        for c in a.conditions:
            by_text.setdefault(it["caption"] if c == "daaam" else caps[c][it["key"]], []).append(c)
        texts = list(by_text)
        rng.shuffle(texts)
        rows = []
        for m, t in enumerate(texts):
            name = f"{n}_{m}"
            key[name] = dict(item=it["key"], conditions=by_text[t])
            radios = "".join(f'<label><input type="radio" name="{name}" value="{v}"> {v}</label>' for v in ("right", "wrong", "unsure"))
            rows.append(f'<div class="cap"><p>{html.escape(t)}</p>{radios}</div>')
        blocks.append(f'<div class="item"><b>{n + 1}</b><div class="pics"><img loading="lazy" src="img/{n}_full.jpg">'
                      f'<img loading="lazy" src="img/{n}_crop.jpg"></div>{"".join(rows)}</div>')
    (out / "key.json").write_text(json.dumps(key, indent=1))
    page = PAGE.replace("__ITEMS__", "\n".join(blocks)).replace("__ID__", a.set.resolve().name)
    (out / "index.html").write_text(page)
    print(f"{len(items)} objects, {len(key)} captions to judge: {out / 'index.html'}")


if __name__ == "__main__":
    main()
