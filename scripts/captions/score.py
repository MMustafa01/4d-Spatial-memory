#!/usr/bin/env python3
"""Caption test, step 5: what each captioner gets right (laptop or Marvin; Python standard library only).

  python3 score.py <set folder> [--ratings ratings.json]

Cases (cases.csv): a caption counts as right if it contains an accepted word and none of the rejected ones; both word
lists were written on 30 Dec 2026, before any new caption existed. Random objects: only from the blind ratings of
make_rating_page.py, against DAAAM's saved caption of the same object.

Rule, written on 30 Dec 2026 as well. A captioner is WORTH building into the pipeline if
  1. it repairs at least a third of the QA questions behind the cases (6 of 18) more than DAM-3B asked again does on
     average. A question counts with the share of its objects that are captioned right, so the 7 false traffic lights
     of sequence 6 count as one question, not as 7. (The cases were picked because DAAAM's caption was wrong, so a
     second try alone repairs some of them.) And
  2. on the random objects it does not break what worked: right -> wrong in at most 5 % of the objects, and no more
     often than wrong -> right.
Sequences 0, 3 and 4 are for changing prompts; 6, 16, 21 and 22 are only for the final comparison. If a prompt was
changed after seeing results, use --seqs 6 16 21 22.
"""
import argparse
import csv
import json
import re
from pathlib import Path
from statistics import mean

NEEDED, MAX_BROKEN = 1 / 3, 0.05


def is_right(case, caption):
    t = caption.lower()
    return bool(re.search(case["accept"], t)) and not (case["reject"] and re.search(case["reject"], t))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("set", type=Path)
    p.add_argument("--ratings", type=Path)
    p.add_argument("--cases", type=Path, default=Path(__file__).with_name("cases.csv"))
    p.add_argument("--seqs", type=int, nargs="+")
    p.add_argument("--show", action="store_true", help="print every caption of every case")
    a = p.parse_args()
    items = {i["key"]: i for i in json.loads((a.set / "items.json").read_text()) if not a.seqs or i["seq"] in a.seqs}
    runs = {f.stem: json.loads(f.read_text()) for f in sorted((a.set / "captions").glob("*.json"))}
    caps = {"daaam": {k: i["caption"] for k, i in items.items()}, **{n: r["captions"] for n, r in runs.items()}}
    table = {(int(c["seq"]), int(c["id"]), int(c["frame"])): c for c in csv.DictReader(a.cases.open())}
    case = {k: table[i["seq"], i["id"], i["frame"]] for k, i in items.items() if i["kind"] != "control"}
    linked = [k for k, c in case.items() if c["kind"] == "wrong" and c["question"]]
    other = [k for k, c in case.items() if c["kind"] == "wrong" and not c["question"]]
    good = [k for k, c in case.items() if c["kind"] == "right"]
    ok = {n: {k: is_right(case[k], c[k]) for k in case} for n, c in caps.items()}
    count = lambda n, keys: sum(ok[n][k] for k in keys)

    ratings = json.loads(a.ratings.read_text()) if a.ratings else {}
    again = [n for n in caps if n.startswith("dam_again")]
    ask = {}                        # (sequence, question) -> its cases
    for k in linked:
        ask.setdefault((items[k]["seq"], case[k]["question"]), []).append(k)
    repaired = lambda n: sum(count(n, ks) / len(ks) for ks in ask.values())
    luck = mean(repaired(n) for n in again) if again else None
    print(f"right captions; cases by word list, random objects by blind rating\n"
          f"{'':14}{'questions':>14}{'their cases':>14}{'other wrong':>14}{'were right':>12}{'s/caption':>11}   random objects: fixed / broken / rated")
    verdicts = []
    for n in caps:
        line = f"{n:14}{repaired(n):>8.1f} / {len(ask):<3}{count(n, linked):>8} / {len(linked):<3}{count(n, other):>8} / {len(other):<3}{count(n, good):>6} / {len(good):<3}"
        line += f"{runs[n]['seconds_per_caption']:>10.2f}" if n in runs else f"{'':>10}"
        rated = [k for k, i in items.items() if i["kind"] == "control"
                 and {ratings.get(k, {}).get(n), ratings.get(k, {}).get("daaam")} <= {"right", "wrong"}]
        fixed = sum(ratings[k][n] == "right" and ratings[k]["daaam"] == "wrong" for k in rated)
        broken = sum(ratings[k][n] == "wrong" and ratings[k]["daaam"] == "right" for k in rated)
        if rated and n != "daaam":
            line += f"   {fixed} / {broken} / {len(rated)}"
        print(line)
        if n == "daaam" or n in again or luck is None:
            continue
        gain, needed = repaired(n) - luck, NEEDED * len(ask)
        if gain < needed:
            v = "NOT WORTH IT"
        elif not rated:
            v = "rule 1 passed; rule 2 needs the ratings"
        else:
            v = "WORTH IT" if broken <= MAX_BROKEN * len(rated) and broken <= fixed else "NOT WORTH IT (breaks good captions)"
        verdicts.append(f"{n:14}{gain:+.1f} of {len(ask)} questions against DAM-3B asked again ({luck:.1f}); needed +{needed:.1f}: {v}")
    print("\n" + "\n".join(verdicts))

    print("\nper question (cases right / cases)")
    names = [n for n in caps if n not in again[1:]]
    print(f"{'':46}" + "".join(f"{n:>13}" for n in names))
    for q, ks in ask.items():
        print(f"{'seq ' + str(q[0]) + ' ' + q[1]:46.46}" + "".join(f"{count(n, ks):>9} / {len(ks)}" for n in names))
    if a.show:
        for k, c in case.items():
            print(f"\n{k}  [{c['kind']}] {c['truth']}")
            for n in caps:
                print(f"  {'+' if ok[n][k] else '-'} {n:13} {caps[n][k][:230]!r}")


if __name__ == "__main__":
    main()
