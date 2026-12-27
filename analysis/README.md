# Where can a per-window perception controller matter? (CODa)

Reads DAAAM outputs and CODa poses only; DAAAM itself is untouched. Runs on the laptop with system
Python (numpy, scipy ≥ 1.9 for `milp`, matplotlib, PyYAML). Run from the repository root.

| Step | Script | Input | Output | Runtime |
|---|---|---|---|---|
| A | `a_pose_screen.py` | poses of the 7 OC-NaVQA sequences (0, 3, 4, 6, 16, 21, 22; `--seqs 0-22` for all) | `results/a/summary.{csv,md}`, `results/a/windows/seq<n>.csv` | ~1.5 min |
| B | `b_seq0_headroom.py` | seq 0 run `corrections.yaml` + seq 0 pose timestamps | `results/b/*` | ~15–25 min (integer programs) |
| B | `plot_recall.py` | `results/b` | `results/b/recall_vs_frames.png` | seconds |
| C | `c_segments.py` | `results/a/windows`, B's `new_objects_per_window.csv` | `results/c/segments.csv` | seconds |
| D | `d_run_matching.py` | DAAAM `dsg.json` of two runs on the same bag (+ poses for t0 and the position check) | `windows.csv`, `pairs.csv`, `summary.json` | seconds |

```
python3 analysis/a_pose_screen.py --overview-dir ../overview --out analysis/results/a
python3 analysis/b_seq0_headroom.py --overview-dir ../overview --out analysis/results/b \
    --run-out /media/syed-mustafa/SSD256/daaam_runs/20261208_1840_seq0_29561311/output/coda/out_20261208_184144
python3 analysis/plot_recall.py analysis/results/b
python3 analysis/c_segments.py --windows-dir analysis/results/a/windows --out analysis/results/c \
    --new-objects 0:analysis/results/b/new_objects_per_window.csv
```

D matches two runs' objects by 3D centroid (one-to-one) and reports recall per 12-s window of sequence
time, both ways, with a go/no-go for the lookup-table noise check (median per-window recall ≥ 0.9).
Noise check on the seq 3 split (run folders copied to the laptop; the script finds `output/coda/out_*/dsg.json`):
```
python3 analysis/d_run_matching.py --run-a <run1> --run-b <run2> --label-a run1 --label-b run2 \
    --seq 3 --start-frame 9400 --overview-dir ../overview --out analysis/results/d/seq3_noise
```
Don't use run 29561311 as either side for background objects: its background positions are wrong
(22 % behind the robot; the script warns). Calibration of `--max-dist` is in the script's docstring.

Match tolerance: with `--seq`, a pair matches within min(2 m, 1 m + 0.05 × range), range = the objects'
distance from the robot at their closest observation (stereo depth gets worse with range).
`--range-slope 0` gives the fixed `--max-dist`. Noise check results (27 Dec 2026, seq 3 split, Marvin A40):
1× pair 29652401/29721914 0.60 (no-go: the runs share only 23 % of frames); 0.25× pair 29724030/31 0.904
(go, just). The slope was read off the 0.25× pair, so confirm it on an independent pair.

Pose source: `--overview-dir` reads `overview/seq<n>/frames.csv` (written by `scripts/sequence_overview.py`
from `poses/dense_global`; 1 mm / 0.1° precision). `--poses-dir` reads raw CODa `poses/` instead and
takes precedence. Overlap is measured against the previous sequence on the same route among the sequences given
(QA default: 3 vs 0, 4 vs 3, 21 vs 16, 22 vs 6). For all sequences: seq 20 has no overview and needs
`--poses-dir`; CODa has no `dense_global` for 8, 14, 15, so their overlap is n/a.

`meta/coda_locations.json`: CODa devkit `helpers/helper_utils/locations.json` (commit in `meta/coda_locations.SOURCE`).

Every threshold is a command-line parameter (`--help`). Caveats are in each script's docstring; the main
one: B's simulator keeps track identities across skipped frames, so it overstates what skipping keeps.

## Seq 3 QA segment (frames 9400–11799) for fast development runs

| Script | What | Output |
|---|---|---|
| `qa_segment.py` | OC-NaVQA questions with all evidence inside the segment; questions asked after the segment re-timed to its last frame (prefix, location, time answers) | `results/seq3_segment/segment_questions.{json,csv}` |
| `eval_navqa_segment.py` | DAAAM's `eval_navqa.py`, unchanged, pointed at the segment question file and a separate results folder (run inside the image) | eval JSONs in `--out` |
| `../scripts/make_coda_segment.py` | CODa folder in which the segment is a complete sequence (renumbered hard links, cut timestamps, full poses), because DAAAM-ROS's loader indexes by list position and its frame-range args are buggy | segment folder + `SEGMENT_INFO.txt` |

```
python3 analysis/qa_segment.py --seq 3 --frames 9400-11799 --out analysis/results/seq3_segment \
    --daaam-data DAAAM/data --overview-dir ../overview
```
Plan: `~/.claude/plans/give-it-to-me-synchronous-cat-*.md` (laptop).
