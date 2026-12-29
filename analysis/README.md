# Where can a per-window perception controller matter? (CODa)

Reads DAAAM outputs and CODa poses only; DAAAM itself is untouched. Runs on the laptop with system
Python (numpy, scipy ≥ 1.9 for `milp`, matplotlib, PyYAML). Run from the repository root.

| Step | Script | Input | Output | Runtime |
|---|---|---|---|---|
| A | `a_pose_screen.py` | poses of the 7 OC-NaVQA sequences (0, 3, 4, 6, 16, 21, 22; `--seqs 0-22` for all) | `results/a/summary.{csv,md}`, `results/a/windows/seq<n>.csv` | ~1.5 min |
| B1 | `b_seq0_headroom.py` | seq 0 run `corrections.yaml` + seq 0 pose timestamps | `results/b/*` | ~15–25 min (integer programs) |
| B2 | `plot_recall.py` (only plots B1's numbers) | `results/b` | `results/b/recall_vs_frames.png` | seconds |
| C | `c_segments.py` | `results/a/windows`, B1's `new_objects_per_window.csv` | `results/c/segments.csv` | seconds |

```
python3 analysis/a_pose_screen.py --overview-dir ../overview --out analysis/results/a
python3 analysis/b_seq0_headroom.py --overview-dir ../overview --out analysis/results/b \
    --run-out /media/syed-mustafa/SSD256/daaam_runs/20261208_1840_seq0_29561311/output/coda/out_20261208_184144
python3 analysis/plot_recall.py analysis/results/b
python3 analysis/c_segments.py --windows-dir analysis/results/a/windows --out analysis/results/c \
    --new-objects 0:analysis/results/b/new_objects_per_window.csv
```

Pose source: `--overview-dir` reads `overview/seq<n>/frames.csv` (written by `scripts/sequence_overview.py`
from `poses/dense_global`; 1 mm / 0.1° precision). `--poses-dir` reads raw CODa `poses/` instead and
takes precedence. Overlap is measured against the previous sequence on the same route among the sequences given
(QA default: 3 vs 0, 4 vs 3, 21 vs 16, 22 vs 6). For all sequences: seq 20 has no overview and needs
`--poses-dir`; CODa has no `dense_global` for 8, 14, 15, so their overlap is n/a.

`meta/coda_locations.json`: CODa devkit `helpers/helper_utils/locations.json` (commit in `meta/coda_locations.SOURCE`).

Every threshold is a command-line parameter (`--help`). Caveats are in each script's docstring; the main
one: B1's simulator keeps track identities across skipped frames, so it overstates what skipping keeps.

## Other results folders

Outputs copied to the laptop. Their scripts are not on `main` yet (30 Dec 2026), and these folders are ignored by git (`.gitignore`).

| Folder | What | Made by |
|---|---|---|
| `results/d/<run a>_vs_<run b>/`, `results/d/seq3_*noise*/` | objects of two seq 3 runs matched by 3D position: run-to-run noise, ROS vs no-ROS runner, stride 2 / stride 4 / FastSAM-s vs the reference run (`windows.csv`, `pairs.csv`, `summary.json`) | `analysis/d_run_matching.py`, branch `feature/run-matching` |
| `results/any4d/smoke_*/` | Any4D check on a few seq 3 frames: does it run, time, GPU memory | `scripts/any4d/smoke.py`, branch `feature/any4d-signal` |
| `results/any4d/signal_*/` | Any4D scene-flow size per frame pair, at gaps of 3 and 10 frames | `scripts/any4d/flow_signal.py`, same branch |
| `results/any4d/compare_seq3/` | rank correlation of that signal and of the robot's motion with the objects lost per window in `results/d` (20 windows) | script not in the repository |
| `results/sam3/*/` | SAM 3.1 masklet test on 300 seq 3 frames, one pass per class: time, GPU memory, objects | `scripts/sam3/masklets.py`, branch `feature/sam3-masklets` |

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
