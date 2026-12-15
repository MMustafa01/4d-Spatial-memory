# Where can a per-window perception controller matter? (CODa)

Reads DAAAM outputs and CODa poses only; DAAAM itself is untouched. Runs on the laptop with system
Python (numpy, scipy ≥ 1.9 for `milp`, matplotlib, PyYAML). Run from the repository root.

| Step | Script | Input | Output | Runtime |
|---|---|---|---|---|
| A | `a_pose_screen.py` | poses of the 7 OC-NaVQA sequences (0, 3, 4, 6, 16, 21, 22; `--seqs 0-22` for all) | `results/a/summary.{csv,md}`, `results/a/windows/seq<n>.csv` | ~1.5 min |
| B | `b_seq0_headroom.py` | seq 0 run `corrections.yaml` + seq 0 pose timestamps | `results/b/*` | ~15–25 min (integer programs) |
| B | `plot_recall.py` | `results/b` | `results/b/recall_vs_frames.png` | seconds |
| C | `c_segments.py` | `results/a/windows`, B's `new_objects_per_window.csv` | `results/c/segments.csv` | seconds |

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
one: B's simulator keeps track identities across skipped frames, so it overstates what skipping keeps.
