#!/usr/bin/env python3
"""DAAAM's own no-ROS entry point (scripts/run_pipeline.py) with a per-frame log and a frame stride.

Use: the sweep runs of the lookup-table plan (step 0). DAAAM's code is not changed: this script imports
run_pipeline.py and runs its main() unchanged, after replacing two names in that module:
  - CodaDataset by a factory that wraps it in StridedDataset (every --stride-th frame, original frame
    numbers and time stamps kept), and
  - HydraPipelineRunner by a subclass that, once DAAAM has built its orchestrator, wraps the orchestrator's
    per-frame calls (process_frame, segmentation_service.segment, tracking_service.update) to time them.

  python3 run_logged.py [--stride K] [--frame-log FILE] -- <run_pipeline.py arguments>

Per-frame log (default <DAAAM output dir>/per_frame.csv), one row per processed frame:
  frame        DAAAM's frame counter (1, 2, ...; DAAAM assigns it in process_frame)
  source_index index in the unstrided dataset (= CODa frame - segment offset)
  timestamp    the frame's time stamp (s, CODa epoch time, as in dsg.json)
  segment_ms, track_ms, process_ms   GPU-synchronised wall time of segment(), update(), and the whole of
               process_frame (segmentation + tracking + track processing + history + query trigger)
  detections   rows returned by segment(); tracks: rows returned by update()
  new_tracks   track ids never output before; gone_tracks: ids output in the previous frame but not in this
               one (BoT-SORT outputs active tracks only, so a gone track may come back)
Times include whatever else runs on the GPU at that moment, notably DAM captioning in the grounding worker
process; compare settings only on the same GPU type.

DAAAM counts its caption window (query_interval_frames) and min_obs_per_track in processed frames, so with
--stride K they span K times as much of the sequence. Analyse in sequence time (analysis/d_run_matching.py).
"""
import argparse
import atexit
import csv
import math
import os
import sys
import time
from pathlib import Path

DAAAM_ROOT = Path(os.environ.get("DAAAM_ROOT", "/opt/ros2_ws/src/daaam"))

# DAAAM's own entry point, imported at module level on purpose (bug found in job 29737355, 28 Dec 2026):
# DAAAM starts its assignment/grounding workers with multiprocessing "spawn", and a spawned child re-imports
# the __main__ script (this file) before unpickling the worker. run_pipeline imports daaam.pipeline before
# daaam.assignment; without that order the child hits a circular import (daaam.assignment.schemas ->
# daaam.pipeline -> orchestrator -> daaam.assignment.schemas) and dies, so nothing gets captioned and the
# parent hangs at exit on the dead worker's queue. Skipped only where DAAAM is absent (laptop tests).
_RP_PATH = DAAAM_ROOT / "scripts" / "run_pipeline.py"
if _RP_PATH.exists():
    sys.path.insert(0, str(_RP_PATH.parent))
    import run_pipeline as rp   # noqa: E402  (run unchanged in main())
else:
    rp = None
FIELDS = ["frame", "source_index", "timestamp", "segment_ms", "track_ms", "process_ms",
          "detections", "tracks", "new_tracks", "gone_tracks"]


class StridedDataset:
    """Every stride-th frame of a DAAAM dataset; everything else is passed through to the wrapped one."""

    def __init__(self, base, stride):
        if stride < 1:
            raise ValueError(f"stride must be >= 1, got {stride}")
        self.base, self.stride = base, stride
        self.last_source_index = None

    def __len__(self):
        return math.ceil(len(self.base) / self.stride)

    def __getitem__(self, i):
        if i < 0 or i >= len(self):
            raise IndexError(f"index {i} out of range [0, {len(self)})")
        self.last_source_index = i * self.stride
        return self.base[self.last_source_index]

    def __getattr__(self, name):   # validate(), get_camera_info(), fps, ...
        return getattr(self.base, name)


def track_ids(tracks):
    if tracks is None or len(tracks) == 0:
        return set()
    return {int(t[4]) for t in tracks}   # column 4 = track id (orchestrator._process_tracks)


class FrameLog:
    """Wraps an orchestrator's per-frame calls and writes one CSV row per processed frame."""
    instances = []

    def __init__(self, orchestrator, dataset, path, sync=None):
        self.dataset, self.sync = dataset, sync or (lambda: None)
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.file = open(self.path, "w", newline="")
        self.writer = csv.DictWriter(self.file, fieldnames=FIELDS)
        self.writer.writeheader()
        self.seen, self.prev, self.row = set(), set(), None
        atexit.register(self.close)
        FrameLog.instances.append(self)
        seg, trk = orchestrator.segmentation_service, orchestrator.tracking_service
        seg.segment = self._timed(seg.segment, "segment_ms", self._after_segment)
        trk.update = self._timed(trk.update, "track_ms", self._after_update)
        self._process = orchestrator.process_frame
        orchestrator.process_frame = self.process_frame
        self.orchestrator = orchestrator

    def _timed(self, fn, key, after):
        def wrapper(*args, **kwargs):
            self.sync(); t = time.perf_counter()
            out = fn(*args, **kwargs)
            self.sync()
            if self.row is not None:
                self.row[key] = round((time.perf_counter() - t) * 1000, 3)
                after(out)
            return out
        return wrapper

    def _after_segment(self, out):
        dets = out[0] if isinstance(out, tuple) else out
        self.row["detections"] = 0 if dets is None else len(dets)

    def _after_update(self, tracks):
        ids = track_ids(tracks)
        self.row.update(tracks=len(ids), new_tracks=len(ids - self.seen), gone_tracks=len(self.prev - ids))
        self.seen |= ids
        self.prev = ids

    def process_frame(self, frame, *args, **kwargs):
        self.row = dict(source_index=getattr(self.dataset, "last_source_index", None),
                        timestamp=getattr(frame, "timestamp", None))
        self.sync(); t = time.perf_counter()
        out = self._process(frame, *args, **kwargs)
        self.sync()
        self.row.update(frame=self.orchestrator.frame_count,
                        process_ms=round((time.perf_counter() - t) * 1000, 3))
        self.writer.writerow(self.row)
        self.file.flush()
        self.row = None
        return out

    def close(self):
        if not self.file.closed:
            self.file.close()


def cuda_sync():
    try:
        import torch
        if torch.cuda.is_available():
            return torch.cuda.synchronize
    except ImportError:
        pass
    return None


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--stride", type=int, default=1, help="process every K-th frame (default 1 = all)")
    p.add_argument("--frame-log", type=Path, help="per-frame CSV (default <output dir>/per_frame.csv)")
    a, rest = p.parse_known_args()
    if rest and rest[0] == "--":
        rest = rest[1:]

    if rp is None:
        sys.exit(f"ERROR: no {_RP_PATH} (set DAAAM_ROOT)")

    state = {}
    base_coda = rp.CodaDataset

    def strided_coda(*args, **kwargs):
        state["dataset"] = StridedDataset(base_coda(*args, **kwargs), a.stride)
        print(f"[run_logged] stride {a.stride}: {len(state['dataset'])} of {len(state['dataset'].base)} frames")
        return state["dataset"]

    class LoggedRunner(rp.HydraPipelineRunner):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            path = a.frame_log or Path(self.output_dir) / "per_frame.csv"
            self.frame_log = FrameLog(self.orchestrator, self.dataset, path, sync=cuda_sync())
            print(f"[run_logged] per-frame log: {path}")

    rp.CodaDataset = strided_coda
    rp.HydraPipelineRunner = LoggedRunner
    sys.argv = [str(DAAAM_ROOT / "scripts" / "run_pipeline.py")] + rest
    code = 0
    try:
        rp.main()
    except SystemExit as e:   # run_pipeline.py's own error exits
        code = e.code if isinstance(e.code, int) else (0 if e.code is None else 1)
    hard_exit(code)


def hard_exit(code, grace_s=30):
    """Exit without interpreter finalisation, after DAAAM has written its results.

    Jobs 29746734/35 (stride 2/4, 28 Dec 2026) wrote final_stats.json and dsg.json, then hung until the
    Slurm time limit; job 29737355 hung the same way in Py_FinalizeEx, a thread blocked writing to a
    worker's queue. multiprocessing's atexit handler joins DAAAM's non-daemon spawn workers, and queue
    feeder threads are joined at exit too. Here: flush, give the workers grace_s to end, terminate the
    rest, then os._exit (no atexit handlers, no thread joins). Our own per-frame log is closed first."""
    import multiprocessing as mp
    for f in (sys.stdout, sys.stderr):
        try:
            f.flush()
        except Exception:
            pass
    for fl in list(FrameLog.instances):
        fl.close()
    deadline = time.time() + grace_s
    for c in mp.active_children():
        c.join(max(0.0, deadline - time.time()))
    left = mp.active_children()
    for c in left:
        c.terminate()
    for c in left:
        c.join(5)
    print(f"[run_logged] exit {code} ({len(left)} worker(s) terminated after {grace_s} s)", flush=True)
    os._exit(code)


if __name__ == "__main__":
    main()
