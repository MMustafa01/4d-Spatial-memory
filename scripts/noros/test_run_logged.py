#!/usr/bin/env python3
"""Laptop test of run_logged.py without DAAAM or a GPU: StridedDataset and FrameLog on stand-ins.

  /usr/bin/python3 scripts/noros/test_run_logged.py
"""
import csv
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from run_logged import StridedDataset, FrameLog


class FakeDataset:
    def __init__(self, n):
        self.n = n
    def __len__(self):
        return self.n
    def __getitem__(self, i):
        if not 0 <= i < self.n:
            raise IndexError(i)
        return SimpleNamespace(timestamp=1000.0 + 0.1 * i, index=i)
    def validate(self):
        return True


class FakeOrchestrator:
    """Same call pattern as PipelineOrchestrator.process_frame: segment, then update."""
    def __init__(self, tracks_per_frame):
        self.frame_count = 0
        self.tracks_per_frame = tracks_per_frame
        self.segmentation_service = SimpleNamespace(segment=lambda img: (np.zeros((len(img), 6)), []))
        self.tracking_service = SimpleNamespace(update=self._update)
    def _update(self, dets, img):
        ids = self.tracks_per_frame[self.frame_count - 1]
        return np.array([[0, 0, 1, 1, i, 0.9, 0, 0] for i in ids]) if ids else np.zeros((0, 8))
    def process_frame(self, frame):
        self.frame_count += 1
        dets, masks = self.segmentation_service.segment([0] * (3 + self.frame_count))
        self.tracking_service.update(dets, None)
        return "label", "color"


def main():
    d = StridedDataset(FakeDataset(10), 3)
    assert len(d) == 4 and [d[i].index for i in range(4)] == [0, 3, 6, 9]
    assert d.validate() and d.last_source_index == 9
    try:
        d[4]; raise AssertionError("no IndexError")
    except IndexError:
        pass
    assert len(StridedDataset(FakeDataset(10), 1)) == 10 and len(StridedDataset(FakeDataset(9), 4)) == 3

    tracks = [[1, 2], [1, 2, 3], [2, 3], [], [2, 4]]
    orch = FakeOrchestrator(tracks)
    data = StridedDataset(FakeDataset(10), 2)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "per_frame.csv"
        log = FrameLog(orch, data, path)
        for i in range(len(data)):
            assert orch.process_frame(data[i]) == ("label", "color")
        log.close()
        rows = list(csv.DictReader(open(path)))
    assert [int(r["frame"]) for r in rows] == [1, 2, 3, 4, 5]
    assert [int(r["source_index"]) for r in rows] == [0, 2, 4, 6, 8]
    assert [float(r["timestamp"]) for r in rows] == [1000.0, 1000.2, 1000.4, 1000.6, 1000.8]
    assert [int(r["detections"]) for r in rows] == [4, 5, 6, 7, 8]
    assert [int(r["tracks"]) for r in rows] == [2, 3, 2, 0, 2]
    assert [int(r["new_tracks"]) for r in rows] == [2, 1, 0, 0, 1]
    assert [int(r["gone_tracks"]) for r in rows] == [0, 0, 1, 2, 0]
    assert all(float(r[k]) >= 0 for r in rows for k in ("segment_ms", "track_ms", "process_ms"))
    # captioner wait: 6 records queued at the start, one leaves every 50 ms; the limit is 2, the end drains to 0
    class Q:
        def __init__(self, n=0): self.n, self.t0 = n, None
        def qsize(self):
            self.t0 = self.t0 or _t.time()
            return max(0, self.n - int((_t.time() - self.t0) / 0.05))
    import time as _t
    orch = FakeOrchestrator([[1], [1]])
    orch.assignment_task_queue, orch.selected_groups_queue, orch.query_group_queue = Q(), Q(), Q(6)
    data = StridedDataset(FakeDataset(2), 1)
    with tempfile.TemporaryDirectory() as tmp:
        log = FrameLog(orch, data, Path(tmp) / "f.csv", max_queue=2)
        log.drain.__func__.__defaults__ = (0.2, 0.02, 5)
        orch.process_frame(data[0])
        assert orch.query_group_queue.qsize() <= 2 and 0.15 < log.waited_s < 1, log.waited_s
        orch.process_frame(data[1])
        assert orch.query_group_queue.qsize() == 0
        log.close()
    # hard_exit: a non-daemon worker that never ends must not keep the process alive past the grace time
    import subprocess
    code = (
        "import multiprocessing as mp, sys, time\n"
        f"sys.path.insert(0, {str(Path(__file__).parent)!r})\n"
        "import run_logged\n"
        "def forever():\n    time.sleep(600)\n"
        "if __name__ == '__main__':\n"
        "    mp.set_start_method('spawn')\n"
        "    mp.Process(target=forever).start()\n"
        "    run_logged.hard_exit(3, grace_s=1)\n")
    t0 = _t.time()
    with tempfile.TemporaryDirectory() as tmp:   # a file, not -c: spawn re-imports the main script
        script = Path(tmp) / "hang.py"
        script.write_text(code)
        r = subprocess.run([sys.executable, str(script)], capture_output=True, text=True, timeout=60)
    assert r.returncode == 3, (r.returncode, r.stderr)
    assert "1 worker(s) terminated" in r.stdout and _t.time() - t0 < 30, r.stdout
    print("run_logged tests OK")


if __name__ == "__main__":
    main()
