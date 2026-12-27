#!/usr/bin/env python3
"""Download a CODa zip from the TACC server in large pieces; resumable. Standard library only.

  python3 scripts/coda_zip_download.py --seq 3 --dest $WS/data/coda/zips_small

Source: CODa_vslam/<seq>.zip, one whole sequence each: cam0 + cam1 rectified JPEGs, poses, timestamps,
calibrations and metadata (no LiDAR, no 3D boxes; those are only in sequences/<seq>.zip, see
coda_remote_extract.py). All seven OC-NaVQA sequences are ~65 GB instead of ~546 GB.

Why pieces of the zip and not single images: on 26 Dec 2026 the server took ~24 s to answer each request and
then sent ~70 KB/s per connection, so 29,448 single images would spend nearly all their time waiting.

Every finished piece is noted in <seq>.zip.progress; a rerun fetches only the missing ones. At the end every
file in the zip is CRC-checked, the .part file is renamed to <seq>.zip and its SHA-256 is written next to it.
Before a piece is noted, it is forced to disk, read back and compared with what was received: on 27 Dec 2026 a
file system error on Marvin left gaps in pieces that had been written without any error of their own.
A piece that fails is retried after 1, 2, 4, ... 30 min (--tries), so a short server outage is waited out
without hammering the server.
"""
import argparse
import hashlib
import http.client
import os
import re
import sys
import threading
import time
import urllib.request
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

URL = "https://web.corral.tacc.utexas.edu/texasrobotics/web_CODa/CODa_vslam/{seq}.zip"


def retry(what, call, tries, wait):
    for k in range(tries):
        try:
            return call()
        except (OSError, http.client.HTTPException) as e:   # timeouts, resets, short reads, broken replies
            if k == tries - 1:
                raise
            pause = min(wait * 2 ** k, 30 * wait)
            print(f"  {what}: {e}; try {k + 2} of {tries} in {pause:.0f} s", flush=True)
            time.sleep(pause)


def remote_info(url, timeout):
    """(size, ETag) of the remote file."""
    with urllib.request.urlopen(urllib.request.Request(url, method="HEAD"), timeout=timeout) as r:
        return int(r.headers["Content-Length"]), r.headers.get("ETag", "")


def fetch(url, part, a, b, timeout):
    """Write bytes a..b (inclusive) of url to the same place in the file part, and check they are there."""
    fd = os.open(part, os.O_RDWR)
    try:
        crc = receive(url, fd, a, b, timeout)
        os.fsync(fd)
        os.posix_fadvise(fd, a, b + 1 - a, os.POSIX_FADV_DONTNEED)   # read back from disk, not from memory
        back, pos = 0, a
        while pos <= b:
            data = os.pread(fd, min(1 << 20, b + 1 - pos), pos)
            if not data:
                break
            back = zlib.crc32(data, back)
            pos += len(data)
        if back != crc:
            raise OSError("the data on disk differs from what was received")
    finally:
        os.close(fd)


def receive(url, fd, a, b, timeout):
    """Write bytes a..b (inclusive) of url to the same place in fd; returns their CRC-32."""
    req = urllib.request.Request(url, headers={"Range": f"bytes={a}-{b}"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        # Anything but this range (e.g. a server that ignores Range) would corrupt the file.
        if r.status != 206 or not r.headers.get("Content-Range", "").startswith(f"bytes {a}-{b}/"):
            raise OSError(f"asked for {a}-{b}, got HTTP {r.status} {r.headers.get('Content-Range')}")
        pos, crc = a, 0
        while pos <= b:
            data = r.read(min(1 << 18, b + 1 - pos))
            if not data:
                raise OSError(f"connection closed after {pos - a} of {b + 1 - a} bytes")
            if os.pwrite(fd, data, pos) != len(data):
                raise OSError("short write")
            crc = zlib.crc32(data, crc)
            pos += len(data)
    return crc


def verify(path, seq):
    """CRC-check every file in the zip and compare the image counts with the timestamps."""
    with zipfile.ZipFile(path) as z:
        bad = z.testzip()
        if bad:
            raise SystemExit(f"ERROR: damaged file in the zip: {bad}")
        names = z.namelist()
        n = {c: sum(bool(re.search(rf"2d_rect/{c}/{seq}/.*\.jpg$", x)) for x in names) for c in ("cam0", "cam1")}
        stamps = len(z.read(next(x for x in names if x.endswith(f"timestamps/{seq}.txt"))).split())
    print(f"  all {len(names)} entries pass the CRC check; images {n}, timestamps {stamps}")
    if len({*n.values(), stamps}) != 1:
        print("  WARNING: image and timestamp counts differ")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seq", required=True)
    p.add_argument("--dest", required=True, type=Path)
    p.add_argument("--url", default=URL)
    p.add_argument("--workers", type=int, default=8, help="TACC blocked a machine that used 32; stay at 8")
    p.add_argument("--piece-mb", type=float, default=32)
    p.add_argument("--timeout", type=float, default=180, help="seconds without any data before a retry")
    p.add_argument("--tries", type=int, default=10, help="per piece; 10 tries wait ~2.5 h in total")
    p.add_argument("--wait", type=float, default=60, help="seconds before the first retry; doubles, at most 30x")
    a = p.parse_args()

    url = a.url.format(seq=a.seq)
    final = a.dest / f"{a.seq}.zip"
    part, progress = a.dest / f"{a.seq}.zip.part", a.dest / f"{a.seq}.zip.progress"
    if final.exists():
        print(f"{final} exists, nothing to do")
        return
    a.dest.mkdir(parents=True, exist_ok=True)
    size, etag = retry("size request", lambda: remote_info(url, a.timeout), a.tries, a.wait)
    piece = int(a.piece_mb * 1e6)
    head = f"{size} {etag} {piece}"
    lines = progress.read_text().split("\n") if progress.exists() and part.exists() else []
    if lines and lines[0] != head:
        raise SystemExit(f"ERROR: {progress} is for another file or piece size ({lines[0]} != {head}); "
                         "delete it and the .part file to start over")
    # A line cut off by a kill has no newline after it, so it is the last element: ignore that one.
    done = {int(x) for x in lines[1:-1] if x}
    todo = [i for i in range((size + piece - 1) // piece) if i not in done]
    print(f"{url}: {size / 1e9:.2f} GB, {len(done)} pieces done, {len(todo)} to fetch", flush=True)

    fd = os.open(part, os.O_RDWR | os.O_CREAT)
    os.ftruncate(fd, size)
    os.close(fd)
    lock, t0, got = threading.Lock(), time.time(), 0
    if not lines:
        progress.write_text(head + "\n")
    elif lines[-1]:
        progress.write_text("\n".join([head, *map(str, sorted(done))]) + "\n")

    def job(i):
        lo, hi = i * piece, min(size, (i + 1) * piece) - 1
        retry(f"piece {i}", lambda: fetch(url, part, lo, hi, a.timeout), a.tries, a.wait)
        with lock, open(progress, "a") as f:
            f.write(f"{i}\n")           # only now: fetch() has checked the piece on disk
        return hi + 1 - lo

    with ThreadPoolExecutor(a.workers) as ex:
        futs = [ex.submit(job, i) for i in todo]
        try:
            for k, fut in enumerate(as_completed(futs), 1):
                got += fut.result()
                if k % 10 == 0 or k == len(todo):
                    rate = got / max(time.time() - t0, 1e-6)
                    left = sum(min(size, (i + 1) * piece) - i * piece for i in todo) - got
                    print(f"  {len(done) + k}/{len(done) + len(todo)} pieces, {rate / 1e6:.2f} MB/s, "
                          f"{left / rate / 3600:.1f} h left", flush=True)
        except BaseException:
            for f in futs:
                f.cancel()
            raise
    verify(part, a.seq)
    h = hashlib.sha256()
    with open(part, "rb") as f:
        while block := f.read(1 << 24):
            h.update(block)
    (a.dest / f"{a.seq}.zip.sha256").write_text(f"{h.hexdigest()}  {a.seq}.zip\n")
    part.rename(final)
    progress.unlink()
    print(f"  {final} ready, sha256 {h.hexdigest()[:12]}...", flush=True)


if __name__ == "__main__":
    sys.exit(main())
