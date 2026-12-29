#!/usr/bin/env python3
"""Extract selected files from a CODa sequence zip on the TACC web server without
downloading the whole zip (the server supports HTTP range requests).

Reads the zip's index (a few MB), then fetches only the members whose path matches one of
the --include regexes. Files named ..._<frame>.<ext> can be thinned with --every N (keeps
frames divisible by N); other files are always kept. Every file's CRC-32 is checked.
Files that already exist with the right size are skipped, so a rerun continues.
--skip-list names files that exist elsewhere (e.g. on the machine the data is relayed to,
scripts/coda_relay.sh); --manifest writes "<size> <path>" of every selected file, to check
that copy for completeness.

Segment of sequence 3 (frames 9400-11799, both cameras), size check first:
  python3 coda_remote_extract.py --seq 3 --dest /tmp/coda --frames 9400-11799 --list-only \\
      --include '2d_rect/cam[01]/3/' --include 'poses/dense_global/3\\.txt$' \\
      --include 'timestamps/3\\.txt$' --include 'calibrations/3/'

Example: overview inputs for sequence 5, every 2nd cam0 frame:
  python3 coda_remote_extract.py --seq 5 --dest /tmp/coda --every 2 \\
      --include '2d_rect/cam0/5/' --include 'poses/dense(_global)?/5\\.txt$' \\
      --include 'timestamps/5\\.txt$'
"""
import argparse
import re
import struct
import sys
import threading
import time
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests

URL = "https://web.corral.tacc.utexas.edu/texasrobotics/web_CODa/sequences/{seq}.zip"
_local = threading.local()


def session():
    if not hasattr(_local, "s"):
        _local.s = requests.Session()
    return _local.s


def get_range(url, a, b, tries=6):
    """Bytes a..b (inclusive). Refuses anything but a 206 partial response, so a server that
    ignored the Range header can never start sending the whole zip."""
    err = ""
    for k in range(tries):
        try:
            with session().get(url, headers={"Range": f"bytes={a}-{b}"}, stream=True, timeout=120) as r:
                if r.status_code == 206:
                    data = r.raw.read(b - a + 1, decode_content=False)
                    if len(data) == b - a + 1:
                        return data
                    err = f"short read {len(data)} of {b - a + 1}"
                else:
                    err = f"HTTP {r.status_code}"
        except requests.RequestException as e:
            err = str(e)
        time.sleep(2 ** k)
    raise IOError(f"range {a}-{b} failed: {err}")


class HttpFile:
    """Read-only seekable file over range requests; enough for zipfile to read the index."""

    def __init__(self, url):
        self.url, self.pos = url, 0
        for k in range(4):      # the server is slow to answer at times; refused four times in a row = give up
            try:
                r = session().head(url, allow_redirects=True, timeout=60)
                r.raise_for_status()
                break
            except requests.RequestException:
                if k == 3:
                    raise
                time.sleep(30)
        self.size = int(r.headers["Content-Length"])

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        self.pos = {0: off, 1: self.pos + off, 2: self.size + off}[whence]
        return self.pos

    def read(self, n=-1):
        if n is None or n < 0:
            n = self.size - self.pos
        n = min(n, self.size - self.pos)
        if n <= 0:
            return b""
        data = get_range(self.url, self.pos, self.pos + n - 1)
        self.pos += n
        return data


def fetch(url, size, zi, dest):
    """Download, decompress and CRC-check one member; write it atomically."""
    out = dest / zi.filename
    if out.exists() and out.stat().st_size == zi.file_size:
        return 0
    # Local header is 30 bytes + name + extra; its extra field can differ from the central
    # directory's, so fetch some slack and top up if it was not enough.
    a = zi.header_offset
    want = 30 + len(zi.filename.encode()) + len(zi.extra) + 256 + zi.compress_size
    buf = get_range(url, a, min(a + want, size) - 1)
    sig, nlen, xlen = buf[:4], *struct.unpack("<2H", buf[26:30])
    if sig != b"PK\x03\x04":
        raise IOError(f"{zi.filename}: bad local header")
    start = 30 + nlen + xlen
    end = start + zi.compress_size
    if len(buf) < end:
        buf += get_range(url, a + len(buf), a + end - 1)
    data = buf[start:end]
    if zi.compress_type == zipfile.ZIP_DEFLATED:
        data = zlib.decompress(data, -15)
    elif zi.compress_type != zipfile.ZIP_STORED:
        raise IOError(f"{zi.filename}: unsupported compression {zi.compress_type}")
    if len(data) != zi.file_size or zlib.crc32(data) != zi.CRC:
        raise IOError(f"{zi.filename}: size/CRC mismatch")
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".part")
    tmp.write_bytes(data)
    tmp.replace(out)
    return zi.compress_size


def frame_of(name):
    m = re.search(r"_(\d+)\.[A-Za-z0-9]+$", name)
    return int(m.group(1)) if m else None


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seq", required=True)
    p.add_argument("--dest", required=True, type=Path, help="files land at DEST/<path in zip>")
    p.add_argument("--include", action="append", required=True, help="regex on the path in the zip (re.search)")
    p.add_argument("--every", type=int, default=1, help="keep frames divisible by N (frame-numbered files only)")
    p.add_argument("--frames", help="A-B: keep only frame-numbered files with A <= frame <= B "
                   "(other matched files, e.g. poses, are always kept)")
    p.add_argument("--list-only", action="store_true",
                   help="print what would be fetched (counts, sizes) and exit; nothing is written")
    p.add_argument("--workers", type=int, default=8, help="parallel range requests")
    p.add_argument("--skip-list", type=Path,
                   help="file with one zip path per line: not fetched (present elsewhere)")
    p.add_argument("--manifest", type=Path,
                   help="write '<size> <path>' for every selected file (before any skipping)")
    a = p.parse_args()
    lo, hi = (int(x) for x in a.frames.split("-")) if a.frames else (None, None)

    url = URL.format(seq=a.seq)
    hf = HttpFile(url)
    t0 = time.time()
    infos = zipfile.ZipFile(hf).infolist()
    print(f"{url}: {hf.size / 1e9:.1f} GB, {len(infos)} files, index read in {time.time() - t0:.0f} s")

    pats = [re.compile(r) for r in a.include]
    hits = {r.pattern: 0 for r in pats}
    todo = []
    for zi in infos:
        if zi.is_dir():
            continue
        name = zi.filename
        if name.startswith("/") or ".." in Path(name).parts:
            raise SystemExit(f"refusing unsafe path in zip: {name}")
        matched = [r for r in pats if r.search(name)]
        if not matched:
            continue
        f = frame_of(name)
        if f is not None and (f % a.every or (lo is not None and not lo <= f <= hi)):
            continue
        for r in matched:
            hits[r.pattern] += 1
        todo.append(zi)
    for pat, n in hits.items():
        print(f"  {n:6d} files  {pat}")
    if not all(hits.values()):
        raise SystemExit("ERROR: an --include pattern matched nothing")
    if a.manifest:
        a.manifest.parent.mkdir(parents=True, exist_ok=True)
        a.manifest.write_text("".join(f"{zi.file_size} {zi.filename}\n" for zi in todo))
        print(f"manifest: {a.manifest} ({len(todo)} files)")
    if a.skip_list:
        skip = set(a.skip_list.read_text().split("\n")) - {""}
        n0 = len(todo)
        todo = [zi for zi in todo if zi.filename not in skip]
        print(f"skip list: {n0 - len(todo)} of {n0} selected files present elsewhere")
    total = sum(zi.compress_size for zi in todo)
    print(f"{'would fetch' if a.list_only else 'fetching'} {len(todo)} files, {total / 1e9:.2f} GB "
          f"({100 * total / hf.size:.1f}% of the zip)")
    if a.list_only:
        return 0

    a.dest.mkdir(parents=True, exist_ok=True)
    done = got = 0
    t0 = time.time()
    with ThreadPoolExecutor(a.workers) as ex:
        futs = [ex.submit(fetch, url, hf.size, zi, a.dest) for zi in todo]
        for fut in as_completed(futs):
            got += fut.result()          # re-raises a failed download
            done += 1
            if done % 100 == 0 or done == len(todo):
                dt = max(time.time() - t0, 1e-6)
                print(f"  {done}/{len(todo)} files, {got / 1e9:.2f} GB, {got / dt / 1e6:.1f} MB/s", flush=True)
    print(f"done in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    sys.exit(main())
