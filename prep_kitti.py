"""Download KITTI odometry frames and poses without fetching the whole archive.

Usage:
  python prep_kitti.py                 # sequence 06 only (small subset, 1101 frames)
  python prep_kitti.py --seq 00 05 06  # the three sequences with loop closures
  python prep_kitti.py --seq 06 --stride 2

The grayscale archive is one 23 GB zip. This script reads the zip index with
HTTP range requests and then fetches only the left-camera images (image_0) of
the requested sequences, one request per image. Poses come from the 1.3 MB
poses archive. Nothing is committed: data/ is in .gitignore.

Output layout (under data/kitti by default):
  poses/06.txt
  sequences/06/times.txt
  sequences/06/image_0/000000.png ...

KITTI is distributed under CC BY-NC-SA 3.0 (cvlibs.net/datasets/kitti).
"""
import argparse, io, os, struct, sys, time, zipfile, zlib
import urllib.request
from concurrent.futures import ThreadPoolExecutor

BASE = "https://s3.eu-central-1.amazonaws.com/avg-kitti/"
GRAY = BASE + "data_odometry_gray.zip"
POSES = BASE + "data_odometry_poses.zip"


def get_range(url, start, end, tries=5):
    """Bytes start..end inclusive."""
    for k in range(tries):
        try:
            req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}"})
            with urllib.request.urlopen(req, timeout=120) as r:
                data = r.read()
            if len(data) == end - start + 1:
                return data
        except Exception as e:
            err = e
        time.sleep(2 ** k)
    raise RuntimeError(f"range request failed for {url} [{start}-{end}]: {err}")


def remote_size(url):
    req = urllib.request.Request(url, method="HEAD")
    with urllib.request.urlopen(req, timeout=60) as r:
        return int(r.headers["Content-Length"])


class RangeFile(io.RawIOBase):
    """Read-only file object over HTTP ranges, enough for zipfile to read the index."""

    def __init__(self, url, block=4 << 20):
        self.url, self.size, self.pos, self.block, self.cache = url, remote_size(url), 0, block, {}

    def seekable(self): return True
    def readable(self): return True
    def tell(self): return self.pos

    def seek(self, off, whence=0):
        self.pos = off if whence == 0 else self.pos + off if whence == 1 else self.size + off
        return self.pos

    def read(self, n=-1):
        if n < 0:
            n = self.size - self.pos
        n = min(n, self.size - self.pos)
        out = bytearray()
        while n > 0:
            b = self.pos // self.block
            if b not in self.cache:
                lo = b * self.block
                self.cache[b] = get_range(self.url, lo, min(lo + self.block, self.size) - 1)
            chunk = self.cache[b][self.pos - b * self.block:][:n]
            out += chunk
            self.pos += len(chunk)
            n -= len(chunk)
        return bytes(out)


def fetch_member(url, info):
    """One range request for a zip member: local header + data."""
    slack = 30 + len(info.filename.encode()) + 128
    raw = get_range(url, info.header_offset, info.header_offset + slack + info.compress_size - 1)
    sig, _, _, method, _, _, _, _, _, nlen, elen = struct.unpack("<IHHHHHIIIHH", raw[:30])
    assert sig == 0x04034B50, "bad local header"
    data = raw[30 + nlen + elen:30 + nlen + elen + info.compress_size]
    if len(data) < info.compress_size:
        data = get_range(url, info.header_offset + 30 + nlen + elen,
                         info.header_offset + 30 + nlen + elen + info.compress_size - 1)
    out = data if method == 0 else zlib.decompress(data, -15)
    assert zlib.crc32(out) == info.CRC, f"CRC mismatch for {info.filename}"
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", nargs="+", default=["06"])
    ap.add_argument("--out", default="data/kitti")
    ap.add_argument("--stride", type=int, default=1, help="keep every n-th frame")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()

    os.makedirs(f"{a.out}/poses", exist_ok=True)
    with urllib.request.urlopen(POSES, timeout=120) as r:
        pz = zipfile.ZipFile(io.BytesIO(r.read()))
    for s in a.seq:
        open(f"{a.out}/poses/{s}.txt", "wb").write(pz.read(f"dataset/poses/{s}.txt"))

    print("reading the index of the 23 GB archive (a few range requests)...", flush=True)
    zf = zipfile.ZipFile(RangeFile(GRAY))
    members = {i.filename: i for i in zf.infolist()}
    for s in a.seq:
        d = f"{a.out}/sequences/{s}/image_0"
        os.makedirs(d, exist_ok=True)
        open(f"{a.out}/sequences/{s}/times.txt", "wb").write(
            fetch_member(GRAY, members[f"dataset/sequences/{s}/times.txt"]))
        names = sorted(n for n in members if n.startswith(f"dataset/sequences/{s}/image_0/") and n.endswith(".png"))
        todo = [n for n in names[::a.stride] if not os.path.exists(f"{d}/{os.path.basename(n)}")]
        mb = sum(members[n].compress_size for n in todo) / 1e6
        print(f"sequence {s}: {len(names)} frames in the archive, fetching {len(todo)} ({mb:.0f} MB)", flush=True)

        def one(n):
            tmp = f"{d}/{os.path.basename(n)}.part"
            open(tmp, "wb").write(fetch_member(GRAY, members[n]))
            os.replace(tmp, tmp[:-5])

        t0 = time.time()
        with ThreadPoolExecutor(a.workers) as ex:
            for k, _ in enumerate(ex.map(one, todo), 1):
                if k % 200 == 0 or k == len(todo):
                    print(f"  {k}/{len(todo)}  {time.time() - t0:.0f} s", flush=True)
    print("done:", a.out)


if __name__ == "__main__":
    sys.exit(main())
