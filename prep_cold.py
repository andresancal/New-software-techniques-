"""COLD-Freiburg (indoor robot, the same rooms under cloudy, night and sunny light, several runs each).

  python prep_cold.py --extract seq1_cloudy1 < seq1_cloudy1.tar     reads the TAR from standard input (get_cold.sh pipes
                                                                     the download in): keeps the perspective camera images
                                                                     at cold.store_size and their poses, nothing else
  python prep_cold.py --check                                        sessions, label counts, leakage test, contact sheets

Each image of COLD carries the robot pose in its file name: t<time>_x<metres>_y<metres>_a<radians>.jpeg.
The pose comes from laser localization in one map per laboratory, so it is comparable between runs.
Writes data/cold/<session>/frames/<time>.jpg, frames.csv (file, t, x, y, a) and places.lst (room labels).
"""
import argparse, csv, io, os, re, sys
import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser()
ap.add_argument("--extract", metavar="SESSION")
ap.add_argument("--check", action="store_true")
a = ap.parse_args()
NAME = re.compile(r"t(\d+\.\d+)_x(-?\d+\.\d+)_y(-?\d+\.\d+)_a(-?\d+\.\d+)\.jpe?g$")


def extract(session):
    import tarfile, yaml
    cfg = yaml.safe_load(open(os.environ.get("GATE_CONFIG") or os.path.join(HERE, "config.yaml")))
    out = os.path.join(HERE, cfg["data"]["cold"], session)
    size = cfg["cold"].get("store_size")
    os.makedirs(f"{out}/frames", exist_ok=True)
    rows, seen = [], False
    with tarfile.open(fileobj=sys.stdin.buffer, mode="r|") as tar:
        for m in tar:
            if not m.isfile():
                continue
            parts = m.name.split("/")
            if parts[-1] == "places.lst":
                open(f"{out}/places.lst", "wb").write(tar.extractfile(m).read())
            elif len(parts) >= 2 and parts[-2] == "std_cam" and NAME.search(parts[-1]):
                seen = True
                t, x, y, ang = NAME.search(parts[-1]).groups()
                im = Image.open(io.BytesIO(tar.extractfile(m).read())).convert("RGB")
                if size:
                    im = im.resize(tuple(size), Image.BOX if im.size[0] % size[0] == 0 else Image.BILINEAR)
                im.save(f"{out}/frames/{t}.jpg", quality=90)
                rows.append({"file": f"{t}.jpg", "t": t, "x": x, "y": y, "a": ang})
            elif seen:
                break                                   # the perspective camera images are over: stop reading
    if len(rows) < 100:
        raise SystemExit(f"error: {session}: only {len(rows)} perspective camera images found in the archive")
    rows.sort(key=lambda r: float(r["t"]))
    with open(f"{out}/frames.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    mb = sum(os.path.getsize(f"{out}/frames/{r['file']}") for r in rows) / 1e6
    print(f"{session}: {len(rows)} images, {float(rows[-1]['t']) - float(rows[0]['t']):.0f} s, {mb:.0f} MB kept")


if a.extract:
    extract(a.extract)
elif a.check:
    import cold_check
else:
    ap.print_help()
