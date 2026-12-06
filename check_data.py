"""Confirms that the datasets are in place: every folder, with the number of frames it had when the results were made.

Usage: python check_data.py [gardens] [cold] [stlucia]        (default: all three; KITTI is checked only when asked: kitti)
Exit code 0 when everything asked for is there, 1 otherwise. Download: bash get_data.sh (KITTI: python prep_kitti.py --seq 00 05 06).
"""
import csv, glob, os, sys
import gatelib as gl

DATA = os.path.join(gl.HERE, "data")
EXPECTED = {   # folder under data/: frames
    "gardens": {"gardenspoint/day_left": 200, "gardenspoint/day_right": 200, "gardenspoint/night_right": 200},
    "cold": {"cold/seq1_cloudy1": 1459, "cold/seq1_cloudy2": 1832, "cold/seq1_cloudy3": 1672, "cold/seq1_night1": 1911,
             "cold/seq1_night2": 1582, "cold/seq1_night3": 1703, "cold/seq1_sunny1": 1598, "cold/seq1_sunny2": 1514,
             "cold/seq1_sunny3": 1551, "cold/seq1_sunny4": 1777, "cold/seq2_cloudy1": 2146, "cold/seq2_sunny1": 2319,
             "cold/seq3_cloudy1": 2236, "cold/seq3_sunny1": 1754, "cold/saarbruecken_seq1_night1": 1216},
    "stlucia": {"stlucia/100909_0845": 2434, "stlucia/100909_1000": 2260, "stlucia/100909_1210": 2139, "stlucia/100909_1410": 2229},
    "kitti": {"kitti/sequences/00/image_0": 4541, "kitti/sequences/05/image_0": 2761, "kitti/sequences/06/image_0": 1101},
}


def count(folder):
    """(frames on disk, rows of frames.csv or None)."""
    if os.path.exists(os.path.join(folder, "frames.csv")):
        rows = sum(1 for _ in csv.reader(open(os.path.join(folder, "frames.csv")))) - 1
        return len(glob.glob(os.path.join(folder, "frames", "*.jpg"))), rows
    return len(glob.glob(os.path.join(folder, "*.jpg"))) + len(glob.glob(os.path.join(folder, "*.png"))), None


asked = sys.argv[1:] or ["gardens", "cold", "stlucia"]
bad = 0
for name in asked:
    if name not in EXPECTED:
        raise SystemExit(f"unknown dataset: {name} (choose from {', '.join(EXPECTED)})")
    for rel, want in EXPECTED[name].items():
        folder = os.path.join(DATA, rel)
        if not os.path.isdir(folder):
            print(f"MISSING  data/{rel}")
            bad += 1
            continue
        have, rows = count(folder)
        ok = have == want and rows in (None, want)
        bad += not ok
        print(f"{'ok     ' if ok else 'WRONG  '}  data/{rel}: {have} frames" + ("" if rows is None else f", {rows} rows in frames.csv")
              + ("" if ok else f"  (expected {want})"))
print("DATA OK" if not bad else f"DATA NOT COMPLETE: {bad} folder(s) missing or with another number of frames. Run: bash get_data.sh")
sys.exit(1 if bad else 0)
