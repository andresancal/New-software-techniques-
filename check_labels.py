"""Label sanity and leakage checks for the KITTI protocol.

Usage: python check_labels.py [--seq 00 05 06] [--first-version]

1. Counts of known, new and excluded query frames per sequence.
2. Leakage test: no evaluated query image is a keyframe or a training image, and no keyframe
   (the only images the gate is trained on) is within temporal_gap_frames of an evaluated query frame.
3. A contact sheet per sequence in runs/label_check/: 10 query frames labelled "known" next to their
   matched keyframe, and 10 labelled "new" next to their nearest keyframe.

--first-version checks the labels as they were before the temporal guard was added.
"""
import argparse, os, sys
import numpy as np
from PIL import Image, ImageDraw
import gatelib as gl

ap = argparse.ArgumentParser()
ap.add_argument("--seq", nargs="+", default=["00", "05", "06"])
ap.add_argument("--first-version", action="store_true")
a = ap.parse_args()
cfg = gl.load_config()
G = cfg["kitti"]["temporal_gap_frames"]
out = os.path.join(gl.HERE, "runs/label_check")
os.makedirs(out, exist_ok=True)
ok = True
for seq in a.seq:
    p = gl.kitti_protocol(cfg, seq, guard=not a.first_version)
    r, qf, kff = p["revisit"], p["query_frames"], p["keyframe_frames"]
    ev = r >= 0
    print(f"\nkitti_{seq}: {len(kff)} keyframes (= training images), {len(r)} query frames -> "
          f"known {int((r == 1).sum())}, new {int((r == 0).sum())}, excluded {int((r == -1).sum())} "
          f"(boundary {p['excluded']['boundary']}, guard {p['excluded']['guard']})")
    shared = set(np.array(p["queries"])[ev]) & set(p["keyframes"])
    gap = np.abs(qf[ev][:, None] - kff[None]).min(1)
    close = int((gap <= G).sum())
    print(f"  evaluated query images that are also keyframes or training images: {len(shared)}")
    print(f"  smallest distance in time between an evaluated query frame and a keyframe: {int(gap.min())} frames")
    print(f"  evaluated query frames within {G} frames of a keyframe: {close}"
          + (f"  (of which labelled new: {int(((gap <= G) & (r[ev] == 0)).sum())}, known: {int(((gap <= G) & (r[ev] == 1)).sum())})" if close else ""))
    passed = not shared and close == 0
    ok &= passed
    print("  LEAKAGE TEST:", "PASS" if passed else "FAIL")
    if a.first_version:
        continue
    W, H = 400, 121
    sheet = Image.new("RGB", (4 * W + 50, 10 * (H + 18) + 40), "white")
    dr = ImageDraw.Draw(sheet)
    for col, (lab, name, other) in enumerate(((1, "known", "matched keyframe"), (0, "new", "nearest keyframe"))):
        idx = np.where(r == lab)[0]
        pick = idx[np.linspace(0, len(idx) - 1, 10).astype(int)]
        x0 = 10 + col * (2 * W + 30)
        dr.text((x0, 6), f'query frames labelled "{name}"', fill="black")
        dr.text((x0 + W + 5, 6), other, fill="black")
        for row, i in enumerate(pick):
            k = p["truth"][i] if lab == 1 else p["nearest"][i]
            dist = np.linalg.norm(p["xy"][i] - np.loadtxt(f"{gl.HERE}/{cfg['data']['kitti']}/poses/{seq}.txt").reshape(-1, 3, 4)[kff[k], [0, 2], 3])
            y = 24 + row * (H + 18)
            sheet.paste(Image.open(p["queries"][i]).convert("RGB").resize((W, H)), (x0, y + 14))
            sheet.paste(Image.open(p["keyframes"][k]).convert("RGB").resize((W, H)), (x0 + W + 5, y + 14))
            dr.text((x0, y + 2), f"query frame {qf[i]}", fill="black")
            dr.text((x0 + W + 5, y + 2), f"keyframe {k} (frame {kff[k]}), {dist:.1f} m away, {qf[i] - kff[k]} frames earlier", fill="black")
    path = f"{out}/kitti_{seq}_labels.png"
    sheet.save(path)
    print("  contact sheet:", os.path.relpath(path, gl.HERE))
sys.exit(0 if ok else 1)
