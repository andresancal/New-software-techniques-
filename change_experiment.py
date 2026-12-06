"""SYNTHETIC experiment: does the gate notice a known location that has changed?

Neither dataset has changed locations, so the change is made by hand: a rectangular patch that
covers 5%, 15%, 30% or 50% of the image area is pasted at a random position on query frames
labelled "known". The patch content is cut from another frame of the same sequence (a "new"
frame), not a flat colour. Every number from this script is about synthetic changes.

  negatives  known frames, unchanged
  positives  the same frames with a patch

Two decision rules:
  (a) plain     the gate score itself
  (b) relative  the score minus the usual score of the keyframe the gate picked. The usual score is
                the median unchanged score of calibration frames that picked the same keyframe.

Calibration split: the first 30% of the query cannot be used here, because its frames match other
keyframes than the rest of the query. The known frames are split in alternating blocks of 10 frames
(calibration, test, calibration, ...), and the metrics are computed on the test blocks only.

Usage: python change_experiment.py --seq 06
Writes runs/v2/kitti_<seq>/change_synthetic.md/json and, once, runs/v2/change_synthetic_examples.png
"""
import argparse, glob, json, os
import numpy as np
from PIL import Image, ImageDraw
import gatelib as gl
import evalproto as ev
import other_gates as og

AREAS = (0.05, 0.15, 0.30, 0.50)
ap = argparse.ArgumentParser()
ap.add_argument("--seq", default="06")
a = ap.parse_args()
cfg = gl.load_config()
k5, det = cfg["gate"]["smooth_frames"], cfg["framing"]["detected"]
out = os.path.join(gl.HERE, f"runs/v2/kitti_{a.seq}")
proto = gl.kitti_protocol(cfg, a.seq)
known = np.where(proto["revisit"] == 1)[0]
donors = np.where(proto["revisit"] == 0)[0]
rng = np.random.default_rng(0)


def patched(i, area):
    """Query frame i with a patch of the given area fraction, cut from a random new frame."""
    img = Image.open(proto["queries"][i]).convert("RGB")
    W, H = img.size
    w, h = int(round(W * area ** 0.5)), int(round(H * area ** 0.5))
    src = Image.open(proto["queries"][rng.choice(donors)]).convert("RGB")
    sx, sy = rng.integers(0, W - w + 1), rng.integers(0, H - h + 1)
    x, y = rng.integers(0, W - w + 1), rng.integers(0, H - h + 1)
    img.paste(src.crop((sx, sy, sx + w, sy + h)), (x, y))
    return img


versions = {0.0: [Image.open(proto["queries"][i]).convert("RGB") for i in known]}
for area in AREAS:
    versions[area] = [patched(i, area) for i in known]

ex = f"{gl.HERE}/runs/v2/change_synthetic_examples.png"
if not os.path.exists(ex):
    W, H = 300, 91
    sheet = Image.new("RGB", (5 * (W + 6) + 6, 3 * (H + 6) + 26), "white")
    d = ImageDraw.Draw(sheet)
    for c, area in enumerate((0.0,) + AREAS):
        d.text((6 + c * (W + 6), 6), "unchanged" if area == 0 else f"SYNTHETIC patch, {area:.0%} of the area", fill="black")
        for r, j in enumerate((0, len(known) // 2, len(known) - 1)):
            sheet.paste(versions[area][j].resize((W, H)), (6 + c * (W + 6), 22 + r * (H + 6)))
    sheet.save(ex)

block = (np.arange(len(known)) // 10) % 2
cal, test = block == 0, block == 1

gates = [gl.AkidaGate(f"{out}/seed0/gate.fbz"), og.Sad(), og.Hog(), og.Tempo(0)]
for f in sorted(glob.glob(f"{out}/pretrained_*/gate_edge.fbz")):
    size = f.split("pretrained_")[1].split("/")[0]
    gates.append(gl.AkidaGate(f, f"akida_pretrained_{size}", f"Akida gate, pretrained backbone + on-chip learning, {size}x{size}"))


def metrics(neg, pos):
    """neg, pos: scores of unchanged and changed test frames. The gate fires on a low score."""
    s = np.concatenate([neg, pos])
    lab = np.concatenate([np.ones(len(neg), int), np.zeros(len(pos), int)])
    r = ev.fire_rates(s, lab, ev.fire_threshold(s, lab, det))
    return {"auroc": ev.auroc_new(s, lab), "false_wake_rate_at_90": r["false_wake_rate"]}


res = {}
for gate in gates:
    gate.fit(proto["keyframes"])
    sc = {area: gate.score(v) for area, v in versions.items()}          # (score, best keyframe) per version
    s0, p0 = sc[0.0]
    ref_all = float(np.median(s0[cal]))
    ref = {k: float(np.median(s0[cal & (p0 == k)])) for k in np.unique(p0[cal])}
    rel = {area: s - np.array([ref.get(int(k), ref_all) for k in p]) for area, (s, p) in sc.items()}
    covered = float(np.mean([int(k) in ref for k in p0[test]]))
    g = {"label": gate.label, "unchanged_score_mean": float(s0[test].mean()), "unchanged_score_std": float(s0[test].std()),
         "test_frames_whose_keyframe_has_a_reference": covered, "areas": {}}
    for area in AREAS:
        s, p = sc[area]
        drop = float((s0[test] - s[test]).mean())
        g["areas"][str(area)] = {
            "score_drop": drop, "score_drop_in_std": drop / (s0[test].std() + 1e-12),
            "best_keyframe_unchanged": float((p[test] == p0[test]).mean()),
            "plain": metrics(ev.smooth(s0, k5)[test], ev.smooth(s, k5)[test]),
            "relative": metrics(ev.smooth(rel[0.0], k5)[test], ev.smooth(rel[area], k5)[test]),
            "plain_single_frame": metrics(s0[test], s[test]),
            "relative_single_frame": metrics(rel[0.0][test], rel[area][test])}
    res[gate.key] = g

L = [f"SYNTHETIC CHANGE, KITTI {a.seq}, software backend. {len(known)} known frames: {int(cal.sum())} calibration, "
     f"{int(test.sum())} test. A patch from another frame is pasted on each test frame.",
     "Unchanged frames are the negatives, the same frames with the patch are the positives. Scores are 5-frame means",
     "(the change is present in every frame of the stream).", "",
     "| Gate | Patch area | Score drop (in standard deviations of the unchanged score) | AUROC plain | False wakes at 90% detected, plain |"
     " AUROC relative | False wakes at 90% detected, relative |", "|---|---|---|---|---|---|---|"]
for key, g in res.items():
    for area in AREAS:
        m = g["areas"][str(area)]
        L.append(f"| {g['label']} | {area:.0%} | {m['score_drop_in_std']:.2f} | {m['plain']['auroc']:.2f} | "
                 f"{m['plain']['false_wake_rate_at_90']:.2f} | {m['relative']['auroc']:.2f} | "
                 f"{m['relative']['false_wake_rate_at_90']:.2f} |")
open(f"{out}/change_synthetic.md", "w").write("\n".join(L) + "\n")
json.dump({"synthetic": True, "sequence": a.seq, "known_frames": int(len(known)), "gates": res},
          open(f"{out}/change_synthetic.json", "w"), indent=1, default=float)
print("\n".join(L))
