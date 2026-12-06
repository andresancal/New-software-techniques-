"""Graded perturbation on KITTI: "same location, looks somewhat different". Mapped framing.

Every query frame (known and new alike) gets the same perturbation, one kind at a time, at
increasing strength. The stored keyframes and the gates are not changed. For each gate the AUROC
of new against known is computed on the perturbed stream (5-frame mean, as everywhere).

  brightness  pixel values times a gain, clipped to 0..255
  contrast    distance of each pixel from the image mean times a factor, clipped
  shift_x     the image moved to the right by a fraction of its width, the empty strip filled
              by repeating the edge column
  shift_y     the same downwards, by a fraction of the height

The perturbation is applied to the full-resolution camera image, before each gate's own resize.

THIS TEST FAVOURS THE TRAINED GATE BY CONSTRUCTION. The Akida gate was trained with random
brightness gain (0.25 to 1.3), gamma (0.6 to 1.6), noise and random crops (60 to 100% of the
frame, which moves the view by up to about a quarter of its width). SAD and HOG have no training.

Usage: python perturb_experiment.py --seq 06 [--limit N]
Writes runs/v2/kitti_<seq>/perturbation.md and .json (and perturbation_scores.npz, not committed),
and once runs/v2/perturbation_examples.png.
"""
import argparse, glob, json, os
import numpy as np
from PIL import Image, ImageDraw
import gatelib as gl
import evalproto as ev
import other_gates as og

PERT = {"brightness": [0.25, 0.4, 0.6, 0.8, 1.25, 1.5, 2.0],
        "contrast": [0.25, 0.4, 0.6, 0.8, 1.5, 2.0, 3.0],
        "shift_x": [0.02, 0.05, 0.10, 0.15, 0.20, 0.30],
        "shift_y": [0.02, 0.05, 0.10, 0.15, 0.20, 0.30]}
NEUTRAL = {"brightness": 1.0, "contrast": 1.0, "shift_x": 0.0, "shift_y": 0.0}
LIMIT = 0.80


def perturb(a, kind, s):
    """a: uint8 grey image (height, width). Returns the perturbed uint8 image."""
    if kind == "brightness":
        return np.clip(a.astype(np.float32) * s, 0, 255).astype(np.uint8)
    if kind == "contrast":
        m = a.mean()
        return np.clip(m + s * (a.astype(np.float32) - m), 0, 255).astype(np.uint8)
    out = np.empty_like(a)
    if kind == "shift_x":
        k = int(round(s * a.shape[1]))
        out[:, k:], out[:, :k] = a[:, :a.shape[1] - k], a[:, :1]
        return out
    if kind == "shift_y":
        k = int(round(s * a.shape[0]))
        out[k:], out[:k] = a[:a.shape[0] - k], a[:1]
        return out
    raise ValueError(kind)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", default="06")
    ap.add_argument("--limit", type=int, default=None, help="only the first n query frames (to try the script)")
    a = ap.parse_args()
    cfg = gl.load_config()
    k5 = cfg["gate"]["smooth_frames"]
    out = os.path.join(gl.HERE, f"runs/v2/kitti_{a.seq}")
    proto = gl.kitti_protocol(cfg, a.seq)
    paths, lab = proto["queries"][:a.limit], proto["revisit"][:a.limit]
    src = [np.asarray(Image.open(p).convert("L")) for p in paths]

    akida_models = [gl.AkidaGate(f).model for f in sorted(glob.glob(f"{out}/seed*/gate.fbz"))]
    tempos = [og.Tempo(k).fit(proto["keyframes"]) for k in range(len(akida_models))]
    sad, hog = og.Sad().fit(proto["keyframes"]), og.Hog().fit(proto["keyframes"])
    pre = {f.split("pretrained_")[1].split("/")[0]: gl.AkidaGate(f) for f in sorted(glob.glob(f"{out}/pretrained_*/gate_edge.fbz"))}
    labels = {"akida": "Akida gate, 96x64, trained from scratch", "sad": sad.label, "lowres_hog": hog.label, "vprtempo": og.Tempo.label}
    labels.update({f"akida_pretrained_{s}": f"Akida gate, pretrained backbone + on-chip learning, {s}x{s} (one run, no seed)" for s in pre})

    def score_all(kind, s):
        """Scores of every gate and seed on the whole perturbed query stream: {gate: [array per seed]}."""
        res = {g: [] for g in labels}
        parts = {g: [] for g in labels}
        for i in range(0, len(src), 64):
            imgs = [Image.fromarray(perturb(x, kind, s) if kind else x) for x in src[i:i + 64]]
            x = gl.load_inputs(imgs, 96, 64)
            parts["akida"].append([m.predict(x).reshape(len(x), -1).max(1) for m in akida_models])
            enc = og.tempo_encode(imgs)
            parts["vprtempo"].append([(t.features(enc) @ t.w2).max(1) for t in tempos])
            parts["sad"].append([sad.score(imgs)[0]])
            parts["lowres_hog"].append([hog.score(imgs)[0]])
            for size, g in pre.items():
                parts[f"akida_pretrained_{size}"].append([g.score(imgs)[0]])
        for g in labels:
            res[g] = [np.concatenate([p[j] for p in parts[g]]) for j in range(len(parts[g][0]))]
        return res

    def metrics(scores):
        runs = []
        for s in scores:
            m = ev.smooth(s, k5)
            runs.append({"auroc": ev.auroc_new(m, lab), "interval95": ev.auroc_interval(m, lab)})
        return {"auroc": float(np.mean([r["auroc"] for r in runs])), "auroc_by_seed": [r["auroc"] for r in runs],
                "interval95": [min(r["interval95"][0] for r in runs), max(r["interval95"][1] for r in runs)]}

    keep, result = {}, {g: {"label": labels[g], "none": None, **{k: {} for k in PERT}} for g in labels}
    base = score_all(None, None)
    for g in labels:
        result[g]["none"] = metrics(base[g])
        keep[f"{g}/none"] = np.array(base[g], np.float32)
    print(f"KITTI {a.seq}: unperturbed AUROC " + ", ".join(f"{g} {result[g]['none']['auroc']:.3f}" for g in labels), flush=True)
    for kind, levels in PERT.items():
        for s in levels:
            sc = score_all(kind, s)
            for g in labels:
                result[g][kind][str(s)] = metrics(sc[g])
                keep[f"{g}/{kind}/{s}"] = np.array(sc[g], np.float32)
            print(f"  {kind} {s}: " + ", ".join(f"{g} {result[g][kind][str(s)]['auroc']:.2f}" for g in labels), flush=True)

    def crossing(g, kind, levels):
        """First tested strength, going away from the unperturbed value, with AUROC below the limit."""
        if result[g]["none"]["auroc"] < LIMIT:
            return "below without perturbation"
        for s in levels:
            if result[g][kind][str(s)]["auroc"] < LIMIT:
                return s
        return f"not reached (tested to {levels[-1]})"

    for g in labels:
        r = result[g]
        r["first_strength_below_0.8"] = {
            "brightness_darker": crossing(g, "brightness", [s for s in PERT["brightness"] if s < 1][::-1]),
            "brightness_brighter": crossing(g, "brightness", [s for s in PERT["brightness"] if s > 1]),
            "contrast_lower": crossing(g, "contrast", [s for s in PERT["contrast"] if s < 1][::-1]),
            "contrast_higher": crossing(g, "contrast", [s for s in PERT["contrast"] if s > 1]),
            "shift_x": crossing(g, "shift_x", PERT["shift_x"]), "shift_y": crossing(g, "shift_y", PERT["shift_y"])}

    def better(kind, s):
        """Is the Akida gate above SAD and above HOG with separate intervals?"""
        key = "none" if kind is None else None
        get = lambda g: result[g]["none"] if kind is None else result[g][kind][str(s)]
        lo = get("akida")["interval95"][0]
        return bool(lo > get("sad")["interval95"][1] and lo > get("lowres_hog")["interval95"][1])

    wins = [f"{kind} {s}" for kind, levels in PERT.items() for s in levels if better(kind, s)]
    counts = f"known {int((lab == 1).sum())}, new {int((lab == 0).sum())}, excluded {int((lab == -1).sum())}"
    cell = lambda m: f"{m['auroc']:.2f} [{m['interval95'][0]:.2f}-{m['interval95'][1]:.2f}]"
    L = [f"GRADED PERTURBATION, KITTI {a.seq}, software backend, mapped framing. Query frames: {counts}.",
         "Every query frame gets the perturbation. Keyframes and gates are unchanged. Cell: AUROC of new against known on the",
         "5-frame mean [95% block-bootstrap interval; for gates with seeds the mean over seeds and the envelope of the intervals].",
         "This test favours the Akida gate by construction: it was trained with brightness, gamma and crop augmentation."]
    for kind, levels in PERT.items():
        cols = sorted(levels + [NEUTRAL[kind]])
        L += ["", f"{kind} (unperturbed = {NEUTRAL[kind]})", "", "| Gate | " + " | ".join(str(c) for c in cols) + " |", "|---|" + "---|" * len(cols)]
        for g in labels:
            L.append(f"| {labels[g]} | " + " | ".join(cell(result[g]["none"] if c == NEUTRAL[kind] else result[g][kind][str(c)]) for c in cols) + " |")
    L += ["", "First tested strength at which the AUROC is below 0.8:", "",
          "| Gate | Unperturbed AUROC | Darker (gain) | Brighter (gain) | Lower contrast | Higher contrast | Shift right | Shift down |", "|---|---|---|---|---|---|---|---|"]
    for g in labels:
        f = result[g]["first_strength_below_0.8"]
        L.append(f"| {labels[g]} | {result[g]['none']['auroc']:.2f} | " + " | ".join(str(f[k]) for k in f) + " |")
    L += ["", "Conditions where the Akida gate is above both SAD and HOG with separate intervals: " + (", ".join(wins) if wins else "none") + "."]
    if not a.limit:
        open(f"{out}/perturbation.md", "w").write("\n".join(L) + "\n")
        json.dump({"sequence": a.seq, "counts": counts, "levels": PERT, "gates": result, "akida_above_sad_and_hog": wins},
                  open(f"{out}/perturbation.json", "w"), indent=1)
        np.savez_compressed(f"{out}/perturbation_scores.npz", labels=lab, **keep)
    print("\n".join(L[-len(labels) - 5:]))

    ex = f"{gl.HERE}/runs/v2/perturbation_examples.png"
    if not os.path.exists(ex) and not a.limit:
        W, H = 248, 75
        rows_ = [("brightness", [0.25, 0.6, 1.5, 2.0]), ("contrast", [0.25, 0.6, 1.5, 3.0]), ("shift_x", [0.05, 0.1, 0.2, 0.3]), ("shift_y", [0.05, 0.1, 0.2, 0.3])]
        sheet = Image.new("RGB", (5 * (W + 6) + 6, 4 * (H + 20) + 6), "white")
        d = ImageDraw.Draw(sheet)
        frame = src[len(src) // 2]
        for r, (kind, levels) in enumerate(rows_):
            for c, s in enumerate([None] + levels):
                im = Image.fromarray(frame if s is None else perturb(frame, kind, s)).resize((W, H))
                sheet.paste(im, (6 + c * (W + 6), 20 + r * (H + 20)))
                d.text((6 + c * (W + 6), 6 + r * (H + 20)), "unperturbed" if s is None else f"{kind} {s}", fill="black")
        sheet.save(ex)
