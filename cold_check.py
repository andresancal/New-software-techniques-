"""COLD: runs, views per keyframe, label counts, leakage test and contact sheets. Run it with: python prep_cold.py --check

No gate is evaluated here. Look at the contact sheets before trusting any number:
  runs/label_check/cold_views.png           one column per keyframe, one row per training run: the same place in every row
  runs/label_check/cold_<held-out run>.png  top: frame of the held-out run, bottom: its keyframe. 8 KNOWN pairs, 4 NEW frames
Writes runs/v2/cold/labels.md and labels.json.
"""
import hashlib, json, os
import numpy as np
from PIL import Image, ImageDraw
import gatelib as gl

cfg = gl.load_config()
c = cfg["cold"]
out, sheets = os.path.join(gl.HERE, "runs/v2/cold"), os.path.join(gl.HERE, "runs/label_check")
os.makedirs(out, exist_ok=True)
os.makedirs(sheets, exist_ok=True)
root = os.path.join(gl.HERE, cfg["data"]["cold"])
held = [q for q in c["heldout_sessions"] if os.path.exists(f"{root}/{q}/frames.csv")]
not_here = [q for q in c["heldout_sessions"] if q not in held]
L, rec, fails = [], {"views": {}, "queries": {}, "leakage": {}}, []
W, H = 200, 150

L += ["Training images per setting (a keyframe gets a view from a run if that run passed within "
      f"{c['known_radius_m']} m and {c['heading_deg']} degrees of it):", "",
      "| Views setting | Runs | Keyframes | Training images | Keyframes with a view, per run |", "|---|---|---|---|---|"]
P = {}
for v in c["train_sessions"]:
    p = P[v] = gl.cold_protocol(cfg, v, held[0])
    rec["views"][v] = {"runs": p["train_sessions"], "keyframes": len(p["keyframes"]), "training_images": len(p["train_images"]),
                       "found": p["views_found"]}
    L.append(f"| {v} | {', '.join(p['train_sessions'])} | {len(p['keyframes'])} | {len(p['train_images'])} | "
             + ", ".join(f"{s} {n}" for s, n in p["views_found"].items()) + " |")
p = P["all"]
rooms = dict(zip(*np.unique(p["keyframe_room"], return_counts=True)))
L += ["", "Keyframes per room: " + ", ".join(f"{k} {v}" for k, v in rooms.items())
      + f". Not in the map: {', '.join(c['rooms_not_mapped'])}."]

L += ["", "Held-out runs (query), every " + str(c["query_stride"]) + " frames:", "",
      "| Held-out run | Query frames | Known | New | Excluded: band | Excluded: heading | Rooms of the new frames | Median distance, known frame to its keyframe |",
      "|---|---|---|---|---|---|---|---|"]
train_files = set(p["train_images"])
train_hash = {hashlib.md5(open(f, "rb").read()).hexdigest() for f in train_files}
train_runs = {s for v in c["train_sessions"].values() for s in v}
spans = {s: (gl.read_cold(f"{root}/{s}")["t"][[0, -1]]) for s in train_runs}
for q in held:
    pq = gl.cold_protocol(cfg, "all", q)
    lab = pq["revisit"]
    nr = dict(zip(*np.unique(pq["query_room"][lab == 0], return_counts=True)))
    rec["queries"][q] = {"frames": len(lab), "known": int((lab == 1).sum()), "new": int((lab == 0).sum()), "excluded": pq["excluded"],
                         "new_rooms": {str(k): int(v) for k, v in nr.items()}}
    L.append(f"| {q} | {len(lab)} | {(lab == 1).sum()} | {(lab == 0).sum()} | {pq['excluded']['band']} | {pq['excluded']['heading']} | "
             + ", ".join(f"{k} {v}" for k, v in nr.items()) + f" | {np.median(pq['nearest_m'][lab == 1]):.2f} m |")
    # ----- leakage test for this held-out run -----
    qt = gl.read_cold(f"{root}/{q}")["t"][[0, -1]]
    d_new = np.linalg.norm(pq["xy"][lab == 0][:, None] - pq["train_xy"][None], axis=2).min(1) if (lab == 0).any() else np.array([np.inf])
    checks = {
        "the run is in no training setting": q not in train_runs,
        "no image file is shared with the training images": not (set(pq["queries"]) & train_files),
        "no image is byte-identical to a training image": not ({hashlib.md5(open(f, 'rb').read()).hexdigest() for f in pq["queries"]} & train_hash),
        "the run does not overlap any training run in time": all(qt[1] < a or qt[0] > b for a, b in spans.values()),
        f"every new frame is at least {c['new_radius_m'] - c['known_radius_m']:g} m from every training image": bool(d_new.min() >= c["new_radius_m"] - c["known_radius_m"]),
        "no training image is from a room outside the map": not np.isin(pq["train_room"], c["rooms_not_mapped"]).any(),
        "it has known and new frames": bool((lab == 1).any() and (lab == 0).any()),
    }
    rec["leakage"][q] = {k: bool(v) for k, v in checks.items()}
    rec["leakage"][q]["closest training image to a new frame, m"] = float(d_new.min())
    fails += [f"{q}: {k}" for k, v in checks.items() if not v]
    if not ((lab == 1).any() and (lab == 0).any()):
        continue
    pick = list(np.flatnonzero(lab == 1)[np.linspace(0, (lab == 1).sum() - 1, 8).astype(int)]) + \
           list(np.flatnonzero(lab == 0)[np.linspace(0, (lab == 0).sum() - 1, 4).astype(int)])
    sheet = Image.new("RGB", (len(pick) * (W + 4) + 4, 2 * (H + 16) + 6), "white")
    dr = ImageDraw.Draw(sheet)
    for j, i in enumerate(pick):
        k = pq["truth"][i] if lab[i] == 1 else pq["nearest"][i]
        sheet.paste(Image.open(pq["queries"][i]).convert("RGB").resize((W, H)), (4 + j * (W + 4), 16))
        sheet.paste(Image.open(pq["keyframes"][k]).convert("RGB").resize((W, H)), (4 + j * (W + 4), H + 32))
        dr.text((4 + j * (W + 4), 2), f"{'KNOWN' if lab[i] == 1 else 'NEW'} {q[5:]} {i} {pq['query_room'][i]}", fill="black")
        dr.text((4 + j * (W + 4), H + 18), f"keyframe {k}, {pq['nearest_m'][i]:.1f} m", fill="black")
    sheet.save(f"{sheets}/cold_{q}.png")

# ----- the training views of 10 keyframes, one row per run -----
runs = p["train_sessions"]
cols = np.linspace(0, len(p["keyframes"]) - 1, 10).astype(int)
sheet = Image.new("RGB", (len(cols) * (W + 4) + 90, len(runs) * (H + 4) + 20), "white")
dr = ImageDraw.Draw(sheet)
view = {(s, k): f for f, k, s in zip(p["train_images"], p["train_labels"], p["train_session"])}
for j, k in enumerate(cols):
    dr.text((90 + j * (W + 4), 4), f"keyframe {k} {p['keyframe_room'][k]}", fill="black")
    for r, s in enumerate(runs):
        if j == 0:
            dr.text((4, 20 + r * (H + 4) + H // 2), s[5:], fill="black")
        if (s, k) in view:
            sheet.paste(Image.open(view[(s, k)]).convert("RGB").resize((W, H)), (90 + j * (W + 4), 20 + r * (H + 4)))
sheet.save(f"{sheets}/cold_views.png")

L += ["", "Leakage test (per held-out run):", ""] + [f"- {k}: " + ", ".join(f"{q[5:]} {'PASS' if rec['leakage'][q][k] else 'FAIL'}" for q in held)
                                                    for k in list(rec["leakage"][held[0]])[:-1]]
L += ["- closest training image to a new frame: " + ", ".join(f"{q[5:]} {rec['leakage'][q]['closest training image to a new frame, m']:.2f} m" for q in held)]
L += ["", "LEAKAGE TEST: " + ("PASS" if not fails else "FAIL: " + "; ".join(fails))]
if not_here:
    L += ["", "Held-out runs not extracted (not run): " + ", ".join(not_here)]
L += ["", f"Contact sheets: {os.path.relpath(sheets, gl.HERE)}/cold_views.png and cold_<held-out run>.png"]
open(f"{out}/labels.md", "w").write("\n".join(L) + "\n")
json.dump(rec, open(f"{out}/labels.json", "w"), indent=1)
print("\n".join(L))
if fails:
    raise SystemExit("error: the leakage test failed")
