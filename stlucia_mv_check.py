"""St Lucia, several views per keyframe: segments, label counts, leakage test, map and contact sheets.

No gate is evaluated here. Look at the sheets before trusting any number:
  runs/label_check/stlucia_mv_map_<split>.png        the route: keyframes, segments not in the map, held-out frames of each traverse
  runs/label_check/stlucia_mv_<split>_views.png      one column per keyframe, one row per traverse: the same place in every row
  runs/label_check/stlucia_mv_<split>_<traverse>.png top: held-out frame, bottom: a training image of its keyframe. 8 KNOWN pairs, 4 NEW frames
Writes runs/v3/stlucia_mv/labels.md and labels.json.
"""
import hashlib, json, os
import numpy as np
from PIL import Image, ImageDraw
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import gatelib as gl

cfg = gl.load_config()
c, s = cfg["stlucia"], cfg["stlucia_mv"]
out, sheets = os.path.join(gl.HERE, "runs/v3/stlucia_mv"), os.path.join(gl.HERE, "runs/label_check")
os.makedirs(out, exist_ok=True)
os.makedirs(sheets, exist_ok=True)
trav = list(s["traverses"])
hhmm = lambda t: t[-4:-2] + ":" + t[-2:]
md5 = lambda f: hashlib.md5(open(f, "rb").read()).hexdigest()
W, H = 200, 150
L, rec, fails = [], {}, []
L += [f"St Lucia, traverses {', '.join(hhmm(t) for t in trav)} of 10 September 2009. Route: {s['route_m'][0]}-{s['route_m'][1]} m of the "
      f"{hhmm(s['reference'])} traverse, in segments of {s['segment_m']} m (counted from 0).",
      f"Known: a keyframe within {c['known_radius_m']:g} m and {c['heading_deg']} degrees. New: no keyframe within {c['new_radius_m']:g} m."]

for split in s["splits"]:
    P = {t: gl.stlucia_mv_protocol(cfg, split, t) for t in trav}
    p = P[trav[0]]
    seg = p["segments"]
    views = np.bincount(p["train_labels"], minlength=len(p["keyframes"]))
    rec[split] = {"segments": seg, "keyframes": len(p["keyframes"]), "training_images": len(p["train_images"]), "views_found": p["views_found"],
                  "views_per_keyframe": {int(k): int(v) for k, v in zip(*np.unique(views, return_counts=True))}, "queries": {}, "leakage": {}}
    L += ["", f"## Split {split}", "",
          f"Segments not in the map (removed from every traverse): {seg['not_in_map']}. "
          "Segments held out per traverse (removed from that traverse only): "
          + "; ".join(f"{hhmm(t)}: {v}" for t, v in seg["held_out"].items()) + ".",
          f"Keyframes: {len(p['keyframes'])}. Training images: {len(p['train_images'])} ("
          + ", ".join(f"{hhmm(t)} {n}" for t, n in p["views_found"].items()) + "). Views per keyframe: "
          + ", ".join(f"{v} views: {n} keyframes" for v, n in rec[split]["views_per_keyframe"].items()) + ".", "",
          "| Query traverse | Query frames | Known (held out) | New (not in the map) | Excluded: edge | Excluded: band | Pieces of the drive | Median distance, known frame to its keyframe |",
          "|---|---|---|---|---|---|---|---|"]
    train_files, train_hash = set(p["train_images"]), {md5(f) for f in p["train_images"]}
    tr_xy, tr_s = p["train_xy"], np.array(p["train_session"])
    for t in trav:
        q = P[t]
        lab = q["revisit"]
        rec[split]["queries"][t] = {"frames": len(lab), "known": int((lab == 1).sum()), "new": int((lab == 0).sum()),
                                    "excluded": q["excluded"], "pieces": int(q["chunk"].max() + 1)}
        L.append(f"| {hhmm(t)} | {len(lab)} | {(lab == 1).sum()} | {(lab == 0).sum()} | {q['excluded']['edge']} | {q['excluded']['band']} | "
                 f"{q['chunk'].max() + 1} | {np.median(q['nearest_m'][lab == 1]):.1f} m |")
        own = tr_xy[tr_s == t]
        d_own = np.linalg.norm(q["xy"][lab == 1][:, None] - own[None], axis=2).min(1)
        d_new = np.linalg.norm(q["xy"][lab == 0][:, None] - tr_xy[None], axis=2).min(1)
        tseg = {f: g for f, g in zip(q["queries"], q["query_segment"])}
        checks = {
            "no query image is a training image": not (set(q["queries"]) & train_files),
            "no query image is byte-identical to a training image": not ({md5(f) for f in q["queries"]} & train_hash),
            f"every known frame is at least {s['edge_guard_m']} m from every training image of its own traverse": bool(d_own.min() >= s["edge_guard_m"]),
            f"every new frame is at least {c['new_radius_m'] - c['known_radius_m']:g} m from every training image of any traverse":
                bool(d_new.min() >= c["new_radius_m"] - c["known_radius_m"]),
            "every known frame is in a segment held out for its traverse": bool(np.isin(q["query_segment"][lab == 1], seg["held_out"][t]).all()),
            "every new frame is in a segment not in the map": bool(np.isin(q["query_segment"][lab == 0], seg["not_in_map"]).all()),
            "no keyframe is in a segment not in the map": not np.isin(q["keyframe_segment"], seg["not_in_map"]).any(),
            "it has known and new frames": bool((lab == 1).any() and (lab == 0).any()),
        }
        rec[split]["leakage"][t] = {k: bool(v) for k, v in checks.items()}
        rec[split]["leakage"][t]["closest own training image to a known frame, m"] = float(d_own.min())
        rec[split]["leakage"][t]["closest training image to a new frame, m"] = float(d_new.min())
        fails += [f"split {split}, {t}: {k}" for k, v in checks.items() if not v]
        pick = list(np.flatnonzero(lab == 1)[np.linspace(0, (lab == 1).sum() - 1, 8).astype(int)]) + \
               list(np.flatnonzero(lab == 0)[np.linspace(0, (lab == 0).sum() - 1, 4).astype(int)])
        sheet = Image.new("RGB", (len(pick) * (W + 4) + 4, 2 * (H + 16) + 6), "white")
        dr = ImageDraw.Draw(sheet)
        for j, i in enumerate(pick):
            k = q["truth"][i] if lab[i] == 1 else q["nearest"][i]
            sheet.paste(Image.open(q["queries"][i]).convert("RGB").resize((W, H)), (4 + j * (W + 4), 16))
            sheet.paste(Image.open(q["keyframes"][k]).convert("RGB").resize((W, H)), (4 + j * (W + 4), H + 32))
            dr.text((4 + j * (W + 4), 2), f"{'KNOWN' if lab[i] == 1 else 'NEW'} {hhmm(t)} segment {q['query_segment'][i]}", fill="black")
            dr.text((4 + j * (W + 4), H + 18), f"keyframe {k}, {q['nearest_m'][i]:.0f} m", fill="black")
        sheet.save(f"{sheets}/stlucia_mv_{split}_{t}.png")
    k0 = list(rec[split]["leakage"][trav[0]])
    L += ["", "Leakage test (per query traverse):", ""] + [
        f"- {k}: " + ", ".join(f"{hhmm(t)} {'PASS' if rec[split]['leakage'][t][k] else 'FAIL'}" for t in trav) for k in k0[:-2]]
    L += [f"- {k}: " + ", ".join(f"{hhmm(t)} {rec[split]['leakage'][t][k]:.1f}" for t in trav) for k in k0[-2:]]

    # ----- the training views of 10 keyframes, one row per traverse -----
    cols = np.linspace(0, len(p["keyframes"]) - 1, 10).astype(int)
    sheet = Image.new("RGB", (len(cols) * (W + 4) + 60, len(trav) * (H + 4) + 20), "white")
    dr = ImageDraw.Draw(sheet)
    view = {(t, k): f for f, k, t in zip(p["train_images"], p["train_labels"], p["train_session"])}
    for j, k in enumerate(cols):
        dr.text((60 + j * (W + 4), 4), f"keyframe {k}, segment {p['keyframe_segment'][k]}", fill="black")
        for r, t in enumerate(trav):
            if j == 0:
                dr.text((4, 20 + r * (H + 4) + H // 2), hhmm(t), fill="black")
            if (t, k) in view:
                sheet.paste(Image.open(view[(t, k)]).convert("RGB").resize((W, H)), (60 + j * (W + 4), 20 + r * (H + 4)))
            else:
                dr.text((60 + j * (W + 4) + 40, 20 + r * (H + 4) + H // 2), "held out", fill="black")
    sheet.save(f"{sheets}/stlucia_mv_{split}_views.png")

    # ----- the route -----
    fig, ax = plt.subplots(1, 4, figsize=(18, 5), sharex=True, sharey=True)
    for a_, t in zip(ax, trav):
        q = P[t]
        own = tr_xy[tr_s == t]
        a_.plot(*q["keyframe_xy"].T, ".", color="0.8", ms=3, label="keyframes")
        a_.plot(*own.T, ".", color="tab:blue", ms=2, label="training images of this traverse")
        for v, col, name in ((1, "tab:green", "known (held out)"), (0, "tab:red", "new (not in the map)"), (-1, "0.3", "excluded")):
            a_.plot(*q["xy"][q["revisit"] == v].T, ".", color=col, ms=3, label=name)
        a_.set_title(f"split {split}, query {hhmm(t)}")
        a_.set_aspect("equal")
    ax[0].legend(fontsize=7, loc="best")
    fig.tight_layout()
    fig.savefig(f"{sheets}/stlucia_mv_map_{split}.png", dpi=90)
    plt.close(fig)

L += ["", "LEAKAGE TEST: " + ("PASS" if not fails else "FAIL: " + "; ".join(fails)),
      "", "Contact sheets: runs/label_check/stlucia_mv_map_<split>.png, stlucia_mv_<split>_views.png, stlucia_mv_<split>_<traverse>.png"]
open(f"{out}/labels.md", "w").write("\n".join(L) + "\n")
json.dump(rec, open(f"{out}/labels.json", "w"), indent=1)
print("\n".join(L))
if fails:
    raise SystemExit("error: the leakage test failed")
