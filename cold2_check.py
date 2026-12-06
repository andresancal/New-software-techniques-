"""COLD, second protocol: training runs, label counts, leakage test, a map and contact sheets. No gate is evaluated here.

Usage: python cold2_check.py
Look at the sheets in runs/label_check/ before trusting any number:
  cold2_map_<split>.png          the path of the map run, the keyframes, the rooms left out, the extended path
  cold2_<split>_views.png        one column per keyframe, one row per training run
  cold2_<split>_<run>.png        held-out run: top the query frame, bottom its keyframe; 8 KNOWN pairs, 4 NEW frames
  cold2_<split>_<extended>.png   extended path: ON ROUTE, OFF ROUTE, FAR, NEW (left out), NEW (other room)
  cold2_notmap.png               images of the class "not in the map"
Writes runs/v2/cold2/labels.md and labels.json.
"""
import hashlib, json, os
import numpy as np
from PIL import Image, ImageDraw
import gatelib as gl
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

cfg = gl.load_config()
c, c2 = cfg["cold"], cfg["cold2"]
out, sheets = os.path.join(gl.HERE, "runs/v2/cold2"), os.path.join(gl.HERE, "runs/label_check")
os.makedirs(out, exist_ok=True)
root = os.path.join(gl.HERE, cfg["data"]["cold"])
md5 = lambda files: {hashlib.md5(open(f, "rb").read()).hexdigest() for f in files}
W, H = 200, 150
L, rec, fails = [], {}, []
queries = c2["heldout_sessions"] + c2["extended_sessions"]
short = lambda s: s.replace("seq1_", "").replace("seq2_", "extended ")


def sheet_of(columns, path):
    """columns: (title, top image, caption, bottom image or None)."""
    im = Image.new("RGB", (len(columns) * (W + 4) + 4, 2 * (H + 16) + 6), "white")
    dr = ImageDraw.Draw(im)
    for j, (title, top, cap, bottom) in enumerate(columns):
        im.paste(Image.open(top).convert("RGB").resize((W, H)), (4 + j * (W + 4), 16))
        dr.text((4 + j * (W + 4), 2), title, fill="black")
        if bottom:
            im.paste(Image.open(bottom).convert("RGB").resize((W, H)), (4 + j * (W + 4), H + 32))
            dr.text((4 + j * (W + 4), H + 18), cap, fill="black")
    im.save(path)


for split, left_out in c2["splits"].items():
    r = rec[split] = {"left_out": left_out, "settings": {}, "queries": {}, "leakage": {}}
    P = {s: gl.cold2_protocol(cfg, split, s, queries[0]) for s in ("1", "all", "all_notmap")}
    p = P["all_notmap"]
    n_kf = len(p["keyframes"])
    rooms = dict(zip(*np.unique(p["keyframe_room"], return_counts=True)))
    L += [f"## Split {split}: rooms left out of the map: {', '.join(left_out)}", "",
          f"{n_kf} keyframes from {c2['reference']}: " + ", ".join(f"{k} {v}" for k, v in rooms.items()) + ".", "",
          "| Setting | Training images | Images per run |", "|---|---|---|"]
    for s, ps in P.items():
        r["settings"][s] = {"training_images": len(ps["train_images"]), "per_run": ps["views_found"]}
        L.append(f"| {s} | {len(ps['train_images'])} | " + ", ".join(f"{short(k)} {v}" for k, v in ps["views_found"].items()) + " |")

    kf_files, map_files = set(p["keyframes"]), set(P["all"]["train_images"])
    train_files, train_hash = set(p["train_images"]), md5(p["train_images"])
    train_runs = set(c2["train_sessions"]) | set(c2["notmap_sessions"])
    spans = {s: gl.read_cold(f"{root}/{s}")["t"][[0, -1]] for s in train_runs}
    L += ["", f"Held-out runs of the standard path (every {c['query_stride']} frames; known: keyframe within {c['known_radius_m']} m and "
          f"{c['heading_deg']} degrees; new: no keyframe within {c['new_radius_m']} m):", "",
          "| Held-out run | Query frames | Known | New | Excluded: band | Excluded: heading | Rooms of the new frames |", "|---|---|---|---|---|---|---|"]
    ext_rows = []
    for q in queries:
        pq = gl.cold2_protocol(cfg, split, "all", q)
        lab, ext = pq["revisit"], q in c2["extended_sessions"]
        nr = dict(zip(*np.unique(pq["query_room"][lab == 0], return_counts=True)))
        r["queries"][q] = {"frames": len(lab), "known": int((lab == 1).sum()), "new": int((lab == 0).sum()), "excluded": pq["excluded"],
                           "new_rooms": {str(k): int(v) for k, v in nr.items()}}
        if ext:
            st = pq["stratum"]
            n = {k: int((st == k).sum()) for k in ("on_route", "off_route", "far", "new_left", "new_other", "band")}
            off = st == "off_route"
            turned = int((off & (pq["nearest_m"] <= c["known_radius_m"])).sum())      # a keyframe is at this spot, other heading
            r["queries"][q]["strata"] = dict(n, off_route_other_heading=turned, off_route_other_position=n["off_route"] - turned,
                                             off_route_median_m=float(np.median(pq["nearest_m"][off])) if off.any() else None)
            ext_rows.append(f"| {q} | {len(lab)} | {n['on_route']} | {n['off_route']} ({turned} at a keyframe position with another heading, "
                            f"{n['off_route'] - turned} more than {c['known_radius_m']} m from every keyframe) | {n['far']} | {n['new_left']} | "
                            f"{n['new_other']} | {n['band']} | " + ", ".join(f"{k} {v}" for k, v in nr.items()) + " |")
        else:
            L.append(f"| {q} | {len(lab)} | {(lab == 1).sum()} | {(lab == 0).sum()} | {pq['excluded']['band']} | {pq['excluded']['heading']} | "
                     + ", ".join(f"{k} {v}" for k, v in nr.items()) + " |")
        # ----- leakage test for this query run -----
        qt = gl.read_cold(f"{root}/{q}")["t"][[0, -1]]
        d_new = np.linalg.norm(pq["xy"][lab == 0][:, None] - pq["train_xy"][None], axis=2).min(1)
        checks = {
            "the run is no training run and gives no image of the class 'not in the map'": q not in train_runs,
            "no image file is shared with the training images (class 'not in the map' included)": not (set(pq["queries"]) & train_files),
            "no image is byte-identical to a training image": not (md5(pq["queries"]) & train_hash),
            "the run does not overlap any training run in time": all(qt[1] < a or qt[0] > b for a, b in spans.values()),
            f"every new frame is at least {c['new_radius_m'] - c['known_radius_m']:g} m from every training image of the map":
                bool(d_new.min() >= c["new_radius_m"] - c["known_radius_m"]),
            "no training image of the map is from a room left out": not np.isin(pq["train_room"], left_out).any(),
            "the images of the class 'not in the map' come from no run of the mapped part of the building":
                not any(s.startswith(("seq1_", "seq2_")) for s in c2["notmap_sessions"]),
            "it has known and new frames": bool((lab == 1).any() and (lab == 0).any())}
        r["leakage"][q] = dict({k: bool(v) for k, v in checks.items()}, closest_training_image_to_a_new_frame_m=float(d_new.min()))
        fails += [f"split {split}, {q}: {k}" for k, v in checks.items() if not v]
        # ----- contact sheet -----
        pick = lambda mask, n: list(np.flatnonzero(mask)[np.linspace(0, mask.sum() - 1, n).astype(int)]) if mask.any() else []
        if ext:
            groups = [("ON ROUTE", st == "on_route", 4), ("OFF ROUTE", st == "off_route", 4), ("FAR (excl.)", st == "far", 2),
                      ("NEW left out", st == "new_left", 3), ("NEW other room", st == "new_other", 3)]
        else:
            groups = [("KNOWN", lab == 1, 8), ("NEW", lab == 0, 4)]
        cols = []
        for name, mask, n in groups:
            for i in pick(mask, n):
                k = pq["truth"][i] if pq["truth"][i] >= 0 else pq["nearest"][i]
                cols.append((f"{name} {i} {pq['query_room'][i]}", pq["queries"][i], f"keyframe {k}, {pq['nearest_m'][i]:.1f} m", pq["keyframes"][k]))
        sheet_of(cols, f"{sheets}/cold2_{split}_{q}.png")
    L += ["", "Runs of the extended path (another trajectory through the same rooms, plus rooms the map run never enters). Known = on route + off route.", "",
          "| Extended run | Query frames | Known, on route | Known, off route | Excluded: far (mapped room, more than "
          f"{c['new_radius_m']} m from every keyframe) | New, rooms left out | New, other rooms | Excluded: band | Rooms of the new frames |",
          "|---|---|---|---|---|---|---|---|---|"] + ext_rows

    # ----- the training views of 10 keyframes, one row per run -----
    pa = P["all"]
    runs, cols = pa["train_sessions"], np.linspace(0, n_kf - 1, 10).astype(int)
    im = Image.new("RGB", (len(cols) * (W + 4) + 90, len(runs) * (H + 4) + 20), "white")
    dr = ImageDraw.Draw(im)
    view = {(s, k): f for f, k, s in zip(pa["train_images"], pa["train_labels"], pa["train_session"])}
    for j, k in enumerate(cols):
        dr.text((90 + j * (W + 4), 4), f"keyframe {k} {pa['keyframe_room'][k]}", fill="black")
        for i, s in enumerate(runs):
            if j == 0:
                dr.text((4, 20 + i * (H + 4) + H // 2), s[5:], fill="black")
            if (s, k) in view:
                im.paste(Image.open(view[(s, k)]).convert("RGB").resize((W, H)), (90 + j * (W + 4), 20 + i * (H + 4)))
    im.save(f"{sheets}/cold2_{split}_views.png")

    # ----- map: the path of the map run, the keyframes, the rooms left out, one extended run -----
    ref = gl.read_cold(f"{root}/{c2['reference']}")
    pe = gl.cold2_protocol(cfg, split, "all", c2["extended_sessions"][0])
    fig, ax = plt.subplots(1, 2, figsize=(15, 6))
    lo = np.isin(ref["room"], left_out)
    ax[0].plot(*ref["xy"][~lo].T, ".", ms=2, color="0.6", label="map run, mapped rooms")
    ax[0].plot(*ref["xy"][lo].T, ".", ms=3, color="tab:red", label="map run, rooms left out: " + ", ".join(left_out))
    ax[0].plot(*p["keyframe_xy"].T, "o", ms=4, mfc="none", color="tab:blue", label=f"{n_kf} keyframes")
    for room in np.unique(ref["room"]):
        ax[0].annotate(room, ref["xy"][ref["room"] == room].mean(0), fontsize=9, weight="bold")
    ax[0].set_title(f"split {split}: map run {c2['reference']}")
    ax[1].plot(*p["keyframe_xy"].T, "o", ms=4, mfc="none", color="0.7", label="keyframes")
    for k, col in (("on_route", "tab:green"), ("off_route", "tab:olive"), ("far", "tab:purple"), ("new_left", "tab:red"),
                   ("new_other", "tab:orange"), ("band", "0.3")):
        m = pe["stratum"] == k
        ax[1].plot(*pe["xy"][m].T, ".", ms=4, color=col, label=f"{k}: {m.sum()}")
    ax[1].set_title(f"extended path {c2['extended_sessions'][0]}, labels of split {split}")
    for a_ in ax:
        a_.set_aspect("equal"); a_.legend(fontsize=8); a_.set_xlabel("x, m"); a_.set_ylabel("y, m")
    fig.tight_layout(); fig.savefig(f"{sheets}/cold2_map_{split}.png", dpi=80); plt.close(fig)

    L += ["", f"Leakage test, split {split} (per query run):", ""]
    L += [f"- {k}: " + ", ".join(f"{short(q)} {'PASS' if r['leakage'][q][k] else 'FAIL'}" for q in queries) for k in checks]
    L += ["- closest training image of the map to a new frame: " + ", ".join(
        f"{short(q)} {r['leakage'][q]['closest_training_image_to_a_new_frame_m']:.2f} m" for q in queries), ""]

# ----- the class "not in the map" -----
p = gl.cold2_protocol(cfg, "A", "all_notmap", queries[0])
nm, cols = p["notmap_images"], []
per = len(nm) // len(c2["notmap_sessions"])
for j, s in enumerate(c2["notmap_sessions"]):
    for i in np.linspace(0, per - 1, 5).astype(int):
        cols.append((f"{s[:20]} {i}", nm[j * per + i], "", None))
sheet_of(cols, f"{sheets}/cold2_notmap.png")
L += ["Class 'not in the map': " + ", ".join(c2["notmap_sessions"]) + f", as many images per run as the split has keyframes, evenly spaced over the run.",
      "", "LEAKAGE TEST: " + ("PASS" if not fails else "FAIL: " + "; ".join(fails)),
      "", f"Sheets: {os.path.relpath(sheets, gl.HERE)}/cold2_*.png"]
open(f"{out}/labels.md", "w").write("\n".join(L) + "\n")
json.dump(rec, open(f"{out}/labels.json", "w"), indent=1)
print("\n".join(L))
if fails:
    raise SystemExit("error: the leakage test failed")
